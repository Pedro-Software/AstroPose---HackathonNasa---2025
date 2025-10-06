import sys, time, math
from dataclasses import dataclass
import numpy as np
import cv2
from PySide6 import QtCore, QtGui, QtWidgets
from collections import deque
from datetime import datetime, timezone
import requests


# Path to the globe texture (can be replaced with another image)
ASSET_EARTH = "assets/earth_equirect_filled-removebg-preview.png"
# Example: use the front hemisphere only with transparency:
# ASSET_EARTH = "assets/earth_equirect_front.png"


# Keeps track of hand gesture state (position, zoom, rotation)
@dataclass
class GestureState:
    last_center: tuple | None = None
    zoom: float = 1.0
    baseline_area: float | None = None
    rot_deg: float = 0.0


# Creates a skin color mask using HSV + YCrCb color spaces
def make_skin_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    lower_hsv = np.array([0, 30, 60], dtype=np.uint8)
    upper_hsv = np.array([25, 180, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)
    lower_ycc = np.array([0, 133, 77], dtype=np.uint8)
    upper_ycc = np.array([255, 173, 127], dtype=np.uint8)
    mask_ycc = cv2.inRange(ycrcb, lower_ycc, upper_ycc)
    mask = cv2.bitwise_or(mask_hsv, mask_ycc)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, k, iterations=1)
    return mask


# Returns the largest contour (used to find the hand)
def largest_contour(mask):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 1000: return None
    return c


# Detects pinch gesture (fingers coming together)
def estimate_pinch(cnt):
    hull = cv2.convexHull(cnt, returnPoints=True)
    area = cv2.contourArea(cnt)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 1: return False, 0.0, 0
    solidity = float(area) / float(hull_area)
    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    defects_count = 0
    if hull_idx is not None and len(hull_idx) > 3:
        defects = cv2.convexityDefects(cnt, hull_idx)
        if defects is not None:
            h = max(1, int(np.sqrt(area)/20))
            for s,e,f,d in defects[:,0]:
                if d > 15*h*256:
                    defects_count += 1
    pinching = (solidity > 0.86 and defects_count <= 1)
    return pinching, solidity, defects_count


# Overlays an RGBA image on top of the webcam frame
def overlay_rgba(frame, rgba, cx, cy):
    # Works with both 3-channel (BGR) and 4-channel (BGRA) images
    if rgba.shape[2] == 3:
        bgr = rgba; alpha = None
    else:
        bgr = rgba[:, :, :3]; alpha = rgba[:, :, 3] / 255.0
    H, W = frame.shape[:2]
    h, w = bgr.shape[:2]
    x0, y0 = int(cx - w/2), int(cy - h/2)
    x1, y1 = x0 + w, y0 + h
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H: return
    xs0, ys0 = max(0, x0), max(0, y0)
    xs1, ys1 = min(W, x1), min(H, y1)
    roi = frame[ys0:ys1, xs0:xs1]
    bx0, by0 = xs0 - x0, ys0 - y0
    bgr_c = bgr[by0:by0+roi.shape[0], bx0:bx0+roi.shape[1]]
    if alpha is None:
        roi[:] = bgr_c
    else:
        a = alpha[by0:by0+roi.shape[0], bx0:bx0+roi.shape[1]][:, :, None]
        roi[:] = (bgr_c * a + roi * (1 - a)).astype(np.uint8)


# Ensures the texture has 4 channels (BGRA)
def ensure_bgra(img):
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    if img.shape[2] == 4:
        return img
    # Rare fallback case
    h, w = img.shape[:2]
    alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    return np.concatenate([img[:, :, :3].astype(np.uint8), alpha], axis=2)


# Thread responsible for camera capture and gesture processing
class CameraWorker(QtCore.QThread):
    frameReady = QtCore.Signal(QtGui.QImage)
    statsReady = QtCore.Signal(float, bool, float, float, int)
    error = QtCore.Signal(str)

    def __init__(self, device=0, show_mask=False, rot_sens=2.6, parent=None):
        super().__init__(parent)
        self.device = device
        self.running = False
        self.show_mask = show_mask
        self.rot_sensitivity = rot_sens
        self.state = GestureState()
        # Loads the globe texture (if missing, creates a simple placeholder)
        tex = cv2.imread(ASSET_EARTH, cv2.IMREAD_UNCHANGED)
        if tex is None:
            tex = np.zeros((256,256,4), dtype=np.uint8)
            cv2.circle(tex, (128,128), 120, (200,220,255,255), -1, cv2.LINE_AA)
        self.earth = ensure_bgra(tex)

    def stop(self):
        self.running = False

    def run(self):
        # Opens webcam
        cap = cv2.VideoCapture(self.device, cv2.CAP_DSHOW if sys.platform.startswith("win") else 0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        if not cap.isOpened():
            self.error.emit("Unable to open webcam.")
            return

        t0 = time.time(); frames = 0
        self.running = True
        while self.running:
            ok, frame = cap.read()
            if not ok:
                self.error.emit("Failed to read from webcam.")
                break

            frame = cv2.flip(frame, 1)
            H, W = frame.shape[:2]

            # Skin mask + hand contour detection
            mask = make_skin_mask(frame)
            cnt = largest_contour(mask)

            pinch=False; solidity=0.0; defects=0
            if cnt is not None:
                # Computes hand center
                M = cv2.moments(cnt)
                if M["m00"] > 1e-6:
                    cx = int(M["m10"]/M["m00"]); cy = int(M["m01"]/M["m00"])
                else:
                    x,y,w,h = cv2.boundingRect(cnt)
                    cx = x+w//2; cy = y+h//2

                # Horizontal hand movement controls globe rotation
                if self.state.last_center is not None:
                    dx = (cx - self.state.last_center[0]) / W
                    dy = (cy - self.state.last_center[1]) / H
                    self.state.rot_deg += (-dx * 180 * (self.rot_sensitivity/2.6))
                    self.state.rot_deg %= 360.0
                self.state.last_center = (cx, cy)

                # Detects pinch gesture (for zoom)
                pinch, solidity, defects = estimate_pinch(cnt)

                area = cv2.contourArea(cnt)
                if pinch:
                    if self.state.baseline_area is None:
                        self.state.baseline_area = max(1.0, area)
                    factor = max(1e-6, area / self.state.baseline_area)
                    target = np.clip(self.state.zoom * (1.0 / math.sqrt(factor)), 0.5, 2.5)
                    self.state.zoom = self.state.zoom*0.85 + target*0.15
                else:
                    self.state.baseline_area = None

                # Rescales globe according to gesture
                base_px = int(np.clip(math.sqrt(area), 60, min(H,W)//2))
                radius = int(base_px * self.state.zoom)

                # Renders the rotating sprite with transparency
                s = max(self.earth.shape[0], self.earth.shape[1])
                canvas = np.zeros((s, s, 4), dtype=np.uint8)
                y0 = (s - self.earth.shape[0]) // 2
                x0 = (s - self.earth.shape[1]) // 2
                canvas[y0:y0+self.earth.shape[0], x0:x0+self.earth.shape[1]] = self.earth
                Mrot = cv2.getRotationMatrix2D((s/2, s/2), self.state.rot_deg, radius/(s/2))
                sprite = cv2.warpAffine(
                    canvas, Mrot, (s, s),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0, 0)
                )

                overlay_rgba(frame, sprite, cx, cy)
                cv2.circle(frame, (cx,cy), 8, (255,210,40), 2, cv2.LINE_AA)

            # Debug mode: shows mask preview at the top-left corner
            if self.show_mask:
                small = cv2.resize(mask if cnt is not None else make_skin_mask(frame), (240,135))
                small_bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
                frame[10:10+small_bgr.shape[0], 10:10+small_bgr.shape[1]] = small_bgr

            frames += 1
            if frames % 10 == 0:
                t1 = time.time()
                fps = 10.0 / max(1e-6,(t1-t0))
                t0 = t1
            else:
                fps = None

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h,w,ch = rgb.shape
            qimg = QtGui.QImage(rgb.data, w, h, ch*w, QtGui.QImage.Format_RGB888)
            self.frameReady.emit(qimg.copy())
            if fps is not None:
                self.statsReady.emit(fps, bool(pinch), float(self.state.zoom), float(solidity), int(defects))

        cap.release()


# Main application window (GUI)
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SpaceTouch Desktop (Py 3.13)")
        self.resize(1100, 720)
        self.worker = None

        tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(tabs)

        # Camera tab
        cam_tab = QtWidgets.QWidget()
        tabs.addTab(cam_tab, "Camera")
        vbox = QtWidgets.QVBoxLayout(cam_tab)
        self.view = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)
        self.view.setStyleSheet("background:#000; border-radius:8px;")
        self.view.setMinimumHeight(480)

        # Bottom bar with controls
        bar = QtWidgets.QHBoxLayout()
        self.btn_toggle = QtWidgets.QPushButton("Start Camera")
        self.btn_toggle.setCheckable(True)
        self.btn_toggle.clicked.connect(self.toggle_camera)
        self.chk_mask = QtWidgets.QCheckBox("Show Mask")
        self.chk_mask.stateChanged.connect(self.on_mask_changed)
        self.lbl_fps = QtWidgets.QLabel("FPS: —")
        self.lbl_pinch = QtWidgets.QLabel("Pinch: —")
        self.lbl_zoom = QtWidgets.QLabel("Zoom: —")
        bar.addWidget(self.btn_toggle)
        bar.addWidget(self.chk_mask)
        bar.addStretch(1)
        bar.addWidget(self.lbl_fps)
        bar.addWidget(self.lbl_pinch)
        bar.addWidget(self.lbl_zoom)

        # Quick settings panel
        pane = QtWidgets.QGroupBox("Quick Settings")
        form = QtWidgets.QFormLayout(pane)
        self.slider_rot = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider_rot.setRange(10, 500)
        self.slider_rot.setValue(260)
        self.slider_rot.valueChanged.connect(self.on_rot_changed)
        form.addRow("Rotation Sensitivity", self.slider_rot)

        vbox.addWidget(self.view)
        vbox.addLayout(bar)
        vbox.addWidget(pane)

        # "About" tab
        about = QtWidgets.QWidget()
        tabs.addTab(about, "About")
        a_layout = QtWidgets.QVBoxLayout(about)
        a_layout.addWidget(QtWidgets.QLabel(
            "Detects the hand based on skin color (HSV + YCrCb).\n"
            "Rotate the globe by moving your open hand.\n"
            "Pinch gesture adjusts zoom in/out.\n\n"
            "Tip: uniform lighting and plain background improve accuracy.",
            alignment=QtCore.Qt.AlignTop))

    # Toggles mask overlay
    def on_mask_changed(self, _):
        if self.worker:
            self.worker.show_mask = self.chk_mask.isChecked()

    # Adjusts globe rotation sensitivity
    def on_rot_changed(self, v):
        if self.worker:
            self.worker.rot_sensitivity = v / 100.0

    # Handles camera toggle
    def toggle_camera(self, checked):
        if checked:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self):
        if self.worker and self.worker.running:
            return
        self.worker = CameraWorker(
            show_mask=self.chk_mask.isChecked(),
            rot_sens=self.slider_rot.value()/100.0
        )
        self.worker.frameReady.connect(self.on_frame)
        self.worker.statsReady.connect(self.on_stats)
        self.worker.error.connect(self.on_error)
        self.worker.start()
        self.btn_toggle.setText("Stop Camera")

    def stop_camera(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait(1000)
            self.worker = None
        self.btn_toggle.setText("Start Camera")

    # Updates displayed frame
    @QtCore.Slot(QtGui.QImage)
    def on_frame(self, qimg):
        self.view.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(
            self.view.width(), self.view.height(),
            QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    # Updates FPS, pinch, and zoom stats
    @QtCore.Slot(float, bool, float, float, int)
    def on_stats(self, fps, pinch, zoom, solidity, defects):
        self.lbl_fps.setText(f"FPS: {fps:.0f}")
        self.lbl_pinch.setText(f"Pinch: {'yes' if pinch else 'no'}")
        self.lbl_zoom.setText(f"Zoom: {zoom:.2f}")

    # Handles camera errors
    @QtCore.Slot(str)
    def on_error(self, msg):
        QtWidgets.QMessageBox.critical(self, "Error", msg)
        self.btn_toggle.setChecked(False)
        self.stop_camera()

    # Ensures thread closes properly on exit
    def closeEvent(self, ev: QtGui.QCloseEvent):
        self.stop_camera()
        return super().closeEvent(ev)


# Application entry point
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())

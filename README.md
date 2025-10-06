# SpaceTouch Desktop (Python 3.13 OK)
Desktop app (PySide6 + OpenCV) that detects your hand via **skin segmentation** (HSV + YCrCb) and
overlays a **globe** that you rotate by moving your hand and zoom in/out with **pinch**.

> Doesn't use MediaPipe — works with Python **3.13**.

## How to run (Windows/macOS/Linux)
```
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

python -m pip install -U pip setuptools wheel
pip install -r requirements.txt

python app.py
```

## Tips
- Good lighting and a simple background help a lot. - If detection fails, enable "Show Mask" and adjust the HSV sliders (not exposed; automatic heuristic).
- Replace `assets/earth.png` with a circular (transparent) PNG for a nicer globe.
# VigilOS

Experimental YOLOv8 + MediaPipe monitoring prototype with a Flask dashboard (`app.py`) and local webcam runner (`main.py`).

It filters pretrained YOLOv8 COCO classes (`person=0`, `bottle=39`, `fork=42`, `knife=43`, `scissors=76`) and checks upper-body crops for missing faces using MediaPipe BlazeFace across 3 consecutive frames (`face_checker.py`). It does **not** perform temporal action recognition or fight classification, and common objects (`bottle`, `fork`) will trigger alerts unless thresholds or classes are changed.

### Files

- `app.py` / `engine.py`: Flask MJPEG/JSON server (`/api/status`, `/api/logs`, `/api/process_frame`, `POST /api/control/{start,stop}`) and `DetectionEngine`
- `main.py`: OpenCV window loop with 5s pre/post ring-buffer clips
- `detector.py`, `face_checker.py`, `alert.py`, `utils.py`: YOLO wrapper, debounced face check, optional Twilio/`pywhatkit` alerting, CSV/SQLite logging

### Run & Test

```bash
pip install -r requirements.txt
python app.py
```

Run tests without a webcam:

```bash
pip install pytest
pytest -v
```

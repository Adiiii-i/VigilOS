---
title: VigilOS
emoji: 🛡️
colorFrom: red
colorTo: gray
sdk: gradio
app_port: 7860
pinned: false
---

# VigilOS (Experimental)

Real-time hazardous-object (`knife`, `scissors`, `bottle`, `fork`) and face-occlusion monitoring prototype built with YOLOv8, MediaPipe Face Detection, Flask, and OpenCV.

## Scope & Known Limitations

- **Object-based heuristic, not action recognition**: VigilOS filters pretrained YOLOv8 COCO classes (`person=0`, `bottle=39`, `fork=42`, `knife=43`, `scissors=76`) plus MediaPipe BlazeFace presence in the upper body crop. It does **not** run temporal action recognition or fight/violence classification, and common household items (`bottle`, `fork`) will trigger alerts unless tuned or replaced with a custom-trained model.
- **Face-occlusion heuristic**: Flags a person as `CONCEALED` after 3 consecutive frames without a detected face in the top 40% crop of the bounding box (`face_checker.py`). Side profiles, low light, or missing `blaze_face_short_range.tflite` disable or degrade this check.
- **Alerting**: WhatsApp alerts require Twilio credentials or an active WhatsApp Web session (`pywhatkit`). Snapshots and 10-second ring-buffer clips are saved locally under `media/` and logged to CSV/SQLite (`logs/`).

## Architecture

- `app.py`: Flask dashboard server (`/api/status`, `/api/logs`, `/api/process_frame`, `POST /api/control/start`, `POST /api/control/stop`)
- `engine.py`: Thread-safe `DetectionEngine` supporting browser-captured frame processing and optional local camera capture
- `detector.py`: `YoloViolenceDetector` wrapper with MPS/CUDA/CPU selection and COCO class filtering
- `face_checker.py`: `FaceOcclusionChecker` with 3-frame consecutive debouncing
- `utils.py`: `VideoRingBuffer`, CSV/SQLite logging, snapshot persistence
- `alert.py`: Optional Twilio / `pywhatkit` WhatsApp dispatcher

## Setup & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Run unit tests (uses synthetic frames and mocked YOLO outputs; no webcam required):

```bash
pip install pytest
pytest -v
```

## License

MIT License — see [LICENSE](LICENSE).

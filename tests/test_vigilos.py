from types import SimpleNamespace
import numpy as np
import pytest

import app as web_app
import detector as det_mod
from face_checker import CONSECUTIVE_THRESHOLD, FaceOcclusionChecker
from utils import VideoRingBuffer, append_csv, init_csv, init_db, insert_db


class _FakeBox:
    def __init__(self, cls_id: int, conf: float, xyxy: list[float]):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [np.array(xyxy, dtype=float)]


def test_detector_filters_threat_and_person_boxes(monkeypatch):
    class _FakeYOLO:
        def __init__(self, *_args, **_kwargs):
            self.names = {0: "person", 39: "bottle", 43: "knife", 99: "laptop"}

        def __call__(self, *_args, **_kwargs):
            return [
                SimpleNamespace(
                    names=self.names,
                    boxes=[
                        _FakeBox(0, 0.85, [10, 20, 110, 220]),
                        _FakeBox(43, 0.72, [50, 60, 90, 100]),
                        _FakeBox(39, 0.25, [15, 15, 45, 75]),  # below threshold
                        _FakeBox(99, 0.95, [0, 0, 50, 50]),    # non-threat class
                    ],
                )
            ]

    monkeypatch.setattr(det_mod, "YOLO", _FakeYOLO)
    detector = det_mod.YoloViolenceDetector(model_name="fake.pt", confidence_threshold=0.5)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    threats, persons = detector.detect(frame)

    assert len(persons) == 1
    assert persons[0] == (10, 20, 100, 200)
    assert len(threats) == 1
    assert threats[0][0] == "knife"
    assert threats[0][1] == pytest.approx(0.72)


def test_face_occlusion_checker_debounces_consecutive_misses():
    checker = FaceOcclusionChecker()
    checker.enabled = True
    checker._has_face = lambda _crop: False

    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    person = [(20, 20, 120, 200)]

    for _ in range(CONSECUTIVE_THRESHOLD - 1):
        assert checker.check(frame, person) == []

    # Reaches consecutive threshold on the Nth miss
    assert checker.check(frame, person) == person

    # A visible face resets the miss counter
    checker._has_face = lambda _crop: True
    assert checker.check(frame, person) == []


def test_ring_buffer_and_logging_roundtrip(tmp_path):
    buf = VideoRingBuffer(max_seconds=1, fps=3, frame_size=(64, 48))
    for i in range(5):
        buf.push(np.full((48, 64, 3), i, dtype=np.uint8))
    assert len(buf.buffer) == 3
    assert int(buf.buffer[0][0, 0, 0]) == 2

    csv_path = tmp_path / "detections.csv"
    db_path = tmp_path / "detections.db"
    init_csv(str(csv_path))
    init_db(str(db_path))
    append_csv("2026-01-01 00:00:00", "knife", 0.91, "snap.jpg", "", str(csv_path))
    insert_db("2026-01-01 00:00:00", "knife", 0.91, "snap.jpg", "", str(db_path))

    assert "knife,0.91,snap.jpg" in csv_path.read_text()


def test_flask_status_and_control_routes(monkeypatch, tmp_path):
    db_path = tmp_path / "detections.db"
    init_db(str(db_path))
    monkeypatch.setattr(web_app, "DEFAULT_DB_PATH", str(db_path))

    client = web_app.app.test_client()
    status_res = client.get("/api/status")
    assert status_res.status_code == 200
    assert status_res.get_json()["status"] == "stopped"

    # Mutating control routes require POST
    assert client.get("/api/control/start").status_code == 405
    assert client.post("/api/control/start").status_code == 200
    assert client.post("/api/control/stop").status_code == 200
    assert client.get("/api/logs").status_code == 200

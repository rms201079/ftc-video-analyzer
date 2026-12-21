from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.detector import (
    Detection,
    RobotDetector,
    compute_iou,
    filter_person_overlaps,
    load_model_card,
    merge_vertical_fragments,
    resolve_model_path,
)


class _FakeBoxes:
    def __init__(self, rows: list[tuple[float, float, float, float, float, int]]) -> None:
        if rows:
            arr = np.asarray(rows, dtype=np.float32)
            self.xyxy = arr[:, :4]
            self.conf = arr[:, 4]
            self.cls = arr[:, 5]
        else:
            self.xyxy = np.empty((0, 4), dtype=np.float32)
            self.conf = np.empty((0,), dtype=np.float32)
            self.cls = np.empty((0,), dtype=np.float32)


class _FakeResult:
    def __init__(self, rows: list[tuple[float, float, float, float, float, int]]) -> None:
        self.boxes = _FakeBoxes(rows)


class _FakeModel:
    def __init__(self, rows: list[tuple[float, float, float, float, float, int]]) -> None:
        self.rows = rows
        self.calls: list[dict] = []

    def predict(self, frame: np.ndarray, **kwargs):
        self.calls.append(kwargs)
        conf_thresh = float(kwargs.get("conf", 0.0))
        classes = kwargs.get("classes")
        filtered = [
            r
            for r in self.rows
            if r[4] >= conf_thresh and (classes is None or int(r[5]) in classes)
        ]
        return [_FakeResult(filtered)]


class TestDetectorHelpers(unittest.TestCase):
    def test_compute_iou_cases(self) -> None:
        self.assertAlmostEqual(compute_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0, places=5)
        self.assertAlmostEqual(compute_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0, places=5)
        self.assertAlmostEqual(compute_iou([0, 0, 10, 10], [5, 0, 15, 10]), 50.0 / 150.0, places=5)

    def test_resolve_model_path_prefers_onnx_then_pt_then_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            self.assertEqual(resolve_model_path(art), (None, "missing"))

            pt = art / "best.pt"
            pt.write_bytes(b"pt")
            self.assertEqual(resolve_model_path(art), (pt, "pytorch"))

            onnx = art / "best.onnx"
            onnx.write_bytes(b"onnx")
            self.assertEqual(resolve_model_path(art), (onnx, "onnx"))

    def test_load_model_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            self.assertIsNone(load_model_card(art))

            card = {"model_name": "test-yolo", "metrics": {"mAP50": 0.83}}
            (art / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
            self.assertEqual(load_model_card(art), card)

            (art / "model_card.json").write_text("{bad json", encoding="utf-8")
            self.assertIsNone(load_model_card(art))

    def test_filter_person_overlaps_removes_only_matching_false_positives(self) -> None:
        robots = [
            Detection(10, 10, 60, 110, conf=0.8),   # overlaps person strongly
            Detection(200, 100, 300, 200, conf=0.75),  # real robot, no overlap
        ]
        persons = [[12, 12, 58, 108]]
        kept = filter_person_overlaps(robots, persons, iou_thresh=0.45)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(kept[0].x1, 200.0)

    def test_merge_vertical_fragments_rail_split_and_nested(self) -> None:
        # Rail splits one robot into upper and lower fragments with a 20px Y gap
        top = Detection(1310.0, 383.0, 1450.0, 465.0, conf=0.52)
        bot = Detection(1318.0, 485.0, 1490.0, 595.0, conf=0.46)
        other_robot = Detection(470.0, 390.0, 640.0, 530.0, conf=0.90)

        merged = merge_vertical_fragments([top, bot, other_robot], pad_px=2.0, frame_shape=(1100, 1992))
        self.assertEqual(len(merged), 2)
        # Merged robot spans both fragments with 2px safety padding and max conf
        merged_r2 = [d for d in merged if d.x1 > 1000.0][0]
        self.assertAlmostEqual(merged_r2.x1, 1308.0, places=2)
        self.assertAlmostEqual(merged_r2.y1, 381.0, places=2)
        self.assertAlmostEqual(merged_r2.x2, 1492.0, places=2)
        self.assertAlmostEqual(merged_r2.y2, 597.0, places=2)
        self.assertAlmostEqual(merged_r2.conf, 0.52, places=4)

        # Two tall distinct robots stacked in perspective must NOT merge (merged aspect > 1.85)
        tall_top = Detection(500.0, 100.0, 600.0, 230.0, conf=0.80)
        tall_bot = Detection(505.0, 250.0, 605.0, 380.0, conf=0.82)
        kept_sep = merge_vertical_fragments([tall_top, tall_bot])
        self.assertEqual(len(kept_sep), 2)


class TestRobotDetector(unittest.TestCase):
    def test_missing_weights_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                RobotDetector(artifacts_dir=tmp)

    def test_onnx_load_failure_falls_back_to_pt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            (art / "best.onnx").write_bytes(b"onnx")
            (art / "best.pt").write_bytes(b"pt")

            loaded: list[tuple[str, str | None]] = []

            def fake_loader(path: Path, task: str | None = None):
                loaded.append((path.name, task))
                if path.suffix == ".onnx":
                    raise ImportError("No module named 'onnxruntime'")
                return _FakeModel([])

            det = RobotDetector(artifacts_dir=art, _model_loader=fake_loader)
            self.assertEqual(det.backend, "pytorch")
            self.assertEqual(det.model_path.name, "best.pt")
            self.assertIsNotNone(det.fallback_reason)
            self.assertIn("onnxruntime", det.fallback_reason)
            self.assertEqual(loaded, [("best.onnx", "detect"), ("best.pt", "detect")])

    def test_person_model_is_lazy_loaded_and_filters_referees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            (art / "best.pt").write_bytes(b"pt")

            primary_model = _FakeModel(
                [
                    (10, 10, 80, 150, 0.85, 0),    # referee false positive
                    (200, 200, 300, 300, 0.70, 0),  # actual robot
                    (400, 400, 480, 480, 0.25, 0),  # below default conf 0.45
                ]
            )
            person_model = _FakeModel([(12, 12, 78, 148, 0.90, 0)])
            load_calls: list[str] = []

            def fake_loader(path: Path, task: str | None = None):
                load_calls.append(path.name)
                if path.name == "best.pt":
                    return primary_model
                return person_model

            det = RobotDetector(
                artifacts_dir=art,
                conf=0.45,
                filter_persons=True,
                _model_loader=fake_loader,
            )
            # Person model must NOT load during __init__
            self.assertEqual(load_calls, ["best.pt"])

            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            no_person_filter = det.detect(frame, filter_persons=False)
            self.assertEqual(len(no_person_filter), 2)
            self.assertEqual(load_calls, ["best.pt"])

            filtered = det.detect(frame, filter_persons=True)
            self.assertEqual(len(filtered), 1)
            self.assertAlmostEqual(filtered[0].x1, 200.0)
            self.assertEqual(load_calls, ["best.pt", "yolo11n.pt"])
            self.assertEqual(person_model.calls[0]["classes"], [0])

    def test_default_detector_conf_is_0_20_and_exposes_footpoint(self) -> None:
        self.assertEqual(Detection(10, 20, 50, 90, 0.3).footpoint, (30.0, 90.0))
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            (art / "best.pt").write_bytes(b"pt")
            det = RobotDetector(
                artifacts_dir=art,
                _model_loader=lambda path, task=None: _FakeModel([]),
            )
            self.assertAlmostEqual(det.conf, 0.20, places=4)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Single object detection in image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_id: int = 0

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def footpoint(self) -> tuple[float, float]:
        """Floor-contact point ((x1 + x2) / 2, y2) for 3D-to-ground homography projection."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return self.footpoint


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union (IoU) for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a[:4])
    bx1, by1, bx2, by2 = (float(v) for v in box_b[:4])

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def resolve_model_path(
    artifacts_dir: Path | str = Path("artifacts"),
) -> tuple[Path | None, str]:
    """Resolve preferred model artifact: best.onnx first, then best.pt fallback."""
    art_dir = Path(artifacts_dir)
    onnx_path = art_dir / "best.onnx"
    pt_path = art_dir / "best.pt"
    if onnx_path.is_file():
        return onnx_path, "onnx"
    if pt_path.is_file():
        return pt_path, "pytorch"
    return None, "missing"


def load_model_card(
    artifacts_dir: Path | str = Path("artifacts"),
) -> dict[str, Any] | None:
    """Load artifacts/model_card.json if present and valid JSON."""
    card_path = Path(artifacts_dir) / "model_card.json"
    if not card_path.is_file():
        return None
    try:
        data = json.loads(card_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def filter_person_overlaps(
    robot_detections: Sequence[Detection],
    person_boxes: Sequence[Sequence[float]],
    iou_thresh: float = 0.45,
) -> list[Detection]:
    """Drop robot detections whose IoU with any detected person exceeds iou_thresh."""
    if not person_boxes:
        return list(robot_detections)
    kept: list[Detection] = []
    for det in robot_detections:
        if any(compute_iou(det.xyxy, pbox) > iou_thresh for pbox in person_boxes):
            continue
        kept.append(det)
    return kept


def _default_model_loader(path: Path, task: str | None = None) -> Any:
    from ultralytics import YOLO

    if task is not None:
        return YOLO(str(path), task=task)
    return YOLO(str(path))


class RobotDetector:
    """YOLO robot detector preferring ONNX Runtime on Mac/CPU with PyTorch fallback."""

    def __init__(
        self,
        artifacts_dir: Path | str = Path("artifacts"),
        model_path: Path | str | None = None,
        conf: float = 0.20,
        iou: float = 0.45,
        imgsz: int = 640,
        filter_persons: bool = True,
        person_iou_thresh: float = 0.45,
        person_conf: float = 0.35,
        person_model_path: Path | str = "yolo11n.pt",
        _model_loader: Callable[..., Any] | None = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.filter_persons = bool(filter_persons)
        self.person_iou_thresh = float(person_iou_thresh)
        self.person_conf = float(person_conf)
        self.person_model_path = Path(person_model_path)
        self._model_loader = _model_loader or _default_model_loader
        self._person_model: Any | None = None
        self.fallback_reason: str | None = None

        if model_path is not None:
            candidate = Path(model_path)
            if not candidate.is_file():
                raise FileNotFoundError(f"Model file not found: {candidate}")
            backend = "onnx" if candidate.suffix.lower() == ".onnx" else "pytorch"
        else:
            candidate, backend = resolve_model_path(self.artifacts_dir)
            if candidate is None:
                raise FileNotFoundError(
                    f"No trained model weights found in '{self.artifacts_dir}'. "
                    "Copy 'best.onnx' or 'best.pt' into artifacts/ and retry."
                )

        if backend == "onnx":
            try:
                self.model = self._model_loader(candidate, task="detect")
                self.model_path = candidate
                self.backend = "onnx"
            except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
                pt_fallback = self.artifacts_dir / "best.pt"
                if model_path is None and pt_fallback.is_file():
                    self.model = self._model_loader(pt_fallback, task="detect")
                    self.model_path = pt_fallback
                    self.backend = "pytorch"
                    self.fallback_reason = str(exc)
                else:
                    raise RuntimeError(
                        f"Failed to load ONNX model '{candidate}' and no best.pt fallback is available: {exc}"
                    ) from exc
        else:
            self.model = self._model_loader(candidate, task="detect")
            self.model_path = candidate
            self.backend = "pytorch"

    def _get_person_model(self) -> Any:
        if self._person_model is None:
            self._person_model = self._model_loader(self.person_model_path)
        return self._person_model

    def detect(
        self,
        frame: np.ndarray,
        conf: float | None = None,
        filter_persons: bool | None = None,
    ) -> list[Detection]:
        """Run robot detection on a BGR frame and optionally filter referee overlaps."""
        use_conf = self.conf if conf is None else float(conf)
        use_person_filter = (
            self.filter_persons if filter_persons is None else bool(filter_persons)
        )

        results = self.model.predict(
            frame,
            conf=use_conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False,
        )

        detections: list[Detection] = []
        if results and results[0].boxes is not None and len(results[0].boxes.xyxy) > 0:
            boxes = results[0].boxes.xyxy
            confs = results[0].boxes.conf
            clss = results[0].boxes.cls
            if hasattr(boxes, "cpu"):
                boxes = boxes.cpu().numpy()
                confs = confs.cpu().numpy()
                clss = clss.cpu().numpy()
            for box, score, cls_id in zip(boxes, confs, clss):
                x1, y1, x2, y2 = (float(v) for v in box)
                detections.append(
                    Detection(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        conf=float(score),
                        cls_id=int(cls_id),
                    )
                )

        if not use_person_filter or not detections:
            return detections

        person_model = self._get_person_model()
        person_results = person_model.predict(
            frame,
            conf=self.person_conf,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=[0],  # COCO class 0: person
            verbose=False,
        )

        person_boxes: list[tuple[float, float, float, float]] = []
        if (
            person_results
            and person_results[0].boxes is not None
            and len(person_results[0].boxes.xyxy) > 0
        ):
            pboxes = person_results[0].boxes.xyxy
            if hasattr(pboxes, "cpu"):
                pboxes = pboxes.cpu().numpy()
            for pbox in pboxes:
                person_boxes.append(tuple(float(v) for v in pbox[:4]))

        return filter_person_overlaps(
            detections,
            person_boxes,
            iou_thresh=self.person_iou_thresh,
        )

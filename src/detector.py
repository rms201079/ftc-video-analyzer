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


def _should_merge_vertical_fragments(
    a: Detection,
    b: Detection,
    x_overlap_thresh: float,
    max_x_center_ratio: float,
    max_y_gap_px: float,
    max_y_gap_ratio: float,
    max_merged_aspect: float,
    containment_thresh: float,
) -> bool:
    """Return True if two detections are likely rail-split or nested fragments of one robot."""
    if a.cls_id != b.cls_id:
        return False

    wa = max(0.0, a.x2 - a.x1)
    ha = max(0.0, a.y2 - a.y1)
    wb = max(0.0, b.x2 - b.x1)
    hb = max(0.0, b.y2 - b.y1)
    min_w = min(wa, wb)
    max_w = max(wa, wb)
    max_h = max(ha, hb)
    if min_w <= 0.0 or max_h <= 0.0:
        return False

    # 1. Strong horizontal alignment (same robot column)
    x_ov = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    if (x_ov / min_w) < x_overlap_thresh:
        return False
    cx_a = 0.5 * (a.x1 + a.x2)
    cx_b = 0.5 * (b.x1 + b.x2)
    if abs(cx_a - cx_b) > max_x_center_ratio * max_w:
        return False

    # 2. Containment check (e.g. high-conf top fragment nested inside full robot box)
    y_ov = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter_area = x_ov * y_ov
    min_area = min(wa * ha, wb * hb)
    if min_area > 0.0 and (inter_area / min_area) >= containment_thresh:
        return True

    # 3. Rail-split vertical gap check (small Y gap or slight overlap)
    y_gap = max(a.y1, b.y1) - min(a.y2, b.y2)
    eff_max_y_gap = max(float(max_y_gap_px), float(max_y_gap_ratio) * max_h)
    if y_gap > eff_max_y_gap:
        return False

    # Guard against merging two distinct full-height robots stacked in perspective
    merged_w = max(a.x2, b.x2) - min(a.x1, b.x1)
    merged_h = max(a.y2, b.y2) - min(a.y1, b.y1)
    if merged_w <= 0.0 or (merged_h / merged_w) > max_merged_aspect:
        return False

    min_frag_aspect = min(ha / max(wa, 1.0), hb / max(wb, 1.0))
    return min_frag_aspect <= 1.15


def merge_vertical_fragments(
    detections: Sequence[Detection],
    x_overlap_thresh: float = 0.50,
    max_x_center_ratio: float = 0.40,
    max_y_gap_px: float = 35.0,
    max_y_gap_ratio: float = 0.45,
    max_merged_aspect: float = 1.85,
    containment_thresh: float = 0.65,
    pad_px: float = 2.0,
    frame_shape: tuple[int, int] | None = None,
) -> list[Detection]:
    """Merge vertically split / rail-occluded fragments belonging to the same robot.

    When a horizontal perimeter rail splits a robot into upper/lower boxes (or produces
    a nested partial box), merges connected components into a single Detection with
    minimal safety padding ``pad_px`` (only applied to merged boxes).
    """
    n = len(detections)
    if n <= 1:
        return list(detections)

    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(i: int, j: int) -> None:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if _should_merge_vertical_fragments(
                detections[i],
                detections[j],
                x_overlap_thresh=x_overlap_thresh,
                max_x_center_ratio=max_x_center_ratio,
                max_y_gap_px=max_y_gap_px,
                max_y_gap_ratio=max_y_gap_ratio,
                max_merged_aspect=max_merged_aspect,
                containment_thresh=containment_thresh,
            ):
                _union(i, j)

    groups: dict[int, list[Detection]] = {}
    for idx, det in enumerate(detections):
        groups.setdefault(_find(idx), []).append(det)

    fh = float(frame_shape[0]) if frame_shape is not None else None
    fw = float(frame_shape[1]) if frame_shape is not None else None
    pad = max(0.0, float(pad_px))

    merged: list[Detection] = []
    for group in groups.values():
        if len(group) == 1:
            merged.append(group[0])
            continue
        x1 = min(d.x1 for d in group) - pad
        y1 = min(d.y1 for d in group) - pad
        x2 = max(d.x2 for d in group) + pad
        y2 = max(d.y2 for d in group) + pad
        if fw is not None and fh is not None:
            x1 = max(0.0, min(fw, x1))
            y1 = max(0.0, min(fh, y1))
            x2 = max(0.0, min(fw, x2))
            y2 = max(0.0, min(fh, y2))
        else:
            x1 = max(0.0, x1)
            y1 = max(0.0, y1)
        merged.append(
            Detection(
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                conf=max(d.conf for d in group),
                cls_id=group[0].cls_id,
            )
        )

    merged.sort(key=lambda d: d.conf, reverse=True)
    return merged


def select_device() -> str:
    """Select best available compute device: 'cuda', 'mps', or 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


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
        person_edge_margin_m: float = 0.25,
        person_min_aspect: float = 1.55,
        merge_fragments: bool = True,
        device: str | None = None,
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
        self.person_edge_margin_m = float(person_edge_margin_m)
        self.person_min_aspect = float(person_min_aspect)
        self.merge_fragments = bool(merge_fragments)
        self.device = select_device() if device is None else str(device)
        self._model_loader = _model_loader or _default_model_loader
        self._person_model: Any | None = None
        self.fallback_reason: str | None = None
        self.last_raw_count: int = 0
        self.last_merged_count: int = 0
        self.person_filter_calls: int = 0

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

    def _is_suspicious_perimeter_detection(
        self,
        det: Detection,
        homography: Any,
        x_m: float,
        y_m: float,
        was_clamped: bool,
    ) -> bool:
        """Return True only if a perimeter-edge detection looks like a standing human/referee.

        Inside the calibrated 3.6576m x 3.6576m FTC field, referees cannot stand during a
        match. Only detections outside/on the perimeter margin with tall human-like aspect
        ratio (``h / w >= person_min_aspect``) warrant running the secondary person YOLO.
        """
        limit = float(homography.field_size_m)
        bw = max(1.0, float(det.x2 - det.x1))
        bh = max(0.0, float(det.y2 - det.y1))
        is_tall_human_shape = (bh / bw) >= self.person_min_aspect
        if not is_tall_human_shape:
            return False
        outside_or_clamped = (
            was_clamped
            or x_m < 0.0
            or x_m > limit
            or y_m < 0.0
            or y_m > limit
        )
        if outside_or_clamped:
            return True
        edge = self.person_edge_margin_m
        return (
            x_m < edge
            or x_m > (limit - edge)
            or y_m < edge
            or y_m > (limit - edge)
        )

    def _run_person_filter(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
    ) -> list[Detection]:
        """Run secondary person-class YOLO detector and drop overlapping robot FPs."""
        if not detections:
            return []
        self.person_filter_calls += 1
        person_model = self._get_person_model()
        person_results = person_model.predict(
            frame,
            conf=self.person_conf,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=[0],  # COCO class 0: person
            device=self.device,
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

    def detect(
        self,
        frame: np.ndarray,
        conf: float | None = None,
        filter_persons: bool | None = None,
        merge_fragments: bool | None = None,
        homography: Any | None = None,
    ) -> list[Detection]:
        """Run robot detection on a BGR frame with geometric/conditional person filtering.

        When ``homography`` is provided, out-of-field detections are pruned geometrically
        via ``project_stabilized_footpoint`` and the secondary ``yolo11n.pt`` person filter
        is invoked ONLY when suspicious perimeter detections are present, eliminating
        per-frame person-model overhead on clean interior-field frames.
        """
        use_conf = self.conf if conf is None else float(conf)
        use_person_filter = (
            self.filter_persons if filter_persons is None else bool(filter_persons)
        )
        use_merge = (
            self.merge_fragments if merge_fragments is None else bool(merge_fragments)
        )

        results = self.model.predict(
            frame,
            conf=use_conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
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

        self.last_raw_count = len(detections)

        if detections and homography is not None:
            safe_interior: list[Detection] = []
            suspicious_edge: list[Detection] = []
            for det in detections:
                x_m, y_m, accepted, was_clamped = homography.project_stabilized_footpoint(
                    det.xyxy
                )
                if not accepted:
                    continue
                if use_person_filter and self._is_suspicious_perimeter_detection(
                    det, homography, x_m, y_m, was_clamped
                ):
                    suspicious_edge.append(det)
                else:
                    safe_interior.append(det)

            if suspicious_edge:
                suspicious_edge = self._run_person_filter(frame, suspicious_edge)
            detections = safe_interior + suspicious_edge
        elif use_person_filter and detections:
            detections = self._run_person_filter(frame, detections)

        if use_merge and len(detections) > 1:
            frame_shape = (int(frame.shape[0]), int(frame.shape[1])) if frame is not None and frame.ndim >= 2 else None
            detections = merge_vertical_fragments(detections, frame_shape=frame_shape)

        self.last_merged_count = len(detections)
        return detections

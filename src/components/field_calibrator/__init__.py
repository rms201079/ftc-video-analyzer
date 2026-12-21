from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import streamlit.components.v1 as components

from src.homography import FIELD_SIZE_METERS, ExclusionZone, FieldHomography

_COMPONENT_DIR = Path(__file__).resolve().parent
_component_func = components.declare_component(
    "field_calibrator",
    path=str(_COMPONENT_DIR),
)


def encode_frame_to_jpeg_base64(frame_bgr: np.ndarray, quality: int = 85) -> str:
    """Encode a BGR OpenCV frame to a JPEG base64 string for the HTML5 canvas."""
    ok, buf = cv2.imencode(
        ".jpg",
        frame_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("Failed to encode calibration frame to JPEG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def compute_exclusion_polygons_px(
    corners_px: Sequence[tuple[float, float]],
    exclusions_m: Sequence[ExclusionZone] | None,
    field_size_m: float = FIELD_SIZE_METERS,
) -> list[list[list[float]]]:
    """Unproject meter-space exclusion boxes into pixel-space 4-point polygons."""
    if not exclusions_m:
        return []
    try:
        homography = FieldHomography(corners_px, field_size_m=field_size_m)
    except ValueError:
        return []

    polygons: list[list[list[float]]] = []
    for x_min, y_min, x_max, y_max in exclusions_m:
        pts = [
            homography.unproject_point(x_min, y_min),
            homography.unproject_point(x_max, y_min),
            homography.unproject_point(x_max, y_max),
            homography.unproject_point(x_min, y_max),
        ]
        polygons.append([[round(x, 1), round(y, 1)] for x, y in pts])
    return polygons


def normalize_corners(
    raw_corners: Any,
    width: int,
    height: int,
) -> list[tuple[int, int]] | None:
    """Validate and clamp component-returned corner coordinates to image bounds."""
    if raw_corners is None or not isinstance(raw_corners, (list, tuple)):
        return None
    if len(raw_corners) != 4:
        return None

    max_x = max(0, int(width) - 1)
    max_y = max(0, int(height) - 1)
    normalized: list[tuple[int, int]] = []

    for pt in raw_corners:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return None
        try:
            fx = float(pt[0])
            fy = float(pt[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return None
        ix = max(0, min(max_x, int(round(fx))))
        iy = max(0, min(max_y, int(round(fy))))
        normalized.append((ix, iy))

    return normalized


def normalize_bbox(
    raw_bbox: Any,
    width: int,
    height: int,
    min_size_px: int = 12,
) -> tuple[int, int, int, int] | None:
    """Validate, sort (x1<x2, y1<y2), and clamp a bounding box to image bounds."""
    if raw_bbox is None or not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        vals = [float(v) for v in raw_bbox]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None

    max_x = max(0, int(width) - 1)
    max_y = max(0, int(height) - 1)
    x1 = max(0, min(max_x, int(round(min(vals[0], vals[2])))))
    y1 = max(0, min(max_y, int(round(min(vals[1], vals[3])))))
    x2 = max(0, min(max_x, int(round(max(vals[0], vals[2])))))
    y2 = max(0, min(max_y, int(round(max(vals[1], vals[3])))))

    if (x2 - x1) < min_size_px or (y2 - y1) < min_size_px:
        return None
    return (x1, y1, x2, y2)


def field_calibrator(
    frame_bgr: np.ndarray,
    corners_px: Sequence[tuple[float, float]],
    exclusions_m: Sequence[ExclusionZone] | None = None,
    field_size_m: float = FIELD_SIZE_METERS,
    mode: str = "field",
    corners_seed: str = "default",
    active_slot: str = "R1",
    initial_box: Sequence[float] | None = None,
    saved_boxes: Mapping[str, Sequence[float]] | None = None,
    box_seed: str = "default",
    key: str | None = None,
) -> dict[str, Any] | None:
    """Render a seed-guarded dual-mode HTML5 canvas for field corners & Re-ID boxes.

    All drag/resize/draw state lives 100% client-side in JS and only updates
    from Python when ``corners_seed`` or ``box_seed`` changes, eliminating
    Streamlit rerun jump-back glitches.
    """
    height, width = frame_bgr.shape[:2]
    image_b64 = encode_frame_to_jpeg_base64(frame_bgr, quality=85)
    exclusions_px = compute_exclusion_polygons_px(
        corners_px,
        exclusions_m=exclusions_m,
        field_size_m=field_size_m,
    )
    serializable_corners = [
        [int(round(float(x))), int(round(float(y)))] for x, y in corners_px
    ]
    serializable_box = (
        [int(round(float(v))) for v in initial_box[:4]]
        if initial_box is not None and len(initial_box) == 4
        else None
    )
    serializable_saved = {
        str(k): [int(round(float(v))) for v in b[:4]]
        for k, b in (saved_boxes or {}).items()
        if b is not None and len(b) == 4
    }

    raw_result = _component_func(
        mode=mode,
        image_b64=image_b64,
        img_width=int(width),
        img_height=int(height),
        corners=serializable_corners,
        corners_seed=str(corners_seed),
        exclusions_px=exclusions_px,
        active_slot=str(active_slot),
        initial_box=serializable_box,
        saved_boxes=serializable_saved,
        box_seed=str(box_seed),
        key=key,
        default=None,
    )

    if not isinstance(raw_result, dict):
        return None

    ev_type = raw_result.get("type")
    if ev_type == "field":
        norm_corners = normalize_corners(raw_result.get("corners"), width=width, height=height)
        if norm_corners is None:
            return None
        return {
            "type": "field",
            "corners": norm_corners,
            "corners_seed": raw_result.get("corners_seed"),
            "ts": raw_result.get("ts"),
        }

    if ev_type == "reid":
        norm_box = normalize_bbox(raw_result.get("bbox"), width=width, height=height)
        if norm_box is None:
            return None
        return {
            "type": "reid",
            "slot": str(raw_result.get("slot", active_slot)),
            "bbox": norm_box,
            "box_seed": raw_result.get("box_seed"),
            "ts": raw_result.get("ts"),
        }

    return None

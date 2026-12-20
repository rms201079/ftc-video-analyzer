from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any, Sequence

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


def field_calibrator(
    frame_bgr: np.ndarray,
    corners_px: Sequence[tuple[float, float]],
    exclusions_m: Sequence[ExclusionZone] | None = None,
    field_size_m: float = FIELD_SIZE_METERS,
    key: str | None = None,
) -> list[tuple[int, int]] | None:
    """Render an interactive draggable 4-corner FTC field calibrator canvas."""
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

    raw_result = _component_func(
        image_b64=image_b64,
        img_width=int(width),
        img_height=int(height),
        corners=serializable_corners,
        exclusions_px=exclusions_px,
        key=key,
        default=None,
    )
    return normalize_corners(raw_result, width=width, height=height)

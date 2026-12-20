from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

# Standard FTC field dimensions: 12 ft x 12 ft (6 x 6 tiles of 0.6096 m)
FIELD_SIZE_METERS: float = 3.6576

ExclusionZone = tuple[float, float, float, float]


def is_in_exclusion_zone(
    x_m: float,
    y_m: float,
    exclusions: Sequence[ExclusionZone] | None = None,
) -> bool:
    """Return True if (x_m, y_m) lies inside any axis-aligned exclusion box."""
    if not exclusions:
        return False
    for x_min, y_min, x_max, y_max in exclusions:
        lo_x, hi_x = (x_min, x_max) if x_min <= x_max else (x_max, x_min)
        lo_y, hi_y = (y_min, y_max) if y_min <= y_max else (y_max, y_min)
        if lo_x <= x_m <= hi_x and lo_y <= y_m <= hi_y:
            return True
    return False


class FieldHomography:
    """Maps image-space pixels to real FTC field coordinates (meters)."""

    def __init__(
        self,
        src_points: Sequence[tuple[float, float]],
        field_size_m: float = FIELD_SIZE_METERS,
    ) -> None:
        if len(src_points) != 4:
            raise ValueError(
                f"Expected exactly 4 corner points (TL, TR, BR, BL), got {len(src_points)}."
            )
        if field_size_m <= 0:
            raise ValueError(f"field_size_m must be positive, got {field_size_m}.")

        src = np.asarray(src_points, dtype=np.float32)
        if src.shape != (4, 2) or not np.all(np.isfinite(src)):
            raise ValueError("Source points must be 4 finite (x, y) pixel coordinates.")

        area = float(cv2.contourArea(src))
        if area <= 1e-3:
            raise ValueError("Source corner polygon is degenerate (area too small).")

        dst = np.array(
            [
                [0.0, 0.0],
                [field_size_m, 0.0],
                [field_size_m, field_size_m],
                [0.0, field_size_m],
            ],
            dtype=np.float32,
        )

        self.field_size_m = float(field_size_m)
        self.src_points: list[tuple[float, float]] = [
            (float(x), float(y)) for x, y in src
        ]
        self._polygon: np.ndarray = src.reshape((-1, 1, 2))
        self.matrix: np.ndarray = cv2.getPerspectiveTransform(src, dst)
        self.inv_matrix: np.ndarray = cv2.getPerspectiveTransform(dst, src)

    def project_point(self, x_px: float, y_px: float) -> tuple[float, float]:
        """Project a pixel coordinate (x_px, y_px) onto the field plane in meters."""
        pt = np.array([[[float(x_px), float(y_px)]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.matrix)
        return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])

    def unproject_point(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Project a field coordinate (x_m, y_m) in meters back into pixel space."""
        pt = np.array([[[float(x_m), float(y_m)]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.inv_matrix)
        return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])

    def is_inside_field(
        self,
        x_px: float,
        y_px: float,
        margin_px: float = 0.0,
    ) -> bool:
        """Return True if (x_px, y_px) is inside the calibrated 4-corner field polygon."""
        signed_dist = cv2.pointPolygonTest(
            self._polygon,
            (float(x_px), float(y_px)),
            measureDist=margin_px > 0.0,
        )
        if margin_px > 0.0:
            return bool(signed_dist >= -margin_px)
        return bool(signed_dist >= 0.0)

    def is_in_exclusion_zone(
        self,
        x_m: float,
        y_m: float,
        exclusions: Sequence[ExclusionZone] | None = None,
    ) -> bool:
        """Check whether a field coordinate falls inside any exclusion zone."""
        return is_in_exclusion_zone(x_m, y_m, exclusions)


def draw_calibration_overlay(
    frame_bgr: np.ndarray,
    src_points: Sequence[tuple[float, float]],
    exclusions_m: Sequence[ExclusionZone] | None = None,
    field_size_m: float = FIELD_SIZE_METERS,
) -> np.ndarray:
    """Draw the calibrated field polygon, corner markers, and optional exclusion zones."""
    canvas = frame_bgr.copy()
    pts = np.asarray(src_points, dtype=np.int32)
    if pts.shape != (4, 2):
        return canvas

    # Translucent green field fill
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], (46, 204, 113))
    cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0.0, dst=canvas)

    # Polygon outline
    cv2.polylines(canvas, [pts], isClosed=True, color=(46, 204, 113), thickness=3)

    # Optional BIOBUZZ exclusion zones projected back via inverse homography
    if exclusions_m:
        try:
            homography = FieldHomography(src_points, field_size_m=field_size_m)
            for x_min, y_min, x_max, y_max in exclusions_m:
                corners_px = np.array(
                    [
                        homography.unproject_point(x_min, y_min),
                        homography.unproject_point(x_max, y_min),
                        homography.unproject_point(x_max, y_max),
                        homography.unproject_point(x_min, y_max),
                    ],
                    dtype=np.int32,
                )
                excl_overlay = canvas.copy()
                cv2.fillPoly(excl_overlay, [corners_px], (50, 50, 230))
                cv2.addWeighted(excl_overlay, 0.25, canvas, 0.75, 0.0, dst=canvas)
                cv2.polylines(
                    canvas,
                    [corners_px],
                    isClosed=True,
                    color=(50, 50, 230),
                    thickness=2,
                )
        except ValueError:
            pass

    labels = ("1: TL", "2: TR", "3: BR", "4: BL")
    for (x, y), label in zip(pts, labels):
        cx, cy = int(x), int(y)
        cv2.circle(canvas, (cx, cy), 9, (0, 230, 118), -1)
        cv2.circle(canvas, (cx, cy), 11, (20, 20, 20), 2)
        text_x = max(8, min(canvas.shape[1] - 90, cx + 12))
        text_y = max(24, min(canvas.shape[0] - 10, cy - 10))
        cv2.putText(
            canvas,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 20, 20),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas

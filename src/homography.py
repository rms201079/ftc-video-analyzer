from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

# Standard FTC field dimensions: 12 ft x 12 ft (6 x 6 tiles of 0.6096 m)
FIELD_SIZE_METERS: float = 3.6576
# Real-world perimeter tolerance (m) so robots riding right on the wall/edge are kept
FIELD_MARGIN_M: float = 0.35

ExclusionZone = tuple[float, float, float, float]


def bbox_footpoint(bbox: Sequence[float]) -> tuple[float, float]:
    """Return floor-contact point ((x1 + x2) / 2, y2) for a [x1, y1, x2, y2] box."""
    x1, _, x2, y2 = (float(v) for v in bbox[:4])
    return ((x1 + x2) / 2.0, y2)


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

        # Record the homogeneous denominator sign at the calibrated field centroid.
        # cv2.getPerspectiveTransform normalizes H[2,2]=+1 at (0,0); when the vanishing
        # horizon lies inside the image (above the field), ground-plane points have
        # negative denominators while above-horizon points have positive denominators.
        center_x = float(np.mean(src[:, 0]))
        center_y = float(np.mean(src[:, 1]))
        center_denom = float(
            self.matrix[2, 0] * center_x
            + self.matrix[2, 1] * center_y
            + self.matrix[2, 2]
        )
        self._denom_sign: float = -1.0 if center_denom < 0.0 else 1.0

    def is_valid_ground_pixel(self, x_px: float, y_px: float) -> bool:
        """Guard against homogeneous perspective wrap-around (points above horizon)."""
        denom = float(
            self.matrix[2, 0] * float(x_px)
            + self.matrix[2, 1] * float(y_px)
            + self.matrix[2, 2]
        )
        return (denom * self._denom_sign) > 1e-6

    def project_point(self, x_px: float, y_px: float) -> tuple[float, float]:
        """Project a pixel coordinate (x_px, y_px) onto the field plane in meters."""
        pt = np.array([[[float(x_px), float(y_px)]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.matrix)
        return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])

    def project_footpoint(self, bbox: Sequence[float]) -> tuple[float, float]:
        """Project a bounding box's floor-contact footpoint ((x1 + x2) / 2, y2) into meters."""
        fx, fy = bbox_footpoint(bbox)
        return self.project_point(fx, fy)

    def unproject_point(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Project a field coordinate (x_m, y_m) in meters back into pixel space."""
        pt = np.array([[[float(x_m), float(y_m)]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.inv_matrix)
        return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])

    def is_within_field_meters(
        self,
        x_m: float,
        y_m: float,
        margin_m: float = FIELD_MARGIN_M,
    ) -> bool:
        """Return True if (x_m, y_m) is inside [-margin_m, field_size_m + margin_m]."""
        lo = -float(margin_m)
        hi = self.field_size_m + float(margin_m)
        return lo <= x_m <= hi and lo <= y_m <= hi

    def clamp_to_field(
        self,
        x_m: float,
        y_m: float,
        margin_m: float = 0.0,
    ) -> tuple[float, float]:
        """Clamp field coordinates into [-margin_m, field_size_m + margin_m]."""
        lo = -float(margin_m)
        hi = self.field_size_m + float(margin_m)
        return (
            float(max(lo, min(hi, float(x_m)))),
            float(max(lo, min(hi, float(y_m)))),
        )

    def bbox_overlaps_field(
        self,
        bbox: Sequence[float],
        margin_px: float = 0.0,
    ) -> bool:
        """Return True if any key point of bbox lies inside the calibrated field polygon."""
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        probe_points = (
            (cx, y2),
            (x1, y2),
            (x2, y2),
            (cx, cy),
            (cx, y1 + 0.75 * (y2 - y1)),
        )
        return any(self.is_inside_field(px, py, margin_px=margin_px) for px, py in probe_points)

    def project_stabilized_footpoint(
        self,
        bbox: Sequence[float],
        margin_m: float = FIELD_MARGIN_M,
        perimeter_recover_margin_m: float = 0.85,
        clamp_inside_field: bool = False,
    ) -> tuple[float, float, bool, bool]:
        """Project bbox footpoint with perimeter-occlusion stabilization.

        Returns ``(x_m, y_m, accepted, was_clamped)``:
        - Normal inside-field/margin footpoints pass through unchanged (or clamped to
          ``[0, field_size_m]`` if ``clamp_inside_field=True``).
        - When the bottom of a robot's box is temporarily cut by the perimeter rail so
          its footpoint shifts outside ``margin_m`` while the bbox still overlaps the
          calibrated field polygon, recovers the detection by clamping ``(x_m, y_m)``
          inside ``[0, field_size_m]`` instead of dropping it as out-of-field.
        """
        fx, fy = bbox_footpoint(bbox)
        if self.is_valid_ground_pixel(fx, fy):
            x_m, y_m = self.project_point(fx, fy)
            if self.is_within_field_meters(x_m, y_m, margin_m=margin_m):
                if clamp_inside_field:
                    cx_m, cy_m = self.clamp_to_field(x_m, y_m, margin_m=0.0)
                    return cx_m, cy_m, True, (cx_m != x_m or cy_m != y_m)
                return x_m, y_m, True, False

            if self.is_within_field_meters(
                x_m, y_m, margin_m=max(margin_m, perimeter_recover_margin_m)
            ) and self.bbox_overlaps_field(bbox, margin_px=4.0):
                cx_m, cy_m = self.clamp_to_field(x_m, y_m, margin_m=0.0)
                return cx_m, cy_m, True, True
            return x_m, y_m, False, False

        # Fallback if y2 itself crossed above the horizon while lower/center bbox overlaps field
        if self.bbox_overlaps_field(bbox, margin_px=0.0):
            x1, y1, x2, y2 = (float(v) for v in bbox[:4])
            cx = 0.5 * (x1 + x2)
            for py in (y2, y1 + 0.75 * (y2 - y1), 0.5 * (y1 + y2)):
                if self.is_valid_ground_pixel(cx, py):
                    x_m, y_m = self.project_point(cx, py)
                    cx_m, cy_m = self.clamp_to_field(x_m, y_m, margin_m=0.0)
                    return cx_m, cy_m, True, True
        return 0.0, 0.0, False, False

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

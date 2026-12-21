from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import cv2
import numpy as np


def classify_crop_alliance(
    crop_bgr: np.ndarray,
    min_color_ratio: float = 0.03,
    dominance_ratio: float = 1.25,
) -> str:
    """Classify a robot BGR crop as 'red', 'blue', or 'unknown' using HSV masks."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return "unknown"

    h, w = crop_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return "unknown"

    # Inset slightly to suppress carpet/border background pixels on larger crops
    if w >= 20 and h >= 20:
        pad_x = int(w * 0.15)
        pad_y = int(h * 0.10)
        roi = crop_bgr[pad_y : h - pad_y, pad_x : w - pad_x]
        if roi.size > 0:
            crop_bgr = roi

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    vivid = (sat >= 90) & (val >= 60)
    red_mask = vivid & ((hue <= 10) | (hue >= 170))
    blue_mask = vivid & (hue >= 100) & (hue <= 130)

    total_pixels = float(hsv.shape[0] * hsv.shape[1])
    red_ratio = float(np.count_nonzero(red_mask)) / total_pixels
    blue_ratio = float(np.count_nonzero(blue_mask)) / total_pixels

    if red_ratio >= min_color_ratio and red_ratio > blue_ratio * dominance_ratio:
        return "red"
    if blue_ratio >= min_color_ratio and blue_ratio > red_ratio * dominance_ratio:
        return "blue"
    return "unknown"


class AllianceRelabeler:
    """Collects HSV color votes per track_id and applies hindsight majority voting."""

    def __init__(
        self,
        sample_stride: int = 1,
        min_votes: int = 2,
        min_color_ratio: float = 0.03,
        dominance_ratio: float = 1.25,
    ) -> None:
        self.sample_stride = max(1, int(sample_stride))
        self.min_votes = max(1, int(min_votes))
        self.min_color_ratio = float(min_color_ratio)
        self.dominance_ratio = float(dominance_ratio)
        self._votes: dict[int | str, dict[str, int]] = defaultdict(
            lambda: {"red": 0, "blue": 0, "unknown": 0}
        )
        self._obs_count: dict[int | str, int] = defaultdict(int)

    def observe(
        self,
        track_id: int | str,
        frame_bgr: np.ndarray,
        bbox: Sequence[float],
        frame_idx: int | None = None,
    ) -> str:
        """Sample the robot crop for track_id and record a single-frame alliance vote."""
        tid: int | str = track_id if isinstance(track_id, str) else int(track_id)
        step = self._obs_count[tid] if frame_idx is None else int(frame_idx)
        self._obs_count[tid] += 1

        if step % self.sample_stride != 0:
            return "skipped"

        if frame_bgr is None or frame_bgr.size == 0:
            self._votes[tid]["unknown"] += 1
            return "unknown"

        fh, fw = frame_bgr.shape[:2]
        x1, y1, x2, y2 = (int(round(float(v))) for v in bbox[:4])
        cx1 = max(0, min(fw, x1))
        cy1 = max(0, min(fh, y1))
        cx2 = max(0, min(fw, x2))
        cy2 = max(0, min(fh, y2))
        if cx2 <= cx1 or cy2 <= cy1:
            self._votes[tid]["unknown"] += 1
            return "unknown"

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        label = classify_crop_alliance(
            crop,
            min_color_ratio=self.min_color_ratio,
            dominance_ratio=self.dominance_ratio,
        )
        self._votes[tid][label] += 1
        return label

    def finalize(
        self,
        track_ids: Sequence[int | str] | None = None,
    ) -> dict[int | str, dict[str, Any]]:
        """Assign each track_id a final alliance using majority voting over match history."""
        all_ids: set[int | str] = set(self._votes.keys())
        if track_ids is not None:
            all_ids.update(tid if isinstance(tid, str) else int(tid) for tid in track_ids)

        def _sort_key(tid: int | str) -> tuple[int, int | str]:
            return (0, int(tid)) if isinstance(tid, int) else (1, str(tid))

        results: dict[int | str, dict[str, Any]] = {}
        for tid in sorted(all_ids, key=_sort_key):
            counts = self._votes.get(tid, {"red": 0, "blue": 0, "unknown": 0})
            red_v = int(counts["red"])
            blue_v = int(counts["blue"])
            unk_v = int(counts["unknown"])
            informative = red_v + blue_v

            if informative < self.min_votes or red_v == blue_v:
                alliance = "unknown"
                confidence = 0.0
            elif red_v > blue_v:
                alliance = "red"
                confidence = red_v / float(informative)
            else:
                alliance = "blue"
                confidence = blue_v / float(informative)

            results[tid] = {
                "alliance": alliance,
                "red_votes": red_v,
                "blue_votes": blue_v,
                "unknown_votes": unk_v,
                "confidence": round(confidence, 4),
            }
        return results

    def reset(self) -> None:
        """Clear accumulated vote history."""
        self._votes.clear()
        self._obs_count.clear()

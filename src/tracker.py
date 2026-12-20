from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from src.detector import Detection
from src.homography import ExclusionZone, FieldHomography


@dataclass(frozen=True)
class TrackPoint:
    """Single tracked robot observation with image bbox and field coordinates."""

    frame_idx: int
    time_s: float
    x_m: float
    y_m: float
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    def to_list(self) -> list[float]:
        """Serialize as [frame_idx, time_s, x_m, y_m, x1, y1, x2, y2, conf]."""
        return [
            int(self.frame_idx),
            float(self.time_s),
            float(self.x_m),
            float(self.y_m),
            float(self.x1),
            float(self.y1),
            float(self.x2),
            float(self.y2),
            float(self.conf),
        ]


class _FilteredDetections:
    """Lightweight results-like container expected by Ultralytics BYTETracker."""

    def __init__(
        self,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

        if len(xyxy) > 0:
            xc = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
            yc = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
            w = xyxy[:, 2] - xyxy[:, 0]
            h = xyxy[:, 3] - xyxy[:, 1]
            self.xywh = np.stack([xc, yc, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)

    @classmethod
    def from_detections(cls, detections: Sequence[Detection]) -> _FilteredDetections:
        if not detections:
            return cls(
                xyxy=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
            )
        xyxy = np.asarray(
            [[d.x1, d.y1, d.x2, d.y2] for d in detections],
            dtype=np.float32,
        )
        conf = np.asarray([d.conf for d in detections], dtype=np.float32)
        cls_arr = np.asarray([d.cls_id for d in detections], dtype=np.float32)
        return cls(xyxy=xyxy, conf=conf, cls=cls_arr)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def __getitem__(self, item: object) -> _FilteredDetections:
        return _FilteredDetections(
            xyxy=self.xyxy[item],
            conf=self.conf[item],
            cls=self.cls[item],
        )


class RobotTracker:
    """Runs ByteTrack exclusively on homography-filtered in-field robot detections."""

    def __init__(
        self,
        homography: FieldHomography,
        fps: float = 30.0,
        ignore_outside_field: bool = True,
        exclusions: Sequence[ExclusionZone] | None = None,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.10,
        new_track_thresh: float | None = None,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}.")

        self.homography = homography
        self.fps = float(fps)
        self.ignore_outside_field = bool(ignore_outside_field)
        self.exclusions: list[ExclusionZone] = list(exclusions) if exclusions else []

        high_thresh = float(track_high_thresh)
        low_thresh = float(min(track_low_thresh, high_thresh * 0.5))
        new_thresh = high_thresh if new_track_thresh is None else float(new_track_thresh)

        self._tracker_args = SimpleNamespace(
            track_high_thresh=high_thresh,
            track_low_thresh=low_thresh,
            new_track_thresh=new_thresh,
            track_buffer=int(track_buffer),
            match_thresh=float(match_thresh),
            fuse_score=True,
        )
        self._tracker = BYTETracker(self._tracker_args)
        self.tracks: dict[int, list[TrackPoint]] = defaultdict(list)

    def _filter_detections(self, detections: Sequence[Detection]) -> list[Detection]:
        kept: list[Detection] = []
        for det in detections:
            xc, y2 = det.bottom_center
            if self.ignore_outside_field and not self.homography.is_inside_field(xc, y2):
                continue
            if self.exclusions:
                x_m, y_m = self.homography.project_point(xc, y2)
                if self.homography.is_in_exclusion_zone(x_m, y_m, self.exclusions):
                    continue
            kept.append(det)
        return kept

    def update(
        self,
        detections: Sequence[Detection],
        frame_idx: int,
        time_s: float | None = None,
    ) -> list[tuple[int, TrackPoint]]:
        """Filter detections via homography, update ByteTrack, and record ground coordinates."""
        timestamp = float(frame_idx / self.fps) if time_s is None else float(time_s)
        filtered = self._filter_detections(detections)
        results_wrapper = _FilteredDetections.from_detections(filtered)

        # Always advance BYTETracker even when filtered is empty so lost tracks age properly.
        tracked = self._tracker.update(results_wrapper)
        active: list[tuple[int, TrackPoint]] = []
        if tracked is None or len(tracked) == 0:
            return active

        for row in tracked:
            x1, y1, x2, y2, track_id, score = (
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                int(row[4]),
                float(row[5]),
            )
            xc = (x1 + x2) / 2.0
            x_m, y_m = self.homography.project_point(xc, y2)
            point = TrackPoint(
                frame_idx=int(frame_idx),
                time_s=timestamp,
                x_m=x_m,
                y_m=y_m,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                conf=score,
            )
            self.tracks[track_id].append(point)
            active.append((track_id, point))

        return active

    def get_history(self) -> dict[int, list[list[float]]]:
        """Return history per track_id as lists of [frame_idx, time_s, x_m, y_m, x1, y1, x2, y2, conf]."""
        return {
            tid: [pt.to_list() for pt in pts]
            for tid, pts in self.tracks.items()
        }

    def reset(self) -> None:
        """Reset ByteTrack internal state and accumulated track history."""
        self._tracker = BYTETracker(self._tracker_args)
        self.tracks.clear()

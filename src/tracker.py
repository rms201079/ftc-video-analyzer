from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

from src.detector import Detection, compute_iou
from src.homography import FIELD_MARGIN_M, ExclusionZone, FieldHomography, bbox_footpoint
from src.ocr import read_team_number
from src.reid import (
    RobotSignature,
    blend_signatures,
    compute_visual_similarity,
    extract_robot_signatures_batch,
)

SLOT_IDS: tuple[str, str, str, str] = ("R1", "R2", "B1", "B2")
SLOT_ALLIANCE: dict[str, str] = {
    "R1": "red",
    "R2": "red",
    "B1": "blue",
    "B2": "blue",
}

_UNREACHABLE_COST = 1e6
_OVERLAP_IOU_THRESH = 0.15
_OVERLAP_DIST_M = 0.55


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


class KalmanFilter2D:
    """Constant-velocity 2D Kalman filter with state [x_m, y_m, vx, vy]."""

    _H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    _I4 = np.eye(4, dtype=np.float64)

    def __init__(
        self,
        x_m: float,
        y_m: float,
        vx: float = 0.0,
        vy: float = 0.0,
        pos_std0: float = 0.15,
        vel_std0: float = 1.0,
        accel_std: float = 2.0,
        max_speed_mps: float = 4.5,
    ) -> None:
        self._pos_var0 = float(pos_std0) ** 2
        self._vel_var0 = float(vel_std0) ** 2
        self.accel_std = float(accel_std)
        self.max_speed_mps = float(max_speed_mps)
        self.x = np.array([float(x_m), float(y_m), float(vx), float(vy)], dtype=np.float64)
        self.P = np.diag([self._pos_var0, self._pos_var0, self._vel_var0, self._vel_var0]).astype(
            np.float64
        )

    def reset_state(self, x_m: float, y_m: float, vx: float = 0.0, vy: float = 0.0) -> None:
        self.x = np.array([float(x_m), float(y_m), float(vx), float(vy)], dtype=np.float64)
        self.P = np.diag([self._pos_var0, self._pos_var0, self._vel_var0, self._vel_var0]).astype(
            np.float64
        )

    def freeze_velocity(self) -> None:
        self.x[2] = 0.0
        self.x[3] = 0.0

    @property
    def position(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])

    def predict(self, dt: float, damping: float = 1.0) -> tuple[float, float]:
        dt_f = max(1e-4, float(dt))
        d = float(damping)
        F = np.array(
            [
                [1.0, 0.0, dt_f * d, 0.0],
                [0.0, 1.0, 0.0, dt_f * d],
                [0.0, 0.0, d, 0.0],
                [0.0, 0.0, 0.0, d],
            ],
            dtype=np.float64,
        )
        q = self.accel_std ** 2
        dt2 = dt_f * dt_f
        dt3 = 0.5 * dt2 * dt_f
        dt4 = 0.25 * dt2 * dt2
        Q = q * np.array(
            [
                [dt4, 0.0, dt3, 0.0],
                [0.0, dt4, 0.0, dt3],
                [dt3, 0.0, dt2, 0.0],
                [0.0, dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.x = F @ self.x
        vx, vy = _clamp_speed(float(self.x[2]), float(self.x[3]), self.max_speed_mps)
        self.x[2] = vx
        self.x[3] = vy
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0]), float(self.x[1])

    def update(
        self,
        meas_x: float,
        meas_y: float,
        meas_std_m: float = 0.05,
    ) -> tuple[float, float, float, float]:
        r = max(1e-4, float(meas_std_m)) ** 2
        R = np.array([[r, 0.0], [0.0, r]], dtype=np.float64)
        z = np.array([float(meas_x), float(meas_y)], dtype=np.float64)
        y = z - (self._H @ self.x)
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        I_KH = self._I4 - (K @ self._H)
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        vx, vy = _clamp_speed(float(self.x[2]), float(self.x[3]), self.max_speed_mps)
        self.x[2] = vx
        self.x[3] = vy
        return float(self.x[0]), float(self.x[1]), vx, vy


@dataclass
class RobotSlot:
    """Persistent state for one of the 4 fixed FTC robot slots (R1, R2, B1, B2)."""

    slot_id: str
    alliance: str
    initialized: bool = False
    enrolled: bool = False
    awaiting_first_lock: bool = False
    last_pos: tuple[float, float] | None = None
    last_seen_pos: tuple[float, float] | None = None
    velocity: tuple[float, float] = (0.0, 0.0)
    kf: KalmanFilter2D | None = None
    kf_synced_pos: tuple[float, float] | None = None
    frames_missed: int = 0
    consecutive_hits: int = 0
    pred_overlap_frames: int = 0
    pred_expired: bool = False
    last_seen_time: float | None = None
    color_votes: dict[str, int] = field(
        default_factory=lambda: {"red": 0, "blue": 0, "unknown": 0}
    )
    anchor_signature: RobotSignature | None = None
    signature: RobotSignature | None = None
    appearance_hist: np.ndarray | None = None
    last_box_size: tuple[float, float] | None = None
    last_bbox: tuple[float, float, float, float] | None = None
    stable_box_size: tuple[float, float] | None = None
    occluded_size_frames: int = 0
    ocr_votes: dict[str, float] = field(default_factory=dict)
    team_number: str | None = None
    team_confidence: float = 0.0
    last_ocr_frame: int | None = None
    needs_ocr_recheck: bool = False
    history: list[TrackPoint] = field(default_factory=list)
    predicted_history: list[TrackPoint] = field(default_factory=list)


@dataclass
class _CandidateDetection:
    det: Detection
    x_m: float
    y_m: float
    color: str
    red_score: float = 0.0
    blue_score: float = 0.0
    signature: RobotSignature | None = None
    has_image: bool = False
    ocr_team: str | None = None
    ocr_conf: float = 0.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _clamp_speed(vx: float, vy: float, max_speed: float) -> tuple[float, float]:
    speed = math.hypot(vx, vy)
    if speed > max_speed and speed > 0.0:
        scale = max_speed / speed
        return vx * scale, vy * scale
    return vx, vy


class RobotTracker:
    """Fixed-4-Slot Field Tracker (R1, R2, B1, B2) with One-Shot Visual Re-ID.

    Guarantees at most 4 robot IDs throughout an entire FTC match:
    - Accepts optional ``robot_refs`` (``{"R1": {"bbox": ..., "pos_m": ..., "signature": ...}, ...}``)
      to lock enrolled slots directly without guessing from left/right field halves.
    - Enforces Hard Alliance Lock (``red`` -> ``R1/R2``, ``blue`` -> ``B1/B2``).
    - Scores assignments in ``linear_sum_assignment`` with hybrid cost:
      ``w_dist * dist_m + w_vis * (1.0 - visual_sim)`` plus a heavy penalty when
      ``visual_sim < low_sim_thresh`` (default ``0.35``).
    - Gently adapts ``slot.signature`` as ``0.95 * anchor + 0.05 * current`` only
      outside overlaps, preserving the original enrollment reference.
    - Bounds coasting to ``max_coast_time_s`` (default ``1.5 s``) before freezing.
    """

    def __init__(
        self,
        homography: FieldHomography,
        fps: float = 30.0,
        red_side: str = "left",
        conf_thresh: float = 0.40,
        low_conf_thresh: float = 0.20,
        low_conf_max_dist_m: float = 0.85,
        ignore_outside_field: bool = True,
        field_margin_m: float = FIELD_MARGIN_M,
        exclusions: Sequence[ExclusionZone] | None = None,
        robot_refs: Mapping[str, Mapping[str, Any]] | None = None,
        init_window_frames: int = 30,
        velocity_damping: float = 0.85,
        color_mismatch_penalty_m: float = 0.75,
        max_match_dist_recent_m: float = 1.5,
        max_match_dist_lost_m: float = 2.5,
        unknown_match_dist_m: float = 0.8,
        reid_weight_m: float = 0.45,
        w_dist: float = 1.0,
        w_vis: float = 1.6,
        low_sim_thresh: float = 0.35,
        low_sim_penalty: float = 2.5,
        anchor_keep_weight: float = 0.98,
        motion_continuity_bonus: float = 0.35,
        hist_ema_alpha: float = 0.15,
        max_coast_time_s: float = 1.5,
        min_init_separation_m: float = 0.25,
        dup_iou_thresh: float = 0.50,
        dup_vis_sim_thresh: float = 0.85,
        mutex_iou_thresh: float = 0.55,
        mutex_dist_m: float = 0.25,
        pred_overlap_max_frames: int = 4,
        enable_ocr: bool = False,
        allowed_teams: Mapping[str, Sequence[str]] | Sequence[str] | None = None,
        ocr_interval: int = 15,
        ocr_overlap_cooldown: int = 12,
        ocr_min_box_w: int = 32,
        ocr_min_box_h: int = 24,
        ocr_confirm_score: float = 1.10,
        ocr_high_lock_score: float = 2.20,
        ocr_reader_fn: Callable[..., tuple[str | None, float, str]] | None = None,
        reid_interval: int = 3,
        max_speed_mps: float = 4.5,
        max_physical_speed_mps: float = 5.0,
        speed_jitter_slack_m: float = 0.15,
        velocity_ema_alpha: float = 0.45,
        size_hold_frames: int = 3,
        size_shrink_thresh: float = 0.72,
        box_size_ema_alpha: float = 0.25,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}.")
        if red_side not in ("left", "right"):
            raise ValueError(f"red_side must be 'left' or 'right', got {red_side!r}.")

        self.homography = homography
        self.fps = float(fps)
        self.red_side = red_side
        self.conf_thresh = float(conf_thresh)
        self.low_conf_thresh = float(min(low_conf_thresh, conf_thresh))
        self.low_conf_max_dist_m = float(low_conf_max_dist_m)
        self.ignore_outside_field = bool(ignore_outside_field)
        self.field_margin_m = float(field_margin_m)
        self.exclusions: list[ExclusionZone] = list(exclusions) if exclusions else []
        self._robot_refs: dict[str, dict[str, Any]] = (
            {str(k): dict(v) for k, v in robot_refs.items() if str(k) in SLOT_IDS}
            if robot_refs
            else {}
        )
        self.init_window_frames = max(0, int(init_window_frames))
        self.velocity_damping = float(velocity_damping)
        self.color_mismatch_penalty_m = float(color_mismatch_penalty_m)
        self.max_match_dist_recent_m = float(max_match_dist_recent_m)
        self.max_match_dist_lost_m = float(max_match_dist_lost_m)
        self.unknown_match_dist_m = float(unknown_match_dist_m)
        self.reid_weight_m = float(reid_weight_m)
        self.w_dist = float(w_dist)
        self.w_vis = float(max(w_vis, reid_weight_m))
        self.low_sim_thresh = float(low_sim_thresh)
        self.low_sim_penalty = float(low_sim_penalty)
        self.anchor_keep_weight = float(anchor_keep_weight)
        self.motion_continuity_bonus = float(motion_continuity_bonus)
        self.hist_ema_alpha = float(hist_ema_alpha)
        self.max_coast_time_s = float(max_coast_time_s)
        self.min_init_separation_m = float(min_init_separation_m)
        self.dup_iou_thresh = float(dup_iou_thresh)
        self.dup_vis_sim_thresh = float(dup_vis_sim_thresh)
        self.mutex_iou_thresh = float(mutex_iou_thresh)
        self.mutex_dist_m = float(mutex_dist_m)
        self.pred_overlap_max_frames = max(0, int(pred_overlap_max_frames))
        self.enable_ocr = bool(enable_ocr)
        self.allowed_teams = allowed_teams
        self.ocr_interval = max(1, int(ocr_interval))
        self.ocr_overlap_cooldown = max(1, int(ocr_overlap_cooldown))
        self.ocr_min_box_w = max(1, int(ocr_min_box_w))
        self.ocr_min_box_h = max(1, int(ocr_min_box_h))
        self.ocr_confirm_score = float(ocr_confirm_score)
        self.ocr_high_lock_score = float(ocr_high_lock_score)
        self._ocr_reader_fn = ocr_reader_fn or read_team_number
        self.reid_interval = max(1, int(reid_interval))
        self.max_speed_mps = float(max_speed_mps)
        self.max_physical_speed_mps = float(max_physical_speed_mps)
        self.speed_jitter_slack_m = float(speed_jitter_slack_m)
        self.velocity_ema_alpha = float(velocity_ema_alpha)
        self.size_hold_frames = max(0, int(size_hold_frames))
        self.size_shrink_thresh = float(size_shrink_thresh)
        self.box_size_ema_alpha = float(box_size_ema_alpha)

        self._prev_time: float | None = None
        self._processed_frames: int = 0
        self._last_overlap_ocr_frame: int | None = None
        self.edge_clamped_count: int = 0
        self.edge_dropped_count: int = 0
        self.reid_deep_frames: int = 0
        self.reid_skipped_frames: int = 0
        self.slots: dict[str, RobotSlot] = self._create_slots()
        self._apply_robot_refs()

    @staticmethod
    def _create_slots() -> dict[str, RobotSlot]:
        return {
            sid: RobotSlot(slot_id=sid, alliance=SLOT_ALLIANCE[sid])
            for sid in SLOT_IDS
        }

    def _apply_robot_refs(self) -> None:
        """Pre-populate enrolled robot slots from optional one-shot visual references."""
        for sid, ref in self._robot_refs.items():
            if sid not in self.slots:
                continue
            slot = self.slots[sid]
            sig = ref.get("signature")
            bbox = ref.get("bbox")
            pos_m = ref.get("pos_m")

            if pos_m is None and bbox is not None and len(bbox) >= 4:
                pos_m = self.homography.project_footpoint(bbox)

            if sig is None and pos_m is None:
                continue

            slot.initialized = True
            slot.enrolled = True
            slot.awaiting_first_lock = True

            if pos_m is not None:
                px_m = (float(pos_m[0]), float(pos_m[1]))
                slot.last_pos = px_m
                slot.last_seen_pos = px_m
                slot.kf = KalmanFilter2D(px_m[0], px_m[1], 0.0, 0.0, max_speed_mps=self.max_speed_mps)
                slot.kf_synced_pos = px_m

            if bbox is not None and len(bbox) >= 4:
                x1, y1, x2, y2 = (float(v) for v in bbox[:4])
                slot.last_box_size = (max(4.0, x2 - x1), max(4.0, y2 - y1))
                slot.last_bbox = (x1, y1, x2, y2)
                slot.stable_box_size = slot.last_box_size

            if sig is not None:
                slot.anchor_signature = sig
                slot.signature = sig
                slot.appearance_hist = sig.global_hsv_hist.copy()

    @property
    def tracks(self) -> dict[str, list[TrackPoint]]:
        """Always returns the exact 4 slot trajectories keyed by R1, R2, B1, B2."""
        return {sid: self.slots[sid].history for sid in SLOT_IDS}

    @property
    def initialized_count(self) -> int:
        return sum(1 for slot in self.slots.values() if slot.initialized)

    def _side_for_x(self, x_m: float) -> str:
        half_x = self.homography.field_size_m / 2.0
        on_left = x_m < half_x
        if self.red_side == "left":
            return "red" if on_left else "blue"
        return "blue" if on_left else "red"

    def _should_run_deep_reid(
        self,
        surviving: Sequence[tuple[Detection, float, float]],
        frame_idx: int | None,
        predicted: Mapping[str, tuple[float, float]] | None,
    ) -> bool:
        """Decide whether to run MobileNetV3 deep Re-ID on this frame or skip to fast HSV.

        Runs deep Re-ID on periodic refresh frames (every ``reid_interval``), on initial
        lock frames, when any two detections overlap, when a detection is contested by
        2+ active slots (``< 0.75 m``), or when a high-confidence detection appears far
        from all active slots (potential new robot / occlusion recovery).
        """
        if self.reid_interval <= 1 or frame_idx is None or not predicted:
            return True
        if (int(frame_idx) % self.reid_interval) == 0:
            return True

        active_pred_items: list[tuple[str, tuple[float, float]]] = []
        for sid, pos in predicted.items():
            slot = self.slots[sid]
            if slot.awaiting_first_lock:
                return True
            if slot.frames_missed == 0:
                active_pred_items.append((sid, pos))

        if not active_pred_items:
            return True

        n = len(surviving)
        for i in range(n):
            det_i, xm_i, ym_i = surviving[i]
            for j in range(i + 1, n):
                if compute_iou(det_i.xyxy, surviving[j][0].xyxy) >= _OVERLAP_IOU_THRESH:
                    return True
            close_slots = 0
            nearest_d = float("inf")
            for _, (px, py) in active_pred_items:
                d = math.hypot(xm_i - px, ym_i - py)
                if d < nearest_d:
                    nearest_d = d
                if d < 0.75:
                    close_slots += 1
            if close_slots >= 2:
                return True
            if det_i.conf >= self.conf_thresh and nearest_d > 0.65:
                return True

        return False

    def _is_readable_ocr_box(self, bbox: Sequence[float]) -> bool:
        bw = float(bbox[2]) - float(bbox[0])
        bh = float(bbox[3]) - float(bbox[1])
        return bw >= self.ocr_min_box_w and bh >= self.ocr_min_box_h

    def _filter_candidates(
        self,
        detections: Sequence[Detection],
        frame_bgr: np.ndarray | None,
        frame_idx: int | None = None,
        predicted: Mapping[str, tuple[float, float]] | None = None,
    ) -> list[_CandidateDetection]:
        has_image = frame_bgr is not None and frame_bgr.size > 0
        min_floor = min(self.low_conf_thresh, self.conf_thresh)
        surviving: list[tuple[Detection, float, float]] = []
        for det in detections:
            if det.conf < min_floor:
                continue
            # Strictly project floor-contact footpoint ((x1 + x2) / 2, y2) with perimeter stabilization
            if self.ignore_outside_field:
                x_m, y_m, accepted, was_clamped = self.homography.project_stabilized_footpoint(
                    det.xyxy,
                    margin_m=self.field_margin_m,
                )
                if not accepted:
                    self.edge_dropped_count += 1
                    continue
                if was_clamped:
                    self.edge_clamped_count += 1
            else:
                foot_x, foot_y = bbox_footpoint(det.xyxy)
                if not self.homography.is_valid_ground_pixel(foot_x, foot_y):
                    continue
                x_m, y_m = self.homography.project_point(foot_x, foot_y)
            if self.exclusions and self.homography.is_in_exclusion_zone(x_m, y_m, self.exclusions):
                continue
            surviving.append((det, x_m, y_m))

        if not surviving:
            return []

        if has_image:
            run_deep = self._should_run_deep_reid(surviving, frame_idx=frame_idx, predicted=predicted)
            if run_deep:
                self.reid_deep_frames += 1
            else:
                self.reid_skipped_frames += 1
            sigs = extract_robot_signatures_batch(
                frame_bgr,
                [det.xyxy for det, _, _ in surviving],
                use_deep=run_deep,
            )
        else:
            sigs = [None] * len(surviving)

        candidates: list[_CandidateDetection] = []
        for (det, x_m, y_m), sig in zip(surviving, sigs):
            if sig is not None:
                color = sig.alliance_hint
                red_score = sig.red_score
                blue_score = sig.blue_score
            else:
                color, red_score, blue_score = "unknown", 0.0, 0.0
            candidates.append(
                _CandidateDetection(
                    det=det,
                    x_m=x_m,
                    y_m=y_m,
                    color=color,
                    red_score=red_score,
                    blue_score=blue_score,
                    signature=sig,
                    has_image=has_image,
                )
            )
        return candidates

    def _deduplicate_candidates(
        self,
        candidates: Sequence[_CandidateDetection],
    ) -> list[_CandidateDetection]:
        """Merge duplicate YOLO boxes on the same robot (IoU > 0.50 and vis_sim > 0.85)."""
        if len(candidates) <= 1:
            return list(candidates)
        ordered = sorted(candidates, key=lambda c: c.det.conf, reverse=True)
        kept: list[_CandidateDetection] = []
        for cand in ordered:
            is_duplicate = False
            for existing in kept:
                if compute_iou(cand.det.xyxy, existing.det.xyxy) <= self.dup_iou_thresh:
                    continue
                if (
                    cand.color in ("red", "blue")
                    and existing.color in ("red", "blue")
                    and cand.color != existing.color
                ):
                    continue
                if cand.signature is not None and existing.signature is not None:
                    if compute_visual_similarity(cand.signature, existing.signature) > self.dup_vis_sim_thresh:
                        is_duplicate = True
                        break
            if not is_duplicate:
                kept.append(cand)
        return kept

    def _team_allowed_for_slot(self, slot: RobotSlot, team_num: str) -> bool:
        if not isinstance(self.allowed_teams, Mapping):
            return True
        own = {str(t) for t in self.allowed_teams.get(slot.alliance, ())}
        opp_alliance = "blue" if slot.alliance == "red" else "red"
        opp = {str(t) for t in self.allowed_teams.get(opp_alliance, ())}
        if team_num in opp and team_num not in own:
            return False
        return True

    def _reconcile_team_numbers(self) -> None:
        """Assign confirmed team numbers exclusively so no two slots share one number."""
        candidates: list[tuple[float, str, str, float]] = []
        for sid in SLOT_IDS:
            slot = self.slots[sid]
            total_votes = sum(slot.ocr_votes.values())
            if total_votes <= 0.0:
                continue
            for team_num, score in slot.ocr_votes.items():
                if score >= self.ocr_confirm_score and self._team_allowed_for_slot(slot, team_num):
                    conf = min(1.0, score / max(total_votes, 1e-6))
                    candidates.append((float(score), sid, str(team_num), float(conf)))

        # Greedy descending by vote weight guarantees unique assignment per team number
        candidates.sort(key=lambda item: item[0], reverse=True)
        for sid in SLOT_IDS:
            self.slots[sid].team_number = None
            self.slots[sid].team_confidence = 0.0

        used_slots: set[str] = set()
        used_teams: set[str] = set()
        for _, sid, team_num, conf in candidates:
            if sid in used_slots or team_num in used_teams:
                continue
            self.slots[sid].team_number = team_num
            self.slots[sid].team_confidence = conf
            used_slots.add(sid)
            used_teams.add(team_num)

    def _run_ocr_on_candidate(
        self,
        frame_bgr: np.ndarray,
        cand: _CandidateDetection,
    ) -> tuple[str | None, float]:
        if cand.ocr_team is not None:
            return cand.ocr_team, cand.ocr_conf
        team_num, conf, _ = self._ocr_reader_fn(
            frame_bgr,
            cand.det.xyxy,
            allowed_teams=self.allowed_teams,
        )
        if team_num is not None and conf > 0.0:
            cand.ocr_team = str(team_num)
            cand.ocr_conf = float(conf)
            return cand.ocr_team, cand.ocr_conf
        return None, 0.0

    def _ownership_score(
        self,
        slot: RobotSlot,
        cand: _CandidateDetection,
        vis_sim: float | None,
    ) -> float:
        """Compute ownership priority combining visual similarity, continuity, confidence, and OCR."""
        vis_component = vis_sim if vis_sim is not None else 0.5
        continuity = min(1.0, slot.consecutive_hits / 15.0)
        conf_component = max(0.0, min(1.0, float(cand.det.conf)))
        ocr_adj = 0.0
        if cand.ocr_team is not None and cand.ocr_conf >= 0.45:
            if slot.team_number == cand.ocr_team:
                ocr_adj = 0.45
            elif slot.team_number is not None or any(
                other.slot_id != slot.slot_id and other.team_number == cand.ocr_team
                for other in self.slots.values()
            ):
                ocr_adj = -0.45
        return 0.60 * vis_component + 0.25 * continuity + 0.15 * conf_component + ocr_adj

    def _is_blocked_by_anti_hijack(
        self,
        slot: RobotSlot,
        cand: _CandidateDetection,
        self_sim: float | None,
        initialized_slots: Sequence[RobotSlot],
    ) -> bool:
        """Prevent a coasting slot (frames_missed > 0) from stealing another active slot's robot."""
        if slot.frames_missed <= 0 or slot.awaiting_first_lock:
            return False
        if self_sim is None or cand.signature is None:
            return False
        for other in initialized_slots:
            if other.slot_id == slot.slot_id:
                continue
            if other.frames_missed > 0 or other.awaiting_first_lock:
                continue
            if other.signature is None:
                continue
            other_sim = compute_visual_similarity(other.signature, cand.signature)
            if other_sim > self_sim:
                return True
        return False

    def _resolve_mutual_exclusion(
        self,
        proposed: dict[str, tuple[int, _CandidateDetection, float | None]],
    ) -> tuple[dict[str, tuple[int, _CandidateDetection, float | None]], set[int]]:
        """Ensure no two slots claim overlapping boxes (IoU > 0.55) or centers (< 0.25m)."""
        if len(proposed) <= 1:
            return proposed, set()

        dropped_slots: set[str] = set()
        suppressed_cands: set[int] = set()
        slot_ids = list(proposed.keys())

        for i in range(len(slot_ids)):
            sid_a = slot_ids[i]
            if sid_a in dropped_slots:
                continue
            for j in range(i + 1, len(slot_ids)):
                sid_b = slot_ids[j]
                if sid_b in dropped_slots or sid_a in dropped_slots:
                    continue
                idx_a, cand_a, sim_a = proposed[sid_a]
                idx_b, cand_b, sim_b = proposed[sid_b]
                iou = compute_iou(cand_a.det.xyxy, cand_b.det.xyxy)
                dist = math.hypot(cand_a.x_m - cand_b.x_m, cand_a.y_m - cand_b.y_m)
                if iou > self.mutex_iou_thresh or dist < self.mutex_dist_m:
                    score_a = self._ownership_score(self.slots[sid_a], cand_a, sim_a)
                    score_b = self._ownership_score(self.slots[sid_b], cand_b, sim_b)
                    self.slots[sid_a].needs_ocr_recheck = True
                    self.slots[sid_b].needs_ocr_recheck = True
                    if score_a >= score_b:
                        dropped_slots.add(sid_b)
                        suppressed_cands.add(idx_b)
                    else:
                        dropped_slots.add(sid_a)
                        suppressed_cands.add(idx_a)

        kept = {sid: item for sid, item in proposed.items() if sid not in dropped_slots}
        return kept, suppressed_cands

    def _ensure_kf_synced(self, slot: RobotSlot) -> None:
        """Keep Kalman filter synced if external callers/tests mutate slot.last_pos."""
        if slot.last_pos is None:
            return
        if slot.kf is None:
            slot.kf = KalmanFilter2D(
                slot.last_pos[0],
                slot.last_pos[1],
                slot.velocity[0],
                slot.velocity[1],
                max_speed_mps=self.max_speed_mps,
            )
            slot.kf_synced_pos = slot.last_pos
        elif slot.kf_synced_pos != slot.last_pos:
            slot.kf.reset_state(
                slot.last_pos[0],
                slot.last_pos[1],
                slot.velocity[0],
                slot.velocity[1],
            )
            slot.kf_synced_pos = slot.last_pos

    def _predict_position(
        self,
        slot: RobotSlot,
        frame_dt: float,
        timestamp: float,
    ) -> tuple[float, float]:
        assert slot.last_pos is not None
        if slot.awaiting_first_lock:
            return slot.last_pos
        time_missed = (
            (timestamp - slot.last_seen_time)
            if slot.last_seen_time is not None
            else 0.0
        )
        # Stop coasting after max_coast_time_s so lost robots freeze instead of drifting
        if slot.frames_missed > 0 and time_missed > self.max_coast_time_s:
            if slot.kf is not None:
                slot.kf.freeze_velocity()
            return slot.last_pos

        self._ensure_kf_synced(slot)
        assert slot.kf is not None
        damping = self.velocity_damping if slot.frames_missed > 0 else 1.0
        px, py = slot.kf.predict(frame_dt, damping=damping)
        limit = self.homography.field_size_m
        m = self.field_margin_m
        clamped_px = _clamp(px, -m, limit + m)
        clamped_py = _clamp(py, -m, limit + m)
        slot.kf.x[0] = clamped_px
        slot.kf.x[1] = clamped_py
        return clamped_px, clamped_py

    def _is_overlapping(
        self,
        cand_idx: int,
        candidates: Sequence[_CandidateDetection],
        slot_id: str,
        slot_positions: dict[str, tuple[float, float]],
    ) -> bool:
        cand = candidates[cand_idx]
        for other_idx, other in enumerate(candidates):
            if other_idx == cand_idx:
                continue
            if compute_iou(cand.det.xyxy, other.det.xyxy) >= _OVERLAP_IOU_THRESH:
                return True
        for other_sid, pos in slot_positions.items():
            if other_sid == slot_id:
                continue
            if math.hypot(cand.x_m - pos[0], cand.y_m - pos[1]) < _OVERLAP_DIST_M:
                return True
        return False

    def _update_signature(
        self,
        slot: RobotSlot,
        sig: RobotSignature | None,
        allow_update: bool,
        det_conf: float = 1.0,
        pos_m: tuple[float, float] | None = None,
    ) -> None:
        if sig is None:
            return
        if slot.anchor_signature is None:
            slot.anchor_signature = sig
            slot.signature = sig
            slot.appearance_hist = sig.global_hsv_hist.copy()
            return
        if not allow_update:
            return
        # Freeze signature on low-confidence or perimeter plexiglas-glare frames
        if det_conf < max(0.55, self.conf_thresh):
            return
        if pos_m is not None:
            limit = self.homography.field_size_m
            px, py = pos_m
            if px < 0.20 or px > limit - 0.20 or py < 0.20 or py > limit - 0.20:
                return
        # Strongly protect the original reference signature (default 0.98 * anchor + 0.02 * current)
        sim_to_anchor = compute_visual_similarity(slot.anchor_signature, sig)
        if sim_to_anchor >= 0.60:
            blended = blend_signatures(
                slot.anchor_signature,
                sig,
                anchor_weight=self.anchor_keep_weight,
            )
            slot.signature = blended
            slot.appearance_hist = blended.global_hsv_hist.copy()

    def _stabilize_observed_box(
        self,
        slot: RobotSlot,
        det: Detection,
        filt_x: float,
        filt_y: float,
        is_init: bool,
    ) -> tuple[float, float, float, float]:
        """Prevent abrupt bbox shrinking over 1..size_hold_frames when rail-occluded."""
        x1, y1, x2, y2 = float(det.x1), float(det.y1), float(det.x2), float(det.y2)
        obs_w = max(4.0, x2 - x1)
        obs_h = max(4.0, y2 - y1)

        if is_init or slot.stable_box_size is None or self.size_hold_frames <= 0:
            slot.stable_box_size = (obs_w, obs_h)
            slot.occluded_size_frames = 0
            return x1, y1, x2, y2

        ref_w, ref_h = slot.stable_box_size
        shrunk_w = obs_w < (self.size_shrink_thresh * ref_w)
        shrunk_h = obs_h < (self.size_shrink_thresh * ref_h)

        if (shrunk_w or shrunk_h) and slot.occluded_size_frames < self.size_hold_frames:
            slot.occluded_size_frames += 1
            stab_w = ref_w if shrunk_w else obs_w
            stab_h = ref_h if shrunk_h else obs_h
            cx = 0.5 * (x1 + x2)
            nx1 = cx - 0.5 * stab_w
            nx2 = cx + 0.5 * stab_w
            if shrunk_h:
                _, pred_py = self.homography.unproject_point(filt_x, filt_y)
                if pred_py > y2 + 4.0:
                    # Bottom cut by perimeter rail: keep visible top, restore downward height
                    ny1 = y1
                    ny2 = max(y2, y1 + stab_h)
                else:
                    # Top cut: keep visible floor-contact bottom, restore upward height
                    ny2 = y2
                    ny1 = y2 - stab_h
            else:
                ny1, ny2 = y1, y2
            return nx1, ny1, nx2, ny2

        if (shrunk_w or shrunk_h) and slot.occluded_size_frames >= self.size_hold_frames:
            # Sustained smaller size beyond hold window: accept genuine perspective change
            slot.occluded_size_frames = 0
            slot.stable_box_size = (obs_w, obs_h)
            return x1, y1, x2, y2

        slot.occluded_size_frames = 0
        alpha = self.box_size_ema_alpha
        slot.stable_box_size = (
            (1.0 - alpha) * ref_w + alpha * obs_w,
            (1.0 - alpha) * ref_h + alpha * obs_h,
        )
        return x1, y1, x2, y2

    def _record_observation(
        self,
        slot: RobotSlot,
        cand: _CandidateDetection,
        frame_idx: int,
        timestamp: float,
        is_init: bool = False,
        allow_hist_update: bool = True,
    ) -> TrackPoint:
        raw_pos = (cand.x_m, cand.y_m)
        limit = self.homography.field_size_m
        m = self.field_margin_m

        if is_init or slot.awaiting_first_lock or slot.kf is None:
            slot.kf = KalmanFilter2D(
                cand.x_m,
                cand.y_m,
                0.0,
                0.0,
                max_speed_mps=self.max_speed_mps,
            )
            filt_x, filt_y = cand.x_m, cand.y_m
            slot.velocity = (0.0, 0.0)
        elif slot.last_seen_time is not None and (timestamp - slot.last_seen_time) > 1.5:
            # Long occlusion recovery: re-center filter without pulling toward stale position
            slot.kf.reset_state(cand.x_m, cand.y_m, 0.0, 0.0)
            filt_x, filt_y = cand.x_m, cand.y_m
            slot.velocity = (0.0, 0.0)
        else:
            # Higher measurement noise for low-confidence plexiglas detections
            meas_std = 0.05 if cand.det.conf >= self.conf_thresh else 0.12
            filt_x, filt_y, fvx, fvy = slot.kf.update(
                cand.x_m,
                cand.y_m,
                meas_std_m=meas_std,
            )
            filt_x = _clamp(filt_x, -m, limit + m)
            filt_y = _clamp(filt_y, -m, limit + m)
            slot.kf.x[0] = filt_x
            slot.kf.x[1] = filt_y
            slot.velocity = (fvx, fvy)

        filt_pos = (filt_x, filt_y)
        slot.initialized = True
        slot.awaiting_first_lock = False
        slot.last_pos = filt_pos
        slot.kf_synced_pos = filt_pos
        slot.last_seen_pos = raw_pos
        slot.last_seen_time = timestamp
        slot.frames_missed = 0
        slot.pred_overlap_frames = 0
        slot.pred_expired = False
        slot.consecutive_hits += 1
        slot.color_votes[cand.color] = slot.color_votes.get(cand.color, 0) + 1
        sx1, sy1, sx2, sy2 = self._stabilize_observed_box(
            slot,
            cand.det,
            filt_x=filt_x,
            filt_y=filt_y,
            is_init=is_init,
        )
        slot.last_box_size = (
            max(4.0, float(sx2 - sx1)),
            max(4.0, float(sy2 - sy1)),
        )
        slot.last_bbox = (float(sx1), float(sy1), float(sx2), float(sy2))
        self._update_signature(
            slot,
            cand.signature,
            allow_update=allow_hist_update,
            det_conf=cand.det.conf,
            pos_m=filt_pos,
        )

        pt = TrackPoint(
            frame_idx=int(frame_idx),
            time_s=timestamp,
            x_m=filt_x,
            y_m=filt_y,
            x1=float(sx1),
            y1=float(sy1),
            x2=float(sx2),
            y2=float(sy2),
            conf=float(cand.det.conf),
        )
        slot.history.append(pt)
        return pt

    def _is_far_from_active(
        self,
        cand: _CandidateDetection,
        active_positions: Sequence[tuple[float, float]],
    ) -> bool:
        for px, py in active_positions:
            if math.hypot(cand.x_m - px, cand.y_m - py) < self.min_init_separation_m:
                return False
        return True

    def _initialize_slots(
        self,
        unmatched: Sequence[_CandidateDetection],
        frame_idx: int,
        timestamp: float,
    ) -> list[tuple[str, TrackPoint]]:
        free_red = [
            self.slots[sid] for sid in ("R1", "R2") if not self.slots[sid].initialized
        ]
        free_blue = [
            self.slots[sid] for sid in ("B1", "B2") if not self.slots[sid].initialized
        ]
        if not unmatched or (not free_red and not free_blue):
            return []

        active_positions: list[tuple[float, float]] = [
            slot.last_pos
            for slot in self.slots.values()
            if slot.initialized and slot.last_pos is not None
        ]

        red_candidates: list[_CandidateDetection] = []
        blue_candidates: list[_CandidateDetection] = []

        for cand in unmatched:
            # Initialization strictly requires high confidence (>= conf_thresh, default 0.40)
            if cand.det.conf < self.conf_thresh:
                continue
            if not self._is_far_from_active(cand, active_positions):
                continue
            # Hard Alliance Lock even during initialization fallback
            if cand.color == "red":
                target_alliance = "red"
            elif cand.color == "blue":
                target_alliance = "blue"
            else:
                target_alliance = self._side_for_x(cand.x_m)

            if target_alliance == "red":
                red_candidates.append(cand)
            else:
                blue_candidates.append(cand)

        red_candidates.sort(key=lambda c: (c.y_m, c.x_m))
        blue_candidates.sort(key=lambda c: (c.y_m, c.x_m))

        newly_active: list[tuple[str, TrackPoint]] = []
        for slot_pool, cand_pool in ((free_red, red_candidates), (free_blue, blue_candidates)):
            slot_iter = iter(slot_pool)
            current_slot = next(slot_iter, None)
            for cand in cand_pool:
                if current_slot is None:
                    break
                if not self._is_far_from_active(cand, active_positions):
                    continue
                pt = self._record_observation(
                    current_slot,
                    cand,
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    is_init=True,
                    allow_hist_update=True,
                )
                active_positions.append((cand.x_m, cand.y_m))
                newly_active.append((current_slot.slot_id, pt))
                current_slot = next(slot_iter, None)

        return newly_active

    def update(
        self,
        detections: Sequence[Detection],
        frame_idx: int,
        time_s: float | None = None,
        frame_bgr: np.ndarray | None = None,
    ) -> list[tuple[str, TrackPoint]]:
        """Update the 4 fixed slots using enrolled refs, Hard Alliance Lock, and hybrid cost."""
        timestamp = float(frame_idx / self.fps) if time_s is None else float(time_s)
        if self._prev_time is not None and timestamp > self._prev_time:
            frame_dt = timestamp - self._prev_time
        else:
            frame_dt = 1.0 / self.fps
        self._prev_time = timestamp
        self._processed_frames += 1

        initialized_slots = [
            self.slots[sid]
            for sid in SLOT_IDS
            if self.slots[sid].initialized and self.slots[sid].last_pos is not None
        ]

        predicted: dict[str, tuple[float, float]] = {
            slot.slot_id: self._predict_position(slot, frame_dt, timestamp)
            for slot in initialized_slots
        }

        candidates = self._deduplicate_candidates(
            self._filter_candidates(
                detections,
                frame_bgr=frame_bgr,
                frame_idx=frame_idx,
                predicted=predicted,
            )
        )

        matched_slot_ids: set[str] = set()
        matched_cand_idxs: set[int] = set()
        suppressed_cand_idxs: set[int] = set()
        active: list[tuple[str, TrackPoint]] = []

        if initialized_slots and candidates:
            # Throttled pre-assignment OCR strictly for genuinely contested same-alliance / ambiguous detections
            overlap_cooldown_ok = (
                self._last_overlap_ocr_frame is None
                or (int(frame_idx) - self._last_overlap_ocr_frame) >= self.ocr_overlap_cooldown
            )
            if (
                self.enable_ocr
                and overlap_cooldown_ok
                and frame_bgr is not None
                and frame_bgr.size > 0
                and any(s.team_number is not None for s in initialized_slots)
            ):
                active_slots = [
                    s for s in initialized_slots
                    if not s.awaiting_first_lock and s.frames_missed <= 15
                ]
                fired_overlap_ocr = False
                for c_idx, cand in enumerate(candidates):
                    if not self._is_readable_ocr_box(cand.det.xyxy):
                        continue
                    nearby_active = [
                        s for s in active_slots
                        if math.hypot(cand.x_m - predicted[s.slot_id][0], cand.y_m - predicted[s.slot_id][1]) < 0.75
                    ]
                    # Only run OCR if at least one nearby slot has a confirmed team number
                    # AND two compatible nearby slots compete for this candidate
                    if len(nearby_active) >= 2 and any(s.team_number is not None for s in nearby_active):
                        compatible = [
                            s for s in nearby_active
                            if cand.color not in ("red", "blue") or s.alliance == cand.color
                        ]
                        if len(compatible) >= 2:
                            self._run_ocr_on_candidate(frame_bgr, cand)
                            fired_overlap_ocr = True
                if fired_overlap_ocr:
                    self._last_overlap_ocr_frame = int(frame_idx)

            num_slots = len(initialized_slots)
            num_cands = len(candidates)
            cost_matrix = np.full((num_slots, num_cands), _UNREACHABLE_COST, dtype=np.float64)
            dist_matrix = np.zeros((num_slots, num_cands), dtype=np.float64)
            gate_matrix = np.zeros((num_slots, num_cands), dtype=np.float64)
            sim_matrix: list[list[float | None]] = [
                [None for _ in range(num_cands)] for _ in range(num_slots)
            ]
            allowed_matrix = np.zeros((num_slots, num_cands), dtype=bool)
            full_field_gate = max(self.max_match_dist_lost_m, self.homography.field_size_m * 1.6)

            for r, slot in enumerate(initialized_slots):
                pred_x, pred_y = predicted[slot.slot_id]
                time_missed = (
                    (timestamp - slot.last_seen_time)
                    if slot.last_seen_time is not None
                    else 0.0
                )
                base_gate = (
                    full_field_gate
                    if slot.awaiting_first_lock
                    else (
                        self.max_match_dist_lost_m
                        if (time_missed > 1.0 or slot.pred_expired)
                        else self.max_match_dist_recent_m
                    )
                )

                for c, cand in enumerate(candidates):
                    dist = math.hypot(cand.x_m - pred_x, cand.y_m - pred_y)
                    dist_matrix[r, c] = dist

                    # Strict Hard Alliance Lock (respecting enrolled reference override if user explicitly set it)
                    if cand.color in ("red", "blue") and cand.color != slot.alliance:
                        ref_hint = (
                            slot.anchor_signature.alliance_hint
                            if slot.enrolled and slot.anchor_signature is not None
                            else None
                        )
                        if ref_hint != cand.color:
                            continue

                    vis_sim: float | None = None
                    if slot.signature is not None and cand.signature is not None:
                        sim_curr = compute_visual_similarity(slot.signature, cand.signature)
                        if slot.anchor_signature is not None:
                            sim_anchor = compute_visual_similarity(slot.anchor_signature, cand.signature)
                            vis_sim = 0.70 * sim_anchor + 0.30 * sim_curr
                        else:
                            vis_sim = sim_curr
                        sim_matrix[r][c] = vis_sim

                    # Dual-confidence hysteresis: weak plexiglas dets (0.20..0.40) only near active/coasting slot
                    if cand.det.conf < self.conf_thresh:
                        if slot.awaiting_first_lock or dist > self.low_conf_max_dist_m:
                            continue

                    # Physical speed gating: FTC robots cannot teleport (> 5.0 m/s -> forbidden).
                    # Exception: if the box still strongly overlaps slot.last_bbox (IoU >= 0.35)
                    # on an immediately consecutive frame, the apparent footpoint jump is from
                    # a perimeter rail slicing the bottom of the box, not teleportation.
                    if (
                        not slot.awaiting_first_lock
                        and slot.last_seen_time is not None
                        and slot.last_seen_pos is not None
                    ):
                        same_box_rail_cut = (
                            slot.frames_missed <= 2
                            and slot.last_bbox is not None
                            and compute_iou(cand.det.xyxy, slot.last_bbox) >= 0.35
                        )
                        if not same_box_rail_cut:
                            dt_seen = max(frame_dt, timestamp - slot.last_seen_time)
                            dist_last = math.hypot(
                                cand.x_m - slot.last_seen_pos[0],
                                cand.y_m - slot.last_seen_pos[1],
                            )
                            eff_speed_last = max(0.0, dist_last - self.speed_jitter_slack_m) / dt_seen
                            eff_speed_pred = max(0.0, dist - self.speed_jitter_slack_m) / dt_seen
                            if (
                                eff_speed_last > self.max_physical_speed_mps
                                or eff_speed_pred > self.max_physical_speed_mps
                            ):
                                continue

                    # Anti-hijack: coasting slot cannot steal a detection that looks more like an active slot
                    if self._is_blocked_by_anti_hijack(slot, cand, vis_sim, initialized_slots):
                        continue

                    if (
                        not slot.awaiting_first_lock
                        and cand.has_image
                        and cand.color == "unknown"
                        and (vis_sim is None or vis_sim < 0.55)
                    ):
                        eff_gate = self.unknown_match_dist_m
                    else:
                        eff_gate = base_gate
                    gate_matrix[r, c] = eff_gate

                    if dist > eff_gate:
                        continue

                    allowed_matrix[r, c] = True
                    if vis_sim is not None:
                        if slot.awaiting_first_lock:
                            cost = 0.35 * dist + 1.8 * (1.0 - vis_sim)
                        else:
                            cost = self.w_dist * dist + self.w_vis * (1.0 - vis_sim)
                        if vis_sim < self.low_sim_thresh:
                            cost += self.low_sim_penalty
                    else:
                        cost = self.w_dist * dist

                    # Motion continuity bonus/penalty along an actual moving predicted trajectory
                    if not slot.awaiting_first_lock:
                        v_mag = math.hypot(slot.velocity[0], slot.velocity[1])
                        if v_mag >= 0.25 and dist < 0.35:
                            cost -= self.motion_continuity_bonus * (1.0 - dist / 0.35)
                        elif (
                            slot.frames_missed == 0
                            and slot.last_seen_pos is not None
                            and v_mag >= 0.40
                        ):
                            mx = cand.x_m - slot.last_seen_pos[0]
                            my = cand.y_m - slot.last_seen_pos[1]
                            m_mag = math.hypot(mx, my)
                            if m_mag > 1e-3:
                                cos_theta = (mx * slot.velocity[0] + my * slot.velocity[1]) / (m_mag * v_mag)
                                if cos_theta < -0.5:
                                    cost += 0.45

                    # OCR ID-switch protection: strong bonus/penalty when contested read is confident
                    if cand.ocr_team is not None and cand.ocr_conf >= 0.45:
                        if slot.team_number == cand.ocr_team:
                            cost -= 1.5
                        elif slot.team_number is not None or any(
                            other.slot_id != slot.slot_id and other.team_number == cand.ocr_team
                            for other in initialized_slots
                        ):
                            cost += 3.0

                    cost_matrix[r, c] = max(0.0, cost)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            proposed: dict[str, tuple[int, _CandidateDetection, float | None]] = {}
            for r, c in zip(row_ind, col_ind):
                if not allowed_matrix[r, c] or dist_matrix[r, c] > gate_matrix[r, c]:
                    continue
                slot = initialized_slots[r]
                cand = candidates[c]
                vis_sim = sim_matrix[r][c]
                if (
                    slot.awaiting_first_lock
                    and vis_sim is not None
                    and vis_sim < 0.25
                ):
                    continue
                proposed[slot.slot_id] = (int(c), cand, vis_sim)

            # Post-assignment Mutual Exclusion: at most one slot may occupy the same robot
            resolved, suppressed_cand_idxs = self._resolve_mutual_exclusion(proposed)
            ocr_updated = False
            for sid, (c_idx, cand, _) in resolved.items():
                slot = self.slots[sid]
                was_coasting = slot.frames_missed > 0
                overlapping = self._is_overlapping(
                    c_idx, candidates, slot.slot_id, predicted
                )
                if overlapping:
                    slot.needs_ocr_recheck = True
                pt = self._record_observation(
                    slot,
                    cand,
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    is_init=False,
                    allow_hist_update=not overlapping,
                )
                matched_slot_ids.add(slot.slot_id)
                matched_cand_idxs.add(c_idx)
                active.append((slot.slot_id, pt))

                # Throttled OCR voting on clean non-overlapping frames with confirmed-slot lock & cooldown
                if self.enable_ocr and frame_bgr is not None and frame_bgr.size > 0 and not overlapping:
                    high_locked = (
                        slot.team_number is not None
                        and slot.ocr_votes.get(slot.team_number, 0.0) >= self.ocr_high_lock_score
                    )
                    interval_due = (
                        slot.last_ocr_frame is None
                        or (int(frame_idx) - slot.last_ocr_frame) >= self.ocr_interval
                    )
                    if cand.ocr_team is not None:
                        if self._team_allowed_for_slot(slot, cand.ocr_team):
                            slot.ocr_votes[cand.ocr_team] = (
                                slot.ocr_votes.get(cand.ocr_team, 0.0) + cand.ocr_conf
                            )
                            ocr_updated = True
                        slot.last_ocr_frame = int(frame_idx)
                        slot.needs_ocr_recheck = False
                    elif interval_due and self._is_readable_ocr_box(cand.det.xyxy) and (
                        not high_locked or was_coasting
                    ):
                        team_num, ocr_conf = self._run_ocr_on_candidate(frame_bgr, cand)
                        if team_num is not None and self._team_allowed_for_slot(slot, team_num):
                            slot.ocr_votes[team_num] = slot.ocr_votes.get(team_num, 0.0) + ocr_conf
                            ocr_updated = True
                        slot.last_ocr_frame = int(frame_idx)
                        slot.needs_ocr_recheck = False

            if ocr_updated:
                self._reconcile_team_numbers()

        # Unmatched initialized slots coast up to max_coast_time_s (1.5s), then freeze.
        # Anti-duplication repulsion: if an active real slot strongly covers a coasting [PRED]
        # slot (IoU >= mutex_iou_thresh or dist < mutex_dist_m) for > pred_overlap_max_frames,
        # expire the stuck prediction so the two slots do not stay glued on the same robot.
        for slot in initialized_slots:
            if slot.slot_id in matched_slot_ids or slot.awaiting_first_lock:
                continue
            slot.frames_missed += 1
            slot.consecutive_hits = 0
            time_missed = (
                (timestamp - slot.last_seen_time)
                if slot.last_seen_time is not None
                else 0.0
            )
            if time_missed > self.max_coast_time_s or slot.pred_expired:
                slot.velocity = (0.0, 0.0)
                if slot.kf is not None:
                    slot.kf.freeze_velocity()
                continue

            pred_x_m, pred_y_m = predicted[slot.slot_id]
            slot.last_pos = (pred_x_m, pred_y_m)
            slot.kf_synced_pos = slot.last_pos
            slot.velocity = slot.kf.velocity if slot.kf is not None else (0.0, 0.0)
            if slot.last_box_size is not None:
                px, py = self.homography.unproject_point(pred_x_m, pred_y_m)
                bw, bh = slot.last_box_size
                pred_box = (px - bw / 2.0, py - bh, px + bw / 2.0, py)

                overlapped_by_active = any(
                    compute_iou(pred_box, (act_pt.x1, act_pt.y1, act_pt.x2, act_pt.y2)) >= self.mutex_iou_thresh
                    or math.hypot(pred_x_m - act_pt.x_m, pred_y_m - act_pt.y_m) < self.mutex_dist_m
                    for _, act_pt in active
                )
                if overlapped_by_active:
                    slot.pred_overlap_frames += 1
                    if slot.pred_overlap_frames > self.pred_overlap_max_frames:
                        slot.pred_expired = True
                        slot.velocity = (0.0, 0.0)
                        if slot.kf is not None:
                            slot.kf.freeze_velocity()
                        continue
                else:
                    slot.pred_overlap_frames = 0

                slot.predicted_history.append(
                    TrackPoint(
                        frame_idx=int(frame_idx),
                        time_s=timestamp,
                        x_m=pred_x_m,
                        y_m=pred_y_m,
                        x1=pred_box[0],
                        y1=pred_box[1],
                        x2=pred_box[2],
                        y2=pred_box[3],
                        conf=-1.0,
                    )
                )

        # Initialize any still-unenrolled slots from unmatched & non-suppressed detections
        matched_boxes = [
            (pt.x1, pt.y1, pt.x2, pt.y2) for _, pt in active
        ]
        unmatched_cands = [
            cand
            for idx, cand in enumerate(candidates)
            if idx not in matched_cand_idxs
            and idx not in suppressed_cand_idxs
            and all(compute_iou(cand.det.xyxy, mbox) <= self.mutex_iou_thresh for mbox in matched_boxes)
        ]
        if unmatched_cands:
            newly_init = self._initialize_slots(unmatched_cands, frame_idx=frame_idx, timestamp=timestamp)
            if self.enable_ocr and frame_bgr is not None and frame_bgr.size > 0 and newly_init:
                ocr_init_updated = False
                for sid, pt in newly_init:
                    slot = self.slots[sid]
                    init_box = (pt.x1, pt.y1, pt.x2, pt.y2)
                    if not self._is_readable_ocr_box(init_box):
                        continue
                    team_num, ocr_conf, _ = self._ocr_reader_fn(
                        frame_bgr,
                        init_box,
                        allowed_teams=self.allowed_teams,
                    )
                    if team_num is not None and ocr_conf > 0.0 and self._team_allowed_for_slot(slot, str(team_num)):
                        slot.ocr_votes[str(team_num)] = (
                            slot.ocr_votes.get(str(team_num), 0.0) + float(ocr_conf)
                        )
                        ocr_init_updated = True
                    slot.last_ocr_frame = int(frame_idx)
                if ocr_init_updated:
                    self._reconcile_team_numbers()
            active.extend(newly_init)

        order = {sid: idx for idx, sid in enumerate(SLOT_IDS)}
        active.sort(key=lambda item: order[item[0]])
        return active

    def get_history(self) -> dict[str, list[list[float]]]:
        """Return history for the exact 4 fixed slots (R1, R2, B1, B2)."""
        return {
            sid: [pt.to_list() for pt in self.slots[sid].history]
            for sid in SLOT_IDS
        }

    def get_predicted_history(self) -> dict[str, list[list[float]]]:
        """Return coasted [PRED] observations recorded on missed frames per slot."""
        return {
            sid: [pt.to_list() for pt in self.slots[sid].predicted_history]
            for sid in SLOT_IDS
        }

    def get_alliances(self) -> dict[str, dict[str, Any]]:
        """Return alliance label and HSV vote breakdown for all 4 fixed slots."""
        alliances: dict[str, dict[str, Any]] = {}
        for sid in SLOT_IDS:
            slot = self.slots[sid]
            red_v = int(slot.color_votes.get("red", 0))
            blue_v = int(slot.color_votes.get("blue", 0))
            unk_v = int(slot.color_votes.get("unknown", 0))
            informative = red_v + blue_v
            if informative > 0:
                matching = red_v if slot.alliance == "red" else blue_v
                confidence = matching / float(informative)
            else:
                confidence = 0.0
            alliances[sid] = {
                "alliance": slot.alliance,
                "red_votes": red_v,
                "blue_votes": blue_v,
                "unknown_votes": unk_v,
                "confidence": round(confidence, 4),
            }
        return alliances

    def get_team_numbers(self) -> dict[str, dict[str, Any]]:
        """Return confirmed team number, confidence, votes, and display label per slot."""
        result: dict[str, dict[str, Any]] = {}
        for sid in SLOT_IDS:
            slot = self.slots[sid]
            label = f"{sid} #{slot.team_number}" if slot.team_number else sid
            result[sid] = {
                "team_number": slot.team_number,
                "confidence": round(float(slot.team_confidence), 4),
                "votes": {k: round(float(v), 3) for k, v in slot.ocr_votes.items()},
                "display_label": label,
            }
        return result

    def reset(self) -> None:
        """Reset all 4 fixed slots and re-apply any enrolled robot references."""
        self._prev_time = None
        self._processed_frames = 0
        self._last_overlap_ocr_frame = None
        self.edge_clamped_count = 0
        self.edge_dropped_count = 0
        self.reid_deep_frames = 0
        self.reid_skipped_frames = 0
        self.slots = self._create_slots()
        self._apply_robot_refs()


def smooth_and_repair_tracks(
    tracker_history: Mapping[int | str, Sequence[Sequence[float]]],
    fps: float = 30.0,
    min_gap_frames: int = 2,
    max_gap_frames: int = 45,
    max_spike_speed_mps: float = 5.5,
    frame_stride: int = 1,
    smooth_window: int = 5,
) -> dict[Any, list[list[float]]]:
    """Global offline track repair: spike removal, occlusion gap filling, and smoothing.

    Preserves 10-element rows ``[frame_idx, time_s, x_m, y_m, x1, y1, x2, y2, conf, is_interp]``
    where ``is_interp == 1`` marks linearly interpolated gap-filled samples so analytics
    and replay visualization can distinguish real vs. interpolated coverage.
    """
    eff_fps = float(fps) if fps > 0 else 30.0
    step = max(1, int(frame_stride))
    repaired: dict[Any, list[list[float]]] = {}

    for sid, rows in tracker_history.items():
        if not rows:
            repaired[sid] = []
            continue

        # Sort by frame_idx and deduplicate identical frame indices keeping highest conf
        by_frame: dict[int, list[float]] = {}
        for r in rows:
            fidx = int(r[0])
            conf = float(r[8])
            is_interp = 1 if (len(r) >= 10 and bool(r[9])) else 0
            row10 = [
                fidx,
                float(r[1]),
                float(r[2]),
                float(r[3]),
                float(r[4]),
                float(r[5]),
                float(r[6]),
                float(r[7]),
                conf,
                is_interp,
            ]
            existing = by_frame.get(fidx)
            if existing is None or conf > existing[8]:
                by_frame[fidx] = row10

        clean = [by_frame[k] for k in sorted(by_frame.keys())]

        # 1. Remove isolated 1-frame impossible-speed spikes (> max_spike_speed_mps)
        for i in range(1, len(clean) - 1):
            a = clean[i - 1]
            cur = clean[i]
            b = clean[i + 1]
            dt_prev = cur[1] - a[1]
            dt_next = b[1] - cur[1]
            dt_span = b[1] - a[1]
            if 0.0 < dt_prev <= 1.0 and 0.0 < dt_next <= 1.0 and dt_span > 0.0:
                v_in = math.hypot(cur[2] - a[2], cur[3] - a[3]) / dt_prev
                v_out = math.hypot(b[2] - cur[2], b[3] - cur[3]) / dt_next
                v_bridge = math.hypot(b[2] - a[2], b[3] - a[3]) / dt_span
                if (
                    v_in > max_spike_speed_mps
                    and v_out > max_spike_speed_mps
                    and v_bridge <= max_spike_speed_mps
                ):
                    alpha = dt_prev / dt_span
                    for col in (2, 3, 4, 5, 6, 7):
                        cur[col] = a[col] + alpha * (b[col] - a[col])

        # 2. Remove isolated 2-frame impossible-speed spikes
        for i in range(1, len(clean) - 3):
            a = clean[i - 1]
            p1 = clean[i]
            p2 = clean[i + 1]
            b = clean[i + 2]
            dt_span = b[1] - a[1]
            if 0.0 < dt_span <= 1.5:
                dt_in = p1[1] - a[1]
                dt_out = b[1] - p2[1]
                if dt_in > 0.0 and dt_out > 0.0:
                    v_in = math.hypot(p1[2] - a[2], p1[3] - a[3]) / dt_in
                    v_out = math.hypot(b[2] - p2[2], b[3] - p2[3]) / dt_out
                    v_bridge = math.hypot(b[2] - a[2], b[3] - a[3]) / dt_span
                    if (
                        v_in > max_spike_speed_mps
                        and v_out > max_spike_speed_mps
                        and v_bridge <= max_spike_speed_mps
                    ):
                        a1 = dt_in / dt_span
                        a2 = (p2[1] - a[1]) / dt_span
                        for col in (2, 3, 4, 5, 6, 7):
                            p1[col] = a[col] + a1 * (b[col] - a[col])
                            p2[col] = a[col] + a2 * (b[col] - a[col])

        # 3. Linear gap filling for short/medium occlusions (min_gap_frames..max_gap_frames)
        filled: list[list[float]] = []
        for idx in range(len(clean) - 1):
            ra = clean[idx]
            rb = clean[idx + 1]
            filled.append(ra)
            f_a = int(ra[0])
            f_b = int(rb[0])
            frame_diff = f_b - f_a
            missed_frames = frame_diff - step
            if min_gap_frames <= missed_frames <= max_gap_frames and frame_diff > step:
                dt_gap = (rb[1] - ra[1]) if (rb[1] - ra[1]) > 0.0 else (frame_diff / eff_fps)
                bridge_speed = math.hypot(rb[2] - ra[2], rb[3] - ra[3]) / max(dt_gap, 1e-6)
                if bridge_speed <= max_spike_speed_mps:
                    for f_mid in range(f_a + step, f_b, step):
                        alpha = (f_mid - f_a) / float(frame_diff)
                        filled.append(
                            [
                                int(f_mid),
                                ra[1] + alpha * (rb[1] - ra[1]),
                                ra[2] + alpha * (rb[2] - ra[2]),
                                ra[3] + alpha * (rb[3] - ra[3]),
                                ra[4] + alpha * (rb[4] - ra[4]),
                                ra[5] + alpha * (rb[5] - ra[5]),
                                ra[6] + alpha * (rb[6] - ra[6]),
                                ra[7] + alpha * (rb[7] - ra[7]),
                                ra[8] + alpha * (rb[8] - ra[8]),
                                1,
                            ]
                        )
        filled.append(clean[-1])

        # 4. Contiguous-segment linear Savitzky-Golay smoothing on (x_m, y_m)
        if smooth_window >= 3 and len(filled) >= 3:
            run_start = 0
            for k in range(1, len(filled) + 1):
                end_of_run = (k == len(filled)) or ((int(filled[k][0]) - int(filled[k - 1][0])) > step * 2)
                if not end_of_run:
                    continue
                run_len = k - run_start
                if run_len >= 3:
                    w = min(int(smooth_window), run_len)
                    if w % 2 == 0:
                        w -= 1
                    if w >= 3:
                        xs = np.array([filled[j][2] for j in range(run_start, k)], dtype=np.float64)
                        ys = np.array([filled[j][3] for j in range(run_start, k)], dtype=np.float64)
                        xs_s = savgol_filter(xs, window_length=w, polyorder=1)
                        ys_s = savgol_filter(ys, window_length=w, polyorder=1)
                        for offset in range(run_len):
                            filled[run_start + offset][2] = float(xs_s[offset])
                            filled[run_start + offset][3] = float(ys_s[offset])
                run_start = k

        repaired[sid] = filled

    return repaired


FixedSlotTracker = RobotTracker

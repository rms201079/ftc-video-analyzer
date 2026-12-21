from __future__ import annotations

import unittest

import numpy as np

from src.detector import Detection
from src.homography import FIELD_SIZE_METERS, FieldHomography
from src.reid import compute_visual_similarity, extract_robot_signature
from src.tracker import (
    SLOT_IDS,
    FixedSlotTracker,
    KalmanFilter2D,
    RobotTracker,
    smooth_and_repair_tracks,
)


def _det_at_field_xy(
    homography: FieldHomography,
    x_m: float,
    y_m: float,
    conf: float = 0.85,
    box_w: float = 40.0,
    box_h: float = 50.0,
) -> Detection:
    px, py = homography.unproject_point(x_m, y_m)
    return Detection(
        x1=px - box_w / 2.0,
        y1=py - box_h,
        x2=px + box_w / 2.0,
        y2=py,
        conf=conf,
    )


def _paint_box(
    frame: np.ndarray,
    det: Detection,
    bgr: tuple[int, int, int],
) -> None:
    h, w = frame.shape[:2]
    x1 = max(0, min(w, int(round(det.x1))))
    y1 = max(0, min(h, int(round(det.y1))))
    x2 = max(0, min(w, int(round(det.x2))))
    y2 = max(0, min(h, int(round(det.y2))))
    if x2 > x1 and y2 > y1:
        frame[y1:y2, x1:x2] = bgr


class TestFixedSlotTracker(unittest.TestCase):
    def setUp(self) -> None:
        # 600x600 image with field square [100..500, 100..500]
        self.corners = [(100.0, 100.0), (500.0, 100.0), (500.0, 500.0), (100.0, 500.0)]
        self.homography = FieldHomography(self.corners, field_size_m=FIELD_SIZE_METERS)

    def test_exact_four_fixed_slots_invariant_under_heavy_noise(self) -> None:
        tracker = FixedSlotTracker(self.homography, fps=10.0, red_side="left")
        rng = np.random.default_rng(42)

        for f in range(60):
            # 4 moving robots + up to 4 random clutter detections per frame
            dets = [
                _det_at_field_xy(self.homography, 0.6 + 0.01 * f, 0.7),
                _det_at_field_xy(self.homography, 0.8 + 0.005 * f, 2.8),
                _det_at_field_xy(self.homography, 3.0 - 0.01 * f, 0.7),
                _det_at_field_xy(self.homography, 2.9 - 0.005 * f, 2.8),
            ]
            for _ in range(4):
                rx = float(rng.uniform(0.1, FIELD_SIZE_METERS - 0.1))
                ry = float(rng.uniform(0.1, FIELD_SIZE_METERS - 0.1))
                dets.append(_det_at_field_xy(self.homography, rx, ry, conf=0.7))

            active = tracker.update(dets, frame_idx=f, time_s=f / 10.0)
            self.assertLessEqual(len(active), 4)
            for slot_id, _ in active:
                self.assertIn(slot_id, SLOT_IDS)

        history = tracker.get_history()
        self.assertEqual(list(history.keys()), ["R1", "R2", "B1", "B2"])
        self.assertEqual(len(tracker.slots), 4)
        for sid in SLOT_IDS:
            self.assertEqual(len(history[sid][0]), 9)

    def test_start_of_match_field_split_left_and_right(self) -> None:
        dets = [
            _det_at_field_xy(self.homography, 0.5, 0.8),  # left-top
            _det_at_field_xy(self.homography, 0.7, 2.6),  # left-bottom
            _det_at_field_xy(self.homography, 2.9, 0.8),  # right-top
            _det_at_field_xy(self.homography, 3.1, 2.6),  # right-bottom
        ]

        # Red on left
        t_left = RobotTracker(self.homography, fps=30.0, red_side="left")
        t_left.update(dets, frame_idx=0, time_s=0.0)
        self.assertLess(t_left.slots["R1"].last_pos[0], FIELD_SIZE_METERS / 2.0)
        self.assertLess(t_left.slots["R2"].last_pos[0], FIELD_SIZE_METERS / 2.0)
        self.assertGreaterEqual(t_left.slots["B1"].last_pos[0], FIELD_SIZE_METERS / 2.0)
        self.assertGreaterEqual(t_left.slots["B2"].last_pos[0], FIELD_SIZE_METERS / 2.0)

        # Red on right
        t_right = RobotTracker(self.homography, fps=30.0, red_side="right")
        t_right.update(dets, frame_idx=0, time_s=0.0)
        self.assertGreaterEqual(t_right.slots["R1"].last_pos[0], FIELD_SIZE_METERS / 2.0)
        self.assertGreaterEqual(t_right.slots["R2"].last_pos[0], FIELD_SIZE_METERS / 2.0)
        self.assertLess(t_right.slots["B1"].last_pos[0], FIELD_SIZE_METERS / 2.0)
        self.assertLess(t_right.slots["B2"].last_pos[0], FIELD_SIZE_METERS / 2.0)

    def test_coasting_and_hungarian_recovery_after_occlusion(self) -> None:
        tracker = RobotTracker(self.homography, fps=10.0, red_side="left")
        # Robot R1 moves right at 1.0 m/s for 6 frames (x: 0.5 -> 1.0)
        for f in range(6):
            det = _det_at_field_xy(self.homography, 0.5 + 0.1 * f, 1.0)
            active = tracker.update([det], frame_idx=f, time_s=f * 0.1)
            self.assertEqual([sid for sid, _ in active], ["R1"])

        # Disappears behind obstacle for 8 frames (f = 6..13)
        for f in range(6, 14):
            active = tracker.update([], frame_idx=f, time_s=f * 0.1)
            self.assertEqual(active, [])
            self.assertTrue(tracker.slots["R1"].initialized)
            self.assertEqual(tracker.slots["R1"].frames_missed, f - 5)

        # Coasted position should have moved forward from 1.0 m
        coasted_x = tracker.slots["R1"].last_pos[0]
        self.assertGreater(coasted_x, 1.1)

        # Reappears downstream at 1.8 m (on Blue side of field now, still must match R1!)
        reappear = _det_at_field_xy(self.homography, 1.8, 1.0)
        active = tracker.update([reappear], frame_idx=14, time_s=1.4)
        self.assertEqual([sid for sid, _ in active], ["R1"])
        self.assertEqual(tracker.slots["R1"].frames_missed, 0)
        self.assertEqual(len(tracker.slots["R1"].history), 7)  # 6 + 1 real observations (no synthetic)
        self.assertFalse(tracker.slots["B1"].initialized)
        pred_hist = tracker.get_predicted_history()
        self.assertEqual(len(pred_hist["R1"]), 8)  # 8 coasted frames during occlusion
        self.assertEqual(pred_hist["R1"][0][8], -1.0)

    def test_hsv_color_penalty_preserves_alliance_identity_at_crossing(self) -> None:
        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            color_mismatch_penalty_m=1.2,
        )
        # Initialize R1 (red) at left and B1 (blue) at right
        frame0 = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_red0 = _det_at_field_xy(self.homography, 1.4, 1.8)
        d_blue0 = _det_at_field_xy(self.homography, 2.2, 1.8)
        _paint_box(frame0, d_red0, (20, 20, 220))   # red BGR
        _paint_box(frame0, d_blue0, (220, 40, 20))  # blue BGR
        tracker.update([d_red0, d_blue0], frame_idx=0, time_s=0.0, frame_bgr=frame0)

        # Next frame: both robots meet near center slightly swapped in raw distance
        # Blue is slightly closer to R1 (1.65 vs 1.95 -> 0.25m vs 0.55m),
        # but HSV mismatch penalty (1.2m) keeps red on R1 and blue on B1.
        frame1 = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_blue1 = _det_at_field_xy(self.homography, 1.65, 1.8)
        d_red1 = _det_at_field_xy(self.homography, 1.95, 1.8)
        _paint_box(frame1, d_blue1, (220, 40, 20))
        _paint_box(frame1, d_red1, (20, 20, 220))
        active = tracker.update([d_blue1, d_red1], frame_idx=1, time_s=0.1, frame_bgr=frame1)

        by_slot = {sid: pt for sid, pt in active}
        self.assertAlmostEqual(by_slot["R1"].x_m, 1.95, delta=0.05)
        self.assertAlmostEqual(by_slot["B1"].x_m, 1.65, delta=0.05)
        self.assertGreater(tracker.slots["R1"].color_votes["red"], 0)
        self.assertGreater(tracker.slots["B1"].color_votes["blue"], 0)

    def test_distance_gating_recent_and_lost_thresholds(self) -> None:
        t = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            init_window_frames=0,
            max_match_dist_recent_m=1.5,
            max_match_dist_lost_m=2.5,
        )
        # Place R1 at (0.5, 0.5) and keep R2/B1/B2 parked in opposite far corners (> 3.2m away)
        t.slots["R1"].initialized = True
        t.slots["R1"].last_pos = (0.5, 0.5)
        t.slots["R1"].last_seen_pos = (0.5, 0.5)
        t.slots["R1"].last_seen_time = 0.0
        for sid, pos in (("R2", (0.1, 3.6)), ("B1", (3.6, 3.5)), ("B2", (3.6, 3.6))):
            t.slots[sid].initialized = True
            t.slots[sid].last_pos = pos
            t.slots[sid].last_seen_pos = pos
            t.slots[sid].last_seen_time = 0.0

        # At t=0.2 (recent, <= 1.0s): jump of 1.8m (> 1.5m) from R1 must be REJECTED
        far_recent = _det_at_field_xy(self.homography, 2.3, 0.5)
        active = t.update([far_recent], frame_idx=2, time_s=0.2)
        self.assertEqual(active, [])

        # At t=1.5 (lost > 1.0s): jump of 2.0m (<= 2.5m) from R1 must be ACCEPTED
        recov = _det_at_field_xy(self.homography, 2.5, 0.5)
        active = t.update([recov], frame_idx=15, time_s=1.5)
        self.assertEqual([sid for sid, _ in active], ["R1"])

        # Reset R1 to (0.5, 0.5) at t=1.5 and refresh corner guards at t=2.9 (gate=1.5m)
        t.slots["R1"].last_pos = (0.5, 0.5)
        t.slots["R1"].last_seen_pos = (0.5, 0.5)
        t.slots["R1"].last_seen_time = 1.5
        t.slots["R1"].velocity = (0.0, 0.0)
        for sid, pos in (("R2", (0.1, 3.6)), ("B1", (3.6, 3.5)), ("B2", (3.6, 3.6))):
            t.slots[sid].last_pos = pos
            t.slots[sid].last_seen_pos = pos
            t.slots[sid].last_seen_time = 2.9

        # At t=3.0 (R1 lost 1.5s > 1.0s, gate=2.5m): ~3.0m away must be REJECTED
        too_far = _det_at_field_xy(self.homography, 3.2, 1.8)
        active = t.update([too_far], frame_idx=30, time_s=3.0)
        self.assertEqual(active, [])

    def test_filters_out_of_field_and_exclusion_zone(self) -> None:
        exclusions = [(1.5, 1.5, 2.1, 2.1)]
        tracker = RobotTracker(
            self.homography,
            fps=30.0,
            red_side="left",
            ignore_outside_field=True,
            exclusions=exclusions,
        )
        outside_det = Detection(x1=10.0, y1=10.0, x2=50.0, y2=60.0, conf=0.95)
        excluded_det = _det_at_field_xy(self.homography, 1.8, 1.8, conf=0.95)
        inside_det = _det_at_field_xy(self.homography, 0.7, 0.7, conf=0.90)

        active = tracker.update([outside_det, excluded_det, inside_det], frame_idx=0, time_s=0.0)
        self.assertEqual([sid for sid, _ in active], ["R1"])
        self.assertAlmostEqual(active[0][1].x_m, 0.7, delta=0.02)

    def test_reset_clears_all_slots(self) -> None:
        tracker = RobotTracker(self.homography, fps=30.0)
        tracker.update([_det_at_field_xy(self.homography, 0.6, 0.6)], frame_idx=0, time_s=0.0)
        self.assertTrue(tracker.slots["R1"].initialized)
        tracker.reset()
        self.assertEqual(list(tracker.get_history().keys()), ["R1", "R2", "B1", "B2"])
        for sid in SLOT_IDS:
            self.assertFalse(tracker.slots[sid].initialized)
            self.assertEqual(tracker.slots[sid].history, [])

    def test_hard_alliance_lock_forbids_red_blue_swap_at_zero_distance(self) -> None:
        tracker = RobotTracker(self.homography, fps=10.0, red_side="left")
        # Initialize all 4 slots so unmatched red detections can never init a wrong slot
        for sid, pos in (
            ("R1", (0.5, 0.5)),
            ("R2", (0.5, 3.2)),
            ("B1", (1.8, 1.8)),
            ("B2", (3.2, 3.2)),
        ):
            tracker.slots[sid].initialized = True
            tracker.slots[sid].last_pos = pos
            tracker.slots[sid].last_seen_pos = pos
            tracker.slots[sid].last_seen_time = 0.0

        # A red detection sits virtually ON TOP of B1 (0.05m away) and >1.5m from R1/R2
        frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        red_on_b1 = _det_at_field_xy(self.homography, 1.85, 1.8)
        _paint_box(frame, red_on_b1, (20, 20, 220))  # bright red BGR
        active = tracker.update([red_on_b1], frame_idx=1, time_s=0.1, frame_bgr=frame)

        # Hard Alliance Lock forbids assigning red -> B1/B2!
        self.assertNotIn("B1", [sid for sid, _ in active])
        self.assertNotIn("B2", [sid for sid, _ in active])
        self.assertEqual(active, [])

    def test_unknown_color_gated_to_0_8m(self) -> None:
        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            unknown_match_dist_m=0.8,
        )
        for sid, pos in (
            ("R1", (0.8, 0.8)),
            ("R2", (0.3, 3.5)),
            ("B1", (3.5, 0.3)),
            ("B2", (3.5, 3.5)),
        ):
            tracker.slots[sid].initialized = True
            tracker.slots[sid].last_pos = pos
            tracker.slots[sid].last_seen_pos = pos
            tracker.slots[sid].last_seen_time = 0.0

        # Neutral gray crop -> alliance == "unknown"
        frame = np.full((600, 600, 3), (110, 110, 110), dtype=np.uint8)
        far_unknown = _det_at_field_xy(self.homography, 1.9, 0.8)  # 1.1m from R1 (>= 0.8m)
        _paint_box(frame, far_unknown, (110, 110, 110))
        active = tracker.update([far_unknown], frame_idx=1, time_s=0.1, frame_bgr=frame)
        self.assertEqual(active, [])

        # Reset R1 time to 0.1 and test close unknown (0.6m < 0.8m) -> ACCEPTED
        tracker.slots["R1"].last_pos = (0.8, 0.8)
        tracker.slots["R1"].last_seen_pos = (0.8, 0.8)
        tracker.slots["R1"].last_seen_time = 0.1
        near_unknown = _det_at_field_xy(self.homography, 1.4, 0.8)  # 0.6m from R1
        _paint_box(frame, near_unknown, (110, 110, 110))
        active = tracker.update([near_unknown], frame_idx=2, time_s=0.2, frame_bgr=frame)
        self.assertEqual([sid for sid, _ in active], ["R1"])

    def test_intra_alliance_hsv_histogram_reid_distinguishes_teammates(self) -> None:
        def paint_two_tone(frame: np.ndarray, det: Detection, accent_bgr: tuple[int, int, int]) -> None:
            _paint_box(frame, det, (20, 20, 220))  # dominant red base
            # Secondary accent stripe inside inner 70% box
            h, w = frame.shape[:2]
            cx1 = max(0, min(w, int(round(det.x1 + 0.25 * (det.x2 - det.x1)))))
            cx2 = max(0, min(w, int(round(det.x1 + 0.75 * (det.x2 - det.x1)))))
            cy1 = max(0, min(h, int(round(det.y1 + 0.25 * (det.y2 - det.y1)))))
            cy2 = max(0, min(h, int(round(det.y1 + 0.50 * (det.y2 - det.y1)))))
            if cx2 > cx1 and cy2 > cy1:
                frame[cy1:cy2, cx1:cx2] = accent_bgr

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            reid_weight_m=0.8,
        )
        # Initialize R1 (red + yellow accent) at y=1.4 and R2 (red + green accent) at y=1.9
        # Non-overlapping crops (0.50m = ~55px > box_h 50px) so pixels never overwrite
        frame0 = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_r1 = _det_at_field_xy(self.homography, 1.0, 1.4)
        d_r2 = _det_at_field_xy(self.homography, 1.0, 1.9)
        paint_two_tone(frame0, d_r1, (0, 230, 240))   # yellow BGR
        paint_two_tone(frame0, d_r2, (40, 220, 40))   # green BGR
        tracker.update([d_r1, d_r2], frame_idx=0, time_s=0.0, frame_bgr=frame0)

        self.assertIsNotNone(tracker.slots["R1"].appearance_hist)
        self.assertIsNotNone(tracker.slots["R2"].appearance_hist)
        hist_r1_before = tracker.slots["R1"].appearance_hist.copy()

        # Position slots just across each other (y=1.60 vs 1.70 -> < 0.55m overlap zone)
        # while detections are non-overlapping at y=1.40 (green) and y=1.90 (yellow).
        # Raw distance slightly favors swapping (0.40 vs 0.60), so HSV Re-ID MUST prevent swap!
        tracker.slots["R1"].last_pos = (1.0, 1.60)
        tracker.slots["R1"].last_seen_pos = (1.0, 1.60)
        tracker.slots["R2"].last_pos = (1.0, 1.70)
        tracker.slots["R2"].last_seen_pos = (1.0, 1.70)

        frame1 = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_green_new = _det_at_field_xy(self.homography, 1.0, 1.40)
        d_yellow_new = _det_at_field_xy(self.homography, 1.0, 1.90)
        paint_two_tone(frame1, d_green_new, (40, 220, 40))
        paint_two_tone(frame1, d_yellow_new, (0, 230, 240))
        active = tracker.update([d_green_new, d_yellow_new], frame_idx=1, time_s=0.1, frame_bgr=frame1)

        by_slot = {sid: pt for sid, pt in active}
        self.assertAlmostEqual(by_slot["R1"].y_m, 1.90, delta=0.05)
        self.assertAlmostEqual(by_slot["R2"].y_m, 1.40, delta=0.05)
        # During overlap (< 0.55m apart), appearance histogram EMA must NOT be overwritten
        np.testing.assert_allclose(tracker.slots["R1"].appearance_hist, hist_r1_before)

    def test_coasting_stops_moving_after_1_5_seconds(self) -> None:
        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            max_coast_time_s=1.5,
            velocity_damping=0.95,
        )
        # Move R1 right at 1.0 m/s for 6 frames (x: 0.5 -> 1.0)
        for f in range(6):
            det = _det_at_field_xy(self.homography, 0.5 + 0.1 * f, 1.0)
            tracker.update([det], frame_idx=f, time_s=f * 0.1)

        # Coast through 1.5s (t = 0.6 .. 2.0)
        for f in range(6, 21):
            tracker.update([], frame_idx=f, time_s=f * 0.1)

        pos_at_1_5s = tracker.slots["R1"].last_pos
        pred_len_at_1_5s = len(tracker.slots["R1"].predicted_history)
        self.assertGreater(pos_at_1_5s[0], 1.05)

        # Beyond 1.5s (t = 2.1 .. 3.5), coasting MUST freeze completely
        for f in range(21, 36):
            tracker.update([], frame_idx=f, time_s=f * 0.1)

        self.assertEqual(tracker.slots["R1"].last_pos, pos_at_1_5s)
        self.assertEqual(tracker.slots["R1"].velocity, (0.0, 0.0))
        self.assertEqual(len(tracker.slots["R1"].predicted_history), pred_len_at_1_5s)

    def test_one_shot_robot_refs_initialization_overrides_half_field_guess(self) -> None:
        # Enroll R1 on RIGHT side (red) and B1 on LEFT side (blue), opposite of red_side="left"
        ref_frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_red_right = _det_at_field_xy(self.homography, 3.0, 1.8)
        d_blue_left = _det_at_field_xy(self.homography, 0.6, 1.8)
        _paint_box(ref_frame, d_red_right, (20, 20, 220))
        _paint_box(ref_frame, d_blue_left, (220, 40, 20))

        robot_refs = {
            "R1": {
                "bbox": d_red_right.xyxy,
                "pos_m": (3.0, 1.8),
                "signature": extract_robot_signature(ref_frame, d_red_right.xyxy),
            },
            "B1": {
                "bbox": d_blue_left.xyxy,
                "pos_m": (0.6, 1.8),
                "signature": extract_robot_signature(ref_frame, d_blue_left.xyxy),
            },
        }
        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            robot_refs=robot_refs,
        )
        active = tracker.update(
            [d_red_right, d_blue_left],
            frame_idx=0,
            time_s=0.0,
            frame_bgr=ref_frame,
        )
        by_slot = {sid: pt for sid, pt in active}
        self.assertAlmostEqual(by_slot["R1"].x_m, 3.0, delta=0.05)
        self.assertAlmostEqual(by_slot["B1"].x_m, 0.6, delta=0.05)

    def test_hybrid_cost_low_visual_similarity_penalty_prevents_overlap_hijack(self) -> None:
        # R1: top-black / bottom-red; R2: top-yellow / bottom-red
        def paint_split_red(frame: np.ndarray, det: Detection, top_bgr: tuple[int, int, int]) -> None:
            h, w = frame.shape[:2]
            x1 = max(0, min(w, int(round(det.x1))))
            y1 = max(0, min(h, int(round(det.y1))))
            x2 = max(0, min(w, int(round(det.x2))))
            y2 = max(0, min(h, int(round(det.y2))))
            mid = (y1 + y2) // 2
            frame[y1:mid, x1:x2] = top_bgr
            frame[mid:y2, x1:x2] = (20, 20, 220)

        ref_frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d1 = _det_at_field_xy(self.homography, 1.0, 1.0)
        d2 = _det_at_field_xy(self.homography, 2.0, 1.0)
        paint_split_red(ref_frame, d1, (15, 15, 15))
        paint_split_red(ref_frame, d2, (0, 230, 240))
        sig_r1 = extract_robot_signature(ref_frame, d1.xyxy)
        sig_r2 = extract_robot_signature(ref_frame, d2.xyxy)

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            low_sim_thresh=0.35,
            low_sim_penalty=2.5,
            robot_refs={
                "R1": {"bbox": d1.xyxy, "pos_m": (1.0, 1.0), "signature": sig_r1},
                "R2": {"bbox": d2.xyxy, "pos_m": (2.0, 1.0), "signature": sig_r2},
            },
        )
        # Frame 0 locks both
        tracker.update([d1, d2], frame_idx=0, time_s=0.0, frame_bgr=ref_frame)
        # Frame 1: R1 is occluded; ONLY a pure BLUE impostor sits close to R1 (shouldn't hijack)
        # AND R2 appears near R1 (1.15m) vs its own position (2.0m) -> R2 MUST stay R2!
        f1 = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d2_moved = _det_at_field_xy(self.homography, 1.45, 1.0)
        paint_split_red(f1, d2_moved, (0, 230, 240))
        active = tracker.update([d2_moved], frame_idx=1, time_s=0.1, frame_bgr=f1)
        self.assertEqual([sid for sid, _ in active], ["R2"])

    def test_anchor_signature_blends_95_05_without_losing_reference(self) -> None:
        ref_frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        det = _det_at_field_xy(self.homography, 1.0, 1.0)
        _paint_box(ref_frame, det, (20, 20, 220))
        anchor_sig = extract_robot_signature(ref_frame, det.xyxy)
        anchor_copy = anchor_sig.global_hsv_hist.copy()

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            robot_refs={"R1": {"bbox": det.xyxy, "pos_m": (1.0, 1.0), "signature": anchor_sig}},
            anchor_keep_weight=0.95,
        )
        # Feed 20 slightly dimmer frames (non-overlapping)
        dim_frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        _paint_box(dim_frame, det, (15, 15, 175))
        for f in range(20):
            tracker.update([det], frame_idx=f, time_s=f * 0.1, frame_bgr=dim_frame)

        # Immutable anchor never mutates; blended signature stays >= 0.90 similar to anchor
        np.testing.assert_allclose(tracker.slots["R1"].anchor_signature.global_hsv_hist, anchor_copy)
        self.assertGreaterEqual(
            compute_visual_similarity(
                tracker.slots["R1"].anchor_signature,
                tracker.slots["R1"].signature,
            ),
            0.90,
        )

    def test_partial_robot_refs_fallback_for_unenrolled_slots(self) -> None:
        frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_r1 = _det_at_field_xy(self.homography, 0.7, 0.8)
        d_b1 = _det_at_field_xy(self.homography, 3.0, 2.5)
        _paint_box(frame, d_r1, (20, 20, 220))
        _paint_box(frame, d_b1, (220, 40, 20))
        sig_r1 = extract_robot_signature(frame, d_r1.xyxy)

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            robot_refs={"R1": {"bbox": d_r1.xyxy, "pos_m": (0.7, 0.8), "signature": sig_r1}},
        )
        active = tracker.update([d_r1, d_b1], frame_idx=0, time_s=0.0, frame_bgr=frame)
        by_slot = {sid: pt for sid, pt in active}
        self.assertIn("R1", by_slot)
        self.assertIn("B1", by_slot)
        self.assertTrue(tracker.slots["R1"].enrolled)
        self.assertFalse(tracker.slots["B1"].enrolled)

    def test_smart_dedup_removes_same_robot_double_box_keeps_distinct_overlap(self) -> None:
        # 1. Duplicate double-box on the SAME red robot (IoU > 0.50, vis_sim > 0.85) -> keeps higher conf only
        frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_high = Detection(x1=180, y1=180, x2=240, y2=260, conf=0.92)
        d_dup = Detection(x1=184, y1=182, x2=244, y2=262, conf=0.65)
        _paint_box(frame, d_high, (20, 20, 220))
        _paint_box(frame, d_dup, (20, 20, 220))

        tracker = RobotTracker(self.homography, fps=10.0, red_side="left")
        active = tracker.update([d_dup, d_high], frame_idx=0, time_s=0.0, frame_bgr=frame)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0][0], "R1")
        self.assertAlmostEqual(active[0][1].conf, 0.92, places=3)

        # 2. Two DISTINCT overlapping robots one behind the other (IoU = 0.60, vis_sim <= 0.85) -> BOTH kept!
        frame2 = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_back_red = Detection(x1=200, y1=200, x2=280, y2=280, conf=0.90)
        d_front_blue = Detection(x1=200, y1=220, x2=280, y2=300, conf=0.85)  # IoU = 60/100 = 0.60
        frame2[200:250, 200:280] = (20, 20, 220)   # back red robot visible above
        frame2[250:300, 200:280] = (220, 40, 20)   # front blue robot visible below
        cands = tracker._filter_candidates([d_back_red, d_front_blue], frame_bgr=frame2)
        deduped = tracker._deduplicate_candidates(cands)
        self.assertEqual(len(deduped), 2)

    def test_mutual_exclusion_prevents_two_slots_on_same_robot(self) -> None:
        # Both R1 (stable, 10 consecutive frames) and B1 (just arrived) get matched to boxes < 0.25m apart
        frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_r1 = _det_at_field_xy(self.homography, 1.5, 1.5, conf=0.90)
        d_b1_overlap = _det_at_field_xy(self.homography, 1.58, 1.5, conf=0.70)  # 0.08m apart (< 0.25m)
        _paint_box(frame, d_r1, (20, 20, 220))  # pure red robot

        sig_red = extract_robot_signature(frame, d_r1.xyxy)
        blue_ref_frame = np.full((600, 600, 3), (220, 40, 20), dtype=np.uint8)
        sig_blue = extract_robot_signature(blue_ref_frame, (10, 10, 90, 90))

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            robot_refs={
                "R1": {"bbox": d_r1.xyxy, "pos_m": (1.5, 1.5), "signature": sig_red},
                "B1": {"bbox": d_b1_overlap.xyxy, "pos_m": (1.58, 1.5), "signature": sig_blue},
            },
        )
        # Lock R1 stably for 5 frames so R1 has strong continuity
        for f in range(5):
            tracker.update([d_r1], frame_idx=f, time_s=f * 0.1, frame_bgr=frame)

        # Now feed two overlapping neutral-gray ("unknown") boxes at the same robot (< 0.25m apart)
        gray_frame = np.full((600, 600, 3), (110, 110, 110), dtype=np.uint8)
        tracker.slots["B1"].awaiting_first_lock = False
        tracker.slots["B1"].last_seen_time = 0.4
        active = tracker.update(
            [d_r1, d_b1_overlap],
            frame_idx=5,
            time_s=0.5,
            frame_bgr=gray_frame,
        )
        # Mutual exclusion: ONLY ONE slot (the stable owner R1) can hold that robot; B1 coasts!
        self.assertEqual([sid for sid, _ in active], ["R1"])
        self.assertGreater(tracker.slots["B1"].frames_missed, 0)

    def test_anti_hijack_prevents_coasting_slot_from_stealing_active_slots_detection(self) -> None:
        def paint_split_red(frame: np.ndarray, det: Detection, top_bgr: tuple[int, int, int]) -> None:
            h, w = frame.shape[:2]
            x1 = max(0, min(w, int(round(det.x1))))
            y1 = max(0, min(h, int(round(det.y1))))
            x2 = max(0, min(w, int(round(det.x2))))
            y2 = max(0, min(h, int(round(det.y2))))
            mid = (y1 + y2) // 2
            frame[y1:mid, x1:x2] = top_bgr
            frame[mid:y2, x1:x2] = (20, 20, 220)

        ref_frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_r1 = _det_at_field_xy(self.homography, 1.0, 1.0)
        d_r2 = _det_at_field_xy(self.homography, 2.2, 1.0)
        paint_split_red(ref_frame, d_r1, (15, 15, 15))      # R1: black top / red bottom
        paint_split_red(ref_frame, d_r2, (0, 230, 240))     # R2: yellow top / red bottom
        sig_r1 = extract_robot_signature(ref_frame, d_r1.xyxy)
        sig_r2 = extract_robot_signature(ref_frame, d_r2.xyxy)

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            robot_refs={
                "R1": {"bbox": d_r1.xyxy, "pos_m": (1.0, 1.0), "signature": sig_r1},
                "R2": {"bbox": d_r2.xyxy, "pos_m": (2.2, 1.0), "signature": sig_r2},
            },
        )
        # Frame 0: lock both R1 and R2
        tracker.update([d_r1, d_r2], frame_idx=0, time_s=0.0, frame_bgr=ref_frame)
        # Frame 1: R1 disappears (enters coasting: frames_missed=1), R2 stays active (frames_missed=0)
        tracker.update([d_r2], frame_idx=1, time_s=0.1, frame_bgr=ref_frame)
        self.assertEqual(tracker.slots["R1"].frames_missed, 1)
        self.assertEqual(tracker.slots["R2"].frames_missed, 0)

        # Frame 2: R2 moves right next to R1's coasting spot (1.05m, within R1's gate, >1.5m if far from R2)
        # Put R2 detection at 1.05m (only 0.05m from coasting R1, 1.15m from active R2) with R2's yellow-top look!
        # Even if ONLY R2 is passed and R2 is placed beyond R2's gate (e.g. R2 moved to 0.55m -> 1.65m from R2's 2.2m),
        # coasting R1 STILL must NOT hijack R2's detection because visual_sim(R2, det) > visual_sim(R1, det)!
        f2 = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_r2_near_r1 = _det_at_field_xy(self.homography, 0.55, 1.0)
        paint_split_red(f2, d_r2_near_r1, (0, 230, 240))
        active = tracker.update([d_r2_near_r1], frame_idx=2, time_s=0.2, frame_bgr=f2)
        self.assertNotIn("R1", [sid for sid, _ in active])
        self.assertGreater(tracker.slots["R1"].frames_missed, 1)

    def test_ocr_throttling_and_high_confidence_stop(self) -> None:
        calls: list[int] = []
        current_frame = [0]

        def fake_ocr(frame, bbox, allowed_teams=None):
            calls.append(current_frame[0])
            return ("11556", 0.85, "blue")

        frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_b1 = _det_at_field_xy(self.homography, 2.8, 1.8)
        _paint_box(frame, d_b1, (220, 40, 20))

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            enable_ocr=True,
            allowed_teams={"red": ["25631"], "blue": ["11556", "24261"]},
            ocr_interval=15,
            ocr_confirm_score=1.1,
            ocr_high_lock_score=2.2,
            ocr_reader_fn=fake_ocr,
        )
        # Frames 0..45 (no occlusion): should call at 0, 15, 30 (3*0.85 = 2.55 >= 2.2) then STOP at 45!
        for f in range(46):
            current_frame[0] = f
            tracker.update([d_b1], frame_idx=f, time_s=f * 0.1, frame_bgr=frame)

        self.assertEqual(calls, [0, 15, 30])
        self.assertEqual(tracker.slots["B1"].team_number, "11556")

        # Simulate occlusion (frame 46 empty) -> return on frame 47 triggers immediate OCR check!
        current_frame[0] = 46
        tracker.update([], frame_idx=46, time_s=4.6, frame_bgr=frame)
        current_frame[0] = 47
        tracker.update([d_b1], frame_idx=47, time_s=4.7, frame_bgr=frame)
        self.assertEqual(calls, [0, 15, 30, 47])

    def test_ocr_temporal_voting_and_exclusivity(self) -> None:
        reads = [
            ("11556", 0.80, "blue"),
            ("99999", 0.40, "blue"),
            ("11556", 0.85, "blue"),
        ]
        idx_ptr = [0]

        def fake_ocr(frame, bbox, allowed_teams=None):
            val = reads[min(idx_ptr[0], len(reads) - 1)]
            idx_ptr[0] += 1
            return val

        frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_b1 = _det_at_field_xy(self.homography, 2.8, 1.0)
        _paint_box(frame, d_b1, (220, 40, 20))

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            enable_ocr=True,
            ocr_interval=1,
            ocr_confirm_score=1.1,
            ocr_reader_fn=fake_ocr,
        )
        for f in range(3):
            tracker.update([d_b1], frame_idx=f, time_s=f * 0.1, frame_bgr=frame)

        self.assertEqual(tracker.slots["B1"].team_number, "11556")
        # Give B2 a weaker vote for the SAME number -> exclusivity keeps ONLY B1!
        tracker.slots["B2"].ocr_votes["11556"] = 1.20
        tracker._reconcile_team_numbers()
        self.assertEqual(tracker.slots["B1"].team_number, "11556")
        self.assertIsNone(tracker.slots["B2"].team_number)

        teams = tracker.get_team_numbers()
        self.assertEqual(teams["B1"]["display_label"], "B1 #11556")
        self.assertEqual(teams["B2"]["display_label"], "B2")

    def test_ocr_prevents_overlap_id_switch(self) -> None:
        frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_r1 = _det_at_field_xy(self.homography, 1.0, 1.5)
        d_r2 = _det_at_field_xy(self.homography, 1.55, 1.5)
        _paint_box(frame, d_r1, (20, 20, 220))
        _paint_box(frame, d_r2, (20, 20, 220))

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            enable_ocr=True,
            allowed_teams={"red": ["25631", "12345"], "blue": ["11556", "24261"]},
            ocr_reader_fn=lambda f, b, allowed_teams=None: (
                ("12345", 0.92, "red") if b[0] < 220 else ("25631", 0.92, "red")
            ),
        )
        # Seed R1 = "25631" at (1.0, 1.5), R2 = "12345" at (1.55, 1.5)
        for sid, pos, team in (("R1", (1.0, 1.5), "25631"), ("R2", (1.55, 1.5), "12345")):
            slot = tracker.slots[sid]
            slot.initialized = True
            slot.last_pos = pos
            slot.last_seen_pos = pos
            slot.last_seen_time = 0.0
            slot.ocr_votes[team] = 3.0
        tracker._reconcile_team_numbers()

        # Pass contested detection near R1 (x=1.08m) whose OCR clearly reads "12345" (R2!)
        d_contested = _det_at_field_xy(self.homography, 1.08, 1.5)
        _paint_box(frame, d_contested, (20, 20, 220))
        active = tracker.update([d_contested], frame_idx=1, time_s=0.1, frame_bgr=frame)
        self.assertEqual([sid for sid, _ in active], ["R2"])

    def test_edge_robot_with_footpoint_in_margin_is_tracked(self) -> None:
        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            ignore_outside_field=True,
            field_margin_m=0.35,
        )
        # x_m = -0.22m is OUTSIDE the 0..3.6576 polygon, yet inside [-0.35, 4.0076] margin
        edge_left = _det_at_field_xy(self.homography, -0.22, 1.5, conf=0.75)
        edge_bottom = _det_at_field_xy(self.homography, 3.85, 3.85, conf=0.75)
        way_outside = _det_at_field_xy(self.homography, -0.60, 1.5, conf=0.95)

        active = tracker.update([edge_left, edge_bottom, way_outside], frame_idx=0, time_s=0.0)
        by_slot = {sid: pt for sid, pt in active}
        self.assertEqual(len(by_slot), 2)
        xs = sorted(pt.x_m for pt in by_slot.values())
        self.assertAlmostEqual(xs[0], -0.22, delta=0.03)
        self.assertAlmostEqual(xs[1], 3.85, delta=0.03)

    def test_dual_confidence_plexiglas_hysteresis(self) -> None:
        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            conf_thresh=0.40,
            low_conf_thresh=0.20,
            low_conf_max_dist_m=0.85,
        )
        # Weak conf=0.24 detection MUST NOT initialize a new slot
        weak_init = _det_at_field_xy(self.homography, 0.8, 1.0, conf=0.24)
        self.assertEqual(tracker.update([weak_init], frame_idx=0, time_s=0.0), [])

        # Strong conf=0.70 initializes R1
        strong = _det_at_field_xy(self.homography, 0.8, 1.0, conf=0.70)
        self.assertEqual([sid for sid, _ in tracker.update([strong], frame_idx=1, time_s=0.1)], ["R1"])

        # Distant weak conf=0.24 (1.2m away > 0.85m) MUST be rejected
        weak_far = _det_at_field_xy(self.homography, 2.0, 1.0, conf=0.24)
        self.assertEqual(tracker.update([weak_far], frame_idx=2, time_s=0.2), [])

        # Close weak conf=0.24 (0.20m away <= 0.85m, plexiglas occlusion) MUST be accepted!
        weak_near = _det_at_field_xy(self.homography, 1.0, 1.0, conf=0.24)
        active = tracker.update([weak_near], frame_idx=3, time_s=0.3)
        self.assertEqual([sid for sid, _ in active], ["R1"])

    def test_physical_speed_limit_5_mps_blocks_teleportation(self) -> None:
        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            red_side="left",
            init_window_frames=0,
            max_physical_speed_mps=5.0,
            speed_jitter_slack_m=0.15,
        )
        # Occupy all 4 slots so unmatched teleport can't initialize a free slot
        for sid, pos in (("R1", (0.5, 1.0)), ("R2", (0.5, 3.4)), ("B1", (3.4, 0.5)), ("B2", (3.4, 3.4))):
            s = tracker.slots[sid]
            s.initialized = True
            s.last_pos = pos
            s.last_seen_pos = pos
            s.last_seen_time = 0.0

        # Jump 0.90m in dt=0.1s -> (0.90 - 0.15)/0.1 = 7.5 m/s > 5.0 m/s -> BLOCKED!
        teleport = _det_at_field_xy(self.homography, 1.4, 1.0, conf=0.90)
        self.assertEqual(tracker.update([teleport], frame_idx=1, time_s=0.1), [])

        # Reasonable move 0.45m in dt=0.1s -> (0.45 - 0.15)/0.1 = 3.0 m/s <= 5.0 m/s -> ACCEPTED!
        normal = _det_at_field_xy(self.homography, 0.95, 1.0, conf=0.90)
        active = tracker.update([normal], frame_idx=1, time_s=0.1)
        self.assertEqual([sid for sid, _ in active], ["R1"])

    def test_plexiglas_glare_does_not_corrupt_original_enrolled_signature(self) -> None:
        ref_frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_clean = _det_at_field_xy(self.homography, 1.5, 1.5, conf=0.90)
        _paint_box(ref_frame, d_clean, (20, 20, 220))
        anchor_sig = extract_robot_signature(ref_frame, d_clean.xyxy)
        anchor_hist = anchor_sig.global_hsv_hist.copy()

        tracker = RobotTracker(
            self.homography,
            fps=10.0,
            anchor_keep_weight=0.98,
            robot_refs={"R1": {"bbox": d_clean.xyxy, "pos_m": (1.5, 1.5), "signature": anchor_sig}},
        )
        # Lock cleanly first
        tracker.update([d_clean], frame_idx=0, time_s=0.0, frame_bgr=ref_frame)
        # Move to perimeter plexiglas edge (y_m=0.05m) with washed-out low-conf frame
        glare_frame = np.full((600, 600, 3), (210, 210, 210), dtype=np.uint8)
        d_wall = _det_at_field_xy(self.homography, 1.5, 0.05, conf=0.28)
        _paint_box(glare_frame, d_wall, (190, 170, 215))
        tracker.slots["R1"].last_pos = (1.5, 0.15)
        tracker.slots["R1"].last_seen_pos = (1.5, 0.15)
        tracker.update([d_wall], frame_idx=1, time_s=0.1, frame_bgr=glare_frame)

        # Signature must remain untouched by plexiglas glare near wall
        np.testing.assert_allclose(tracker.slots["R1"].signature.global_hsv_hist, anchor_hist)

    def test_kalman_filter_2d_smooths_jitter_and_estimates_velocity(self) -> None:
        rng = np.random.default_rng(7)
        dt = 0.1
        kf = KalmanFilter2D(0.5, 0.5)
        raw_errs: list[float] = []
        filt_errs: list[float] = []
        for i in range(1, 31):
            true_x = 0.5 + 1.0 * (i * dt)
            true_y = 0.5 + 0.5 * (i * dt)
            zx = true_x + float(rng.normal(0.0, 0.06))
            zy = true_y + float(rng.normal(0.0, 0.06))
            kf.predict(dt)
            fx, fy, vx, vy = kf.update(zx, zy, meas_std_m=0.06)
            raw_errs.append(float(np.hypot(zx - true_x, zy - true_y)))
            filt_errs.append(float(np.hypot(fx - true_x, fy - true_y)))
        self.assertLess(np.mean(filt_errs[5:]), np.mean(raw_errs[5:]))
        self.assertAlmostEqual(vx, 1.0, delta=0.25)
        self.assertAlmostEqual(vy, 0.5, delta=0.25)

    def test_smooth_and_repair_tracks_gap_fill_and_spike_removal(self) -> None:
        # Build a straight 1.0 m/s trajectory at 30 fps (0..90), with:
        # - 1-frame spike at frame 5
        # - 2-frame spike at frames 12..13
        # - 10-frame gap (missed frames 21..30) -> MUST be filled with is_interp == 1
        # - 60-frame gap (missed frames 41..100) -> MUST NOT be filled (> 45)
        rows: list[list[float]] = []
        for f in list(range(0, 21)) + list(range(31, 41)) + list(range(101, 108)):
            t = f / 30.0
            x_m = 0.5 + 0.5 * t
            y_m = 1.0
            if f == 5:
                x_m += 1.2  # 1-frame spike (> 5.5 m/s)
            if f in (12, 13):
                y_m += 1.2  # 2-frame spike (> 5.5 m/s)
            rows.append([f, t, x_m, y_m, 100.0 + f, 100.0, 140.0 + f, 160.0, 0.85])

        repaired = smooth_and_repair_tracks(
            {"R1": rows},
            fps=30.0,
            min_gap_frames=2,
            max_gap_frames=45,
            max_spike_speed_mps=5.5,
            frame_stride=1,
            smooth_window=5,
        )
        out = repaired["R1"]
        by_f = {int(r[0]): r for r in out}

        # Spikes at 5, 12, 13 must be repaired onto the line
        self.assertAlmostEqual(by_f[5][2], 0.5 + 0.5 * (5 / 30.0), delta=0.05)
        self.assertAlmostEqual(by_f[12][3], 1.0, delta=0.05)
        self.assertAlmostEqual(by_f[13][3], 1.0, delta=0.05)

        # Short gap 21..30 MUST be filled and flagged with row[9] == 1
        for f in range(21, 31):
            self.assertIn(f, by_f)
            self.assertEqual(by_f[f][9], 1)
            self.assertAlmostEqual(by_f[f][2], 0.5 + 0.5 * (f / 30.0), delta=0.05)
        self.assertEqual(by_f[20][9], 0)
        self.assertEqual(by_f[31][9], 0)

        # Long gap 41..100 MUST remain unfilled
        for f in range(41, 101):
            self.assertNotIn(f, by_f)

    def test_kalman_bbox_size_stabilization_holds_height_during_rail_cut(self) -> None:
        tracker = RobotTracker(
            self.homography,
            fps=30.0,
            red_side="left",
            size_hold_frames=3,
            size_shrink_thresh=0.72,
        )
        # Frame 0-1: full-size robot (w=80, h=120) inside field
        full_box_0 = Detection(x1=160.0, y1=180.0, x2=240.0, y2=300.0, conf=0.88)
        full_box_1 = Detection(x1=162.0, y1=180.0, x2=242.0, y2=300.0, conf=0.88)
        tracker.update([full_box_0], frame_idx=0, time_s=0.0)
        tracker.update([full_box_1], frame_idx=1, time_s=1.0 / 30.0)

        # Frame 2: robot passes behind black rail -> bottom cut off, raw height drops 120 -> 60
        cut_box_2 = Detection(x1=164.0, y1=180.0, x2=244.0, y2=240.0, conf=0.75)
        active_2 = tracker.update([cut_box_2], frame_idx=2, time_s=2.0 / 30.0)
        self.assertEqual(len(active_2), 1)
        pt2 = active_2[0][1]
        # Height must stay stabilized (~120px) instead of collapsing to 60px
        self.assertGreaterEqual(pt2.y2 - pt2.y1, 115.0)
        self.assertAlmostEqual(pt2.x2 - pt2.x1, 80.0, delta=2.0)

        # After >3 consecutive smaller frames, tracker adapts smoothly to genuine perspective shrink
        active_f = []
        for f in range(3, 7):
            cut_f = Detection(x1=164.0, y1=180.0, x2=244.0, y2=240.0, conf=0.75)
            active_f = tracker.update([cut_f], frame_idx=f, time_s=f / 30.0)
        self.assertAlmostEqual(active_f[0][1].y2 - active_f[0][1].y1, 60.0, delta=2.0)

    def test_pred_overlap_repulsion_expires_stuck_coasting_slot(self) -> None:
        tracker = RobotTracker(
            self.homography,
            fps=30.0,
            red_side="left",
            pred_overlap_max_frames=3,
        )
        frame = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_r1 = _det_at_field_xy(self.homography, 1.0, 1.5, conf=0.90)
        d_b1 = _det_at_field_xy(self.homography, 2.8, 1.5, conf=0.90)
        _paint_box(frame, d_r1, (20, 20, 220))
        _paint_box(frame, d_b1, (220, 40, 20))
        tracker.update([d_r1, d_b1], frame_idx=0, time_s=0.0, frame_bgr=frame)

        # Simulate R1 driving right onto B1's last position while B1 disappears (coasting)
        frame2 = np.full((600, 600, 3), (120, 120, 120), dtype=np.uint8)
        d_r1_at_b1 = _det_at_field_xy(self.homography, 2.8, 1.5, conf=0.92)
        _paint_box(frame2, d_r1_at_b1, (20, 20, 220))
        # Move R1 smoothly onto (2.8, 1.5)
        tracker.slots["R1"].last_pos = (2.75, 1.5)
        tracker.slots["R1"].last_seen_pos = (2.75, 1.5)
        tracker.slots["R1"].kf_synced_pos = (2.75, 1.5)
        tracker.slots["R1"].kf.reset_state(2.75, 1.5)

        for f in range(1, 10):
            tracker.update([d_r1_at_b1], frame_idx=f, time_s=f / 30.0, frame_bgr=frame2)

        # B1's [PRED] must have expired after pred_overlap_max_frames (3), NOT emitted all 9 frames
        self.assertTrue(tracker.slots["B1"].pred_expired)
        self.assertLessEqual(len(tracker.slots["B1"].predicted_history), 3)


if __name__ == "__main__":
    unittest.main()

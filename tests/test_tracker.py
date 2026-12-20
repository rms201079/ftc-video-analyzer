from __future__ import annotations

import unittest

from src.detector import Detection
from src.homography import FIELD_SIZE_METERS, FieldHomography
from src.tracker import RobotTracker


class TestRobotTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.corners = [(100.0, 100.0), (500.0, 100.0), (500.0, 500.0), (100.0, 500.0)]
        self.homography = FieldHomography(self.corners)

    def test_tracks_in_field_robot_and_projects_bottom_center(self) -> None:
        tracker = RobotTracker(self.homography, fps=10.0)
        ids = []
        for f in range(5):
            x1 = 200.0 + f * 5.0
            det = Detection(x1=x1, y1=200.0, x2=x1 + 40.0, y2=260.0, conf=0.85)
            out = tracker.update([det], frame_idx=f)
            self.assertEqual(len(out), 1)
            tid, pt = out[0]
            ids.append(tid)
            expected_x, expected_y = self.homography.project_point(x1 + 20.0, 260.0)
            self.assertAlmostEqual(pt.x_m, expected_x, delta=0.02)
            self.assertAlmostEqual(pt.y_m, expected_y, delta=0.02)
            self.assertAlmostEqual(pt.time_s, f / 10.0, places=5)

        self.assertEqual(len(set(ids)), 1)
        history = tracker.get_history()
        self.assertIn(ids[0], history)
        self.assertEqual(len(history[ids[0]]), 5)
        self.assertEqual(len(history[ids[0]][0]), 9)
        # Verify row format: [frame_idx, time_s, x_m, y_m, x1, y1, x2, y2, conf]
        row0 = history[ids[0]][0]
        self.assertEqual(row0[0], 0)
        self.assertAlmostEqual(row0[1], 0.0, places=5)
        self.assertAlmostEqual(row0[8], 0.85, places=3)

    def test_filters_out_of_field_and_exclusion_zone_before_bytetrack(self) -> None:
        # Exclude central 1.5..2.1m box (around pixel 264..330)
        exclusions = [(1.5, 1.5, 2.1, 2.1)]
        tracker = RobotTracker(
            self.homography,
            fps=30.0,
            ignore_outside_field=True,
            exclusions=exclusions,
        )

        outside_det = Detection(x1=10.0, y1=10.0, x2=50.0, y2=60.0, conf=0.95)
        excluded_det = Detection(x1=280.0, y1=250.0, x2=320.0, y2=300.0, conf=0.95)
        inside_det = Detection(x1=150.0, y1=150.0, x2=190.0, y2=200.0, conf=0.90)

        out = tracker.update([outside_det, excluded_det, inside_det], frame_idx=0)
        self.assertEqual(len(out), 1)
        tid, pt = out[0]
        self.assertEqual(tid, 1)  # IDs were NOT consumed by outside/excluded detections
        self.assertGreater(pt.x_m, 0.0)
        self.assertLess(pt.x_m, FIELD_SIZE_METERS)

    def test_two_stage_low_conf_recovers_existing_track_without_spawning_new(self) -> None:
        tracker = RobotTracker(
            self.homography,
            fps=30.0,
            track_high_thresh=0.45,
            track_low_thresh=0.10,
            new_track_thresh=0.45,
        )
        # Establish a strong track
        out0 = tracker.update([Detection(200, 200, 240, 260, conf=0.85)], frame_idx=0)
        out1 = tracker.update([Detection(202, 200, 242, 260, conf=0.85)], frame_idx=1)
        self.assertEqual(len(out0), 1)
        self.assertEqual(len(out1), 1)
        tid = out0[0][0]

        # Frame 2: real robot dips to low confidence (0.20) + unrelated low-conf noise box
        low_real = Detection(204, 200, 244, 260, conf=0.20)
        low_noise = Detection(420, 400, 460, 460, conf=0.20)
        out2 = tracker.update([low_real, low_noise], frame_idx=2)
        tracked_ids = [t for t, _ in out2]
        self.assertEqual(tracked_ids, [tid])

    def test_empty_frames_and_reset(self) -> None:
        tracker = RobotTracker(self.homography, fps=30.0)
        self.assertEqual(tracker.update([], frame_idx=0), [])
        tracker.update([Detection(200, 200, 240, 260, conf=0.8)], frame_idx=1)
        tracker.update([Detection(200, 200, 240, 260, conf=0.8)], frame_idx=2)
        self.assertEqual(len(tracker.get_history()), 1)
        tracker.reset()
        self.assertEqual(tracker.get_history(), {})


if __name__ == "__main__":
    unittest.main()

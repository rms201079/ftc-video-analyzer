from __future__ import annotations

import unittest

import numpy as np

from src.homography import (
    FIELD_MARGIN_M,
    FIELD_SIZE_METERS,
    FieldHomography,
    bbox_footpoint,
    draw_calibration_overlay,
    is_in_exclusion_zone,
)


class TestFieldHomography(unittest.TestCase):
    def setUp(self) -> None:
        self.corners = [(100.0, 100.0), (500.0, 100.0), (500.0, 500.0), (100.0, 500.0)]
        self.homography = FieldHomography(self.corners)

    def test_field_size_constant_is_exact_12ft(self) -> None:
        self.assertAlmostEqual(FIELD_SIZE_METERS, 3.6576, places=4)

    def test_project_corners_and_center(self) -> None:
        tl = self.homography.project_point(100.0, 100.0)
        tr = self.homography.project_point(500.0, 100.0)
        br = self.homography.project_point(500.0, 500.0)
        bl = self.homography.project_point(100.0, 500.0)
        center = self.homography.project_point(300.0, 300.0)

        self.assertAlmostEqual(tl[0], 0.0, places=4)
        self.assertAlmostEqual(tl[1], 0.0, places=4)
        self.assertAlmostEqual(tr[0], FIELD_SIZE_METERS, places=4)
        self.assertAlmostEqual(tr[1], 0.0, places=4)
        self.assertAlmostEqual(br[0], FIELD_SIZE_METERS, places=4)
        self.assertAlmostEqual(br[1], FIELD_SIZE_METERS, places=4)
        self.assertAlmostEqual(bl[0], 0.0, places=4)
        self.assertAlmostEqual(bl[1], FIELD_SIZE_METERS, places=4)
        self.assertAlmostEqual(center[0], FIELD_SIZE_METERS / 2.0, places=4)
        self.assertAlmostEqual(center[1], FIELD_SIZE_METERS / 2.0, places=4)

    def test_unproject_roundtrip_with_perspective(self) -> None:
        trapezoid = [(220.0, 120.0), (780.0, 140.0), (960.0, 620.0), (60.0, 600.0)]
        h = FieldHomography(trapezoid)
        orig_x, orig_y = 1.25, 2.75
        px, py = h.unproject_point(orig_x, orig_y)
        back_x, back_y = h.project_point(px, py)
        self.assertAlmostEqual(back_x, orig_x, places=3)
        self.assertAlmostEqual(back_y, orig_y, places=3)

    def test_is_inside_field_polygon(self) -> None:
        self.assertTrue(self.homography.is_inside_field(300.0, 300.0))
        self.assertTrue(self.homography.is_inside_field(100.0, 100.0))
        self.assertFalse(self.homography.is_inside_field(99.0, 300.0))
        self.assertFalse(self.homography.is_inside_field(550.0, 550.0))
        self.assertTrue(self.homography.is_inside_field(95.0, 300.0, margin_px=10.0))

    def test_is_in_exclusion_zone(self) -> None:
        exclusions = [(1.2, 1.2, 2.4, 2.4)]
        self.assertTrue(self.homography.is_in_exclusion_zone(1.8, 1.8, exclusions))
        self.assertTrue(self.homography.is_in_exclusion_zone(1.2, 2.4, exclusions))
        self.assertFalse(self.homography.is_in_exclusion_zone(0.5, 0.5, exclusions))
        self.assertFalse(is_in_exclusion_zone(1.8, 1.8, None))
        self.assertFalse(is_in_exclusion_zone(1.8, 1.8, []))

    def test_invalid_corners_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FieldHomography([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)])
        with self.assertRaises(ValueError):
            FieldHomography([(0.0, 0.0), (100.0, 0.0), (200.0, 0.0), (300.0, 0.0)])
        with self.assertRaises(ValueError):
            FieldHomography([(0.0, 0.0), (float("nan"), 0.0), (100.0, 100.0), (0.0, 100.0)])

    def test_draw_calibration_overlay_preserves_shape_and_draws(self) -> None:
        frame = np.zeros((600, 600, 3), dtype=np.uint8)
        overlay = draw_calibration_overlay(
            frame,
            self.corners,
            exclusions_m=[(1.3, 1.3, 2.3, 2.3)],
        )
        self.assertEqual(overlay.shape, frame.shape)
        self.assertEqual(overlay.dtype, np.uint8)
        self.assertGreater(int(overlay.sum()), 0)
        # Ensure original frame was not mutated in place
        self.assertEqual(int(frame.sum()), 0)

    def test_bbox_footpoint_and_field_margin_meters(self) -> None:
        self.assertAlmostEqual(FIELD_MARGIN_M, 0.35, places=4)
        self.assertEqual(bbox_footpoint((100, 50, 200, 310)), (150.0, 310.0))

        # Slight outside-edge footpoint within [-0.35, 3.6576 + 0.35] must be accepted
        self.assertTrue(self.homography.is_within_field_meters(-0.20, 1.80))
        self.assertTrue(self.homography.is_within_field_meters(3.85, 3.80))
        self.assertFalse(self.homography.is_within_field_meters(-0.50, 1.80))
        self.assertFalse(self.homography.is_within_field_meters(4.20, 1.80))

        # project_footpoint uses bottom-center ((x1+x2)/2, y2), NOT bbox center ((x1+x2)/2, (y1+y2)/2)
        fx, fy = self.homography.project_footpoint((200, 50, 400, 500))
        exp_x, exp_y = self.homography.project_point(300.0, 500.0)
        self.assertAlmostEqual(fx, exp_x, places=4)
        self.assertAlmostEqual(fy, exp_y, places=4)

    def test_is_valid_ground_pixel_with_horizon_inside_image(self) -> None:
        # Oblique FTC camera view (1992x1100): vanishing horizon lies at y ~= 210px (inside image),
        # so cv2.getPerspectiveTransform (which fixes H[2,2]=+1 at (0,0)) gives NEGATIVE denom on the field!
        oblique_corners = [
            (565.0, 460.0),
            (1430.0, 455.0),
            (1940.0, 775.0),
            (65.0, 760.0),
        ]
        h = FieldHomography(oblique_corners, field_size_m=FIELD_SIZE_METERS)
        # All 4 field corners and interior robot footpoints MUST be valid ground pixels
        for px, py in oblique_corners + [(561.2, 530.3), (1674.3, 719.8), (1000.0, 620.0)]:
            self.assertTrue(h.is_valid_ground_pixel(px, py), f"Expected valid ground pixel at ({px}, {py})")
        # Spectators/banners above the vanishing horizon (y < 180px) MUST be rejected
        self.assertFalse(h.is_valid_ground_pixel(1000.0, 50.0))
        self.assertFalse(h.is_valid_ground_pixel(500.0, 100.0))

    def test_project_stabilized_footpoint_clamps_perimeter_occluded_and_rejects_far_outside(self) -> None:
        # Field corners are (100,100)..(500,500) -> 400px = 3.6576m (~109.36 px/m)
        # Robot near bottom wall whose footpoint is pushed to y=550 (~4.11m, outside 0.35m margin)
        # yet its bbox still overlaps the field polygon (y1=430..y2=550)
        occluded_box = (250.0, 430.0, 350.0, 550.0)
        xm, ym, accepted, clamped = self.homography.project_stabilized_footpoint(occluded_box)
        self.assertTrue(accepted)
        self.assertTrue(clamped)
        self.assertGreaterEqual(xm, 0.0)
        self.assertLessEqual(xm, FIELD_SIZE_METERS)
        self.assertAlmostEqual(ym, FIELD_SIZE_METERS, places=4)

        # Far outside detection with no overlap with field polygon must still be rejected
        far_out = (10.0, 10.0, 50.0, 60.0)
        _, _, accepted_far, _ = self.homography.project_stabilized_footpoint(far_out)
        self.assertFalse(accepted_far)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import numpy as np

from src.homography import (
    FIELD_SIZE_METERS,
    FieldHomography,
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


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import numpy as np

from src.relabel import AllianceRelabeler, classify_crop_alliance


class TestAllianceRelabel(unittest.TestCase):
    def _solid_bgr(self, b: int, g: int, r: int, size: int = 80) -> np.ndarray:
        img = np.empty((size, size, 3), dtype=np.uint8)
        img[:, :] = (b, g, r)
        return img

    def test_classify_crop_alliance_red_blue_gray_empty(self) -> None:
        self.assertEqual(classify_crop_alliance(self._solid_bgr(20, 20, 220)), "red")
        self.assertEqual(classify_crop_alliance(self._solid_bgr(220, 40, 20)), "blue")
        self.assertEqual(classify_crop_alliance(self._solid_bgr(120, 120, 120)), "unknown")
        self.assertEqual(classify_crop_alliance(np.empty((0, 0, 3), dtype=np.uint8)), "unknown")

    def test_hindsight_majority_voting(self) -> None:
        relabeler = AllianceRelabeler(sample_stride=1, min_votes=2)
        red_frame = self._solid_bgr(10, 15, 210, size=100)
        blue_frame = self._solid_bgr(210, 30, 15, size=100)
        gray_frame = self._solid_bgr(100, 100, 100, size=100)
        bbox = (10, 10, 90, 90)

        # Track 1: 4 red votes, 1 blue noisy occlusion, 2 unknown -> red
        for f in (red_frame, red_frame, blue_frame, gray_frame, red_frame, gray_frame, red_frame):
            relabeler.observe(1, f, bbox)

        # Track 2: tie (2 red, 2 blue) -> unknown
        for f in (red_frame, blue_frame, red_frame, blue_frame):
            relabeler.observe(2, f, bbox)

        # Track 3: only 1 blue vote (< min_votes=2) -> unknown
        relabeler.observe(3, blue_frame, bbox)

        # Track 4: never observed, passed via track_ids -> unknown
        result = relabeler.finalize(track_ids=[1, 2, 3, 4])

        self.assertEqual(result[1]["alliance"], "red")
        self.assertEqual(result[1]["red_votes"], 4)
        self.assertEqual(result[1]["blue_votes"], 1)
        self.assertAlmostEqual(result[1]["confidence"], 4 / 5, places=4)

        self.assertEqual(result[2]["alliance"], "unknown")
        self.assertEqual(result[3]["alliance"], "unknown")
        self.assertEqual(result[4]["alliance"], "unknown")
        self.assertEqual(result[4]["red_votes"], 0)
        self.assertEqual(result[4]["blue_votes"], 0)

    def test_sample_stride_and_out_of_bounds_bbox(self) -> None:
        relabeler = AllianceRelabeler(sample_stride=3, min_votes=1)
        blue_frame = self._solid_bgr(220, 40, 20, size=100)
        # Frames 0 and 3 sampled (2 votes); 1 and 2 skipped
        for idx in range(4):
            relabeler.observe(7, blue_frame, (-50, -50, 200, 200), frame_idx=idx)
        res = relabeler.finalize()
        self.assertEqual(res[7]["alliance"], "blue")
        self.assertEqual(res[7]["blue_votes"], 2)

    def test_supports_string_slot_ids(self) -> None:
        relabeler = AllianceRelabeler(sample_stride=1, min_votes=2)
        red_frame = self._solid_bgr(10, 15, 210, size=100)
        blue_frame = self._solid_bgr(210, 30, 15, size=100)
        bbox = (10, 10, 90, 90)

        relabeler.observe("R1", red_frame, bbox)
        relabeler.observe("R1", red_frame, bbox)
        relabeler.observe("B1", blue_frame, bbox)
        relabeler.observe("B1", blue_frame, bbox)

        res = relabeler.finalize(track_ids=["B2", "R1", "B1", "R2"])
        self.assertEqual(res["R1"]["alliance"], "red")
        self.assertEqual(res["B1"]["alliance"], "blue")
        self.assertEqual(res["R2"]["alliance"], "unknown")
        self.assertEqual(res["B2"]["alliance"], "unknown")


if __name__ == "__main__":
    unittest.main()

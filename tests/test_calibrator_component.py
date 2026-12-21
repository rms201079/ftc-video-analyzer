from __future__ import annotations

import base64
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.components.field_calibrator import (
    compute_exclusion_polygons_px,
    encode_frame_to_jpeg_base64,
    normalize_bbox,
    normalize_corners,
)
from src.homography import FIELD_SIZE_METERS


class TestCalibratorComponent(unittest.TestCase):
    def test_encode_frame_to_jpeg_base64_roundtrips_shape(self) -> None:
        frame = np.full((120, 160, 3), (40, 180, 90), dtype=np.uint8)
        encoded = encode_frame_to_jpeg_base64(frame, quality=85)
        self.assertIsInstance(encoded, str)
        self.assertGreater(len(encoded), 100)

        raw = base64.b64decode(encoded)
        arr = np.frombuffer(raw, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, frame.shape)

    def test_compute_exclusion_polygons_px(self) -> None:
        corners = [(100.0, 100.0), (500.0, 100.0), (500.0, 500.0), (100.0, 500.0)]
        polys = compute_exclusion_polygons_px(
            corners,
            exclusions_m=[(1.33, 1.33, 2.33, 2.33)],
            field_size_m=FIELD_SIZE_METERS,
        )
        self.assertEqual(len(polys), 1)
        self.assertEqual(len(polys[0]), 4)
        for px, py in polys[0]:
            self.assertGreater(px, 100.0)
            self.assertLess(px, 500.0)
            self.assertGreater(py, 100.0)
            self.assertLess(py, 500.0)

        self.assertEqual(compute_exclusion_polygons_px(corners, None), [])
        self.assertEqual(compute_exclusion_polygons_px(corners, []), [])
        degenerate = [(0.0, 0.0), (100.0, 0.0), (200.0, 0.0), (300.0, 0.0)]
        self.assertEqual(
            compute_exclusion_polygons_px(degenerate, [(1.0, 1.0, 2.0, 2.0)]),
            [],
        )

    def test_normalize_corners_clamps_and_rejects_invalid(self) -> None:
        clamped = normalize_corners(
            [[-10, 5.4], [640, -5], [639.2, 479.8], [0, 500]],
            width=640,
            height=480,
        )
        self.assertEqual(clamped, [(0, 5), (639, 0), (639, 479), (0, 479)])

        self.assertIsNone(normalize_corners(None, 640, 480))
        self.assertIsNone(normalize_corners([[0, 0], [1, 1], [2, 2]], 640, 480))
        self.assertIsNone(
            normalize_corners(
                [[0, 0], [float("nan"), 0], [10, 10], [0, 10]],
                640,
                480,
            )
        )

    def test_normalize_bbox_sorts_clamps_and_rejects_degenerate(self) -> None:
        # Unsorted drag corners (bottom-right -> top-left) get normalized
        self.assertEqual(normalize_bbox([200, 300, 50, 80], 640, 480), (50, 80, 200, 300))
        # Clamps out-of-bounds
        self.assertEqual(normalize_bbox([-10, -20, 700, 500], 640, 480), (0, 0, 639, 479))
        # Rejects too-small / degenerate / malformed
        self.assertIsNone(normalize_bbox([10, 10, 12, 12], 640, 480))
        self.assertIsNone(normalize_bbox([10, 10, 50], 640, 480))
        self.assertIsNone(normalize_bbox(None, 640, 480))
        self.assertIsNone(normalize_bbox([float("nan"), 0, 100, 100], 640, 480))

    def test_index_html_implements_seed_guards_and_dual_mode_drag(self) -> None:
        html_path = (
            Path(__file__).resolve().parent.parent
            / "src"
            / "components"
            / "field_calibrator"
            / "index.html"
        )
        self.assertTrue(html_path.is_file())
        content = html_path.read_text(encoding="utf-8")
        for token in (
            "streamlit:componentReady",
            "streamlit:render",
            "streamlit:setComponentValue",
            "streamlit:setFrameHeight",
            "corners_seed",
            "box_seed",
            "lastCornersSeed",
            "lastBoxSeed",
            "pointerdown",
            "pointermove",
            "pointerup",
            "reid",
            "field",
        ):
            self.assertIn(token, content)


if __name__ == "__main__":
    unittest.main()

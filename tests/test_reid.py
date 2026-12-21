from __future__ import annotations

import unittest

import numpy as np

from src.reid import (
    RobotSignature,
    blend_signatures,
    compute_visual_similarity,
    extract_robot_signature,
    extract_robot_signatures_batch,
    get_reid_device,
    is_deep_reid_available,
)


def _make_split_robot(
    top_bgr: tuple[int, int, int],
    bot_bgr: tuple[int, int, int],
    w: int = 80,
    h: int = 100,
) -> np.ndarray:
    img = np.full((h, w, 3), (120, 120, 120), dtype=np.uint8)
    mid = h // 2
    img[:mid, :] = top_bgr
    img[mid:, :] = bot_bgr
    return img


class TestRobotReID(unittest.TestCase):
    def test_extract_robot_signature_normalizes_and_handles_degenerate(self) -> None:
        frame = _make_split_robot((20, 20, 220), (20, 20, 220), w=100, h=100)
        sig = extract_robot_signature(frame, (10, 10, 90, 90))
        self.assertIsNotNone(sig)
        self.assertAlmostEqual(float(sig.global_hsv_hist.sum()), 1.0, places=5)
        self.assertAlmostEqual(float(sig.upper_hsv_hist.sum()), 1.0, places=5)
        self.assertAlmostEqual(float(sig.lower_hsv_hist.sum()), 1.0, places=5)
        self.assertAlmostEqual(sig.aspect_ratio, 1.0, places=4)
        self.assertEqual(sig.alliance_hint, "red")

        self.assertIsNone(extract_robot_signature(np.empty((0, 0, 3), dtype=np.uint8), (0, 0, 10, 10)))
        self.assertIsNone(extract_robot_signature(frame, (50, 50, 50, 80)))

    def test_similarity_identical_distinct_and_spatial_flip(self) -> None:
        red_frame = _make_split_robot((20, 20, 220), (20, 20, 220))
        blue_frame = _make_split_robot((220, 40, 20), (220, 40, 20))
        black_frame = _make_split_robot((15, 15, 15), (15, 15, 15))
        white_frame = _make_split_robot((240, 240, 240), (240, 240, 240))

        sig_red = extract_robot_signature(red_frame, (0, 0, 80, 100))
        sig_blue = extract_robot_signature(blue_frame, (0, 0, 80, 100))
        sig_black = extract_robot_signature(black_frame, (0, 0, 80, 100))
        sig_white = extract_robot_signature(white_frame, (0, 0, 80, 100))

        self.assertAlmostEqual(compute_visual_similarity(sig_red, sig_red), 1.0, places=5)
        self.assertLess(compute_visual_similarity(sig_red, sig_blue), 0.35)
        # V-channel bins must distinguish black vs white achromatic robots
        self.assertLess(compute_visual_similarity(sig_black, sig_white), 0.35)

        # Minor brightness perturbation still matches strongly
        red_dim = np.clip(red_frame.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
        sig_red_dim = extract_robot_signature(red_dim, (0, 0, 80, 100))
        self.assertGreater(compute_visual_similarity(sig_red, sig_red_dim), 0.70)

        # Spatial bands distinguish top-black/bottom-blue vs top-blue/bottom-black
        top_black_bot_blue = _make_split_robot((15, 15, 15), (220, 40, 20))
        top_blue_bot_black = _make_split_robot((220, 40, 20), (15, 15, 15))
        sig_tb = extract_robot_signature(top_black_bot_blue, (0, 0, 80, 100))
        sig_bt = extract_robot_signature(top_blue_bot_black, (0, 0, 80, 100))
        self.assertLess(compute_visual_similarity(sig_tb, sig_bt), 0.65)

    def test_aspect_ratio_penalizes_mismatched_shapes(self) -> None:
        tall_frame = _make_split_robot((20, 20, 220), (20, 20, 220), w=60, h=120)
        wide_frame = _make_split_robot((20, 20, 220), (20, 20, 220), w=140, h=60)
        sig_tall = extract_robot_signature(tall_frame, (0, 0, 60, 120))
        sig_wide = extract_robot_signature(wide_frame, (0, 0, 140, 60))
        self.assertLess(compute_visual_similarity(sig_tall, sig_wide), 0.92)

    def test_blend_signatures_95_05(self) -> None:
        red_frame = _make_split_robot((20, 20, 220), (20, 20, 220))
        blue_frame = _make_split_robot((220, 40, 20), (220, 40, 20))
        sig_red = extract_robot_signature(red_frame, (0, 0, 80, 100))
        sig_blue = extract_robot_signature(blue_frame, (0, 0, 80, 100))
        blended = blend_signatures(sig_red, sig_blue, anchor_weight=0.95)
        self.assertAlmostEqual(float(blended.global_hsv_hist.sum()), 1.0, places=5)
        np.testing.assert_allclose(
            blended.global_hsv_hist,
            0.95 * sig_red.global_hsv_hist + 0.05 * sig_blue.global_hsv_hist,
            atol=1e-5,
        )
        self.assertGreater(compute_visual_similarity(sig_red, blended), 0.75)

    def test_embedding_hook_cosine_similarity(self) -> None:
        dummy_h = np.zeros(128, dtype=np.float32)
        dummy_h[0] = 1.0
        emb_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        emb_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        sig_a = RobotSignature(dummy_h, dummy_h, dummy_h, aspect_ratio=1.0, backend="dinov2", embedding=emb_a)
        sig_b = RobotSignature(dummy_h, dummy_h, dummy_h, aspect_ratio=1.0, backend="dinov2", embedding=emb_b)
        self.assertAlmostEqual(compute_visual_similarity(sig_a, sig_a), 1.0, places=5)
        # 0.65 * 0.0 (orthogonal cosine) + 0.25 * 1.0 (HSV) + 0.10 * 1.0 (aspect) = 0.35
        self.assertAlmostEqual(compute_visual_similarity(sig_a, sig_b), 0.35, places=3)

    def test_mobilenetv3_deep_embedding_device_and_batch(self) -> None:
        dev = get_reid_device()
        self.assertIn(dev, ("cuda", "mps", "cpu", "hsv_only"))
        self.assertEqual(is_deep_reid_available(), dev in ("cuda", "mps", "cpu"))

        frame = _make_split_robot((20, 20, 220), (15, 15, 15), w=120, h=120)
        sig_single = extract_robot_signature(frame, (10, 10, 110, 110), use_deep=True)
        sigs_batch = extract_robot_signatures_batch(frame, [(10, 10, 110, 110), (50, 50, 50, 80)], use_deep=True)
        self.assertIsNotNone(sig_single)
        self.assertIsNotNone(sigs_batch[0])
        self.assertIsNone(sigs_batch[1])

        if dev in ("cuda", "mps", "cpu"):
            self.assertEqual(sig_single.backend, f"hybrid_mobilenetv3_{dev}")
            self.assertIsNotNone(sig_single.embedding)
            self.assertAlmostEqual(float(np.linalg.norm(sig_single.embedding)), 1.0, places=4)
            np.testing.assert_allclose(sig_single.embedding, sigs_batch[0].embedding, atol=1e-4)

    def test_use_deep_false_falls_back_to_hsv_only(self) -> None:
        frame = _make_split_robot((220, 40, 20), (220, 40, 20), w=100, h=100)
        sig = extract_robot_signature(frame, (10, 10, 90, 90), use_deep=False)
        self.assertIsNotNone(sig)
        self.assertIsNone(sig.embedding)
        self.assertEqual(sig.backend, "hsv_spatial_v1")


if __name__ == "__main__":
    unittest.main()

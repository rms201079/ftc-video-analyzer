from __future__ import annotations

import unittest

import numpy as np

from src.ocr import (
    detect_alliance_plate,
    is_easyocr_available,
    match_team_number,
    read_team_number,
)


def _make_robot_with_plate(
    plate_bgr: tuple[int, int, int],
    body_bgr: tuple[int, int, int] = (40, 40, 40),
) -> np.ndarray:
    frame = np.full((200, 200, 3), body_bgr, dtype=np.uint8)
    # Draw saturated alliance marker plate with white bar simulating digits inside
    frame[90:130, 60:140] = plate_bgr
    frame[104:116, 75:125] = (245, 245, 245)
    return frame


class TestOCR(unittest.TestCase):
    def test_is_easyocr_available_returns_bool(self) -> None:
        self.assertIsInstance(is_easyocr_available(), bool)

    def test_detect_alliance_plate_red_blue_unknown(self) -> None:
        red_robot = _make_robot_with_plate((20, 20, 230))
        color_r, plate_r = detect_alliance_plate(red_robot)
        self.assertEqual(color_r, "red")
        self.assertIsNotNone(plate_r)
        self.assertGreater(plate_r.size, 0)

        blue_robot = _make_robot_with_plate((230, 45, 20))
        color_b, plate_b = detect_alliance_plate(blue_robot)
        self.assertEqual(color_b, "blue")
        self.assertIsNotNone(plate_b)
        self.assertGreater(plate_b.size, 0)

        gray_robot = np.full((120, 120, 3), (110, 110, 110), dtype=np.uint8)
        color_u, plate_u = detect_alliance_plate(gray_robot)
        self.assertEqual(color_u, "unknown")
        self.assertIsNone(plate_u)

    def test_match_team_number_exact_and_fuzzy_with_allowed_teams(self) -> None:
        allowed = {"red": ["25631", "12345"], "blue": ["24261", "11556"]}

        # Without allowed_teams: accepts 3-5 digit FTC numbers only
        self.assertEqual(match_team_number("11556", "blue", None), ("11556", 1.0))
        self.assertEqual(match_team_number("999", "red", None), ("999", 1.0))
        self.assertEqual(match_team_number("12", "red", None), (None, 0.0))
        self.assertEqual(match_team_number("1234567", "red", None), (None, 0.0))

        # Fuzzy matches partial/noisy OCR strings against allowed_teams
        self.assertEqual(match_team_number("1155", "blue", allowed)[0], "11556")
        self.assertEqual(match_team_number("25637", "red", allowed)[0], "25631")
        self.assertEqual(match_team_number("24261", "blue", allowed), ("24261", 1.0))

        # Totally unrelated digits rejected
        self.assertEqual(match_team_number("88888", "red", allowed)[0], None)

    def test_read_team_number_uses_injected_reader_and_handles_missing(self) -> None:
        blue_frame = _make_robot_with_plate((230, 45, 20))
        allowed = {"red": ["25631"], "blue": ["11556", "24261"]}
        received_shapes: list[tuple[int, ...]] = []

        def fake_reader(img: np.ndarray):
            received_shapes.append(img.shape)
            return [(None, "1155", 0.91)]

        team, conf, plate_color = read_team_number(
            blue_frame,
            (20, 20, 180, 180),
            allowed_teams=allowed,
            _reader_fn=fake_reader,
        )
        self.assertEqual(team, "11556")
        self.assertGreater(conf, 0.6)
        self.assertEqual(plate_color, "blue")
        # Verified 2x upscaled crop with height >= 64px
        self.assertGreaterEqual(received_shapes[0][0], 64)

        # Non-digit noise returns (None, 0.0, plate_color)
        team_n, conf_n, col_n = read_team_number(
            blue_frame,
            (20, 20, 180, 180),
            allowed_teams=allowed,
            _reader_fn=lambda _: [(None, "abc", 0.9)],
        )
        self.assertIsNone(team_n)
        self.assertEqual(conf_n, 0.0)
        self.assertEqual(col_n, "blue")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.analytics import (
    QUADRANT_NAMES,
    analyze_match,
    compute_robot_metrics,
    export_json,
    get_quadrant,
    render_field_figure,
)
from src.homography import FIELD_SIZE_METERS


class TestAnalytics(unittest.TestCase):
    def test_get_quadrant_boundaries(self) -> None:
        self.assertEqual(get_quadrant(0.5, 0.5), "Q1_TL")
        self.assertEqual(get_quadrant(2.5, 0.5), "Q2_TR")
        self.assertEqual(get_quadrant(0.5, 2.5), "Q3_BL")
        self.assertEqual(get_quadrant(2.5, 2.5), "Q4_BR")

    def test_compute_robot_metrics_constant_velocity(self) -> None:
        # Moves 2.0 m straight along X over 2.0 seconds (1.0 m/s) at 10 fps -> 21 frames
        history = [
            [i, i * 0.1, 0.5 + i * 0.1, 0.5, 0.0, 0.0, 10.0, 10.0, 0.9]
            for i in range(21)
        ]
        metrics = compute_robot_metrics(
            track_id=1,
            history=history,
            total_frames=40,
            fps=10.0,
            alliance_info={"alliance": "red", "confidence": 0.95},
            smooth_window=5,
        )
        self.assertEqual(metrics["track_id"], 1)
        self.assertEqual(metrics["alliance"], "red")
        self.assertAlmostEqual(metrics["alliance_confidence"], 0.95, places=4)
        self.assertAlmostEqual(metrics["total_distance_m"], 2.0, delta=0.05)
        self.assertAlmostEqual(metrics["avg_speed_mps"], 1.0, delta=0.05)
        self.assertAlmostEqual(metrics["max_speed_mps"], 1.0, delta=0.1)
        self.assertAlmostEqual(metrics["match_coverage_pct"], 52.5, places=1)
        self.assertEqual(set(metrics["quadrant_time_s"].keys()), set(QUADRANT_NAMES))
        self.assertGreater(metrics["quadrant_time_s"]["Q1_TL"], 1.0)
        self.assertGreater(metrics["quadrant_time_s"]["Q2_TR"], 0.4)

    def test_single_point_and_empty_track_are_safe(self) -> None:
        empty = compute_robot_metrics(2, [], total_frames=100, fps=30.0)
        self.assertEqual(empty["total_distance_m"], 0.0)
        self.assertEqual(empty["avg_speed_mps"], 0.0)
        self.assertEqual(empty["match_coverage_pct"], 0.0)

        single = compute_robot_metrics(
            3,
            [[5, 0.5, 2.5, 2.5, 0, 0, 10, 10, 0.8]],
            total_frames=10,
            fps=10.0,
        )
        self.assertEqual(single["total_distance_m"], 0.0)
        self.assertEqual(single["avg_speed_mps"], 0.0)
        self.assertAlmostEqual(single["quadrant_time_s"]["Q4_BR"], 0.1, places=3)
        self.assertAlmostEqual(single["match_coverage_pct"], 10.0, places=1)

    def test_analyze_match_and_export_json_schema(self) -> None:
        tracks = {
            1: [
                [0, 0.0, 0.5, 0.5, 0, 0, 20, 20, 0.8],
                [1, 0.1, 0.6, 0.5, 5, 0, 25, 20, 0.85],
            ],
            2: [
                [0, 0.0, 3.0, 3.0, 100, 100, 120, 120, 0.9],
                [1, 0.1, 3.0, 2.9, 100, 95, 120, 115, 0.9],
            ],
        }
        alliances = {
            1: {"alliance": "red", "red_votes": 2, "blue_votes": 0, "unknown_votes": 0, "confidence": 1.0},
            2: {"alliance": "blue", "red_votes": 0, "blue_votes": 2, "unknown_votes": 0, "confidence": 1.0},
        }
        payload = analyze_match(
            tracks_history=tracks,
            alliances=alliances,
            total_frames=10,
            fps=10.0,
            video_meta={"filename": "sample.mp4", "width": 1280, "height": 720, "duration_s": 1.0},
            config={"conf": 0.45, "backend": "pytorch"},
        )
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["game"], "FTC_BIOBUZZ")
        self.assertAlmostEqual(payload["field_size_m"], FIELD_SIZE_METERS, places=4)
        self.assertEqual(payload["summary"]["total_tracks"], 2)
        self.assertEqual(payload["summary"]["red_robots"], 1)
        self.assertEqual(payload["summary"]["blue_robots"], 1)
        self.assertEqual(len(payload["robots"]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "out.json"
            raw = export_json(payload, output_path=out_path)
            parsed = json.loads(raw)
            self.assertEqual(parsed["game"], "FTC_BIOBUZZ")
            self.assertTrue(out_path.is_file())
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), parsed)

    def test_render_field_figure_returns_two_panel_figure(self) -> None:
        tracks = {
            1: [
                [0, 0.0, 0.5, 0.5, 0, 0, 10, 10, 0.8],
                [1, 0.1, 1.0, 1.2, 0, 0, 10, 10, 0.8],
            ],
        }
        alliances = {1: {"alliance": "red", "confidence": 1.0}}
        fig = render_field_figure(
            tracks,
            alliances,
            exclusions=[(1.33, 1.33, 2.33, 2.33)],
        )
        try:
            self.assertGreaterEqual(len(fig.axes), 2)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()

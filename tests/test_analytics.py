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

    def test_fixed_slot_string_ids_canonical_order_and_default_alliance(self) -> None:
        tracks = {
            "B2": [[0, 0.0, 3.0, 3.0, 0, 0, 10, 10, 0.8]],
            "R2": [[0, 0.0, 0.6, 2.8, 0, 0, 10, 10, 0.8]],
            "B1": [[0, 0.0, 3.0, 0.6, 0, 0, 10, 10, 0.8]],
            "R1": [
                [0, 0.0, 0.5, 0.5, 0, 0, 10, 10, 0.8],
                [1, 0.1, 0.6, 0.5, 0, 0, 10, 10, 0.85],
            ],
        }
        payload = analyze_match(
            tracks_history=tracks,
            alliances={},
            total_frames=10,
            fps=10.0,
        )
        self.assertEqual(
            [r["track_id"] for r in payload["robots"]],
            ["R1", "R2", "B1", "B2"],
        )
        self.assertEqual(payload["robots"][0]["alliance"], "red")
        self.assertEqual(payload["robots"][2]["alliance"], "blue")
        self.assertEqual(payload["summary"]["red_robots"], 2)
        self.assertEqual(payload["summary"]["blue_robots"], 2)

        fig = render_field_figure(tracks, alliances={})
        try:
            legend_labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
            self.assertEqual(
                legend_labels,
                ["R1 (red)", "R2 (red)", "B1 (blue)", "B2 (blue)"],
            )
        finally:
            plt.close(fig)

    def test_real_vs_interpolated_tracking_and_scoring_schema(self) -> None:
        # 6 real frames + 4 interpolated frames out of 20 total frames -> 30% real, 20% interp, 50% total
        history = [
            [0, 0.0, 0.5, 0.5, 0, 0, 10, 10, 0.9, 0],
            [1, 0.1, 0.6, 0.5, 1, 0, 11, 10, 0.9, 0],
            [2, 0.2, 0.7, 0.5, 2, 0, 12, 10, 0.9, 1],
            [3, 0.3, 0.8, 0.5, 3, 0, 13, 10, 0.9, 1],
            [4, 0.4, 0.9, 0.5, 4, 0, 14, 10, 0.9, 1],
            [5, 0.5, 1.0, 0.5, 5, 0, 15, 10, 0.9, 1],
            [6, 0.6, 1.1, 0.5, 6, 0, 16, 10, 0.9, 0],
            [7, 0.7, 1.2, 0.5, 7, 0, 17, 10, 0.9, 0],
            [8, 0.8, 1.3, 0.5, 8, 0, 18, 10, 0.9, 0],
            [9, 0.9, 1.4, 0.5, 9, 0, 19, 10, 0.9, 0],
        ]
        payload = analyze_match(
            tracks_history={"R1": history},
            alliances={"R1": {"alliance": "red", "confidence": 1.0}},
            total_frames=20,
            fps=10.0,
        )
        r = payload["robots"][0]
        self.assertEqual(r["real_tracked_frames"], 6)
        self.assertEqual(r["interpolated_frames"], 4)
        self.assertEqual(r["tracked_frames"], 10)
        self.assertAlmostEqual(r["real_tracking_pct"], 30.0, places=2)
        self.assertAlmostEqual(r["interpolated_tracking_pct"], 20.0, places=2)
        self.assertAlmostEqual(r["match_coverage_pct"], 50.0, places=2)
        self.assertEqual(r["scoring_cycles"], 0)
        self.assertIsNone(r["avg_cycle_time_sec"])
        self.assertEqual(r["hive_tips_triggered"], 0)
        self.assertEqual(r["trajectory"][2]["interpolated"], True)
        self.assertEqual(r["trajectory"][0]["interpolated"], False)

        # Verify JSON round-trip preserves null avg_cycle_time_sec and counters
        parsed = json.loads(export_json(payload))
        self.assertIsNone(parsed["robots"][0]["avg_cycle_time_sec"])
        self.assertEqual(parsed["robots"][0]["scoring_cycles"], 0)
        self.assertEqual(parsed["robots"][0]["hive_tips_triggered"], 0)


if __name__ == "__main__":
    unittest.main()

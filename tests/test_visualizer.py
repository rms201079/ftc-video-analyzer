from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.homography import FIELD_SIZE_METERS, FieldHomography
from src.visualizer import (
    _draw_dashed_rectangle,
    find_ffmpeg,
    render_annotated_video,
)


def _create_synthetic_video(path: Path, n_frames: int = 12, w: int = 320, h: int = 240, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), "Failed to create synthetic test video"
    for _ in range(n_frames):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()


class TestVisualizer(unittest.TestCase):
    def test_find_ffmpeg_returns_str_or_none(self) -> None:
        res = find_ffmpeg()
        self.assertTrue(res is None or isinstance(res, str))

    def test_draw_dashed_rectangle_draws_pixels(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        _draw_dashed_rectangle(img, (10, 10), (90, 90), color=(0, 255, 0), thickness=2)
        self.assertGreater(int(img.sum()), 0)

    def test_render_annotated_video_mp4v_fallback_when_no_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_video = tmp_dir / "in.mp4"
            out_video = tmp_dir / "out.mp4"
            _create_synthetic_video(in_video, n_frames=10, w=320, h=240, fps=10.0)

            corners = [(20.0, 20.0), (300.0, 20.0), (300.0, 220.0), (20.0, 220.0)]
            homography = FieldHomography(corners, field_size_m=FIELD_SIZE_METERS)

            # Stride=2 observations for R1 (frames 0, 2, 4) + coasted prediction on frames 6, 8
            tracker_history = {
                "R1": [
                    [0, 0.0, 0.5, 0.5, 50.0, 60.0, 90.0, 110.0, 0.87],
                    [2, 0.2, 0.7, 0.5, 70.0, 60.0, 110.0, 110.0, 0.89],
                    [4, 0.4, 0.9, 0.5, 90.0, 60.0, 130.0, 110.0, 0.85],
                ],
                "R2": [],
                "B1": [
                    [0, 0.0, 3.0, 2.5, 210.0, 140.0, 250.0, 190.0, 0.91],
                    [2, 0.2, 2.9, 2.5, 200.0, 140.0, 240.0, 190.0, 0.90],
                ],
                "B2": [],
            }
            predicted_history = {
                "R1": [
                    [6, 0.6, 1.1, 0.5, 110.0, 60.0, 150.0, 110.0, -1.0],
                    [8, 0.8, 1.2, 0.5, 120.0, 60.0, 160.0, 110.0, -1.0],
                ],
                "R2": [],
                "B1": [],
                "B2": [],
            }

            progress_vals: list[float] = []
            info = render_annotated_video(
                video_path=in_video,
                tracker_history=tracker_history,
                homography=homography,
                output_path=out_video,
                predicted_history=predicted_history,
                team_numbers={"R1": "25631", "B1": "11556"},
                frame_stride=2,
                draw_field_polygon=True,
                trail_length=25,
                progress_callback=progress_vals.append,
                _ffmpeg_bin="",  # explicitly simulate missing ffmpeg
            )

            self.assertTrue(out_video.is_file())
            self.assertFalse(info["ffmpeg_used"])
            self.assertEqual(info["codec"], "mp4v")
            self.assertIsNotNone(info["warning"])
            self.assertEqual(info["frames_written"], 10)
            self.assertGreater(len(progress_vals), 0)
            self.assertAlmostEqual(progress_vals[-1], 1.0, places=3)

            # Verify output video is readable and contains drawn overlays
            cap = cv2.VideoCapture(str(out_video))
            self.assertTrue(cap.isOpened())
            ret, frame0 = cap.read()
            cap.release()
            self.assertTrue(ret)
            self.assertEqual(frame0.shape, (240, 320, 3))
            self.assertGreater(int(frame0.sum()), 0)

    def test_render_annotated_video_invokes_ffmpeg_with_h264_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_video = tmp_dir / "in.mp4"
            out_video = tmp_dir / "out_h264.mp4"
            _create_synthetic_video(in_video, n_frames=4, w=160, h=120, fps=10.0)

            captured_cmd: list[str] = []

            def fake_run(cmd, **kwargs):
                captured_cmd.extend(cmd)
                # Copy temp input file to final output path to simulate ffmpeg success
                shutil.copy2(cmd[cmd.index("-i") + 1], cmd[-1])
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with patch("src.visualizer.subprocess.run", side_effect=fake_run):
                info = render_annotated_video(
                    video_path=in_video,
                    tracker_history={"R1": [], "R2": [], "B1": [], "B2": []},
                    homography=None,
                    output_path=out_video,
                    _ffmpeg_bin="/usr/local/bin/ffmpeg",
                )

            self.assertTrue(info["ffmpeg_used"])
            self.assertEqual(info["codec"], "h264")
            self.assertIsNone(info["warning"])
            self.assertTrue(out_video.is_file())
            for flag in ("-vcodec", "libx264", "-crf", "26", "-preset", "ultrafast", "-movflags", "+faststart"):
                self.assertIn(flag, captured_cmd)


if __name__ == "__main__":
    unittest.main()

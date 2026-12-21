from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from src.homography import FieldHomography
from src.tracker import SLOT_IDS

# BGR colors for OpenCV drawing
_SLOT_COLORS_REAL: dict[str, tuple[int, int, int]] = {
    "R1": (55, 55, 235),
    "R2": (40, 80, 220),
    "B1": (235, 110, 45),
    "B2": (220, 145, 50),
}
_SLOT_COLORS_PRED: dict[str, tuple[int, int, int]] = {
    "R1": (145, 145, 255),
    "R2": (135, 160, 250),
    "B1": (255, 190, 140),
    "B2": (250, 205, 155),
}


@dataclass(frozen=True)
class _BoxState:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    is_pred: bool
    x_m: float = 0.0
    y_m: float = 0.0


def find_ffmpeg() -> str | None:
    """Locate ffmpeg binary in PATH or standard macOS Homebrew locations."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).is_file():
            return candidate
    return None


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 10,
    gap_len: int = 6,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist < 1.0:
        return
    step = float(dash_len + gap_len)
    ux = (x2 - x1) / dist
    uy = (y2 - y1) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_len)
        sx = int(round(x1 + ux * pos))
        sy = int(round(y1 + uy * pos))
        ex = int(round(x1 + ux * end))
        ey = int(round(y1 + uy * end))
        cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
        pos += step


def _draw_dashed_rectangle(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 10,
    gap_len: int = 6,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    _draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash_len, gap_len)
    _draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash_len, gap_len)
    _draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness, dash_len, gap_len)
    _draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness, dash_len, gap_len)


def _build_frame_lookup(
    tracker_history: dict[str, Sequence[Sequence[float]]],
    predicted_history: dict[str, Sequence[Sequence[float]]] | None,
    frame_stride: int,
) -> dict[int, dict[str, _BoxState]]:
    """Build per-frame box map with linear interpolation across frame_stride gaps."""
    by_slot: dict[str, dict[int, _BoxState]] = {}
    max_interp_gap = max(1, int(frame_stride))

    slot_keys = list(SLOT_IDS) + [
        str(k) for k in tracker_history.keys() if str(k) not in SLOT_IDS
    ]

    for sid in slot_keys:
        slot_frames: dict[int, _BoxState] = {}

        # 1. Insert predicted/coasted entries first (real observations override them)
        if predicted_history and sid in predicted_history:
            for row in predicted_history[sid]:
                fidx = int(row[0])
                slot_frames[fidx] = _BoxState(
                    x1=float(row[4]),
                    y1=float(row[5]),
                    x2=float(row[6]),
                    y2=float(row[7]),
                    conf=float(row[8]),
                    is_pred=True,
                    x_m=float(row[2]),
                    y_m=float(row[3]),
                )

        # 2. Insert real observations from tracker_history
        if sid in tracker_history:
            for row in tracker_history[sid]:
                fidx = int(row[0])
                conf = float(row[8])
                is_pred = (conf < 0.0) or (len(row) >= 10 and bool(row[9]))
                slot_frames[fidx] = _BoxState(
                    x1=float(row[4]),
                    y1=float(row[5]),
                    x2=float(row[6]),
                    y2=float(row[7]),
                    conf=conf,
                    is_pred=is_pred,
                    x_m=float(row[2]),
                    y_m=float(row[3]),
                )

        # 3. Linearly interpolate skipped frames when frame_stride > 1
        if max_interp_gap > 1 and len(slot_frames) >= 2:
            sorted_f = sorted(slot_frames.keys())
            for f_a, f_b in zip(sorted_f[:-1], sorted_f[1:]):
                gap = f_b - f_a
                if 1 < gap <= max_interp_gap:
                    st_a = slot_frames[f_a]
                    st_b = slot_frames[f_b]
                    for f_mid in range(f_a + 1, f_b):
                        alpha = (f_mid - f_a) / float(gap)
                        slot_frames[f_mid] = _BoxState(
                            x1=st_a.x1 + alpha * (st_b.x1 - st_a.x1),
                            y1=st_a.y1 + alpha * (st_b.y1 - st_a.y1),
                            x2=st_a.x2 + alpha * (st_b.x2 - st_a.x2),
                            y2=st_a.y2 + alpha * (st_b.y2 - st_a.y2),
                            conf=st_a.conf if not st_a.is_pred else st_b.conf,
                            is_pred=st_a.is_pred and st_b.is_pred,
                            x_m=st_a.x_m + alpha * (st_b.x_m - st_a.x_m),
                            y_m=st_a.y_m + alpha * (st_b.y_m - st_a.y_m),
                        )

        by_slot[sid] = slot_frames

    frame_map: dict[int, dict[str, _BoxState]] = {}
    for sid, slot_frames in by_slot.items():
        for fidx, state in slot_frames.items():
            frame_map.setdefault(fidx, {})[sid] = state
    return frame_map


def _draw_label_badge(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    is_pred: bool = False,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 6, 4
    bx1 = max(0, min(img.shape[1] - tw - pad_x * 2, x))
    by2 = max(th + pad_y * 2, y)
    by1 = max(0, by2 - th - pad_y * 2)
    bx2 = min(img.shape[1], bx1 + tw + pad_x * 2)

    if is_pred:
        roi = img[by1:by2, bx1:bx2]
        if roi.size > 0:
            overlay = np.full_like(roi, bg_color)
            cv2.addWeighted(overlay, 0.72, roi, 0.28, 0.0, dst=roi)
    else:
        cv2.rectangle(img, (bx1, by1), (bx2, by2), bg_color, -1)

    text_color = (20, 20, 20) if is_pred else (255, 255, 255)
    cv2.putText(
        img,
        text,
        (bx1 + pad_x, by2 - pad_y - baseline // 2),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_hud(
    img: np.ndarray,
    frame_idx: int,
    time_s: float,
    real_count: int,
    pred_count: int,
) -> None:
    text = f"Frame: {frame_idx} | Time: {time_s:.2f}s | Real: {real_count} | Pred: {pred_count}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x1, y1 = 12, 12
    x2 = min(img.shape[1] - 8, x1 + tw + 18)
    y2 = min(img.shape[0] - 8, y1 + th + baseline + 14)

    roi = img[y1:y2, x1:x2]
    if roi.size > 0:
        dark = np.full_like(roi, (18, 22, 30))
        cv2.addWeighted(dark, 0.75, roi, 0.25, 0.0, dst=roi)
    cv2.rectangle(img, (x1, y1), (x2, y2), (100, 116, 139), 1)
    cv2.putText(
        img,
        text,
        (x1 + 9, y1 + th + 7),
        font,
        scale,
        (248, 250, 252),
        thickness,
        cv2.LINE_AA,
    )


def render_annotated_video(
    video_path: Path | str,
    tracker_history: dict[str, Sequence[Sequence[float]]],
    homography: FieldHomography | None,
    output_path: Path | str,
    predicted_history: dict[str, Sequence[Sequence[float]]] | None = None,
    team_numbers: Mapping[str, Any] | None = None,
    frame_stride: int = 1,
    draw_field_polygon: bool = True,
    draw_footpoint: bool = True,
    trail_length: int = 25,
    max_frames: int | None = None,
    progress_callback: Callable[[float], None] | None = None,
    _ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    """Render an annotated match replay video with slot boxes, labels, trails, and HUD.

    Writes an initial OpenCV ``mp4v`` file and transcodes it to browser-compatible
    H.264 via ``ffmpeg`` when installed, falling back gracefully to ``mp4v`` with
    a warning otherwise.
    """
    src_path = Path(video_path)
    dst_path = Path(output_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Nu pot deschide videoclipul sursă pentru replay: {src_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_lookup = _build_frame_lookup(
        tracker_history=tracker_history,
        predicted_history=predicted_history,
        frame_stride=frame_stride,
    )
    trails: dict[str, deque[tuple[int, int]]] = {
        sid: deque(maxlen=max(2, int(trail_length))) for sid in SLOT_IDS
    }
    poly_pts = (
        np.asarray(homography.src_points, dtype=np.int32)
        if draw_field_polygon and homography is not None
        else None
    )

    tmp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp4",
        dir=str(dst_path.parent),
    )
    tmp_path = Path(tmp_file.name)
    tmp_file.close()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError("Nu am putut inițializa OpenCV VideoWriter (mp4v).")

    frames_written = 0
    target_frames = min(total_frames, int(max_frames)) if (max_frames is not None and total_frames > 0) else total_frames
    try:
        while True:
            if max_frames is not None and frames_written >= int(max_frames):
                break
            ret, frame = cap.read()
            if not ret:
                break

            if poly_pts is not None:
                cv2.polylines(
                    frame,
                    [poly_pts],
                    isClosed=True,
                    color=(46, 204, 113),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )

            slot_states = frame_lookup.get(frames_written, {})
            real_count = 0
            pred_count = 0

            for sid in SLOT_IDS:
                state = slot_states.get(sid)
                if state is not None:
                    foot = (int(round((state.x1 + state.x2) / 2.0)), int(round(state.y2)))
                    trails[sid].append(foot)

                # Draw short fading trail of recent foot positions
                pts = list(trails[sid])
                if len(pts) >= 2:
                    base_color = _SLOT_COLORS_REAL.get(sid, (200, 200, 200))
                    n_seg = len(pts) - 1
                    for i in range(n_seg):
                        alpha = 0.25 + 0.75 * ((i + 1) / float(n_seg))
                        seg_color = tuple(int(c * alpha) for c in base_color)
                        thick = 1 if i < n_seg // 2 else 2
                        cv2.line(frame, pts[i], pts[i + 1], seg_color, thick, cv2.LINE_AA)

                if state is None:
                    continue

                x1 = max(0, min(width - 1, int(round(state.x1))))
                y1 = max(0, min(height - 1, int(round(state.y1))))
                x2 = max(0, min(width - 1, int(round(state.x2))))
                y2 = max(0, min(height - 1, int(round(state.y2))))

                raw_team = (team_numbers or {}).get(sid)
                if isinstance(raw_team, Mapping):
                    team_str = raw_team.get("team_number")
                else:
                    team_str = raw_team
                base_label = f"{sid} #{team_str}" if team_str else sid

                if state.is_pred:
                    pred_count += 1
                    color = _SLOT_COLORS_PRED.get(sid, (200, 200, 200))
                    _draw_dashed_rectangle(frame, (x1, y1), (x2, y2), color, thickness=2)
                    _draw_label_badge(frame, f"{base_label} [PRED]", x1, y1 - 4, color, is_pred=True)
                else:
                    real_count += 1
                    color = _SLOT_COLORS_REAL.get(sid, (200, 200, 200))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                    _draw_label_badge(
                        frame,
                        f"{base_label} ({state.conf:.2f})",
                        x1,
                        y1 - 4,
                        color,
                        is_pred=False,
                    )

                if draw_footpoint:
                    if homography is not None:
                        proj_px, proj_py = homography.unproject_point(state.x_m, state.y_m)
                        fp_x = max(0, min(width - 1, int(round(proj_px))))
                        fp_y = max(0, min(height - 1, int(round(proj_py))))
                    else:
                        fp_x = max(0, min(width - 1, int(round((state.x1 + state.x2) / 2.0))))
                        fp_y = max(0, min(height - 1, int(round(state.y2))))
                    cv2.circle(frame, (fp_x, fp_y), 7, (20, 20, 20), -1, cv2.LINE_AA)
                    cv2.circle(frame, (fp_x, fp_y), 5, (0, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (fp_x, fp_y), 2, color, -1, cv2.LINE_AA)
                    coord_txt = f"({state.x_m:.2f}m,{state.y_m:.2f}m)"
                    tx = max(4, min(width - 150, fp_x + 10))
                    ty = max(18, min(height - 6, fp_y + 5))
                    cv2.putText(
                        frame,
                        coord_txt,
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (15, 15, 15),
                        3,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame,
                        coord_txt,
                        (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

            _draw_hud(
                frame,
                frame_idx=frames_written,
                time_s=frames_written / fps,
                real_count=real_count,
                pred_count=pred_count,
            )

            writer.write(frame)
            frames_written += 1

            if progress_callback is not None and target_frames > 0:
                if frames_written % 10 == 0 or frames_written == target_frames:
                    progress_callback(min(0.95, frames_written / float(target_frames)))
    finally:
        cap.release()
        writer.release()

    # Transcode with ffmpeg to browser-compatible H.264 if available
    ffmpeg_bin = find_ffmpeg() if _ffmpeg_bin is None else (_ffmpeg_bin or None)
    ffmpeg_used = False
    codec = "mp4v"
    warning: str | None = None

    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(tmp_path),
            "-vcodec",
            "libx264",
            "-crf",
            "26",
            "-preset",
            "ultrafast",
            "-movflags",
            "+faststart",
            str(dst_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and dst_path.is_file() and dst_path.stat().st_size > 0:
                ffmpeg_used = True
                codec = "h264"
                tmp_path.unlink(missing_ok=True)
            else:
                shutil.move(str(tmp_path), str(dst_path))
                warning = (
                    f"ffmpeg a eșuat (cod {proc.returncode}); s-a folosit fallback mp4v. "
                    "Redarea în browser poate necesita descărcarea fișierului."
                )
        except OSError as exc:
            shutil.move(str(tmp_path), str(dst_path))
            warning = (
                f"Nu am putut executa ffmpeg ({exc}); s-a folosit fallback mp4v."
            )
    else:
        shutil.move(str(tmp_path), str(dst_path))
        warning = (
            "`ffmpeg` nu este instalat în sistem — s-a salvat în format fallback `mp4v` "
            "(browserul poate să nu redea direct `mp4v`; instalează `brew install ffmpeg` "
            "pentru transcodare automată H.264 compatibilă cu Streamlit)."
        )

    if progress_callback is not None:
        progress_callback(1.0)

    return {
        "output_path": str(dst_path),
        "codec": codec,
        "ffmpeg_used": ffmpeg_used,
        "warning": warning,
        "frames_written": frames_written,
    }

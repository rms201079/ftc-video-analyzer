from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter

from src.homography import FIELD_SIZE_METERS, ExclusionZone

QUADRANT_NAMES = ("Q1_TL", "Q2_TR", "Q3_BL", "Q4_BR")
CANONICAL_SLOTS = ("R1", "R2", "B1", "B2")
HALF_FIELD_M = FIELD_SIZE_METERS / 2.0

ALLIANCE_COLORS = {
    "red": "#e63946",
    "blue": "#2563eb",
    "unknown": "#64748b",
}


def _track_sort_key(tid: int | str) -> tuple[int, int | str]:
    if isinstance(tid, str) and tid in CANONICAL_SLOTS:
        return (0, CANONICAL_SLOTS.index(tid))
    if isinstance(tid, int):
        return (1, tid)
    return (2, str(tid))


def _default_alliance_for_id(tid: int | str) -> str:
    if isinstance(tid, str):
        if tid.startswith("R"):
            return "red"
        if tid.startswith("B"):
            return "blue"
    return "unknown"


def _normalize_track_id(track_id: int | str) -> int | str:
    return track_id if isinstance(track_id, str) else int(track_id)


def _format_track_label(tid: int | str) -> str:
    return tid if isinstance(tid, str) else f"#{tid}"


def get_quadrant(
    x_m: float,
    y_m: float,
    field_size_m: float = FIELD_SIZE_METERS,
) -> str:
    """Return quadrant label for (x_m, y_m) on a top-left-origin FTC field."""
    half = field_size_m / 2.0
    if y_m < half:
        return "Q1_TL" if x_m < half else "Q2_TR"
    return "Q3_BL" if x_m < half else "Q4_BR"


def _smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    n = len(values)
    if window <= 1 or n < 3:
        return values.astype(np.float64, copy=True)
    eff_window = min(int(window), n)
    if eff_window % 2 == 0:
        eff_window -= 1
    if eff_window < 3:
        return values.astype(np.float64, copy=True)
    return savgol_filter(values.astype(np.float64), window_length=eff_window, polyorder=1)


def compute_robot_metrics(
    track_id: int | str,
    history: Sequence[Sequence[float]],
    total_frames: int,
    fps: float,
    alliance_info: dict[str, Any] | None = None,
    smooth_window: int = 5,
    max_plausible_speed_mps: float = 6.0,
    max_step_dt_s: float = 1.0,
    field_size_m: float = FIELD_SIZE_METERS,
) -> dict[str, Any]:
    """Compute distance, smoothed speed, coverage, and quadrant occupancy for one track."""
    tid = _normalize_track_id(track_id)
    alliance = (alliance_info or {}).get("alliance") or _default_alliance_for_id(tid)
    alliance_conf = float((alliance_info or {}).get("confidence", 0.0))
    quadrant_time = {q: 0.0 for q in QUADRANT_NAMES}

    if not history:
        return {
            "track_id": tid,
            "alliance": alliance,
            "alliance_confidence": round(alliance_conf, 4),
            "total_distance_m": 0.0,
            "avg_speed_mps": 0.0,
            "max_speed_mps": 0.0,
            "real_tracking_pct": 0.0,
            "interpolated_tracking_pct": 0.0,
            "match_coverage_pct": 0.0,
            "real_tracked_frames": 0,
            "interpolated_frames": 0,
            "tracked_frames": 0,
            "scoring_cycles": 0,
            "avg_cycle_time_sec": None,
            "hive_tips_triggered": 0,
            "quadrant_time_s": quadrant_time,
            "trajectory": [],
        }

    ordered = sorted(history, key=lambda row: row[0])
    interp_flags = [bool(len(row) >= 10 and row[9]) for row in ordered]
    arr = np.asarray([row[:9] for row in ordered], dtype=np.float64)
    times = arr[:, 1]
    xs = arr[:, 2]
    ys = arr[:, 3]

    tracked_frames = len(ordered)
    interpolated_frames = sum(1 for flag in interp_flags if flag)
    real_tracked_frames = tracked_frames - interpolated_frames
    real_tracking_pct = (
        min(100.0, (real_tracked_frames / float(total_frames)) * 100.0)
        if total_frames > 0
        else 0.0
    )
    interpolated_tracking_pct = (
        min(100.0, (interpolated_frames / float(total_frames)) * 100.0)
        if total_frames > 0
        else 0.0
    )
    coverage_pct = (
        min(100.0, (tracked_frames / float(total_frames)) * 100.0)
        if total_frames > 0
        else 0.0
    )

    default_dt = (1.0 / fps) if fps > 0 else 0.0

    if tracked_frames == 1:
        q = get_quadrant(float(xs[0]), float(ys[0]), field_size_m=field_size_m)
        quadrant_time[q] = round(default_dt, 3)
        return {
            "track_id": tid,
            "alliance": alliance,
            "alliance_confidence": round(alliance_conf, 4),
            "total_distance_m": 0.0,
            "avg_speed_mps": 0.0,
            "max_speed_mps": 0.0,
            "real_tracking_pct": round(real_tracking_pct, 2),
            "interpolated_tracking_pct": round(interpolated_tracking_pct, 2),
            "match_coverage_pct": round(coverage_pct, 2),
            "real_tracked_frames": real_tracked_frames,
            "interpolated_frames": interpolated_frames,
            "tracked_frames": tracked_frames,
            "scoring_cycles": 0,
            "avg_cycle_time_sec": None,
            "hive_tips_triggered": 0,
            "quadrant_time_s": quadrant_time,
            "trajectory": [
                {
                    "frame_idx": int(row[0]),
                    "time_s": round(float(row[1]), 3),
                    "x_m": round(float(row[2]), 4),
                    "y_m": round(float(row[3]), 4),
                    "conf": round(float(row[8]), 4),
                    "interpolated": is_interp,
                }
                for row, is_interp in zip(ordered, interp_flags)
            ],
        }

    # Smooth positions before differentiating to suppress single-frame bbox jitter
    xs_smooth = _smooth_series(xs, smooth_window)
    ys_smooth = _smooth_series(ys, smooth_window)

    total_distance = 0.0
    raw_speeds: list[float] = []

    for i in range(1, tracked_frames):
        dt = float(times[i] - times[i - 1])
        if dt <= 0.0:
            continue

        # Attribute bounded dwell time to the quadrant occupied during the step
        q = get_quadrant(float(xs[i]), float(ys[i]), field_size_m=field_size_m)
        quadrant_time[q] += min(dt, max_step_dt_s)

        if dt > max_step_dt_s:
            continue

        step_dist = float(np.hypot(xs_smooth[i] - xs_smooth[i - 1], ys_smooth[i] - ys_smooth[i - 1]))
        inst_speed = step_dist / dt
        if inst_speed <= max_plausible_speed_mps:
            total_distance += step_dist
            raw_speeds.append(inst_speed)

    # Also credit the initial observation sample
    if default_dt > 0.0:
        q0 = get_quadrant(float(xs[0]), float(ys[0]), field_size_m=field_size_m)
        quadrant_time[q0] += default_dt

    if raw_speeds:
        speeds_arr = np.asarray(raw_speeds, dtype=np.float64)
        speeds_smooth = _smooth_series(speeds_arr, smooth_window)
        avg_speed = float(np.mean(speeds_smooth))
        max_speed = float(np.max(speeds_smooth))
    else:
        avg_speed = 0.0
        max_speed = 0.0

    return {
        "track_id": tid,
        "alliance": alliance,
        "alliance_confidence": round(alliance_conf, 4),
        "total_distance_m": round(total_distance, 3),
        "avg_speed_mps": round(avg_speed, 3),
        "max_speed_mps": round(max_speed, 3),
        "real_tracking_pct": round(real_tracking_pct, 2),
        "interpolated_tracking_pct": round(interpolated_tracking_pct, 2),
        "match_coverage_pct": round(coverage_pct, 2),
        "real_tracked_frames": real_tracked_frames,
        "interpolated_frames": interpolated_frames,
        "tracked_frames": tracked_frames,
        "scoring_cycles": 0,
        "avg_cycle_time_sec": None,
        "hive_tips_triggered": 0,
        "quadrant_time_s": {q: round(v, 3) for q, v in quadrant_time.items()},
        "trajectory": [
            {
                "frame_idx": int(row[0]),
                "time_s": round(float(row[1]), 3),
                "x_m": round(float(row[2]), 4),
                "y_m": round(float(row[3]), 4),
                "conf": round(float(row[8]), 4),
                "interpolated": is_interp,
            }
            for row, is_interp in zip(ordered, interp_flags)
        ],
    }


def analyze_match(
    tracks_history: dict[int | str, Sequence[Sequence[float]]],
    alliances: dict[int | str, dict[str, Any]],
    total_frames: int,
    fps: float,
    video_meta: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    team_numbers: Mapping[int | str, Any] | None = None,
    field_size_m: float = FIELD_SIZE_METERS,
    smooth_window: int = 5,
) -> dict[str, Any]:
    """Build a scouting-compatible analysis payload across all tracked robots."""
    robots: list[dict[str, Any]] = []
    red_count = 0
    blue_count = 0
    unknown_count = 0
    global_max_speed = 0.0

    for tid in sorted(tracks_history.keys(), key=_track_sort_key):
        metrics = compute_robot_metrics(
            track_id=tid,
            history=tracks_history[tid],
            total_frames=total_frames,
            fps=fps,
            alliance_info=alliances.get(tid),
            smooth_window=smooth_window,
            field_size_m=field_size_m,
        )
        raw_team = (team_numbers or {}).get(tid)
        if isinstance(raw_team, Mapping):
            team_num = raw_team.get("team_number")
            team_conf = float(raw_team.get("confidence", 0.0))
        else:
            team_num = raw_team
            team_conf = 1.0 if team_num else 0.0
        base_tag = _format_track_label(tid)
        metrics["team_number"] = team_num
        metrics["team_confidence"] = round(team_conf, 4)
        metrics["display_label"] = f"{base_tag} #{team_num}" if team_num else base_tag
        robots.append(metrics)
        if metrics["alliance"] == "red":
            red_count += 1
        elif metrics["alliance"] == "blue":
            blue_count += 1
        else:
            unknown_count += 1
        global_max_speed = max(global_max_speed, float(metrics["max_speed_mps"]))

    meta = dict(video_meta or {})
    meta.setdefault("fps", round(float(fps), 3))
    meta.setdefault("total_frames", int(total_frames))

    return {
        "schema_version": "1.0",
        "game": "FTC_BIOBUZZ",
        "field_size_m": round(float(field_size_m), 4),
        "video": meta,
        "config": dict(config or {}),
        "summary": {
            "total_tracks": len(robots),
            "red_robots": red_count,
            "blue_robots": blue_count,
            "unknown_robots": unknown_count,
            "global_max_speed_mps": round(global_max_speed, 3),
        },
        "robots": robots,
    }


def _draw_field_grid(
    ax: plt.Axes,
    field_size_m: float,
    exclusions: Sequence[ExclusionZone] | None = None,
    line_color: str = "#cbd5e1",
) -> None:
    tile_size = field_size_m / 6.0
    for i in range(1, 6):
        pos = i * tile_size
        is_mid = i == 3
        lw = 1.4 if is_mid else 0.7
        ls = "--" if is_mid else "-"
        alpha = 0.75 if is_mid else 0.45
        ax.axvline(pos, color=line_color, linewidth=lw, linestyle=ls, alpha=alpha, zorder=1)
        ax.axhline(pos, color=line_color, linewidth=lw, linestyle=ls, alpha=alpha, zorder=1)

    if exclusions:
        for x_min, y_min, x_max, y_max in exclusions:
            rect = patches.Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                linewidth=1.5,
                edgecolor="#ef4444",
                facecolor="#ef4444",
                alpha=0.22,
                zorder=2,
            )
            ax.add_patch(rect)

    ax.set_xlim(0.0, field_size_m)
    ax.set_ylim(field_size_m, 0.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")


def render_field_figure(
    tracks_history: dict[int | str, Sequence[Sequence[float]]],
    alliances: dict[int | str, dict[str, Any]] | None = None,
    team_numbers: Mapping[int | str, Any] | None = None,
    field_size_m: float = FIELD_SIZE_METERS,
    exclusions: Sequence[ExclusionZone] | None = None,
) -> Figure:
    """Render a 2-panel top-down FTC field figure: trajectories and position heatmap."""
    alliances = alliances or {}
    fig, (ax_traj, ax_heat) = plt.subplots(1, 2, figsize=(11.5, 5.4), dpi=120)

    # Left panel: trajectories colored by hindsight alliance
    ax_traj.set_facecolor("#f8fafc")
    _draw_field_grid(ax_traj, field_size_m, exclusions=exclusions, line_color="#94a3b8")
    ax_traj.set_title("Traiectorii roboți (Top-Down)")

    all_x: list[float] = []
    all_y: list[float] = []
    plotted_any = False

    for tid in sorted(tracks_history.keys(), key=_track_sort_key):
        rows = tracks_history[tid]
        if not rows:
            continue
        plotted_any = True
        ordered = sorted(rows, key=lambda r: r[0])
        xs = np.array([float(r[2]) for r in ordered], dtype=np.float64)
        ys = np.array([float(r[3]) for r in ordered], dtype=np.float64)

        in_bounds = (
            (xs >= 0.0) & (xs <= field_size_m) & (ys >= 0.0) & (ys <= field_size_m)
        )
        all_x.extend(xs[in_bounds].tolist())
        all_y.extend(ys[in_bounds].tolist())

        alliance = alliances.get(tid, {}).get("alliance") or _default_alliance_for_id(tid)
        color = ALLIANCE_COLORS.get(alliance, ALLIANCE_COLORS["unknown"])
        raw_team = (team_numbers or {}).get(tid)
        team_num = raw_team.get("team_number") if isinstance(raw_team, Mapping) else raw_team
        tag = _format_track_label(tid)
        display_tag = f"{tag} #{team_num}" if team_num else tag
        label = f"{display_tag} ({alliance})"
        ax_traj.plot(xs, ys, color=color, linewidth=2.0, alpha=0.85, label=label, zorder=3)
        ax_traj.scatter(xs[0], ys[0], color=color, s=36, marker="o", edgecolor="white", linewidth=0.8, zorder=4)
        ax_traj.scatter(xs[-1], ys[-1], color=color, s=55, marker="s", edgecolor="white", linewidth=0.8, zorder=4)
        ax_traj.text(
            xs[-1] + 0.05,
            ys[-1] - 0.05,
            display_tag,
            fontsize=8,
            fontweight="bold",
            color=color,
            zorder=5,
        )

    if plotted_any:
        ax_traj.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    # Quadrant corner tags
    pad = 0.08
    ax_traj.text(pad, pad + 0.10, "Q1_TL", fontsize=7, color="#475569", alpha=0.75)
    ax_traj.text(field_size_m - pad, pad + 0.10, "Q2_TR", fontsize=7, color="#475569", alpha=0.75, ha="right")
    ax_traj.text(pad, field_size_m - pad, "Q3_BL", fontsize=7, color="#475569", alpha=0.75)
    ax_traj.text(field_size_m - pad, field_size_m - pad, "Q4_BR", fontsize=7, color="#475569", alpha=0.75, ha="right")

    # Right panel: smoothed 2D position heatmap
    ax_heat.set_facecolor("#0f0a19")
    bins = 36
    if all_x and all_y:
        hist, _, _ = np.histogram2d(
            all_x,
            all_y,
            bins=bins,
            range=[[0.0, field_size_m], [0.0, field_size_m]],
        )
        heat = gaussian_filter(hist.T, sigma=1.4)
    else:
        heat = np.zeros((bins, bins), dtype=np.float64)

    im = ax_heat.imshow(
        heat,
        extent=[0.0, field_size_m, field_size_m, 0.0],
        origin="upper",
        cmap="inferno",
        interpolation="bilinear",
        aspect="equal",
        zorder=0,
    )
    _draw_field_grid(ax_heat, field_size_m, exclusions=exclusions, line_color="#e2e8f0")
    ax_heat.set_title("Heatmap poziții (3.6576 m × 3.6576 m)")
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
    cbar.set_label("Densitate poziții")

    fig.tight_layout()
    return fig


def export_json(
    payload: dict[str, Any],
    output_path: Path | str | None = None,
) -> str:
    """Serialize analysis payload as formatted JSON and optionally write to disk."""
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(raw, encoding="utf-8")
    return raw

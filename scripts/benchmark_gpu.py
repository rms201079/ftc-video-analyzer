from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Ensure workspace root is on sys.path when invoked as `python scripts/benchmark_gpu.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch

import src.tracker as tracker_mod
from src.detector import RobotDetector
from src.homography import FIELD_SIZE_METERS, FieldHomography
from src.ocr import get_ocr_device, is_easyocr_available, read_team_number
from src.reid import extract_robot_signature, extract_robot_signatures_batch, get_reid_device
from src.tracker import SLOT_IDS, RobotTracker, smooth_and_repair_tracks
from src.visualizer import render_annotated_video


def _trapezoid_corners(width: int, height: int) -> list[tuple[float, float]]:
    """Real oblique FTC BIOBUZZ camera field trapezoid (matches data/match.mp4)."""
    return [
        (width * 0.2836, height * 0.4182),
        (width * 0.7179, height * 0.4136),
        (width * 0.9739, height * 0.7045),
        (width * 0.0326, height * 0.6909),
    ]


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _analyze_id_switches(
    raw_history: dict[str, list[list[float]]],
    fps: float,
    crossing_dist_m: float = 0.75,
    jump_dist_m: float = 0.65,
    swap_speed_mps: float = 4.5,
) -> dict[str, Any]:
    """Analyze tracks for close crossings, rail-region jumps, and potential ID switches."""
    # Map frame_idx -> {slot_id: (x_m, y_m, x1, y1, x2, y2, conf)}
    by_frame: dict[int, dict[str, list[float]]] = {}
    for sid in SLOT_IDS:
        for row in raw_history.get(sid, []):
            fidx = int(row[0])
            by_frame.setdefault(fidx, {})[sid] = row

    sorted_frames = sorted(by_frame.keys())
    crossing_episodes = 0
    in_crossing: set[tuple[str, str]] = set()
    crossing_events: list[dict[str, Any]] = []

    for fidx in sorted_frames:
        active = by_frame[fidx]
        sids = sorted(active.keys())
        current_close: set[tuple[str, str]] = set()
        for i in range(len(sids)):
            for j in range(i + 1, len(sids)):
                sa, sb = sids[i], sids[j]
                ra, rb = active[sa], active[sb]
                dist = math.hypot(ra[2] - rb[2], ra[3] - rb[3])
                if dist < crossing_dist_m:
                    pair = (sa, sb)
                    current_close.add(pair)
                    if pair not in in_crossing:
                        crossing_episodes += 1
                        crossing_events.append(
                            {
                                "frame": fidx,
                                "time_s": round(fidx / fps, 2),
                                "pair": f"{sa}-{sb}",
                                "min_dist_m": round(dist, 3),
                            }
                        )
        in_crossing = current_close

    # Detect sudden jumps / potential ID switches per slot
    jump_events: list[dict[str, Any]] = []
    mutual_swaps: list[dict[str, Any]] = []
    for sid in SLOT_IDS:
        rows = sorted(raw_history.get(sid, []), key=lambda r: int(r[0]))
        for prev_r, cur_r in zip(rows[:-1], rows[1:]):
            f_prev, f_cur = int(prev_r[0]), int(cur_r[0])
            dt = max(1e-4, float(cur_r[1] - prev_r[1]))
            dist = math.hypot(cur_r[2] - prev_r[2], cur_r[3] - prev_r[3])
            speed = dist / dt
            # Flag suspicious jumps on short gaps (<= 10 frames)
            if (f_cur - f_prev) <= 10 and (dist >= jump_dist_m or (dist >= 0.35 and speed >= swap_speed_mps)):
                near_other = None
                for other_sid, other_r in by_frame.get(f_prev, {}).items():
                    if other_sid == sid:
                        continue
                    d_to_other_prev = math.hypot(cur_r[2] - other_r[2], cur_r[3] - other_r[3])
                    if d_to_other_prev < 0.45:
                        near_other = other_sid
                        break
                ev = {
                    "slot": sid,
                    "from_frame": f_prev,
                    "to_frame": f_cur,
                    "dist_m": round(dist, 3),
                    "speed_mps": round(speed, 2),
                    "jumped_to_other_slot_prev_pos": near_other,
                }
                jump_events.append(ev)
                if near_other is not None:
                    mutual_swaps.append(ev)

    return {
        "crossing_episodes": crossing_episodes,
        "crossing_events": crossing_events[:10],
        "suspicious_jumps": len(jump_events),
        "jump_events": jump_events[:10],
        "suspected_id_switches": len(mutual_swaps),
        "mutual_swaps": mutual_swaps[:10],
    }


def _parse_allowed_teams(spec: str | None) -> dict[str, list[str]] | list[str] | None:
    """Parse '--allowed-teams' as flat '25631,36596,24261,11556' or 'red:25631,36596;blue:24261,11556'."""
    if not spec or not spec.strip():
        return None
    raw = spec.strip()
    if ":" in raw:
        grouped: dict[str, list[str]] = {"red": [], "blue": []}
        for chunk in raw.split(";"):
            chunk = chunk.strip()
            if not chunk or ":" not in chunk:
                continue
            alliance, nums = chunk.split(":", 1)
            key = alliance.strip().lower()
            if key in grouped:
                grouped[key].extend(t.strip() for t in nums.split(",") if t.strip())
        return grouped if (grouped["red"] or grouped["blue"]) else None
    teams = [t.strip() for t in raw.split(",") if t.strip()]
    return teams or None


def _build_default_match_robot_refs(
    video_path: Path,
    homography: FieldHomography,
) -> dict[str, dict[str, Any]]:
    """Build One-Shot Re-ID visual references for all 4 slots (R1, R2, B1, B2) on data/match.mp4."""
    # Verified clean crops on data/match.mp4 (1992x1100):
    # R1 (#25631, Red), R2 (#36596, Red), B1 (#24261, Blue), B2 (#11556, Blue)
    ref_specs: dict[str, tuple[int, tuple[float, float, float, float]]] = {
        "R1": (0, (473.8, 390.3, 648.6, 531.0)),
        "R2": (520, (1225.2, 386.3, 1357.8, 540.2)),
        "B1": (950, (908.0, 520.0, 1124.0, 690.0)),
        "B2": (0, (1540.8, 496.5, 1807.4, 720.6)),
    }
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    refs: dict[str, dict[str, Any]] = {}
    frame_cache: dict[int, np.ndarray] = {}
    try:
        for sid, (fidx, bbox) in ref_specs.items():
            if fidx not in frame_cache:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ret, fr = cap.read()
                if not ret:
                    continue
                frame_cache[fidx] = fr
            fr = frame_cache[fidx]
            sig = extract_robot_signature(fr, bbox)
            if sig is None:
                continue
            pos_m = homography.project_footpoint(bbox)
            refs[sid] = {
                "slot_id": sid,
                "frame_idx": fidx,
                "bbox": bbox,
                "pos_m": pos_m,
                "signature": sig,
            }
    finally:
        cap.release()
    return refs


def run_benchmark(
    video_path: Path,
    output_replay: Path,
    max_frames: int | None = None,
    warmup_frames: int = 5,
    conf_infer: float = 0.20,
    conf_init: float = 0.45,
    filter_persons: bool = True,
    enable_ocr: bool = True,
    allowed_teams: dict[str, list[str]] | list[str] | None = None,
    enroll_refs: bool = False,
    frame_stride: int = 1,
    skip_replay: bool = False,
) -> dict[str, Any]:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print("=== FTC BIOBUZZ End-to-End GPU Benchmark ===")
    print(f"Device       : {gpu_name} (CUDA available: {torch.cuda.is_available()}, PyTorch {torch.__version__})")
    print(f"Video        : {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frames = total_video_frames if max_frames is None else min(total_video_frames, int(max_frames))
    print(
        f"Video info   : {width}x{height} @ {fps:.2f} fps | total={total_video_frames} frames "
        f"({total_video_frames / fps:.2f}s) | benchmark={target_frames} frames (stride={frame_stride})"
    )

    # Cold init timings
    t_init0 = time.perf_counter()
    corners = _trapezoid_corners(width, height)
    homography = FieldHomography(corners, field_size_m=FIELD_SIZE_METERS)
    detector = RobotDetector(
        artifacts_dir=ROOT_DIR / "artifacts",
        conf=conf_init,
        iou=0.45,
        filter_persons=filter_persons,
        merge_fragments=True,
    )
    reid_dev = get_reid_device()
    ocr_dev = get_ocr_device() if (enable_ocr and is_easyocr_available()) else "disabled"
    init_s = time.perf_counter() - t_init0
    print(
        f"Modules      : Detector={detector.backend}({detector.device}) | "
        f"Re-ID={reid_dev} | OCR={ocr_dev} | filter_persons={filter_persons} | init={init_s:.2f}s"
    )

    # Warmup pass on first few frames (not counted in benchmark stats)
    warmup_imgs: list[np.ndarray] = []
    for _ in range(min(warmup_frames, target_frames)):
        ret, fr = cap.read()
        if not ret:
            break
        warmup_imgs.append(fr)

    if warmup_imgs:
        print(f"Warming up GPU pipelines on {len(warmup_imgs)} frames (YOLO + Re-ID + OCR)...")
        for fr in warmup_imgs:
            w_dets = detector.detect(
                fr,
                conf=conf_infer,
                filter_persons=filter_persons,
                merge_fragments=True,
                homography=homography,
            )
            if w_dets:
                extract_robot_signatures_batch(fr, [d.xyxy for d in w_dets])
                if enable_ocr and is_easyocr_available():
                    read_team_number(fr, w_dets[0].xyxy)
        detector.person_filter_calls = 0
        _cuda_sync()

    # Reset video to frame 0 for clean end-to-end benchmark
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Per-frame timing accumulators (seconds)
    decode_times: list[float] = []
    yolo_times: list[float] = []
    yolo_robot_only_times: list[float] = []
    reid_times: list[float] = []
    reid_crops_total = 0
    ocr_call_times: list[float] = []
    ocr_frame_times: list[float] = []
    track_homog_times: list[float] = []
    total_compute_times: list[float] = []

    raw_boxes_total = 0
    merged_boxes_total = 0
    fragments_merged_total = 0

    # Per-frame scratch accumulators for nested tracker callbacks
    _cur_reid_s = 0.0
    _cur_ocr_s = 0.0

    orig_extract_batch = tracker_mod.extract_robot_signatures_batch

    def _timed_extract_batch(frame: np.ndarray, bboxes: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal _cur_reid_s, reid_crops_total
        _cuda_sync()
        t0 = time.perf_counter()
        res = orig_extract_batch(frame, bboxes, *args, **kwargs)
        _cuda_sync()
        dt = time.perf_counter() - t0
        _cur_reid_s += dt
        reid_crops_total += len(bboxes)
        return res

    def _timed_ocr_reader(frame: np.ndarray, bbox: Any, **kwargs: Any) -> tuple[str | None, float, str]:
        nonlocal _cur_ocr_s
        _cuda_sync()
        t0 = time.perf_counter()
        res = read_team_number(frame, bbox, **kwargs)
        _cuda_sync()
        dt = time.perf_counter() - t0
        _cur_ocr_s += dt
        ocr_call_times.append(dt)
        return res

    robot_refs = _build_default_match_robot_refs(video_path, homography) if enroll_refs else None
    if robot_refs:
        print("One-Shot Refs: " + ", ".join(
            f"{sid}@f{r['frame_idx']}(hint={r['signature'].alliance_hint})" for sid, r in robot_refs.items()
        ))
    if allowed_teams is not None:
        print(f"Allowed teams: {allowed_teams}")

    tracker = RobotTracker(
        homography=homography,
        fps=fps,
        red_side="left",
        conf_thresh=conf_init,
        low_conf_thresh=conf_infer,
        ignore_outside_field=True,
        robot_refs=robot_refs,
        enable_ocr=enable_ocr,
        allowed_teams=allowed_teams,
        ocr_reader_fn=_timed_ocr_reader,
    )

    tracker_mod.extract_robot_signatures_batch = _timed_extract_batch
    wall_t0 = time.perf_counter()
    analyzed_frames = 0
    try:
        for frame_idx in range(target_frames):
            td0 = time.perf_counter()
            ret, frame = cap.read()
            td1 = time.perf_counter()
            if not ret:
                break

            if frame_idx % frame_stride != 0:
                continue

            decode_times.append(td1 - td0)

            # Stage 1: YOLO detector (geometric filter + conditional person filter + fragment merge)
            _cuda_sync()
            ty0 = time.perf_counter()
            dets = detector.detect(
                frame,
                conf=conf_infer,
                filter_persons=filter_persons,
                merge_fragments=True,
                homography=homography,
            )
            _cuda_sync()
            ty1 = time.perf_counter()
            yolo_s = ty1 - ty0
            yolo_times.append(yolo_s)

            raw_boxes_total += detector.last_raw_count
            merged_boxes_total += detector.last_merged_count
            fragments_merged_total += max(0, detector.last_raw_count - detector.last_merged_count)

            # Stage 2/3/4: Tracker update (contains instrumented Re-ID + OCR + Homography/Kalman)
            _cur_reid_s = 0.0
            _cur_ocr_s = 0.0
            _cuda_sync()
            tt0 = time.perf_counter()
            tracker.update(dets, frame_idx=frame_idx, time_s=frame_idx / fps, frame_bgr=frame)
            _cuda_sync()
            tt1 = time.perf_counter()

            tracker_total_s = tt1 - tt0
            pure_track_s = max(0.0, tracker_total_s - _cur_reid_s - _cur_ocr_s)

            reid_times.append(_cur_reid_s)
            ocr_frame_times.append(_cur_ocr_s)
            track_homog_times.append(pure_track_s)
            total_compute_times.append(yolo_s + tracker_total_s)

            analyzed_frames += 1
            if analyzed_frames % 150 == 0 or frame_idx == target_frames - 1:
                elapsed = time.perf_counter() - wall_t0
                print(
                    f"  Progress: {frame_idx + 1}/{target_frames} frames "
                    f"({analyzed_frames / max(elapsed, 1e-6):.1f} end-to-end fps, "
                    f"slots={tracker.initialized_count}/4, ocr_calls={len(ocr_call_times)})"
                )
    finally:
        tracker_mod.extract_robot_signatures_batch = orig_extract_batch
        cap.release()

    wall_total_s = time.perf_counter() - wall_t0

    # Quick 30-frame probe of YOLO robot-only (filter_persons=False) to quantify person-filter overhead
    if filter_persons and warmup_imgs:
        _cuda_sync()
        for fr in warmup_imgs:
            tp0 = time.perf_counter()
            detector.detect(fr, conf=conf_infer, filter_persons=False, merge_fragments=True)
            _cuda_sync()
            yolo_robot_only_times.append(time.perf_counter() - tp0)

    raw_history = tracker.get_history()
    repaired_history = smooth_and_repair_tracks(raw_history, fps=fps, frame_stride=frame_stride)
    predicted_history = tracker.get_predicted_history()
    team_numbers = tracker.get_team_numbers()
    alliances = tracker.get_alliances()

    id_diag = _analyze_id_switches(raw_history, fps=fps)

    # Render annotated debug replay video
    replay_info: dict[str, Any] | None = None
    replay_s = 0.0
    if not skip_replay:
        print(f"\nRendering annotated replay to {output_replay} ({target_frames} frames)...")
        tr0 = time.perf_counter()
        replay_info = render_annotated_video(
            video_path=video_path,
            tracker_history=repaired_history,
            homography=homography,
            output_path=output_replay,
            predicted_history=predicted_history,
            team_numbers=team_numbers,
            frame_stride=frame_stride,
            draw_field_polygon=True,
            draw_footpoint=True,
            trail_length=25,
            max_frames=target_frames,
        )
        replay_s = time.perf_counter() - tr0
        print(
            f"Replay saved : {replay_info['output_path']} "
            f"(codec={replay_info['codec']}, frames={replay_info['frames_written']}, time={replay_s:.2f}s)"
        )

    def _ms(vals: list[float]) -> float:
        return (sum(vals) / len(vals) * 1000.0) if vals else 0.0

    yolo_ms = _ms(yolo_times)
    yolo_robot_only_ms = _ms(yolo_robot_only_times)
    reid_ms = _ms(reid_times)
    ocr_amortized_ms = _ms(ocr_frame_times)
    ocr_per_call_ms = _ms(ocr_call_times)
    track_ms = _ms(track_homog_times)
    decode_ms = _ms(decode_times)
    compute_ms = _ms(total_compute_times)

    compute_fps = 1000.0 / compute_ms if compute_ms > 0 else 0.0
    end_to_end_fps = analyzed_frames / max(wall_total_s, 1e-6)

    stages_ms = {
        "YOLO11n (detector.py)": yolo_ms,
        "MobileNetV3 Re-ID (reid.py)": reid_ms,
        "OCR amortized (ocr.py)": ocr_amortized_ms,
        "Tracking + Homography (tracker.py + homography.py)": track_ms,
        "Video Decode (cv2.VideoCapture)": decode_ms,
    }
    bottleneck_stage = max(stages_ms.items(), key=lambda kv: kv[1])

    print("\n================ BENCHMARK SUMMARY (RTX 2060 / CUDA) ================")
    print(f"Analyzed frames              : {analyzed_frames} (wall={wall_total_s:.2f}s)")
    print(f"Video decode (CPU)           : {decode_ms:7.2f} ms/frame ({1000.0 / max(decode_ms, 1e-6):6.1f} fps)")
    print(f"1. YOLO11n (detector.py)     : {yolo_ms:7.2f} ms/frame ({1000.0 / max(yolo_ms, 1e-6):6.1f} fps)")
    if filter_persons and yolo_robot_only_ms > 0:
        person_est_ms = max(0.0, yolo_ms - yolo_robot_only_ms)
        print(
            f"   ├─ Robot YOLO + merge     : {yolo_robot_only_ms:7.2f} ms/frame\n"
            f"   └─ Person filter (yolo11n): {person_est_ms:7.2f} ms/frame"
        )
    print(
        f"2. MobileNetV3 Re-ID         : {reid_ms:7.2f} ms/frame ({1000.0 / max(reid_ms, 1e-6):6.1f} fps) "
        f"[total crops={reid_crops_total}]"
    )
    print(
        f"3. OCR (EasyOCR)             : {ocr_per_call_ms:7.2f} ms/call  | "
        f"{ocr_amortized_ms:6.2f} ms/frame amortized ({len(ocr_call_times)} calls)"
    )
    print(
        f"4. Tracking + Homography     : {track_ms:7.2f} ms/frame ({1000.0 / max(track_ms, 1e-6):6.1f} fps)"
    )
    print("---------------------------------------------------------------------")
    print(f"Total Pipeline Compute       : {compute_ms:7.2f} ms/frame -> {compute_fps:6.1f} FPS")
    print(f"Total End-to-End (+ decode)  : {compute_ms + decode_ms:7.2f} ms/frame -> {end_to_end_fps:6.1f} FPS")
    print(f"Primary Bottleneck           : {bottleneck_stage[0]} ({bottleneck_stage[1]:.2f} ms/frame)")
    print("---------------------------------------------------------------------")
    print(
        f"Detections: raw={raw_boxes_total} -> merged={merged_boxes_total} "
        f"(fragments_merged={fragments_merged_total}) | "
        f"person_filter_calls={detector.person_filter_calls}/{analyzed_frames} | "
        f"reid_deep_frames={tracker.reid_deep_frames} (skipped={tracker.reid_skipped_frames}) | "
        f"edge_clamped={tracker.edge_clamped_count} | edge_dropped={tracker.edge_dropped_count}"
    )

    print("\n=== Per-Slot Summary (R1, R2, B1, B2) ===")
    for sid in SLOT_IDS:
        raw_n = len(raw_history[sid])
        rep_n = len(repaired_history[sid])
        pred_n = len(predicted_history[sid])
        tinfo = team_numbers[sid]
        ainfo = alliances[sid]
        print(
            f"  {sid}: label={tinfo['display_label']:10s} | raw={raw_n:4d} | repaired={rep_n:4d} | "
            f"pred={pred_n:4d} | alliance_conf={ainfo['confidence']:.2f} | ocr_votes={tinfo['votes']}"
        )

    print("\n=== ID-Switch & Crossing Diagnostics ===")
    print(f"  Close crossing episodes (<0.75m) : {id_diag['crossing_episodes']}")
    print(f"  Suspicious jumps                 : {id_diag['suspicious_jumps']}")
    print(f"  Suspected ID switches (swaps)    : {id_diag['suspected_id_switches']}")
    if id_diag["crossing_events"]:
        print(f"  Sample crossings                 : {id_diag['crossing_events'][:5]}")
    if id_diag["jump_events"]:
        print(f"  Sample jumps                     : {id_diag['jump_events'][:5]}")

    return {
        "analyzed_frames": analyzed_frames,
        "compute_fps": compute_fps,
        "end_to_end_fps": end_to_end_fps,
        "stages_ms": stages_ms,
        "ocr_calls": len(ocr_call_times),
        "ocr_per_call_ms": ocr_per_call_ms,
        "id_diag": id_diag,
        "replay_info": replay_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end GPU benchmark & debug replay generator.")
    parser.add_argument("--video", type=Path, default=ROOT_DIR / "data/match.mp4")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "exports/debug_replay.mp4")
    parser.add_argument("--frames", type=int, default=0, help="Max frames to process (0 = full clip).")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--no-person-filter", action="store_true")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument(
        "--allowed-teams",
        type=str,
        default="",
        help="Comma-separated team numbers (e.g. '25631,36596,24261,11556') or 'red:...;blue:...'",
    )
    parser.add_argument(
        "--enroll-refs",
        action="store_true",
        help="Pre-enroll One-Shot Re-ID visual references for R1, R2, B1, B2 on data/match.mp4.",
    )
    parser.add_argument("--skip-replay", action="store_true")
    args = parser.parse_args()

    run_benchmark(
        video_path=args.video,
        output_replay=args.output,
        max_frames=None if args.frames <= 0 else args.frames,
        warmup_frames=args.warmup,
        filter_persons=not args.no_person_filter,
        enable_ocr=not args.no_ocr,
        allowed_teams=_parse_allowed_teams(args.allowed_teams),
        enroll_refs=bool(args.enroll_refs),
        frame_stride=max(1, args.stride),
        skip_replay=args.skip_replay,
    )


if __name__ == "__main__":
    main()

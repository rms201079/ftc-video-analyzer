from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

# Ensure workspace root is on sys.path when invoked as `python scripts/debug_pipeline.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.detector import RobotDetector
from src.homography import FIELD_MARGIN_M, FIELD_SIZE_METERS, FieldHomography, bbox_footpoint
from src.ocr import get_ocr_device
from src.reid import extract_robot_signature, extract_robot_signatures_batch, get_reid_device
from src.tracker import SLOT_IDS, RobotTracker, smooth_and_repair_tracks


def _default_corners(width: int, height: int) -> list[tuple[float, float]]:
    mx = float(int(width * 0.10))
    my = float(int(height * 0.12))
    return [
        (mx, my),
        (width - mx, my),
        (width - mx, height - my),
        (mx, height - my),
    ]


def _trapezoid_corners(width: int, height: int) -> list[tuple[float, float]]:
    """Real oblique FTC BIOBUZZ camera field trapezoid (matches data/match.mp4)."""
    return [
        (width * 0.2836, height * 0.4182),  # TL (~565, 460 on 1992x1100)
        (width * 0.7179, height * 0.4136),  # TR (~1430, 455)
        (width * 0.9739, height * 0.7045),  # BR (~1940, 775)
        (width * 0.0326, height * 0.6909),  # BL (~65, 760)
    ]


def run_diagnostic(
    video_path: Path,
    max_frames: int = 30,
    start_frame: int = 0,
    conf_infer: float = 0.20,
    conf_init: float = 0.45,
    filter_persons: bool = True,
    use_trapezoid: bool = False,
) -> None:
    print(f"=== FTC Video Analyzer Pipeline Diagnostic ===")
    print(f"Video: {video_path}")
    print(f"Params: start_frame={start_frame}, max_frames={max_frames}, conf_infer={conf_infer}, conf_init={conf_init}, "
          f"filter_persons={filter_persons}, use_trapezoid={use_trapezoid}")
    print(f"Re-ID device: {get_reid_device()} | OCR device: {get_ocr_device()}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video info: {width}x{height} @ {fps:.2f} fps, total_frames={total_frames}")

    corners = _trapezoid_corners(width, height) if use_trapezoid else _default_corners(width, height)
    print(f"Corners (TL, TR, BR, BL): {corners}")
    homography = FieldHomography(corners, field_size_m=FIELD_SIZE_METERS)
    print(f"Homography matrix row 2 (perspective denom coeffs): {homography.matrix[2].tolist()}")

    detector = RobotDetector(
        artifacts_dir=ROOT_DIR / "artifacts",
        conf=conf_init,
        iou=0.45,
        filter_persons=filter_persons,
    )
    print(f"Detector loaded: model={detector.model_path}, backend={detector.backend}, device={detector.device}")

    tracker = RobotTracker(
        homography=homography,
        fps=fps,
        red_side="left",
        conf_thresh=conf_init,
        low_conf_thresh=conf_infer,
        ignore_outside_field=True,
    )

    totals = {
        "frames": 0,
        "yolo_raw": 0,
        "after_person_filter": 0,
        "after_fragment_merge": 0,
        "fragments_merged": 0,
        "pass_conf_floor": 0,
        "pass_valid_ground": 0,
        "pass_field_meters": 0,
        "edge_clamped": 0,
        "edge_dropped": 0,
        "reid_ok": 0,
        "reid_none": 0,
        "reid_exc": 0,
        "tracker_in_cands": 0,
        "tracker_after_dedup": 0,
        "tracker_out_active": 0,
    }

    first_3_boxes_logged = False
    first_frame_footpoints_logged = False

    try:
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
        for offset in range(max_frames):
            frame_idx = int(start_frame) + offset
            ret, frame = cap.read()
            if not ret:
                break
            totals["frames"] += 1

            # 1. Raw YOLO before person filter and fragment merging
            raw_dets = detector.detect(frame, conf=conf_infer, filter_persons=False, merge_fragments=False)
            totals["yolo_raw"] += len(raw_dets)

            if not first_3_boxes_logged and raw_dets:
                print("\n[Stage 1] First 3 raw YOLO boxes [x1, y1, x2, y2, conf]:")
                for d in raw_dets[:3]:
                    print(f"  [{d.x1:.1f}, {d.y1:.1f}, {d.x2:.1f}, {d.y2:.1f}, {d.conf:.3f}]")
                first_3_boxes_logged = True

            # 1b. After person filter (before merge) and after fragment merge
            if filter_persons:
                dets_no_merge = detector.detect(frame, conf=conf_infer, filter_persons=True, merge_fragments=False)
            else:
                dets_no_merge = raw_dets
            totals["after_person_filter"] += len(dets_no_merge)

            dets = detector.detect(frame, conf=conf_infer, filter_persons=filter_persons, merge_fragments=True)
            totals["after_fragment_merge"] += len(dets)
            totals["fragments_merged"] += max(0, len(dets_no_merge) - len(dets))

            # 2. Homography / footpoint check (with perimeter-occlusion stabilization)
            surviving_for_reid = []
            if not first_frame_footpoints_logged and dets:
                print(f"\n[Stage 2] Frame {frame_idx} footpoints & field projection (margin={FIELD_MARGIN_M}m):")
            for d in dets:
                if d.conf >= conf_infer:
                    totals["pass_conf_floor"] += 1
                fx, fy = bbox_footpoint(d.xyxy)
                denom = float(
                    homography.matrix[2, 0] * fx
                    + homography.matrix[2, 1] * fy
                    + homography.matrix[2, 2]
                )
                valid_ground = homography.is_valid_ground_pixel(fx, fy)
                if valid_ground:
                    totals["pass_valid_ground"] += 1
                x_m, y_m, accepted, was_clamped = homography.project_stabilized_footpoint(
                    d.xyxy,
                    margin_m=FIELD_MARGIN_M,
                )
                if accepted:
                    totals["pass_field_meters"] += 1
                    surviving_for_reid.append(d)
                    if was_clamped:
                        totals["edge_clamped"] += 1
                else:
                    totals["edge_dropped"] += 1

                if not first_frame_footpoints_logged and dets:
                    print(
                        f"  box_conf={d.conf:.3f} foot=({fx:.1f}, {fy:.1f}) "
                        f"denom={denom:.6f} valid_ground={valid_ground} "
                        f"proj=({x_m:.3f}m, {y_m:.3f}m) accepted={accepted} clamped={was_clamped}"
                    )
            if not first_frame_footpoints_logged and dets:
                first_frame_footpoints_logged = True

            # 3. Re-ID check (single + batch)
            if surviving_for_reid:
                try:
                    sigs = extract_robot_signatures_batch(frame, [d.xyxy for d in surviving_for_reid])
                    for s in sigs:
                        if s is not None:
                            totals["reid_ok"] += 1
                        else:
                            totals["reid_none"] += 1
                except Exception:
                    totals["reid_exc"] += 1
                    traceback.print_exc()

            # 4. Tracker step
            cands = tracker._filter_candidates(dets, frame_bgr=frame)
            deduped = tracker._deduplicate_candidates(cands)
            totals["tracker_in_cands"] += len(cands)
            totals["tracker_after_dedup"] += len(deduped)

            active = tracker.update(dets, frame_idx=frame_idx, time_s=frame_idx / fps, frame_bgr=frame)
            totals["tracker_out_active"] += len(active)
    finally:
        cap.release()

    raw_hist = tracker.get_history()
    repaired = smooth_and_repair_tracks(raw_hist, fps=fps, frame_stride=1)

    print("\n=== Stage-by-Stage Totals (across processed frames) ===")
    for k, v in totals.items():
        print(f"  {k:22s}: {v}")

    print("\n=== Per-Slot Output Counts ===")
    for sid in SLOT_IDS:
        slot = tracker.slots[sid]
        print(
            f"  {sid}: init={slot.initialized} raw_pts={len(raw_hist[sid])} "
            f"repaired_pts={len(repaired[sid])} missed={slot.frames_missed} "
            f"last_pos={slot.last_pos} vel={tuple(round(v, 3) for v in slot.velocity)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostic script for FTC video analyzer pipeline.")
    parser.add_argument("--video", type=Path, default=ROOT_DIR / "data/match.mp4")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--conf-infer", type=float, default=0.20)
    parser.add_argument("--conf-init", type=float, default=0.45)
    parser.add_argument("--no-person-filter", action="store_true")
    parser.add_argument("--trapezoid", action="store_true")
    args = parser.parse_args()

    run_diagnostic(
        video_path=args.video,
        max_frames=args.frames,
        start_frame=args.start_frame,
        conf_infer=args.conf_infer,
        conf_init=args.conf_init,
        filter_persons=not args.no_person_filter,
        use_trapezoid=args.trapezoid,
    )


if __name__ == "__main__":
    main()

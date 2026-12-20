#!/usr/bin/env python3
"""
FTC Video Analyzer - Modular Training Pipeline (Colab T4 Factory).

Supports two reproducible stages:
  1. --stage prepare : Environment audit, smart frame extraction (dedup + blur filter),
                       zero-shot auto-labeling with YOLOWorld, geometric box filtering,
                       train/val split, data.yaml generation, and human-in-the-loop previews.
  2. --stage train   : Fine-tuning YOLO11n on the curated dataset, ONNX export for Mac/CPU,
                       metric artifacts copy, and model_card.json generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO, YOLOE, YOLOWorld

VIDEO_EXTENSIONS = {".mp4", ".mov"}
DEFAULT_WORLD_CLASSES = [
    "robot",
    "wheeled robot",
    "robotics competition robot",
    "FTC robot",
]


def audit_environment() -> dict[str, Any]:
    """Print and return GPU, Torch, Ultralytics, and OpenCV versions."""
    import ultralytics

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "CPU only"
    info = {
        "python": sys.version.split()[0],
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "opencv_version": cv2.__version__,
    }
    print("=" * 68)
    print("ENVIRONMENT AUDIT")
    print("=" * 68)
    print(f"Python         : {info['python']}")
    print(f"CUDA available : {info['cuda_available']}")
    print(f"GPU            : {info['gpu_name']}")
    print(f"torch          : {info['torch_version']}")
    print(f"ultralytics    : {info['ultralytics_version']}")
    print(f"opencv-python  : {info['opencv_version']}")
    print("=" * 68)
    return info


def find_video_file(explicit_path: str | None, base_dir: Path) -> Path:
    """Locate a video file from an explicit path or by searching cwd, /content, and /content/drive."""
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Specified video file not found: {path}")
        return path

    search_roots: list[Path] = []
    for candidate_root in [Path.cwd(), base_dir, Path("/content"), Path("/content/drive")]:
        resolved = candidate_root.resolve()
        if resolved.exists() and resolved not in search_roots:
            search_roots.append(resolved)

    found: list[Path] = []
    for root in search_roots:
        max_depth = 3 if str(root) == "/content/drive" else 2
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack:
            current, depth = stack.pop()
            try:
                entries = list(current.iterdir())
            except OSError:
                continue
            for entry in entries:
                if entry.is_dir():
                    if depth < max_depth and not entry.name.startswith("."):
                        stack.append((entry, depth + 1))
                elif entry.is_file() and entry.suffix.lower() in VIDEO_EXTENSIONS:
                    if entry not in found:
                        found.append(entry)
        if found:
            break

    if not found:
        raise FileNotFoundError(
            "No .mp4 or .mov video found in current directory, /content, or /content/drive."
        )

    # Prefer the largest video file if multiple exist (most likely the full match recording).
    found.sort(key=lambda p: p.stat().st_size, reverse=True)
    return found[0]


def inspect_video(video_path: Path) -> dict[str, Any]:
    """Read video metadata using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0.0
    cap.release()

    meta = {
        "path": str(video_path),
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
    }
    print("VIDEO AUDIT")
    print("-" * 68)
    print(f"Path         : {meta['path']}")
    print(f"Resolution   : {meta['width']}x{meta['height']}")
    print(f"FPS          : {meta['fps']:.2f}")
    print(f"Total frames : {meta['total_frames']}")
    print(f"Duration     : {meta['duration_sec']:.2f}s")
    print("=" * 68)
    return meta


def ensure_project_dirs(base_dir: Path) -> dict[str, Path]:
    """Create the modular project directory tree."""
    dirs = {
        "scripts": base_dir / "scripts",
        "dataset_raw": base_dir / "dataset_raw",
        "ftc_dataset": base_dir / "ftc_dataset",
        "images_train": base_dir / "ftc_dataset" / "images" / "train",
        "images_val": base_dir / "ftc_dataset" / "images" / "val",
        "labels_train": base_dir / "ftc_dataset" / "labels" / "train",
        "labels_val": base_dir / "ftc_dataset" / "labels" / "val",
        "preview_labels": base_dir / "preview_labels",
        "artifacts": base_dir / "artifacts",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def clear_directory(directory: Path) -> None:
    """Remove all files inside a directory while keeping the directory itself."""
    if not directory.exists():
        return
    for item in directory.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def extract_smart_frames(
    video_path: Path,
    output_dir: Path,
    min_diff: float,
    blur_thresh: float,
    sample_fps: float,
    max_frames: int,
    jpeg_quality: int = 95,
) -> tuple[list[Path], dict[str, int]]:
    """
    Extract diverse, sharp frames from a video.

    Uses stride sampling (`sample_fps`), Laplacian variance blur filtering (`blur_thresh`),
    and grayscale mean absolute difference deduplication (`min_diff`) against the last saved frame.
    If more than `max_frames` pass the filters, uniformly subsamples across time to stay bounded.
    """
    clear_directory(output_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(round(fps / sample_fps))) if sample_fps > 0 else 1

    print(
        f"[1/4] Extracting frames (step={frame_step} frames, blur_thresh={blur_thresh}, "
        f"min_diff={min_diff}, max_frames={max_frames})..."
    )

    saved_paths: list[Path] = []
    last_saved_gray: np.ndarray | None = None

    total_read = 0
    inspected = 0
    skipped_blur = 0
    skipped_similar = 0

    while True:
        grabbed = cap.grab()
        if not grabbed:
            break

        frame_idx = total_read
        total_read += 1

        if frame_idx % frame_step != 0:
            continue

        ret, frame = cap.retrieve()
        if not ret or frame is None:
            continue

        inspected += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1) Blur filter (Laplacian variance)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if blur_score < blur_thresh:
            skipped_blur += 1
            continue

        # 2) Similarity / duplicate filter against the last saved frame
        if last_saved_gray is not None:
            mad = float(np.mean(cv2.absdiff(gray, last_saved_gray)))
            if mad < min_diff:
                skipped_similar += 1
                continue

        out_path = output_dir / f"frame_{frame_idx:06d}.jpg"
        cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        saved_paths.append(out_path)
        last_saved_gray = gray

    cap.release()

    passed_filters = len(saved_paths)
    trimmed_by_cap = 0

    # Cap total frames uniformly across the match timeline if needed
    if max_frames > 0 and len(saved_paths) > max_frames:
        keep_indices = set(
            np.linspace(0, len(saved_paths) - 1, num=max_frames, dtype=int).tolist()
        )
        kept_paths: list[Path] = []
        for idx, path in enumerate(saved_paths):
            if idx in keep_indices:
                kept_paths.append(path)
            else:
                path.unlink(missing_ok=True)
                trimmed_by_cap += 1
        saved_paths = kept_paths

    stats = {
        "video_total_frames": total_read if total_read > 0 else reported_total,
        "inspected_frames": inspected,
        "skipped_stride": max(0, total_read - inspected),
        "skipped_blur": skipped_blur,
        "skipped_similar": skipped_similar,
        "passed_filters": passed_filters,
        "trimmed_by_cap": trimmed_by_cap,
        "saved_frames": len(saved_paths),
    }

    print(
        f"      Total video frames: {stats['video_total_frames']} | Inspected: {stats['inspected_frames']} | "
        f"Skipped blur: {stats['skipped_blur']} | Skipped similar: {stats['skipped_similar']} | "
        f"Passed: {stats['passed_filters']} | Final saved: {stats['saved_frames']}"
    )
    return saved_paths, stats


def autolabel_with_yoloworld(
    image_paths: list[Path],
    world_model_name: str,
    classes: list[str],
    conf: float,
    iou: float,
    min_area_ratio: float,
    max_area_ratio: float,
    min_yc: float,
    imgsz: int,
    device: str,
) -> tuple[dict[Path, list[dict[str, float]]], dict[str, int]]:
    """
    Run zero-shot auto-labeling with YOLOWorld or YOLOE and apply geometric area filtering.

    All validated detections are mapped to single class `0: robot`.
    Returns a mapping from image_path -> list of valid boxes (normalized YOLO + pixel coords + conf).
    """
    is_yoloe = "yoloe" in world_model_name.lower()
    backend_name = "YOLOE" if is_yoloe else "YOLOWorld"
    print(
        f"[2/4] Running zero-shot auto-labeling with {backend_name}({world_model_name}) "
        f"(conf={conf}, iou={iou}, imgsz={imgsz}, area=[{min_area_ratio*100:.1f}%, {max_area_ratio*100:.1f}%], "
        f"min_yc={min_yc:.2f})..."
    )

    if is_yoloe:
        model = YOLOE(world_model_name)
        model.set_classes(classes, model.get_text_pe(classes))
    else:
        model = YOLOWorld(world_model_name)
        model.set_classes(classes)

    detections_by_image: dict[Path, list[dict[str, float]]] = {}
    total_raw_boxes = 0
    removed_too_small = 0
    removed_too_large = 0
    removed_above_roi = 0
    kept_boxes = 0

    batch_size = 16
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        results = model.predict(
            source=[str(p) for p in batch_paths],
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            agnostic_nms=True,
            device=device,
            verbose=False,
        )

        for img_path, result in zip(batch_paths, results):
            img_h, img_w = result.orig_shape
            frame_area = float(img_w * img_h)
            valid_boxes: list[dict[str, float]] = []

            if result.boxes is not None and len(result.boxes) > 0:
                xyxy_list = result.boxes.xyxy.cpu().numpy()
                conf_list = result.boxes.conf.cpu().numpy()

                for xyxy, score in zip(xyxy_list, conf_list):
                    total_raw_boxes += 1
                    x1, y1, x2, y2 = [float(v) for v in xyxy]
                    x1 = max(0.0, min(x1, float(img_w)))
                    y1 = max(0.0, min(y1, float(img_h)))
                    x2 = max(0.0, min(x2, float(img_w)))
                    y2 = max(0.0, min(y2, float(img_h)))

                    bw = max(0.0, x2 - x1)
                    bh = max(0.0, y2 - y1)
                    area_ratio = (bw * bh) / frame_area if frame_area > 0 else 0.0

                    if area_ratio < min_area_ratio:
                        removed_too_small += 1
                        continue
                    if area_ratio > max_area_ratio:
                        removed_too_large += 1
                        continue

                    xc = ((x1 + x2) / 2.0) / img_w
                    yc = ((y1 + y2) / 2.0) / img_h
                    wn = bw / img_w
                    hn = bh / img_h

                    if min_yc > 0.0 and yc < min_yc:
                        removed_above_roi += 1
                        continue

                    valid_boxes.append(
                        {
                            "cls": 0,
                            "xc": xc,
                            "yc": yc,
                            "w": wn,
                            "h": hn,
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "conf": float(score),
                            "area_ratio": area_ratio,
                        }
                    )
                    kept_boxes += 1

            detections_by_image[img_path] = valid_boxes

    label_stats = {
        "total_images_processed": len(image_paths),
        "images_with_detections": sum(1 for v in detections_by_image.values() if len(v) > 0),
        "images_without_detections": sum(1 for v in detections_by_image.values() if len(v) == 0),
        "total_raw_boxes": total_raw_boxes,
        "kept_boxes": kept_boxes,
        "removed_too_small": removed_too_small,
        "removed_too_large": removed_too_large,
        "removed_above_roi": removed_above_roi,
        "removed_geometric_total": removed_too_small + removed_too_large + removed_above_roi,
    }
    print(
        f"      Raw boxes: {label_stats['total_raw_boxes']} | Kept: {label_stats['kept_boxes']} | "
        f"Filtered out: {label_stats['removed_geometric_total']} "
        f"(too small: {removed_too_small}, too large: {removed_too_large}, above ROI: {removed_above_roi})"
    )
    print(
        f"      Images with >=1 valid detection: {label_stats['images_with_detections']}/"
        f"{label_stats['total_images_processed']}"
    )
    return detections_by_image, label_stats


def build_yolo_dataset(
    detections_by_image: dict[Path, list[dict[str, float]]],
    dirs: dict[str, Path],
    train_ratio: float,
    seed: int,
) -> tuple[dict[str, int], Path]:
    """Split labeled images (80/20 with seed) into train/val and write YOLO labels + data.yaml."""
    print(f"[3/4] Building YOLO dataset split (train={train_ratio:.0%}, val={1-train_ratio:.0%}, seed={seed})...")

    for key in ["images_train", "images_val", "labels_train", "labels_val"]:
        clear_directory(dirs[key])

    labeled_images = sorted(
        [img_path for img_path, boxes in detections_by_image.items() if len(boxes) > 0]
    )
    if not labeled_images:
        raise RuntimeError(
            "No images received valid detections after filtering. Try lowering --conf or adjusting area bounds."
        )

    rng = random.Random(seed)
    shuffled = labeled_images.copy()
    rng.shuffle(shuffled)

    if len(shuffled) == 1:
        train_imgs = shuffled
        val_imgs = []
    else:
        n_train = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * train_ratio))))
        train_imgs = shuffled[:n_train]
        val_imgs = shuffled[n_train:]

    def write_split(img_list: list[Path], img_dir: Path, lbl_dir: Path) -> int:
        box_count = 0
        for src_img in img_list:
            dst_img = img_dir / src_img.name
            shutil.copy2(src_img, dst_img)

            lbl_path = lbl_dir / f"{src_img.stem}.txt"
            lines = []
            for box in detections_by_image[src_img]:
                lines.append(
                    f"0 {box['xc']:.6f} {box['yc']:.6f} {box['w']:.6f} {box['h']:.6f}"
                )
                box_count += 1
            lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return box_count

    train_boxes = write_split(train_imgs, dirs["images_train"], dirs["labels_train"])
    val_boxes = write_split(val_imgs, dirs["images_val"], dirs["labels_val"])

    dataset_root = dirs["ftc_dataset"].resolve()
    data_yaml_path = dataset_root / "data.yaml"
    data_yaml = {
        "path": str(dataset_root),
        "train": str(dirs["images_train"].resolve()),
        "val": str(dirs["images_val"].resolve()),
        "names": {0: "robot"},
    }
    with data_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    split_stats = {
        "train_images": len(train_imgs),
        "val_images": len(val_imgs),
        "train_boxes": train_boxes,
        "val_boxes": val_boxes,
    }
    print(
        f"      Train: {split_stats['train_images']} images ({split_stats['train_boxes']} boxes) | "
        f"Val: {split_stats['val_images']} images ({split_stats['val_boxes']} boxes)"
    )
    print(f"      Wrote dataset config: {data_yaml_path}")
    return split_stats, data_yaml_path


def generate_previews(
    detections_by_image: dict[Path, list[dict[str, float]]],
    preview_dir: Path,
    num_previews: int = 12,
) -> list[Path]:
    """Save representative labeled images with drawn bounding boxes for human-in-the-loop review."""
    print(f"[4/4] Generating {num_previews} preview images in {preview_dir}...")
    clear_directory(preview_dir)

    labeled_sorted = sorted(
        [img_path for img_path, boxes in detections_by_image.items() if len(boxes) > 0]
    )
    if not labeled_sorted:
        return []

    count = min(num_previews, len(labeled_sorted))
    indices = np.linspace(0, len(labeled_sorted) - 1, num=count, dtype=int).tolist()
    selected = [labeled_sorted[i] for i in indices]

    saved_previews: list[Path] = []
    for idx, img_path in enumerate(selected, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        boxes = detections_by_image[img_path]
        for box in boxes:
            x1, y1, x2, y2 = int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"])
            label_text = f"robot {box['conf']:.2f} ({box['area_ratio']*100:.1f}%)"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 230, 64), 3)

            (tw, th), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
            )
            text_y = max(th + 8, y1 - 6)
            cv2.rectangle(
                img,
                (x1, text_y - th - 6),
                (x1 + tw + 8, text_y + baseline),
                (0, 230, 64),
                -1,
            )
            cv2.putText(
                img,
                label_text,
                (x1 + 4, text_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )

        banner = f"{img_path.name} | detections: {len(boxes)}"
        cv2.rectangle(img, (10, 10), (10 + 460, 46), (20, 20, 20), -1)
        cv2.putText(
            img,
            banner,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        out_path = preview_dir / f"preview_{idx:02d}_{img_path.name}"
        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        saved_previews.append(out_path)

    print(f"      Saved {len(saved_previews)} preview images to {preview_dir}")
    return saved_previews


def run_prepare_stage(args: argparse.Namespace, base_dir: Path, dirs: dict[str, Path]) -> None:
    """Execute the full data preparation, auto-labeling, split, and preview stage."""
    env_info = audit_environment()
    video_path = find_video_file(args.video, base_dir)
    video_meta = inspect_video(video_path)

    if args.skip_extract and list(dirs["dataset_raw"].glob("*.jpg")):
        saved_frames = sorted(dirs["dataset_raw"].glob("*.jpg"))
        extract_stats = {
            "video_total_frames": video_meta["total_frames"],
            "inspected_frames": 0,
            "skipped_stride": 0,
            "skipped_blur": 0,
            "skipped_similar": 0,
            "passed_filters": len(saved_frames),
            "trimmed_by_cap": 0,
            "saved_frames": len(saved_frames),
            "reused_existing_frames": True,
        }
        print(f"[1/4] Reusing {len(saved_frames)} extracted frames from {dirs['dataset_raw']}")
    else:
        saved_frames, extract_stats = extract_smart_frames(
            video_path=video_path,
            output_dir=dirs["dataset_raw"],
            min_diff=args.min_diff,
            blur_thresh=args.blur_thresh,
            sample_fps=args.sample_fps,
            max_frames=args.max_frames,
        )

    device = "0" if torch.cuda.is_available() else "cpu"
    world_model_used = args.world_model
    detections_by_image, label_stats = autolabel_with_yoloworld(
        image_paths=saved_frames,
        world_model_name=world_model_used,
        classes=DEFAULT_WORLD_CLASSES,
        conf=args.conf,
        iou=args.iou,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        min_yc=args.min_yc,
        imgsz=args.imgsz,
        device=device,
    )

    if label_stats["images_with_detections"] == 0 and "yoloe" not in world_model_used.lower():
        fallback_model = "yoloe-11l-seg.pt"
        print(
            f"[WARN] {world_model_used} produced 0 valid detections on the FTC prompts. "
            f"Falling back automatically to {fallback_model} with the exact same text classes and thresholds..."
        )
        world_model_used = fallback_model
        detections_by_image, label_stats = autolabel_with_yoloworld(
            image_paths=saved_frames,
            world_model_name=world_model_used,
            classes=DEFAULT_WORLD_CLASSES,
            conf=args.conf,
            iou=args.iou,
            min_area_ratio=args.min_area_ratio,
            max_area_ratio=args.max_area_ratio,
            min_yc=args.min_yc,
            imgsz=args.imgsz,
            device=device,
        )

    split_stats, data_yaml_path = build_yolo_dataset(
        detections_by_image=detections_by_image,
        dirs=dirs,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    preview_paths = generate_previews(
        detections_by_image=detections_by_image,
        preview_dir=dirs["preview_labels"],
        num_previews=args.num_previews,
    )

    summary = {
        "stage": "prepare",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env_info,
        "video": video_meta,
        "extraction": extract_stats,
        "autolabel_model_used": world_model_used,
        "autolabel": label_stats,
        "dataset_split": split_stats,
        "data_yaml": str(data_yaml_path),
        "preview_count": len(preview_paths),
        "preview_dir": str(dirs["preview_labels"].resolve()),
    }
    summary_path = dirs["artifacts"] / "prepare_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("PREPARE STAGE SUMMARY")
    print("=" * 68)
    print(f"Video total frames                 : {extract_stats['video_total_frames']}")
    print(f"Frames saved after dedup/blur      : {extract_stats['saved_frames']}")
    print(f"  (passed filters before cap)      : {extract_stats['passed_filters']}")
    print(f"  (skipped blur / similar)         : {extract_stats['skipped_blur']} / {extract_stats['skipped_similar']}")
    print(f"Labeled images in train            : {split_stats['train_images']} ({split_stats['train_boxes']} boxes)")
    print(f"Labeled images in val              : {split_stats['val_images']} ({split_stats['val_boxes']} boxes)")
    print(f"Images with 0 valid detections     : {label_stats['images_without_detections']}")
    print(
        f"Boxes removed by geometric filter  : {label_stats['removed_geometric_total']} "
        f"(area < {args.min_area_ratio*100:.1f}%: {label_stats['removed_too_small']}, "
        f"area > {args.max_area_ratio*100:.1f}%: {label_stats['removed_too_large']})"
    )
    print(f"Preview images generated           : {len(preview_paths)} -> {dirs['preview_labels'].resolve()}")
    print(f"Dataset YAML                       : {data_yaml_path}")
    print(f"Prepare report JSON                : {summary_path.resolve()}")
    print("=" * 68)


def _count_epochs_from_results_csv(results_csv: Path, fallback_epochs: int) -> int:
    """Count completed training epochs from Ultralytics results.csv."""
    if not results_csv.is_file():
        return fallback_epochs
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return len(rows) if rows else fallback_epochs


def run_train_stage(args: argparse.Namespace, base_dir: Path, dirs: dict[str, Path]) -> None:
    """Fine-tune YOLO11n, export ONNX for Mac/CPU, copy plots, and write model_card.json."""
    audit_environment()

    data_yaml_path = (dirs["ftc_dataset"] / "data.yaml").resolve()
    if not data_yaml_path.is_file():
        raise FileNotFoundError(
            f"Missing {data_yaml_path}. Run `--stage prepare` before `--stage train`."
        )

    train_images = len(list(dirs["images_train"].glob("*")))
    val_images = len(list(dirs["images_val"].glob("*")))
    if train_images == 0 or val_images == 0:
        raise RuntimeError(
            f"Dataset split is empty (train={train_images}, val={val_images}). Run `--stage prepare` first."
        )

    device = "0" if torch.cuda.is_available() else "cpu"
    print(
        f"[1/4] Starting YOLO11 fine-tuning ({args.base_model}) on device={device} "
        f"| train={train_images}, val={val_images}..."
    )

    model = YOLO(args.base_model)
    train_results = model.train(
        data=str(data_yaml_path),
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        patience=args.patience,
        cos_lr=True,
        amp=True,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        seed=args.seed,
        device=device,
        project=str((base_dir / "runs" / "detect").resolve()),
        name=args.run_name,
        exist_ok=True,
    )

    save_dir = Path(train_results.save_dir).resolve()
    best_weights_src = save_dir / "weights" / "best.pt"
    if not best_weights_src.is_file():
        raise FileNotFoundError(f"Expected trained weights not found at {best_weights_src}")

    artifacts_dir = dirs["artifacts"].resolve()
    best_pt_dst = artifacts_dir / "best.pt"
    shutil.copy2(best_weights_src, best_pt_dst)
    print(f"[2/4] Saved best PyTorch model to {best_pt_dst}")

    # Validate best checkpoint to extract exact final metrics
    best_model = YOLO(str(best_pt_dst))
    val_metrics = best_model.val(
        data=str(data_yaml_path),
        imgsz=args.imgsz,
        device=device,
        verbose=False,
    )
    box_metrics = val_metrics.box
    map50 = float(box_metrics.map50)
    map50_95 = float(box_metrics.map)
    precision = float(box_metrics.mp)
    recall = float(box_metrics.mr)

    # Export ONNX optimized for Mac/CPU deployment
    print("[3/4] Exporting ONNX model (opset=12, simplify=True) for Mac/CPU...")
    exported_onnx_path = Path(
        best_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=12,
            simplify=True,
        )
    ).resolve()
    best_onnx_dst = artifacts_dir / "best.onnx"
    if exported_onnx_path != best_onnx_dst:
        shutil.copy2(exported_onnx_path, best_onnx_dst)
    print(f"      Saved ONNX model to {best_onnx_dst}")

    # Copy evaluation plots to artifacts/ (supporting both PNG and Ultralytics 8.4+ SVG plots)
    copied_plots: dict[str, str | None] = {}
    for stem in ["results", "confusion_matrix"]:
        plot_name = f"{stem}.png"
        src_png = save_dir / plot_name
        src_svg = save_dir / f"{stem}.svg"
        dst_png = artifacts_dir / plot_name
        if src_png.is_file():
            shutil.copy2(src_png, dst_png)
            copied_plots[plot_name] = str(dst_png)
        elif src_svg.is_file():
            try:
                import cairosvg

                cairosvg.svg2png(url=str(src_svg), write_to=str(dst_png), scale=2.0)
                copied_plots[plot_name] = str(dst_png)
            except ImportError:
                dst_svg = artifacts_dir / f"{stem}.svg"
                shutil.copy2(src_svg, dst_svg)
                copied_plots[plot_name] = str(dst_svg)
        else:
            copied_plots[plot_name] = None

    epochs_ran = _count_epochs_from_results_csv(save_dir / "results.csv", args.epochs)

    # Write model_card.json
    print("[4/4] Writing artifacts/model_card.json...")
    model_card = {
        "model_name": f"ftc-robot-detector-{Path(args.base_model).stem}",
        "base_model": args.base_model,
        "date": datetime.now(timezone.utc).isoformat(),
        "train_images": train_images,
        "val_images": val_images,
        "epochs_configured": args.epochs,
        "epochs_ran": epochs_ran,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "metrics": {
            "mAP50": round(map50, 4),
            "mAP50-95": round(map50_95, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        },
        "exported_files": {
            "pytorch_weights": str(best_pt_dst),
            "onnx_model": str(best_onnx_dst),
            "results_plot": copied_plots.get("results.png"),
            "confusion_matrix": copied_plots.get("confusion_matrix.png"),
        },
    }
    model_card_path = artifacts_dir / "model_card.json"
    model_card_path.write_text(json.dumps(model_card, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("TRAIN STAGE SUMMARY")
    print("=" * 68)
    print(f"Model              : {model_card['model_name']}")
    print(f"Train / Val images : {train_images} / {val_images}")
    print(f"Epochs ran         : {epochs_ran} / {args.epochs}")
    print(f"mAP50              : {map50:.4f}")
    print(f"mAP50-95           : {map50_95:.4f}")
    print(f"Precision          : {precision:.4f}")
    print(f"Recall             : {recall:.4f}")
    print(f"Best PT            : {best_pt_dst}")
    print(f"Best ONNX          : {best_onnx_dst}")
    print(f"Model card         : {model_card_path}")
    print("=" * 68)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FTC Video Analyzer - Data Preparation, Auto-Labeling, and YOLO11 Training Pipeline"
    )
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["prepare", "train"],
        help="Pipeline stage to execute: 'prepare' or 'train'.",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=".",
        help="Project root directory (default: current working directory).",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Optional explicit path to input .mp4/.mov video (auto-discovered if omitted).",
    )

    # Frame extraction parameters
    parser.add_argument(
        "--min-diff",
        type=float,
        default=7.0,
        help="Minimum grayscale mean absolute difference vs last saved frame (default: 7.0).",
    )
    parser.add_argument(
        "--blur-thresh",
        type=float,
        default=150.0,
        help="Minimum Laplacian variance to keep a frame as sharp (default: 150.0).",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=4.0,
        help="Sampling rate in FPS before dedup/blur filtering; 0 inspects every frame (default: 4.0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=360,
        help="Maximum number of diverse frames to keep in dataset_raw/ (default: 360).",
    )

    # Auto-labeling parameters
    parser.add_argument(
        "--world-model",
        type=str,
        default="yolov8s-world.pt",
        help=(
            "Open-vocabulary checkpoint for zero-shot auto-labeling: "
            "YOLOWorld (e.g. yolov8s-world.pt) or YOLOE (e.g. yoloe-11l-seg.pt)."
        ),
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Reuse existing frames in dataset_raw/ instead of re-extracting from the video.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.15,
        help="Confidence threshold for YOLOWorld predictions (default: 0.15).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS during auto-labeling (default: 0.45).",
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.01,
        help="Minimum bbox area as fraction of frame area (default: 0.01 = 1%%).",
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.40,
        help="Maximum bbox area as fraction of frame area (default: 0.40 = 40%%).",
    )
    parser.add_argument(
        "--min-yc",
        type=float,
        default=0.0,
        help="Optional minimum normalized y-center to exclude upper background/field structures (default: 0.0).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.80,
        help="Fraction of labeled images assigned to train split (default: 0.80).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible train/val split and training (default: 42).",
    )
    parser.add_argument(
        "--num-previews",
        type=int,
        default=12,
        help="Number of representative preview images to save in preview_labels/ (default: 12).",
    )

    # Training parameters (--stage train)
    parser.add_argument(
        "--base-model",
        type=str,
        default="yolo11n.pt",
        help="Base YOLO11 checkpoint for fine-tuning (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for inference and training (default: 640).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Training batch size (default: 16).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
        help="Maximum training epochs (default: 60).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience in epochs (default: 15).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="ftc_yolo11n",
        help="Ultralytics run name under runs/detect/ (default: ftc_yolo11n).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir).resolve()
    dirs = ensure_project_dirs(base_dir)

    if args.stage == "prepare":
        run_prepare_stage(args, base_dir, dirs)
    elif args.stage == "train":
        run_train_stage(args, base_dir, dirs)
    else:
        raise ValueError(f"Unsupported stage: {args.stage}")


if __name__ == "__main__":
    main()

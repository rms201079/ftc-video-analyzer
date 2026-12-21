# FTC Video Analyzer (BIOBUZZ)

Local computer vision analytics pipeline and Streamlit dashboard for **FIRST Tech Challenge (FTC) BIOBUZZ** match videos. Inspired by [Paradox2102/frc-vision-scorer](https://github.com/Paradox2102/frc-vision-scorer) ("Parallax"), redesigned for **Apple Silicon (MacBook Air)** CPU execution with zero cloud dependencies at inference time.

## Pipeline Architecture

```text
Match Video (.mp4 / .mov)
   │
   ▼
src/detector.py      YOLO11n robot detector (ONNX Runtime preferred, PyTorch .pt fallback)
   │                 + optional lazy COCO `person` IoU filter (removes referee/volunteer FPs)
   ▼
src/homography.py    4-corner perspective transform → FTC field plane (3.6576 m × 3.6576 m)
   │                 + field polygon filter & optional BIOBUZZ central exclusion zone
   ▼
src/tracker.py       Fixed-4-Slot Field Tracker (R1, R2, B1, B2) in real field meters
   │                 Start-of-match half-field split, damped velocity coasting,
   │                 Hungarian assignment (scipy) with HSV penalty & distance gating
   ▼
src/relabel.py       HSV color sampling + hindsight majority voting → red / blue / unknown
   │
   ▼
src/analytics.py     Smoothed distance/speed, match coverage %, quadrant occupancy,
                     top-down trajectories + heatmap, scouting-compatible JSON export
```

### Key Engineering Decisions

- **Homography-before-tracking:** Spectators, referees, and queued robots are filtered out *before* entering ByteTrack's Kalman filter, preventing wasted track IDs and cross-boundary ID switches.
- **Fixed-4-Slot Field Tracker (`R1`, `R2`, `B1`, `B2`):** Replaces dynamic tracker IDs (which fragment into hundreds of tracks behind occlusions) with exactly 4 persistent slots in real field meters, using start-of-match half-field initialization, damped velocity coasting, `scipy.optimize.linear_sum_assignment` (Hungarian algorithm), HSV color mismatch penalties, and distance gating (`1.5 m` recent / `2.5 m` after `> 1 s` missed).
- **Graceful ONNX → PyTorch fallback:** `src/detector.py` automatically prefers `artifacts/best.onnx` (faster on Mac/CPU via `onnxruntime`) and transparently falls back to `artifacts/best.pt` if `onnxruntime` is not installed.
- **Hindsight alliance relabeling:** Rather than committing to noisy single-frame colors during partial occlusions, each track accumulates HSV votes across the match and receives its alliance label by majority vote after tracking completes.

## Model Performance

Fine-tuned single-class (`robot`) **YOLO11n** trained via [`scripts/train_pipeline.py`](scripts/train_pipeline.py) on a Tesla T4 in Google Colab (`artifacts/model_card.json`):

| Metric | Value |
| --- | ---: |
| `mAP50` | **0.833** |
| `mAP50-95` | **0.708** |
| `Precision` | **0.743** |
| `Recall` | **0.803** |
| Train / Val images | 207 / 52 |
| Epochs / `imgsz` / batch | 60 / 640 / 16 |

| Training Curves | Confusion Matrix |
| :---: | :---: |
| ![Training Results](docs/results.png) | ![Confusion Matrix](docs/confusion_matrix.png) |

## Repository Structure

```text
ftc-video-analyzer/
├── app.py                   # 2-tab Streamlit dashboard (Calibration + Analysis & Results)
├── requirements.txt         # Runtime dependencies (incl. onnxruntime for Apple Silicon CPU)
├── artifacts/
│   ├── README_ARTIFACTS.md  # Expected model artifacts contract
│   ├── model_card.json      # Training metadata and validation metrics
│   ├── prepare_summary.json # Dataset extraction & auto-labeling summary
│   ├── best.onnx            # Local ONNX model (gitignored)
│   └── best.pt              # Local PyTorch fallback weights (gitignored)
├── docs/
│   ├── results.png          # YOLO11n training curves
│   └── confusion_matrix.png # Validation confusion matrix
├── scripts/
│   └── train_pipeline.py    # Reproducible Colab T4 prepare + train + ONNX export script
├── src/
│   ├── __init__.py
│   ├── homography.py        # 4-point FTC homography, polygon filter, exclusion zones
│   ├── detector.py          # ONNX/PT robot detector + lazy anti-person IoU filter
│   ├── tracker.py           # Decoupled ByteTrack on filtered in-field detections
│   ├── relabel.py           # HSV hindsight majority-vote alliance classifier
│   └── analytics.py         # Kinematics, quadrants, matplotlib top-down plots, JSON export
└── tests/                   # Unit tests (stdlib unittest)
```

## Quick Start

```bash
# 1. Activate virtual environment (or create one with Python 3.9+)
source .venv/bin/activate

# 2. Install dependencies (includes onnxruntime for ONNX acceleration)
pip install -r requirements.txt

# 3. Verify model weights are in artifacts/ (see artifacts/README_ARTIFACTS.md)
#    artifacts/best.onnx (preferred) and/or artifacts/best.pt (fallback)

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

### Usage

1. Upload an `.mp4` or `.mov` match video in the sidebar (or select the local sample if present).
2. In **Tab 1 — Calibrare teren**, pick a clear frame and adjust the 4 field corners (`TL`, `TR`, `BR`, `BL`). Optionally enable the central BIOBUZZ exclusion zone in the sidebar.
3. In **Tab 2 — Analiză & Rezultate**, click **Rulează analiza** to run the full pipeline, inspect per-robot metrics and the top-down trajectory/heatmap visualization, and download `ftc_biobuzz_analysis.json`.

## Scouting JSON Export Schema (`schema_version: "1.0"`)

```json
{
  "schema_version": "1.0",
  "game": "FTC_BIOBUZZ",
  "field_size_m": 3.6576,
  "video": { "filename": "match.mp4", "width": 1992, "height": 1100, "fps": 60.0, "total_frames": 1233, "duration_s": 20.55, "analyzed_frames": 1233, "frame_stride": 1 },
  "config": { "conf": 0.45, "iou": 0.45, "backend": "onnx", "filter_persons": true, "ignore_outside_field": true, "homography_corners_px": [], "exclusion_zones_m": [] },
  "summary": { "total_tracks": 4, "red_robots": 2, "blue_robots": 2, "unknown_robots": 0, "global_max_speed_mps": 2.41 },
  "robots": [
    {
      "track_id": 1,
      "alliance": "red",
      "alliance_confidence": 0.94,
      "total_distance_m": 18.42,
      "avg_speed_mps": 0.91,
      "max_speed_mps": 2.15,
      "match_coverage_pct": 87.3,
      "tracked_frames": 1076,
      "quadrant_time_s": { "Q1_TL": 4.2, "Q2_TR": 5.1, "Q3_BL": 3.9, "Q4_BR": 4.7 },
      "trajectory": [{ "frame_idx": 0, "time_s": 0.0, "x_m": 0.61, "y_m": 0.58, "conf": 0.86 }]
    }
  ]
}
```

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m py_compile app.py src/__init__.py src/homography.py src/detector.py src/tracker.py src/relabel.py src/analytics.py
```

## Credits

- Architecture inspiration: [Paradox2102/frc-vision-scorer](https://github.com/Paradox2102/frc-vision-scorer) (Parallax)
- Detection & tracking: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and ByteTrack

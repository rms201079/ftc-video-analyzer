# FTC Video Analyzer (BIOBUZZ) v2 — Architecture & Design Specification

**Date:** 2026-12-20  
**Repository:** `/Users/ramistanila/ftc-video-analyzer`  
**Status:** Draft (pending user approval)

---

## 1. Intent & Why

Build a clean, modular, local-first video analytics application (`ftc-video-analyzer`) for FIRST Tech Challenge (FTC) BIOBUZZ matches, inspired by Paradox2102's `frc-vision-scorer` ("Parallax") and optimized for CPU execution on MacBook Air with Apple Silicon.

Two goals drive the design equally:
1. **Practical FTC match scouting & analysis:** Run a fine-tuned single-class robot detector (`best.onnx` / `best.pt`) locally on match recordings (`.mp4` / `.mov`), project detections into real FTC field coordinates (`3.6576 m × 3.6576 m`), track robots cleanly without referee/spectator noise, assign alliances (`red` / `blue` / `unknown`) via hindsight HSV voting, compute kinematics & quadrant occupancy, render top-down trajectories + heatmaps, and export structured JSON compatible with a future scouting dashboard.
2. **Portfolio & internship readiness:** Replace the v1 prototype cleanly so the repository has crisp module boundaries, reproducible training artifacts (`scripts/train_pipeline.py`, `docs/results.png`, `docs/confusion_matrix.png`, `artifacts/model_card.json`), accurate `.gitignore`, automated tests, and a clean technical `README.md` in English.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Clean v2 refactor replacing the v1 prototype (`main.py`, `req.txt`, legacy CSV-only `app.py`, legacy `src/*`).
- Unpack the user's provided `artifacts_bundle.zip` directly into the repo layout (`artifacts/`, `docs/`, `scripts/`) so the application can run immediately without manual copying, while also working gracefully if weights are absent or replaced later.
- Strict pipeline order: **Frame → Robot Detection (ONNX preferred, PT fallback) → Anti-person IoU Filter (optional) → Homography Field & Exclusion Filter → ByteTrack → Ground-plane Projection → Hindsight HSV Alliance Relabeling → Kinematics/Quadrants Analytics + Top-Down Plot + Scouting JSON Export**.
- Full Python 3.9.6 compatibility (`from __future__ import annotations` in all modules) matching the existing `.venv`.
- Verified syntax (`python -m py_compile ...`) and automated unit tests covering core geometry, detection filtering, tracking, relabeling, and analytics logic.

### Non-Goals
- Real-time live camera streaming or broadcast overlay rendering.
- Automatic field corner detection (homography corners are calibrated manually in Streamlit Tab 1).
- Re-training or modifying the Colab training pipeline (`scripts/train_pipeline.py` is stored as-is from the bundle).
- Building the downstream scouting web app (only exporting a clean, versioned JSON schema for it).

### Anti-Goals (Failure Modes to Prevent)
- Running ByteTrack *before* homography/person filtering, which lets referees or queued robots outside the field pollute track IDs and cause ID switches.
- Crashing on startup when `artifacts/best.onnx` / `artifacts/best.pt` / `artifacts/model_card.json` are missing, or crashing on Python 3.9 due to unguarded PEP 604 (`X | Y`) type hints.
- Crashing when `onnxruntime` is not yet installed in `.venv` while `artifacts/best.pt` is available (must gracefully fall back to `best.pt` with a clear UI/log indicator, while still declaring `onnxruntime` in `requirements.txt`).
- Committing large binary weights/videos (`*.mp4`, `*.mov`, `*.pt`, `*.onnx`, `dataset_raw/`) into Git.

---

## 3. Constraints

- **Platform:** macOS on Apple Silicon (MacBook Air); CPU inference prioritized via `onnxruntime` (`artifacts/best.onnx`), PyTorch (`artifacts/best.pt`) fallback.
- **Python runtime:** Existing `.venv` is Python 3.9.6. Every `.py` file must include `from __future__ import annotations` and avoid Python 3.10+-only runtime features (e.g., `match`/`case`).
- **Dependencies (`requirements.txt`):** `ultralytics`, `onnxruntime`, `opencv-python`, `numpy`, `streamlit`, `pandas`, `matplotlib`, `scipy`. No extra third-party Streamlit canvas packages required.
- **FTC Field Dimensions:** Exact `3.6576 m × 3.6576 m` (12 ft × 12 ft; 6 × 6 foam tiles of `0.6096 m` each).
- **Trained Model Contract (verified from `artifacts_bundle.zip`):**
  - Single class `{0: "robot"}`, `imgsz=640`, trained with YOLO11n.
  - `artifacts/model_card.json` schema:
    ```json
    {
      "model_name": "ftc-robot-detector-yolo11n",
      "base_model": "yolo11n.pt",
      "date": "...",
      "train_images": 207,
      "val_images": 52,
      "epochs_configured": 60,
      "epochs_ran": 60,
      "imgsz": 640,
      "batch": 16,
      "metrics": {
        "mAP50": 0.8329,
        "mAP50-95": 0.7084,
        "precision": 0.7432,
        "recall": 0.803
      },
      "exported_files": { ... }
    }
    ```
- **Uploaded Artifact Bundle (provided in conversation):**
  - Source archive: `/Users/ramistanila/.gemini/antigravity/brain/21aed293-3a29-4a4b-8b7b-fa799382c5b8/.user_uploaded/media_1797766172005_8b5cf5bb.zip`
  - Exact extraction mapping into the repository:
    - `artifacts/best.onnx` → `artifacts/best.onnx` (gitignored)
    - `artifacts/best.pt` → `artifacts/best.pt` (gitignored)
    - `artifacts/model_card.json` → `artifacts/model_card.json` (tracked)
    - `artifacts/prepare_summary.json` → `artifacts/prepare_summary.json` (tracked)
    - `artifacts/results.png` → `docs/results.png` (tracked)
    - `artifacts/confusion_matrix.png` → `docs/confusion_matrix.png` (tracked)
    - `scripts/train_pipeline.py` → `scripts/train_pipeline.py` (tracked)
- **Local stock weights:** `yolo11n.pt` already exists in the repository root and can be reused by the lazy anti-person filter without triggering an unnecessary download.

---

## 4. Approaches Considered

### Repository Transition (Decided by User: Option 1)
1. **Clean v2 Refactor (Selected):** Replace `src/*`, `app.py`, and `.gitignore`; replace `req.txt` with `requirements.txt`; remove legacy `main.py`. Keeps the repository clean and portfolio-ready without dead adapter code.
2. **Backwards-compatible v1 Wrapper (Rejected):** Maintain legacy `main.py` signatures alongside v2 modules. Adds duplicate APIs and dead code for a superseded workflow.

### ByteTrack Integration & `conf` Coupling (Builder Call)
1. **Decoupled `ultralytics.trackers.byte_tracker.BYTETracker` with synced two-stage thresholds (Selected):** `detector.py` defaults to `conf=0.45, iou=0.45` when called standalone. Inside the tracking pipeline (`app.py` / runner), the user's `conf` slider (`0.10–0.95`, default `0.45`) sets `track_high_thresh = user_conf` and `new_track_thresh = user_conf`, while `track_low_thresh = min(0.10, user_conf * 0.5)`. The pipeline queries `detector.detect(frame, conf=track_low_thresh)` so low-confidence boxes `(track_low_thresh, user_conf)` are available exclusively for ByteTrack's second-stage occlusion recovery (never spawning new tracks), while every detection `>= user_conf` can initiate and match tracks cleanly across the entire slider range. Anti-person filtering and homography filtering (`is_inside_field`, optional `is_in_exclusion_zone`) still run *before* `BYTETracker.update(...)` via a lightweight array wrapper exposing `.xywh`, `.xyxy`, `.conf`, `.cls`, `__len__`, and boolean indexing.
2. **Hard detector cutoff + fixed ByteTrack thresholds (Rejected):** Fixed `new_track_thresh=0.5` silently drops detections in `[0.45, 0.50)` and breaks the lower half of the `0.10–0.95` slider, while hard-cutting detections at `user_conf` disables ByteTrack's second-stage recovery.
3. **Monolithic `YOLO.track(..., tracker="bytetrack.yaml")` + post-filtering (Rejected):** Tracks out-of-field spectators and referees inside ByteTrack's Kalman state before filtering, violating the spec and wasting track IDs.

### Streamlit Corner Calibration UX (Builder Call)
1. **Numeric Coordinate Sliders/Inputs + Live OpenCV Polygon Preview (Selected):** Uses standard Streamlit controls (`st.slider` / `st.number_input` for TL, TR, BR, BL corners + reset/frame-selector + live preview image with numbered vertices and polygon overlay). Zero extra dependencies beyond `requirements.txt`.
2. **Third-party click-canvas plugin (Rejected):** Would add extra dependencies outside the specified `requirements.txt` and frequently breaks across Streamlit 1.50+ upgrades.

---

## 5. Architecture & Module Design

### 5.1 Repository Layout
```text
ftc-video-analyzer/
├── app.py                        # Streamlit 2-tab dashboard
├── requirements.txt              # Core runtime dependencies
├── README.md                     # Portfolio-grade English technical documentation
├── .gitignore                    # Excludes *.mp4, *.mov, *.pt, *.onnx, dataset_raw/, .venv/, etc.
├── artifacts/
│   ├── .gitkeep
│   ├── README_ARTIFACTS.md       # Documents best.onnx, best.pt, model_card.json
│   ├── best.onnx                 # (Extracted locally from bundle; gitignored)
│   ├── best.pt                   # (Extracted locally from bundle; gitignored)
│   ├── model_card.json           # Model training metadata & metrics
│   └── prepare_summary.json      # Dataset preparation summary from bundle
├── docs/
│   ├── results.png               # Training curves (extracted from bundle)
│   └── confusion_matrix.png      # Validation confusion matrix (extracted from bundle)
├── scripts/
│   └── train_pipeline.py         # Colab T4 training script (extracted from bundle)
├── src/
│   ├── __init__.py
│   ├── homography.py
│   ├── detector.py
│   ├── tracker.py
│   ├── relabel.py
│   └── analytics.py
└── tests/                        # Unit tests (runnable with python -m unittest)
    ├── test_homography.py
    ├── test_detector.py
    ├── test_tracker.py
    ├── test_relabel.py
    └── test_analytics.py
```

Legacy files removed: `main.py`, `req.txt`. (Existing `data/match.mp4` and `yolo11n.pt` stay untouched locally and gitignored.)

### 5.2 `src/homography.py`
- Constant: `FIELD_SIZE_METERS: float = 3.6576` (12 ft × 12 ft).
- Class `FieldHomography`:
  - `__init__(self, src_points: Sequence[tuple[float, float]], field_size_m: float = FIELD_SIZE_METERS)`:
    - Expects 4 pixel coordinates ordered `(TL, TR, BR, BL)` corresponding to field coordinates `(0, 0)`, `(field_size_m, 0)`, `(field_size_m, field_size_m)`, `(0, field_size_m)`.
    - Validates exactly 4 finite non-degenerate points (positive polygon area) and computes `cv2.getPerspectiveTransform(src, dst)`.
  - `project_point(self, x_px: float, y_px: float) -> tuple[float, float]`:
    - Applies `cv2.perspectiveTransform` and returns `(x_m, y_m)`.
  - `is_inside_field(self, x_px: float, y_px: float, margin_px: float = 0.0) -> bool`:
    - Uses `cv2.pointPolygonTest` on the 4-corner source polygon (`>= -margin_px`), returning `True` if the point lies inside or on the boundary (within optional `margin_px`).
  - `is_in_exclusion_zone(self, x_m: float, y_m: float, exclusions: Sequence[tuple[float, float, float, float]] | None = None) -> bool`:
    - Checks whether `(x_m, y_m)` falls inside any axis-aligned exclusion box `(x_min, y_min, x_max, y_max)` in meters (e.g., BIOBUZZ central static structure). Returns `False` if `exclusions` is empty or `None`.
  - Helper `draw_calibration_overlay(frame_bgr, src_points, exclusions_m=None) -> np.ndarray`:
    - Renders the translucent field polygon, numbered corner markers (`1: TL`, `2: TR`, `3: BR`, `4: BL`), and optional projected exclusion zones (via inverse homography `H^-1`) for Tab 1 preview.
- Module-level convenience functions `project_point`, `is_inside_field`, and `is_in_exclusion_zone` (or thin wrappers / direct methods on `FieldHomography`) so both class-based and functional call patterns work cleanly.

### 5.3 `src/detector.py`
- Dataclass `Detection`: `x1: float`, `y1: float`, `x2: float`, `y2: float`, `conf: float`, `cls_id: int = 0`.
- Helper `compute_iou(box_a, box_b) -> float` for axis-aligned `[x1, y1, x2, y2]` boxes.
- Helper `resolve_model_path(artifacts_dir: Path = Path("artifacts")) -> tuple[Path | None, str]`:
  - Prefers `artifacts/best.onnx`; falls back to `artifacts/best.pt`; returns `(None, "missing")` if neither exists.
  - Also exposes `load_model_card(artifacts_dir: Path = Path("artifacts")) -> dict | None`.
- Class `RobotDetector`:
  - `__init__(self, artifacts_dir="artifacts", model_path=None, conf=0.45, iou=0.45, imgsz=640, filter_persons=True, person_iou_thresh=0.45, person_conf=0.35, person_model_path="yolo11n.pt")`:
    - Loads `best.onnx` via `YOLO(str(path), task="detect")` when `onnxruntime` is available; if `.onnx` is missing or `onnxruntime` fails to load and `best.pt` exists, automatically falls back to `best.pt` and records `self.backend` (`"onnx"` or `"pytorch"`) + `self.fallback_reason`.
    - Raises `FileNotFoundError` with clear instructions if neither model file exists.
    - Lazy-loads `self._person_model` (`YOLO(person_model_path)`) ONLY on first `detect()` call when `filter_persons=True` (checks local `yolo11n.pt` in repo root first).
  - `detect(self, frame: np.ndarray, conf: float | None = None, filter_persons: bool | None = None) -> list[Detection]`:
    - Runs primary model prediction with `conf`, `iou`, `imgsz`, `verbose=False`.
    - If `filter_persons` is active, runs stock `yolo11n.pt` filtering strictly to COCO class `0` (`person`, `classes=[0]`), and drops any robot detection whose IoU with any detected person exceeds `person_iou_thresh` (also supports injecting a custom person detector / detections in unit tests).

### 5.4 `src/tracker.py`
- Dataclass `TrackPoint`: `frame_idx: int`, `time_s: float`, `x_m: float`, `y_m: float`, `x1: float`, `y1: float`, `x2: float`, `y2: float`, `conf: float` (with `.to_list()` returning `[frame_idx, time_s, x_m, y_m, x1, y1, x2, y2, conf]` matching the spec exactly).
- Internal `_FilteredResults`: lightweight wrapper over filtered `Detection`s exposing `.xywh`, `.xyxy`, `.conf`, `.cls`, `__len__`, and boolean/slice `__getitem__` for `ultralytics.trackers.byte_tracker.BYTETracker`.
- Class `RobotTracker`:
  - `__init__(self, homography: FieldHomography, fps: float = 30.0, ignore_outside_field: bool = True, exclusions: Sequence[tuple[float, float, float, float]] | None = None, track_high_thresh: float = 0.45, track_low_thresh: float = 0.10, new_track_thresh: float | None = None, track_buffer: int = 30, match_thresh: float = 0.8)`:
    - Defaults `new_track_thresh = track_high_thresh` when `None`, and clamps `track_low_thresh = min(track_low_thresh, track_high_thresh * 0.5)` so lowering `conf` in the UI always keeps ByteTrack thresholds valid and responsive.
    - Instantiates `BYTETracker(SimpleNamespace(..., fuse_score=True))` with `track_buffer` configurable directly.
    - Maintains `self.tracks: dict[int, list[TrackPoint]]`.
  - `update(self, detections: Sequence[Detection], frame_idx: int, time_s: float | None = None) -> list[tuple[int, TrackPoint]]`:
    - For each detection, computes bottom-center `(xc, y2) = ((x1 + x2) / 2.0, y2)`.
    - If `ignore_outside_field=True`, discards detections where `not homography.is_inside_field(xc, y2)`.
    - Projects `(xc, y2)` -> `(x_m, y_m)`.
    - If `exclusions` is set, discards detections where `homography.is_in_exclusion_zone(x_m, y_m, exclusions)`.
    - Passes surviving detections to `BYTETracker.update(...)`.
    - For each active tracked output `[x1, y1, x2, y2, track_id, conf, cls, idx]`, projects `(xc, y2)` to `(x_m, y_m)`, appends `TrackPoint` to `self.tracks[track_id]`, and returns current frame's `(track_id, TrackPoint)` list.
  - `get_history(self) -> dict[int, list[list[float]]]`:
    - Returns `{track_id: [[frame_idx, time_s, x_m, y_m, x1, y1, x2, y2, conf], ...]}`.
  - `reset(self)`: resets tracker state and accumulated history.

### 5.5 `src/relabel.py`
- Class `AllianceRelabeler`:
  - Extracts dominant alliance color (`"red"`, `"blue"`, or `"unknown"`) from robot BGR crops in HSV space:
    - Crops central region of bounding box (inset 15% horizontally and 10% vertically when box is large enough) to minimize gray carpet/field border spill.
    - Converts crop to HSV (`cv2.COLOR_BGR2HSV`).
    - Red mask: `((H <= 10) | (H >= 170)) & (S >= 90) & (V >= 60)`.
    - Blue mask: `(H >= 100) & (H <= 130) & (S >= 90) & (V >= 60)`.
    - Classifies a single crop as `"red"` or `"blue"` only if the winning color exceeds a minimum pixel ratio (`min_color_ratio=0.03`) and exceeds the rival color by a dominance ratio (`dominance_ratio=1.25`); otherwise `"unknown"`.
  - `observe(self, track_id: int, frame_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> str`:
    - Samples and records per-frame color vote for `track_id` (optionally subsampled every `sample_stride` frames for speed on 60 fps Mac videos, default `sample_stride=3`).
  - `finalize(self, track_ids: Sequence[int] | None = None) -> dict[int, dict[str, Any]]`:
    - Applies **hindsight majority voting** across all non-`"unknown"` votes for each `track_id`.
    - Requires at least `min_votes=2` informative votes and strict majority (`red_votes != blue_votes`) to assign `"red"` or `"blue"`; otherwise `"unknown"`.
    - Returns `{track_id: {"alliance": "red"|"blue"|"unknown", "red_votes": int, "blue_votes": int, "unknown_votes": int, "confidence": float}}`.
- Convenience function `classify_crop_alliance(crop_bgr: np.ndarray) -> str` for standalone testing.

### 5.6 `src/analytics.py`
- Field quadrant definitions (split at `HALF = FIELD_SIZE_METERS / 2.0 = 1.8288 m`):
  - `Q1_TL`: `x < HALF and y < HALF`
  - `Q2_TR`: `x >= HALF and y < HALF`
  - `Q3_BL`: `x < HALF and y >= HALF`
  - `Q4_BR`: `x >= HALF and y >= HALF`
- Per-robot metrics calculation (`compute_robot_metrics`):
  - **Total distance (m):** Sum of Euclidean step distances between consecutive valid positions after optional median/rolling smoothing (`window=5` frames when length permits), clamping unrealistic single-step teleportation jumps (e.g., speed > `max_plausible_speed_mps=6.0` m/s, which exceeds FTC robot physical limits).
  - **Smoothed speed (m/s):** Computed from smoothed `(x_m, y_m)` using `dt = time_s[i] - time_s[i-1]` (skipping `dt <= 0` or large tracking gaps `dt > 1.0s`), smoothed with a rolling moving average (`scipy.ndimage.uniform_filter1d` or NumPy convolution, window=5) -> reports `avg_speed_mps` and `max_speed_mps`.
  - **Match coverage (%):** `len(points) / total_frames * 100.0` (clamped to `[0.0, 100.0]`).
  - **Quadrant occupancy (seconds):** Accumulates bounded `dt` (capped per step at `min(dt, 1.0)` or `1/fps` fallback for single-frame tracks) into `Q1_TL`, `Q2_TR`, `Q3_BL`, `Q4_BR`.
- Top-down matplotlib visualization (`render_field_figure`):
  - Generates a clean 2-panel (or combined overlay) matplotlib `Figure` on the `3.6576 m × 3.6576 m` FTC field:
    - Left subplot: **Robot Trajectories** on a 6×6 FTC tile grid with quadrant dividers, colored by hindsight alliance (`red` -> `#e63946`, `blue` -> `#2563eb`, `unknown` -> `#64748b`), showing start/end markers and `#track_id` labels.
    - Right subplot: **Position Heatmap** (`2D histogram` + subtle Gaussian smoothing via `scipy.ndimage.gaussian_filter`, `inferno` colormap) across `[0, 3.6576] × [0, 3.6576]` with colorbar and tile grid.
    - Both subplots use `aspect="equal"`, `xlim(0, 3.6576)`, `ylim(3.6576, 0)` (top-left origin matching field calibration `(0, 0)`).
- Scouting-compatible JSON export (`build_scouting_payload` & `export_json`):
  - Structured dictionary with top-level keys:
    - `schema_version`: `"1.0"`
    - `game`: `"FTC_BIOBUZZ"`
    - `field_size_m`: `3.6576`
    - `video`: `{filename, width, height, fps, total_frames, duration_s, analyzed_frames, frame_stride}`
    - `config`: `{conf, iou, filter_persons, ignore_outside_field, model_path, backend, homography_corners_px, exclusion_zones_m}`
    - `summary`: `{total_tracks, red_robots, blue_robots, unknown_robots, global_max_speed_mps}`
    - `robots`: list of per-robot dicts (`track_id`, `alliance`, `alliance_confidence`, `total_distance_m`, `avg_speed_mps`, `max_speed_mps`, `match_coverage_pct`, `tracked_frames`, `quadrant_time_s: {Q1_TL, Q2_TR, Q3_BL, Q4_BR}`, `trajectory: [...]`).

### 5.7 `app.py` (Streamlit Dashboard)
- Page config: `page_title="FTC BIOBUZZ Video Analyzer"`, `layout="wide"`.
- **Sidebar:**
  - Video uploader (`.mp4`, `.mov`) + convenience toggle/selector to load local `data/match.mp4` if present (so the user can test immediately without re-uploading 20 MB).
  - Detection confidence slider `conf` (`0.10`–`0.95`, default `0.45`, step `0.05`).
  - Optional frame stride selector (`1`, `2`, `3`; default `1` for full accuracy, or `2` option for faster 60 fps runs on MacBook Air).
  - Toggle: `"Filtru anti-oameni (person)"` (default `True`).
  - Toggle: `"Ignoră exteriorul terenului"` (default `True`).
  - Expander: `"Zonă de excludere centrală (BIOBUZZ)"` (optional toggle + `x_min, y_min, x_max, y_max` in meters, default disabled or centered preset `[1.33, 1.33, 2.33, 2.33]`).
  - **Model status card:** checks `artifacts/best.onnx` and `artifacts/best.pt`, displays active backend (`ONNX Runtime` vs `PyTorch fallback` vs warning if missing), and parses `artifacts/model_card.json` (showing `model_name`, `mAP50`, `mAP50-95`, `precision`, `recall`, `train_images`/`val_images`, `epochs_ran`).
- **Tab 1 — Calibrare teren:**
  - Automatically finds the first non-dark/sharp frame (with a slider to scrub to any frame in the video if the match starts after a countdown/intro).
  - 4 pairs of `(x, y)` corner controls (`TL`, `TR`, `BR`, `BL`), initialized to sensible defaults inset from frame edges, persisted in `st.session_state`, plus a reset button.
  - Displays live calibration preview image with the 4-corner polygon, vertex labels, and optional projected BIOBUZZ exclusion rectangle overlaid.
- **Tab 2 — Analiză & Rezultate:**
  - "Rulează analiza" button -> runs the full pipeline with `st.progress` + status text (processed frames / FPS).
  - Stores results in `st.session_state` so UI interactions don't re-run inference.
  - Displays KPI cards (tracked robots, red/blue breakdown, match duration, global peak speed), formatted pandas DataFrame (per-robot distance, avg/max speed, alliance, coverage %, quadrant times), the matplotlib top-down trajectories + heatmap figure, and a `st.download_button` exporting the scouting JSON (`ftc_biobuzz_analysis.json`).

---

## 6. Verification Plan & Left to Builder

### Left to Builder
- Internal helper structuring, exact Matplotlib typography/colors, progress callback signature between pipeline runner and Streamlit, and synthetic OpenCV test fixtures.

### Verification Criteria
1. Unpack `artifacts_bundle.zip` into `artifacts/`, `docs/`, and `scripts/` without disturbing `.gitignore` protections.
2. Run unit test suite (`unittest`) covering `homography`, `detector` (including ONNX-to-PT fallback and person-IoU filtering), `tracker` (including pre-ByteTrack homography filtering), `relabel` (red/blue/unknown HSV voting), and `analytics` (distance, smoothed speed, quadrants, plot generation, JSON schema).
3. Run `.venv/bin/python -m py_compile app.py src/__init__.py src/homography.py src/detector.py src/tracker.py src/relabel.py src/analytics.py`.
4. Smoke-test loading the real extracted `artifacts/best.pt` (and `artifacts/best.onnx` if `onnxruntime` is installed) on a sample frame from `data/match.mp4` to confirm end-to-end compatibility on this Mac.
5. Verify `git status` confirms no ignored weights or videos are tracked.

from __future__ import annotations

import importlib.util
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import analyze_match, export_json, render_field_figure
from src.components.field_calibrator import field_calibrator
from src.detector import RobotDetector, load_model_card, resolve_model_path
from src.homography import FIELD_SIZE_METERS, FieldHomography
from src.ocr import is_easyocr_available
from src.reid import extract_robot_signature, get_reid_device
from src.tracker import SLOT_IDS, RobotTracker, smooth_and_repair_tracks
from src.visualizer import render_annotated_video

ARTIFACTS_DIR = Path("artifacts")
DEFAULT_LOCAL_VIDEO = Path("data/match.mp4")


def _default_corners(width: int, height: int) -> list[tuple[int, int]]:
    mx = int(width * 0.10)
    my = int(height * 0.12)
    return [
        (mx, my),
        (width - mx, my),
        (width - mx, height - my),
        (mx, height - my),
    ]


def _crop_rgb_preview(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray | None:
    """Return an RGB crop preview for a bounding box."""
    fh, fw = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx1 = max(0, min(fw, int(x1)))
    cy1 = max(0, min(fh, int(y1)))
    cx2 = max(0, min(fw, int(x2)))
    cy2 = max(0, min(fh, int(y2)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)


def _set_field_corners(corners: list[tuple[int, int]]) -> None:
    """Persist saved and draft field corners cleanly in st.session_state."""
    normalized = [(int(x), int(y)) for x, y in corners]
    st.session_state["field_corners"] = list(normalized)
    st.session_state["draft_field_corners"] = list(normalized)


def _get_video_info(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Nu pot deschide videoclipul: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {
        "width": width,
        "height": height,
        "fps": fps if fps > 0 else 30.0,
        "total_frames": max(0, total_frames),
        "duration_s": round(total_frames / fps, 2) if fps > 0 else 0.0,
    }


def _find_first_good_frame_idx(video_path: Path, max_probe: int = 120) -> int:
    """Skip black/intro frames and return the first reasonably bright, sharp frame index."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    best_idx = 0
    best_score = -1.0
    try:
        for idx in range(max_probe):
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_val = float(gray.mean())
            if mean_val < 20.0:
                continue
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharpness >= 80.0:
                return idx
            if sharpness > best_score:
                best_score = sharpness
                best_idx = idx
    finally:
        cap.release()
    return best_idx


def _read_frame_at(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
        ret, frame = cap.read()
        return frame if ret else None
    finally:
        cap.release()


def _resolve_uploaded_video(uploaded_file: Any) -> Path:
    file_sig = f"{uploaded_file.name}:{uploaded_file.size}"
    if (
        st.session_state.get("uploaded_video_sig") == file_sig
        and st.session_state.get("uploaded_video_path")
        and Path(st.session_state["uploaded_video_path"]).is_file()
    ):
        return Path(st.session_state["uploaded_video_path"])

    suffix = Path(uploaded_file.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.getbuffer())
    tmp.close()
    st.session_state["uploaded_video_sig"] = file_sig
    st.session_state["uploaded_video_path"] = tmp.name
    return Path(tmp.name)


def _render_sidebar_model_status() -> bool:
    """Display artifacts status and model_card.json metrics; return True if a model exists."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("Status model")

    onnx_exists = (ARTIFACTS_DIR / "best.onnx").is_file()
    pt_exists = (ARTIFACTS_DIR / "best.pt").is_file()
    ort_available = importlib.util.find_spec("onnxruntime") is not None
    model_path, _ = resolve_model_path(ARTIFACTS_DIR)

    if onnx_exists and ort_available:
        st.sidebar.success("Model activ: `artifacts/best.onnx` (ONNX Runtime)")
    elif onnx_exists and pt_exists and not ort_available:
        st.sidebar.warning(
            "`best.onnx` găsit, dar `onnxruntime` nu este instalat. "
            "Se va folosi fallback automat pe `artifacts/best.pt`."
        )
    elif pt_exists:
        st.sidebar.info("Model activ: `artifacts/best.pt` (PyTorch fallback)")
    elif onnx_exists and not ort_available:
        st.sidebar.error(
            "`best.onnx` găsit, dar lipsește `onnxruntime` și `best.pt` nu există. "
            "Rulează `pip install onnxruntime`."
        )
        return False
    else:
        st.sidebar.error(
            "Nu există niciun model în `artifacts/`. "
            "Copiază `best.onnx` sau `best.pt` în folderul `artifacts/`."
        )
        return False

    card = load_model_card(ARTIFACTS_DIR)
    if card:
        metrics = card.get("metrics", {})
        with st.sidebar.expander("Metrici model (`model_card.json`)", expanded=True):
            st.caption(f"**{card.get('model_name', 'FTC Robot Detector')}**")
            c1, c2 = st.columns(2)
            c1.metric("mAP50", f"{metrics.get('mAP50', 0.0):.3f}")
            c2.metric("mAP50-95", f"{metrics.get('mAP50-95', 0.0):.3f}")
            c3, c4 = st.columns(2)
            c3.metric("Precision", f"{metrics.get('precision', 0.0):.3f}")
            c4.metric("Recall", f"{metrics.get('recall', 0.0):.3f}")
            st.caption(
                f"Train: {card.get('train_images', '?')} img · "
                f"Val: {card.get('val_images', '?')} img · "
                f"Epochs: {card.get('epochs_ran', '?')} · "
                f"imgsz: {card.get('imgsz', '?')}"
            )
    else:
        st.sidebar.caption("`artifacts/model_card.json` nu a fost găsit (opțional).")

    reid_dev = get_reid_device()
    if reid_dev in ("cuda", "mps", "cpu"):
        st.sidebar.caption(f"Re-ID vizual: `MobileNetV3-Small ({reid_dev.upper()}) + HSV`")
    else:
        st.sidebar.caption("Re-ID vizual: `HSV + Spatial (fallback)`")

    return model_path is not None


def _run_pipeline(
    video_path: Path,
    video_filename: str,
    corners_px: list[tuple[float, float]],
    exclusions_m: list[tuple[float, float, float, float]],
    red_side: str,
    conf_thresh: float,
    iou_thresh: float,
    filter_persons: bool,
    ignore_outside_field: bool,
    frame_stride: int,
    generate_replay: bool,
    robot_refs: dict[str, dict[str, Any]] | None,
    enable_ocr: bool,
    allowed_teams: dict[str, list[str]] | None,
    progress_bar: Any,
    status_box: Any,
) -> dict[str, Any]:
    homography = FieldHomography(corners_px, field_size_m=FIELD_SIZE_METERS)
    detector = RobotDetector(
        artifacts_dir=ARTIFACTS_DIR,
        conf=conf_thresh,
        iou=iou_thresh,
        filter_persons=filter_persons,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Nu pot deschide videoclipul: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    low_conf_floor = min(0.20, conf_thresh)
    tracker = RobotTracker(
        homography=homography,
        fps=fps,
        red_side=red_side,
        conf_thresh=conf_thresh,
        low_conf_thresh=low_conf_floor,
        ignore_outside_field=ignore_outside_field,
        exclusions=exclusions_m,
        robot_refs=robot_refs,
        enable_ocr=enable_ocr,
        allowed_teams=allowed_teams,
    )

    frame_idx = 0
    analyzed_frames = 0
    t0 = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_stride == 0:
                detections = detector.detect(
                    frame,
                    conf=low_conf_floor,
                    filter_persons=filter_persons,
                    homography=homography if ignore_outside_field else None,
                )
                tracker.update(
                    detections,
                    frame_idx=frame_idx,
                    time_s=frame_idx / fps,
                    frame_bgr=frame,
                )
                analyzed_frames += 1

                if total_frames > 0 and (analyzed_frames % 5 == 0 or frame_idx == total_frames - 1):
                    frac = min(1.0, (frame_idx + 1) / float(total_frames))
                    elapsed = max(1e-3, time.perf_counter() - t0)
                    proc_fps = analyzed_frames / elapsed
                    progress_bar.progress(frac)
                    status_box.text(
                        f"Cadru {frame_idx + 1}/{total_frames} · "
                        f"Analizate: {analyzed_frames} · "
                        f"Viteză procesare: {proc_fps:.1f} fps · "
                        f"Sloturi inițializate: {tracker.initialized_count}/4"
                    )
            frame_idx += 1
    finally:
        cap.release()

    progress_bar.progress(1.0)
    processed_total = max(frame_idx, total_frames)
    elapsed_total = max(1e-3, time.perf_counter() - t0)
    status_box.text(
        f"Finalizat: {analyzed_frames} cadre analizate în {elapsed_total:.1f}s "
        f"({analyzed_frames / elapsed_total:.1f} fps) · Backend: {detector.backend.upper()}"
    )

    raw_tracks_history = tracker.get_history()
    tracks_history = smooth_and_repair_tracks(
        raw_tracks_history,
        fps=fps,
        frame_stride=frame_stride,
    )
    predicted_history = tracker.get_predicted_history()
    alliances = tracker.get_alliances()
    team_numbers = tracker.get_team_numbers()

    annotated_video_path: str | None = None
    replay_codec: str | None = None
    replay_warning: str | None = None

    if generate_replay:
        status_box.text("Se generează videoclipul replay adnotat (bounding boxes + trails)...")
        progress_bar.progress(0.0)
        tmp_replay = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp_replay_path = Path(tmp_replay.name)
        tmp_replay.close()

        replay_info = render_annotated_video(
            video_path=video_path,
            tracker_history=tracks_history,
            homography=homography,
            output_path=tmp_replay_path,
            predicted_history=predicted_history,
            team_numbers=team_numbers,
            frame_stride=frame_stride,
            draw_field_polygon=ignore_outside_field,
            trail_length=25,
            progress_callback=lambda frac: progress_bar.progress(min(1.0, float(frac))),
        )
        annotated_video_path = replay_info["output_path"]
        replay_codec = replay_info["codec"]
        replay_warning = replay_info["warning"]
        status_box.text(
            f"Finalizat: {analyzed_frames} cadre analizate ({elapsed_total:.1f}s) · "
            f"Replay generat ({replay_codec.upper()})"
        )

    video_meta = {
        "filename": video_filename,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "total_frames": processed_total,
        "duration_s": round(processed_total / fps, 3) if fps > 0 else 0.0,
        "analyzed_frames": analyzed_frames,
        "frame_stride": frame_stride,
    }
    config = {
        "tracker": "fixed_4_slot_reid",
        "post_processing": "kalman2d_gapfill_savgol",
        "reid_device": get_reid_device(),
        "slots": list(SLOT_IDS),
        "enrolled_slots": sorted(list((robot_refs or {}).keys())),
        "red_side": red_side,
        "enable_ocr": enable_ocr,
        "allowed_teams": allowed_teams,
        "conf": conf_thresh,
        "iou": iou_thresh,
        "filter_persons": filter_persons,
        "ignore_outside_field": ignore_outside_field,
        "model_path": str(detector.model_path),
        "backend": detector.backend,
        "fallback_reason": detector.fallback_reason,
        "homography_corners_px": [[round(x, 1), round(y, 1)] for x, y in corners_px],
        "exclusion_zones_m": [list(z) for z in exclusions_m],
    }
    payload = analyze_match(
        tracks_history=tracks_history,
        alliances=alliances,
        team_numbers=team_numbers,
        total_frames=max(1, analyzed_frames),
        fps=fps,
        video_meta=video_meta,
        config=config,
        field_size_m=FIELD_SIZE_METERS,
    )
    return {
        "payload": payload,
        "tracks_history": tracks_history,
        "alliances": alliances,
        "team_numbers": team_numbers,
        "exclusions_m": exclusions_m,
        "backend": detector.backend,
        "fallback_reason": detector.fallback_reason,
        "annotated_video_path": annotated_video_path,
        "replay_codec": replay_codec,
        "replay_warning": replay_warning,
    }


def main() -> None:
    st.set_page_config(page_title="FTC BIOBUZZ Video Analyzer", layout="wide")
    st.title("FTC BIOBUZZ Video Analyzer")
    st.caption(
        "Analiză video locală optimizată pentru Apple Silicon — homografie FTC (3.6576 m × 3.6576 m), "
        "detecție YOLO/ONNX și Fixed-4-Slot Field Tracker (R1, R2, B1, B2) cu Hungarian assignment."
    )

    # Sidebar controls
    st.sidebar.header("Configurare analiză")
    uploaded_file = st.sidebar.file_uploader(
        "Încarcă videoclip meci (.mp4 / .mov)",
        type=["mp4", "mov"],
    )
    use_local_sample = False
    if uploaded_file is None and DEFAULT_LOCAL_VIDEO.is_file():
        use_local_sample = st.sidebar.checkbox(
            f"Folosește sample local (`{DEFAULT_LOCAL_VIDEO}`)",
            value=True,
        )

    conf_thresh = st.sidebar.slider(
        "Prag încredere detecție (conf)",
        min_value=0.10,
        max_value=0.95,
        value=0.45,
        step=0.05,
        help="Pragul minim de încredere pentru detecțiile YOLO trimise către cele 4 sloturi fixe.",
    )
    alliance_layout = st.sidebar.radio(
        "Poziție alianțe la start",
        options=["Red Stânga / Blue Dreapta", "Blue Stânga / Red Dreapta"],
        index=0,
        help="Folosit la inițializarea sloturilor R1, R2, B1, B2 în primele cadre ale meciului.",
    )
    red_side = "left" if alliance_layout.startswith("Red") else "right"
    frame_stride = st.sidebar.selectbox(
        "Frame stride (viteză pe MacBook Air)",
        options=[1, 2, 3],
        index=0,
        help="1 = toate cadrele (precizie maximă); 2/3 = procesare mai rapidă pe videoclipuri 60 fps.",
    )
    filter_persons = st.sidebar.toggle("Filtru anti-oameni (person)", value=True)
    ignore_outside_field = st.sidebar.toggle("Ignoră exteriorul terenului", value=True)
    generate_replay = st.sidebar.toggle(
        "Generează video replay cu bounding boxes",
        value=True,
    )

    ocr_installed = is_easyocr_available()
    enable_ocr = st.sidebar.toggle(
        "Activează OCR numere echipă",
        value=False,
        help="Citește rar (la 15 cadre / după coasting) numărul echipei de pe plăcuța robotului cu EasyOCR.",
    )
    allowed_teams: dict[str, list[str]] | None = None
    if enable_ocr:
        if not ocr_installed:
            st.sidebar.warning(
                "`easyocr` nu este instalat. Rulează `pip install easyocr` pentru OCR."
            )
        with st.sidebar.expander("Numere echipe din meci (opțional)", expanded=True):
            rc1, rc2 = st.columns(2)
            r_t1 = rc1.text_input("Red Team 1", value="", placeholder="ex. 25631")
            r_t2 = rc2.text_input("Red Team 2", value="", placeholder="ex. 12345")
            bc1, bc2 = st.columns(2)
            b_t1 = bc1.text_input("Blue Team 1", value="", placeholder="ex. 24261")
            b_t2 = bc2.text_input("Blue Team 2", value="", placeholder="ex. 11556")
            red_list = ["".join(ch for ch in s if ch.isdigit()) for s in (r_t1, r_t2)]
            blue_list = ["".join(ch for ch in s if ch.isdigit()) for s in (b_t1, b_t2)]
            red_list = [t for t in red_list if t]
            blue_list = [t for t in blue_list if t]
            if red_list or blue_list:
                allowed_teams = {"red": red_list, "blue": blue_list}

    exclusions_m: list[tuple[float, float, float, float]] = []
    with st.sidebar.expander("Zonă de excludere centrală (BIOBUZZ)"):
        enable_excl = st.checkbox("Exclude structura centrală statică", value=False)
        ec1, ec2 = st.columns(2)
        ex_min = ec1.number_input("X min (m)", 0.0, FIELD_SIZE_METERS, 1.33, 0.05)
        ey_min = ec2.number_input("Y min (m)", 0.0, FIELD_SIZE_METERS, 1.33, 0.05)
        ex_max = ec1.number_input("X max (m)", 0.0, FIELD_SIZE_METERS, 2.33, 0.05)
        ey_max = ec2.number_input("Y max (m)", 0.0, FIELD_SIZE_METERS, 2.33, 0.05)
        if enable_excl and ex_max > ex_min and ey_max > ey_min:
            exclusions_m.append((float(ex_min), float(ey_min), float(ex_max), float(ey_max)))

    model_ready = _render_sidebar_model_status()

    # Resolve active video source
    video_path: Path | None = None
    video_filename = ""
    if uploaded_file is not None:
        video_path = _resolve_uploaded_video(uploaded_file)
        video_filename = uploaded_file.name
    elif use_local_sample and DEFAULT_LOCAL_VIDEO.is_file():
        video_path = DEFAULT_LOCAL_VIDEO
        video_filename = DEFAULT_LOCAL_VIDEO.name

    if video_path is None:
        st.info(
            "Încarcă un videoclip `.mp4` sau `.mov` din bara laterală pentru a începe calibrarea "
            "terenului și analiza."
        )
        st.stop()

    video_info = _get_video_info(video_path)
    width = video_info["width"]
    height = video_info["height"]
    total_frames = video_info["total_frames"]

    # Reset calibration & enrollment state ONCE when a different video is selected
    video_key = f"{video_filename}:{width}x{height}:{total_frames}"
    if (
        st.session_state.get("active_video_key") != video_key
        or "field_corners" not in st.session_state
    ):
        st.session_state["active_video_key"] = video_key
        _set_field_corners(_default_corners(width, height))
        st.session_state["corners_seed_ver"] = 0
        st.session_state["robot_refs"] = {}
        st.session_state["draft_robot_boxes"] = {}
        st.session_state["box_seed_ver"] = 0
        st.session_state["calib_frame_idx"] = _find_first_good_frame_idx(video_path)
        st.session_state["analysis_result"] = None
    else:
        st.session_state.setdefault("draft_field_corners", list(st.session_state["field_corners"]))
        st.session_state.setdefault("corners_seed_ver", 0)
        st.session_state.setdefault("robot_refs", {})
        st.session_state.setdefault("draft_robot_boxes", {})
        st.session_state.setdefault("box_seed_ver", 0)

    tab_calib, tab_analysis = st.tabs(["Calibrare teren", "Analiză & Rezultate"])

    # ---------------- TAB 1: Field Calibration & One-Shot Re-ID Enrollment ----------------
    with tab_calib:
        st.subheader("Calibrare teren & Înrolare roboți (One-Shot Re-ID)")
        st.caption(
            f"Rezoluție video: **{width} × {height}** · **{video_info['fps']:.1f} fps** · "
            f"**{total_frames}** cadre ({video_info['duration_s']:.1f}s) · "
            f"Teren real: **{FIELD_SIZE_METERS:.4f} m × {FIELD_SIZE_METERS:.4f} m** (12×12 ft)"
        )

        max_idx = max(0, total_frames - 1)
        frame_idx = st.slider(
            "Cadru pentru calibrare / înrolare roboți",
            min_value=0,
            max_value=max_idx,
            value=min(int(st.session_state.get("calib_frame_idx", 0)), max_idx),
            step=1,
            key="calib_frame_slider",
        )
        st.session_state["calib_frame_idx"] = frame_idx

        calib_mode_label = st.radio(
            "Mod lucru pe canvas",
            options=[
                "Mod 1 · Delimitarea terenului (4 colțuri)",
                "Mod 2 · Amprentă vizuală roboți (R1, R2, B1, B2)",
            ],
            horizontal=True,
            key="calib_mode_radio",
        )
        is_field_mode = calib_mode_label.startswith("Mod 1")

        frame_bgr = _read_frame_at(video_path, frame_idx)
        if frame_bgr is None:
            st.error("Nu am putut citi cadrul selectat din videoclip.")
        else:
            saved_corners = list(st.session_state["field_corners"])
            draft_corners = list(st.session_state["draft_field_corners"])
            corners_seed = f"{video_key}:c{st.session_state['corners_seed_ver']}"
            robot_refs: dict[str, dict[str, Any]] = st.session_state["robot_refs"]
            draft_boxes: dict[str, tuple[int, int, int, int]] = st.session_state["draft_robot_boxes"]

            if is_field_mode:
                ev = field_calibrator(
                    frame_bgr,
                    corners_px=draft_corners,
                    exclusions_m=exclusions_m,
                    field_size_m=FIELD_SIZE_METERS,
                    mode="field",
                    corners_seed=corners_seed,
                    key=f"calib_canvas_{video_key}",
                )
                if ev is not None and ev.get("type") == "field":
                    new_c = ev["corners"]
                    if new_c != draft_corners:
                        st.session_state["draft_field_corners"] = new_c
                        draft_corners = new_c

                b1, b2, b3 = st.columns([1.4, 1.0, 2.2])
                if b1.button("Salvează delimitarea terenului", type="primary", use_container_width=True):
                    try:
                        new_h = FieldHomography(draft_corners, field_size_m=FIELD_SIZE_METERS)
                        st.session_state["field_corners"] = list(draft_corners)
                        saved_corners = list(draft_corners)
                        # Re-project any already-enrolled robot references onto the updated homography
                        for sid, ref in robot_refs.items():
                            rx1, _, rx2, ry2 = ref["bbox"]
                            ref["pos_m"] = new_h.project_point((rx1 + rx2) / 2.0, ry2)
                        st.success("Delimitarea terenului a fost salvată!")
                    except ValueError as exc:
                        st.error(f"Poligon invalid: {exc}")

                if b2.button("Resetează colțurile", use_container_width=True):
                    _set_field_corners(_default_corners(width, height))
                    st.session_state["corners_seed_ver"] += 1
                    st.rerun()

                if draft_corners == saved_corners:
                    b3.success(f"Salvat ✓ — TL{saved_corners[0]} · TR{saved_corners[1]} · BR{saved_corners[2]} · BL{saved_corners[3]}")
                else:
                    b3.info("Modificări nesalvate — apasă „Salvează delimitarea terenului”.")
            else:
                active_slot = st.radio(
                    "Selectează robotul pentru înrolare",
                    options=list(SLOT_IDS),
                    horizontal=True,
                    key="reid_active_slot",
                )
                saved_boxes_map = {
                    sid: ref["bbox"] for sid, ref in robot_refs.items() if "bbox" in ref
                }
                initial_box = draft_boxes.get(active_slot) or saved_boxes_map.get(active_slot)
                box_seed = f"{video_key}:{active_slot}:b{st.session_state['box_seed_ver']}"

                col_canvas, col_side = st.columns([2.35, 1.0], gap="medium")
                with col_canvas:
                    ev = field_calibrator(
                        frame_bgr,
                        corners_px=saved_corners,
                        exclusions_m=exclusions_m,
                        field_size_m=FIELD_SIZE_METERS,
                        mode="reid",
                        corners_seed=corners_seed,
                        active_slot=active_slot,
                        initial_box=initial_box,
                        saved_boxes=saved_boxes_map,
                        box_seed=box_seed,
                        key=f"calib_canvas_{video_key}",
                    )
                    if ev is not None and ev.get("type") == "reid":
                        ev_slot = str(ev["slot"])
                        ev_box = ev["bbox"]
                        if draft_boxes.get(ev_slot) != ev_box:
                            draft_boxes[ev_slot] = ev_box
                            st.session_state["draft_robot_boxes"] = draft_boxes

                current_box = draft_boxes.get(active_slot) or saved_boxes_map.get(active_slot)

                with col_side:
                    st.markdown(f"#### Referință `{active_slot}`")
                    if current_box is not None:
                        preview_rgb = _crop_rgb_preview(frame_bgr, current_box)
                        if preview_rgb is not None:
                            st.image(
                                preview_rgb,
                                caption=f"Crop {active_slot}: {current_box}",
                                use_container_width=True,
                            )
                        try:
                            h_curr = FieldHomography(saved_corners, field_size_m=FIELD_SIZE_METERS)
                            bx1, _, bx2, by2 = current_box
                            px_m, py_m = h_curr.project_point((bx1 + bx2) / 2.0, by2)
                            st.caption(f"Poziție teren: **({px_m:.2f} m, {py_m:.2f} m)**")
                        except ValueError:
                            px_m, py_m = 0.0, 0.0
                    else:
                        st.info(
                            f"Desenează cu mouse-ul un box peste **`{active_slot}`** pe imaginea din stânga."
                        )

                    if st.button(
                        "Salvează referința pentru slot",
                        type="primary",
                        disabled=current_box is None,
                        use_container_width=True,
                    ):
                        sig = extract_robot_signature(frame_bgr, current_box)
                        if sig is None:
                            st.error("Box invalid — nu am putut extrage amprenta vizuală.")
                        else:
                            h_curr = FieldHomography(saved_corners, field_size_m=FIELD_SIZE_METERS)
                            bx1, _, bx2, by2 = current_box
                            pos_m = h_curr.project_point((bx1 + bx2) / 2.0, by2)
                            thumb = _crop_rgb_preview(frame_bgr, current_box)
                            robot_refs[active_slot] = {
                                "slot_id": active_slot,
                                "frame_idx": int(frame_idx),
                                "bbox": tuple(int(v) for v in current_box),
                                "pos_m": (float(pos_m[0]), float(pos_m[1])),
                                "signature": sig,
                                "thumb_rgb": thumb,
                            }
                            st.session_state["robot_refs"] = robot_refs
                            st.success(
                                f"`{active_slot}` înrolat! (alianță detectată: `{sig.alliance_hint}`)"
                            )
                            st.rerun()

                    if st.button(
                        "Șterge referința slotului",
                        disabled=(active_slot not in robot_refs and active_slot not in draft_boxes),
                        use_container_width=True,
                    ):
                        robot_refs.pop(active_slot, None)
                        draft_boxes.pop(active_slot, None)
                        st.session_state["robot_refs"] = robot_refs
                        st.session_state["draft_robot_boxes"] = draft_boxes
                        st.session_state["box_seed_ver"] += 1
                        st.rerun()

                st.markdown("##### Status înrolare roboți (poze de buletin)")
                scols = st.columns(4)
                for col, sid in zip(scols, SLOT_IDS):
                    with col:
                        ref = robot_refs.get(sid)
                        if ref is not None:
                            st.markdown(f"**`{sid}`** — Înrolat ✓ (cadru {ref['frame_idx']})")
                            if ref.get("thumb_rgb") is not None:
                                st.image(ref["thumb_rgb"], width=110)
                            pm = ref["pos_m"]
                            st.caption(f"Start: ({pm[0]:.2f}m, {pm[1]:.2f}m)")
                        else:
                            st.markdown(f"**`{sid}`** — Neînrolat")
                            st.caption("Fallback automat")

    # ---------------- TAB 2: Analysis & Results ----------------
    with tab_analysis:
        st.subheader("Rulare pipeline & rezultate")
        enrolled_now = sorted(list(st.session_state.get("robot_refs", {}).keys()))
        if enrolled_now:
            st.caption(f"Referințe vizuale active (One-Shot Re-ID): **`{', '.join(enrolled_now)}`**")
        else:
            st.caption("Nicio referință vizuală salvată încă — se va folosi inițializarea automată (fallback).")

        run_disabled = not model_ready
        if run_disabled:
            st.warning(
                "Adaugă `best.onnx` sau `best.pt` în `artifacts/` (sau instalează `onnxruntime`) "
                "pentru a putea rula analiza."
            )

        if st.button("Rulează analiza", type="primary", disabled=run_disabled):
            corners_f = [(float(x), float(y)) for x, y in st.session_state["field_corners"]]
            try:
                FieldHomography(corners_f, field_size_m=FIELD_SIZE_METERS)
            except ValueError as exc:
                st.error(f"Calibrarea terenului nu este validă: {exc}")
                st.stop()

            progress_bar = st.progress(0.0)
            status_box = st.empty()
            try:
                old_replay = st.session_state.get("annotated_video_path")
                result = _run_pipeline(
                    video_path=video_path,
                    video_filename=video_filename,
                    corners_px=corners_f,
                    exclusions_m=exclusions_m,
                    red_side=red_side,
                    conf_thresh=float(conf_thresh),
                    iou_thresh=0.45,
                    filter_persons=bool(filter_persons),
                    ignore_outside_field=bool(ignore_outside_field),
                    frame_stride=int(frame_stride),
                    generate_replay=bool(generate_replay),
                    robot_refs=st.session_state.get("robot_refs", {}),
                    enable_ocr=bool(enable_ocr),
                    allowed_teams=allowed_teams,
                    progress_bar=progress_bar,
                    status_box=status_box,
                )
                st.session_state["analysis_result"] = result
                st.session_state["annotated_video_path"] = result.get("annotated_video_path")
                if old_replay and old_replay != result.get("annotated_video_path"):
                    Path(old_replay).unlink(missing_ok=True)
            except Exception as exc:
                st.error(f"Eroare în timpul analizei: {exc}")
                st.stop()

        result = st.session_state.get("analysis_result")
        if result is None:
            st.info("Ajustează colțurile terenului în Tab 1, apoi apasă **Rulează analiza**.")
            return

        payload = result["payload"]
        summary = payload["summary"]
        robots = payload["robots"]

        if result.get("fallback_reason"):
            st.info(
                f"Analiza a rulat cu fallback automat pe PyTorch (`best.pt`) deoarece `onnxruntime` "
                f"nu a putut încărca `best.onnx`."
            )

        # KPI cards
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Sloturi fixe", f"{summary['total_tracks']} (R1, R2, B1, B2)")
        k2.metric("Alianța Roșie", summary["red_robots"])
        k3.metric("Alianța Albastră", summary["blue_robots"])
        k4.metric("Durată meci (s)", f"{payload['video'].get('duration_s', 0.0):.1f}")
        k5.metric("Viteză max. globală", f"{summary['global_max_speed_mps']:.2f} m/s")

        # Per-robot stats table (always exact 4 rows: R1, R2, B1, B2)
        st.markdown("### Statistici per robot (R1, R2, B1, B2)")
        robots_by_id = {str(r["track_id"]): r for r in robots}
        rows = []
        for sid in SLOT_IDS:
            r = robots_by_id.get(sid)
            if r is None:
                continue
            rows.append(
                {
                    "Slot": sid,
                    "Echipă": f"#{r['team_number']}" if r.get("team_number") else "—",
                    "Alianță": r["alliance"],
                    "Distanță parcursă (m)": r["total_distance_m"],
                    "Viteză medie (m/s)": r["avg_speed_mps"],
                    "Viteză max. (m/s)": r["max_speed_mps"],
                    "Tracking real (%)": r.get("real_tracking_pct", r["match_coverage_pct"]),
                    "Interpolat (%)": r.get("interpolated_tracking_pct", 0.0),
                    "Urmărit total (%)": r["match_coverage_pct"],
                    "Cadre detectate": r["tracked_frames"],
                    "Q1_TL (s)": r["quadrant_time_s"]["Q1_TL"],
                    "Q2_TR (s)": r["quadrant_time_s"]["Q2_TR"],
                    "Q3_BL (s)": r["quadrant_time_s"]["Q3_BL"],
                    "Q4_BR (s)": r["quadrant_time_s"]["Q4_BR"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Top-down matplotlib figure (trajectories + heatmap)
        st.markdown("### Hartă Top-Down: traiectorii și heatmap")
        fig = render_field_figure(
            tracks_history=result["tracks_history"],
            alliances=result["alliances"],
            team_numbers=result.get("team_numbers"),
            field_size_m=FIELD_SIZE_METERS,
            exclusions=result["exclusions_m"],
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Scouting JSON download
        json_str = export_json(payload)
        st.download_button(
            label="Descarcă rezultate JSON (scouting)",
            data=json_str.encode("utf-8"),
            file_name="ftc_biobuzz_analysis.json",
            mime="application/json",
        )

        # Annotated Replay Video section
        replay_path_str = st.session_state.get("annotated_video_path") or result.get("annotated_video_path")
        if replay_path_str:
            replay_path = Path(replay_path_str)
            st.markdown("### Replay Video Adnotat")
            if result.get("replay_warning"):
                st.warning(result["replay_warning"])
            if replay_path.is_file():
                st.video(str(replay_path))
                st.download_button(
                    label="Descarcă video replay (.mp4)",
                    data=replay_path.read_bytes(),
                    file_name="ftc_biobuzz_replay.mp4",
                    mime="video/mp4",
                )
            else:
                st.info("Fișierul video adnotat temporar nu mai este disponibil. Rulează din nou analiza.")


if __name__ == "__main__":
    main()

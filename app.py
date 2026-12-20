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
from src.relabel import AllianceRelabeler
from src.tracker import RobotTracker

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

    return model_path is not None


def _run_pipeline(
    video_path: Path,
    video_filename: str,
    corners_px: list[tuple[float, float]],
    exclusions_m: list[tuple[float, float, float, float]],
    conf_thresh: float,
    iou_thresh: float,
    filter_persons: bool,
    ignore_outside_field: bool,
    frame_stride: int,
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

    # Map UI confidence slider to ByteTrack high/new thresholds while preserving low-conf recovery.
    track_low_thresh = min(0.10, conf_thresh * 0.5)
    tracker = RobotTracker(
        homography=homography,
        fps=fps,
        ignore_outside_field=ignore_outside_field,
        exclusions=exclusions_m,
        track_high_thresh=conf_thresh,
        track_low_thresh=track_low_thresh,
        new_track_thresh=conf_thresh,
    )
    relabeler = AllianceRelabeler(sample_stride=3, min_votes=2)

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
                    conf=track_low_thresh,
                    filter_persons=filter_persons,
                )
                active_tracks = tracker.update(
                    detections,
                    frame_idx=frame_idx,
                    time_s=frame_idx / fps,
                )
                for tid, pt in active_tracks:
                    relabeler.observe(
                        tid,
                        frame,
                        (pt.x1, pt.y1, pt.x2, pt.y2),
                        frame_idx=frame_idx,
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
                        f"Track-uri active: {len(tracker.tracks)}"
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

    tracks_history = tracker.get_history()
    alliances = relabeler.finalize(track_ids=list(tracks_history.keys()))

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
        "conf": conf_thresh,
        "iou": iou_thresh,
        "track_low_thresh": round(track_low_thresh, 4),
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
        total_frames=processed_total,
        fps=fps,
        video_meta=video_meta,
        config=config,
        field_size_m=FIELD_SIZE_METERS,
    )
    return {
        "payload": payload,
        "tracks_history": tracks_history,
        "alliances": alliances,
        "exclusions_m": exclusions_m,
        "backend": detector.backend,
        "fallback_reason": detector.fallback_reason,
    }


def main() -> None:
    st.set_page_config(page_title="FTC BIOBUZZ Video Analyzer", layout="wide")
    st.title("FTC BIOBUZZ Video Analyzer")
    st.caption(
        "Analiză video locală optimizată pentru Apple Silicon — homografie FTC (3.6576 m × 3.6576 m), "
        "detecție YOLO/ONNX, ByteTrack și hindsight HSV relabeling."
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
        help="Controlează pragul principal de detecție și inițiere a track-urilor ByteTrack.",
    )
    frame_stride = st.sidebar.selectbox(
        "Frame stride (viteză pe MacBook Air)",
        options=[1, 2, 3],
        index=0,
        help="1 = toate cadrele (precizie maximă); 2/3 = procesare mai rapidă pe videoclipuri 60 fps.",
    )
    filter_persons = st.sidebar.toggle("Filtru anti-oameni (person)", value=True)
    ignore_outside_field = st.sidebar.toggle("Ignoră exteriorul terenului", value=True)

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

    # Reset calibration defaults when a different video is selected
    video_key = f"{video_filename}:{width}x{height}:{total_frames}"
    if st.session_state.get("active_video_key") != video_key:
        st.session_state["active_video_key"] = video_key
        st.session_state["calib_corners"] = _default_corners(width, height)
        st.session_state["calib_rev"] = 0
        st.session_state["calib_frame_idx"] = _find_first_good_frame_idx(video_path)
        st.session_state["analysis_result"] = None

    tab_calib, tab_analysis = st.tabs(["Calibrare teren", "Analiză & Rezultate"])

    # ---------------- TAB 1: Field Calibration ----------------
    with tab_calib:
        st.subheader("Selectare colțuri teren FTC (TL, TR, BR, BL)")
        st.caption(
            f"Rezoluție video: **{width} × {height}** · **{video_info['fps']:.1f} fps** · "
            f"**{total_frames}** cadre ({video_info['duration_s']:.1f}s) · "
            f"Teren real: **{FIELD_SIZE_METERS:.4f} m × {FIELD_SIZE_METERS:.4f} m** (12×12 ft)"
        )

        max_idx = max(0, total_frames - 1)
        frame_idx = st.slider(
            "Cadru pentru calibrare",
            min_value=0,
            max_value=max_idx,
            value=min(int(st.session_state.get("calib_frame_idx", 0)), max_idx),
            step=1,
            key="calib_frame_slider",
        )
        st.session_state["calib_frame_idx"] = frame_idx

        current_corners = list(
            st.session_state.get("calib_corners", _default_corners(width, height))
        )
        calib_rev = int(st.session_state.get("calib_rev", 0))

        frame_bgr = _read_frame_at(video_path, frame_idx)
        if frame_bgr is None:
            st.error("Nu am putut citi cadrul selectat din videoclip.")
        else:
            st.caption(
                "Trage cele 4 colțuri verzi (`1: TL`–`4: BL`) direct pe imagine pentru a calibra terenul."
            )
            dragged_corners = field_calibrator(
                frame_bgr,
                corners_px=current_corners,
                exclusions_m=exclusions_m,
                field_size_m=FIELD_SIZE_METERS,
                key=f"field_calibrator_{video_key}_{calib_rev}",
            )
            if dragged_corners is not None and dragged_corners != current_corners:
                st.session_state["calib_corners"] = dragged_corners
                current_corners = dragged_corners

            try:
                FieldHomography(current_corners, field_size_m=FIELD_SIZE_METERS)
            except ValueError as exc:
                st.warning(f"Poligon invalid: {exc}")

        if st.button("Resetează colțurile implicite"):
            st.session_state["calib_corners"] = _default_corners(width, height)
            st.session_state["calib_rev"] = calib_rev + 1
            st.rerun()

        with st.expander("Ajustare fină coordonate (px)", expanded=False):
            labels = (
                "1 · Stânga-Sus (TL)",
                "2 · Dreapta-Sus (TR)",
                "3 · Dreapta-Jos (BR)",
                "4 · Stânga-Jos (BL)",
            )
            edited_corners: list[tuple[int, int]] = []
            cols = st.columns(4)
            for i, (col, label) in enumerate(zip(cols, labels)):
                with col:
                    st.markdown(f"**{label}**")
                    cx = st.number_input(
                        f"X{i + 1} (px)",
                        min_value=0,
                        max_value=max(1, width - 1),
                        value=int(current_corners[i][0]),
                        step=1,
                        key=f"corner_x_{i}_{video_key}_{calib_rev}",
                    )
                    cy = st.number_input(
                        f"Y{i + 1} (px)",
                        min_value=0,
                        max_value=max(1, height - 1),
                        value=int(current_corners[i][1]),
                        step=1,
                        key=f"corner_y_{i}_{video_key}_{calib_rev}",
                    )
                    edited_corners.append((int(cx), int(cy)))

            if st.button("Aplică coordonatele"):
                st.session_state["calib_corners"] = edited_corners
                st.session_state["calib_rev"] = calib_rev + 1
                st.rerun()

    # ---------------- TAB 2: Analysis & Results ----------------
    with tab_analysis:
        st.subheader("Rulare pipeline & rezultate")
        run_disabled = not model_ready
        if run_disabled:
            st.warning(
                "Adaugă `best.onnx` sau `best.pt` în `artifacts/` (sau instalează `onnxruntime`) "
                "pentru a putea rula analiza."
            )

        if st.button("Rulează analiza", type="primary", disabled=run_disabled):
            corners_f = [(float(x), float(y)) for x, y in st.session_state["calib_corners"]]
            try:
                FieldHomography(corners_f, field_size_m=FIELD_SIZE_METERS)
            except ValueError as exc:
                st.error(f"Calibrarea terenului nu este validă: {exc}")
                st.stop()

            progress_bar = st.progress(0.0)
            status_box = st.empty()
            try:
                result = _run_pipeline(
                    video_path=video_path,
                    video_filename=video_filename,
                    corners_px=corners_f,
                    exclusions_m=exclusions_m,
                    conf_thresh=float(conf_thresh),
                    iou_thresh=0.45,
                    filter_persons=bool(filter_persons),
                    ignore_outside_field=bool(ignore_outside_field),
                    frame_stride=int(frame_stride),
                    progress_bar=progress_bar,
                    status_box=status_box,
                )
                st.session_state["analysis_result"] = result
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
        k1.metric("Track-uri detectate", summary["total_tracks"])
        k2.metric("Alianța Roșie", summary["red_robots"])
        k3.metric("Alianța Albastră", summary["blue_robots"])
        k4.metric("Durată meci (s)", f"{payload['video'].get('duration_s', 0.0):.1f}")
        k5.metric("Viteză max. globală", f"{summary['global_max_speed_mps']:.2f} m/s")

        # Per-robot stats table
        st.markdown("### Statistici per robot")
        if robots:
            rows = [
                {
                    "Track ID": r["track_id"],
                    "Alianță": r["alliance"],
                    "Conf. alianță": round(r["alliance_confidence"], 2),
                    "Distanță (m)": r["total_distance_m"],
                    "Viteză medie (m/s)": r["avg_speed_mps"],
                    "Viteză max. (m/s)": r["max_speed_mps"],
                    "Acoperire (%)": r["match_coverage_pct"],
                    "Q1_TL (s)": r["quadrant_time_s"]["Q1_TL"],
                    "Q2_TR (s)": r["quadrant_time_s"]["Q2_TR"],
                    "Q3_BL (s)": r["quadrant_time_s"]["Q3_BL"],
                    "Q4_BR (s)": r["quadrant_time_s"]["Q4_BR"],
                }
                for r in robots
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("Nu au fost detectați roboți în interiorul terenului calibrat.")

        # Top-down matplotlib figure (trajectories + heatmap)
        st.markdown("### Hartă Top-Down: traiectorii și heatmap")
        fig = render_field_figure(
            tracks_history=result["tracks_history"],
            alliances=result["alliances"],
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


if __name__ == "__main__":
    main()

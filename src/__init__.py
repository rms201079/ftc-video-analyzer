from __future__ import annotations

from src.analytics import (
    QUADRANT_NAMES,
    analyze_match,
    compute_robot_metrics,
    export_json,
    get_quadrant,
    render_field_figure,
)
from src.detector import (
    Detection,
    RobotDetector,
    compute_iou,
    filter_person_overlaps,
    load_model_card,
    resolve_model_path,
)
from src.homography import (
    FIELD_MARGIN_M,
    FIELD_SIZE_METERS,
    FieldHomography,
    bbox_footpoint,
    draw_calibration_overlay,
    is_in_exclusion_zone,
)
from src.ocr import detect_alliance_plate, is_easyocr_available, read_team_number
from src.reid import (
    RobotSignature,
    blend_signatures,
    compute_visual_similarity,
    extract_robot_signature,
    extract_robot_signatures_batch,
    get_reid_device,
    is_deep_reid_available,
)
from src.relabel import AllianceRelabeler, classify_crop_alliance
from src.tracker import (
    SLOT_ALLIANCE,
    SLOT_IDS,
    FixedSlotTracker,
    KalmanFilter2D,
    RobotSlot,
    RobotTracker,
    TrackPoint,
    smooth_and_repair_tracks,
)
from src.visualizer import find_ffmpeg, render_annotated_video

__all__ = [
    "AllianceRelabeler",
    "Detection",
    "FIELD_MARGIN_M",
    "FIELD_SIZE_METERS",
    "FieldHomography",
    "FixedSlotTracker",
    "KalmanFilter2D",
    "QUADRANT_NAMES",
    "RobotDetector",
    "RobotSignature",
    "RobotSlot",
    "RobotTracker",
    "SLOT_ALLIANCE",
    "SLOT_IDS",
    "TrackPoint",
    "analyze_match",
    "bbox_footpoint",
    "blend_signatures",
    "classify_crop_alliance",
    "compute_iou",
    "compute_robot_metrics",
    "compute_visual_similarity",
    "detect_alliance_plate",
    "draw_calibration_overlay",
    "export_json",
    "extract_robot_signature",
    "extract_robot_signatures_batch",
    "filter_person_overlaps",
    "find_ffmpeg",
    "get_quadrant",
    "get_reid_device",
    "is_deep_reid_available",
    "is_easyocr_available",
    "is_in_exclusion_zone",
    "load_model_card",
    "read_team_number",
    "render_annotated_video",
    "render_field_figure",
    "resolve_model_path",
    "smooth_and_repair_tracks",
]

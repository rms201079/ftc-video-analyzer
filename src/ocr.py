from __future__ import annotations

import difflib
import importlib.util
import re
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

_EASYOCR_READER: Any | None = None
_EASYOCR_INIT_FAILED = False
_DIGIT_RE = re.compile(r"\d+")


def is_easyocr_available() -> bool:
    """Return True if the easyocr package is installed in the current environment."""
    return importlib.util.find_spec("easyocr") is not None


def get_ocr_device() -> str:
    """Return target OCR compute device: 'cuda' when NVIDIA GPU is available, else 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _get_easyocr_reader() -> Any | None:
    """Lazily initialize EasyOCR singleton on CUDA when available, falling back to CPU."""
    global _EASYOCR_READER, _EASYOCR_INIT_FAILED
    if _EASYOCR_READER is not None:
        return _EASYOCR_READER
    if _EASYOCR_INIT_FAILED or not is_easyocr_available():
        return None
    use_gpu = get_ocr_device() == "cuda"
    try:
        import easyocr

        _EASYOCR_READER = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
        return _EASYOCR_READER
    except Exception:
        if use_gpu:
            try:
                import easyocr

                _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
                return _EASYOCR_READER
            except Exception:
                pass
        _EASYOCR_INIT_FAILED = True
        return None


def detect_alliance_plate(
    crop: np.ndarray,
    min_ratio: float = 0.025,
    dominance_ratio: float = 1.25,
) -> tuple[str, np.ndarray | None]:
    """Detect dominant alliance marker plate color ('red'/'blue'/'unknown') and sub-crop.

    In FTC, team number plates use high-contrast white digits on saturated red or
    blue backgrounds. Morphological closing bridges the white digits so the whole
    plate forms a single contour.
    """
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return "unknown", None

    h, w = crop.shape[:2]
    if h < 4 or w < 4:
        return "unknown", None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    vivid = (sat >= 95) & (val >= 60)
    red_mask = (vivid & ((hue <= 12) | (hue >= 168))).astype(np.uint8) * 255
    blue_mask = (vivid & (hue >= 96) & (hue <= 134)).astype(np.uint8) * 255

    total_px = float(h * w)
    red_ratio = float(np.count_nonzero(red_mask)) / total_px
    blue_ratio = float(np.count_nonzero(blue_mask)) / total_px

    if red_ratio >= min_ratio and red_ratio > blue_ratio * dominance_ratio:
        plate_color = "red"
        win_mask = red_mask
    elif blue_ratio >= min_ratio and blue_ratio > red_ratio * dominance_ratio:
        plate_color = "blue"
        win_mask = blue_mask
    else:
        return "unknown", None

    # Bridge white digits inside the colored plate rectangle
    kw = max(3, min(15, w // 10))
    kh = max(3, min(15, h // 10))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    closed = cv2.morphologyEx(win_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return plate_color, None

    best_cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(best_cnt))
    if area < max(16.0, total_px * 0.01):
        return plate_color, None

    bx, by, bw, bh = cv2.boundingRect(best_cnt)
    pad_x = max(2, int(round(bw * 0.12)))
    pad_y = max(2, int(round(bh * 0.12)))
    x1 = max(0, bx - pad_x)
    y1 = max(0, by - pad_y)
    x2 = min(w, bx + bw + pad_x)
    y2 = min(h, by + bh + pad_y)
    if x2 <= x1 or y2 <= y1:
        return plate_color, None

    return plate_color, crop[y1:y2, x1:x2]


def _enhance_for_ocr(crop_bgr: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Upscale (at least 64px high) and boost contrast via CLAHE for small FTC digits."""
    h, w = crop_bgr.shape[:2]
    eff_scale = max(float(scale), 64.0 / max(1.0, float(h)))
    eff_scale = min(eff_scale, 4.0)
    up = cv2.resize(
        crop_bgr,
        (max(1, int(round(w * eff_scale))), max(1, int(round(h * eff_scale)))),
        interpolation=cv2.INTER_CUBIC,
    )
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _extract_candidate_pools(
    plate_color: str,
    allowed_teams: Mapping[str, Sequence[str]] | Sequence[str] | None,
) -> list[str]:
    if not allowed_teams:
        return []
    if isinstance(allowed_teams, Mapping):
        if plate_color in ("red", "blue"):
            primary = [re.sub(r"\D", "", str(t)) for t in allowed_teams.get(plate_color, ())]
            primary = [t for t in primary if t]
            if primary:
                return primary
        all_t: list[str] = []
        for vals in allowed_teams.values():
            for t in vals:
                clean = re.sub(r"\D", "", str(t))
                if clean:
                    all_t.append(clean)
        return all_t
    return [re.sub(r"\D", "", str(t)) for t in allowed_teams if re.sub(r"\D", "", str(t))]


def match_team_number(
    raw_text: str,
    plate_color: str = "unknown",
    allowed_teams: Mapping[str, Sequence[str]] | Sequence[str] | None = None,
) -> tuple[str | None, float]:
    """Match OCR digits against FTC 3-5 digit rule or fuzzy-match allowed_teams."""
    digits = "".join(_DIGIT_RE.findall(str(raw_text)))
    if not digits:
        return None, 0.0

    pool = _extract_candidate_pools(plate_color, allowed_teams)
    if not pool:
        if 3 <= len(digits) <= 5:
            return digits, 1.0
        return None, 0.0

    # Exact match
    if digits in pool:
        return digits, 1.0

    # Fuzzy match against known match team numbers
    best_team: str | None = None
    best_score = 0.0
    for team in pool:
        dist = _levenshtein(digits, team)
        ratio = difflib.SequenceMatcher(None, digits, team).ratio()
        max_len = max(len(digits), len(team))
        norm_sim = max(ratio, 1.0 - (dist / float(max_len)))
        # Allow substring match (e.g. "1155" -> "11556") or small edit distance
        is_substr = len(digits) >= 3 and (digits in team or team in digits)
        if is_substr or dist <= 1 or (max_len >= 4 and norm_sim >= 0.72):
            if norm_sim > best_score:
                best_score = norm_sim
                best_team = team

    if best_team is not None and best_score >= 0.70:
        return best_team, round(float(best_score), 4)
    return None, 0.0


def _default_easyocr_call(img: np.ndarray) -> Sequence[Any]:
    reader = _get_easyocr_reader()
    if reader is None:
        return []
    return reader.readtext(
        img,
        allowlist="0123456789",
        detail=1,
        paragraph=False,
    )


def read_team_number(
    frame: np.ndarray,
    bbox: Sequence[float],
    allowed_teams: Mapping[str, Sequence[str]] | Sequence[str] | None = None,
    min_conf: float = 0.35,
    min_box_w: int = 32,
    min_box_h: int = 24,
    _reader_fn: Callable[[np.ndarray], Sequence[Any]] | None = None,
) -> tuple[str | None, float, str]:
    """Read an FTC robot's team number from its alliance plate crop.

    Returns ``(team_number, confidence, plate_color)``. Fails softly with
    ``(None, 0.0, plate_color)`` when EasyOCR is unavailable, the box is too small
    to be readable, or digits cannot be matched.
    """
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return None, 0.0, "unknown"

    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox[:4])
    cx1 = max(0, min(fw, x1))
    cy1 = max(0, min(fh, y1))
    cx2 = max(0, min(fw, x2))
    cy2 = max(0, min(fh, y2))
    if (cx2 - cx1) < int(min_box_w) or (cy2 - cy1) < int(min_box_h):
        return None, 0.0, "unknown"

    robot_crop = frame[cy1:cy2, cx1:cx2]
    plate_color, plate_crop = detect_alliance_plate(robot_crop)

    reader_fn = _reader_fn or _default_easyocr_call
    if _reader_fn is None and not is_easyocr_available():
        return None, 0.0, plate_color

    # Prefer the detected saturated alliance plate sub-crop, falling back to full robot crop
    candidates = []
    if plate_crop is not None and plate_crop.size > 0:
        candidates.append(plate_crop)
    candidates.append(robot_crop)

    best_team: str | None = None
    best_conf = 0.0

    for cand_crop in candidates:
        enhanced = _enhance_for_ocr(cand_crop, scale=2.0)
        try:
            results = reader_fn(enhanced)
        except Exception:
            continue
        if not results:
            continue

        for entry in results:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                continue
            text, ocr_conf = str(entry[1]), float(entry[2])
            if ocr_conf < min_conf:
                continue
            matched, match_sim = match_team_number(
                text,
                plate_color=plate_color,
                allowed_teams=allowed_teams,
            )
            if matched is None:
                continue
            combined = ocr_conf * match_sim
            if combined > best_conf:
                best_conf = combined
                best_team = matched

        if best_team is not None:
            break

    if best_team is None:
        return None, 0.0, plate_color
    return best_team, round(float(best_conf), 4), plate_color

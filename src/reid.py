from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import cv2
import numpy as np


@dataclass
class RobotSignature:
    """Compact visual appearance descriptor for one-shot FTC robot Re-ID.

    Combines HSV + upper/lower spatial band histograms with an optional L2-normalized
    deep embedding (e.g., MobileNetV3-Small on Apple Silicon MPS).
    """

    global_hsv_hist: np.ndarray
    upper_hsv_hist: np.ndarray
    lower_hsv_hist: np.ndarray
    aspect_ratio: float
    alliance_hint: str = "unknown"
    red_score: float = 0.0
    blue_score: float = 0.0
    backend: str = "hsv_spatial_v1"
    embedding: np.ndarray | None = None


class SignatureExtractor(Protocol):
    """Modular interface for plugging in future neural Re-ID extractors."""

    def __call__(
        self,
        frame: np.ndarray,
        bbox: Sequence[float],
    ) -> RobotSignature | None:
        ...


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_DEEP_INPUT_SIZE = 128

_EMBEDDER_INSTANCE: _MobileNetV3Embedder | None = None
_EMBEDDER_INITIALIZED = False


class _MobileNetV3Embedder:
    """Lazy MobileNetV3-Small embedder with upper/lower spatial pooling on MPS/CPU."""

    def __init__(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        self._torch = torch
        self._F = F
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        self.device = device

        base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        # Keep convolutional backbone + first Linear(576->1024)+Hardswish projection
        self.features = base.features.eval().to(self.device)
        self.proj = nn.Sequential(base.classifier[0], base.classifier[1]).eval().to(self.device)
        self._init_norm_tensors()

    def _init_norm_tensors(self) -> None:
        torch = self._torch
        self._mean = torch.tensor(_IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

    def _fallback_to_cpu(self) -> None:
        self.device = "cpu"
        self.features = self.features.to("cpu")
        self.proj = self.proj.to("cpu")
        self._init_norm_tensors()

    def _forward_batch(self, crops_rgb_np: np.ndarray) -> np.ndarray:
        torch = self._torch
        F = self._F
        t = (
            torch.from_numpy(crops_rgb_np)
            .permute(0, 3, 1, 2)
            .to(self.device, dtype=torch.float32)
            / 255.0
        )
        t = (t - self._mean) / self._std
        with torch.inference_mode():
            fmap = self.features(t)
            h_mid = max(1, fmap.shape[2] // 2)
            top_pool = fmap[:, :, :h_mid, :].mean(dim=(2, 3))
            bot_pool = fmap[:, :, h_mid:, :].mean(dim=(2, 3))
            vec = torch.cat([self.proj(top_pool), self.proj(bot_pool)], dim=1)
            vec = F.normalize(vec, p=2, dim=1)
            return vec.detach().cpu().numpy().astype(np.float32, copy=False)

    def embed_batch(self, crops_bgr: Sequence[np.ndarray]) -> list[np.ndarray]:
        if not crops_bgr:
            return []
        resized = [
            cv2.resize(
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                (_DEEP_INPUT_SIZE, _DEEP_INPUT_SIZE),
                interpolation=cv2.INTER_AREA,
            )
            for crop in crops_bgr
        ]
        batch_np = np.stack(resized, axis=0)
        try:
            vecs = self._forward_batch(batch_np)
        except RuntimeError:
            if self.device != "mps":
                raise
            self._fallback_to_cpu()
            vecs = self._forward_batch(batch_np)
        return [vecs[i].copy() for i in range(vecs.shape[0])]


def _get_embedder() -> _MobileNetV3Embedder | None:
    """Return lazily initialized singleton embedder, or None for HSV-only fallback."""
    global _EMBEDDER_INSTANCE, _EMBEDDER_INITIALIZED
    if _EMBEDDER_INITIALIZED:
        return _EMBEDDER_INSTANCE
    _EMBEDDER_INITIALIZED = True
    try:
        _EMBEDDER_INSTANCE = _MobileNetV3Embedder()
    except Exception:
        _EMBEDDER_INSTANCE = None
    return _EMBEDDER_INSTANCE


def get_reid_device() -> str:
    """Return active Re-ID compute device: 'mps', 'cpu', or 'hsv_only'."""
    embedder = _get_embedder()
    if embedder is None:
        return "hsv_only"
    return embedder.device


def is_deep_reid_available() -> bool:
    """Return True when the MobileNetV3-Small Re-ID embedder is active."""
    return get_reid_device() in ("mps", "cpu")


def _compute_region_hsv_hist(hsv: np.ndarray) -> np.ndarray:
    """Compute a 128-bin L1-normalized descriptor: 16x6 H-S (chromatic) + 4x8 S-V."""
    if hsv.size == 0:
        return np.zeros(128, dtype=np.float32)

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Chromatic HxS histogram (robust to moderate lighting shifts)
    chroma_mask = ((sat >= 50) & (val >= 35)).astype(np.uint8) * 255
    has_chroma = int(np.count_nonzero(chroma_mask)) > 0
    if has_chroma:
        hs_hist = cv2.calcHist([hsv], [0, 1], chroma_mask, [16, 6], [0, 180, 0, 256])
        hs_vec = hs_hist.astype(np.float32).ravel()
        hs_sum = float(hs_vec.sum())
        if hs_sum > 0.0:
            hs_vec /= hs_sum
    else:
        hs_vec = np.zeros(96, dtype=np.float32)

    # Full SxV brightness/saturation histogram (distinguishes black vs silver vs white)
    sv_hist = cv2.calcHist([hsv], [1, 2], None, [4, 8], [0, 256, 0, 256]).astype(np.float32)
    # Softly blur along V axis so minor lighting shifts (e.g. 15% dimmer) stay smooth
    sv_smooth = sv_hist.copy()
    sv_smooth[:, 1:-1] = 0.2 * sv_hist[:, :-2] + 0.6 * sv_hist[:, 1:-1] + 0.2 * sv_hist[:, 2:]
    sv_smooth[:, 0] = 0.8 * sv_hist[:, 0] + 0.2 * sv_hist[:, 1]
    sv_smooth[:, -1] = 0.2 * sv_hist[:, -2] + 0.8 * sv_hist[:, -1]
    sv_vec = sv_smooth.ravel()
    sv_sum = float(sv_vec.sum())
    if sv_sum > 0.0:
        sv_vec /= sv_sum

    if has_chroma and hs_vec.sum() > 0.0:
        combined = np.concatenate([hs_vec * 0.85, sv_vec * 0.15]).astype(np.float32)
    else:
        combined = np.concatenate([np.zeros(96, dtype=np.float32), sv_vec]).astype(np.float32)

    total = float(combined.sum())
    if total > 0.0:
        combined /= total
    return combined


def _bhattacharyya_similarity(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    """Return Bhattacharyya coefficient in [0.0, 1.0] for two L1-normalized histograms."""
    if hist_a is None or hist_b is None or hist_a.shape != hist_b.shape:
        return 0.0
    bc = float(np.sum(np.sqrt(np.maximum(0.0, hist_a) * np.maximum(0.0, hist_b))))
    return max(0.0, min(1.0, bc))


def _normalize_hist(vec: np.ndarray) -> np.ndarray:
    arr = np.maximum(0.0, vec.astype(np.float32))
    total = float(arr.sum())
    if total > 0.0:
        arr /= total
    return arr


def _extract_crop_and_hsv(
    frame: np.ndarray,
    bbox: Sequence[float],
    inner_keep: float = 0.80,
    min_alliance_score: float = 0.035,
    dominance_ratio: float = 1.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str, float, float] | None:
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return None

    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        return None

    aspect_ratio = bw / max(bh, 1.0)

    if bw >= 8.0 and bh >= 8.0:
        keep = max(0.2, min(1.0, float(inner_keep)))
        margin = (1.0 - keep) / 2.0
        ix1 = x1 + bw * margin
        ix2 = x2 - bw * margin
        iy1 = y1 + bh * margin
        iy2 = y2 - bh * margin
    else:
        ix1, iy1, ix2, iy2 = x1, y1, x2, y2

    cx1 = max(0, min(fw, int(round(ix1))))
    cy1 = max(0, min(fh, int(round(iy1))))
    cx2 = max(0, min(fw, int(round(ix2))))
    cy2 = max(0, min(fh, int(round(iy2))))
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Alliance hint from vivid red/blue ratios inside crop
    vivid = (sat >= 85) & (val >= 55)
    red_mask = vivid & ((hue <= 12) | (hue >= 168))
    blue_mask = vivid & (hue >= 98) & (hue <= 132)
    total_px = float(hsv.shape[0] * hsv.shape[1])
    red_score = float(np.count_nonzero(red_mask)) / total_px
    blue_score = float(np.count_nonzero(blue_mask)) / total_px

    if red_score >= min_alliance_score and red_score > blue_score * dominance_ratio:
        alliance_hint = "red"
    elif blue_score >= min_alliance_score and blue_score > red_score * dominance_ratio:
        alliance_hint = "blue"
    else:
        alliance_hint = "unknown"

    global_hist = _compute_region_hsv_hist(hsv)

    # Split vertically into upper and lower bands (distinguishes top/bottom color layouts)
    ch = hsv.shape[0]
    if ch >= 2:
        mid = ch // 2
        upper_hist = _compute_region_hsv_hist(hsv[:mid, :])
        lower_hist = _compute_region_hsv_hist(hsv[mid:, :])
    else:
        upper_hist = global_hist.copy()
        lower_hist = global_hist.copy()

    return (
        crop,
        global_hist,
        upper_hist,
        lower_hist,
        float(aspect_ratio),
        alliance_hint,
        red_score,
        blue_score,
    )


def extract_robot_signatures_batch(
    frame: np.ndarray,
    bboxes: Sequence[Sequence[float]],
    inner_keep: float = 0.80,
    min_alliance_score: float = 0.035,
    dominance_ratio: float = 1.35,
    use_deep: bool = True,
) -> list[RobotSignature | None]:
    """Extract hybrid MobileNetV3-Small + HSV signatures in a single batched pass."""
    results: list[RobotSignature | None] = [None] * len(bboxes)
    if not bboxes:
        return results

    valid_indices: list[int] = []
    valid_crops: list[np.ndarray] = []
    valid_hsv: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, str, float, float]] = []

    for idx, bbox in enumerate(bboxes):
        extracted = _extract_crop_and_hsv(
            frame,
            bbox,
            inner_keep=inner_keep,
            min_alliance_score=min_alliance_score,
            dominance_ratio=dominance_ratio,
        )
        if extracted is None:
            continue
        crop, g_hist, u_hist, l_hist, ar, hint, r_score, b_score = extracted
        valid_indices.append(idx)
        valid_crops.append(crop)
        valid_hsv.append((g_hist, u_hist, l_hist, ar, hint, r_score, b_score))

    if not valid_indices:
        return results

    embeddings: list[np.ndarray | None] = [None] * len(valid_indices)
    backend = "hsv_spatial_v1"
    if use_deep:
        embedder = _get_embedder()
        if embedder is not None:
            try:
                embeddings = list(embedder.embed_batch(valid_crops))
                backend = f"hybrid_mobilenetv3_{embedder.device}"
            except Exception:
                embeddings = [None] * len(valid_indices)
                backend = "hsv_spatial_v1"

    for i, orig_idx in enumerate(valid_indices):
        g_hist, u_hist, l_hist, ar, hint, r_score, b_score = valid_hsv[i]
        results[orig_idx] = RobotSignature(
            global_hsv_hist=g_hist,
            upper_hsv_hist=u_hist,
            lower_hsv_hist=l_hist,
            aspect_ratio=ar,
            alliance_hint=hint,
            red_score=r_score,
            blue_score=b_score,
            backend=backend,
            embedding=embeddings[i],
        )

    return results


def extract_robot_signature(
    frame: np.ndarray,
    bbox: Sequence[float],
    inner_keep: float = 0.80,
    min_alliance_score: float = 0.035,
    dominance_ratio: float = 1.35,
    use_deep: bool = True,
) -> RobotSignature | None:
    """Extract a hybrid MobileNetV3-Small + HSV spatial signature from bbox."""
    return extract_robot_signatures_batch(
        frame,
        [bbox],
        inner_keep=inner_keep,
        min_alliance_score=min_alliance_score,
        dominance_ratio=dominance_ratio,
        use_deep=use_deep,
    )[0]


def compute_visual_similarity(
    sig_a: RobotSignature | None,
    sig_b: RobotSignature | None,
) -> float:
    """Compute hybrid visual similarity score in [0.0, 1.0].

    When both signatures contain compatible deep embeddings, combines:
    ``0.65 * deep_sim + 0.25 * hsv_spatial_sim + 0.10 * aspect_sim``
    with a chromatic contradiction guard so color-invariant CNN biases cannot
    confuse opposite alliances or black-vs-white robots. Otherwise falls back to
    ``0.85 * hsv_spatial_sim + 0.15 * aspect_sim``.
    """
    if sig_a is None or sig_b is None:
        return 0.0

    # Symmetric ratio similarity in [0, 1]
    ra = max(1e-6, float(sig_a.aspect_ratio))
    rb = max(1e-6, float(sig_b.aspect_ratio))
    aspect_sim = (min(ra, rb) / max(ra, rb)) ** 1.25

    global_sim = _bhattacharyya_similarity(sig_a.global_hsv_hist, sig_b.global_hsv_hist)
    upper_sim = _bhattacharyya_similarity(sig_a.upper_hsv_hist, sig_b.upper_hsv_hist)
    lower_sim = _bhattacharyya_similarity(sig_a.lower_hsv_hist, sig_b.lower_hsv_hist)
    hsv_spatial_sim = (0.40 * global_sim + 0.225 * upper_sim + 0.225 * lower_sim) / 0.85

    if (
        sig_a.embedding is not None
        and sig_b.embedding is not None
        and sig_a.embedding.shape == sig_b.embedding.shape
    ):
        ea = sig_a.embedding.astype(np.float32).ravel()
        eb = sig_b.embedding.astype(np.float32).ravel()
        na = float(np.linalg.norm(ea))
        nb = float(np.linalg.norm(eb))
        if na > 0.0 and nb > 0.0:
            cos = float(np.dot(ea, eb) / (na * nb))
            deep_sim = max(0.0, min(1.0, cos))

            if (
                sig_a.alliance_hint in ("red", "blue")
                and sig_b.alliance_hint in ("red", "blue")
                and sig_a.alliance_hint != sig_b.alliance_hint
            ):
                color_gate = 0.20
            elif hsv_spatial_sim < 0.25:
                color_gate = 0.25 + 0.75 * (hsv_spatial_sim / 0.25)
            else:
                color_gate = 1.0

            score = 0.65 * (deep_sim * color_gate) + 0.25 * hsv_spatial_sim + 0.10 * aspect_sim
            return max(0.0, min(1.0, float(score)))

    score = 0.85 * hsv_spatial_sim + 0.15 * aspect_sim
    return max(0.0, min(1.0, float(score)))


def blend_signatures(
    anchor_sig: RobotSignature,
    current_sig: RobotSignature,
    anchor_weight: float = 0.95,
) -> RobotSignature:
    """Blend immutable reference signature with current observation (default 95% / 5%)."""
    w_a = max(0.0, min(1.0, float(anchor_weight)))
    w_c = 1.0 - w_a

    global_h = _normalize_hist(w_a * anchor_sig.global_hsv_hist + w_c * current_sig.global_hsv_hist)
    upper_h = _normalize_hist(w_a * anchor_sig.upper_hsv_hist + w_c * current_sig.upper_hsv_hist)
    lower_h = _normalize_hist(w_a * anchor_sig.lower_hsv_hist + w_c * current_sig.lower_hsv_hist)
    aspect = w_a * anchor_sig.aspect_ratio + w_c * current_sig.aspect_ratio

    emb: np.ndarray | None = None
    if (
        anchor_sig.embedding is not None
        and current_sig.embedding is not None
        and anchor_sig.embedding.shape == current_sig.embedding.shape
    ):
        blended_e = w_a * anchor_sig.embedding + w_c * current_sig.embedding
        norm = float(np.linalg.norm(blended_e))
        if norm > 0.0:
            emb = (blended_e / norm).astype(np.float32)

    return RobotSignature(
        global_hsv_hist=global_h,
        upper_hsv_hist=upper_h,
        lower_hsv_hist=lower_h,
        aspect_ratio=float(aspect),
        alliance_hint=anchor_sig.alliance_hint,
        red_score=float(w_a * anchor_sig.red_score + w_c * current_sig.red_score),
        blue_score=float(w_a * anchor_sig.blue_score + w_c * current_sig.blue_score),
        backend=anchor_sig.backend,
        embedding=emb,
    )

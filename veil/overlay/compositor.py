"""Privacy effect compositing.

Pure numpy/OpenCV functions that take a captured desktop frame (BGR) and a
normalised mask field (0..1) and produce the overlay image: real blurred,
dimmed, colour-adapted or redacted pixels weighted by the mask.  The Qt
overlay only displays the result.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PROCESS_MAX_WIDTH = 640


@dataclass(frozen=True)
class EffectParams:
    effect: str = "gradient_blur"
    intensity: float = 0.7
    softness: float = 0.6


def _to_processing_size(frame: np.ndarray, max_width: int = PROCESS_MAX_WIDTH) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame, 1.0
    scale = max_width / float(w)
    small = np.ascontiguousarray(frame[:, :, :3])
    import cv2

    small = cv2.resize(small, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return small, scale


def _fast_blur(img: np.ndarray, radius_px: float) -> np.ndarray:
    """Approximate a large Gaussian blur cheaply via a downscale pyramid."""
    import cv2

    if radius_px < 0.8:
        return img
    h, w = img.shape[:2]
    factor = max(1.0, radius_px / 2.5)
    sw, sh = max(8, int(w / factor)), max(8, int(h / factor))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    k = 5 if min(sw, sh) > 16 else 3
    small = cv2.GaussianBlur(small, (k, k), sigmaX=0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _mask_at(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    import cv2

    m = np.asarray(mask, dtype=np.float32)
    if m.shape[:2] != (height, width):
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(m, 0.0, 1.0)


def _mean_color(img: np.ndarray, weights: np.ndarray) -> np.ndarray:
    import cv2

    wsum = float(weights.sum())
    if wsum <= 1e-5:
        return np.array([32.0, 32.0, 32.0], dtype=np.float32)
    # cv2.mean with a uint8 mask is ~2.5x faster than weighted numpy sums.
    mask8 = (np.clip(weights, 0.0, 1.0) * 255.0).astype(np.uint8)
    b, g, r, _ = cv2.mean(img, mask=mask8)
    return np.array([b, g, r], dtype=np.float32)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-5), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blend(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Per-pixel linear blend of two uint8 images, t in 0..1 (HxW or HxWx1).

    Uses OpenCV's vectorised blendLinear, which is an order of magnitude faster
    than numpy broadcasting at full screen size.
    """
    import cv2

    weight = np.asarray(t, dtype=np.float32)
    if weight.ndim == 3:
        weight = weight[..., 0]
    weight = np.clip(weight, 0.0, 1.0)
    return cv2.blendLinear(a, b, 1.0 - weight, weight)


def _effect_rgb(frame: np.ndarray, mask: np.ndarray, params: EffectParams) -> tuple[np.ndarray, np.ndarray]:
    """Return (BGR effect pixels, alpha 0..1) at processing resolution."""
    intensity = float(np.clip(params.intensity, 0.05, 1.0))
    effect = params.effect
    h, w = frame.shape[:2]
    m = _mask_at(mask, w, h)
    m8 = m
    f = frame

    if effect == "gradient_blur":
        radius = 4.0 + intensity * 44.0
        mild = _fast_blur(frame, radius * 0.45)
        strong = _fast_blur(frame, radius)
        blurred = _blend(mild, strong, m8)
        rgb = _blend(f, blurred, m8)
        # Bias alpha upward so the core really obscures, not just tints.
        alpha = np.clip(m * 1.25, 0.0, 1.0)

    elif effect == "gradient_dimming":
        keep = np.repeat((1.0 - (0.20 + 0.80 * intensity) * m)[..., None], 3, axis=2).astype(np.float32)
        dimmed = cv2.multiply(f, keep, dtype=cv2.CV_8U)
        # Slight desaturation in strongly dimmed areas reads as "obscured".
        gray3 = cv2.cvtColor(cv2.cvtColor(dimmed, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        rgb = _blend(dimmed, gray3, (0.5 * m).astype(np.float32))
        alpha = np.clip(m * 1.2, 0.0, 1.0)

    elif effect == "adaptive_masking":
        bg = _fast_blur(frame, 18 + 30 * intensity)
        color = _mean_color(bg, _smoothstep(0.15, 0.75, m))
        adapted = cv2.addWeighted(bg, 0.45, np.broadcast_to(color, f.shape).astype(np.uint8), 0.55, 0)
        mix = _smoothstep(0.05, 0.85, m) * (0.7 + 0.3 * intensity)
        rgb = _blend(f, adapted, mix)
        alpha = np.clip(_smoothstep(0.02, 0.8, m) * 1.25, 0.0, 1.0)

    elif effect == "combined":
        radius = 4.0 + intensity * 40.0
        blurred = _fast_blur(frame, radius)
        rgb = _blend(f, blurred, m8)
        dim = 1.0 - (0.15 + 0.55 * intensity) * m
        rgb = (rgb.astype(np.float32) * dim[..., None]).clip(0, 255).astype(np.uint8)
        alpha = np.clip(m * 1.25, 0.0, 1.0)

    elif effect == "secure_masking":
        bg = _fast_blur(frame, 24)
        color = _mean_color(bg, _smoothstep(0.1, 0.8, m)) * 0.35
        hard = _smoothstep(0.05, 0.45, m)
        solid = np.broadcast_to(color, f.shape).clip(0, 255).astype(np.uint8)
        rgb = _blend(f, solid, hard)
        alpha = np.clip(hard * 1.3, 0.0, 1.0)

    else:  # unknown effect: conservative dim blur
        blurred = _fast_blur(frame, 24)
        rgb = _blend(f, blurred, m8)
        alpha = np.clip(m * 1.2, 0.0, 1.0)

    return rgb, np.clip(alpha, 0.0, 1.0).astype(np.float32)


def compose(frame_bgr: np.ndarray, mask: np.ndarray, params: EffectParams) -> np.ndarray:
    """Compose the overlay image as premultiplied BGRA at processing resolution.

    ``frame_bgr`` is the captured desktop; ``mask`` is a float field of any
    resolution (typically the 96x54 privacy field).  Returns a
    (h, w, 4) uint8 array suitable for ``QImage.Format_ARGB32_Premultiplied``.
    """
    small, _ = _to_processing_size(frame_bgr)
    rgb, alpha = _effect_rgb(small, mask, params)
    # Premultiply in uint16 fixed point: (rgb * alpha255 + 127) // 255.
    a8 = (alpha * 255.0 + 0.5).astype(np.uint16)[..., None]
    premult = ((rgb.astype(np.uint16) * a8 + 127) // 255).astype(np.uint8)
    out = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    out[..., :3] = premult
    out[..., 3] = a8[..., 0].astype(np.uint8)
    return out

"""Spatial privacy engine: turns observer estimates into mask regions.

The mask is a normalised, low-resolution *intensity field* (float32, 0..1)
covering the screen.  The overlay renderer upscales it to full resolution and
uses it to weight blur, dimming or redaction per pixel.  All geometry here is
pure math and is covered by unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..util import clamp

# Field resolution: enough for smooth gradients, cheap to animate per frame.
FIELD_W = 96
FIELD_H = 54


@dataclass
class ObserverEstimate:
    """One observer's contribution to the privacy field (screen fractions)."""

    x: float                 # 0..1 horizontal focus on screen
    y: float                 # 0..1 vertical focus on screen
    confidence: float        # 0..1 how sure we are they look at the screen
    attention: float         # 0..1 how strongly they look at the screen
    distance_m: float = 1.0   # effective distance (metric and apparent, whichever is closer)
    spread: float = 0.35     # 0..1 uncertainty -> broader region
    proximity: float = 0.5   # 0..1 how close they are to the primary user
    side: str = "center"
    track_id: int = 0


@dataclass
class MaskSpec:
    observers: list[ObserverEstimate] = field(default_factory=list)
    shape: str = "radial"
    softness: float = 0.6
    min_coverage: float = 0.15
    max_coverage: float = 0.85
    strength: float = 1.0


def _coverage_radius(
    distance_m: float, spread: float, min_cov: float, max_cov: float, proximity: float = 0.5
) -> tuple[float, float]:
    """Half-width/height (fractions) of an observer's region.

    Distant or uncertain observers get a broad, conservative region; a nearby,
    well-tracked observer gets a slightly tighter but much stronger one.  The
    base is deliberately generous: an observer's attention region is large
    compared to a single eye fixation.
    """
    base = 0.30 + 0.08 * clamp(distance_m, 0.3, 3.0) + 0.36 * clamp(spread, 0.0, 1.0)
    base *= 1.0 - 0.15 * clamp(proximity, 0.0, 1.0)
    half_w = clamp(base, min_cov * 0.5, max_cov * 0.5)
    half_h = clamp(base * 0.88, min_cov * 0.5, max_cov * 0.5)
    return half_w, half_h


def _plateau(soft: float) -> float:
    """Radius (fraction of the region) that stays at full strength.

    Softer masks keep a smaller plateau and a longer feather.
    """
    return clamp(0.95 - 0.60 * clamp(soft, 0.0, 1.0), 0.20, 0.95)


def _radial(
    field_x: np.ndarray, field_y: np.ndarray, cx: float, cy: float, hw: float, hh: float, soft: float
) -> np.ndarray:
    dx = (field_x - cx) / max(hw, 1e-4)
    dy = (field_y - cy) / max(hh, 1e-4)
    r = np.sqrt(dx * dx + dy * dy)
    return 1.0 - _smoothstep(_plateau(soft), 1.0, r)


def _feathered_rect(
    field_x: np.ndarray, field_y: np.ndarray, cx: float, cy: float, hw: float, hh: float, soft: float
) -> np.ndarray:
    dx = np.abs(field_x - cx) / max(hw, 1e-4)
    dy = np.abs(field_y - cy) / max(hh, 1e-4)
    edge = np.maximum(dx, dy)
    return 1.0 - _smoothstep(_plateau(soft), 1.0, edge)


def _horizontal(
    field_x: np.ndarray, field_y: np.ndarray, cx: float, cy: float, hw: float, hh: float, soft: float
) -> np.ndarray:
    # Soft band around the observer's x, full height.
    dx = np.abs(field_x - cx) / max(hw, 1e-4)
    return 1.0 - _smoothstep(_plateau(soft), 1.0, dx)


def _vertical(
    field_x: np.ndarray, field_y: np.ndarray, cx: float, cy: float, hw: float, hh: float, soft: float
) -> np.ndarray:
    dy = np.abs(field_y - cy) / max(hh, 1e-4)
    return 1.0 - _smoothstep(_plateau(soft), 1.0, dy)


_SHAPES = {
    "radial": _radial,
    "feathered_rect": _feathered_rect,
    "horizontal": _horizontal,
    "vertical": _vertical,
}


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float):
    if edge1 <= edge0:
        return (np.asarray(x) > edge0).astype(np.float32)
    t = np.clip((np.asarray(x, dtype=np.float32) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def generate_field(spec: MaskSpec, width: int = FIELD_W, height: int = FIELD_H) -> np.ndarray:
    """Build the combined privacy intensity field for all observers.

    Multiple observers are combined with a soft union (max), which avoids the
    harsh seams that summing produces where regions overlap.
    """
    xs = (np.arange(width, dtype=np.float32) + 0.5) / width
    ys = (np.arange(height, dtype=np.float32) + 0.5) / height
    field_x, field_y = np.meshgrid(xs, ys)
    field = np.zeros((height, width), dtype=np.float32)

    for obs in spec.observers:
        conf = clamp(obs.confidence, 0.0, 1.0)
        attention = clamp(obs.attention, 0.0, 1.0)
        prox = clamp(obs.proximity, 0.0, 1.0)
        # Threat combines how strongly they look, how sure we are, and how
        # close they are to the user.  A nearby observer who glances at the
        # screen is far more dangerous than a distant one.
        weight = (
            clamp(0.55 + 0.45 * attention, 0.0, 1.0)
            * clamp(0.45 + 0.55 * prox, 0.0, 1.0)
            * clamp(0.55 + 0.45 * conf, 0.0, 1.0)
        )
        if weight < 0.02:
            continue
        hw, hh = _coverage_radius(
            obs.distance_m, obs.spread, spec.min_coverage, spec.max_coverage, prox
        )
        # Low confidence widens the region conservatively.
        widen = 1.0 + (1.0 - conf) * 0.6
        hw *= widen
        hh *= widen
        cx = clamp(obs.x, 0.0, 1.0)
        cy = clamp(obs.y, 0.0, 1.0)
        shape_fn = _SHAPES.get(spec.shape, _radial)
        layer = shape_fn(field_x, field_y, cx, cy, hw, hh, clamp(spec.softness, 0.0, 1.0))
        layer = layer * weight
        field = np.maximum(field, layer)

    field *= clamp(spec.strength, 0.0, 1.0)
    return np.clip(field, 0.0, 1.0).astype(np.float32)


def coverage_fraction(field: np.ndarray, threshold: float = 0.25) -> float:
    """Fraction of the screen with meaningful masking, used for UI and tests."""
    if field.size == 0:
        return 0.0
    return float(np.mean(field >= threshold))


def field_centroid(field: np.ndarray) -> tuple[float, float]:
    """Intensity-weighted centre (x, y) as fractions, or (0.5, 0.5) if empty."""
    total = float(field.sum())
    if total <= 1e-6:
        return 0.5, 0.5
    h, w = field.shape
    xs = (np.arange(w, dtype=np.float64) + 0.5) / w
    ys = (np.arange(h, dtype=np.float64) + 0.5) / h
    cx = float((field.sum(axis=0) * xs).sum() / total)
    cy = float((field.sum(axis=1) * ys).sum() / total)
    return cx, cy


def gradient_direction(field: np.ndarray) -> float:
    """Direction of the field's intensity gradient in degrees.

    Points from the least-masked toward the most-masked side; used to orient
    linear gradients and for diagnostics.
    """
    h, w = field.shape
    if w < 2 or h < 2:
        return 0.0
    gx = float(np.abs(np.diff(field, axis=1)).sum())
    gy = float(np.abs(np.diff(field, axis=0)).sum())
    # Weight gradient energy by where it is, relative to the centroid.
    cx, cy = field_centroid(field)
    if gx >= gy:
        return 0.0 if cx >= 0.5 else 180.0
    return 90.0 if cy >= 0.5 else 270.0


def uncertainty_from_observers(observers: list[ObserverEstimate]) -> float:
    """Aggregate estimation uncertainty (0 = precise, 1 = very uncertain)."""
    if not observers:
        return 1.0
    return float(np.mean([clamp(1.0 - o.confidence, 0.0, 1.0) for o in observers]))


def build_spec(
    observers: list[ObserverEstimate],
    shape: str,
    softness: float,
    min_coverage: float,
    max_coverage: float,
    strength: float,
) -> MaskSpec:
    return MaskSpec(
        observers=observers,
        shape=shape,
        softness=softness,
        min_coverage=min_coverage,
        max_coverage=max_coverage,
        strength=strength,
    )


def combine_projected_and_fallback(
    projected: list[ObserverEstimate],
    fallback: list[ObserverEstimate],
    confidence_threshold: float = 0.45,
) -> list[ObserverEstimate]:
    """Prefer projected gaze regions; use conservative direction masks when weak.

    A single observer may yield both a projected region (their gaze ray hit) and
    a fallback (side-based).  If projection confidence is below threshold we
    keep only the wider fallback so coverage errs on the safe side.
    """
    merged: list[ObserverEstimate] = []
    for p in projected:
        if p.confidence >= confidence_threshold:
            merged.append(p)
        else:
            merged.append(
                ObserverEstimate(
                    x=p.x, y=p.y, confidence=p.confidence, attention=p.attention,
                    distance_m=p.distance_m, spread=max(p.spread, 0.6),
                    proximity=p.proximity, side=p.side, track_id=p.track_id,
                )
            )
    known = {o.track_id for o in merged}
    for f in fallback:
        if f.track_id not in known:
            merged.append(f)
    return merged


def mask_rect(field: np.ndarray, threshold: float = 0.05) -> tuple[float, float, float, float] | None:
    """Bounding rectangle (x, y, w, h) of the non-trivial mask area, as fractions."""
    ys, xs = np.where(field >= threshold)
    if len(xs) == 0:
        return None
    h, w = field.shape
    x0, x1 = xs.min() / w, (xs.max() + 1) / w
    y0, y1 = ys.min() / h, (ys.max() + 1) / h
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)

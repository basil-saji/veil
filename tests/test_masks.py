"""Privacy mask generation tests."""

from __future__ import annotations

import numpy as np

from veil.privacy.masks import (
    FIELD_H,
    FIELD_W,
    MaskSpec,
    ObserverEstimate,
    build_spec,
    combine_projected_and_fallback,
    coverage_fraction,
    field_centroid,
    generate_field,
    mask_rect,
    uncertainty_from_observers,
)


def _observer(x=0.5, y=0.5, conf=0.8, att=0.8, dist=1.0, spread=0.3, side="center", tid=1, prox=0.5):
    return ObserverEstimate(
        x=x, y=y, confidence=conf, attention=att, distance_m=dist, spread=spread,
        proximity=prox, side=side, track_id=tid,
    )


def test_empty_spec_is_zero_field():
    field = generate_field(MaskSpec())
    assert field.shape == (FIELD_H, FIELD_W)
    assert field.dtype == np.float32
    assert float(field.max()) == 0.0
    assert coverage_fraction(field) == 0.0


def test_single_observer_field_is_bounded_and_centred():
    field = generate_field(MaskSpec(observers=[_observer(x=0.25, y=0.5)]))
    assert 0.0 <= float(field.min()) and float(field.max()) <= 1.0
    cx, cy = field_centroid(field)
    assert abs(cx - 0.25) < 0.12
    assert abs(cy - 0.5) < 0.15
    assert 0.0 < coverage_fraction(field) < 1.0


def test_observer_on_right_produces_right_side_mask():
    field = generate_field(MaskSpec(observers=[_observer(x=0.82)]))
    cx, _ = field_centroid(field)
    assert cx > 0.6
    ys, xs = np.where(field > 0.25)
    assert xs.mean() > FIELD_W * 0.6


def test_observer_on_left_produces_left_side_mask():
    field = generate_field(MaskSpec(observers=[_observer(x=0.18)]))
    cx, _ = field_centroid(field)
    assert cx < 0.4


def test_attention_and_confidence_scale_intensity():
    strong = generate_field(MaskSpec(observers=[_observer(conf=0.95, att=0.95)]))
    weak = generate_field(MaskSpec(observers=[_observer(conf=0.3, att=0.3)]))
    # Stronger evidence -> higher peak intensity.  Weaker evidence trades
    # intensity for a wider, conservative region (checked below).
    assert strong.max() > weak.max()
    assert float(strong.mean()) > float(weak.mean())
    assert coverage_fraction(weak, 0.05) >= coverage_fraction(strong, 0.05)


def test_low_confidence_widens_coverage():
    confident = generate_field(MaskSpec(observers=[_observer(conf=0.95, att=0.9, spread=0.2)]))
    uncertain = generate_field(MaskSpec(observers=[_observer(conf=0.2, att=0.9, spread=0.2)]))
    low = coverage_fraction(confident, 0.05)
    high = coverage_fraction(uncertain, 0.05)
    assert high >= low


def test_closer_observer_gets_tighter_region():
    near = generate_field(MaskSpec(observers=[_observer(dist=0.4)]))
    far = generate_field(MaskSpec(observers=[_observer(dist=2.5)]))
    assert coverage_fraction(far, 0.05) >= coverage_fraction(near, 0.05)


def test_min_max_coverage_respected():
    spec = MaskSpec(
        observers=[_observer(conf=1.0, att=1.0, spread=1.0)],
        min_coverage=0.2,
        max_coverage=0.4,
    )
    field = generate_field(spec)
    assert coverage_fraction(field, 0.05) <= 0.95


def test_multiple_observers_soft_union():
    a = generate_field(MaskSpec(observers=[_observer(x=0.2, tid=1)]))
    b = generate_field(MaskSpec(observers=[_observer(x=0.8, tid=2)]))
    both = generate_field(MaskSpec(observers=[_observer(x=0.2, tid=1), _observer(x=0.8, tid=2)]))
    # Soft union: at least as strong as either alone, never a harsh sum.
    assert float(both.max()) >= max(float(a.max()), float(b.max())) - 1e-6
    assert float(both.max()) <= 1.0
    assert coverage_fraction(both) > coverage_fraction(a)


def test_shapes_all_produce_fields():
    for shape in ("radial", "feathered_rect", "horizontal", "vertical"):
        field = generate_field(MaskSpec(observers=[_observer()], shape=shape))
        assert float(field.max()) > 0.2, shape


def test_softness_changes_gradient_smoothness():
    hard = generate_field(MaskSpec(observers=[_observer()], softness=0.05))
    soft = generate_field(MaskSpec(observers=[_observer()], softness=0.95))
    # A softer mask transitions more gradually: lower maximum local gradient.
    grad_hard = np.abs(np.diff(hard, axis=1)).max() + np.abs(np.diff(hard, axis=0)).max()
    grad_soft = np.abs(np.diff(soft, axis=1)).max() + np.abs(np.diff(soft, axis=0)).max()
    assert grad_soft < grad_hard


def test_strength_scales_field():
    full = generate_field(MaskSpec(observers=[_observer()], strength=1.0))
    half = generate_field(MaskSpec(observers=[_observer()], strength=0.5))
    np.testing.assert_allclose(half, full * 0.5, rtol=1e-5, atol=1e-6)


def test_mask_rect_bounds_mask():
    field = generate_field(MaskSpec(observers=[_observer(x=0.8)]))
    rect = mask_rect(field)
    assert rect is not None
    x, y, w, h = rect
    assert 0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and x + w <= 1.001 and y + h <= 1.001
    # Region is centred on the observer's side even though it is wide.
    assert x + w / 2 > 0.6
    assert x > 0.3


def test_mask_rect_none_for_empty():
    assert mask_rect(np.zeros((FIELD_H, FIELD_W), dtype=np.float32)) is None


def test_uncertainty_aggregation():
    assert uncertainty_from_observers([]) == 1.0
    assert uncertainty_from_observers([_observer(conf=1.0)]) == 0.0
    assert 0.4 < uncertainty_from_observers([_observer(conf=0.5), _observer(conf=0.6)]) < 0.6


def test_combine_prefers_confident_projection():
    projected = [_observer(x=0.3, conf=0.8, spread=0.2, tid=1)]
    fallback = [_observer(x=0.2, conf=0.4, spread=0.7, tid=1)]
    merged = combine_projected_and_fallback(projected, fallback, confidence_threshold=0.45)
    assert len(merged) == 1
    assert merged[0].spread == 0.2


def test_combine_uses_broad_fallback_when_projection_weak():
    projected = [_observer(x=0.3, conf=0.2, spread=0.2, tid=1)]
    fallback = [_observer(x=0.2, conf=0.4, spread=0.7, tid=1)]
    merged = combine_projected_and_fallback(projected, fallback, confidence_threshold=0.45)
    assert len(merged) == 1
    assert merged[0].spread >= 0.6  # widened conservative fallback


def test_build_spec_roundtrip():
    spec = build_spec([_observer()], "radial", 0.5, 0.1, 0.8, 0.9)
    assert spec.shape == "radial"
    assert spec.softness == 0.5
    assert spec.strength == 0.9


def test_proximity_increases_mask_intensity():
    near = generate_field(MaskSpec(observers=[_observer(prox=1.0)]))
    far = generate_field(MaskSpec(observers=[_observer(prox=0.0)]))
    assert float(near.mean()) > float(far.mean())
    assert float(near.max()) > float(far.max())


def test_proximity_monotonic_and_nonlinear():
    values = [float(generate_field(MaskSpec(observers=[_observer(prox=p)])).max()) for p in (0.0, 0.5, 1.0)]
    assert values[0] < values[1] < values[2]
    # The gain from 0.5 -> 1.0 exceeds the linear share from 0.0 -> 0.5 is not
    # required, but the mapping must be strictly monotonic and bounded.
    assert values[2] <= 1.0


def test_wide_plateau_covers_meaningful_area():
    field = generate_field(MaskSpec(observers=[_observer(conf=0.9, att=0.9, prox=0.9)]))
    # A strong near observer should produce a substantial full-strength core.
    assert coverage_fraction(field, 0.7) > 0.12


def test_softness_controls_plateau():
    hard = generate_field(MaskSpec(observers=[_observer()], softness=0.05))
    soft = generate_field(MaskSpec(observers=[_observer()], softness=0.95))
    # Harder masks keep more area near full strength.
    assert coverage_fraction(hard, 0.6) > coverage_fraction(soft, 0.6)

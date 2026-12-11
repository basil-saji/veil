"""Compositor and settings tests."""

from __future__ import annotations


import numpy as np

from veil.config import EFFECTS, Settings
from veil.overlay.compositor import EffectParams, compose
from veil.privacy.masks import MaskSpec, ObserverEstimate, generate_field


def _frame(w=320, h=180) -> np.ndarray:
    rng = np.random.default_rng(7)
    frame = rng.integers(40, 200, size=(h, w, 3), dtype=np.uint8)
    # Add a bright block so adaptation has something to sample.
    frame[60:120, 100:220] = (230, 230, 230)
    return frame


def _mask(shape=(54, 96), x=0.5):
    return generate_field(MaskSpec(observers=[ObserverEstimate(x=x, y=0.5, confidence=0.9, attention=0.9)]))


def test_compose_shape_and_dtype():
    out = compose(_frame(), _mask(), EffectParams())
    assert out.shape == (180, 320, 4)
    assert out.dtype == np.uint8


def test_compose_premultiplied_alpha():
    out = compose(_frame(), _mask(), EffectParams(effect="gradient_blur", intensity=0.8))
    alpha = out[..., 3].astype(np.int32)
    rgb = out[..., :3].astype(np.int32)
    assert (rgb <= alpha[..., None] + 1).all()


def test_zero_mask_is_transparent():
    out = compose(_frame(), np.zeros((54, 96), dtype=np.float32), EffectParams())
    assert out[..., 3].max() == 0


def test_full_mask_is_opaque_for_secure_masking():
    out = compose(_frame(), np.ones((54, 96), dtype=np.float32), EffectParams(effect="secure_masking", intensity=1.0))
    assert out[..., 3].min() > 200


def test_blur_actually_changes_pixels():
    frame = _frame()
    out = compose(frame, _mask(), EffectParams(effect="gradient_blur", intensity=1.0))
    # Where alpha is high, RGB should differ from the raw frame.
    h, w = frame.shape[:2]
    alpha = out[..., 3].astype(np.float32) / 255.0
    where = alpha > 0.5
    assert where.any()
    rgb = out[..., :3].astype(np.float32)
    unpremult = np.where(alpha[..., None] > 1e-3, rgb / np.maximum(alpha[..., None], 1e-3), 0)
    diff = np.abs(unpremult - frame.astype(np.float32))[where].mean()
    assert diff > 1.0


def test_all_effects_produce_valid_output():
    for effect in EFFECTS:
        out = compose(_frame(), _mask(), EffectParams(effect=effect, intensity=0.7))
        assert out.shape == (180, 320, 4), effect
        assert out[..., 3].max() > 0, effect


def test_dimming_darkens():
    frame = _frame()
    out = compose(frame, _mask(), EffectParams(effect="gradient_dimming", intensity=1.0))
    alpha = out[..., 3].astype(np.float32) / 255.0
    where = alpha > 0.5
    rgb = out[..., :3].astype(np.float32)
    unpremult = np.where(alpha[..., None] > 1e-3, rgb / np.maximum(alpha[..., None], 1e-3), 0)
    assert unpremult[where].mean() < frame.astype(np.float32)[where].mean()


def test_adaptive_masking_samples_background():
    frame = _frame()
    out = compose(frame, _mask(), EffectParams(effect="adaptive_masking", intensity=0.8))
    assert out[..., 3].max() > 100


def test_settings_roundtrip(tmp_path):
    s = Settings(effect="combined", blur_intensity=0.42, calibrated=True, primary_embedding=[0.1, 0.2])
    path = tmp_path / "settings.json"
    s.save(path)
    loaded = Settings.load(path)
    assert loaded.effect == "combined"
    assert loaded.blur_intensity == 0.42
    assert loaded.calibrated
    assert loaded.primary_embedding == [0.1, 0.2]


def test_settings_clamped():
    s = Settings(blur_intensity=5.0, min_coverage=0.9, max_coverage=0.1, effect="nope", mask_shape="bad")
    c = s.clamped()
    assert c.blur_intensity == 1.0
    assert c.max_coverage >= c.min_coverage
    assert c.effect in EFFECTS
    assert c.mask_shape in ("radial", "feathered_rect", "horizontal", "vertical")


def test_settings_unknown_keys_ignored():
    s = Settings.from_dict({"effect": "combined", "unknown_key": 42})
    assert s.effect == "combined"


def test_settings_missing_file_defaults(tmp_path):
    s = Settings.load(tmp_path / "missing.json")
    assert s.effect == "gradient_blur"


def test_settings_corrupt_file_defaults(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    s = Settings.load(path)
    assert s.enabled is True

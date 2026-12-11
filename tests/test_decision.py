"""Decision engine tests: hysteresis, delays and manual override."""

from __future__ import annotations

from veil.decision import DecisionConfig, DecisionEngine, ProtectionState
from veil.privacy.masks import ObserverEstimate


def _obs(att=0.9, conf=0.9, dist=1.0):
    return ObserverEstimate(x=0.8, y=0.5, confidence=conf, attention=att, distance_m=dist, spread=0.3, side="right", track_id=1)


def _run(engine: DecisionEngine, observers, seconds: float, step: float = 0.05, start: float = 0.0) -> list:
    out = []
    t = start
    for _ in range(int(seconds / step)):
        t += step
        out.append(engine.update(observers, t))
    return out


def test_activation_delay_required():
    engine = DecisionEngine(DecisionConfig(activation_delay_s=0.5, deactivation_delay_s=1.0))
    early = _run(engine, [_obs()], 0.3)
    assert all(not d.protect for d in early)
    assert engine.state is ProtectionState.PENDING
    later = _run(engine, [_obs()], 0.5, start=0.3)
    assert later[-1].protect
    assert engine.state is ProtectionState.ACTIVE


def test_no_observer_no_protection():
    engine = DecisionEngine()
    results = _run(engine, [], 2.0)
    assert all(not d.protect for d in results)
    assert engine.state is ProtectionState.IDLE


def test_deactivation_delay_holds_protection():
    engine = DecisionEngine(DecisionConfig(activation_delay_s=0.0, deactivation_delay_s=1.0))
    _run(engine, [_obs()], 0.2)
    assert engine.state is ProtectionState.ACTIVE
    fading = _run(engine, [], 0.7, start=0.2)
    assert all(d.protect for d in fading)
    assert engine.state is ProtectionState.FADING
    gone = _run(engine, [], 0.5, start=0.9)
    assert not gone[-1].protect
    assert engine.state is ProtectionState.IDLE


def test_observer_looking_away_removes_protection():
    engine = DecisionEngine(DecisionConfig(activation_delay_s=0.0, deactivation_delay_s=0.5))
    _run(engine, [_obs()], 0.2)
    assert engine.state is ProtectionState.ACTIVE
    _run(engine, [_obs(att=0.05)], 1.0, start=0.2)
    assert engine.state is ProtectionState.IDLE


def test_manual_override_forces_active():
    engine = DecisionEngine(DecisionConfig(manual=True))
    d = engine.update([], 0.05)
    assert d.protect
    assert d.reason == "manual"
    assert engine.state is ProtectionState.ACTIVE


def test_disabled_never_protects():
    engine = DecisionEngine(DecisionConfig(enabled=False))
    results = _run(engine, [_obs()], 2.0)
    assert all(not d.protect for d in results)


def test_far_observer_ignored():
    engine = DecisionEngine(DecisionConfig(max_observer_distance_m=1.0, activation_delay_s=0.0))
    results = _run(engine, [_obs(dist=3.0)], 1.0)
    assert all(not d.protect for d in results)


def test_low_confidence_flagged():
    engine = DecisionEngine(DecisionConfig(low_confidence_threshold=0.5))
    d = engine.update([_obs(conf=0.2)], 0.05)
    assert d.low_confidence


def test_hysteresis_no_flicker_on_brief_dropout():
    engine = DecisionEngine(DecisionConfig(activation_delay_s=0.0, deactivation_delay_s=1.0))
    _run(engine, [_obs()], 0.2)
    # Brief 0.2 s dropout should not deactivate.
    _run(engine, [], 0.2, start=0.2)
    resumed = _run(engine, [_obs()], 0.2, start=0.4)
    assert resumed[-1].protect
    assert engine.state is ProtectionState.ACTIVE


def test_threat_smoothed_not_instantaneous():
    engine = DecisionEngine()
    d1 = engine.update([_obs(att=1.0)], 0.05)
    d2 = engine.update([_obs(att=1.0)], 0.10)
    assert d1.threat == pytest.approx(1.0 * (0.65 + 0.35 * 0.9))
    assert d1.smoothed_threat < d1.threat  # EMA ramps up from zero
    assert d2.smoothed_threat > d1.smoothed_threat


import pytest
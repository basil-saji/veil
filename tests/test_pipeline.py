"""Pipeline and tracker tests with synthetic snapshots."""

from __future__ import annotations

import pytest

from veil.config import Settings
from veil.decision import ProtectionState
from veil.pipeline import PrivacyPipeline, observer_attention, track_to_estimate
from veil.privacy.masks import coverage_fraction
from veil.vision.tracker import FaceTracker
from veil.vision.webcam import TrackInfo, VisionSnapshot


def _track(tid=2, primary=False, looking=0.9, gaze_conf=0.8, dist=1.0, yaw=0.0,
           sx=None, sy=None, sc=0.0, bx=440.0) -> TrackInfo:
    return TrackInfo(
        id=tid, bbox=(bx, 100.0, 120.0, 140.0), is_primary=primary,
        distance_m=dist, yaw=yaw, pitch=0.0, looking=looking, gaze_conf=gaze_conf,
        screen_x=sx, screen_y=sy, screen_conf=sc, points_px=None,
    )


def _snapshot(faces, camera_open=True) -> VisionSnapshot:
    return VisionSnapshot(timestamp=0.0, faces=faces, primary_present=any(f.is_primary for f in faces),
                          calibrated=True, status="tracking", detail="", camera_open=camera_open)


def _pipeline(**overrides) -> PrivacyPipeline:
    s = Settings(activation_delay_s=0.0, deactivation_delay_s=0.5, **overrides)
    return PrivacyPipeline(s)


def test_single_user_only_no_mask():
    p = _pipeline()
    out = p.process(_snapshot([_track(primary=True)]), 0.1)
    assert not out.protect
    assert out.mask.max() == 0.0


def test_observer_looking_right_side_protects():
    p = _pipeline()
    out = p.process(_snapshot([_track(primary=True), _track(sx=0.85, sy=0.5, sc=0.8, bx=500.0)]), 0.1)
    assert out.protect
    assert out.mask.max() > 0.1
    # Right-side observer -> mass on the right of the field.
    h, w = out.mask.shape
    assert out.mask[:, w // 2:].sum() > out.mask[:, : w // 2].sum()


def test_observer_on_image_left_maps_to_screen_right():
    # Raw webcam images are mirror-reversed relative to the user's viewpoint:
    # an observer on the image left stands at the user's right.
    p = _pipeline()
    out = p.process(_snapshot([_track(primary=True), _track(sx=None, bx=100.0)]), 0.1)
    assert out.protect
    h, w = out.mask.shape
    assert out.mask[:, w // 2:].sum() > out.mask[:, : w // 2].sum()


def test_observer_on_image_right_maps_to_screen_left():
    p = _pipeline()
    out = p.process(_snapshot([_track(primary=True), _track(sx=None, bx=520.0)]), 0.1)
    assert out.protect
    h, w = out.mask.shape
    assert out.mask[:, : w // 2].sum() > out.mask[:, w // 2:].sum()


def test_observer_looking_away_fades():
    p = _pipeline()
    p.process(_snapshot([_track(primary=True), _track(looking=0.95)]), 0.1)
    assert p.engine.state is ProtectionState.ACTIVE
    for i in range(1, 30):
        out = p.process(_snapshot([_track(primary=True), _track(looking=0.02)]), 0.1 + i * 0.05)
    assert not out.protect


def test_brief_observer_dropout_keeps_existing_mask_while_fading():
    p = _pipeline()
    detected = _snapshot([_track(primary=True), _track(sx=0.85, sy=0.5, sc=0.8, bx=500.0)])
    active = p.process(detected, 0.1)
    fading = p.process(_snapshot([_track(primary=True)]), 0.15)

    assert active.protect and fading.protect
    assert fading.status == "fading"
    assert fading.mask.max() > 0.1
    assert fading.mask.sum() == pytest.approx(active.mask.sum(), rel=0.15)


def test_multiple_observers_combine():
    p = _pipeline()
    one = _pipeline()
    out_one = one.process(_snapshot([_track(tid=2, sx=0.2, bx=100.0)]), 0.1)
    out_both = p.process(_snapshot([_track(tid=2, sx=0.2, bx=100.0), _track(tid=3, sx=0.8, bx=520.0)]), 0.1)
    assert out_both.protect
    assert coverage_fraction(out_both.mask, 0.05) >= coverage_fraction(out_one.mask, 0.05)


def test_observer_approaching_increases_strength_or_coverage():
    p = _pipeline()
    near = p.process(_snapshot([_track(dist=0.5, sx=0.8, sc=0.6)]), 0.1)
    q = _pipeline()
    far = q.process(_snapshot([_track(dist=1.1, sx=0.8, sc=0.6)]), 0.1)
    assert near.protect and far.protect
    assert coverage_fraction(far.mask, 0.05) >= coverage_fraction(near.mask, 0.05)


def test_low_confidence_uses_broad_fallback():
    p = _pipeline()
    out = p.process(_snapshot([_track(gaze_conf=0.05, looking=0.6, sc=0.0)]), 0.1)
    # Fallback region is wide (spread 0.65) and flagged low-confidence.
    assert out.protect
    assert out.observers and out.observers[0].spread >= 0.6


def test_webcam_unavailable_reported_not_protected():
    p = _pipeline()
    out = p.process(_snapshot([], camera_open=False), 0.1)
    assert not out.protect
    assert out.status == "unavailable"


def test_manual_mode_protects_without_faces():
    p = _pipeline(manual_protection=True)
    out = p.process(_snapshot([]), 0.1)
    assert out.protect
    # Manual mode with no camera evidence shows a centred demonstration region.
    assert out.mask.max() > 0.0
    assert len(out.observers) == 1
    assert out.observers[0].side == "center"


def test_uncalibrated_does_not_treat_user_as_observer():
    p = _pipeline()
    snap = _snapshot([_track()])  # a face, but no primary identity known
    snap.calibrated = False
    out = p.process(snap, 0.1)
    assert not out.protect
    assert out.mask.max() == 0.0
    assert out.status == "uncalibrated"


def test_emergency_pause_disables():
    p = _pipeline(emergency_paused=True)
    out = p.process(_snapshot([_track()]), 0.1)
    assert not out.protect
    assert out.status == "paused"


def test_attention_scales_with_sensitivity():
    low = Settings(gaze_sensitivity=0.0)
    high = Settings(gaze_sensitivity=1.0)
    t = _track(looking=0.5, gaze_conf=0.5)
    assert observer_attention(t, high) >= observer_attention(t, low)


def test_attention_drops_for_turned_head():
    straight = Settings()
    t_straight = _track(looking=0.9, yaw=0.0)
    t_turned = _track(looking=0.9, yaw=80.0)
    assert observer_attention(t_turned, straight) < observer_attention(t_straight, straight)


def test_estimate_side_mirrors_camera(monkeypatch):
    s = Settings(mirror_camera=True)
    # Face on the right of the camera image -> user's left on screen.
    est = track_to_estimate(_track(bx=520.0), s, 640, 480)
    assert est.side == "left"
    s2 = Settings(mirror_camera=False)
    est2 = track_to_estimate(_track(bx=520.0), s2, 640, 480)
    assert est2.side == "right"


def test_tracker_keeps_identity_across_frames():
    tracker = FaceTracker()
    from tests.conftest import synthetic_landmarks
    from veil.vision.tracker import FaceAnalyzer

    analyzer = FaceAnalyzer(640, 480)
    lms = synthetic_landmarks()
    obs = analyzer.analyze(lms, 0.0, 640, 480)
    tracker.update([obs], 0.0)
    tracker.update([analyzer.analyze(synthetic_landmarks(offset_x=0.01), 0.1, 640, 480)], 0.1)
    tracker.update([analyzer.analyze(synthetic_landmarks(offset_x=0.02), 0.2, 640, 480)], 0.2)
    assert len(tracker.tracks) == 1
    track = next(iter(tracker.tracks.values()))
    assert track.hits >= 3


def test_tracker_separates_two_faces():
    tracker = FaceTracker()
    from tests.conftest import synthetic_landmarks
    from veil.vision.tracker import FaceAnalyzer

    analyzer = FaceAnalyzer(640, 480)
    a = analyzer.analyze(synthetic_landmarks(offset_x=-0.25), 0.0, 640, 480)
    b = analyzer.analyze(synthetic_landmarks(offset_x=0.25), 0.0, 640, 480)
    tracker.update([a, b], 0.0)
    tracker.update([analyzer.analyze(synthetic_landmarks(offset_x=-0.25), 0.1, 640, 480),
                    analyzer.analyze(synthetic_landmarks(offset_x=0.25), 0.1, 640, 480)], 0.1)
    assert len(tracker.tracks) == 2


def test_tracker_prunes_lost_tracks():
    tracker = FaceTracker(max_misses=2)
    from tests.conftest import synthetic_landmarks
    from veil.vision.tracker import FaceAnalyzer

    analyzer = FaceAnalyzer(640, 480)
    tracker.update([analyzer.analyze(synthetic_landmarks(), 0.0, 640, 480)], 0.0)
    assert len(tracker.tracks) == 1
    for i in range(5):
        tracker.update([], 0.1 + i * 0.1)
    assert len(tracker.tracks) == 0


def test_calibration_sets_primary():
    tracker = FaceTracker()
    from tests.conftest import synthetic_landmarks
    from veil.vision.tracker import FaceAnalyzer

    analyzer = FaceAnalyzer(640, 480)
    for i in range(4):
        tracker.update([analyzer.analyze(synthetic_landmarks(), i * 0.1, 640, 480)], i * 0.1)
    track = tracker.calibrate()
    assert track is not None
    assert tracker.primary_id == track.id
    assert tracker.primary_embedding is not None

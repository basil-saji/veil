"""End-to-end pipeline: vision snapshot -> observers -> decision -> mask field.

Pure coordination, no Qt or camera access, so it can be unit tested with
synthetic snapshots.  The overlay controller consumes the produced
:class:`PipelineOutput` each animation tick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import Settings
from .decision import Decision, DecisionConfig, DecisionEngine, ProtectionState
from .privacy.masks import (
    MaskSpec,
    ObserverEstimate,
    build_spec,
    combine_projected_and_fallback,
    generate_field,
    uncertainty_from_observers,
)
from .util import clamp
from .vision.geometry import apparent_scale_distance, observer_proximity
from .vision.webcam import TrackInfo, VisionSnapshot


@dataclass
class PipelineOutput:
    decision: Decision
    mask: np.ndarray
    spec: MaskSpec | None
    observers: list[ObserverEstimate] = field(default_factory=list)
    target_strength: float = 0.0
    status: str = "monitoring"
    detail: str = ""
    low_confidence: bool = False

    @property
    def protect(self) -> bool:
        return self.decision.protect


def observer_attention(track: TrackInfo, settings: Settings) -> float:
    """Blend head/gaze 'looking' score with confidence, weighted by sensitivity."""
    gaze_sens = clamp(settings.gaze_sensitivity, 0.0, 1.0)
    head_sens = clamp(settings.head_pose_sensitivity, 0.0, 1.0)
    # More sensitivity -> accept weaker evidence.
    looking = clamp(track.looking / max(0.25, 0.6 + 0.4 * (1.0 - gaze_sens)), 0.0, 1.0)
    # Head pose tolerance: a very turned head reduces attention.
    yaw_limit = 25.0 + 35.0 * head_sens
    pitch_limit = 22.0 + 30.0 * head_sens
    yaw_factor = 1.0 - clamp((abs(track.yaw) - yaw_limit * 0.5) / yaw_limit, 0.0, 1.0)
    pitch_factor = 1.0 - clamp((abs(track.pitch) - pitch_limit * 0.5) / pitch_limit, 0.0, 1.0)
    conf_factor = 0.85 + 0.15 * clamp(track.gaze_conf, 0.0, 1.0)
    return clamp(looking * yaw_factor * pitch_factor * conf_factor, 0.0, 1.0)


def track_to_estimate(
    track: TrackInfo,
    settings: Settings,
    screen_w_px: int,
    screen_h_px: int,
    reference_distance_m: float = 0.55,
    reference_width_px: float = 0.0,
) -> ObserverEstimate:
    """Convert a tracked observer to a screen-space estimate.

    Uses the projected gaze intersection when it exists and is confident;
    otherwise falls back to the observer's side of the camera view mapped to
    the screen, which is conservative but direction-correct.

    ``reference_distance_m`` / ``reference_width_px`` describe the primary
    user's face when visible.  They let us estimate proximity from apparent
    face size as well as metric depth.
    """
    attention = observer_attention(track, settings)
    face_width_px = float(track.bbox[2])
    proximity = observer_proximity(
        track.distance_m, reference_distance_m, face_width_px, reference_width_px
    )
    apparent = apparent_scale_distance(face_width_px, reference_width_px, reference_distance_m)
    effective_distance = min(track.distance_m, apparent) if math.isfinite(apparent) else track.distance_m

    # Camera image is mirrored by default: a face on the right of the image is
    # actually on the user's left. Mirror back so screen x matches the observer.
    cx_frac = (track.bbox[0] + track.bbox[2] / 2.0) / max(screen_w_px, 1)
    if settings.mirror_camera:
        cx_frac = 1.0 - cx_frac
    cx_frac = clamp(cx_frac, 0.0, 1.0)
    side = "left" if cx_frac < 0.4 else "right" if cx_frac > 0.6 else "center"

    if track.screen_x is not None and track.screen_conf > 0.3:
        x, y = float(track.screen_x), float(track.screen_y or 0.5)
        conf = clamp(track.screen_conf, 0.0, 1.0)
        spread = clamp(0.45 - 0.3 * conf, 0.12, 0.5)
    else:
        # Conservative direction fallback: near-side third of the screen,
        # vertically centred, wide region.
        x = 0.18 if side == "left" else 0.82 if side == "right" else 0.5
        y = 0.5
        conf = clamp(0.25 + 0.3 * track.gaze_conf, 0.0, 0.6)
        spread = 0.62

    return ObserverEstimate(
        x=clamp(x, 0.0, 1.0),
        y=clamp(y, 0.0, 1.0),
        confidence=conf,
        attention=attention,
        distance_m=float(effective_distance),
        spread=spread,
        proximity=proximity,
        side=side,
        track_id=track.id,
    )


class PrivacyPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine = DecisionEngine(self._decision_config(settings))
        self.screen_w_px = 1920
        self.screen_h_px = 1080
        self._last_observers: list[ObserverEstimate] = []
        self._low_conf_hold = 0.0

    def configure_screen(self, width_px: int, height_px: int) -> None:
        self.screen_w_px, self.screen_h_px = max(1, width_px), max(1, height_px)

    def update_settings(self, settings: Settings) -> None:
        self.settings = settings
        self.engine.config = self._decision_config(settings)

    @staticmethod
    def _decision_config(s: Settings) -> DecisionConfig:
        return DecisionConfig(
            activation_delay_s=s.activation_delay_s,
            deactivation_delay_s=s.deactivation_delay_s,
            low_confidence_threshold=s.low_confidence_threshold,
            max_observer_distance_m=s.observer_distance_threshold_m,
            manual=s.manual_protection,
            enabled=s.enabled and not s.emergency_paused,
        )

    def process(self, snapshot: VisionSnapshot, now: float) -> PipelineOutput:
        s = self.settings
        primary = next((t for t in snapshot.faces if t.is_primary), None)
        reference_distance = primary.distance_m if primary is not None and primary.distance_m > 0.1 else 0.55
        reference_width = float(primary.bbox[2]) if primary is not None else 0.0
        observers: list[ObserverEstimate] = []
        for track in snapshot.faces:
            if track.is_primary:
                continue
            est = track_to_estimate(
                track, s, s.capture_width, s.capture_height, reference_distance, reference_width
            )
            # Ignore clearly distant faces *unless* they look large next to the
            # user (apparent-size proximity) - distance alone is not reliable.
            if est.distance_m > s.observer_distance_threshold_m * 1.5 and est.proximity < 0.3:
                continue
            observers.append(est)

        # Without calibration every face is indistinguishable from the user,
        # so automatic protection would fire on the user themselves. Stay
        # idle and ask for calibration instead of guessing.
        uncalibrated = not snapshot.calibrated and not s.manual_protection
        if uncalibrated:
            observers = []

        projected = [o for o in observers if o.spread < 0.5]
        fallback = [
            ObserverEstimate(
                x=o.x, y=0.5, confidence=o.confidence, attention=o.attention,
                distance_m=o.distance_m, spread=0.65, proximity=o.proximity,
                side=o.side, track_id=o.track_id,
            )
            for o in observers
        ]
        merged = combine_projected_and_fallback(projected, fallback, confidence_threshold=0.45)
        if s.manual_protection and not merged:
            # Manual protection with no camera evidence: show a centred,
            # honestly-labelled demonstration region rather than pretending
            # an observer was detected.
            merged = [
                ObserverEstimate(
                    x=0.5, y=0.55, confidence=0.5, attention=1.0,
                    distance_m=1.0, spread=0.45, proximity=0.5, side="center", track_id=0,
                )
            ]

        decision = self.engine.update(merged, now)
        low_conf = decision.low_confidence or (
            bool(merged) and uncertainty_from_observers(merged) > 1.0 - s.low_confidence_threshold
        )

        # Once protection is active, keep masking with the most recent observer
        # estimates while the deactivation delay runs, so the region fades out
        # in place rather than collapsing to an empty field.
        if merged:
            self._last_observers = merged
        active_observers = merged if merged else self._last_observers

        if decision.protect and active_observers:
            spec = build_spec(
                active_observers,
                shape=s.mask_shape,
                softness=s.gradient_softness,
                min_coverage=s.min_coverage,
                max_coverage=s.max_coverage,
                strength=1.0,
            )
            mask = generate_field(spec)
        else:
            spec = None
            mask = np.zeros((54, 96), dtype=np.float32)

        status = snapshot.status
        detail = snapshot.detail
        if decision.protect and merged and low_conf:
            status, detail = "protected_broad", "Protected with low spatial confidence - broad coverage"
        elif decision.protect and merged:
            status, detail = "protected", f"Protecting from {len(merged)} observer(s)"
        if not snapshot.camera_open:
            status, detail = "unavailable", snapshot.detail or "Webcam unavailable"
        elif uncalibrated:
            status, detail = "uncalibrated", "Calibrate to identify the primary user"
        elif s.emergency_paused:
            status, detail = "paused", "Emergency pause active"
        elif not s.enabled:
            status, detail = "disabled", "Protection disabled"
        elif decision.state is ProtectionState.PENDING and merged:
            status, detail = "pending", "Observer detected - verifying"
        elif decision.state is ProtectionState.FADING:
            status, detail = "fading", "Observer leaving - releasing"

        strength = 1.0 if decision.protect else 0.0
        return PipelineOutput(
            decision=decision,
            mask=mask,
            spec=spec,
            observers=merged,
            target_strength=strength,
            status=status,
            detail=detail,
            low_confidence=low_conf,
        )

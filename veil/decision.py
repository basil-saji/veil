"""Decision logic: observers + confidence + delays -> whether to protect.

Separated from both vision and rendering so the policy can be unit tested and
tuned independently.  Uses hysteresis (activation/deactivation delays) and
per-observer smoothing to avoid flicker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .privacy.masks import ObserverEstimate
from .util import clamp, ema


class ProtectionState(str, Enum):
    IDLE = "idle"            # no protection needed
    PENDING = "pending"      # threat detected, waiting for activation delay
    ACTIVE = "active"        # overlay visible
    FADING = "fading"        # threat gone, waiting for deactivation delay


@dataclass
class DecisionConfig:
    activation_delay_s: float = 0.1
    deactivation_delay_s: float = 1.5
    low_confidence_threshold: float = 0.35
    min_attention: float = 0.35
    max_observer_distance_m: float = 1.2
    manual: bool = False
    enabled: bool = True


@dataclass
class Decision:
    state: ProtectionState
    protect: bool
    reason: str
    observers: list[ObserverEstimate] = field(default_factory=list)
    threat: float = 0.0
    smoothed_threat: float = 0.0
    low_confidence: bool = False


class DecisionEngine:
    """Stateful hysteresis around a continuous threat estimate."""

    def __init__(self, config: DecisionConfig | None = None) -> None:
        self.config = config or DecisionConfig()
        self.state = ProtectionState.IDLE
        self._since = 0.0       # time spent in the pending/fading phase
        self._threat = 0.0      # smoothed threat
        self._last_t = 0.0

    def reset(self) -> None:
        self.state = ProtectionState.IDLE
        self._since = 0.0
        self._threat = 0.0

    def update(self, observers: list[ObserverEstimate], now: float) -> Decision:
        dt = clamp(now - self._last_t, 0.0, 0.5) if self._last_t else 0.0
        self._last_t = now
        cfg = self.config

        relevant = [o for o in observers if o.distance_m <= cfg.max_observer_distance_m]
        raw_threat = 0.0
        if relevant:
            raw_threat = max(
                clamp(o.attention, 0.0, 1.0) * clamp(0.65 + 0.35 * o.confidence, 0.0, 1.0)
                for o in relevant
            )
        self._threat = ema(self._threat, raw_threat, dt, tau=0.18)
        low_conf = bool(relevant) and all(
            o.confidence < cfg.low_confidence_threshold for o in relevant
        )

        if not cfg.enabled:
            self.state = ProtectionState.IDLE
            return Decision(self.state, False, "disabled", relevant, raw_threat, self._threat, low_conf)
        if cfg.manual:
            self.state = ProtectionState.ACTIVE
            return Decision(self.state, True, "manual", relevant, raw_threat, self._threat, low_conf)

        threat_present = bool(relevant) and raw_threat >= cfg.min_attention

        if self.state in (ProtectionState.IDLE, ProtectionState.PENDING):
            if threat_present:
                if self.state is not ProtectionState.PENDING:
                    self.state = ProtectionState.PENDING
                    self._since = 0.0
                self._since += dt
                if self._since >= cfg.activation_delay_s:
                    self.state = ProtectionState.ACTIVE
                    return Decision(self.state, True, "observer", relevant, raw_threat, self._threat, low_conf)
                return Decision(self.state, False, "pending", relevant, raw_threat, self._threat, low_conf)
            self.state = ProtectionState.IDLE
            self._since = 0.0
            return Decision(self.state, False, "clear", relevant, raw_threat, self._threat, low_conf)

        # ACTIVE or FADING
        if threat_present:
            self.state = ProtectionState.ACTIVE
            self._since = 0.0
            return Decision(self.state, True, "observer", relevant, raw_threat, self._threat, low_conf)

        if self.state is not ProtectionState.FADING:
            self.state = ProtectionState.FADING
            self._since = 0.0
        self._since += dt
        if self._since >= cfg.deactivation_delay_s:
            self.state = ProtectionState.IDLE
            self._since = 0.0
            return Decision(self.state, False, "clear", relevant, raw_threat, self._threat, low_conf)
        return Decision(self.state, True, "fading", relevant, raw_threat, self._threat, low_conf)

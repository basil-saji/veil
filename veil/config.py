"""Persistent user settings.

All tunables live in a single :class:`Settings` dataclass so they can be
serialised to JSON, validated, and shared between the UI, the vision thread
and the overlay.
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .util import clamp

EFFECTS = ("gradient_blur", "gradient_dimming", "adaptive_masking", "combined", "secure_masking")
SHAPES = ("radial", "feathered_rect", "horizontal", "vertical")


def default_config_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Veil" / "settings.json"


def default_model_path() -> Path:
    return Path(__file__).resolve().parent / "assets" / "face_landmarker.task"


@dataclass
class Settings:
    # --- protection -----------------------------------------------------
    enabled: bool = True
    manual_protection: bool = False
    emergency_paused: bool = False
    hotkey: str = "ctrl+alt+p"

    # --- capture --------------------------------------------------------
    camera_index: int = 0
    camera_source: str = ""          # optional image/video path instead of a webcam
    capture_width: int = 640
    capture_height: int = 480
    target_fps: int = 15
    mirror_camera: bool = True

    # --- calibration ----------------------------------------------------
    calibrated: bool = False
    primary_embedding: list[float] = field(default_factory=list)

    # --- detection ------------------------------------------------------
    detection_sensitivity: float = 0.5   # 0..1, maps to min face confidence
    observer_distance_threshold_m: float = 1.5  # observers farther than this are ignored
    gaze_sensitivity: float = 0.5        # 0..1, how readily "looking at screen" is accepted
    head_pose_sensitivity: float = 0.5   # 0..1, tolerance for head rotation
    identity_match_threshold: float = 0.62

    # --- decisions ------------------------------------------------------
    activation_delay_s: float = 0.6
    deactivation_delay_s: float = 1.5
    low_confidence_threshold: float = 0.35

    # --- appearance -----------------------------------------------------
    effect: str = "gradient_blur"
    blur_intensity: float = 0.8      # 0..1
    gradient_softness: float = 0.55  # 0..1
    min_coverage: float = 0.25       # fraction of screen width
    max_coverage: float = 0.95
    mask_shape: str = "radial"
    animation_speed: float = 0.5     # 0..1, higher is snappier
    capture_fps: int = 20           # screen capture/refresh rate while protecting

    # --- diagnostics ----------------------------------------------------
    diagnostics: bool = False
    show_landmarks: bool = True

    def clamped(self) -> "Settings":
        """Return a copy with every numeric value inside its supported range."""
        s = dataclasses.replace(self)
        s.detection_sensitivity = clamp(s.detection_sensitivity, 0.0, 1.0)
        s.gaze_sensitivity = clamp(s.gaze_sensitivity, 0.0, 1.0)
        s.head_pose_sensitivity = clamp(s.head_pose_sensitivity, 0.0, 1.0)
        s.identity_match_threshold = clamp(s.identity_match_threshold, 0.2, 0.95)
        s.observer_distance_threshold_m = clamp(s.observer_distance_threshold_m, 0.4, 5.0)
        s.activation_delay_s = clamp(s.activation_delay_s, 0.0, 5.0)
        s.deactivation_delay_s = clamp(s.deactivation_delay_s, 0.0, 10.0)
        s.low_confidence_threshold = clamp(s.low_confidence_threshold, 0.05, 0.95)
        s.blur_intensity = clamp(s.blur_intensity, 0.05, 1.0)
        s.gradient_softness = clamp(s.gradient_softness, 0.0, 1.0)
        s.min_coverage = clamp(s.min_coverage, 0.05, 0.9)
        s.max_coverage = clamp(max(s.max_coverage, s.min_coverage), 0.1, 1.0)
        s.animation_speed = clamp(s.animation_speed, 0.0, 1.0)
        s.target_fps = int(clamp(s.target_fps, 5, 30))
        s.capture_fps = int(clamp(s.capture_fps, 5, 60))
        if s.effect not in EFFECTS:
            s.effect = "gradient_blur"
        if s.mask_shape not in SHAPES:
            s.mask_shape = "radial"
        return s

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names}).clamped()

    def save(self, path: Path | None = None) -> Path:
        path = Path(path) if path else default_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = Path(path) if path else default_config_path()
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return cls()

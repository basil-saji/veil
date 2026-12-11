"""Shared test fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veil.vision.geometry import camera_matrix  # noqa: E402


def synthetic_landmarks(width: int = 640, height: int = 480, offset_x: float = 0.0, scale: float = 1.0) -> list:
    """Build a 478-point landmark list with a plausible frontal face."""
    class LM:
        def __init__(self, x: float, y: float) -> None:
            self.x = x
            self.y = y

    cx = width * (0.5 + offset_x)
    cy = height * 0.45
    eye_dx = width * 0.09 * scale
    eye_y = cy - height * 0.04
    pts = [LM(0.5, 0.5) for _ in range(478)]
    # Eye outer corners.
    pts[33] = LM((cx - eye_dx) / width, eye_y / height)
    pts[263] = LM((cx + eye_dx) / width, eye_y / height)
    # Eye inner corners.
    pts[133] = LM((cx - eye_dx * 0.45) / width, eye_y / height)
    pts[362] = LM((cx + eye_dx * 0.45) / width, eye_y / height)
    # Eye top/bottom.
    for idx in (159, 386):
        pts[idx] = LM((cx - eye_dx * 0.7 if idx == 159 else cx + eye_dx * 0.7) / width, (eye_y - height * 0.012) / height)
    for idx in (145, 374):
        pts[idx] = LM((cx - eye_dx * 0.7 if idx == 145 else cx + eye_dx * 0.7) / width, (eye_y + height * 0.012) / height)
    # Irises.
    pts[468] = LM((cx - eye_dx * 0.7) / width, eye_y / height)
    pts[473] = LM((cx + eye_dx * 0.7) / width, eye_y / height)
    # Nose tip.
    pts[1] = LM(cx / width, (cy + height * 0.02) / height)
    # Chin.
    pts[152] = LM(cx / width, (cy + height * 0.16) / height)
    # Mouth corners.
    pts[61] = LM((cx - eye_dx * 0.6) / width, (cy + height * 0.10) / height)
    pts[291] = LM((cx + eye_dx * 0.6) / width, (cy + height * 0.10) / height)
    # Extra descriptor landmarks.
    pts[10] = LM(cx / width, (cy - height * 0.12) / height)
    pts[234] = LM((cx - eye_dx * 1.8) / width, cy / height)
    pts[454] = LM((cx + eye_dx * 1.8) / width, cy / height)
    pts[168] = LM(cx / width, (cy - height * 0.06) / height)
    return pts


@pytest.fixture
def intrinsics():
    return camera_matrix(640, 480)


@pytest.fixture
def landmarks():
    return synthetic_landmarks()

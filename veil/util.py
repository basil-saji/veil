"""Small shared helpers: clamping, exponential smoothing, latest-value slots."""

from __future__ import annotations

import math
import threading
import time
from typing import Generic, TypeVar

T = TypeVar("T")


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into ``[low, high]``."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def ema(current: float, target: float, dt: float, tau: float) -> float:
    """Frame-rate independent exponential moving average step."""
    if tau <= 1e-6:
        return target
    if dt <= 0.0:
        return current
    alpha = 1.0 - math.exp(-dt / tau)
    return current + (target - current) * alpha


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * clamp(t, 0.0, 1.0)


class Latest(Generic[T]):
    """Thread-safe holder for the most recent value of a producer/consumer pair."""

    def __init__(self, initial: T | None = None) -> None:
        self._lock = threading.Lock()
        self._value = initial
        self._seq = 0
        self._timestamp = 0.0

    def set(self, value: T) -> None:
        with self._lock:
            self._value = value
            self._seq += 1
            self._timestamp = time.monotonic()

    def get(self) -> tuple[T | None, int, float]:
        with self._lock:
            return self._value, self._seq, self._timestamp

    def peek(self) -> T | None:
        with self._lock:
            return self._value

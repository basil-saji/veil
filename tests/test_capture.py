"""Capture and overlay controller tests that do not need a display or webcam."""

from __future__ import annotations

import numpy as np
import pytest

from veil.capture import ScreenCapturer


def test_capturer_lifecycle_without_start():
    cap = ScreenCapturer(monitor_index=1)
    frame, seq = cap.latest()
    assert frame is None
    assert seq == 0
    cap.stop()  # idempotent, safe before start


def test_capturer_stop_is_idempotent():
    cap = ScreenCapturer(monitor_index=1)
    cap.stop()
    cap.stop()
    assert cap.latest() == (None, 0)


def test_hotkey_parsing():
    from veil.overlay.win32 import MOD_ALT, MOD_CONTROL, MOD_SHIFT, parse_hotkey

    mods, key = parse_hotkey("ctrl+alt+p")
    assert mods == MOD_CONTROL | MOD_ALT
    assert key == ord("P")
    mods, key = parse_hotkey("shift+F5")
    assert mods == MOD_SHIFT
    assert key == 0x74  # VK_F5
    with pytest.raises(ValueError):
        parse_hotkey("ctrl+alt")
    with pytest.raises(ValueError):
        parse_hotkey("ctrl+alt+nonsense")


@pytest.mark.skipif(not hasattr(np, "array"), reason="numpy required")
def test_overlay_smoothing_converges(monkeypatch):
    """The EMA used by the overlay converges and snaps to zero."""
    from veil.util import ema

    value = 0.0
    for _ in range(200):
        value = ema(value, 1.0, 1 / 30, tau=0.1)
    assert value == pytest.approx(1.0, abs=0.01)
    # Zero-dt steps do not move the value (first frame has no elapsed time).
    assert ema(0.5, 1.0, 0.0, tau=0.1) == 0.5

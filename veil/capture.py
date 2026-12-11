"""Screen capture backends.

Primary backend is Windows Graphics Capture via ``windows_capture`` (WGC).
WGC does not capture windows whose top-level ex-style includes
``WS_EX_LAYERED`` (our overlay), which prevents capture recursion when we
photograph the desktop beneath the privacy layer.

``mss`` (BitBlt-based GDI) is kept as a fallback for machines where WGC is
unavailable; with it, recursion is prevented by briefly excluding the overlay
from capture while a frame is grabbed.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class CaptureStats:
    backend: str = "none"
    frames: int = 0
    last_ms: float = 0.0
    avg_ms: float = 0.0


class ScreenCapturer:
    """Threaded full-desktop capturer that keeps only the latest BGR frame."""

    def __init__(self, monitor_index: int = 1, use_wgc: bool = True) -> None:
        self.monitor_index = monitor_index
        self.use_wgc = use_wgc
        self.max_fps: int = 30
        self.stats = CaptureStats()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._running = False
        self._thread: threading.Thread | None = None
        self._wgc_control = None
        self._sct = None
        self._error: str | None = None
        self._exclude_hwnd: int | None = None

    # -- public API ------------------------------------------------------
    def set_exclusion_window(self, hwnd: int | None) -> None:
        """Overlay window to hide during GDI fallback capture."""
        self._exclude_hwnd = hwnd

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def size(self) -> tuple[int, int]:
        with self._lock:
            if self._frame is None:
                return 0, 0
            return int(self._frame.shape[1]), int(self._frame.shape[0])

    def latest(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            frame = None if self._frame is None else self._frame
            return frame, self._seq

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="veil-screen-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._wgc_control is not None:
            try:
                self._wgc_control.stop()
            except Exception:
                pass
            self._wgc_control = None
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self._frame = None

    # -- backends --------------------------------------------------------
    def _run(self) -> None:
        if self.use_wgc and self._run_wgc():
            return
        self._run_mss()

    def _run_wgc(self) -> bool:
        from windows_capture import WindowsCapture

        started = time.monotonic()

        def on_frame(frame, control) -> None:  # noqa: ANN001
            t0 = time.perf_counter()
            buf = np.asarray(frame.frame_buffer)
            # WGC returns BGRA on Windows; keep only the latest copy.
            bgr = np.ascontiguousarray(buf[:, :, :3])
            elapsed = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._frame = bgr
                self._seq += 1
            s = self.stats
            s.backend = "wgc"
            s.frames += 1
            s.last_ms = elapsed
            s.avg_ms = elapsed if s.frames == 1 else s.avg_ms * 0.9 + elapsed * 0.1

        def on_closed() -> None:
            self._error = "WGC session closed"

        # minimum_update_interval is only supported by the DXGI path; WGC
        # throws when it is set on some platforms, so retry without it.
        attempts = (
            {"cursor_capture": False, "draw_border": False, "monitor_index": self.monitor_index,
             "minimum_update_interval": max(1, int(1000 / max(1, self.max_fps)))},
            {"cursor_capture": False, "draw_border": False, "monitor_index": self.monitor_index},
        )
        control = None
        last_error = None
        for kwargs in attempts:
            try:
                cap = WindowsCapture(**kwargs)
                cap.frame_handler = on_frame
                cap.closed_handler = on_closed
                control = cap.start_free_threaded()
                break
            except Exception as exc:  # pragma: no cover - backend dependent
                last_error = exc
                control = None
        if control is None:
            self._error = f"WGC start failed: {last_error}"
            return False
        self._wgc_control = control
        # Wait until at least one frame arrives; fall back if WGC yields nothing.
        while self._running and time.monotonic() - started < 5.0:
            with self._lock:
                if self._frame is not None:
                    return True
            time.sleep(0.05)
        # No frames: stop WGC cleanly before trying the fallback backend.
        try:
            self._wgc_control.stop()
        except Exception:
            pass
        self._wgc_control = None
        return False

    def _run_mss(self) -> None:
        import mss
        import ctypes
        from ctypes import wintypes

        try:
            self._sct = mss.mss()
            monitor = self._sct.monitors[self.monitor_index] if self.monitor_index < len(self._sct.monitors) else self._sct.monitors[1]
        except Exception as exc:
            self._error = f"Screen capture unavailable: {exc}"
            return
        user32 = ctypes.windll.user32
        while self._running:
            t0 = time.perf_counter()
            hidden = False
            if self._exclude_hwnd:
                # Temporarily hide the overlay so it cannot be captured recursively.
                try:
                    if user32.IsWindowVisible(wintypes.HWND(self._exclude_hwnd)):
                        user32.ShowWindow(wintypes.HWND(self._exclude_hwnd), 0)  # SW_HIDE
                        hidden = True
                except Exception:
                    hidden = False
            try:
                shot = self._sct.grab(monitor)
                bgr = np.asarray(shot)[:, :, :3]
                with self._lock:
                    self._frame = bgr
                    self._seq += 1
            except Exception as exc:
                self._error = f"Screen capture failed: {exc}"
            finally:
                if hidden:
                    try:
                        user32.ShowWindow(wintypes.HWND(self._exclude_hwnd), 5)  # SW_SHOW
                    except Exception:
                        pass
            elapsed = (time.perf_counter() - t0) * 1000.0
            s = self.stats
            s.backend = "mss"
            s.frames += 1
            s.last_ms = elapsed
            s.avg_ms = elapsed if s.frames == 1 else s.avg_ms * 0.9 + elapsed * 0.1
            time.sleep(1.0 / max(1, self.max_fps))

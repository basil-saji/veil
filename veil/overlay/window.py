"""Click-through Qt overlay window and its animation controller.

The controller owns the render timer (independent of the vision frame rate),
temporally smooths the privacy field, and only captures the screen while an
effect is actually visible.  The window is built from a Win32 HWND, but Qt
manages painting: a full-screen translucent top-level widget whose native
ex-style bits make it click-through, no-activate and hidden from Alt-Tab.
"""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from ..capture import ScreenCapturer
from ..config import Settings
from ..util import clamp, ema
from . import win32
from .compositor import EffectParams, compose

OVERLAY_INTERVAL_MS = 33  # ~30 fps animation


class OverlayWindow(QWidget):
    """Full-screen, always-on-top, click-through privacy overlay."""

    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWindowTitle("Veil Overlay")
        self._pixmap: QPixmap | None = None
        self._message: str | None = None
        self._message_color = (230, 180, 60)
        self._geometry_ready = False

    # -- native setup ----------------------------------------------------
    def prepare(self) -> None:
        hwnd = int(self.winId())
        win32.make_click_through(hwnd)
        win32.set_capture_exclusion(hwnd, True)
        win32.hide_from_taskbar(hwnd)
        self._apply_geometry()
        self._geometry_ready = True

    def _apply_geometry(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        # Qt reports device-independent pixels; with per-monitor DPI awareness
        # enabled at startup this matches the native window coordinate space.
        self.setGeometry(screen.geometry())

    @property
    def hwnd(self) -> int:
        return int(self.winId())

    # -- content ---------------------------------------------------------
    def set_image(self, image: QImage | None, message: str | None = None, message_color: tuple[int, int, int] = (230, 180, 60)) -> None:
        self._pixmap = None if image is None else QPixmap.fromImage(image)
        self._message = message
        self._message_color = message_color
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        if self._pixmap is not None and not self._pixmap.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(self.rect(), self._pixmap)
        if self._message:
            from PySide6.QtGui import QColor, QFont

            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            font = QFont("Segoe UI", 11)
            font.setBold(True)
            painter.setFont(font)
            text_rect = painter.fontMetrics().boundingRect(self._message).adjusted(-14, -8, 14, 8)
            x = (self.width() - text_rect.width()) // 2
            y = 28
            painter.setBrush(QColor(20, 20, 24, 220))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(x, y, text_rect.width(), text_rect.height(), 6, 6)
            painter.setPen(QColor(*self._message_color))
            painter.drawText(x, y, text_rect.width(), text_rect.height(), Qt.AlignmentFlag.AlignCenter, self._message)
        painter.end()


class OverlayController:
    """Owns the overlay window, screen capturer, smoothing and animation timer."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.window = OverlayWindow()
        self.window.prepare()
        self.capturer = ScreenCapturer(monitor_index=1, use_wgc=True)
        self.capturer.max_fps = settings.capture_fps
        self.capturer.set_exclusion_window(self.window.hwnd)
        self._field = np.zeros((54, 96), dtype=np.float32)
        self._strength = 0.0
        self._target_field = np.zeros_like(self._field)
        self._target_strength = 0.0
        self._last_t = 0.0
        self._timer = QTimer()
        self._timer.setInterval(OVERLAY_INTERVAL_MS)
        self._timer.timeout.connect(self._tick)
        self._capture_started = False
        self._capture_requested_at = 0.0
        self._visible = False
        self._status_message: str | None = None
        self._status_color = (230, 180, 60)
        self._last_capture_seq = -1
        self._cached_overlay: QImage | None = None
        self._field_dirty = True
        self._last_compose_at = 0.0
        self._pending: tuple[np.ndarray, float] | None = None
        self._fps_times: list[float] = []
        self.overlay_fps = 0.0
        self.compose_ms = 0.0

    # -- public ----------------------------------------------------------
    def start(self) -> None:
        self._timer.start()

    def update_settings(self, settings: Settings) -> None:
        self.settings = settings
        self.capturer.max_fps = settings.capture_fps

    def set_target(self, field: np.ndarray, strength: float) -> None:
        """Called from the pipeline at detection rate; never blocks."""
        self._pending = (np.asarray(field, dtype=np.float32), float(strength))

    def set_status(self, message: str | None, color: tuple[int, int, int] = (230, 180, 60)) -> None:
        self._status_message = message
        self._status_color = color

    def shutdown(self) -> None:
        self._timer.stop()
        self.capturer.stop()
        self.window.set_image(None)
        self.window.hide()

    def _compose_interval(self) -> float:
        """Minimum seconds between Composes, derived from measured cost.

        Keeps the UI thread responsive on slow machines: if a Compose takes
        25 ms we run it at most every 50 ms, while still allowing 30 fps when
        it is cheap.
        """
        cost = self.compose_ms / 1000.0
        return min(0.2, max(1.0 / 30.0, cost * 2.0))

    # -- animation -------------------------------------------------------
    def _tick(self) -> None:
        now = time.monotonic()
        dt = clamp(now - self._last_t, 0.0, 0.2) if self._last_t else 1 / 30
        self._last_t = now
        if self._pending is not None:
            field, strength = self._pending
            self._pending = None
            if field.shape != self._field.shape:
                self._target_field = field
                self._field = np.zeros_like(field)
            else:
                self._target_field = field
            self._target_strength = strength

        speed = clamp(self.settings.animation_speed, 0.0, 1.0)
        tau_field = 0.06 + 0.45 * (1.0 - speed)
        tau_strength = 0.05 + 0.35 * (1.0 - speed)
        self._field = ema(self._field, self._target_field, dt, tau_field)
        self._strength = ema(self._strength, self._target_strength, dt, tau_strength)
        if not np.array_equal(self._field, self._target_field):
            self._field_dirty = True
        # Snap tiny residuals to zero so the overlay fully disappears.
        if self._target_strength == 0.0 and self._strength < 0.01:
            self._strength = 0.0
            self._field = np.zeros_like(self._field)

        protecting = self._strength > 0.02
        if not protecting:
            if self._visible:
                self.window.set_image(None)
                self.window.hide()
                self._visible = False
            if self._capture_started:
                self.capturer.stop()
                self._capture_started = False
            self._cached_overlay = None
            self._field_dirty = True
            self._fps_times.clear()
            self.overlay_fps = 0.0
            return

        if not self._capture_started:
            self.capturer.start()
            self._capture_started = True
            self._capture_requested_at = now
        frame, seq = self.capturer.latest()
        if frame is None:
            # Give the capture backend a moment to produce its first frame
            # before declaring failure (WGC startup can take ~0.5 s).
            if now - self._capture_requested_at > 3.0:
                msg = "Protection unavailable: screen capture failed"
                if not self._visible:
                    self.window.show()
                    self._visible = True
                self.window.set_image(None, msg, (240, 120, 120))
            return

        # Expensive Composes are rate-limited; cheap ones run whenever the
        # mask or the screen content changed.
        if (seq != self._last_capture_seq or self._field_dirty or self._cached_overlay is None) and \
                now - self._last_compose_at >= self._compose_interval():
            self._last_compose_at = now
            t0 = time.perf_counter()
            params = EffectParams(
                effect=self.settings.effect,
                intensity=self.settings.blur_intensity * clamp(self._strength * 1.15, 0.0, 1.0),
                softness=self.settings.gradient_softness,
            )
            bgra = compose(frame, self._field, params)
            h, w = bgra.shape[:2]
            image = QImage(bgra.data, w, h, w * 4, QImage.Format.Format_ARGB32_Premultiplied).copy()
            self._cached_overlay = image.scaled(
                self.window.width(), self.window.height(),
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.compose_ms = (time.perf_counter() - t0) * 1000.0
            self._last_capture_seq = seq
            self._field_dirty = False
            self._fps_times.append(now)
            while self._fps_times and now - self._fps_times[0] > 2.0:
                self._fps_times.pop(0)
            self.overlay_fps = len(self._fps_times) / 2.0

        if not self._visible:
            self.window.show()
            self._visible = True
        self.window.set_image(self._cached_overlay, self._status_message, self._status_color)

"""Application controller: wires vision, decisions, overlay, tray and UI together."""

from __future__ import annotations

import ctypes
import dataclasses
import time
from ctypes import wintypes

import numpy as np
from PySide6.QtCore import QAbstractNativeEventFilter, QObject, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from .config import Settings, default_config_path
from .overlay import win32
from .overlay.window import OverlayController
from .pipeline import PipelineOutput, PrivacyPipeline
from .ui.diagnostics import DiagnosticsPump, DiagnosticsWindow
from .ui.settings import SettingsDialog
from .ui.tray import Tray
from .vision.webcam import VisionSnapshot, VisionWorker


class HotkeyFilter(QAbstractNativeEventFilter):
    """Receives WM_HOTKEY from Qt's Windows message loop."""

    def __init__(self, callback) -> None:
        super().__init__()
        self.callback = callback

    def nativeEventFilter(self, event_type, message):  # noqa: N802
        try:
            msg = wintypes.MSG.from_address(int(message))
        except Exception:
            return False, 0
        if msg.message == win32.WM_HOTKEY:
            self.callback()
            return True, 0
        return False, 0


class VeilApp(QObject):
    settingsChanged = Signal(object)

    def __init__(self, app: QApplication, settings: Settings | None = None,
                 persist_exceptions: dict[str, tuple[object, object]] | None = None) -> None:
        super().__init__()
        self.app = app
        self.settings = (settings or Settings.load()).clamped()
        # A pause is a session gesture, not a stored preference.
        self.settings.emergency_paused = False
        # CLI overrides ({key: (original, override)}) are not persisted unless
        # the user changed them again from the UI.
        self._persist_exceptions = persist_exceptions or {}
        self.config_path = default_config_path()

        self.tray = Tray(self)
        self.pipeline = PrivacyPipeline(self.settings)
        self.overlay = OverlayController(self.settings)
        self.vision = VisionWorker(self.settings, publish_frame=self.settings.diagnostics)

        self.hwnd = self.overlay.window.hwnd
        self._hotkey_registered = False

        self.diagnostics_window: DiagnosticsWindow | None = None
        self.diagnostics_pump: DiagnosticsPump | None = None
        self.settings_dialog: SettingsDialog | None = None
        self._output: PipelineOutput | None = None
        self._cpu = 0.0
        self._ram_mb = 0.0

        self.tray.toggleProtection.connect(self._toggle_protection)
        self.tray.manualProtection.connect(self._set_manual)
        self.tray.emergencyPause.connect(self._emergency_pause)
        self.tray.calibrate.connect(self._calibrate)
        self.tray.showSettings.connect(self.show_settings)
        self.tray.showDiagnostics.connect(self.show_diagnostics)
        self.tray.quitRequested.connect(self.quit)

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            geo = screen.geometry()
            self.pipeline.configure_screen(geo.width(), geo.height())
            dpi = float(screen.logicalDotsPerInch())
            self.vision.screen_size = (geo.width(), geo.height(), dpi)

        self._pipeline_timer = QTimer(self)
        self._pipeline_timer.setInterval(50)
        self._pipeline_timer.timeout.connect(self._pipeline_tick)
        self._stats_timer = QTimer(self)
        self._stats_timer.setInterval(1000)
        self._stats_timer.timeout.connect(self._stats_tick)
        self._calibration_timer = QTimer(self)
        self._calibration_timer.setInterval(250)
        self._calibration_timer.timeout.connect(self._poll_calibration)

        self._hotkey_filter = HotkeyFilter(self._emergency_pause)
        app.installNativeEventFilter(self._hotkey_filter)

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self._register_hotkey()
        self.tray.show()
        self.tray.sync_state(self.settings.enabled, self.settings.manual_protection, self.settings.emergency_paused)
        self.overlay.start()
        self.vision.start()
        self._pipeline_timer.start()
        self._stats_timer.start()
        if self.settings.diagnostics:
            self.show_diagnostics()
        if not self.settings.calibrated:
            self.tray.notify(
                "Veil",
                "No primary user calibrated yet. Use the tray menu or Settings to calibrate.",
            )

    def quit(self) -> None:
        self._pipeline_timer.stop()
        self._stats_timer.stop()
        self._calibration_timer.stop()
        if self._hotkey_registered:
            win32.unregister_hotkey(self.hwnd, 1)
        self.vision.stop()
        self.overlay.shutdown()
        if self.diagnostics_pump is not None:
            self.diagnostics_pump.stop()
        to_save = self.settings
        for key, (original, override) in self._persist_exceptions.items():
            if getattr(to_save, key) == override:
                to_save = dataclasses.replace(to_save, **{key: original})
        to_save.save(self.config_path)
        self.tray.hide()
        self.app.quit()

    # -- settings --------------------------------------------------------
    def _apply_settings(self, settings: Settings) -> None:
        old = self.settings
        self.settings = settings.clamped()
        self.pipeline.update_settings(self.settings)
        self.overlay.update_settings(self.settings)
        self.vision.update_settings(self.settings)
        self.vision.publish_frame = self.settings.diagnostics
        if old.emergency_paused != self.settings.emergency_paused:
            # Release the webcam while protection is paused.
            if self.settings.emergency_paused:
                self.vision.stop()
            else:
                self.vision.start()
        if not self.settings.emergency_paused and (old.camera_index, old.camera_source, old.capture_width, old.capture_height, old.target_fps) != (
            self.settings.camera_index,
            self.settings.camera_source,
            self.settings.capture_width,
            self.settings.capture_height,
            self.settings.target_fps,
        ):
            self.vision.stop()
            self.vision.start()
        if old.hotkey != self.settings.hotkey:
            self._register_hotkey()
        self.tray.sync_state(self.settings.enabled, self.settings.manual_protection, self.settings.emergency_paused)
        self.settingsChanged.emit(self.settings)

    def _toggle_protection(self) -> None:
        self._apply_settings(dataclasses.replace(self.settings, enabled=not self.settings.enabled))

    def _set_manual(self, checked: bool) -> None:
        self._apply_settings(dataclasses.replace(self.settings, manual_protection=checked))

    def _emergency_pause(self) -> None:
        paused = not self.settings.emergency_paused
        self._apply_settings(dataclasses.replace(self.settings, emergency_paused=paused))
        self.tray.notify("Veil", "Emergency pause active" if paused else "Protection resumed")

    def _calibrate(self) -> None:
        self.vision.request_calibration()
        self._calibration_timer.start()
        self.tray.notify("Veil", "Calibrating - look straight at the screen")

    def _reset_primary(self) -> None:
        self.settings.calibrated = False
        self.settings.primary_embedding = []
        self.vision.reset_primary()
        self._apply_settings(self.settings)
        self.settings.save(self.config_path)

    def _poll_calibration(self) -> None:
        emb = self.vision.pop_calibration_embedding()
        if emb is None:
            return
        self._calibration_timer.stop()
        self.settings.calibrated = True
        self.settings.primary_embedding = [float(v) for v in np.asarray(emb).ravel()]
        self._apply_settings(self.settings)
        self.settings.save(self.config_path)
        if self.settings_dialog is not None:
            self.settings_dialog.set_calibrated(True)
        self.tray.notify("Veil", "Primary user calibrated")

    # -- pipeline --------------------------------------------------------
    def _pipeline_tick(self) -> None:
        now = time.monotonic()
        snapshot, _seq, _ts = self.vision.snapshot.get()
        if snapshot is None:
            return
        output = self.pipeline.process(snapshot, now)
        self._output = output
        self.overlay.set_target(output.mask, output.target_strength)
        if output.status == "unavailable":
            self.overlay.set_status(output.detail or "Webcam unavailable", (240, 120, 120))
        elif output.status == "protected_broad":
            self.overlay.set_status(output.detail, (240, 190, 80))
        else:
            self.overlay.set_status(None)
        self.tray.set_protected(output.protect)

    def _stats_tick(self) -> None:
        self._ram_mb, self._cpu = self._sample_resources()
        self.tray.set_tooltip(self._status_text())

    def _sample_resources(self) -> tuple[float, float]:
        ram_mb = 0.0
        cpu = 0.0
        try:
            import psutil  # optional dependency

            proc = psutil.Process()
            ram_mb = proc.memory_info().rss / (1024 * 1024)
            cpu = proc.cpu_percent(interval=None)
        except Exception:
            try:
                ram_mb = self._ram_from_windows()
            except Exception:
                ram_mb = 0.0
            cpu = self._cpu_from_windows()
        return ram_mb, cpu

    def _cpu_from_windows(self) -> float:
        """Process CPU percentage since the previous sample (no psutil)."""
        import time as _time

        class FILETIME(ctypes.Structure):
            _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

        def to_int(ft: FILETIME) -> int:
            return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

        kernel, user, created = FILETIME(), FILETIME(), FILETIME()
        exit_t = FILETIME()
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.kernel32.GetProcessTimes(
            handle, ctypes.byref(created), ctypes.byref(exit_t), ctypes.byref(kernel), ctypes.byref(user)
        ):
            return 0.0
        used = to_int(kernel) + to_int(user)
        now = _time.monotonic()
        prev = getattr(self, "_last_cpu_sample", None)
        self._last_cpu_sample = (used, now)
        if prev is None:
            return 0.0
        delta = used - prev[0]
        elapsed = max(now - prev[1], 1e-3)
        # delta is in 100 ns units (1e7 per second). Express as a percentage of
        # wall-clock time across all cores (can exceed 100 on multithreaded work).
        return float(delta / 1e7 / elapsed * 100.0)

    @staticmethod
    def _ram_from_windows() -> float:
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024 * 1024)
        return 0.0

    def _status_text(self) -> str:
        if self._output is None:
            return "Veil - starting"
        o = self._output
        return f"Veil - {o.status}: {o.detail}"

    # -- windows ---------------------------------------------------------
    def show_settings(self) -> None:
        if self.settings_dialog is None:
            self.settings_dialog = SettingsDialog(self.settings)
            self.settings_dialog.changed.connect(self._apply_settings)
            self.settings_dialog.calibrateRequested.connect(self._calibrate)
            self.settings_dialog.resetPrimaryRequested.connect(self._reset_primary)
        self.settings_dialog.set_calibrated(self.settings.calibrated)
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    def show_diagnostics(self) -> None:
        if self.diagnostics_window is None:
            self.diagnostics_window = DiagnosticsWindow()
            self.diagnostics_pump = DiagnosticsPump(
                self.diagnostics_window,
                get_snapshot=lambda: self.vision.snapshot.peek() or VisionSnapshot(),
                get_output=lambda: self._output,
                get_extra=lambda: {
                    "overlay_fps": self.overlay.overlay_fps,
                    "compose_ms": self.overlay.compose_ms,
                    "capture_ms": self.overlay.capturer.stats.last_ms,
                    "capture_backend": self.overlay.capturer.stats.backend,
                    "cpu": self._cpu,
                    "ram_mb": self._ram_mb,
                },
            )
            self.diagnostics_pump.start()
        self.diagnostics_window.show()
        self.diagnostics_window.raise_()
        self.diagnostics_window.activateWindow()

    # -- hotkey ----------------------------------------------------------
    def _register_hotkey(self) -> None:
        if self._hotkey_registered:
            win32.unregister_hotkey(self.hwnd, 1)
            self._hotkey_registered = False
        try:
            mods, key = win32.parse_hotkey(self.settings.hotkey)
            self._hotkey_registered = win32.register_hotkey(self.hwnd, 1, mods, key)
        except ValueError:
            self._hotkey_registered = False
        if not self._hotkey_registered:
            self.tray.notify("Veil", f"Could not register hotkey '{self.settings.hotkey}' - use the tray menu instead")

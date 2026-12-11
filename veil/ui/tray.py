"""System tray icon and menu."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def make_icon(protected: bool = False) -> QIcon:
    """Simple shield-ish dot icon drawn in code (no asset files needed)."""
    pix = QPixmap(32, 32)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    color = QColor(210, 70, 70) if protected else QColor(80, 170, 120)
    p.setBrush(color)
    p.setPen(QColor(30, 30, 30))
    p.drawRoundedRect(4, 6, 24, 20, 6, 6)
    p.setBrush(QColor(245, 245, 245))
    p.drawEllipse(12, 11, 8, 8)
    p.end()
    return QIcon(pix)


class Tray(QObject):
    toggleProtection = Signal()
    manualProtection = Signal(bool)
    emergencyPause = Signal()
    calibrate = Signal()
    showSettings = Signal()
    showDiagnostics = Signal()
    quitRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.icon = QSystemTrayIcon(make_icon(), parent)
        self.icon.setToolTip("Veil - screen privacy")
        self.menu = QMenu()
        self._build_menu()
        self.icon.setContextMenu(self.menu)
        self.icon.activated.connect(self._on_activated)
        self._protected = False

    def _build_menu(self) -> None:
        self.menu.clear()
        self.act_toggle = QAction("Protection enabled", self.menu, checkable=True, checked=True)
        self.act_toggle.triggered.connect(self.toggleProtection.emit)
        self.act_manual = QAction("Force protection", self.menu, checkable=True, checked=False)
        self.act_manual.triggered.connect(lambda checked: self.manualProtection.emit(checked))
        self.act_pause = QAction("Emergency pause\tCtrl+Alt+P", self.menu)
        self.act_pause.triggered.connect(self.emergencyPause.emit)
        self.act_calibrate = QAction("Calibrate primary user", self.menu)
        self.act_calibrate.triggered.connect(self.calibrate.emit)
        self.act_settings = QAction("Settings...", self.menu)
        self.act_settings.triggered.connect(self.showSettings.emit)
        self.act_diag = QAction("Diagnostics", self.menu)
        self.act_diag.triggered.connect(self.showDiagnostics.emit)
        self.act_quit = QAction("Quit Veil", self.menu)
        self.act_quit.triggered.connect(self.quitRequested.emit)

        self.menu.addAction(self.act_toggle)
        self.menu.addAction(self.act_manual)
        self.menu.addAction(self.act_pause)
        self.menu.addSeparator()
        self.menu.addAction(self.act_calibrate)
        self.menu.addAction(self.act_settings)
        self.menu.addAction(self.act_diag)
        self.menu.addSeparator()
        self.menu.addAction(self.act_quit)

    def _on_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.showSettings.emit()

    def show(self) -> None:
        self.icon.show()

    def hide(self) -> None:
        self.icon.hide()

    def set_protected(self, protected: bool) -> None:
        if protected == self._protected:
            return
        self._protected = protected
        self.icon.setIcon(make_icon(protected))

    def set_tooltip(self, text: str) -> None:
        self.icon.setToolTip(text)

    def notify(self, title: str, message: str) -> None:
        self.icon.showMessage(title, message, QSystemTrayIcon.MessageIcon.Information, 3000)

    def sync_state(self, enabled: bool, manual: bool, paused: bool) -> None:
        self.act_toggle.setChecked(enabled)
        self.act_manual.setChecked(manual)
        self.act_pause.setText("Resume protection\tCtrl+Alt+P" if paused else "Emergency pause\tCtrl+Alt+P")

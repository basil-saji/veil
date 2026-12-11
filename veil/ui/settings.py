"""Settings window: compact form over the Settings dataclass."""

from __future__ import annotations

import dataclasses

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import EFFECTS, SHAPES, Settings


def _slider_row(minimum: int, maximum: int, value: int) -> tuple[QWidget, QSlider]:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(minimum, maximum)
    slider.setValue(value)
    lay.addWidget(slider, 1)
    return w, slider


class SettingsDialog(QDialog):
    changed = Signal(object)       # Settings
    calibrateRequested = Signal()
    resetPrimaryRequested = Signal()

    def __init__(self, settings: Settings, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Veil Settings")
        self.setMinimumWidth(430)
        self._settings = settings
        self._loading = True
        self._sliders: dict[str, QSlider] = {}
        self._widgets: dict[str, object] = {}

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(self._build_detection_tab(), "Detection")
        tabs.addTab(self._build_privacy_tab(), "Privacy")
        tabs.addTab(self._build_behavior_tab(), "Behaviour")
        root.addWidget(tabs, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        footer.addWidget(close)
        root.addLayout(footer)

        self._load(settings)
        self._loading = False

    # -- tab builders ----------------------------------------------------
    def _build_detection_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)

        cal = QGroupBox("Primary user")
        cal_lay = QHBoxLayout(cal)
        self._cal_label = QLabel("Not calibrated")
        cal_lay.addWidget(self._cal_label, 1)
        btn_cal = QPushButton("Calibrate")
        btn_cal.clicked.connect(self.calibrateRequested.emit)
        cal_lay.addWidget(btn_cal)
        btn_reset = QPushButton("Reset")
        btn_reset.clicked.connect(self.resetPrimaryRequested.emit)
        cal_lay.addWidget(btn_reset)
        lay.addWidget(cal)

        camera = QGroupBox("Camera")
        form = QFormLayout(camera)
        self._widgets["camera_index"] = self._spin(0, 9, 1)
        self._widgets["target_fps"] = self._spin(5, 30, 1)
        self._widgets["mirror_camera"] = QCheckBox("Mirror webcam preview and coordinates")
        form.addRow("Webcam index", self._widgets["camera_index"])
        form.addRow("Processing rate (fps)", self._widgets["target_fps"])
        form.addRow("", self._widgets["mirror_camera"])
        lay.addWidget(camera)

        det = QGroupBox("Detection")
        form = QFormLayout(det)
        for key, label, lo, hi in (
            ("detection_sensitivity", "Detection sensitivity", 0, 100),
            ("gaze_sensitivity", "Gaze sensitivity", 0, 100),
            ("head_pose_sensitivity", "Head pose sensitivity", 0, 100),
        ):
            w, slider = _slider_row(lo, hi, int(getattr(self._settings, key) * 100))
            self._sliders[key] = slider
            slider.valueChanged.connect(self._on_slider_changed)
            form.addRow(label, w)
        self._widgets["observer_distance_threshold_m"] = self._double(0.4, 5.0, 0.1, " m")
        form.addRow("Observer distance threshold", self._widgets["observer_distance_threshold_m"])
        lay.addWidget(det)
        lay.addStretch(1)
        scroll.setWidget(inner)
        return scroll

    def _build_privacy_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        effect = QGroupBox("Privacy effect")
        form = QFormLayout(effect)
        self._widgets["effect"] = QComboBox()
        self._widgets["effect"].addItems(list(EFFECTS))
        self._widgets["mask_shape"] = QComboBox()
        self._widgets["mask_shape"].addItems(list(SHAPES))
        form.addRow("Effect", self._widgets["effect"])
        form.addRow("Mask shape", self._widgets["mask_shape"])
        for key, label in (
            ("blur_intensity", "Blur / masking intensity"),
            ("gradient_softness", "Gradient softness"),
            ("min_coverage", "Minimum coverage"),
            ("max_coverage", "Maximum coverage"),
            ("animation_speed", "Animation speed"),
        ):
            slider_w, slider = _slider_row(0, 100, int(getattr(self._settings, key) * 100))
            self._sliders[key] = slider
            slider.valueChanged.connect(self._on_slider_changed)
            form.addRow(label, slider_w)
        lay.addWidget(effect)

        disclaimer = QLabel(
            "Veil reduces casual shoulder-surfing exposure. A conventional display cannot hide "
            "content from one viewing angle while showing it to another, so blur and dimming are "
            "not guaranteed privacy protection. Use secure masking for stronger redaction."
        )
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color: #888;")
        lay.addWidget(disclaimer)
        lay.addStretch(1)
        self._widgets["effect"].currentTextChanged.connect(self._emit)
        self._widgets["mask_shape"].currentTextChanged.connect(self._emit)
        return w

    def _build_behavior_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        box = QGroupBox("Protection")
        form = QFormLayout(box)
        self._widgets["enabled"] = QCheckBox("Automatic protection enabled")
        self._widgets["manual_protection"] = QCheckBox("Force protection (manual mode)")
        form.addRow("", self._widgets["enabled"])
        form.addRow("", self._widgets["manual_protection"])
        self._widgets["activation_delay_s"] = self._double(0.0, 5.0, 0.1, " s")
        self._widgets["deactivation_delay_s"] = self._double(0.0, 10.0, 0.1, " s")
        self._widgets["low_confidence_threshold"] = self._double(0.05, 0.95, 0.05)
        self._widgets["capture_fps"] = self._spin(5, 60, 1)
        self._widgets["hotkey"] = QLineEdit(self._settings.hotkey)
        for key, label in (
            ("activation_delay_s", "Activation delay"),
            ("deactivation_delay_s", "Deactivation delay"),
            ("low_confidence_threshold", "Low-confidence threshold"),
            ("capture_fps", "Screen capture rate (fps)"),
            ("hotkey", "Emergency pause hotkey"),
        ):
            form.addRow(label, self._widgets[key])
        lay.addWidget(box)

        diag = QGroupBox("Diagnostics")
        dl = QVBoxLayout(diag)
        self._widgets["diagnostics"] = QCheckBox("Open diagnostics window on start")
        self._widgets["show_landmarks"] = QCheckBox("Draw facial landmarks in diagnostics")
        dl.addWidget(self._widgets["diagnostics"])
        dl.addWidget(self._widgets["show_landmarks"])
        lay.addWidget(diag)
        lay.addStretch(1)

        for key in ("activation_delay_s", "deactivation_delay_s", "low_confidence_threshold", "capture_fps"):
            self._widgets[key].valueChanged.connect(self._emit)
        self._widgets["enabled"].toggled.connect(self._emit)
        self._widgets["manual_protection"].toggled.connect(self._emit)
        self._widgets["hotkey"].editingFinished.connect(self._emit)
        self._widgets["diagnostics"].toggled.connect(self._emit)
        self._widgets["show_landmarks"].toggled.connect(self._emit)
        return w

    def _spin(self, lo: int, hi: int, step: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(lo, hi)
        box.setSingleStep(step)
        return box

    def _double(self, lo: float, hi: float, step: float, suffix: str = "") -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setSingleStep(step)
        box.setDecimals(2)
        if suffix:
            box.setSuffix(suffix)
        return box

    # -- data flow -------------------------------------------------------
    def _load(self, s: Settings) -> None:
        for key, widget in self._widgets.items():
            value = getattr(s, key)
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(str(value))
            elif isinstance(widget, QLineEdit):
                widget.setText(str(value))
            else:
                widget.setValue(value)
        for key, slider in self._sliders.items():
            slider.setValue(int(getattr(s, key) * 100))
        self._cal_label.setText("Calibrated" if s.calibrated else "Not calibrated")

    def _collect(self) -> Settings:
        s = dataclasses.replace(self._settings)
        for key, widget in self._widgets.items():
            if isinstance(widget, QCheckBox):
                setattr(s, key, widget.isChecked())
            elif isinstance(widget, QComboBox):
                setattr(s, key, widget.currentText())
            elif isinstance(widget, QLineEdit):
                setattr(s, key, widget.text().strip() or s.hotkey)
            elif isinstance(widget, QSpinBox):
                setattr(s, key, int(widget.value()))
            elif isinstance(widget, QDoubleSpinBox):
                setattr(s, key, float(widget.value()))
        for key, slider in self._sliders.items():
            setattr(s, key, slider.value() / 100.0)
        return s.clamped()

    def _on_slider_changed(self, _value: int) -> None:
        self._emit()

    def _emit(self, *_args) -> None:
        if self._loading:
            return
        self._settings = self._collect()
        self.changed.emit(self._settings)

    def set_calibrated(self, calibrated: bool) -> None:
        self._cal_label.setText("Calibrated" if calibrated else "Not calibrated")

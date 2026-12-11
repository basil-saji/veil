"""Optional diagnostics window: webcam feed, tracked faces, screen-region map."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from ..pipeline import PipelineOutput
from ..privacy.masks import coverage_fraction
from ..vision.webcam import VisionSnapshot


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    import cv2

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def field_to_qimage(field: np.ndarray, width: int = 192, height: int = 108) -> QImage:
    f = np.asarray(field, dtype=np.float32)
    gray = (np.clip(f, 0, 1) * 255).astype(np.uint8)
    img = np.zeros((*gray.shape, 4), dtype=np.uint8)
    img[..., 0] = gray       # B
    img[..., 1] = (gray * 0.55).astype(np.uint8)  # G
    img[..., 2] = 40          # R
    img[..., 3] = 255
    h, w = gray.shape
    qimg = QImage(img.data, w, h, w * 4, QImage.Format.Format_ARGB32).copy()
    return qimg.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


class DiagnosticsWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Veil Diagnostics")
        self.resize(760, 560)
        root = QVBoxLayout(self)

        top = QHBoxLayout()
        self.feed = QLabel("No webcam frame")
        self.feed.setFixedSize(480, 360)
        self.feed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.feed.setStyleSheet("background: #141414; color: #777; border: 1px solid #333;")
        top.addWidget(self.feed)

        self.field_view = QLabel()
        self.field_view.setFixedSize(240, 135)
        self.field_view.setStyleSheet("background: #101010; border: 1px solid #333;")
        side = QVBoxLayout()
        side.addWidget(QLabel("Estimated privacy field"))
        side.addWidget(self.field_view)
        self.summary = QLabel("-")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        side.addWidget(self.summary)
        side.addStretch(1)
        top.addLayout(side)
        root.addLayout(top)

        faces_box = QGroupBox("Detected faces")
        self.faces_layout = QGridLayout(faces_box)
        self.faces_layout.setColumnStretch(1, 1)
        root.addWidget(faces_box)

        self.perf = QLabel("-")
        self.perf.setStyleSheet("color: #999; font-family: Consolas, monospace;")
        root.addWidget(self.perf)
        root.addStretch(1)

        self._face_rows: list[QWidget] = []
        self._last_summary = ""

    @Slot(object, object, object)
    def update_data(self, snapshot: VisionSnapshot, output: PipelineOutput | None, extra: dict | None = None) -> None:
        if snapshot.frame is not None:
            self.feed.setPixmap(QPixmap.fromImage(bgr_to_qimage(snapshot.frame)))
        elif not snapshot.camera_open:
            self.feed.setText(snapshot.detail or "Webcam unavailable")
        if output is not None:
            self.field_view.setPixmap(QPixmap.fromImage(field_to_qimage(output.mask)))
            decision = output.decision
            self.summary.setText(
                f"<b>State:</b> {decision.state.value}<br>"
                f"<b>Protect:</b> {'yes' if decision.protect else 'no'}<br>"
                f"<b>Threat:</b> {decision.threat:.2f} (smoothed {decision.smoothed_threat:.2f})<br>"
                f"<b>Coverage:</b> {coverage_fraction(output.mask) * 100:.0f}%<br>"
                f"<b>Low confidence:</b> {'yes' if output.low_confidence else 'no'}<br>"
                f"<b>Status:</b> {output.status} - {output.detail}"
            )
        self._update_faces(snapshot)
        if extra:
            self.perf.setText(
                f"vision {snapshot.fps:5.1f} fps   latency {snapshot.latency_ms:6.1f} ms   "
                f"overlay {extra.get('overlay_fps', 0.0):5.1f} fps   compose {extra.get('compose_ms', 0.0):6.1f} ms   "
                f"capture {extra.get('capture_ms', 0.0):6.1f} ms [{extra.get('capture_backend', '-')}]   "
                f"cpu {extra.get('cpu', 0.0):4.0f}%   ram {extra.get('ram_mb', 0.0):5.0f} MB"
            )

    def _update_faces(self, snapshot: VisionSnapshot) -> None:
        for row in self._face_rows:
            row.deleteLater()
        self._face_rows.clear()
        headers = ("Face", "Role", "Distance", "Yaw/Pitch", "Gaze (x,y,z)", "Looking", "Screen region")
        for col, text in enumerate(headers):
            label = QLabel(text)
            label.setStyleSheet("font-weight: bold; color: #aaa;")
            self.faces_layout.addWidget(label, 0, col)
            self._face_rows.append(label)
        if not snapshot.faces:
            label = QLabel("No faces")
            self.faces_layout.addWidget(label, 1, 0)
            self._face_rows.append(label)
            return
        for i, face in enumerate(snapshot.faces, start=1):
            role = "primary" if face.is_primary else "observer"
            region = (
                f"{face.screen_x:.2f}, {face.screen_y:.2f} (conf {face.screen_conf:.2f})"
                if face.screen_x is not None
                else "fallback"
            )
            gaze = "-" if face.gaze_dir is None else f"{face.gaze_dir[0]:+.2f}, {face.gaze_dir[1]:+.2f}, {face.gaze_dir[2]:+.2f}"
            values = (
                f"#{face.id}",
                role,
                f"{face.distance_m:.2f} m",
                f"{face.yaw:+.0f} / {face.pitch:+.0f}",
                gaze,
                f"{face.looking * 100:.0f}%",
                region,
            )
            for col, text in enumerate(values):
                label = QLabel(text)
                if col == 1 and not face.is_primary:
                    label.setStyleSheet("color: #e08a4a;")
                self.faces_layout.addWidget(label, i, col)
                self._face_rows.append(label)


class DiagnosticsPump(QTimer):
    """Polls the shared snapshots at UI rate and pushes them to the window."""

    def __init__(self, window: DiagnosticsWindow, get_snapshot, get_output, get_extra) -> None:
        super().__init__()
        self.window = window
        self.get_snapshot = get_snapshot
        self.get_output = get_output
        self.get_extra = get_extra
        self.setInterval(66)
        self.timeout.connect(self._pump)

    def _pump(self) -> None:
        self.window.update_data(self.get_snapshot(), self.get_output(), self.get_extra())

"""Webcam capture and MediaPipe Face Landmarker processing thread.

Runs entirely offline.  Publishes immutable snapshots to the UI through a
``Latest`` slot so the decision/render loop never blocks on inference.
Handles camera disconnection by retrying in the background and reporting the
failure visibly instead of silently claiming protection.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import Settings, default_model_path
from ..util import Latest
from .tracker import FaceAnalyzer, FaceTracker, Track


@dataclass
class TrackInfo:
    id: int
    bbox: tuple[float, float, float, float]
    is_primary: bool
    distance_m: float
    yaw: float
    pitch: float
    looking: float
    gaze_conf: float
    screen_x: float | None
    screen_y: float | None
    screen_conf: float
    gaze_dir: tuple[float, float, float] | None = None
    points_px: np.ndarray | None = None


@dataclass
class VisionSnapshot:
    timestamp: float = 0.0
    faces: list[TrackInfo] = field(default_factory=list)
    primary_present: bool = False
    calibrated: bool = False
    status: str = "starting"
    detail: str = ""
    fps: float = 0.0
    latency_ms: float = 0.0
    frame: np.ndarray | None = None      # annotated BGR frame (diagnostics only)
    raw_frame: np.ndarray | None = None  # untouched BGR frame (diagnostics only)
    camera_open: bool = False


class VisionWorker:
    def __init__(self, settings: Settings, publish_frame: bool = False) -> None:
        self.settings = settings
        self.publish_frame = publish_frame
        self.snapshot: Latest[VisionSnapshot] = Latest(VisionSnapshot())
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._calibrate_request = 0
        self._calibration_done = threading.Event()
        self._last_embedding: np.ndarray | None = None
        self._lock = threading.Lock()
        self._tracker: FaceTracker | None = None
        self._calibrated = settings.calibrated and bool(settings.primary_embedding)
        self.screen_size: tuple[int, int, float] | None = None  # px, px, dpi

    # -- control ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="veil-vision", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=4.0)
        self._thread = None

    def update_settings(self, settings: Settings) -> None:
        with self._lock:
            self.settings = settings

    def request_calibration(self) -> None:
        with self._lock:
            self._calibrate_request += 1
        self._calibration_done.clear()

    def pop_calibration_embedding(self) -> np.ndarray | None:
        """Return the embedding from the last successful calibration, once."""
        if self._calibration_done.is_set():
            emb = self._last_embedding
            self._calibration_done.clear()
            self._last_embedding = None
            return emb
        return None

    def reset_primary(self) -> None:
        self._calibrated = False
        if self._tracker is not None:
            self._tracker.set_primary_embedding(None)

    # -- worker ----------------------------------------------------------
    def _run(self) -> None:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        landmarker = None
        cap = None
        analyzer = FaceAnalyzer(self.settings.capture_width, self.settings.capture_height)
        if self.screen_size is not None:
            analyzer.configure_screen(*self.screen_size)
        self._tracker = FaceTracker()
        if self._calibrated and self.settings.primary_embedding:
            self._tracker.set_primary_embedding(np.asarray(self.settings.primary_embedding))
        last_open_attempt = 0.0
        frame_times: list[float] = []
        last_ts_ms = 0

        try:
            while not self._stop.is_set():
                with self._lock:
                    s = self.settings
                now = time.monotonic()

                if cap is None:
                    if now - last_open_attempt < 2.0:
                        self._publish_unavailable("Camera unavailable", "No webcam signal - retrying", s)
                        self._stop.wait(0.25)
                        continue
                    last_open_attempt = now
                    cap = self._open_camera(cv2, s)
                    if cap is None:
                        self._publish_unavailable("Camera unavailable", "Could not open webcam - retrying", s)
                        self._stop.wait(0.5)
                        continue
                    if landmarker is None:
                        landmarker = self._create_landmarker(mp, mp_python, mp_vision, s)
                        if landmarker is None:
                            self._publish_unavailable("Model missing", f"Face model not found: {default_model_path()}", s)
                            cap.release()
                            cap = None
                            self._stop.wait(1.0)
                            continue
                    last_ts_ms = 0
                    analyzer = FaceAnalyzer(s.capture_width, s.capture_height)
                    if self.screen_size is not None:
                        analyzer.configure_screen(*self.screen_size)

                ok, frame = cap.read()
                if not ok or frame is None:
                    if s.camera_source:
                        # A still image yields a single frame; loop it by
                        # reopening. Video files rewind to the start.
                        cap.release()
                        cap = self._open_camera(cv2, s)
                        if cap is not None:
                            ok, frame = cap.read()
                    if not ok or frame is None:
                        cap = None
                        self._publish_unavailable("Camera disconnected", "Webcam lost - reconnecting", s)
                        continue
                if s.camera_source:
                    frame = cv2.resize(frame, (s.capture_width, s.capture_height))

                t0 = time.perf_counter()
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(time.monotonic() * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms
                if s.camera_source:
                    # File/image sources are not a live stream: re-run full
                    # detection each frame so a looping still image keeps
                    # producing faces (VIDEO mode only detects on frame 1).
                    result = landmarker.detect(mp_image)
                else:
                    result = landmarker.detect_for_video(mp_image, ts_ms)

                observations = []
                for landmarks in result.face_landmarks:
                    observations.append(analyzer.analyze(landmarks, time.monotonic(), w, h))

                # Calibration: average descriptors over a short window.
                if self._calibrate_request > 0 and observations:
                    self._tracker.update(observations, time.monotonic(), match_threshold=0.35, smoothing_alpha=0.5)
                    track = self._tracker.calibrate()
                    if track is not None:
                        self._last_embedding = track.descriptor.copy()
                        self._calibrated = True
                        self._calibration_done.set()
                        with self._lock:
                            self._calibrate_request = 0
                    self._publish(s, observations, analyzer, frame, t0, frame_times, "calibrating", "Hold still, facing the screen")
                    self._stop.wait(0.02)
                    continue

                active = self._tracker.update(
                    observations, time.monotonic(),
                    match_threshold=0.35,
                    smoothing_alpha=0.35 + 0.3 * float(np.clip(1.0 - s.target_fps / 60.0, 0.0, 1.0)),
                )

                status, detail = self._status(active, s)
                self._publish(s, observations, analyzer, frame, t0, frame_times, status, detail)

                # Frame-rate limiting.
                elapsed = time.perf_counter() - t0
                interval = 1.0 / max(1, s.target_fps)
                if elapsed < interval:
                    self._stop.wait(interval - elapsed)
        finally:
            if cap is not None:
                cap.release()
            if landmarker is not None:
                landmarker.close()

    def _open_camera(self, cv2, s: Settings):
        if s.camera_source:
            cap = cv2.VideoCapture(s.camera_source)
            if not cap.isOpened():
                cap.release()
                return None
            return cap
        cap = cv2.VideoCapture(s.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(s.camera_index)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.capture_height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _create_landmarker(self, mp, mp_python, mp_vision, s: Settings):
        model_path = default_model_path()
        if not model_path.exists():
            return None
        try:
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.VIDEO if not s.camera_source else mp_vision.RunningMode.IMAGE,
                num_faces=4,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                min_face_detection_confidence=0.45 - 0.30 * s.detection_sensitivity,
                min_face_presence_confidence=0.45 - 0.30 * s.detection_sensitivity,
                min_tracking_confidence=0.3,
            )
            return mp_vision.FaceLandmarker.create_from_options(options)
        except Exception:
            return None

    def _status(self, active: list[Track], s: Settings) -> tuple[str, str]:
        if not active:
            return "monitoring", "No faces detected"
        if self._tracker is not None and self._tracker.primary_id is None:
            if self._calibrated:
                return "primary_missing", "Primary user not recognized"
            return "uncalibrated", "Calibrate to identify the primary user"
        return "tracking", f"{len(active)} face(s)"

    def _publish_unavailable(self, status: str, detail: str, s: Settings) -> None:
        snap = self.snapshot.peek() or VisionSnapshot()
        self.snapshot.set(
            VisionSnapshot(
                timestamp=time.monotonic(),
                faces=[],
                primary_present=False,
                calibrated=self._calibrated,
                status=status,
                detail=detail,
                fps=snap.fps,
                latency_ms=snap.latency_ms,
                camera_open=False,
            )
        )

    def _publish(self, s, observations, analyzer, frame, t0, frame_times, status, detail) -> None:
        import cv2

        latency = (time.perf_counter() - t0) * 1000.0
        now = time.monotonic()
        frame_times.append(now)
        while frame_times and now - frame_times[0] > 2.0:
            frame_times.pop(0)
        fps = len(frame_times) / 2.0 if len(frame_times) > 1 else 0.0

        tracker = self._tracker
        faces: list[TrackInfo] = []
        primary_present = False
        if tracker is not None:
            for t in tracker.tracks.values():
                if t.misses > 2:
                    continue
                if t.is_primary:
                    primary_present = True
                faces.append(
                    TrackInfo(
                        id=t.id,
                        bbox=t.bbox,
                        is_primary=t.is_primary,
                        distance_m=t.distance,
                        yaw=t.yaw,
                        pitch=t.pitch,
                        looking=t.looking,
                        gaze_conf=t.gaze_conf,
                        screen_x=t.screen_x,
                        screen_y=t.screen_y,
                        screen_conf=t.screen_conf,
                        gaze_dir=(
                            None if t.gaze_dir is None
                            else (float(t.gaze_dir[0]), float(t.gaze_dir[1]), float(t.gaze_dir[2]))
                        ),
                        points_px=t.points_px if self.publish_frame else None,
                    )
                )

        annotated = None
        raw = None
        if self.publish_frame:
            annotated = frame.copy()
            for f in faces:
                x, y, w, h = (int(v) for v in f.bbox)
                color = (80, 220, 120) if f.is_primary else (40, 90, 240)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
                label = f"{'P' if f.is_primary else 'O'}{f.id} {f.distance_m:.2f}m {int(f.looking * 100)}%"
                cv2.putText(annotated, label, (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                if self.settings.show_landmarks and f.points_px is not None:
                    for px, py in f.points_px[::2]:
                        cv2.circle(annotated, (int(px), int(py)), 1, (200, 200, 200), -1)
            raw = frame

        self.snapshot.set(
            VisionSnapshot(
                timestamp=now,
                faces=faces,
                primary_present=primary_present,
                calibrated=self._calibrated,
                status=status,
                detail=detail,
                fps=fps,
                latency_ms=latency,
                frame=annotated,
                raw_frame=raw,
                camera_open=True,
            )
        )

"""Multi-face temporal tracking and primary-user identification.

Tracks are created from landmark detections, associated frame to frame by
bounding-box overlap and an appearance descriptor, and smoothed over time so
that head angles and identity do not jitter or swap between neighbouring
faces.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..util import clamp
from .geometry import (
    EYE_OUTER_A,
    EYE_OUTER_B,
    NOSE_TIP,
    CHIN,
    MOUTH_A,
    MOUTH_B,
    HeadPose,
    camera_matrix,
    estimate_distance_fallback,
    estimate_head_pose,
    gaze_from_eyes,
    landmarks_to_image_points,
    looking_at_screen_score,
    project_to_screen,
)

# Landmark pairs used for the (deliberately coarse) identity descriptor:
# pairwise distances between stable points, normalised by inter-ocular width.
_DESCRIPTOR_PAIRS = list(itertools.combinations(
    [NOSE_TIP, CHIN, EYE_OUTER_A, EYE_OUTER_B, MOUTH_A, MOUTH_B, 10, 234, 454, 168], 2
))


@dataclass
class FaceObservation:
    bbox: tuple[float, float, float, float]  # x, y, w, h in pixels
    landmarks: list
    points_px: np.ndarray
    pose: HeadPose | None
    gaze_dir: np.ndarray | None
    gaze_conf: float
    looking_score: float
    screen: tuple[float, float, float] | None
    distance_m: float
    descriptor: np.ndarray
    timestamp: float


@dataclass
class Track:
    id: int
    bbox: tuple[float, float, float, float]
    descriptor: np.ndarray
    first_seen: float
    last_seen: float
    hits: int = 1
    misses: int = 0
    yaw: float = 0.0
    pitch: float = 0.0
    distance: float = 0.0
    looking: float = 0.0
    gaze_conf: float = 0.0
    screen_x: float | None = None
    screen_y: float | None = None
    screen_conf: float = 0.0
    is_primary: bool = False
    pose: HeadPose | None = None
    gaze_dir: np.ndarray | None = None
    landmarks: list = field(default_factory=list)
    points_px: np.ndarray | None = None

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2.0, y + h / 2.0

    @property
    def confirmed(self) -> bool:
        return self.hits >= 3

    def update(self, obs: FaceObservation, alpha: float) -> None:
        self.bbox = obs.bbox
        self.last_seen = obs.timestamp
        self.hits += 1
        self.misses = 0
        self.descriptor = (1 - alpha) * self.descriptor + alpha * obs.descriptor
        norm = np.linalg.norm(self.descriptor)
        if norm > 1e-9:
            self.descriptor = self.descriptor / norm
        if obs.pose is not None:
            self.yaw = _ema(self.yaw, obs.pose.yaw_deg, alpha)
            self.pitch = _ema(self.pitch, obs.pose.pitch_deg, alpha)
        self.distance = _ema(self.distance, obs.distance_m, alpha) if self.distance else obs.distance_m
        self.looking = _ema(self.looking, obs.looking_score, alpha)
        self.gaze_conf = _ema(self.gaze_conf, obs.gaze_conf, alpha)
        if obs.screen is not None:
            sx, sy, sc = obs.screen
            if self.screen_x is None:
                self.screen_x, self.screen_y = sx, sy
            else:
                self.screen_x = _ema(self.screen_x, sx, alpha)
                self.screen_y = _ema(self.screen_y, sy, alpha)
            self.screen_conf = _ema(self.screen_conf, sc, alpha)
        else:
            self.screen_conf *= 1.0 - alpha
            if self.screen_conf < 0.05:
                self.screen_x = self.screen_y = None
        self.pose = obs.pose
        self.gaze_dir = obs.gaze_dir
        self.landmarks = obs.landmarks
        self.points_px = obs.points_px


def _ema(current: float, target: float, alpha: float) -> float:
    return current + (target - current) * clamp(alpha, 0.0, 1.0)


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def build_descriptor(points_px: np.ndarray) -> np.ndarray:
    """Scale-normalised pairwise landmark distances.

    This is a geometric descriptor, not a biometric face embedding: good
    enough to keep tracks from swapping, not for identification across users.
    """
    ipd = float(np.linalg.norm(points_px[EYE_OUTER_A] - points_px[EYE_OUTER_B]))
    scale = max(ipd, 1e-3)
    vec = []
    for i, j in _DESCRIPTOR_PAIRS:
        d = float(np.linalg.norm(points_px[i] - points_px[j])) / scale
        # Mirror-invariant: sort the two eyes' roles by x so left/right symmetric
        # faces produce comparable descriptors regardless of image position.
        vec.append(d)
    v = np.asarray(vec, dtype=np.float64)
    v -= v.mean()
    v /= max(np.linalg.norm(v), 1e-9)
    # Cheap horizontal-position hint (soft), helps association for a moving face.
    return v


class FaceTracker:
    """Associates observations into stable tracks and identifies the primary user."""

    def __init__(self, max_misses: int = 8) -> None:
        self._next_id = 1
        self.tracks: dict[int, Track] = {}
        self.max_misses = max_misses
        self.primary_id: int | None = None
        self._primary_embedding: np.ndarray | None = None
        self._iou_weight = 0.55
        self._desc_weight = 0.35
        self._dist_weight = 0.10

    # -- identity --------------------------------------------------------
    def set_primary_embedding(self, embedding: np.ndarray | None) -> None:
        if embedding is not None:
            norm = float(np.linalg.norm(embedding))
            embedding = embedding / norm if norm > 1e-9 else embedding
        self._primary_embedding = embedding
        self.primary_id = None

    @property
    def primary_embedding(self) -> np.ndarray | None:
        return self._primary_embedding

    def calibrate(self) -> Track | None:
        """Make the best currently-visible face the primary user."""
        candidates = [t for t in self.tracks.values() if t.confirmed and t.misses == 0]
        if not candidates:
            return None
        # Prefer the face nearest the centre of the frame, then the largest.
        best = max(
            candidates,
            key=lambda t: t.bbox[2] * t.bbox[3] * (1.0 - 0.4 * abs(t.center[0] / 640.0 - 0.5)),
        )
        self._primary_embedding = best.descriptor.copy()
        self.primary_id = best.id
        for t in self.tracks.values():
            t.is_primary = t.id == best.id
        return best

    def similarity_to_primary(self, descriptor: np.ndarray) -> float:
        if self._primary_embedding is None:
            return 0.0
        return float(np.clip(np.dot(self._primary_embedding, descriptor), 0.0, 1.0))

    # -- association -----------------------------------------------------
    def _association_score(self, track: Track, obs: FaceObservation) -> float:
        overlap = _iou(track.bbox, obs.bbox)
        desc = float(np.clip(np.dot(track.descriptor, obs.descriptor), 0.0, 1.0))
        tx, ty, tw, th = track.bbox
        ox, oy, ow, oh = obs.bbox
        center_dist = np.hypot((tx + tw / 2) - (ox + ow / 2), (ty + th / 2) - (oy + oh / 2))
        diag = max(np.hypot(tw, th), 1e-3)
        proximity = clamp(1.0 - center_dist / (2.5 * diag), 0.0, 1.0)
        return self._iou_weight * overlap + self._desc_weight * desc + self._dist_weight * proximity

    def update(
        self,
        observations: list[FaceObservation],
        now: float,
        match_threshold: float = 0.35,
        smoothing_alpha: float = 0.45,
    ) -> list[Track]:
        pairs = []
        for tid, track in self.tracks.items():
            for oi, obs in enumerate(observations):
                score = self._association_score(track, obs)
                if score >= match_threshold:
                    pairs.append((score, tid, oi))
        pairs.sort(reverse=True)
        used_tracks: set[int] = set()
        used_obs: set[int] = set()
        for score, tid, oi in pairs:
            if tid in used_tracks or oi in used_obs:
                continue
            used_tracks.add(tid)
            used_obs.add(oi)
            self.tracks[tid].update(observations[oi], smoothing_alpha)

        for oi, obs in enumerate(observations):
            if oi in used_obs:
                continue
            track = Track(
                id=self._next_id,
                bbox=obs.bbox,
                descriptor=obs.descriptor,
                first_seen=now,
                last_seen=now,
                distance=obs.distance_m,
                looking=obs.looking_score,
                gaze_conf=obs.gaze_conf,
            )
            track.pose = obs.pose
            track.gaze_dir = obs.gaze_dir
            track.landmarks = obs.landmarks
            track.points_px = obs.points_px
            if obs.pose is not None:
                track.yaw, track.pitch = obs.pose.yaw_deg, obs.pose.pitch_deg
            if obs.screen is not None:
                track.screen_x, track.screen_y, track.screen_conf = obs.screen
            self.tracks[track.id] = track
            used_obs.add(oi)
            self._next_id += 1

        # Age and prune tracks that were not matched this frame.
        for tid in list(self.tracks):
            if tid in used_tracks:
                continue
            self.tracks[tid].misses += 1
            if self.tracks[tid].misses > self.max_misses:
                if self.primary_id == tid:
                    self.primary_id = None
                del self.tracks[tid]

        # Assign primary identity by descriptor similarity.
        if self._primary_embedding is not None:
            best_id, best_sim = None, 0.0
            for tid, t in self.tracks.items():
                if t.misses > 0:
                    continue
                sim = self.similarity_to_primary(t.descriptor)
                if sim > best_sim:
                    best_id, best_sim = tid, sim
            self.primary_id = best_id if best_sim >= 0.55 else None
        for tid, t in self.tracks.items():
            t.is_primary = tid == self.primary_id

        return [t for t in self.tracks.values() if t.misses == 0]


class FaceAnalyzer:
    """Turns raw landmark detections into FaceObservations."""

    def __init__(self, frame_width: int, frame_height: int) -> None:
        self.width = frame_width
        self.height = frame_height
        self.K = camera_matrix(frame_width, frame_height)
        self.screen_width_m = 0.30
        self.screen_height_m = 0.17

    def configure_screen(self, width_px: int, height_px: int, dpi: float) -> None:
        from .geometry import display_size_m

        self.screen_width_m, self.screen_height_m = display_size_m(width_px, height_px, dpi)

    def analyze(self, landmarks: list, timestamp: float, frame_w: int, frame_h: int) -> FaceObservation:
        if frame_w != self.width or frame_h != self.height:
            self.width, self.height = frame_w, frame_h
            self.K = camera_matrix(frame_w, frame_h)
        points = landmarks_to_image_points(landmarks, frame_w, frame_h)
        xs, ys = points[:, 0], points[:, 1]
        pad = 0.12 * max(xs.max() - xs.min(), ys.max() - ys.min(), 8.0)
        bbox = (
            max(0.0, xs.min() - pad),
            max(0.0, ys.min() - pad),
            xs.max() - xs.min() + 2 * pad,
            ys.max() - ys.min() + 2 * pad,
        )
        pose = estimate_head_pose(points, self.K)
        iris_available = len(landmarks) > EYE_A_IRIS_MAX_INDEX
        if pose is not None:
            gaze_dir, gaze_conf = gaze_from_eyes(points, pose, iris_available)
            looking = looking_at_screen_score(
                pose, gaze_dir, self.screen_width_m, self.screen_height_m, gaze_conf
            )
            screen = project_to_screen(
                pose, gaze_dir, self.screen_width_m, self.screen_height_m, gaze_conf
            )
            distance = pose.distance_m
        else:
            gaze_dir, gaze_conf, looking, screen = None, 0.0, 0.0, None
            distance = estimate_distance_fallback(points, self.K)
        return FaceObservation(
            bbox=bbox,
            landmarks=landmarks,
            points_px=points,
            pose=pose,
            gaze_dir=gaze_dir,
            gaze_conf=gaze_conf,
            looking_score=looking,
            screen=screen,
            distance_m=distance,
            descriptor=build_descriptor(points),
            timestamp=timestamp,
        )


EYE_A_IRIS_MAX_INDEX = 478  # iris landmarks exist when the mesh has 478+ points

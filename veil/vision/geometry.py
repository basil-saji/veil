"""Geometric helpers for head pose, approximate gaze and screen projection.

All functions are pure (numpy in, numpy out) so they can be unit tested
without a webcam.  Coordinates follow the OpenCV camera convention:
x right, y down, z forward into the scene, camera at the origin.

The webcam sits at the top-centre of the display, so the display plane is
approximately the camera's z=0 plane, with the screen extending below the
camera (positive y) and +/- half its width to either side (x).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# MediaPipe Face Mesh landmark indices used for pose and gaze.
NOSE_TIP = 1
CHIN = 152
EYE_OUTER_A = 33      # appears on the image left for a frontal face
EYE_OUTER_B = 263     # appears on the image right
MOUTH_A = 61
MOUTH_B = 291
# Eye sockets (inner/outer/top/bottom) and iris centres.
EYE_A = {"inner": 133, "outer": 33, "top": 159, "bottom": 145, "iris": 468}
EYE_B = {"inner": 362, "outer": 263, "top": 386, "bottom": 374, "iris": 473}

# Generic adult face model in millimetres.  Nose tip is the origin, the face
# plane sits at z=0 and the nose protrudes toward the camera (negative z).
_FACE_MODEL_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],           # nose tip
        [0.0, 63.6, 12.5],         # chin
        [-43.3, -32.7, 26.0],      # eye outer, image left
        [43.3, -32.7, 26.0],       # eye outer, image right
        [-28.9, 28.9, 24.1],       # mouth corner, image left
        [28.9, 28.9, 24.1],        # mouth corner, image right
    ],
    dtype=np.float64,
)
_MODEL_INDEX = (NOSE_TIP, CHIN, EYE_OUTER_A, EYE_OUTER_B, MOUTH_A, MOUTH_B)

# Average interpupillary distance in metres, used for the bbox fallback.
_AVG_IPD_M = 0.063


@dataclass(frozen=True)
class HeadPose:
    """Head orientation and position in camera coordinates."""

    rvec: np.ndarray
    tvec: np.ndarray          # mm, camera coords
    forward: np.ndarray      # unit vector the face is pointing along
    yaw_deg: float           # + = turned toward image right
    pitch_deg: float         # + = looking down
    roll_deg: float
    distance_m: float
    reprojection_error_px: float

    @property
    def position_mm(self) -> np.ndarray:
        return self.tvec


def camera_matrix(width: int, height: int, hfov_deg: float = 60.0) -> np.ndarray:
    """Approximate pinhole intrinsics for a webcam of the given size."""
    focal = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def landmarks_to_image_points(landmarks, width: int, height: int) -> np.ndarray:
    """Convert MediaPipe normalised landmarks to pixel coordinates (Nx2)."""
    pts = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float64)
    pts[:, 0] *= width
    pts[:, 1] *= height
    return pts


def estimate_head_pose(points_px: np.ndarray, K: np.ndarray) -> HeadPose | None:
    """Run solvePnP on six stable landmarks to recover head pose.

    A frontal face is nearly planar, which gives solvePnP multiple valid
    solutions (including a mirrored one behind the camera).  We enumerate the
    candidates and keep the one that is in front of the camera and oriented
    toward it, with the lowest reprojection error.
    """
    import cv2

    image_points = points_px[list(_MODEL_INDEX)].astype(np.float64)
    try:
        count, rvecs, tvecs, errors = cv2.solvePnPGeneric(
            _FACE_MODEL_POINTS, image_points, K, None, flags=cv2.SOLVEPNP_SQPNP
        )
    except cv2.error:
        count = 0
    if count == 0:
        ok, rvec, tvec = cv2.solvePnP(_FACE_MODEL_POINTS, image_points, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        candidates = ([(rvec, tvec)])
    else:
        candidates = list(zip(rvecs, tvecs))

    best = None
    best_err = float("inf")
    for rvec, tvec in candidates:
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(tvec)) or tvec[2] <= 50.0:
            continue
        R, _ = cv2.Rodrigues(rvec)
        forward = R @ np.array([0.0, 0.0, -1.0])
        if forward[2] > 0.2:
            continue  # facing away from the camera
        projected, _ = cv2.projectPoints(_FACE_MODEL_POINTS, rvec, tvec, K, None)
        err = float(np.mean(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)))
        if err < best_err:
            best_err = err
            best = (rvec, tvec, R, forward)
    if best is None:
        return None
    rvec, tvec, R, forward = best
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        return None
    forward = forward / norm

    yaw = math.degrees(math.atan2(forward[0], -forward[2]))
    pitch = math.degrees(math.asin(float(np.clip(forward[1], -1.0, 1.0))))
    # Roll: angle of the eye line in the face plane relative to horizontal.
    eye_vec = points_px[EYE_OUTER_B][:2] - points_px[EYE_OUTER_A][:2]
    roll = math.degrees(math.atan2(float(eye_vec[1]), float(eye_vec[0])))

    distance_m = float(np.linalg.norm(tvec)) / 1000.0
    return HeadPose(
        rvec=rvec,
        tvec=tvec,
        forward=forward,
        yaw_deg=yaw,
        pitch_deg=pitch,
        roll_deg=roll,
        distance_m=distance_m,
        reprojection_error_px=best_err,
    )


def estimate_distance_fallback(points_px: np.ndarray, K: np.ndarray) -> float:
    """Estimate face distance from inter-ocular pixel distance when PnP fails."""
    ipd_px = float(np.linalg.norm(points_px[EYE_OUTER_A] - points_px[EYE_OUTER_B]))
    focal = float(K[0, 0])
    if ipd_px < 1e-3:
        return 0.0
    return float(focal * _AVG_IPD_M / max(ipd_px, 1e-3))


def apparent_scale_distance(face_width_px: float, reference_width_px: float, reference_distance_m: float) -> float:
    """Distance implied by apparent face size relative to a reference face.

    Adult faces have roughly the same physical width, so a face appearing half
    as wide as the reference is about twice as far from the camera.  This is an
    independent estimate from PnP depth and is far more stable when the
    observer stands next to the user (perspective makes them look the same
    size).  Returns ``inf`` when no reference is available.
    """
    if face_width_px <= 1.0 or reference_width_px <= 1.0 or reference_distance_m <= 0.05:
        return float("inf")
    return float(reference_distance_m * reference_width_px / face_width_px)


def observer_proximity(
    distance_m: float,
    reference_distance_m: float = 0.55,
    face_width_px: float = 0.0,
    reference_width_px: float = 0.0,
) -> float:
    """Non-linear 0..1 proximity of an observer to the primary user.

    Two independent distance cues are combined conservatively - the *closer*
    one wins - so a face that looks as large as the user's counts as near
    even when metric depth is noisy, and a far, small face counts as far even
    if PnP underestimates.  The falloff is quadratic around the user's own
    distance rather than linear in absolute metres.
    """
    d_apparent = apparent_scale_distance(face_width_px, reference_width_px, reference_distance_m)
    d_eff = min(distance_m, d_apparent) if math.isfinite(d_apparent) else distance_m
    if d_eff <= 0.0:
        return 1.0
    gap = max(0.0, d_eff - reference_distance_m)
    return float(1.0 / (1.0 + (gap / 0.55) ** 2))


def gaze_from_eyes(points_px: np.ndarray, pose: HeadPose, iris_available: bool) -> tuple[np.ndarray, float]:
    """Approximate gaze direction in camera coordinates.

    Combines head orientation with iris offset inside the eye socket.  This is
    deliberately coarse: iris landmarks give a few tens of pixels of signal and
    cannot resolve where on a screen a person is looking.  It is used to decide
    *whether* an observer is plausibly looking toward the display and to nudge
    the projected region, not as accurate eye tracking.

    Returns (unit direction, confidence 0..1).
    """
    import cv2

    R, _ = cv2.Rodrigues(pose.rvec)
    offsets = []
    openness = []
    for eye in (EYE_A, EYE_B):
        inner = points_px[eye["inner"]]
        outer = points_px[eye["outer"]]
        top = points_px[eye["top"]]
        bottom = points_px[eye["bottom"]]
        width = max(float(np.linalg.norm(outer - inner)), 1e-3)
        height = max(float(np.linalg.norm(top - bottom)), 1e-3)
        openness.append(height / width)
        if iris_available:
            iris = points_px[eye["iris"]]
            center = (inner + outer) / 2.0
            dx = float(np.clip((iris[0] - center[0]) / (width / 2.0), -1.0, 1.0))
            dy = float(np.clip((iris[1] - center[1]) / (height / 2.0), -1.0, 1.0))
            offsets.append((dx, dy))

    if offsets:
        ex = float(np.mean([o[0] for o in offsets]))
        ey = float(np.mean([o[1] for o in offsets]))
    else:
        ex = ey = 0.0

    # Iris offset maps to at most ~28 degrees of eye rotation.
    max_angle = math.radians(28.0)
    local = np.array([math.tan(ex * max_angle), math.tan(ey * max_angle), -1.0])
    local /= np.linalg.norm(local)
    direction = R @ local
    direction /= max(np.linalg.norm(direction), 1e-9)

    eye_open = float(np.clip(np.mean(openness) / 0.28, 0.0, 1.0))
    confidence = 0.35
    if iris_available:
        confidence += 0.35
    confidence += 0.3 * eye_open
    if pose.reprojection_error_px > 25:
        confidence *= 0.5
    return direction, float(np.clip(confidence, 0.0, 1.0))


def looking_at_screen_score(
    pose: HeadPose,
    gaze_dir: np.ndarray,
    screen_width_m: float,
    screen_height_m: float,
    gaze_confidence: float,
) -> float:
    """How strongly the observer's attention is directed at the display (0..1).

    The display centre is at (0, screen_height_m/2, 0) in camera coordinates.
    We measure the angle between the gaze vector and the direction from the
    observer's face to that point.  Head direction and gaze direction are
    blended by their reliability.
    """
    face_pos = pose.tvec / 1000.0
    screen_center = np.array([0.0, screen_height_m / 2.0, 0.0])
    to_screen = screen_center - face_pos
    dist = float(np.linalg.norm(to_screen))
    if dist < 1e-6:
        return 0.0
    to_screen /= dist

    head_angle = angle_between(pose.forward, to_screen)
    gaze_angle = angle_between(gaze_dir, to_screen)

    # Weight the (noisier) iris-based gaze by its confidence.
    w = 0.35 + 0.5 * gaze_confidence
    blended = (1.0 - w) * head_angle + w * gaze_angle

    # Full credit within 12 degrees, zero beyond 45 degrees.
    score = 1.0 - smoothstep(12.0, 45.0, math.degrees(blended))
    return float(np.clip(score, 0.0, 1.0))


def project_to_screen(
    pose: HeadPose,
    gaze_dir: np.ndarray,
    screen_width_m: float,
    screen_height_m: float,
    gaze_confidence: float,
) -> tuple[float, float, float] | None:
    """Project the gaze ray onto the display plane.

    Returns (screen_x_fraction, screen_y_fraction, confidence) where fractions
    are 0..1 across the display, or None when the ray does not hit the display
    half-space in a plausible way.
    """
    eye_pos = pose.tvec / 1000.0
    # Eye centre sits slightly above the nose tip: shift up by 3 cm.
    eye_pos = eye_pos + np.array([0.0, -0.03, 0.0])

    g = gaze_dir
    if g[2] > -0.08:
        return None  # pointing away from the screen plane
    t = -eye_pos[2] / g[2]
    if not math.isfinite(t) or t <= 0 or t > 8.0:
        return None
    hit = eye_pos + t * g
    # Camera coordinates: +x is image-right, which is the *user's left* when
    # facing the display. Convert the hit point to a display fraction measured
    # left-to-right from the user's perspective.
    fx = 0.5 - hit[0] / max(screen_width_m, 1e-3)
    fy = hit[1] / max(screen_height_m, 1e-3)
    # Allow some margin outside the display before rejecting.
    if not (-0.35 <= fx <= 1.35 and -0.35 <= fy <= 1.35):
        return None

    # Confidence falls with distance, oblique gaze and poor iris signal.
    distance_penalty = float(np.clip(1.0 - (t - 0.5) / 2.5, 0.15, 1.0))
    obliqueness = float(np.clip(-g[2], 0.0, 1.0))
    conf = gaze_confidence * distance_penalty * (0.4 + 0.6 * obliqueness)
    return float(np.clip(fx, 0.0, 1.0)), float(np.clip(fy, 0.0, 1.0)), float(np.clip(conf, 0.0, 1.0))


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in radians between two vectors."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return math.acos(cos)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 0.0 if x < edge0 else 1.0
    t = float(np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def display_size_m(width_px: int, height_px: int, dpi: float) -> tuple[float, float]:
    """Physical display size in metres from pixel size and DPI."""
    dpi = dpi if dpi and dpi > 20 else 96.0
    w_in = width_px / dpi
    h_in = height_px / dpi
    return w_in * 0.0254, h_in * 0.0254


def observer_side(x_fraction: float) -> str:
    """Classify the observer's horizontal position on screen."""
    if x_fraction < 0.4:
        return "left"
    if x_fraction > 0.6:
        return "right"
    return "center"

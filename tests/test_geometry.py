"""Head pose, gaze and screen projection tests using synthetic geometry."""

from __future__ import annotations

import math

import numpy as np
import pytest

from veil.vision.geometry import (
    HeadPose,
    angle_between,
    apparent_scale_distance,
    camera_matrix,
    display_size_m,
    estimate_distance_fallback,
    estimate_head_pose,
    gaze_from_eyes,
    landmarks_to_image_points,
    looking_at_screen_score,
    observer_proximity,
    observer_side,
    project_to_screen,
    smoothstep,
)


def test_camera_matrix_centres_principal_point():
    K = camera_matrix(640, 480)
    assert K[0, 2] == 320
    assert K[1, 2] == 240
    assert K[0, 0] > 0


def test_head_pose_frontal_face_is_plausible(landmarks, intrinsics):
    pts = landmarks_to_image_points(landmarks, 640, 480)
    pose = estimate_head_pose(pts, intrinsics)
    assert pose is not None
    # Synthetic landmark proportions are not a real face, so only sanity-check
    # that the solution is physically coherent and in front of the camera.
    assert abs(pose.yaw_deg) < 35
    assert abs(pose.pitch_deg) < 45
    assert pose.tvec[2] > 0
    assert 0.2 < pose.distance_m < 2.0
    assert pose.reprojection_error_px < 20.0


def test_head_pose_tracks_face_position(landmarks, intrinsics):
    pts = landmarks_to_image_points(landmarks, 640, 480)
    shifted = pts.copy()
    shifted[:, 0] += 100  # move the face right in the image
    pose_left = estimate_head_pose(pts, intrinsics)
    pose_right = estimate_head_pose(shifted, intrinsics)
    assert pose_left is not None and pose_right is not None
    assert pose_right.tvec[0] > pose_left.tvec[0]
    # A face standing to the right of the camera must turn left to face it.
    assert pose_right.yaw_deg < pose_left.yaw_deg


def test_gaze_towards_screen_for_frontal_face(landmarks, intrinsics):
    pts = landmarks_to_image_points(landmarks, 640, 480)
    pose = estimate_head_pose(pts, intrinsics)
    gaze, conf = gaze_from_eyes(pts, pose, iris_available=True)
    assert 0.0 <= conf <= 1.0
    score = looking_at_screen_score(pose, gaze, 0.3, 0.17, conf)
    assert 0.0 <= score <= 1.0


def test_projection_hits_screen_fractions(landmarks, intrinsics):
    pts = landmarks_to_image_points(landmarks, 640, 480)
    pose = estimate_head_pose(pts, intrinsics)
    gaze, conf = gaze_from_eyes(pts, pose, iris_available=True)
    hit = project_to_screen(pose, gaze, 0.3, 0.17, conf)
    if hit is not None:
        fx, fy, c = hit
        assert 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0
        assert 0.0 <= c <= 1.0


def test_projection_none_when_gaze_points_away():
    pose = HeadPose(
        rvec=np.zeros(3), tvec=np.array([0.0, 0.0, 500.0]),
        forward=np.array([0.0, 0.0, 1.0]), yaw_deg=180.0, pitch_deg=0.0, roll_deg=0.0,
        distance_m=0.5, reprojection_error_px=2.0,
    )
    gaze = np.array([0.0, 0.0, 1.0])  # away from the screen
    assert project_to_screen(pose, gaze, 0.3, 0.17, 0.8) is None


def test_distance_fallback_decreases_with_face_size(landmarks, intrinsics):
    pts = landmarks_to_image_points(landmarks, 640, 480)
    near = estimate_distance_fallback(pts, intrinsics)
    small = pts.copy()
    # Shrink around the eye midpoint to simulate a farther face.
    mid = (small[33] + small[263]) / 2
    small = mid + (small - mid) * 0.5
    far = estimate_distance_fallback(small, intrinsics)
    assert far > near


def test_angle_between_basic():
    assert angle_between(np.array([1.0, 0, 0]), np.array([1.0, 0, 0])) == pytest.approx(0.0)
    assert angle_between(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])) == pytest.approx(math.pi / 2)
    assert angle_between(np.zeros(3), np.array([0, 1.0, 0])) == 0.0


def test_smoothstep_edges():
    assert smoothstep(0, 1, -1) == 0.0
    assert smoothstep(0, 1, 2) == 1.0
    assert smoothstep(0, 1, 0.5) == pytest.approx(0.5)
    assert smoothstep(1, 1, 0.5) == 0.0
    assert smoothstep(1, 1, 2) == 1.0


def test_display_size_metres():
    w, h = display_size_m(1920, 1080, 96)
    assert w == pytest.approx(0.508, abs=0.01)
    assert h == pytest.approx(0.286, abs=0.01)
    # DPI fallback for nonsense values.
    w2, h2 = display_size_m(1920, 1080, 0)
    assert w2 == pytest.approx(w)


def test_observer_side_classification():
    assert observer_side(0.1) == "left"
    assert observer_side(0.5) == "center"
    assert observer_side(0.9) == "right"


def test_apparent_scale_distance_inverts_with_size():
    # Half as wide -> twice as far.
    assert apparent_scale_distance(60.0, 120.0, 0.6) == pytest.approx(1.2)
    assert apparent_scale_distance(120.0, 120.0, 0.6) == pytest.approx(0.6)
    # No reference face -> unknown distance.
    assert math.isinf(apparent_scale_distance(60.0, 0.0, 0.6))
    assert math.isinf(apparent_scale_distance(0.0, 120.0, 0.6))


def test_proximity_is_maximal_at_user_distance():
    assert observer_proximity(0.6, 0.6, 120.0, 120.0) == pytest.approx(1.0)
    # Closer than the user is still maximally dangerous.
    assert observer_proximity(0.3, 0.6, 160.0, 120.0) == pytest.approx(1.0)


def test_proximity_decays_quadratically_not_linearly():
    near = observer_proximity(1.0, 0.55)
    mid = observer_proximity(1.5, 0.55)
    far = observer_proximity(2.5, 0.55)
    assert near > mid > far
    # Quadratic falloff: at twice the gap the score is roughly a quarter.
    gap1 = observer_proximity(0.55 + 0.55, 0.55)
    gap2 = observer_proximity(0.55 + 1.10, 0.55)
    assert gap1 == pytest.approx(0.5, abs=0.01)
    assert gap2 == pytest.approx(0.2, abs=0.01)


def test_proximity_trusts_apparent_size_over_noisy_depth():
    # PnP claims 2 m, but the face is as wide as the user's at 0.6 m -> near.
    by_size = observer_proximity(2.0, 0.6, 120.0, 120.0)
    by_depth = observer_proximity(2.0, 0.6)
    assert by_size > by_depth
    assert by_size == pytest.approx(1.0)


def test_proximity_far_small_face_stays_low():
    # A face a third of the user's width implies ~3x their distance: clearly far.
    assert observer_proximity(2.0, 0.6, 40.0, 120.0) < 0.2
    # Half the width is ~2x the distance: moderate, not maximal.
    moderate = observer_proximity(2.0, 0.6, 60.0, 120.0)
    assert 0.3 < moderate < 0.6


def test_proximity_without_reference_uses_depth():
    assert observer_proximity(0.55, 0.55) == pytest.approx(1.0)
    assert observer_proximity(3.0, 0.55) < 0.1

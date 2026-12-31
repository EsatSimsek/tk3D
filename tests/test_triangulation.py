from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.data_structures import CameraCalibration
from tests.synthetic_data import build_synthetic_calibrations, build_synthetic_world_sequence, project_world_sequence
from src.triangulation import stack_triangulated, triangulate_frame

def test_triangulate_frame_recovers_synthetic_world_points() -> None:
    calibrations = build_synthetic_calibrations()
    world = build_synthetic_world_sequence(frame_count=1, valid_joint_count=10)
    projected = project_world_sequence(world, calibrations)

    pose = triangulate_frame(
        frame_idx=0,
        poses_by_camera=projected[0],
        calibrations=calibrations,
        min_views=2,
    )

    np.testing.assert_allclose(pose.keypoints_3d_world[:10], world[0, :10], atol=1e-6)
    assert np.all(pose.used_cameras[:10] == 3)
    assert np.nanmax(pose.reprojection_error[:10]) < 1e-6
    assert np.nanmax(pose.triangulation_score[:10]) <= 0.95
    assert np.nanmin(pose.triangulation_score[:10]) > 0.0

def test_stack_triangulated_handles_empty_input() -> None:
    arrays = stack_triangulated([])

    assert arrays["keypoints_3d_world"].shape == (0, 133, 3)
    assert arrays["triangulation_score"].shape == (0, 133)
    assert arrays["reprojection_error"].shape == (0, 133)
    assert arrays["used_cameras"].shape == (0, 133)
    assert arrays["frame_idx"].shape == (0,)


def test_robust_triangulation_rejects_one_bad_camera_observation() -> None:
    calibrations = build_synthetic_calibrations()
    world = build_synthetic_world_sequence(frame_count=1, valid_joint_count=1)
    projected = project_world_sequence(world, calibrations)
    bad_pose = projected[0]["cam_side"]
    bad_pose.keypoints_xy[0] += np.array([400.0, -300.0])

    pose = triangulate_frame(0, projected[0], calibrations, min_views=2, max_reprojection_error_px=10.0)

    np.testing.assert_allclose(pose.keypoints_3d_world[0], world[0, 0], atol=1e-5)
    assert pose.used_cameras[0] == 2
    assert pose.reprojection_error[0] < 1e-5


@pytest.mark.parametrize(("aside_m", "found"), [(0.02, False), (0.2, True)])
def test_two_cameras_that_face_each_other_do_not_place_a_point_on_the_line_between_them(aside_m, found) -> None:
    """Both see the point along one line, as two cameras side by side see a far one; the pixel error stays small."""
    world = np.full((1, 133, 3), np.nan)
    world[0, 0] = [aside_m, 0.0, 0.3]
    intrinsic = np.array([[1370.0, 0.0, 960.0], [0.0, 1370.0, 540.0], [0.0, 0.0, 1.0]])
    cameras = {}
    for name, turn, distance in (("front", 0.0, 4.0), ("back", np.pi, 4.0), ("side", np.pi / 2, 4.0)):
        rotation = cv2.Rodrigues(np.array([0.0, turn, 0.0]))[0]
        translation = np.array([0.0, 0.0, distance])
        cameras[name] = CameraCalibration(
            name, (1920, 1080), intrinsic, np.zeros(5), np.array([0.0, turn, 0.0]), translation, intrinsic @ np.c_[rotation, translation]
        )
    poses = project_world_sequence(world, cameras)[0]
    pair = {name: poses[name] for name in ("front", "back")}

    assert triangulate_frame(0, pair, cameras).used_cameras[0] == (2 if found else 0)
    third = triangulate_frame(0, poses, cameras)  # a third camera from the side tells the distance
    np.testing.assert_allclose(third.keypoints_3d_world[0], world[0, 0], atol=1e-5)


def test_triangulation_honors_minimum_keypoint_score() -> None:
    calibrations = build_synthetic_calibrations()
    world = build_synthetic_world_sequence(frame_count=1, valid_joint_count=1)
    projected = project_world_sequence(world, calibrations)
    projected[0]["cam_front"].scores[0] = 0.2
    projected[0]["cam_back"].scores[0] = 0.2

    pose = triangulate_frame(
        0,
        projected[0],
        calibrations,
        min_views=2,
        min_keypoint_score=0.5,
    )

    assert pose.used_cameras[0] == 0
    assert np.all(np.isnan(pose.keypoints_3d_world[0]))


def test_frames_on_several_cores_give_the_same_result_as_one_by_one() -> None:
    from src.triangulation import PARALLEL_MIN_FRAMES, triangulate_frames

    calibrations = build_synthetic_calibrations()
    world = build_synthetic_world_sequence(frame_count=PARALLEL_MIN_FRAMES + 4, valid_joint_count=17)
    rng = np.random.default_rng(4)
    projected = project_world_sequence(world, calibrations)
    for poses in projected.values():
        for pose in poses.values():
            pose.keypoints_xy += rng.normal(0.0, 0.7, pose.keypoints_xy.shape)
    frames = list(projected.items())
    options = {"min_views": 2, "min_keypoint_score": 0.0, "max_reprojection_error_px": 25.0, "max_hypotheses": 16}
    alone = [triangulate_frame(frame_idx=index, poses_by_camera=poses, calibrations=calibrations, **options)
             for index, poses in frames]
    together = triangulate_frames(frames, calibrations, workers=3, **options)
    assert [pose.frame_idx for pose in together] == list(range(len(frames)))
    for first, second in zip(alone, together, strict=True):
        for name in ("keypoints_3d_world", "triangulation_score", "reprojection_error", "used_cameras"):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name))

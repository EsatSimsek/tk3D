"""Limits in pixels mean the same error of direction in every phone, also when the phones differ."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.calibration_refinement import calibration_consistency_report, consistency_limits, rotate_about_centre
from src.config_validation import validate_model_config
from src.data_structures import CameraCalibration, PersonPose2D
from src.multiview_pose_optimization import optimization_config_from_mapping, optimize_body_sequence
from src.pixel_limits import REFERENCE_ERROR_KEY, REFERENCE_FOCAL_PX, errors_for_limits, focal_ratio
from src.triangulation import reprojection_errors, stack_triangulated, triangulate_frame
from tests.test_multiview_pose_optimization import _rigid_body_sequence

MODEL = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "model_config.yaml").read_text(encoding="utf-8"))
CORNERS = {"p1": -45.0, "p2": 45.0, "p3": 135.0, "p4": -135.0}
SAME = dict.fromkeys(CORNERS, 1.0)
# A 720p camera, two 1080p phones with different lenses and one that films in 4K.
MIXED = {"p1": 1.42, "p2": 1.0, "p3": 2.85, "p4": 1.51}
FRAMES = 16


def _camera(name: str, ratio: float) -> CameraCalibration:
    """Five metres from the athlete of ``_rigid_body_sequence``, whose y axis points up."""
    angle = np.radians(CORNERS[name])
    centre = np.array([5.0 * np.sin(angle), 1.5, 3.0 - 5.0 * np.cos(angle)])
    forward = np.array([0.0, 1.0, 3.0]) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    rotation = np.stack([right, -np.cross(forward, right), forward])
    if np.linalg.det(rotation) < 0:
        rotation[0] *= -1.0
    intrinsic = np.diag([ratio * REFERENCE_FOCAL_PX, ratio * REFERENCE_FOCAL_PX, 1.0])
    intrinsic[:2, 2] = 640.0 * ratio, 360.0 * ratio
    translation = -rotation @ centre
    return CameraCalibration(
        name, (int(1280 * ratio), int(720 * ratio)), intrinsic, np.zeros(5), cv2.Rodrigues(rotation)[0].reshape(-1), translation,
        intrinsic @ np.c_[rotation, translation],
    )  # fmt: skip


def _scene(ratios: dict[str, float]) -> tuple[dict[str, CameraCalibration], dict[int, dict[str, PersonPose2D]]]:
    """The same athlete with the same errors of direction, whatever the phones are."""
    cameras = {name: _camera(name, ratio) for name, ratio in ratios.items()}
    world = _rigid_body_sequence(FRAMES)
    poses: dict[int, dict[str, PersonPose2D]] = {frame: {} for frame in range(FRAMES)}
    for number, (name, camera) in enumerate(cameras.items()):
        rng = np.random.default_rng(number)
        for frame in range(FRAMES):
            seen = np.c_[world[frame], np.ones(133)] @ camera.projection_matrix.T
            error = rng.normal(0.0, 6.0, (133, 2))
            error[rng.random(133) < 0.1] *= 6.0  # now and then the model takes another place for the joint
            points = seen[:, :2] / seen[:, 2:] + error * ratios[name]
            valid = np.isfinite(points).all(axis=1)
            poses[frame][name] = PersonPose2D(name, frame, points, np.where(valid, 0.9, 0.0), valid)
    return cameras, poses


def _triangulated(cameras: dict, poses: dict) -> dict[str, np.ndarray]:
    settings = MODEL["triangulation"]
    names = ("max_reprojection_error_px", "score_error_scale_px", "min_keypoint_score")
    return stack_triangulated([
        triangulate_frame(frame, by_camera, cameras, **{name: settings[name] for name in names}) for frame, by_camera in poses.items()
    ])  # fmt: skip


def test_mixed_phones_give_the_3d_points_and_scores_of_equal_ones() -> None:
    equal, mixed = _triangulated(*_scene(SAME)), _triangulated(*_scene(MIXED))
    seen = np.isfinite(equal["keypoints_3d_world"][:, :17]).all(axis=2)
    assert 0.5 < seen.mean()
    assert np.any(equal["used_cameras"][:, :17] < 4), "the limit must have something to reject"
    np.testing.assert_array_equal(mixed["used_cameras"], equal["used_cameras"])
    np.testing.assert_allclose(mixed["keypoints_3d_world"], equal["keypoints_3d_world"], atol=1e-5)
    np.testing.assert_allclose(mixed["triangulation_score"], equal["triangulation_score"], atol=1e-6)
    np.testing.assert_allclose(mixed[REFERENCE_ERROR_KEY], equal[REFERENCE_ERROR_KEY], atol=1e-4)
    # With the reference focal length nothing is converted; otherwise the plain pixels are those of the phones.
    np.testing.assert_array_equal(equal["reprojection_error"], equal[REFERENCE_ERROR_KEY])
    assert np.nanmedian(mixed["reprojection_error"][:, :17] / equal["reprojection_error"][:, :17]) > 1.3


def test_mixed_phones_give_the_global_optimization_of_equal_ones() -> None:
    results = []
    for ratios in (SAME, MIXED):
        cameras, poses = _scene(ratios)
        arrays = _triangulated(cameras, poses)
        points = arrays["keypoints_3d_world"]
        results.append(optimize_body_sequence(
            points, np.isfinite(points).all(axis=2), arrays["triangulation_score"], arrays["frame_idx"], np.arange(FRAMES) / 60.0,
            poses, cameras, np.eye(4), optimization_config_from_mapping(MODEL["global_optimization"]),
            used_camera_ids=arrays["used_camera_ids"],
        ))  # fmt: skip
    equal, mixed = results
    assert equal.applied == mixed.applied
    assert mixed.camera_weights == pytest.approx(equal.camera_weights, abs=1e-3)
    np.testing.assert_allclose(mixed.keypoints_3d[:, :17], equal.keypoints_3d[:, :17], atol=2e-4)
    np.testing.assert_allclose(mixed.body_reference_error_px, equal.body_reference_error_px, atol=0.05)
    assert np.nanmedian(mixed.body_reprojection_error_px / equal.body_reprojection_error_px) > 1.3


WRIST = 9


@pytest.mark.parametrize("aside_px", [30.0, 60.0, 200.0])
def test_a_camera_that_triangulation_put_aside_does_not_count_in_the_error_of_the_point(aside_px) -> None:
    """One phone takes the wrist for something else. The rules see the error of the cameras that found the point."""
    cameras = {name: _camera(name, ratio) for name, ratio in MIXED.items()}
    world = _rigid_body_sequence(FRAMES)
    poses: dict[int, dict[str, PersonPose2D]] = {frame: {} for frame in range(FRAMES)}
    for number, (name, camera) in enumerate(cameras.items()):
        rng = np.random.default_rng(number)
        for frame in range(FRAMES):
            seen = np.c_[world[frame], np.ones(133)] @ camera.projection_matrix.T
            points = seen[:, :2] / seen[:, 2:] + rng.normal(0.0, 1.0, (133, 2)) * MIXED[name]
            if name == "p3" and 5 <= frame < 11:
                points[WRIST] += np.array([0.8, 0.6]) * (aside_px + 25.0) * MIXED[name]
            valid = np.isfinite(points).all(axis=1)
            poses[frame][name] = PersonPose2D(name, frame, points, np.where(valid, 0.9, 0.0), valid)
    arrays = _triangulated(cameras, poses)
    others = ("p1", "p2", "p4")
    assert [arrays["used_camera_ids"][frame][WRIST] for frame in (4, 5, 10, 11)] == [tuple(MIXED), others, others, tuple(MIXED)]

    points = arrays["keypoints_3d_world"]
    result = optimize_body_sequence(
        points, np.isfinite(points).all(axis=2), arrays["triangulation_score"], arrays["frame_idx"], np.arange(FRAMES) / 60.0,
        poses, cameras, np.eye(4), optimization_config_from_mapping(MODEL["global_optimization"]),
        used_camera_ids=arrays["used_camera_ids"],
    )  # fmt: skip
    assert result.applied
    for frame in range(FRAMES):
        names = arrays["used_camera_ids"][frame][WRIST]
        own = reprojection_errors(
            result.keypoints_3d[frame, WRIST],
            [poses[frame][name].keypoints_xy[WRIST] for name in names],
            [cameras[name].projection_matrix for name in names],
        )
        # At the final point, not at the one before: a point that was pulled away from its cameras shows it.
        assert result.body_reprojection_error_px[frame, WRIST] == pytest.approx(own.mean())
        assert result.body_reference_error_px[frame, WRIST] == pytest.approx(np.mean([error / MIXED[n] for error, n in zip(own, names, strict=True)]))
    assert np.max(result.body_reference_error_px[5:11, WRIST]) < 8.0, "the limit of the rules"


def test_a_point_pulled_away_from_its_cameras_keeps_its_large_error() -> None:
    cameras, poses = _scene(SAME)
    arrays = _triangulated(cameras, poses)
    points = arrays["keypoints_3d_world"].copy()
    points[:, WRIST] += [0.12, 0.0, 0.0]  # no better place is found when the points may not move
    result = optimize_body_sequence(
        points, np.isfinite(points).all(axis=2), arrays["triangulation_score"], arrays["frame_idx"], np.arange(FRAMES) / 60.0,
        poses, cameras, np.eye(4), optimization_config_from_mapping(MODEL["global_optimization"] | {"max_p95_correction_m": 1e-9}),
        used_camera_ids=arrays["used_camera_ids"],
    )  # fmt: skip
    assert not result.applied
    assert np.nanmin(result.body_reference_error_px[:, WRIST]) > 8.0


@pytest.mark.parametrize("ratios", [SAME, MIXED, dict.fromkeys(CORNERS, 1.42), dict.fromkeys(CORNERS, 2.85)])
def test_a_sound_recording_passes_and_every_turned_phone_is_caught(ratios) -> None:
    cameras, poses = _scene(ratios)
    limits = consistency_limits(MODEL) | {"min_correspondences": 50}

    report = calibration_consistency_report(poses, cameras, **limits)
    assert report["passed"] and all(pair["evaluated"] for pair in report["pairs"])
    for pair in report["pairs"]:
        assert pair["limit_px"] == pytest.approx(3.0 * ratios[pair["cameras"][1]])

    for name in cameras:
        turned = cameras | {name: rotate_about_centre(cameras[name], np.radians([0.5, 0.0, 0.0]))}
        assert not calibration_consistency_report(poses, turned, **limits)["passed"], name


def test_a_pair_is_judged_by_its_own_phone_and_not_by_the_average() -> None:
    cameras, poses = _scene({"p1": 1.0, "p2": 2.85, "p4": 1.0})
    for by_camera in poses.values():  # five pixels are little in 4K and too much in 720p
        for name in ("p2", "p4"):
            by_camera[name].keypoints_xy[:, 1] += 5.0
    pairs = calibration_consistency_report(poses, cameras, **consistency_limits(MODEL) | {"min_correspondences": 50})["pairs"]
    assert {tuple(pair["cameras"]): pair["passed"] for pair in pairs}[("p1", "p2")]
    assert not {tuple(pair["cameras"]): pair["passed"] for pair in pairs}[("p1", "p4")]


def test_two_cameras_of_the_reference_model_keep_the_plain_limits() -> None:
    camera = _camera("p1", 1.0)
    for focal in (959.9475708007812, 962.9291381835938):  # the ZED 2i pair of our own recordings
        camera.intrinsic_matrix[0, 0] = camera.intrinsic_matrix[1, 1] = focal
        assert focal_ratio(camera) == 1.0
    camera.intrinsic_matrix[0, 0] = camera.intrinsic_matrix[1, 1] = 1370.0
    assert focal_ratio(camera) == pytest.approx(1.42, abs=0.006)
    camera.intrinsic_matrix[0, 0] = np.nan
    with pytest.raises(ValueError, match="p1: the focal length"):
        focal_ratio(camera)


def test_stored_errors_are_read_from_new_and_old_files() -> None:
    old = {"reprojection_error": [[14.0, None]]}
    np.testing.assert_array_equal(errors_for_limits(old), [[14.0, np.nan]])
    np.testing.assert_array_equal(errors_for_limits(old | {REFERENCE_ERROR_KEY: [[10.0, None]]}), [[10.0, np.nan]])


def test_the_scale_of_the_score_is_a_checked_setting() -> None:
    cameras, poses = _scene(SAME)
    scores = [triangulate_frame(0, poses[0], cameras, score_error_scale_px=scale).triangulation_score[:17] for scale in (12.0, 24.0)]
    assert np.all(scores[1][scores[0] > 0] > scores[0][scores[0] > 0])
    wrong = MODEL | {"triangulation": MODEL["triangulation"] | {"score_error_scale_px": 0.0}}
    with pytest.raises(ValueError, match="score_error_scale_px"):
        validate_model_config(wrong)

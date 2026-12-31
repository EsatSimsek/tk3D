from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from scripts import find_start_offsets
from src.calibration_refinement import calibration_consistency_report
from src.camera_calibration import save_calibrations
from src.data_structures import CameraCalibration
from src import pose_reading
from src.start_time_offsets import (
    CameraMovedError,
    PoseTrack,
    VideoClockError,
    check_later_movement,
    offsets_from_motion,
    poses_at_common_times,
    refine_offsets_with_calibration,
)

# Four phones around the athlete: angle, focal length in pixels, frame rate, true start on the common clock.
PHONES = {
    "p1": (-135.0, 1450.0, 60.0, 0.0),
    "p2": (-45.0, 1620.0, 59.94, 3.313),
    "p3": (45.0, 1010.0, 30.0, 7.847),
    "p4": (135.0, 1500.0, 60.0, 5.206),
}
STANDING = {
    0: (0.0, 1.62), 1: (0.03, 1.65), 2: (-0.03, 1.65), 3: (0.07, 1.62), 4: (-0.07, 1.62),
    5: (0.18, 1.42), 6: (-0.18, 1.42), 7: (0.24, 1.15), 8: (-0.24, 1.15), 9: (0.26, 0.9), 10: (-0.26, 0.9),
    11: (0.12, 0.92), 12: (-0.12, 0.92), 13: (0.13, 0.5), 14: (-0.13, 0.5), 15: (0.14, 0.09), 16: (-0.14, 0.09),
}  # fmt: skip


def _raise_curve(seconds: np.ndarray, at: float) -> np.ndarray:
    """0 with the hand down, 1 above the head; up and down again within about a second."""
    return np.exp(-(((seconds - at) / 0.28) ** 4))


def _body(seconds: np.ndarray, raises: tuple[float, ...]) -> np.ndarray:
    body = np.array([[x, 0.0, z] for x, z in STANDING.values()])[None].repeat(len(seconds), axis=0)
    body[..., 0] += 0.02 * np.sin(0.7 * seconds)[:, None]
    for at in raises:
        lift = _raise_curve(seconds, at)
        body[:, 10, 2] += 1.05 * lift
        body[:, 10, 1] += 0.25 * lift * (1.0 - lift)
        body[:, 8, 2] += 0.5 * lift
    return body


def _camera(name: str) -> CameraCalibration:
    angle, focal, _, _ = PHONES[name]
    centre = np.array([5.0 * np.sin(np.radians(angle)), -5.0 * np.cos(np.radians(angle)), 1.3])
    forward = np.array([0.0, 0.0, 1.0]) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    intrinsic = np.array([[focal, 0.0, 960.0], [0.0, focal, 540.0], [0.0, 0.0, 1.0]])
    translation = -rotation @ centre
    return CameraCalibration(
        camera_id=name,
        image_size=(1920, 1080),
        intrinsic_matrix=intrinsic,
        distortion_coefficients=np.array([0.08, -0.15, 0.0, 0.0, 0.0]),
        rotation_vector=cv2.Rodrigues(rotation)[0].reshape(-1),
        translation_vector=translation,
        projection_matrix=intrinsic @ np.hstack([rotation, translation[:, None]]),
        reprojection_error_px=0.2,
    )


def _track(
    name: str, raises: tuple[float, ...], seconds: float = 24.0, noise_px: float = 1.5, first: float = 0.0,
    camera: CameraCalibration | None = None, start: float | None = None,
) -> PoseTrack:  # fmt: skip
    """What a phone sees from second ``first`` of its video on; ``camera`` when it no longer stands at its place."""
    fps, start = PHONES[name][2], PHONES[name][3] if start is None else start
    rng = np.random.default_rng(int(start * 1000) + 1)
    local = first + np.arange(int(seconds * fps)) / fps
    camera = camera or _camera(name)
    pixels = cv2.projectPoints(
        _body(local + start, raises).reshape(-1, 3),
        camera.rotation_vector,
        camera.translation_vector,
        camera.intrinsic_matrix,
        camera.distortion_coefficients,
    )[0].reshape(len(local), 17, 2)
    return PoseTrack(local, pixels + rng.normal(0.0, noise_px, pixels.shape), np.full((len(local), 17), 0.9))


def _errors_ms(offsets: dict[str, float]) -> float:
    return max(abs(offsets[name] - (PHONES[name][3] - PHONES["p1"][3])) * 1000.0 for name in offsets)


def test_one_hand_raise_gives_the_start_of_every_phone() -> None:
    tracks = {name: _track(name, raises=(15.0,)) for name in PHONES}

    offsets, report = offsets_from_motion(tracks, "p1")

    assert report["basis"] == "hand_raise"
    assert offsets["p1"] == 0.0
    assert _errors_ms(offsets) < 17.0

    refined, geometry = refine_offsets_with_calibration(tracks, {name: _camera(name) for name in PHONES}, offsets, "p1")

    assert _errors_ms(refined) < 4.0
    assert geometry["largest_disagreement_ms"] < 5.0
    json.dumps(geometry, allow_nan=False)


def test_a_video_whose_stored_frame_times_are_wrong_is_refused() -> None:
    """A re-encoded file may claim a constant 30 frames per second that the phone never reached."""
    tracks = {name: _track(name, raises=(10.0, 21.0)) for name in PHONES}
    cameras = {name: _camera(name) for name in PHONES}
    true_offsets = {name: PHONES[name][3] - PHONES["p1"][3] for name in PHONES}

    _, geometry = refine_offsets_with_calibration(tracks, cameras, true_offsets, "p1")
    assert len(geometry["clock_drift_ms"]) == 6
    assert max(abs(drift) for drift in geometry["clock_drift_ms"].values()) < 13.0

    track = tracks["p3"]
    tracks["p3"] = PoseTrack(track.times_sec * 1.008, track.keypoints_xy, track.scores)
    with pytest.raises(VideoClockError, match="p1-p3"):
        refine_offsets_with_calibration(tracks, cameras, true_offsets, "p1")


def test_a_short_loss_of_the_hand_does_not_move_the_result() -> None:
    tracks = {name: _track(name, raises=(15.0,)) for name in PHONES}
    tracks["p2"].scores[int((15.0 - 3.313) * 59.94) + np.arange(4), 10] = 0.1

    offsets, _ = offsets_from_motion(tracks, "p1")

    assert _errors_ms(offsets) < 17.0


def test_an_athlete_who_only_stands_gives_no_answer() -> None:
    tracks = {name: _track(name, raises=()) for name in PHONES}

    with pytest.raises(ValueError, match="No reliable start-time difference between p1 and: .*p4"):
        offsets_from_motion(tracks, "p1")


def test_repeated_equal_movements_are_refused_instead_of_guessed() -> None:
    raises = tuple(np.arange(1.5, 40.0, 3.0))
    tracks = {name: _track(name, raises=raises) for name in ("p1", "p2")}

    with pytest.raises(ValueError, match="No reliable start-time difference"):
        offsets_from_motion(tracks, "p1")


def test_an_unseen_athlete_is_reported_with_the_camera() -> None:
    tracks = {name: _track(name, raises=(15.0,)) for name in PHONES}
    tracks["p3"].scores[:] = 0.0

    with pytest.raises(ValueError, match="^p3: .*hardly visible"):
        offsets_from_motion(tracks, "p1")


@pytest.mark.parametrize("order", [("p2", "p1", "p3", "p4"), ("p2", "p4", "p1", "p3")])
def test_calibration_with_mixed_up_cameras_is_not_used_to_refine(order) -> None:
    tracks = {name: _track(name, raises=(15.0,)) for name in PHONES}
    offsets, _ = offsets_from_motion(tracks, "p1")
    swapped = dict(zip(PHONES, (_camera(name) for name in order), strict=True))

    with pytest.raises(ValueError, match="does not fit|No reliable|contradict"):
        refine_offsets_with_calibration(tracks, swapped, offsets, "p1")


@pytest.mark.parametrize(("turn_deg", "aside_m"), [(2.0, 0.0), (0.0, 0.2)])
def test_a_phone_that_moved_a_little_after_the_boards_is_named(turn_deg, aside_m) -> None:
    """Pairs p1-p2 and p2-p3 alone would still accept this phone."""
    tracks = {name: _track(name, raises=(15.0,)) for name in PHONES}
    offsets, _ = offsets_from_motion(tracks, "p1")
    cameras = {name: _camera(name) for name in PHONES}
    rotation = cv2.Rodrigues(cameras["p2"].rotation_vector)[0]
    centre = -rotation.T @ cameras["p2"].translation_vector + np.array([aside_m, 0.0, 0.0])
    turned = cv2.Rodrigues(np.radians([0.0, turn_deg, 0.0]))[0] @ rotation
    cameras["p2"].rotation_vector = cv2.Rodrigues(turned)[0].reshape(-1)
    cameras["p2"].translation_vector = -turned @ centre

    with pytest.raises(ValueError, match="does not fit the athlete between p2-p4; suspected: p2"):
        refine_offsets_with_calibration(tracks, cameras, offsets, "p1")


TRUE_OFFSETS = {name: PHONES[name][3] - PHONES["p1"][3] for name in PHONES}


def later_tracks(moved: str = "", turn_deg=(0.0, 0.0, 0.0), aside_m=(0.0, 0.0, 0.0), late: str = "", late_sec: float = 0.0,
                 raises: tuple[float, ...] = (92.0, 94.5, 97.7, 101.0)) -> dict[str, PoseTrack]:  # fmt: skip
    """Fifteen seconds of the poomsae, a minute and a half after the first phone started."""
    tracks = {}
    for name in PHONES:
        camera = _camera(name)
        if name == moved:
            rotation = cv2.Rodrigues(camera.rotation_vector)[0]
            centre = -rotation.T @ camera.translation_vector + rotation.T @ np.array(aside_m)
            rotation = cv2.Rodrigues(np.radians(np.array(turn_deg)))[0] @ rotation
            camera.rotation_vector, camera.translation_vector = cv2.Rodrigues(rotation)[0].reshape(-1), -rotation @ centre
        track = _track(name, raises, seconds=15.0, first=90.0 - TRUE_OFFSETS[name], camera=camera)
        read = slice(None, None, round(PHONES[name][2] / 15.0))  # the command reads 15 images a second here
        times = track.times_sec[read] + (late_sec if name == late else 0.0)
        tracks[name] = PoseTrack(times, track.keypoints_xy[read], track.scores[read])
    return tracks


def _check(tracks: dict[str, PoseTrack]) -> dict:
    return check_later_movement(tracks, {name: _camera(name) for name in PHONES}, TRUE_OFFSETS, "p1")


def test_phones_that_stayed_where_they_were_pass_the_later_check() -> None:
    report = _check(later_tracks())
    assert max(abs(change) for change in report["change_ms"].values()) < 5.0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    ("change", "suspects"),
    [
        ({"turn_deg": (1.5, 0.0, 0.0)}, ("p2",)),
        ({"aside_m": (0.0, -0.10, 0.0)}, ("p2",)),
        # Sideways movement runs along most lines of sight and shows only against the phone opposite.
        ({"turn_deg": (0.0, 4.0, 0.0)}, ("p2", "p4")),
        ({"aside_m": (0.4, 0.0, 0.0)}, ("p2", "p4")),
    ],
)
def test_a_phone_that_moved_after_the_boards_is_named(change, suspects) -> None:
    with pytest.raises(CameraMovedError) as failure:
        _check(later_tracks(moved="p2", **change))
    assert failure.value.suspects == suspects


@pytest.mark.parametrize("late_sec", [0.05, -0.2, 0.7, -3.0])
def test_a_clock_that_ran_away_before_the_poomsae_is_named(late_sec) -> None:
    """Seconds away is still the clock's fault and not reported as a moved phone."""
    with pytest.raises(VideoClockError) as failure:
        _check(later_tracks(late="p3", late_sec=late_sec))
    assert failure.value.suspects == ("p3",)


def test_a_later_part_without_movement_is_not_passed_silently() -> None:
    with pytest.raises(ValueError, match="No reliable start-time difference"):
        _check(later_tracks(raises=()))


def test_images_are_compared_at_one_instant() -> None:
    tracks = {name: _track(name, raises=(15.0,), noise_px=0.0) for name in PHONES}
    poses = poses_at_common_times(tracks, TRUE_OFFSETS)
    limits = {"min_keypoint_score": 0.8, "max_abs_signed_median_px": 3.0, "min_correspondences": 200}
    cameras = {name: _camera(name) for name in PHONES}
    report = calibration_consistency_report(poses, cameras, **limits)
    assert report["passed"] and max(pair["abs_p95_px"] for pair in report["pairs"]) < 1.0
    assert "p3" not in poses[0], "p3 started later than p1's first image"


def test_phones_may_start_as_far_apart_as_the_searched_part_is_long() -> None:
    tracks = {"p1": _track("p1", (52.0,), 60.0), "p2": _track("p2", (52.0,), 60.0, start=47.0)}
    offsets, _ = offsets_from_motion(tracks, "p1", 60.0)
    assert offsets["p2"] == pytest.approx(47.0, abs=0.02)
    tracks["p1"] = _track("p1", (75.0,), 60.0)
    with pytest.raises(ValueError, match="No hand raise was seen by: p1"):
        offsets_from_motion(tracks, "p1", 60.0)


def test_every_video_is_read_at_the_same_common_seconds(monkeypatch) -> None:
    class Estimator:
        def predict(self, frame, camera_id, frame_idx):
            return SimpleNamespace(keypoints_xy=np.zeros((133, 2)), scores=np.ones(133))

    asked = {}

    def frames(video_path, start, end, sample_fps):
        asked[video_path] = (start, end)
        return ((index, start + index / 15.0, None) for index in range(20))

    monkeypatch.setattr("src.reframed_pose2d.estimator_from_config", lambda config, fps: Estimator())
    monkeypatch.setattr(pose_reading, "_frames", frames)
    session = SimpleNamespace(cameras=[SimpleNamespace(camera_id=name, video_path=name) for name in ("a", "b")])
    find_start_offsets.read_poses(session, [(3.0, 9.0)], 15.0, None, offsets_sec={"a": 0.0, "b": 4.5})
    assert asked == {"a": (3.0, 9.0), "b": (0.0, 4.5)}


def _write_inputs(tmp_path, second_raise_change_sec: float = 0.0):
    cameras = [{"camera_id": name, "video_path": f"{name}.mp4", "calibration_video_path": f"{name}.mp4"} for name in PHONES]
    session = {"session_id": "phones", "cameras": cameras, "sync": {"method": "manual", "offsets": {"p2": 5}}}
    (tmp_path / "session.yaml").write_text(yaml.safe_dump(session), encoding="utf-8")
    first = {name: _track(name, raises=(15.0,)) for name in PHONES}
    second = {
        name: PoseTrack(track.times_sec + (second_raise_change_sec if name == "p4" else 0.0), track.keypoints_xy, track.scores)
        for name, track in first.items()
    }
    find_start_offsets.save_poses(tmp_path / "poses.npz", [first, second])
    save_calibrations([_camera(name) for name in PHONES], tmp_path / "cameras.json")
    return ["--session", str(tmp_path / "session.yaml"), "--poses", str(tmp_path / "poses.npz"), "--output-root", str(tmp_path / "out")]


def test_command_writes_a_session_the_other_commands_can_use(tmp_path, monkeypatch, capsys) -> None:
    arguments = _write_inputs(tmp_path, second_raise_change_sec=-0.02)
    monkeypatch.setattr(
        sys, "argv", ["find", *arguments, "--calibration", str(tmp_path / "cameras.json"), "--run-id", "r1"]
    )

    find_start_offsets.main()

    root = tmp_path / "out" / "phones" / "runs" / "r1"
    synced = find_start_offsets.load_session(root / "session_synced.yaml")
    offsets = {camera.camera_id: camera.time_offset_sec for camera in synced.cameras}
    assert all(camera.frame_offset == 0 for camera in synced.cameras)
    assert synced.cameras[0].video_path == (tmp_path / "p1.mp4").resolve()
    assert _errors_ms({name: offsets[name] for name in ("p1", "p2", "p3")}) < 4.0
    # Half of the 20 ms by which p4's clock moved between the two raises.
    assert offsets["p4"] == pytest.approx(PHONES["p4"][3] + 0.010, abs=0.004)
    report = json.loads((root / "json" / "start_time_report.json").read_text(encoding="utf-8"))
    assert report["refined_with_calibration"] is True
    assert report["difference_between_parts_ms"]["p4"] == pytest.approx(20.0, abs=5.0)
    assert "largest change between the parts" in capsys.readouterr().out


@pytest.mark.parametrize("calibrated", [False, True])
def test_two_hand_raises_that_contradict_each_other_give_no_session(tmp_path, monkeypatch, calibrated) -> None:
    """The mean of both start times would be wrong at the first raise and at the second."""
    arguments = _write_inputs(tmp_path, second_raise_change_sec=-0.1)
    arguments += ["--calibration", str(tmp_path / "cameras.json")] if calibrated else []
    monkeypatch.setattr(sys, "argv", ["find", *arguments, "--run-id", "r3"])

    with pytest.raises(SystemExit, match="No session was written.*changes during the recording.*suspected: p4"):
        find_start_offsets.main()

    root = tmp_path / "out" / "phones" / "runs" / "r3"
    assert not (root / "session_synced.yaml").exists()
    report = json.loads((root / "json" / "start_time_report.json").read_text(encoding="utf-8"))
    assert report["difference_between_parts_ms"]["p4"] == pytest.approx(100.0, abs=10.0)


def test_command_writes_no_session_without_a_reliable_answer(tmp_path, monkeypatch) -> None:
    arguments = _write_inputs(tmp_path)
    find_start_offsets.save_poses(tmp_path / "poses.npz", [{name: _track(name, raises=()) for name in PHONES}])
    monkeypatch.setattr(sys, "argv", ["find", *arguments, "--run-id", "r2"])

    with pytest.raises(SystemExit, match="No session was written"):
        find_start_offsets.main()

    root = tmp_path / "out" / "phones" / "runs" / "r2"
    assert not (root / "session_synced.yaml").exists()
    assert json.loads((root / "run_state.json").read_text(encoding="utf-8"))["status"] == "failed"

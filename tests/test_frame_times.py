from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pytest

from src.data_structures import COCO_WHOLEBODY_KEYPOINTS, PersonPose2D
from src.frame_times import has_constant_rate, missing_tail_sec, typical_frame_rate, video_frame_times
from src.multiview_application import _check_announced_length, _write_synced_pose_overlay
from src.multiview_sync import align_poses_to_timeline, synchronized_frame_map
from src.video_io import iter_video_frames


def _video(path: Path, keep: str = "1") -> Path:
    """Four seconds at 60 fps of which only the frames chosen by ``keep`` are stored."""
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "lavfi",
            "-i", "testsrc=size=160x120:rate=60:duration=4", "-vf", f"select='{keep}'",
            "-fps_mode", "vfr", "-c:v", "mpeg4", str(path),
        ],
        check=True,
    )
    return path


def _path(seconds: np.ndarray) -> np.ndarray:
    """A joint that speeds up and turns like a kicking foot."""
    seconds = np.asarray(seconds, dtype=float)
    return np.stack([800 + 300 * np.sin(6 * seconds), 500 + 200 * np.cos(9 * seconds)], axis=-1)


def _poses(times: np.ndarray, frame_indices: np.ndarray | None = None) -> list[PersonPose2D]:
    frames = np.arange(len(times)) if frame_indices is None else frame_indices
    return [
        PersonPose2D(
            "cam", int(frame), np.tile(_path(second), (COCO_WHOLEBODY_KEYPOINTS, 1)),
            np.full(COCO_WHOLEBODY_KEYPOINTS, 0.9), np.ones(COCO_WHOLEBODY_KEYPOINTS, dtype=bool),
        )
        for frame, second in zip(frames, times, strict=True)
    ]


def _error(poses: list[PersonPose2D], targets: np.ndarray, joint: int = 9) -> np.ndarray:
    return np.linalg.norm(np.array([pose.keypoints_xy[joint] for pose in poses]) - _path(targets), axis=1)


def test_a_phone_that_changes_its_frame_rate_gives_the_true_time_of_every_frame(tmp_path: Path) -> None:
    video = _video(tmp_path / "phone.mp4", "if(lt(n,60),1,if(lt(n,120),not(mod(n,2)),mod(n,7)))")
    expected = [n / 60 for n in range(240) if n < 60 or (n < 120 and n % 2 == 0) or (n >= 120 and n % 7)]

    times = video_frame_times(video)

    np.testing.assert_allclose(times, expected, atol=0.0011)
    assert not has_constant_rate(times, 48.45)
    assert typical_frame_rate(times, 48.45) == pytest.approx(60.0, rel=0.01)
    np.testing.assert_array_equal([second for _, second, _ in iter_video_frames(video, stride=5)], times[::5])


def test_an_ordinary_video_keeps_exactly_the_times_it_had_before(tmp_path: Path) -> None:
    times = video_frame_times(_video(tmp_path / "camera.mp4"))
    np.testing.assert_array_equal(times, np.arange(240) / 60.0)
    assert has_constant_rate(times, 60.0)
    assert typical_frame_rate(times, 60.0) == 60.0


def test_a_cut_video_is_still_refused_but_a_gap_in_the_middle_is_not_a_cut() -> None:
    with pytest.raises(SystemExit, match="cam: the last 1.00 s of the video cannot be read"):
        _check_announced_length("cam", np.arange(180) / 60.0, 240, 60.0)
    with pytest.raises(SystemExit, match="cannot be read"):
        _check_announced_length("cam", np.zeros(0), 240, 60.0)
    with_gap = np.delete(np.arange(240), np.arange(1, 12)) / 60.0
    assert missing_tail_sec(with_gap, 240, 60.0) == pytest.approx(0.0)
    _check_announced_length("cam", with_gap, 240, 60.0)


def test_every_instant_gets_the_image_taken_nearest_to_it() -> None:
    changing = np.r_[np.arange(30) / 30.0, 1.0 + np.arange(60) / 60.0]
    frames = synchronized_frame_map(
        {"steady": 120, "changing": 90}, {"steady": 60.0, "changing": 60.0},
        time_offsets_sec={"changing": 0.005}, target_fps=60.0,
        frame_times_sec={"steady": np.arange(120) / 60.0, "changing": changing},
    )
    for frame in frames:
        local = frame.timestamp_sec - 0.005
        chosen = changing[frame.local_frame_indices["changing"]]
        assert abs(chosen - local) == pytest.approx(np.abs(changing - local).min())
        assert frame.image_time_errors_sec["changing"] == pytest.approx(chosen - local)
        assert frame.image_time_errors_sec["steady"] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="Every frame needs a time"):
        synchronized_frame_map({"a": 3}, {"a": 30.0}, frame_times_sec={"a": np.zeros(2)})


@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_joints_are_moved_to_the_common_instant(fps: float) -> None:
    targets = np.arange(60) / fps
    errors = np.full(60, 0.45 / fps)
    aligned, report = align_poses_to_timeline(_poses(targets + errors), targets, errors, min_score=0.3)

    before = _error(_poses(targets + errors), targets)[2:-2]
    after = _error(aligned, targets)[2:-2]
    assert np.median(before) > 8.0
    assert after.max() < 0.03 * before.max()
    assert report["largest_image_time_error_ms"] == pytest.approx(450.0 / fps)
    assert report["moved_joint_ratio"] > 0.95


def test_images_at_the_common_instant_are_left_alone() -> None:
    targets = np.arange(20) / 60.0
    poses = _poses(targets)
    aligned, report = align_poses_to_timeline(poses, targets, np.zeros(20), min_score=0.3)
    assert all(one is other for one, other in zip(aligned, poses, strict=True))
    assert report["moved_joint_ratio"] == 0.0


def test_a_joint_is_never_invented_and_keeps_its_place_without_a_neighbour() -> None:
    targets = np.arange(20) / 60.0
    errors = np.full(20, 0.007)
    poses = _poses(targets + errors)
    poses[10].valid_mask[9] = False
    poses[10].keypoints_xy[9] = np.nan
    poses[15].scores[9] = 0.1
    aligned, _ = align_poses_to_timeline(poses, targets, errors, min_score=0.3)

    assert not aligned[10].valid_mask[9]
    np.testing.assert_array_equal(aligned[11].keypoints_xy[9], poses[11].keypoints_xy[9])
    np.testing.assert_array_equal(aligned[16].keypoints_xy[9], poses[16].keypoints_xy[9])
    assert _error([aligned[11]], targets[11:12], joint=10)[0] < 0.2
    assert _error([aligned[9]], targets[9:10])[0] < 1.0
    assert poses[11].keypoints_xy[10, 0] != aligned[11].keypoints_xy[10, 0]


def test_an_instant_without_an_image_gives_no_evidence() -> None:
    """The phone dropped frames 10 to 15: the image before the gap must not stand for its middle."""
    kept = np.delete(np.arange(40), np.arange(10, 16))
    frames = synchronized_frame_map(
        {"cam": len(kept)}, {"cam": 60.0}, frame_times_sec={"cam": kept / 60.0}
    )
    local = np.array([frame.local_frame_indices["cam"] for frame in frames])
    targets = np.array([frame.timestamp_sec for frame in frames])
    errors = np.array([frame.image_time_errors_sec["cam"] for frame in frames])
    aligned, report = align_poses_to_timeline(_poses(kept[local] / 60.0, local), targets, errors, min_score=0.3)

    lost = [row for row, pose in enumerate(aligned) if not pose.valid_mask.any()]
    assert lost == [11, 12, 13, 14]
    assert report["samples_without_image"] == 4


def test_the_overlay_can_be_drawn_when_one_image_serves_several_instants(tmp_path: Path) -> None:
    video = _video(tmp_path / "phone.mp4", "lt(n,10)+gt(n,14)")
    times = video_frame_times(video)
    frames = synchronized_frame_map({"cam": len(times)}, {"cam": 60.0}, frame_times_sec={"cam": times})[:40]
    local = np.array([frame.local_frame_indices["cam"] for frame in frames])
    assert len(np.unique(local)) < len(local)
    output = tmp_path / "overlay.mp4"
    _write_synced_pose_overlay(
        video, output, "cam", _poses(times[local], local), np.zeros((40, COCO_WHOLEBODY_KEYPOINTS), dtype=np.uint8), frames, 60.0, 60.0, 100
    )
    capture = cv2.VideoCapture(str(output))
    drawn = 0
    while capture.grab():
        drawn += 1
    capture.release()
    assert drawn == 40

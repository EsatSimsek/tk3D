from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src import synchronized_clips
from src.data_structures import CameraView, PersonPose2D, Session
from src.multiview_sync import align_poses_to_timeline, synchronized_frame_map, with_recorded_image_times
from src.synchronized_clips import DiskFullError, write_synchronized_clips
from src.video_io import load_session

OFFSETS = {"slow": 0.0, "fast": 0.7125}


def _number(image: np.ndarray) -> int:
    """The frame number painted into the image as eight black or white fields."""
    return sum(1 << bit for bit in range(8) if image[8, 8 + 16 * bit].mean() > 127)


def _session(tmp_path: Path) -> Session:
    cameras = []
    for name, fps, size in (("slow", 30.0, (160, 96)), ("fast", 60.0, (128, 192))):
        path = tmp_path / f"{name}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, size)
        for index in range(int(4 * fps)):
            image = np.zeros((size[1], size[0], 3), np.uint8)
            for bit in range(8):
                image[:16, 16 * bit : 16 * bit + 16] = 255 * (index >> bit & 1)
            writer.write(image)
        writer.release()
        cameras.append(CameraView(camera_id=name, video_path=path, calibration_video_path=None))
    return Session(session_id="s1", task_name="t", root_dir=tmp_path, cameras=cameras)


def test_clips_run_together_and_remember_when_each_image_was_taken(tmp_path: Path) -> None:
    path, report = write_synchronized_clips(_session(tmp_path), OFFSETS, (1.0, 3.0), tmp_path / "clips")

    session = load_session(path)
    assert report["frame_count"] == 61
    assert report["start_sec"] == pytest.approx(1.0)
    assert session.fps == pytest.approx(30.0)
    for camera, fps in zip(session.cameras, (30.0, 60.0), strict=True):
        capture = cv2.VideoCapture(str(camera.video_path))
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 61
        errors = session.image_time_errors_sec[camera.camera_id]
        for index in range(61):
            taken = _number(capture.read()[1]) / fps + OFFSETS[camera.camera_id]
            assert taken - (1.0 + index / 30.0) == pytest.approx(errors[index], abs=1e-6)
        assert np.abs(errors).max() <= 0.5 / fps + 1e-6


def test_the_3d_step_reads_the_stored_image_times(tmp_path: Path) -> None:
    path, _ = write_synchronized_clips(_session(tmp_path), OFFSETS, (1.0, 3.0), tmp_path / "clips")
    recorded = load_session(path).image_time_errors_sec
    assert load_session(path).clips_start_sec == pytest.approx(1.0, abs=0.04)
    counts = {name: 61 for name in recorded}
    frames = with_recorded_image_times(synchronized_frame_map(counts, {name: 30.0 for name in counts}), recorded, counts)
    assert len(frames) == 61
    assert [frame.image_time_errors_sec["fast"] for frame in frames] == pytest.approx(list(recorded["fast"]))
    with pytest.raises(ValueError, match="do not belong to these videos: slow"):
        with_recorded_image_times(frames, recorded, counts | {"slow": 60})


def test_an_image_stored_twice_counts_once_when_joints_are_moved() -> None:
    fps = 30.0
    targets = np.arange(20) / fps
    errors = np.full(20, 0.006)
    errors[10] = errors[9] - 1.0 / fps  # frame 10 was dropped; the clip repeats frame 9
    errors[10] += 1e-7  # stored times are rounded
    points = np.zeros((20, 133, 2))
    points[..., 0] = (300.0 * (targets + errors))[:, None]
    poses = [PersonPose2D("c", index, points[index], np.ones(133), np.ones(133, bool)) for index in range(20)]
    aligned, _ = align_poses_to_timeline(poses, targets, errors, 0.3)
    moved = np.array([pose.keypoints_xy[5, 0] for pose in aligned])
    assert np.all(np.isfinite(moved))
    # Around the missing image the joint is further than one step away and keeps its measured place.
    away = np.abs(moved - 300.0 * targets)
    assert np.delete(away, [0, 9, 10, 11, 19]).max() < 0.05


def test_clips_are_refused_without_shared_images_or_room(tmp_path: Path, monkeypatch) -> None:
    session = _session(tmp_path)
    with pytest.raises(ValueError, match="share no images"):
        write_synchronized_clips(session, OFFSETS, (10.0, 12.0), tmp_path / "a")
    monkeypatch.setattr(synchronized_clips, "KEEP_FREE_BYTES", 1e18)
    with pytest.raises(DiskFullError, match="GB are free"):
        write_synchronized_clips(session, OFFSETS, (1.0, 2.0), tmp_path / "b")


def test_a_stopped_program_leaves_a_folder_that_says_it_is_unfinished(tmp_path: Path, monkeypatch) -> None:
    session = _session(tmp_path)

    def stop(*_args) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(synchronized_clips, "_write_clip", stop)
        write_synchronized_clips(session, OFFSETS, (1.0, 2.0), tmp_path / "clips")
    assert (tmp_path / "clips_yarim").is_dir() and not (tmp_path / "clips").exists()

    path, _ = write_synchronized_clips(session, OFFSETS, (1.0, 2.0), tmp_path / "whole")
    assert path.parent == tmp_path / "whole" and not (tmp_path / "whole_yarim").exists()
    with pytest.raises(FileExistsError):
        write_synchronized_clips(session, OFFSETS, (1.0, 2.0), tmp_path / "whole")


def test_a_window_that_one_camera_does_not_have_is_never_cut_silently(tmp_path: Path) -> None:
    """The second camera begins 0.7125 s after the first, and the first ends at 4 s."""
    session = _session(tmp_path)
    for window in ((0.2, 2.0), (1.0, 4.6)):
        with pytest.raises(ValueError, match="do not share"):
            write_synchronized_clips(session, OFFSETS, window, tmp_path / "clips")


def test_a_session_with_unusable_image_times_is_refused(tmp_path: Path) -> None:
    path, _ = write_synchronized_clips(_session(tmp_path), OFFSETS, (1.0, 2.0), tmp_path / "clips")
    times = path.parent / synchronized_clips.IMAGE_TIMES_NAME
    text = path.read_text(encoding="utf-8")
    path.write_text(text + "  offsets_sec: {slow: 0.5}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="offsets are not allowed"):
        load_session(path)
    path.write_text(text, encoding="utf-8")
    times.write_text(json.dumps({"slow": [0.0]}), encoding="utf-8")
    with pytest.raises(ValueError, match="list every camera"):
        load_session(path)

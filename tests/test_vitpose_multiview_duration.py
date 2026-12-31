from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.multiview_application import (
    _check_unreadable_tail,
    _effective_smoothing_window,
    _effective_timeline_fps,
    _interpolate_array_for_video,
    _repeat_array_for_video,
    _repeat_count,
    _target_sample_count,
    _write_synced_pose_overlay,
    empty_recording_edges,
    quality_failure_message,
)
from scripts.setup_aist_test import DEFAULT_SEQUENCE, KNOWN_FRAME_OFFSETS
from src.data_structures import COCO_WHOLEBODY_KEYPOINTS, PersonPose2D
from src.multiview_sync import synchronized_frame_map


def test_stride_sampling_preserves_output_frame_count() -> None:
    source_frames = 719
    stride = 10
    sample_count = _target_sample_count(source_frames, max_frames=None, stride=stride)
    repeats = [_repeat_count(frame_idx, source_frames, stride) for frame_idx in range(0, source_frames, stride)]

    assert sample_count == 72
    assert len(repeats) == sample_count
    assert sum(repeats) == source_frames
    assert repeats[-1] == 9


def test_sparse_sampling_disables_temporal_smoothing_by_default() -> None:
    assert _effective_smoothing_window(configured_window=5, stride=20, override=None) == 1
    assert _effective_smoothing_window(configured_window=5, stride=1, override=None) == 5
    assert _effective_smoothing_window(configured_window=5, stride=20, override=3) == 3


def test_repeated_arrays_match_video_timeline_length() -> None:
    sampled = np.arange(3 * 2 * 1).reshape(3, 2, 1)
    repeated = _repeat_array_for_video(sampled, repeats=[2, 2, 1])

    assert repeated.shape == (5, 2, 1)
    np.testing.assert_array_equal(repeated[0], sampled[0])
    np.testing.assert_array_equal(repeated[1], sampled[0])
    np.testing.assert_array_equal(repeated[2], sampled[1])
    np.testing.assert_array_equal(repeated[4], sampled[2])


def test_sparse_video_values_are_interpolated_instead_of_frozen() -> None:
    sampled = np.asarray([[[0.0]], [[10.0]], [[20.0]]])
    interpolated = _interpolate_array_for_video(sampled, repeats=[2, 2, 1])

    np.testing.assert_allclose(interpolated[:, 0, 0], [0.0, 5.0, 10.0, 15.0, 20.0])


def test_timestamp_sync_handles_different_camera_fps_without_drift() -> None:
    frames = synchronized_frame_map(
        frame_counts={"cam_a": 301, "cam_b": 300},
        fps_by_camera={"cam_a": 30.0, "cam_b": 29.97},
        target_fps=30.0,
    )

    assert frames
    last = frames[-1]
    time_a = last.local_frame_indices["cam_a"] / 30.0
    time_b = last.local_frame_indices["cam_b"] / 29.97
    assert abs(time_a - time_b) <= 1.0 / 29.97


def test_full_aist_timeline_does_not_duplicate_5994_fps_frames() -> None:
    timeline_fps = _effective_timeline_fps(
        declared_fps=60.0,
        camera_fps_values=[59.94005994005994, 59.94005994005994],
    )
    frames = synchronized_frame_map(
        frame_counts={"c01": 719, "c02": 719},
        fps_by_camera={
            "c01": 59.94005994005994,
            "c02": 59.94005994005994,
        },
        target_fps=timeline_fps,
    )

    assert len(frames) == 719
    for camera_id in ("c01", "c02"):
        local_indices = [frame.local_frame_indices[camera_id] for frame in frames]
        assert local_indices == list(range(719))


def test_aist_c05_verified_offset_maps_local_268_to_common_frame_zero() -> None:
    offset = KNOWN_FRAME_OFFSETS[DEFAULT_SEQUENCE]["c05"]
    frames = synchronized_frame_map(
        frame_counts={"c01": 719, "c05": 719},
        fps_by_camera={"c01": 59.94005994005994, "c05": 59.94005994005994},
        frame_offsets={"c01": 0, "c05": offset},
        target_fps=59.94005994005994,
    )

    assert offset == -268
    assert frames[0].global_frame_idx == 0
    assert frames[0].local_frame_indices == {"c01": 0, "c05": 268}
    assert len(frames) == 451


def test_timestamp_sync_rejects_nonfinite_camera_fps() -> None:
    with pytest.raises(ValueError, match="Valid FPS"):
        synchronized_frame_map(
            frame_counts={"cam_a": 10, "cam_b": 10},
            fps_by_camera={"cam_a": 30.0, "cam_b": float("nan")},
        )


def _failure(mode: str = "zed_fusion_multiview", *, shifted: bool = True, ratio: float = 0.72,
             edges: tuple[float, float, float] = (0.0, 12.0, 12.0), clips_start_sec: float | None = None,
             correctable: bool = True) -> str:
    return quality_failure_message(
        {
            "production_ready_calibration": True,
            "observed_body17_valid_ratio_at_least_minimum": ratio >= 0.9,
            "calibration_consistent_with_recording": not shifted,
        },
        observed_valid_body_ratio=ratio,
        minimum_body_valid_ratio=0.9,
        empty_edges_sec=edges,
        calibration_consistency={
            "max_abs_signed_epipolar_median_px": 3.0,
            "pairs": [{"cameras": ["cam_a", "cam_b"], "passed": not shifted, "signed_median_px": -10.01}],
        },
        calibration_mode=mode,
        calibration_path=Path("outputs/s/calibration/cameras.json"),
        run_root=Path("outputs/s/runs/first-01"),
        clips_start_sec=clips_start_sec,
        correctable=correctable,
    )


def test_shifted_calibration_failure_names_the_shift_and_the_next_command() -> None:
    message = _failure()
    assert "10.0 piksel" in message and "%72" in message
    assert "refine_calibration_from_keypoints.py" in message and "--reference-camera cam_a" in message
    assert message.count("cameras_keypoint_refined_first-01.json") == 2


def test_failure_offers_no_second_correction_and_no_calibration_advice_without_a_shift() -> None:
    again = _failure("zed_fusion_multiview_keypoint_refined")
    assert "refine_calibration_from_keypoints.py" not in again and "yeniden kalibre edin" in again
    # The correction refuses lenses with distortion, as every phone calibrated with the board has.
    phones = _failure("multiview_common_reference", correctable=False)
    assert "refine_calibration_from_keypoints.py" not in phones and "yeniden kalibre edin" in phones
    only_ratio = _failure(shifted=False)
    assert "alibrasyon" not in only_ratio and "%72" in only_ratio


def test_failure_names_the_seconds_in_which_the_athlete_is_not_in_view() -> None:
    valid = np.zeros((600, 17), dtype=bool)
    valid[120:480] = True
    valid[30] = True  # one frame while walking in is not the athlete being there
    first, last, duration = empty_recording_edges(valid, 60.0)
    assert duration == 10.0
    assert first == pytest.approx(2.0, abs=0.05) and last == pytest.approx(8.0, abs=0.05)
    message = _failure(shifted=False, edges=(first, last, duration))
    assert "--start-sec" in message and "2.0. saniyeden önce" in message and "8.0. saniyeden sonra" in message
    assert "--start-sec" not in _failure(shifted=False)
    phones = _failure("multiview_common_reference", shifted=False, edges=(first, last, duration), clips_start_sec=41.0)
    seconds = [float(value) for value in phones.split("--performance ")[1].split()[:2]]
    assert seconds == pytest.approx([43.0, 49.0], abs=0.11) and "--start-sec" not in phones
    both = _failure(edges=(first, last, duration))
    assert "Önce kaydı kısaltıp" in both and "refine_calibration_from_keypoints.py" not in both
    assert "hiçbir yerinde" in _failure(shifted=False, edges=empty_recording_edges(np.zeros((10, 17), bool), 60.0))


def test_a_cut_video_stops_the_analysis_but_a_short_header_error_does_not(capsys) -> None:
    """A camera that could not be read from frame 300 of 741 on used to pass as a 300-frame recording."""
    with pytest.raises(SystemExit, match="cam_b: video frame 300 cannot be read; 441 of 741"):
        _check_unreadable_tail("cam_b", 300, 441, 741, 60.0)
    _check_unreadable_tail("cam_b", 739, 2, 741, 60.0)
    assert "2 of 741" in capsys.readouterr().out


def test_the_overlay_video_is_never_cut_silently(tmp_path) -> None:
    video = tmp_path / "cam.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
    for _ in range(10):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    frames = synchronized_frame_map({"cam": 30}, {"cam": 30.0})  # 20 more than the video holds
    nobody = PersonPose2D(
        "cam", 0, np.full((COCO_WHOLEBODY_KEYPOINTS, 2), np.nan), np.zeros(COCO_WHOLEBODY_KEYPOINTS), np.zeros(COCO_WHOLEBODY_KEYPOINTS, dtype=bool))
    with pytest.raises(SystemExit, match="cam: video frame 10 cannot be read"):
        _write_synced_pose_overlay(
            video, tmp_path / "out.mp4", "cam", [nobody], None, frames,
            output_fps=30.0, source_fps=30.0, progress_every=10,
        )

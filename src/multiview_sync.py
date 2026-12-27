from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math

import numpy as np

from .data_structures import PersonPose2D

# Closer than this, an image was taken at the timeline's instant.
_SAME_INSTANT_SEC = 1e-4
# Joints are followed between two images only over one or two ordinary frame distances.
_LONGEST_STEP_SEC = 0.05
# The nearest image is at most half a frame away; a farther one shows another instant.
_NEAREST_IMAGE_SEC = 0.025


@dataclass(frozen=True, slots=True)
class SynchronizedFrame:
    global_frame_idx: int
    timestamp_sec: float
    local_frame_indices: dict[str, int]
    # When each image was taken, relative to timestamp_sec.
    image_time_errors_sec: dict[str, float] = field(default_factory=dict)


def synchronized_frame_map(
    frame_counts: dict[str, int],
    fps_by_camera: dict[str, float],
    frame_offsets: dict[str, int] | None = None,
    time_offsets_sec: dict[str, float] | None = None,
    target_fps: float | None = None,
    frame_times_sec: Mapping[str, np.ndarray] | None = None,
) -> list[SynchronizedFrame]:
    """Map a common timestamp timeline to local camera frames.

    Positive offsets mean that local frame zero occurs later on the common
    timeline. Frame offsets are converted using each camera's own FPS, which
    prevents drift when camera rates are close but not identical.
    ``frame_times_sec`` gives the true time of every frame since the video's first
    one; without it the frames are taken to be evenly spaced.
    """
    if not frame_counts:
        return []
    camera_ids = list(frame_counts)
    missing_fps = [
        camera_id
        for camera_id in camera_ids
        if not math.isfinite(float(fps_by_camera.get(camera_id, 0.0)))
        or float(fps_by_camera.get(camera_id, 0.0)) <= 0.0
    ]
    if missing_fps:
        raise ValueError(f"Valid FPS is required for every camera: {missing_fps}")
    offsets = frame_offsets or {}
    seconds = time_offsets_sec or {}
    rates = [float(fps_by_camera[camera_id]) for camera_id in camera_ids]
    timeline_fps = float(target_fps or min(rates))
    if not math.isfinite(timeline_fps) or timeline_fps <= 0.0:
        raise ValueError("target_fps must be finite and positive")

    starts: list[float] = []
    ends: list[float] = []
    total_offsets: dict[str, float] = {}
    for camera_id in camera_ids:
        fps = float(fps_by_camera[camera_id])
        offset_sec = float(seconds.get(camera_id, 0.0)) + int(offsets.get(camera_id, 0)) / fps
        if not math.isfinite(offset_sec):
            raise ValueError(f"Synchronization offset must be finite for camera {camera_id}")
        total_offsets[camera_id] = offset_sec
        count = max(int(frame_counts[camera_id]), 0)
        if count == 0:
            return []
        starts.append(offset_sec)
        if frame_times_sec is not None and len(frame_times_sec[camera_id]) != count:
            raise ValueError(f"Every frame needs a time for camera {camera_id}")
        ends.append(offset_sec + (count - 1) / fps if frame_times_sec is None else
                    offset_sec + float(frame_times_sec[camera_id][-1]))

    first_global = math.ceil(max(starts) * timeline_fps - 1e-9)
    last_global = math.floor(min(ends) * timeline_fps + 1e-9)
    if last_global < first_global:
        return []

    result: list[SynchronizedFrame] = []
    for global_idx in range(first_global, last_global + 1):
        timestamp = global_idx / timeline_fps
        local_indices: dict[str, int] = {}
        errors: dict[str, float] = {}
        for camera_id in camera_ids:
            local_sec = timestamp - total_offsets[camera_id]
            fps = float(fps_by_camera[camera_id])
            if frame_times_sec is None:
                local_indices[camera_id] = int(round(local_sec * fps))
                image_sec = local_indices[camera_id] / fps
            else:
                times = frame_times_sec[camera_id]
                after = min(int(np.searchsorted(times, local_sec)), len(times) - 1)
                nearest = after - 1 if after > 0 and local_sec - times[after - 1] < times[after] - local_sec else after
                local_indices[camera_id] = nearest
                image_sec = float(times[nearest])
            errors[camera_id] = image_sec - local_sec
        if all(0 <= local_indices[camera_id] < int(frame_counts[camera_id]) for camera_id in camera_ids):
            result.append(SynchronizedFrame(global_idx, timestamp, local_indices, errors))
    return result


def with_recorded_image_times(
    frames: Sequence[SynchronizedFrame], recorded_sec: Mapping[str, np.ndarray], frame_counts: Mapping[str, int]
) -> list[SynchronizedFrame]:
    """Clips cut to a common timeline remember when each of their images was really taken."""
    wrong = [name for name, count in frame_counts.items() if len(recorded_sec[name]) != count]
    if wrong:
        raise ValueError(f"The recorded image times do not belong to these videos: {', '.join(wrong)}")
    return [
        replace(frame, image_time_errors_sec={
            name: float(recorded_sec[name][index]) for name, index in frame.local_frame_indices.items()
        })
        for frame in frames
    ]


def align_poses_to_timeline(
    poses: Sequence[PersonPose2D],
    timestamps_sec: np.ndarray,
    image_time_errors_sec: np.ndarray,
    min_score: float,
) -> tuple[list[PersonPose2D], dict[str, object]]:
    """Joint positions of one camera at the timeline's instants instead of its images' instants.

    A joint is moved only between two images of the same camera that both show it; otherwise its
    measured position stays. A joint that was not measured is never added. Where the camera has no
    image near an instant, it gives no evidence for that instant.
    """
    targets = np.asarray(timestamps_sec, dtype=float)
    errors = np.asarray(image_time_errors_sec, dtype=float)
    if len(poses) != len(targets) or len(poses) != len(errors):
        raise ValueError("Every pose needs a timestamp and an image time")
    report: dict[str, object] = {
        "largest_image_time_error_ms": float(np.max(np.abs(errors)) * 1000.0) if len(errors) else 0.0,
        "moved_joint_ratio": 0.0,
        "samples_without_image": 0,
    }
    if len(poses) == 0 or np.all(np.abs(errors) <= _SAME_INSTANT_SEC):
        return list(poses), report

    # The same image can serve several instants; every image counts once as a measurement.
    # Images are told apart by when they were taken: a clip stores a repeated image as two frames.
    taken = targets + errors
    images = np.r_[0, np.cumsum(np.diff(taken) > _SAME_INSTANT_SEC)]
    rows = np.unique(images, return_index=True)[1]
    times = taken[rows]
    points = np.stack([poses[row].keypoints_xy for row in rows]).astype(float)
    known = (
        np.stack([poses[row].valid_mask & (poses[row].scores >= min_score) for row in rows])
        & np.all(np.isfinite(points), axis=2)
    )
    usual_step = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    farthest = max(_NEAREST_IMAGE_SEC, 0.75 * usual_step)
    aligned: list[PersonPose2D] = []
    moved = measured = 0
    for pose, target, error, image in zip(poses, targets, errors, images, strict=True):
        valid = pose.valid_mask.copy()
        xy = pose.keypoints_xy.copy()
        if abs(error) > farthest:
            report["samples_without_image"] = int(report["samples_without_image"]) + 1
            valid[:] = False
        elif abs(error) > _SAME_INSTANT_SEC:
            after = int(np.searchsorted(times, target))
            if 0 < after < len(times) and times[after] - times[after - 1] <= _LONGEST_STEP_SEC:
                joints = known[after - 1] & known[after] & known[image]
                xy[joints] = _between(times, points, known, after, float(target))[joints]
                moved += int(np.count_nonzero(joints))
        measured += int(np.count_nonzero(valid))
        aligned.append(
            PersonPose2D(
                camera_id=pose.camera_id,
                frame_idx=pose.frame_idx,
                keypoints_xy=xy,
                scores=pose.scores.copy(),
                valid_mask=valid,
                person_id=pose.person_id,
            )
        )
    report["moved_joint_ratio"] = moved / measured if measured else 0.0
    return aligned, report


def _between(times: np.ndarray, points: np.ndarray, known: np.ndarray, after: int, target: float) -> np.ndarray:
    """Positions between images ``after - 1`` and ``after``: a cubic through four images, else a line."""
    before = after - 1
    share = (target - times[before]) / (times[after] - times[before])
    line = (1.0 - share) * points[before] + share * points[after]
    outer = [before - 1, before, after, after + 1]
    if outer[0] < 0 or outer[3] >= len(times) or np.any(np.diff(times[outer]) > _LONGEST_STEP_SEC):
        return line
    weights = [
        math.prod((target - times[other]) / (times[one] - times[other]) for other in outer if other != one)
        for one in outer
    ]
    cubic = sum(weight * points[one] for weight, one in zip(weights, outer, strict=True))
    smooth = known[outer].all(axis=0)
    return np.where(smooth[:, None], cubic, line)

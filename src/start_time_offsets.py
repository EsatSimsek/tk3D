"""Start-time differences between cameras, found from the athlete's own movement.

Phones never start recording at the same moment. The athlete raises one hand quickly
above the head and lowers it; the same vertical movement appears in every video, and
sliding the curves over each other gives the time difference. No calibration is needed
for that step. With calibrated cameras the difference is then refined: at the right
one, a joint seen by one camera lies on its epipolar line in the other.

Offsets follow ``multiview_sync``: common time = the video's own time + offset.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve

from .data_structures import COCO_WHOLEBODY_KEYPOINTS, CameraCalibration, PersonPose2D
from .refusals import Refusal

GRID_HZ = 120.0
_MIN_SCORE = 0.4
_MOVING_JOINTS = (9, 10, 15, 16)  # wrists and ankles
_SHOULDERS, _HIPS = (5, 6), (11, 12)
_SMOOTHING_SEC = 0.05
_LONGEST_GAP_SEC = 0.12
_RAISED_ABOVE_SHOULDER = 0.3  # in torso lengths
_RAISE_DURATION_SEC = (0.15, 3.0)
_RAISE_MARGIN_SEC = 1.0

_MIN_MOTION_AGREEMENT = 0.7
_MIN_MOTION_MARGIN = 0.1
_MIN_SHARED_MOVEMENT = 0.3
_OTHER_ANSWER_SEC = 0.4
_MAX_MOTION_LOOP_SEC = 0.04

_FINE_RANGE_SEC = 0.25
_FINE_STEP_SEC = 1.0 / 240.0
_FINE_MIN_SCORE = 0.6
_FINE_MIN_SPEED = 0.5  # torso lengths per second
_FINE_MIN_POINTS = 30
_FINE_MAX_ERROR_RATIO = 0.8
# Shares of the focal length. Larger ones mean that the calibration is not of these cameras.
_FINE_MAX_ERROR = 0.005
_FINE_MAX_CONSTANT = 0.01
_MAX_FINE_LOOP_SEC = 0.015
# Early and late movement must lie this far apart before a change between them says anything about the clocks.
_DRIFT_MIN_SPAN_SEC = 2.5
_MAX_DRIFT_SEC = 0.03
# A clock that is wrong by a little may be seconds off by the time the performance begins.
_LATER_RANGE_SEC = 5.0
_LATER_STEP_SEC = 1.0 / 60.0


class SuspectCameraError(Refusal):
    """The cameras contradict each other; ``suspects`` are the ones most of the contradictions share."""


class CameraMovedError(SuspectCameraError):
    """A camera does not stand where the calibration says."""


class VideoClockError(SuspectCameraError):
    """The frame times stored in a video are not the times at which its images were taken."""


@dataclass(frozen=True, slots=True)
class PoseTrack:
    """BODY-17 points of one camera at the times of its own video."""

    times_sec: np.ndarray
    keypoints_xy: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True, slots=True)
class _Motion:
    first_time_sec: float
    velocity: np.ndarray
    known: np.ndarray
    raises: int


def require_visible_athlete(name: str, track: PoseTrack) -> None:
    if _torso_px(_confident_points(track, _MIN_SCORE)) is None:
        raise Refusal("athlete_hidden", f"{name}: the athlete's shoulders and hips are hardly visible in the searched part.", name=name)


def offsets_from_motion(
    tracks: Mapping[str, PoseTrack], reference: str, max_offset_sec: float = 30.0
) -> tuple[dict[str, float], dict[str, Any]]:
    """Offsets of every camera relative to ``reference``, good to about one frame."""
    for name, track in tracks.items():
        require_visible_athlete(name, track)
    motions = {name: _vertical_motion(track, only_raises=True) for name, track in tracks.items()}
    use_raises = all(motion.raises for motion in motions.values())
    without = [name for name, motion in motions.items() if not motion.raises]
    if not use_raises:
        motions = {name: _vertical_motion(track, only_raises=False) for name, track in tracks.items()}
    pairs: dict[tuple[str, str], float] = {}
    report: dict[str, Any] = {
        "basis": "hand_raise" if use_raises else "whole_movement",
        "cameras_without_hand_raise": without,
        "pairs": {},
    }
    for first, second in combinations(tracks, 2):
        offset, agreement, runner_up = _best_shift(motions[first], motions[second], max_offset_sec)
        accepted = agreement >= _MIN_MOTION_AGREEMENT and agreement - runner_up >= _MIN_MOTION_MARGIN
        if accepted:
            pairs[first, second] = offset
        report["pairs"][f"{first}-{second}"] = {
            "offset_sec": offset,
            "agreement": agreement,
            "next_best_agreement": runner_up,
            "accepted": accepted,
        }
    advice = "The athlete must raise one hand quickly above the head while these cameras see it."
    if without:
        advice += f" No hand raise was seen by: {', '.join(without)}."
    offsets, report["largest_disagreement_ms"] = _solve_offsets(
        list(tracks), reference, pairs, _MAX_MOTION_LOOP_SEC, advice, without
    )
    return offsets, report


def refine_offsets_with_calibration(
    tracks: Mapping[str, PoseTrack],
    calibrations: Mapping[str, CameraCalibration],
    offsets_sec: Mapping[str, float],
    reference: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Refine offsets to a fraction of a frame from the calibrated camera geometry.

    A pair whose joints do not meet at any time shows that a camera is not where the calibration
    says. Another pair may still fit such a camera by chance, so one misfit refuses the whole.
    """
    pairs: dict[tuple[str, str], float] = {}
    misfits: list[tuple[str, str]] = []
    report: dict[str, Any] = {"pairs": {}}
    for first, second in combinations(tracks, 2):
        coarse = float(offsets_sec[second]) - float(offsets_sec[first])
        shifts = coarse + np.arange(-_FINE_RANGE_SEC, _FINE_RANGE_SEC + 1e-9, _FINE_STEP_SEC)
        errors, constants = _epipolar_errors(
            tracks[first], tracks[second], calibrations[first], calibrations[second], shifts
        )
        entry: dict[str, Any] = {"accepted": False}
        if np.all(np.isfinite(errors)):
            best = int(np.argmin(errors))
            typical = float(np.median(errors))
            entry |= {
                "offset_sec": float(shifts[best]),
                "error_px": float(errors[best]),
                "typical_error_px": typical,
                "constant_px": float(constants[best]),
            }
            focal = _mean_focal(calibrations[first], calibrations[second])
            fits = errors[best] <= _FINE_MAX_ERROR * focal and constants[best] <= _FINE_MAX_CONSTANT * focal
            if not fits:
                misfits.append((first, second))
            if fits and 4 <= best < len(shifts) - 4 and errors[best] <= _FINE_MAX_ERROR_RATIO * typical:
                near = slice(best - 4, best + 5)
                curve = np.polyfit(shifts[near] - shifts[best], errors[near], 2)
                if curve[0] > 0.0:
                    step = float(np.clip(-curve[1] / (2.0 * curve[0]), -4 * _FINE_STEP_SEC, 4 * _FINE_STEP_SEC))
                    pairs[first, second] = float(shifts[best]) + step
                    entry |= {"offset_sec": pairs[first, second], "accepted": True}
        report["pairs"][f"{first}-{second}"] = entry
    advice = "Check that the calibration belongs to these cameras and that none of them was moved."
    if misfits:
        suspects = suspected_cameras(misfits)
        raise CameraMovedError(
            "camera_moved",
            f"The calibration does not fit the athlete between {_listing(misfits)}; suspected: {', '.join(suspects)}. {advice}",
            suspects=suspects, pairs=_listing(misfits),
        )
    drifts = clock_drifts(tracks, calibrations, offsets_sec)
    report["clock_drift_ms"] = {_listing([pair]): drift * 1000.0 for pair, drift in drifts.items()}
    _refuse_changed_times(drifts)
    offsets, report["largest_disagreement_ms"] = _solve_offsets(
        list(tracks), reference, pairs, _MAX_FINE_LOOP_SEC, advice
    )
    return offsets, report


def check_later_movement(
    tracks: Mapping[str, PoseTrack],
    calibrations: Mapping[str, CameraCalibration],
    offsets_sec: Mapping[str, float],
    reference: str,
) -> dict[str, Any]:
    """Whether calibration and start times found early in the recording still hold for a later part of it.

    ``tracks`` show the later part. A camera moved in between raises CameraMovedError; a video whose
    clock ran away from the others raises VideoClockError. When the later movement cannot be compared,
    that is an error too: nothing would then be known about it.
    """
    # First far around the known times: a clock that ran away must not look like a moved camera.
    # Never so far that the two cameras share less than half of the part: a short rest can fit by chance.
    longest = min(float(track.times_sec[-1] - track.times_sec[0]) for track in tracks.values())
    far_sec = min(_LATER_RANGE_SEC, longest / 2.0)
    change = np.arange(-far_sec, far_sec + 1e-9, _LATER_STEP_SEC)
    far: dict[tuple[str, str], float] = {}
    for first, second in combinations(tracks, 2):
        errors, constants = _epipolar_errors(
            tracks[first], tracks[second], calibrations[first], calibrations[second],
            float(offsets_sec[second]) - float(offsets_sec[first]) + change,
        )  # fmt: skip
        if not np.any(np.isfinite(errors)):
            continue
        best = int(np.nanargmin(errors))
        focal = _mean_focal(calibrations[first], calibrations[second])
        if (
            errors[best] <= _FINE_MAX_ERROR * focal
            and constants[best] <= _FINE_MAX_CONSTANT * focal
            and errors[best] <= _FINE_MAX_ERROR_RATIO * np.nanmedian(errors)
            and abs(change[best]) > _FINE_RANGE_SEC / 2.0
        ):
            far[first, second] = float(change[best])
    _refuse_changed_times(far)
    offsets, report = refine_offsets_with_calibration(tracks, calibrations, offsets_sec, reference)
    changes = {name: offsets[name] - float(offsets_sec[name]) for name in tracks}
    _refuse_changed_times({
        (first, second): changes[second] - changes[first] for first, second in combinations(tracks, 2)
    })  # fmt: skip
    return report | {"offsets_sec": offsets, "change_ms": {name: change * 1000.0 for name, change in changes.items()}}


def poses_at_common_times(tracks: Mapping[str, PoseTrack], offsets_sec: Mapping[str, float]) -> dict[int, dict[str, PersonPose2D]]:
    """Joints of every camera at the image times of the first one, for checks that compare images of one instant."""
    names = list(tracks)
    instants = tracks[names[0]].times_sec + float(offsets_sec[names[0]])
    poses: dict[int, dict[str, PersonPose2D]] = {index: {} for index in range(len(instants))}
    for name, track in tracks.items():
        measured = np.concatenate([track.keypoints_xy, track.scores[..., None]], axis=2).astype(float)
        between, inside = _interpolated(track, measured, instants - float(offsets_sec[name]))
        body = between.shape[1]
        for index in np.flatnonzero(inside):
            whole = np.full((COCO_WHOLEBODY_KEYPOINTS, 3), np.nan)
            whole[:body] = between[index]
            valid = np.isfinite(whole).all(axis=1)
            poses[index][name] = PersonPose2D(name, int(index), whole[:, :2], np.where(valid, whole[:, 2], 0.0), valid)
    return poses


def _interpolated(track: PoseTrack, values: np.ndarray, wanted_sec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values between the two images around every wanted time, and where the images are close enough for that."""
    after = np.clip(np.searchsorted(track.times_sec, wanted_sec), 1, len(track.times_sec) - 1)
    gap = track.times_sec[after] - track.times_sec[after - 1]
    inside = (wanted_sec >= track.times_sec[0]) & (wanted_sec <= track.times_sec[-1]) & (gap <= _LONGEST_GAP_SEC)
    weight = ((wanted_sec - track.times_sec[after - 1]) / gap)[:, None, None]
    return values[after - 1] * (1.0 - weight) + values[after] * weight, inside


def refuse_parts_that_differ(offsets_by_part: Sequence[Mapping[str, float]], refined: bool) -> None:
    """Two hand raises of one recording must give the same start times; their mean would be wrong for both.

    Without a calibration every difference is known to about one frame, so that much is allowed between them.
    """
    names = list(offsets_by_part[0])
    changes = {}
    for first, second in combinations(names, 2):
        found = [float(offsets[second]) - float(offsets[first]) for offsets in offsets_by_part]
        changes[first, second] = max(found, key=lambda value: abs(value - found[0])) - found[0]
    _refuse_changed_times(changes, _MAX_DRIFT_SEC if refined else _MAX_MOTION_LOOP_SEC)


def _refuse_changed_times(changes_sec: Mapping[tuple[str, str], float], limit_sec: float = _MAX_DRIFT_SEC) -> None:
    drifting = {pair: change for pair, change in changes_sec.items() if abs(change) > limit_sec}
    if drifting:
        listing = ", ".join(f"{_listing([pair])}: {change * 1000:.0f} ms" for pair, change in drifting.items())
        suspects = suspected_cameras(drifting)
        raise VideoClockError(
            "clock_changed",
            f"The start-time difference changes during the recording ({listing}); at least one video does not hold "
            f"the true time of its frames; suspected: {', '.join(suspects)}.",
            suspects=suspects, changes=listing,
        )


def _listing(pairs: Iterable[tuple[str, str]]) -> str:
    return ", ".join(f"{first}-{second}" for first, second in pairs)


def suspected_cameras(pairs: Iterable[tuple[str, str]]) -> list[str]:
    """The cameras that most of the contradicting pairs share; both when two cameras contradict each other."""
    counts = Counter(name for pair in pairs for name in pair)
    return [name for name, count in counts.items() if count == max(counts.values())]


def clock_drifts(
    tracks: Mapping[str, PoseTrack], calibrations: Mapping[str, CameraCalibration], offsets_sec: Mapping[str, float]
) -> dict[tuple[str, str], float]:
    """Per camera pair: by how many seconds the start-time difference changes from the early to the late movement.

    Two videos with true frame times keep one difference to the end. It changes when the times stored
    in a file are not the times at which its images were taken.
    """
    drifts: dict[tuple[str, str], float] = {}
    for first, second in combinations(tracks, 2):
        track = tracks[first]
        coarse = float(offsets_sec[second]) - float(offsets_sec[first])
        in_second = track.times_sec - coarse
        shared = (in_second >= tracks[second].times_sec[0]) & (in_second <= tracks[second].times_sec[-1])
        samples = np.repeat(track.times_sec, _moving_joints(track).sum(axis=1) * shared)
        if not len(samples):
            continue
        early, middle, late = np.percentile(samples, (25, 50, 75))
        if late - early < _DRIFT_MIN_SPAN_SEC:
            continue
        shifts = coarse + np.arange(-_FINE_RANGE_SEC, _FINE_RANGE_SEC + 1e-9, _FINE_STEP_SEC)
        found = []
        for part in (track.times_sec < middle, track.times_sec >= middle):
            if np.count_nonzero(part) < 10:
                break
            half = PoseTrack(track.times_sec[part], track.keypoints_xy[part], track.scores[part])
            errors, _ = _epipolar_errors(half, tracks[second], calibrations[first], calibrations[second], shifts)
            if not np.all(np.isfinite(errors)) or errors.min() > _FINE_MAX_ERROR_RATIO * np.median(errors):
                break
            found.append(float(shifts[int(np.argmin(errors))]))
        if len(found) == 2:
            drifts[first, second] = found[1] - found[0]
    return drifts


def _confident_points(track: PoseTrack, minimum_score: float) -> np.ndarray:
    return np.where((track.scores >= minimum_score)[..., None], track.keypoints_xy, np.nan)


def _torso_px(xy: np.ndarray) -> float | None:
    lengths = np.linalg.norm(xy[:, _SHOULDERS].mean(axis=1) - xy[:, _HIPS].mean(axis=1), axis=1)
    lengths = lengths[np.isfinite(lengths)]
    return float(np.median(lengths)) if len(lengths) >= 10 else None


def _vertical_motion(track: PoseTrack, only_raises: bool) -> _Motion:
    """Upward speed of wrists and ankles in torso lengths per second on a common time grid."""
    xy = _confident_points(track, _MIN_SCORE)
    torso = _torso_px(xy)
    times = track.times_sec
    grid = np.arange(np.ceil(times[0] * GRID_HZ), np.floor(times[-1] * GRID_HZ) + 1.0) / GRID_HZ
    velocity = np.zeros((len(_MOVING_JOINTS), len(grid)))
    known = np.zeros_like(velocity)
    for row, joint in enumerate(_MOVING_JOINTS):
        height, seen = _on_grid(times, -xy[:, joint, 1] / torso, grid)
        speed = gaussian_filter1d(height, _SMOOTHING_SEC * GRID_HZ, order=1) * GRID_HZ
        known[row] = gaussian_filter1d(seen.astype(float), _SMOOTHING_SEC * GRID_HZ) > 0.95
        velocity[row] = speed * known[row]
    raises = _hand_raises(times, xy, torso)
    if only_raises:
        near = np.zeros(len(grid), dtype=bool)
        for start, end in raises:
            near |= (grid >= start - _RAISE_MARGIN_SEC) & (grid <= end + _RAISE_MARGIN_SEC)
        velocity = velocity * near
    return _Motion(float(grid[0]), velocity, known, len(raises))


def _on_grid(times: np.ndarray, values: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values interpolated to the grid, and where a measurement is close enough to trust."""
    finite = np.isfinite(values)
    if np.count_nonzero(finite) < 2:
        return np.zeros(len(grid)), np.zeros(len(grid), dtype=bool)
    measured = times[finite]
    after = np.clip(np.searchsorted(measured, grid), 1, len(measured) - 1)
    seen = (measured[after] - measured[after - 1] <= _LONGEST_GAP_SEC) & (grid >= measured[0]) & (grid <= measured[-1])
    return np.interp(grid, measured, values[finite]), seen


def _hand_raises(times: np.ndarray, xy: np.ndarray, torso: float) -> list[tuple[float, float]]:
    """Times during which a wrist was clearly above its shoulder and came down again."""
    raises = []
    for shoulder, wrist in zip(_SHOULDERS, (9, 10), strict=True):
        height = (xy[:, shoulder, 1] - xy[:, wrist, 1]) / torso
        finite = np.isfinite(height)
        up = height[finite] > _RAISED_ABOVE_SHOULDER
        seconds = times[finite]
        edges = np.flatnonzero(np.diff(np.r_[False, up, False].astype(int)))
        for start, end in zip(edges[::2], edges[1::2], strict=True):
            if start == 0 or end == len(up):
                continue
            if _RAISE_DURATION_SEC[0] <= seconds[end - 1] - seconds[start] <= _RAISE_DURATION_SEC[1]:
                raises.append((float(seconds[start]), float(seconds[end - 1])))
    return raises


def _best_shift(first: _Motion, second: _Motion, max_offset_sec: float) -> tuple[float, float, float]:
    """Seconds to add to the second camera's time, its agreement and the best other answer's."""

    def slide(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return sum(fftconvolve(a, b[::-1]) for a, b in zip(left, right, strict=True))

    a, b = first.velocity, second.velocity
    energy_a = slide(a * a, second.known)
    energy_b = slide(first.known, b * b)
    shifts = np.arange(-(b.shape[1] - 1), a.shape[1]) / GRID_HZ + first.first_time_sec - second.first_time_sec
    # Without this, two still stretches or a sliver of overlap could look like a perfect match.
    usable = (
        (energy_a > _MIN_SHARED_MOVEMENT * np.sum(a * a))
        & (energy_b > _MIN_SHARED_MOVEMENT * np.sum(b * b))
        & (np.abs(shifts) <= max_offset_sec)
    )
    if not np.any(usable):
        return 0.0, 0.0, 0.0
    agreement = np.full(len(shifts), -1.0)
    agreement[usable] = slide(a, b)[usable] / np.sqrt(energy_a[usable] * energy_b[usable])
    best = int(np.argmax(agreement))
    offset = float(shifts[best])
    if 0 < best < len(shifts) - 1 and usable[best - 1] and usable[best + 1]:
        before, middle, after = agreement[best - 1 : best + 2]
        if before - 2.0 * middle + after < 0.0:
            offset += 0.5 * (before - after) / (before - 2.0 * middle + after) / GRID_HZ
    others = agreement[np.abs(shifts - shifts[best]) > _OTHER_ANSWER_SEC]
    return offset, float(agreement[best]), float(max(others.max(initial=0.0), 0.0))


def _epipolar_errors(
    first: PoseTrack,
    second: PoseTrack,
    first_camera: CameraCalibration,
    second_camera: CameraCalibration,
    shifts_sec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """At every time shift: how far moving joints stray from their epipolar line, and the constant part.

    The constant part of each joint comes from the calibration and the pose model, not
    from time, so it is taken out of the first number and returned as the second.
    """
    rotation_first, rotation_second = (cv2.Rodrigues(c.rotation_vector)[0] for c in (first_camera, second_camera))
    rotation = rotation_second @ rotation_first.T
    x, y, z = second_camera.translation_vector - rotation @ first_camera.translation_vector
    essential = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]) @ rotation
    points_first = _normalised_points(first, first_camera)
    points_second = _normalised_points(second, second_camera)
    moving = _moving_joints(first)
    focal = _mean_focal(first_camera, second_camera)
    errors = np.full(len(shifts_sec), np.nan)
    constants = np.full(len(shifts_sec), np.nan)
    for index, shift in enumerate(shifts_sec):
        other, inside = _interpolated(second, points_second, first.times_sec - shift)
        other[~inside] = np.nan
        lines_second = points_first @ essential.T
        lines_first = other @ essential
        size = np.sqrt(np.sum(lines_second[..., :2] ** 2, axis=2) + np.sum(lines_first[..., :2] ** 2, axis=2))
        distance = np.sum(lines_second * other, axis=2) / size * focal
        seen = np.any(np.isfinite(distance), axis=0)
        constant = np.full(distance.shape[1], np.nan)
        constant[seen] = np.nanmedian(distance[:, seen], axis=0)
        used = np.abs(distance - constant)[moving]
        used = used[np.isfinite(used)]
        if len(used) >= _FINE_MIN_POINTS:
            errors[index] = np.median(used)
            constants[index] = np.median(np.abs(constant[seen]))
    return errors, constants


def _mean_focal(first: CameraCalibration, second: CameraCalibration) -> float:
    return float(first.intrinsic_matrix[0, 0] + second.intrinsic_matrix[0, 0]) / 2.0


def _normalised_points(track: PoseTrack, camera: CameraCalibration) -> np.ndarray:
    xy = track.keypoints_xy[:, 5:17].astype(float)
    known = np.isfinite(xy).all(axis=2) & (track.scores[:, 5:17] >= _FINE_MIN_SCORE)
    flat = cv2.undistortPoints(
        np.where(known[..., None], xy, 0.0).reshape(-1, 1, 2), camera.intrinsic_matrix, camera.distortion_coefficients
    ).reshape(xy.shape)
    flat[~known] = np.nan
    return np.concatenate([flat, np.ones_like(flat[..., :1])], axis=2)


def _moving_joints(track: PoseTrack) -> np.ndarray:
    """Joints 5-16 that move fast enough for a time shift to be visible."""
    xy = _confident_points(track, _FINE_MIN_SCORE)
    torso = _torso_px(xy)
    if torso is None:
        return np.zeros((len(xy), 12), dtype=bool)
    frame_sec = float(np.median(np.diff(track.times_sec)))
    moving = np.zeros((len(xy), 12), dtype=bool)
    for column, joint in enumerate(range(5, 17)):
        seen = np.isfinite(xy[:, joint, 0])
        if np.count_nonzero(seen) < 2:
            continue
        # Smoothed, because frame-to-frame jitter of a still joint is fast too.
        velocity = [
            gaussian_filter1d(
                np.interp(track.times_sec, track.times_sec[seen], xy[seen, joint, axis]),
                _SMOOTHING_SEC / frame_sec,
                order=1,
            )
            for axis in (0, 1)
        ]
        moving[:, column] = seen & (np.hypot(*velocity) / frame_sec / torso > _FINE_MIN_SPEED)
    return moving


def _solve_offsets(
    camera_ids: list[str], reference: str, pairs: dict[tuple[str, str], float], max_disagreement_sec: float, advice: str,
    unseen: Sequence[str] = (),
) -> tuple[dict[str, float], float]:
    """One offset per camera that fits all pairs, and how far the worst pair is from it."""
    linked = {reference}
    while True:
        reached = linked | {name for pair in pairs if linked & set(pair) for name in pair}
        if reached == linked:
            break
        linked = reached
    missing = [name for name in camera_ids if name not in linked]
    if missing:
        raise Refusal(
            "offsets_unknown", f"No reliable start-time difference between {reference} and: {', '.join(missing)}. {advice}",
            reference=reference, missing=", ".join(missing),
            unseen=f" El kaldırma şu telefonlarda görülmedi: {', '.join(unseen)}." if unseen else "",
        )  # fmt: skip
    others = [name for name in camera_ids if name != reference]
    matrix = np.array([[float(name == second) - float(name == first) for name in others] for first, second in pairs])
    measured = np.array(list(pairs.values()))
    solution = np.linalg.lstsq(matrix, measured, rcond=None)[0]
    disagreement = float(np.max(np.abs(matrix @ solution - measured)))
    if disagreement > max_disagreement_sec:
        raise Refusal(
            "offsets_contradict",
            f"The camera pairs contradict each other about the start times ({disagreement * 1000:.0f} ms); "
            "no offset was accepted.",
            disagreement_ms=disagreement * 1000.0,
        )
    return {reference: 0.0, **{name: float(value) for name, value in zip(others, solution, strict=True)}}, (
        disagreement * 1000.0
    )

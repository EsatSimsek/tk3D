"""Where in a continuous recording the poomsae is: it begins and ends with the athlete standing still."""

from __future__ import annotations

import numpy as np

from .refusals import Refusal
from .start_time_offsets import PoseTrack

STEP_SEC = 0.2
# Joints that must be seen to say that the whole body stands still: shoulders, wrists, hips, knees, ankles.
_JOINTS = (5, 6, 9, 10, 11, 12, 13, 14, 15, 16)
_MIN_SCORE = 0.5
_MIN_SEEN_JOINTS = 8
_SPAN_SEC = 1.0
# Torso lengths. In our own recording (two cameras, six movements) the ready stance and the final
# stance wander 0.05-0.15 within a second, and no second inside the poomsae less than 0.19.
_STILL_RANGE = 0.15
_MIN_STILL_SEC = 1.1
# Parts of the first and last standing that are kept.
_KEPT_STILL_SEC = 2.0
_MIN_PERFORMANCE_SEC = 4.0


def find_performance(
    tracks: dict[str, PoseTrack], offsets_sec: dict[str, float], earliest_sec: float = 0.0
) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """Common start and end time of the poomsae, and every period of standing still it was read from.

    The first and the last time that the whole body stands still in at least two cameras bound the
    performance, so walking in before it and walking out after it are left out.
    """
    first = max(earliest_sec, min(offsets_sec[name] + float(track.times_sec[0]) for name, track in tracks.items()))
    last = max(offsets_sec[name] + float(track.times_sec[-1]) for name, track in tracks.items())
    grid = np.arange(first, last - _SPAN_SEC + 1e-9, STEP_SEC)
    moved = np.stack([_largest_moves(track, grid - offsets_sec[name]) for name, track in tracks.items()])
    still = (np.isfinite(moved).sum(axis=0) >= 2) & ~np.any(moved > _STILL_RANGE, axis=0)
    periods = []
    edges = np.flatnonzero(np.diff(np.r_[False, still, False].astype(int)))
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        period = float(grid[start]), float(grid[end - 1] + _SPAN_SEC)
        if period[1] - period[0] >= _MIN_STILL_SEC:
            periods.append(period)
    if len(periods) < 2 or periods[-1][0] - periods[0][1] < _MIN_PERFORMANCE_SEC:
        raise Refusal(
            "performance_not_found",
            f"The start and end of the performance were not found after {first:.1f} s: the athlete stood still "
            f"{len(periods)} time(s) in two cameras at once.",
            after_sec=first, times=len(periods),
        )
    begin, finish = periods[0], periods[-1]
    return (max(begin[0], begin[1] - _KEPT_STILL_SEC), min(finish[1], finish[0] + _KEPT_STILL_SEC)), periods


def _largest_moves(track: PoseTrack, starts_sec: np.ndarray) -> np.ndarray:
    """For the second after every start: how far the joints wander, in torso lengths; NaN where the body is not seen."""
    points = np.where((track.scores >= _MIN_SCORE)[..., None], track.keypoints_xy, np.nan)[:, list(_JOINTS)]
    torso = np.linalg.norm(points[:, 0:2].mean(axis=1) - points[:, 4:6].mean(axis=1), axis=1)
    result = np.full(len(starts_sec), np.nan)
    if not np.isfinite(torso).any():
        return result
    size = float(np.nanpercentile(torso, 75))
    usual_step = float(np.median(np.diff(track.times_sec))) if len(track.times_sec) > 1 else _SPAN_SEC
    needed = max(int(0.7 * _SPAN_SEC / usual_step), 3)
    for index, start in enumerate(starts_sec):
        rows = slice(*np.searchsorted(track.times_sec, (start - 1e-6, start + _SPAN_SEC + 1e-6)))
        part = points[rows]
        seen = np.isfinite(part[..., 0]).sum(axis=0) >= needed
        if np.count_nonzero(seen) < _MIN_SEEN_JOINTS:
            continue
        spread = np.linalg.norm(np.nanpercentile(part[:, seen], 90, axis=0) - np.nanpercentile(part[:, seen], 10, axis=0), axis=1)
        result[index] = float(np.sort(spread)[-2]) / size  # one jumping joint is not a movement
    return result

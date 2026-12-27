from __future__ import annotations

import numpy as np
import pytest

from src.performance_window import find_performance
from src.start_time_offsets import PoseTrack

STANDING = np.array(
    [[0, 0]] * 5 + [[-20, 30], [20, 30], [-25, 60], [25, 60], [-15, 85], [15, 85], [-12, 90], [12, 90],
                    [-13, 140], [13, 140], [-14, 190], [14, 190]], float
)  # fmt: skip
OFFSETS = {"a": 0.0, "b": 3.4, "c": -1.2}


def _track(name: str, still: list[tuple[float, float]], seconds: float = 60.0, unseen_before: float = 0.0) -> PoseTrack:
    """The athlete steps and waves all the time except while standing still."""
    local = np.arange(0.0, seconds, 0.2)
    common = local + OFFSETS[name]
    moving = np.ones(len(local))
    for start, end in still:
        moving[(common >= start) & (common <= end)] = 0.0
    phase = np.cumsum(moving) * 0.2
    points = STANDING[None].repeat(len(local), axis=0)
    points[..., 0] += 60.0 * np.sin(1.7 * phase)[:, None]
    points[:, 9:11, 1] -= 50.0 * np.sin(2.3 * phase)[:, None] ** 2
    points += np.random.default_rng(len(name) + int(seconds)).normal(0.0, 0.8, points.shape)
    scores = np.full((len(local), 17), 0.9)
    scores[common < unseen_before] = 0.1
    return PoseTrack(local, points, scores)


def test_the_poomsae_is_taken_from_the_first_to_the_last_standing() -> None:
    still = [(20.0, 24.0), (33.0, 34.4), (45.0, 48.0)]
    tracks = {name: _track(name, still) for name in OFFSETS}
    (start, end), periods = find_performance(tracks, OFFSETS, earliest_sec=10.0)
    assert start == pytest.approx(22.0, abs=0.5)  # two seconds of the ready stance are enough
    assert end == pytest.approx(47.0, abs=0.5)
    assert len(periods) == 3


def test_standing_with_the_board_or_out_of_sight_is_not_the_ready_stance() -> None:
    still = [(6.0, 9.0), (14.0, 16.0), (25.0, 28.0), (45.0, 48.0)]
    # Before 18 s only one camera sees the whole body; the board is gone at 10 s.
    tracks = {name: _track(name, still, unseen_before=0.0 if name == "a" else 18.0) for name in OFFSETS}
    (start, _), _ = find_performance(tracks, OFFSETS, earliest_sec=10.0)
    assert start == pytest.approx(26.0, abs=0.5)


@pytest.mark.parametrize("still", [[], [(20.0, 23.0)]])
def test_without_two_standings_nothing_is_guessed(still) -> None:
    tracks = {name: _track(name, still) for name in OFFSETS}
    with pytest.raises(ValueError, match="start and end of the performance were not found"):
        find_performance(tracks, OFFSETS)

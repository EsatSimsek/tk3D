from __future__ import annotations

import numpy as np

from src.poomsae_scoring import technical_accuracy_metrics as metrics


def _kick_points(landing_height: float = 0.08) -> np.ndarray:
    """A right front kick: stand, fold the knee, snap out, fold back, land."""
    points = np.full((30, 133, 3), np.nan)
    points[:, 11] = (-0.12, 0.0, 0.95)
    points[:, 12] = (0.12, 0.0, 0.95)
    points[:, 13] = (-0.12, 0.0, 0.50)
    points[:, 15] = (-0.12, 0.0, 0.08)
    for frame in range(30):
        if frame < 10:
            knee, ankle = (0.12, 0.0, 0.50), (0.12, 0.0, 0.08)
        elif frame < 16:
            knee, ankle = (0.12, 0.30, 0.75), (0.12, 0.10, 0.45)    # chamber: knee folded
        elif frame < 20:
            knee, ankle = (0.12, 0.30, 0.78), (0.12, 0.75, 0.82)    # snap: leg extended
        elif frame < 25:
            knee, ankle = (0.12, 0.30, 0.75), (0.12, 0.12, 0.45)    # rechamber: folded again
        else:
            knee, ankle = (0.12, 0.40, 0.50), (0.12, 0.50, landing_height)
        points[frame, 14] = knee
        points[frame, 16] = ankle
    return points


ANCHORS = {"kick_execution": 10, "kick_apex": 17, "rechamber": 20, "landing": 26}


def test_chamber_is_read_at_the_folded_knee_not_at_the_movement_start() -> None:
    arrays = {"points": _kick_points()}
    chamber = metrics._kick_chamber_frame(arrays, ANCHORS, "right")
    assert 10 <= chamber <= 15
    assert metrics._leg_angle(arrays, chamber, "right") < 100.0
    # The movement start (frame 0) is a straight standing leg: reading the chamber
    # there would fail every kick against a "knee folded" threshold.
    assert metrics._leg_angle(arrays, 0, "right") > 170.0
    assert metrics._kick_chamber_frame(arrays, {"kick_apex": 17}, "right") is None


def test_retraction_and_landing_are_measured_not_just_present() -> None:
    arrays = {"points": _kick_points()}
    assert metrics._kick_retracted(arrays, 17, 20, 26, "right", 30.0) is True
    straight = _kick_points()
    straight[20:25, 16] = (0.12, 0.75, 0.82)   # the leg stays out: no rechamber
    assert metrics._kick_retracted({"points": straight}, 17, 20, 24, "right", 30.0) is False
    assert metrics._kick_landed(arrays, 26, 29, "right", "left", 0.05) is True
    hovering = {"points": _kick_points(landing_height=0.30)}
    assert metrics._kick_landed(hovering, 26, 29, "right", "left", 0.05) is False
    assert metrics._kick_landed(arrays, None, 29, "right", "left", 0.05) is None

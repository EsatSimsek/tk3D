import numpy as np
import pytest

from src.motion_timing_validation import (
    LIMBS, captured_stop, clock_offset_frames, compare_strike_ends, reference_wholebody, strike_end, summarize_stops, summarize_strikes,
)
from src.poomsae_scoring.fixation import prepare_fixation_signals

FPS = 30.0
NAMES = ["head", *LIMBS]


def _performance(shift=0.0, frames=240, late_hand=0.0):
    """A body whose left knee bends and whose left hand strikes at 2, 4 and 6 s; ``shift`` in frames."""
    t = (np.arange(frames) - shift) / FPS
    points = np.zeros((frames, len(NAMES), 3))
    heights = {"shoulder": 1.4, "elbow": 1.2, "wrist": 1.0, "hip": 0.9, "knee": 0.5, "ankle": 0.1}
    for index, name in enumerate(NAMES[1:], start=1):
        side, part = name.split("_")
        points[:, index] = [0.15 if side == "right" else -0.15, 0.0, heights[part]]
    points[:, 0] = [0, 0, 1.6]
    for side, rate in (("left", 0.5), ("right", 0.37)):
        points[:, NAMES.index(f"{side}_knee"), 1] = 0.15 + 0.12 * np.sin(2 * np.pi * rate * t)
    for strike in (2.0, 4.0, 6.0):
        points[:, NAMES.index("left_wrist"), 1] += 0.25 * (1 + np.tanh((t - strike - late_hand) * 9)) * (1 if strike != 4.0 else -1)
    return points


def _signals(points):
    whole, quality = reference_wholebody(points, NAMES)
    return whole, prepare_fixation_signals(whole, FPS, quality=quality)


def test_the_clock_offset_is_read_from_the_knees_and_removed():
    truth, reference = _signals(_performance())
    system, signals = _signals(_performance(shift=2.4))
    clock = clock_offset_frames(system, truth, FPS)
    assert clock["status"] == "found" and clock["frames"] == pytest.approx(2.4, abs=0.1)
    rows = compare_strike_ends(signals, reference, clock["frames"], FPS)
    assert len(rows) == 3 and all(abs(row["error_ms"]) < 10 for row in rows)


def test_a_late_hand_is_not_hidden_in_the_clock_offset():
    truth, reference = _signals(_performance())
    system, signals = _signals(_performance(late_hand=2 / FPS))
    clock = clock_offset_frames(system, truth, FPS)
    assert clock["frames"] == pytest.approx(0.0, abs=0.05)
    errors = [row["error_ms"] for row in compare_strike_ends(signals, reference, clock["frames"], FPS)]
    assert errors == pytest.approx([2000 / FPS] * 3, abs=10)


def test_unrelated_motion_has_no_clock_offset():
    truth, _ = _signals(_performance())
    noise = truth.copy()
    noise[:, [13, 14]] += np.random.default_rng(1).normal(0, 0.3, noise[:, [13, 14]].shape)
    assert clock_offset_frames(noise, truth, FPS)["status"] == "not_found"


def test_a_strike_whose_end_is_hidden_is_reported_and_not_measured():
    truth, reference = _signals(_performance())
    system = truth.copy()
    system[60:75, LIMBS["left_wrist"]] = np.nan
    valid = np.all(np.isfinite(system), axis=2)
    signals = prepare_fixation_signals(system, FPS, quality={
        "reliability_valid_mask": valid, "used_cameras": np.where(valid, 3, 0), "reprojection_error": np.zeros(valid.shape)})
    summary = summarize_strikes(compare_strike_ends(signals, reference, 0.0, FPS))
    assert summary["captured_strikes"] == 3 and summary["read"] == 2 and sum(summary["not_read"].values()) == 1


def test_strike_end_is_interpolated_and_stops_at_a_faster_strike():
    assert strike_end(np.array([0.0, 2.0, 1.0, 0.4, 0.1]), 1, 0.35, 10) == (pytest.approx(2.5), "read")
    assert strike_end(np.array([0.0, 2.0, 1.0, 3.0, 0.1]), 1, 0.35, 10) == (None, "faster_strike_follows")
    assert strike_end(np.array([0.0, 2.0, 1.8, 1.7]), 1, 0.35, 10) == (None, "no_slowdown")


def test_a_captured_stop_needs_the_whole_body_and_a_lost_marker_is_unknown():
    truth, reference = _signals(_performance())
    assert captured_stop(reference, truth, 75, 105, FPS)["status"] == "held"
    walking = truth.copy()
    walking[:, LIMBS["right_ankle"], 0] += np.arange(len(truth)) * 0.05
    assert captured_stop(reference, walking, 75, 105, FPS)["status"] == "not_held"
    lost = truth.copy()
    lost[70:110, LIMBS["right_ankle"]] = np.nan
    assert captured_stop(reference, lost, 75, 105, FPS)["status"] == "unknown"


def test_unclear_results_are_not_counted_as_agreement():
    rows = [{"capture": a, "image": b, "points_3d": "not_observed"} for a, b in
            (("held", "held"), ("not_held", "not_held"), ("not_held", "held"), ("held", "not_held"), ("held", "unclear"), ("unknown", "held"))]
    summary = summarize_stops(rows)
    assert (summary["both_clear"], summary["agree"], summary["false_stop"], summary["missed_stop"]) == (4, 2, 1, 1)
    assert summary["points_3d_found_of_captured_stops"] == [0, 3]

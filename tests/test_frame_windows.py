"""Windows keep their time at every frame rate and stay as they were at 60 (AD-099)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.frame_windows import frames_at_rate, odd_window_at_rate, radius_at_rate
from src.multiview_application import window_at_rate
from src.poomsae_scoring import derive_athlete_local_direction_reference, load_poomsae_spec
from src.poomsae_scoring.automatic_segmentation import build_automatic_segmentation_diagnostics, build_segmentation_timeline
from src.poomsae_scoring.direction_reference import load_direction_reference_config
from src.poomsae_scoring.end_moment_strips import WINDOW_FRAMES, strip_windows
from src.poomsae_scoring.synthetic_performance import Scenario, generate_performance
from src.poomsae_scoring.technique_rules import evaluate_technique_rules, load_technique_rules
from tests.ideal_athlete import PROFILE_PATH, SPEC_PATH

CATALOGUE = Path(__file__).resolve().parents[1] / "config/scoring/technique_rules/taegeuk_1_technique_rules_v1.yaml"


@pytest.mark.parametrize("fps", [60.0, 59.94])
def test_nothing_changes_at_sixty_frames_per_second(fps: float) -> None:
    for count in range(1, 40):
        assert frames_at_rate(count, fps) == count
        assert radius_at_rate(count, fps) == count
    for window in range(1, 40, 2):
        assert odd_window_at_rate(window, fps) == window
        assert window_at_rate(window, 2, fps) == window


@pytest.mark.parametrize("fps", [24.0, 25.0, 29.97, 30.0, 50.0, 120.0, 240.0])
def test_a_window_lasts_as_long_at_another_rate(fps: float) -> None:
    """Never further off than the frames allow: one frame for a centred window, half a frame for a count."""
    for reference in (4, 5, 12, 30):
        assert abs(frames_at_rate(reference, fps) / fps - reference / 60.0) <= 0.5 / fps + 1e-9
    for radius in (3, 5):
        assert abs((2 * radius_at_rate(radius, fps) + 1) / fps - (2 * radius + 1) / 60.0) <= 1.0 / fps + 1e-9
    for window in (9, 11):
        chosen = window_at_rate(window, 2, fps)
        assert chosen % 2 == 1 and chosen >= 5  # a parabola through three points would smooth nothing
        assert abs(chosen / fps - window / 60.0) <= 1.0 / fps + 0.021


def test_special_values_keep_their_meaning() -> None:
    assert window_at_rate(1, 2, 30.0) == 1  # no smoothing stays no smoothing
    assert radius_at_rate(0, 30.0) == 0  # a single frame stays a single frame
    assert frames_at_rate(2, 10.0) == 1
    assert (window_at_rate(11, 2, 30.0), window_at_rate(9, 2, 30.0), frames_at_rate(12, 30.0)) == (5, 5, 6)
    for wrong in (0.0, -30.0, float("nan")):
        with pytest.raises(ValueError, match="frame rate"):
            frames_at_rate(5, wrong)


def _chain(scenario: Scenario, step: int) -> tuple[dict, dict, list]:
    spec = load_poomsae_spec(SPEC_PATH)
    data = generate_performance(spec["movements"], scenario)
    pose = {"keypoints_3d_world": data["points"][::step], "sample_fps": data["fps"] / step,
            **{key: value[::step] for key, value in data["quality"].items()}}
    segmentation, _ = build_automatic_segmentation_diagnostics(pose, spec)
    timeline = build_segmentation_timeline(segmentation, spec, timeline_id="t", source_binding={
        "session_id": "s", "run_id": "r", "pose_file": "p.json", "pose_file_sha256": "a" * 64})
    direction = derive_athlete_local_direction_reference(pose, spec, timeline, load_direction_reference_config(PROFILE_PATH))
    report = evaluate_technique_rules(
        pose, spec, timeline, load_technique_rules(CATALOGUE), direction_reference=direction["reference"], foot_length_m=0.191)
    return segmentation, report, data["truth"]


def test_a_recording_of_thirty_frames_reads_the_same_time_and_warns_of_nothing() -> None:
    scenario = Scenario("rate", seed=91, noise_m=0.010)
    (_, full, truth), (half_segments, half, _) = _chain(scenario, 1), _chain(scenario, 2)
    assert half["form_findings"] == [] and [item["movement_id"] for item in half_segments["segments"]] == [
        item["movement_id"] for item in truth]
    ends = {item["movement_id"]: item["anchors"]["fixation"] / 30.0 for item in half_segments["segments"]}
    assert max(abs(ends[row["movement_id"]] - row["fixation"] / 60.0) for row in truth) <= 0.1

    def seconds(report: dict, fps: float) -> set[float]:
        rows = [item for section in report["sections"] for item in section["results"] if item["rule_id"] == "G-03" and item["evidence"]]
        return {(row["evidence"]["end_frame"] - row["evidence"]["start_frame"] + 1) / fps for row in rows}

    assert max(seconds(full, 60.0)) == pytest.approx(11 / 60.0)
    assert max(seconds(half, 30.0)) == pytest.approx(5 / 30.0)  # it was 11 / 30


@pytest.mark.parametrize(("scenario", "expected"), [
    (Scenario("kick", seed=92, noise_m=0.010, without_kick=("M14",)), ("kick_missing", ["M14"])),
    (Scenario("twice", seed=93, noise_m=0.010, repeated=("M05",)), ("repeated", ["M05"])),
    (Scenario("left", seed=94, noise_m=0.010, left_out=("M10",)), ("left_out", ["M10"])),
    # An inner block on the spot is above the motion threshold for only two frames at this rate.
    (Scenario("inner block", seed=11, noise_m=0.010, repeated=("M07",)), ("repeated", ["M07"])),
    # The chamber of the second low block takes the place of the punch that follows.
    (Scenario("low block", seed=22, noise_m=0.010, repeated=("M11",)), ("repeated", ["M11"])),
])
def test_form_errors_are_found_at_thirty_frames_too(scenario: Scenario, expected: tuple[str, list[str]]) -> None:
    findings = _chain(scenario, 2)[1]["form_findings"]
    assert [(item["kind"], item["movement_ids"]) for item in findings] == [expected]


def test_the_strip_for_marking_the_end_shows_the_same_time() -> None:
    report = {"frame_count": 400, "fps": 60.0, "segments": [{"movement_id": "M01", "anchors": {"execution": 100, "fixation": 110}}]}
    full, half = strip_windows(report)[0], strip_windows({**report, "fps": 30.0})[0]
    assert full["end_frame"] - full["start_frame"] + 1 == WINDOW_FRAMES
    assert half["end_frame"] - half["start_frame"] + 1 == WINDOW_FRAMES // 2
    assert np.isclose((100 - half["start_frame"]) / 30.0, (100 - full["start_frame"]) / 60.0)

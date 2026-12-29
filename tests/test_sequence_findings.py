"""What was left out, done twice or done without its kick, on small constructed cases.

The whole chain, from the points to the event, is tried in ``test_rule_error_coverage``.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from src.poomsae_scoring.contracts import ScoringContractError, load_poomsae_spec, validate_movement_timeline
from src.poomsae_scoring.direction_reference import derive_athlete_local_direction_reference, load_direction_reference_config
from src.poomsae_scoring.rule_events import REASON_LABELS, _form_text
from src.poomsae_scoring.sequence_findings import (
    doubtful_movements,
    extra_techniques,
    kick_evidence,
    kick_finding,
    left_out_movements,
    stands_ready,
)
from src.poomsae_scoring.synthetic_performance import _body_pose
from tests.ideal_athlete import PROFILE_PATH, SPEC_PATH

FPS = 60.0
ORDER = [f"M{index:02d}" for index in range(1, 19)]


def _standing(frames: int = 120) -> np.ndarray:
    pose = _body_pose()
    pose[15], pose[16] = (-0.12, 0.0, 0.08), (0.12, 0.0, 0.08)
    pose[13], pose[14] = (pose[11] + pose[15]) / 2.0, (pose[12] + pose[16]) / 2.0
    pose[9], pose[10] = (-0.12, 0.18, 1.0), (0.12, 0.18, 1.0)
    return np.repeat(pose[None], frames, axis=0)


def _leg_swing(points: np.ndarray, degrees: float, at: int = 60, frames: int = 20) -> np.ndarray:
    """The straight right leg swings forward from the hip and back."""
    points = points.copy()
    hip, length = points[0, 12], points[0, 12, 2] - points[0, 16, 2]
    for frame in range(at - frames, at + frames + 1):
        angle = np.radians(degrees) * 0.5 * (1.0 + np.cos(np.pi * (frame - at) / frames))
        way = np.asarray([0.0, np.sin(angle), -np.cos(angle)])
        points[frame, 14], points[frame, 16] = hip + 0.5 * length * way, hip + length * way
    return points


@pytest.mark.parametrize(("degrees", "status"), [(0.0, "not_seen"), (30.0, "not_seen"), (45.0, "unclear"), (60.0, "seen"), (95.0, "seen")])
def test_a_low_kick_is_not_called_missing(degrees: float, status: str) -> None:
    """A straight leg at 30 degrees lifts the foot by 0.13 of its length, a walking step by up to 0.12."""
    evidence = kick_evidence(_leg_swing(_standing(), degrees), "right", 10, 110, FPS, 0.75)
    assert evidence["status"] == status
    assert evidence["front_rise"] == pytest.approx(1.0 - np.cos(np.radians(degrees)), abs=0.02)
    assert evidence["side"] == "right"


def test_a_kick_that_was_chambered_only_is_not_called_missing() -> None:
    points = _standing()
    points[50:71, 14] += [0.0, 0.30, 0.30]  # the knee is raised, the foot hangs under it
    points[50:71, 16] += [0.0, 0.05, 0.15]
    assert kick_evidence(points, "right", 10, 110, FPS, 0.75)["status"] == "unclear"


def test_a_leg_that_was_not_seen_is_not_a_missing_kick() -> None:
    points = _standing()
    points[50:60, 16] = np.nan  # 0.17 s: a fast kick fits into the gap
    evidence = kick_evidence(points, "right", 10, 110, FPS, 0.75)
    assert evidence["status"] == "not_visible"
    assert kick_finding({"movement_id": "M14", "label_status": "provisional"}, evidence) is None
    points = _standing()
    points[50:53, 16] = np.nan
    assert kick_evidence(points, "right", 10, 110, FPS, 0.75)["status"] == "not_seen"
    assert kick_evidence(np.full((120, 133, 3), np.nan), "right", 10, 110, FPS, 0.75)["status"] == "not_visible"
    assert "tekme görülmedi" in REASON_LABELS["kick_not_seen"]


def test_a_missing_kick_in_a_doubtful_place_is_only_something_to_look_at() -> None:
    evidence = kick_evidence(_standing(), "right", 10, 110, FPS, 0.75)
    states = {label: kick_finding({"movement_id": "M14", "label_status": label}, evidence)["state"] for label in ("provisional", "ambiguous")}
    assert states == {"provisional": "candidate", "ambiguous": "boundary"}


def test_the_ready_stance_is_seen_only_when_all_of_it_is() -> None:
    points = _standing()
    assert stands_ready(points, 60, FPS)
    assert not stands_ready(points, 10, FPS)  # too short
    ahead = points.copy()
    ahead[:, 15, 1] += 0.4
    assert not stands_ready(ahead, 60, FPS)
    hidden = points.copy()
    hidden[:, 9] = np.nan
    assert not stands_ready(hidden, 60, FPS)


def _segments(names: list[str], length: int = 60, status: str = "performed") -> list[dict]:
    return [{"movement_id": name, "start_frame": 40 + index * length, "end_frame": 39 + (index + 1) * length,
             "anchors": {"fixation": 80 + index * length}, "presence": {"status": status}} for index, name in enumerate(names)]


def test_a_left_out_movement_needs_a_recording_that_goes_on() -> None:
    segments, points = _segments(["M01", "M02", "M04"]), _standing(400)
    found = left_out_movements(segments, ORDER, points, ready_before_first=True, fps=FPS)
    assert [(item["movement_ids"], item["state"], item["where"]) for item in found] == [
        (["M03"], "candidate", "between"), (ORDER[4:], "candidate", "after_last")]
    # Right after the last technique the recording ends: nothing is said about the rest.
    assert [item["movement_ids"] for item in left_out_movements(segments, ORDER, points[:240], ready_before_first=True, fps=FPS)] == [["M03"]]
    # Out of view it may have been done.
    points[140:180, [9, 10]] = np.nan
    lost = left_out_movements(segments, ORDER, points[:240], ready_before_first=True, fps=FPS)
    assert [(item["state"], item["where"]) for item in lost] == [("boundary", "not_in_view")]


@pytest.mark.parametrize(("done", "lost", "expected"), [
    (True, (6, 4, 2), []),  # single frames: the speed is seen from both sides, and so is the movement
    (True, (7, 6, 5, 4, 3, 2), [("left_out", "boundary", ["M06"], "moved")]),  # 0.2 s, most of the strike
    (False, (), [("left_out", "candidate", ["M06"], "between")]),
    (False, (6, 4, 2), [("left_out", "candidate", ["M06"], "between")]),
])
def test_a_wrist_lost_in_its_strike_does_not_show_that_the_movement_was_left_out(done: bool, lost: tuple, expected: list) -> None:
    """M06 is a punch on the spot: only the arm moves. Lost for a moment, it leaves the body nearly still."""
    from src.poomsae_scoring.automatic_segmentation import detect_automatic_segments
    from src.poomsae_scoring.synthetic_performance import Scenario, generate_performance

    movements = load_poomsae_spec(SPEC_PATH)["movements"]
    data = generate_performance(movements, Scenario("lost", seed=7301, noise_m=0.010, left_out=() if done else ("M06",)))
    points, quality = data["points"][::2], {key: value[::2] for key, value in data["quality"].items()}
    # Without M06 the same frames after M05 are lost.
    end = int(next(row for row in data["truth"] if row["movement_id"] == ("M06" if done else "M05"))["fixation"] / 2) + (0 if done else 12)
    quality["reliability_valid_mask"] = quality["reliability_valid_mask"].copy()
    quality["reliability_valid_mask"][[end - frame for frame in lost], 10] = False
    result = detect_automatic_segments(points, fps=data["fps"] / 2, movements=movements, quality=quality)
    assert [(item["kind"], item["state"], item["movement_ids"], item["where"]) for item in result["sequence_findings"]] == expected


def test_a_recording_that_starts_later_has_no_left_out_first_movement() -> None:
    segments, points = _segments(["M03", "M04"]), _standing(170)
    assert left_out_movements(segments, ORDER, points, ready_before_first=False, fps=FPS) == []
    found = left_out_movements(segments, ORDER, points, ready_before_first=True, fps=FPS)
    assert [(item["movement_ids"], item["where"]) for item in found] == [(["M01", "M02"], "before_first")]


def test_an_unclear_movement_is_pointed_at_when_its_cues_speak_against_it() -> None:
    def checks(hand: str) -> dict:
        return {"heading": {"status": "match"}, "lead_foot": {"status": "match"}, "active_hand": {"status": hand}}

    movements = load_poomsae_spec(SPEC_PATH)["movements"]
    segments = _segments(["M15", "M16", "M17", "M18"])
    unread = {"lead_foot": None, "active_hand": None, "level": None}
    cues = [{"continues_into_next": False, **unread} for _ in segments]
    for index, segment in enumerate(segments):
        segment["motion_episode"] = {"candidate_episode_id": index}

    def doubt(findings: list[dict]) -> list[dict]:
        return doubtful_movements(segments, findings, cues, movements)

    for segment, hand in zip(segments, ("match", "match", "match", "mismatch"), strict=True):
        segment["identity_checks"] = checks(hand)
    assert doubt([]) == []  # a wrong hand alone is a matter for the rules
    for segment in segments[2:]:
        segment["presence"] = {"status": "unclear"}
    found = doubt([])
    assert [(item["movement_ids"], item["state"], item["where"]) for item in found] == [(["M17", "M18"], "boundary", "unclear")]
    assert doubt([{"start_frame": segments[3]["start_frame"], "end_frame": segments[3]["end_frame"]}]) == []
    cues[1]["continues_into_next"] = True  # a form without pauses: the finder is unsure although nothing is missing
    assert doubt([]) == []
    cues[1]["continues_into_next"] = False
    segments[3]["identity_checks"] = checks("match")
    assert doubt([]) == []

    # Only the direction differs: the movement was done, and its direction has a rule of its own.
    segments[2]["presence"] = {"status": "performed"}
    segments[3]["identity_checks"] = {**checks("match"), "heading": {"status": "mismatch"}}
    assert [item["movement_ids"] for item in doubt([])] == [["M18"]]
    cues[3].update(lead_foot="right", active_hand="right", level="low")  # the height is not the punch's
    assert [item["movement_ids"] for item in doubt([])] == [["M18"]]
    cues[3]["level"] = "middle"
    assert doubt([]) == []


def _cue(start: int, end: int, heading: float, lead: str, hand: str, level: str, *, flows: bool = False) -> dict:
    return {"start_frame": start, "completion_frame": end, "heading_deg": heading, "ready_heading_deg": 0.0, "lead_foot": lead,
            "active_hand": hand, "level": level, "continues_into_next": flows, "foot_in_air": False}


def _hand_path(points: np.ndarray, joint: int, away: tuple[int, int]) -> np.ndarray:
    points[away[0]:away[1], joint] += [0.0, -0.4, 0.3]
    return points


def test_a_hand_that_only_settles_is_not_a_second_technique() -> None:
    movements = load_poomsae_spec(SPEC_PATH)["movements"][:2]
    cues = [_cue(20, 40, 90.0, "left", "left", "low"), _cue(70, 90, 90.0, "left", "left", "low"), _cue(130, 150, 90.0, "right", "right", "middle")]
    segments = [{"movement_id": "M01", "start_frame": 10, "end_frame": 120}, {"movement_id": "M02", "start_frame": 121, "end_frame": 180}]

    def found(points: np.ndarray, parts: list[dict] = cues) -> list[tuple[str, list[str]]]:
        rows = extra_techniques(parts, [(0, 0), (2, 2)], movements, movements, segments, points, 0.0)
        return [(row["kind"], row["movement_ids"]) for row in rows]

    still = _hand_path(_standing(200), 9, (15, 30))
    assert found(still) == []
    assert found(_hand_path(still.copy(), 9, (50, 75))) == [("repeated", ["M01"])]
    # The hand leaves its place and stays away: one strike cut in two by lost points.
    assert found(_hand_path(still.copy(), 9, (50, 100))) == []
    # A wait in the chamber keeps the stance of its movement and is no technique.
    waiting = [cues[0], _cue(100, 120, 90.0, "right", "left", "middle"), cues[2]]
    assert found(still, waiting) == []


def test_a_timeline_checks_what_the_detector_found() -> None:
    spec = load_poomsae_spec(SPEC_PATH)
    finding = {"kind": "left_out", "state": "candidate", "movement_ids": ["M01"], "start_frame": 0, "end_frame": 40, "where": "before_first"}
    timeline = {
        "schema_version": 2, "timeline_id": "t", "poomsae_id": spec["poomsae_id"], "poomsae_version": spec["version"], "status": "draft",
        "label_source": "automatic", "frame_index_space": "sample_index", "frame_count": 200, "fps": FPS,
        "source_binding": {"session_id": "s", "run_id": "r", "pose_file": "p.json", "pose_file_sha256": "a" * 64},
        "coverage": {"recording_scope": "partial_sequence", "observed_movement_ids": ["M02"], "missing_movement_ids": ["M01", *ORDER[2:]],
                     "source_end_reason": "x", "not_found_movement_ids": ["M01"], "ready_before_movement_id": "M02"},
        "sequence_findings": [finding],
        "segments": [{"sequence_index": 2, "movement_id": "M02", "start_frame": 41, "end_frame": 199,
                      "anchors": {"preparation": 41, "fixation": 100}, "confidence": 0.7, "label_status": "provisional"}],
    }
    assert validate_movement_timeline(timeline, spec)["sequence_findings"] == [finding]
    for change in ({"kind": "other"}, {"state": "deduction"}, {"movement_ids": ["M99"]}, {"end_frame": 200}, {"points": 0.3}):
        with pytest.raises(ScoringContractError):
            validate_movement_timeline({**timeline, "sequence_findings": [{**finding, **change}]}, spec)
    wrong = deepcopy(timeline)
    wrong["coverage"]["ready_before_movement_id"] = "M03"
    with pytest.raises(ScoringContractError, match="ready_before_movement_id"):
        validate_movement_timeline(wrong, spec)

    # Direction: from that ready stance, or a reason; never from the turned trunk of another movement.
    points = _standing(200)
    pose = {"keypoints_3d_world": points, "reliability_valid_mask": np.ones(points.shape[:2], dtype=bool),
            "used_cameras": np.full(points.shape[:2], 2), "reprojection_error": np.ones(points.shape[:2])}
    config = load_direction_reference_config(PROFILE_PATH)
    pose["keypoints_3d_world"][:, [17, 18, 20, 21], 1] += 0.13
    envelope = derive_athlete_local_direction_reference(pose, spec, timeline, config)
    assert envelope["status"] == "derived" and envelope["anchor"]["movement_id"] == "M02"
    assert envelope["reference"]["initial_forward_vector"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    without = deepcopy(timeline)
    del without["coverage"]["ready_before_movement_id"]
    envelope = derive_athlete_local_direction_reference(pose, spec, without, config)
    assert (envelope["status"], envelope["reason"]) == ("not_derived", "first_movement_missing_and_no_ready_stance_seen")


def test_every_finding_is_said_in_words() -> None:
    common = {"movement_ids": ["M05"], "movement_id": "M05"}
    texts = [_form_text({**common, "kind": kind, "state": state, **details}) for kind, state, details in (
        ("repeated", "candidate", {}), ("restarted", "candidate", {"after_movement": "M04"}),
        ("extra", "boundary", {"looks_like": []}), ("extra", "boundary", {"looks_like": ["M02"]}),
        *(("left_out", state, {"where": where}) for state, where in (
            ("candidate", "before_first"), ("candidate", "between"), ("candidate", "after_last"), ("boundary", "not_in_view"), ("boundary", "moved"), ("boundary", "unclear"))),
        ("kick_missing", "candidate", {"evidence": {"front_rise": 0.05}}), ("kick_missing", "boundary", {"evidence": {"front_rise": 0.3}}),
    )]
    assert all(len(text) == 4 and all(text) for text in texts)
    assert len({text[0] for text in texts}) >= 6

"""Every rule that can flag something finds its own error, and an ideal athlete has none.

This checks the rules, not the accuracy of the measurements on a recording.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.poomsae_scoring import derive_athlete_local_direction_reference
from src.poomsae_scoring.automatic_segmentation import build_automatic_segmentation_diagnostics, build_segmentation_timeline
from src.poomsae_scoring.direction_reference import load_direction_reference_config
from src.poomsae_scoring.picture_readings import load_picture_readings
from src.poomsae_scoring.error_video import _reading_pause_anchors
from src.poomsae_scoring.rule_events import REASON_LABELS, build_rule_events
from src.poomsae_scoring.rule_review import render_rule_pictures
from src.poomsae_scoring.synthetic_performance import Scenario, generate_performance
from src.poomsae_scoring.technique_rules import (
    DECIDING_MODES,
    DEVIATION,
    _evaluate_performance,
    evaluate_technique_rules,
    load_technique_rules,
)
from tests.ideal_athlete import ARM, FOOT, LEG, OTHER, PROFILE_PATH, SIGN, UP, Ideal, turn, unit

RULES = Path(__file__).resolve().parents[1] / "config" / "scoring" / "technique_rules"


@pytest.fixture(scope="module")
def ideal() -> Ideal:
    result = Ideal()
    assert len(result.segments) == 18
    return result


@pytest.fixture(scope="module")
def catalogue() -> dict:
    return load_technique_rules(RULES / "taegeuk_1_technique_rules_v1.yaml")


def _early_feet(a: Ideal, p: np.ndarray, movement: str, frames: int) -> None:
    own = np.arange(a.segments[movement]["start_frame"], a.segments[movement]["anchors"]["fixation"])
    source = np.minimum(own + frames, a.segments[movement]["anchors"]["fixation"])
    for joint in FOOT["left"] + FOOT["right"]:
        p[own, joint] = a.points[source, joint]


def _step(a: Ideal, p: np.ndarray, movement: str) -> None:
    segment = a.segments[movement]
    a.move_foot(p, slice(segment["start_frame"], segment["anchors"]["fixation"] - 20), a.lead(movement), forward=-0.5)


def _high_block(a: Ideal, p: np.ndarray, forward: float, up: float, outward: float) -> None:
    window, side = a.window("M13"), a.active("M13")
    right, ahead, _ = a.axes(p, window)
    for joint in (ARM[side][1], ARM[side][2]):
        p[window, joint] += forward * ahead + up * UP + SIGN[side] * outward * right


def _raise_toes(a: Ideal, p: np.ndarray) -> None:
    """Pull the kicking foot back until the ankle makes a right angle or less."""
    _, apex, _ = a.kick("M14")
    window, side = slice(apex - 2, apex + 3), a.lead("M14")
    _, knee, ankle = LEG[side]
    shank = unit(p[window, knee] - p[window, ankle])
    above = unit(UP - np.sum(UP * shank, axis=1, keepdims=True) * shank)
    p[window, FOOT[side][1]] = p[window, ankle] + 0.15 * (np.cos(np.radians(70)) * shank + np.sin(np.radians(70)) * above)


def _apex(a: Ideal, radius: int = 2) -> slice:
    return slice(a.kick("M14")[1] - radius, a.kick("M14")[1] + radius + 1)


WRISTS = ((9, 10), (7, 8), *((91 + local, 112 + local) for local in range(21)))
FEET = tuple(zip(FOOT["left"], FOOT["right"], strict=True))
Edit = Callable[[Ideal, np.ndarray], None]
# One deliberate error per rule: the movement (or READY) and the edit that makes it.
ERRORS: dict[str, tuple[str, Edit]] = {
    "G-02": ("M01", lambda a, p: a.arm(p, a.window("M01"), "left", (0.30, 0.20, 1.50), (0.15, 0.40, 1.65))),
    "G-03": ("M04", lambda a, p: a.swap(p, a.window("M04"), FEET)),
    "G-06": ("M02", lambda a, p: a.turn_head(p, a.window("M02"), 90.0)),
    "G-12": ("M03", lambda a, p: a.lower_head(p, a.window("M03"), 45.0)),
    "HZ-01": ("READY", lambda a, p: a.move_foot(p, a.ready(), "left", outward=0.45)),
    "HZ-02": ("READY", lambda a, p: a.turn_foot(p, a.ready(), "right", 80.0)),
    "HZ-03": ("READY", lambda a, p: a.bend_knee(p, a.ready(), "left", 0.20)),
    "HZ-05": ("READY", lambda a, p: a.turn_head(p, a.ready(), 90.0)),
    "HZ-06": ("READY", lambda a, p: a.hand(p, a.ready(), "left", bend=70.0)),
    "AS-01": ("M02", lambda a, p: a.move_foot(p, a.whole("M02"), a.lead("M02"), forward=-1.3 * a.foot)),
    "AS-02": ("M01", lambda a, p: a.turn_foot(p, a.window("M01"), a.lead("M01"), 85.0)),
    "AS-03": ("M01", lambda a, p: a.turn_foot(p, a.window("M01"), OTHER[a.lead("M01")], 70.0)),
    "AS-04": ("M02", lambda a, p: a.bend_knee(p, a.window("M02"), "left", 0.20)),
    "AS-05": ("M01", lambda a, p: a.move_foot(p, a.window("M01"), a.lead("M01"), outward=0.30)),
    "AG-01": ("M05", lambda a, p: a.move_foot(p, a.whole("M05"), a.lead("M05"), forward=-1.5 * a.foot)),
    "AG-02": ("M05", lambda a, p: a.turn_foot(p, a.window("M05"), a.lead("M05"), 85.0)),
    "AG-03": ("M05", lambda a, p: a.turn_foot(p, a.window("M05"), OTHER[a.lead("M05")], 70.0)),
    "AG-04": ("M05", lambda a, p: p.__setitem__(
        (a.window("M05"), FOOT[OTHER[a.lead("M05")]][3]), p[a.window("M05"), FOOT[OTHER[a.lead("M05")]][3]] + 0.1 * UP)),
    "AG-05": ("M05", lambda a, p: a.move_foot(p, a.window("M05"), a.lead("M05"), outward=0.40)),
    "AG-06": ("M05", lambda a, p: a.lean(p, a.window("M05"), 45.0)),
    "AG-09": ("M05", lambda a, p: a.bend_knee(p, a.window("M05"), OTHER[a.lead("M05")], 0.25)),
    "AM-03": ("M05", lambda a, p: a.arm(p, a.window("M05"), "left", (0.25, 0.45, 1.40), (0.25, 0.75, 1.45))),
    "AM-05": ("M01", lambda a, p: a.arm(p, a.window("M01"), "left", (0.45, 0.10, 1.15), (0.70, 0.15, 0.95))),
    "AM-06": ("M01", lambda a, p: a.pull(p, "M01", 0.28)),
    "MA-03": ("M07", lambda a, p: a.arm(p, a.window("M07"), a.active("M07"), (0.45, 0.10, 1.25), (0.60, 0.15, 1.38))),
    "MA-04": ("M07", lambda a, p: a.arm(p, a.window("M07"), a.active("M07"), (0.15, 0.35, 1.50), (0.02, 0.40, 1.68))),
    "MA-05": ("M07", lambda a, p: a.arm(p, a.window("M07"), a.active("M07"), (0.10, 0.28, 1.40), (0.00, 0.55, 1.38))),
    "MA-07": ("M07", lambda a, p: a.arm(p, a.window("M07"), a.active("M07"), (0.35, 0.25, 1.55), (0.05, 0.40, 1.40))),
    "MA-08": ("M07", lambda a, p: a.pull(p, "M07", 0.28)),
    "EM-03": ("M13", lambda a, p: _high_block(a, p, 0.30, 0.0, 0.0)),
    "EM-04": ("M13", lambda a, p: _high_block(a, p, 0.0, -0.25, 0.0)),
    "EM-05": ("M13", lambda a, p: _high_block(a, p, 0.0, 0.0, -0.35)),
    "EM-06": ("M13", lambda a, p: a.pull(p, "M13", 0.28)),
    "JR-03": ("M02", lambda a, p: a.hand(p, a.window("M02"), a.active("M02"), roll=90.0)),
    "JR-04": ("M02", lambda a, p: a.arm(p, a.window("M02"), "right", (0.12, 0.28, 0.95), (0.0, 0.55, 0.60))),
    "JR-05": ("M02", lambda a, p: a.arm(p, a.window("M02"), "right", (0.45, 0.20, 1.30), (0.65, 0.35, 1.28))),
    "JR-06": ("M02", lambda a, p: a.hand(p, a.window("M02"), a.active("M02"), bend=70.0)),
    "JR-08": ("M02", lambda a, p: a.pull(p, "M02", 0.28)),
    "JR-10": ("M02", lambda a, p: a.swap(p, a.window("M02"), WRISTS)),
    "JR-11": ("M08", lambda a, p: a.swap(p, a.window("M08"), WRISTS)),
    "AC-02": ("M14", lambda a, p: a.fold_leg(p, slice(a.kick("M14")[0], a.kick("M14")[2]), a.lead("M14"), 120.0)),
    "AC-04": ("M14", lambda a, p: _raise_toes(a, p)),
    "AC-06": ("M14", lambda a, p: a.bend_knee(p, _apex(a), OTHER[a.lead("M14")], 0.25)),
    "AC-07": ("M14", lambda a, p: a.fold_leg(p, slice(a.kick("M14")[1], a.kick("M14")[2]), a.lead("M14"), 150.0)),
    "AC-09": ("M14", lambda a, p: a.swap(p, a.window("M14"), FEET)),
    "AC-11": ("M14", lambda a, p: a.lean(p, _apex(a), -50.0)),
    "SQ-02": ("M07", lambda a, p: p.__setitem__(
        (a.window("M07"), slice(None), slice(0, 2)),
        2.0 * p[a.window("M07")][:, [11, 12], :2].mean(axis=1, keepdims=True) - p[a.window("M07"), :, :2])),
    "SQ-03": ("M12", lambda a, p: _step(a, p, "M12")),
    "SQ-10": ("M02", lambda a, p: _early_feet(a, p, "M02", 16)),
}


def _fist_on_thigh(a: Ideal, p: np.ndarray) -> None:
    """The palm centre 8.5 cm off the hip-knee line: half a thigh and half a fist, so the two touch."""
    window, side = a.window("M05"), a.active("M05")
    hip, knee, _ = LEG[side]
    thigh = unit(p[window, knee] - p[window, hip])
    above = unit(UP - np.sum(UP * thigh, axis=1, keepdims=True) * thigh)
    first = ARM[side][3]
    delta = (p[window, hip] + p[window, knee]) / 2.0 + 0.085 * above - p[window, first + 9]
    for joint in (ARM[side][1], ARM[side][2], *range(first, first + 21)):
        p[window, joint] += delta


# The other side of every two-sided limit, with an error a body can make.
OTHER_SIDE: dict[str, tuple[str, Edit]] = {
    "HZ-01": ("READY", lambda a, p: a.move_foot(p, a.ready(), "left", outward=-0.20)),
    "HZ-02": ("READY", lambda a, p: a.turn_foot(p, a.ready(), "right", -70.0)),
    "AS-01": ("M02", lambda a, p: a.move_foot(p, a.whole("M02"), a.lead("M02"), forward=1.6 * a.foot)),
    "AS-02": ("M01", lambda a, p: a.turn_foot(p, a.window("M01"), a.lead("M01"), -70.0)),
    "AG-01": ("M05", lambda a, p: a.move_foot(p, a.whole("M05"), a.lead("M05"), forward=1.2 * a.foot)),
    "AG-02": ("M05", lambda a, p: a.turn_foot(p, a.window("M05"), a.lead("M05"), -70.0)),
    "AG-05": ("M05", lambda a, p: a.move_foot(p, a.window("M05"), a.lead("M05"), outward=-0.35)),
    "AG-06": ("M05", lambda a, p: a.lean(p, a.window("M05"), -45.0)),
    "AM-03": ("M05", _fist_on_thigh),
    "AM-05": ("M01", lambda a, p: a.arm(p, a.window("M01"), "left", (0.05, 0.20, 1.10), (-0.25, 0.35, 0.95))),
    "MA-03": ("M07", lambda a, p: a.arm(p, a.window("M07"), a.active("M07"), (0.10, 0.25, 1.25), (-0.25, 0.40, 1.38))),
    "MA-04": ("M07", lambda a, p: a.arm(p, a.window("M07"), a.active("M07"), (0.20, 0.20, 1.05), (0.02, 0.40, 1.15))),
    "MA-05": ("M07", lambda a, p: a.arm(p, a.window("M07"), a.active("M07"), (0.15, 0.40, 1.20), (0.02, 0.25, 1.38))),
    "EM-04": ("M13", lambda a, p: _high_block(a, p, 0.0, 0.25, 0.0)),
    "EM-05": ("M13", lambda a, p: _high_block(a, p, 0.0, 0.0, 0.25)),
    "JR-04": ("M02", lambda a, p: a.arm(p, a.window("M02"), "right", (0.12, 0.28, 1.45), (0.0, 0.50, 1.65))),
    "JR-05": ("M02", lambda a, p: a.arm(p, a.window("M02"), "right", (0.05, 0.28, 1.30), (-0.30, 0.45, 1.28))),
}
ONLY_TO_LOOK_AT = {"AM-03"}  # a fist touching the thigh is inside the allowance: boundary, never a candidate
TIMED = {"G-05", "G-09"}  # durations: no pose can show them, tested on the timeline


def test_every_rule_that_can_flag_has_an_error_to_find(catalogue: dict) -> None:
    flagging = {rule["id"] for rule in catalogue["rules"] if rule["check"]["mode"] in DECIDING_MODES | {DEVIATION}}
    assert set(ERRORS) | TIMED == flagging
    assert not set(ERRORS) & TIMED


def test_the_ideal_athlete_is_measured_and_has_no_error(ideal: Ideal, catalogue: dict) -> None:
    results = ideal.evaluate(catalogue)
    rules = {rule["id"]: rule for rule in catalogue["rules"]}
    flagged = {
        key: (result["state"], result["value"], result["uncertainty"]) for key, result in results.items()
        if result["state"] in {"candidate", DEVIATION}
        or (result["state"] == "boundary" and rules[key[1]]["check"]["mode"] in {"picture", DEVIATION})
    }
    assert flagged == {}
    # An error that cannot be measured would also look like "no error".
    seen = {key[1] for key, result in results.items() if result["value"] is not None}
    assert set(ERRORS) <= seen, sorted(set(ERRORS) - seen)


@pytest.mark.parametrize("rule_id", sorted(ERRORS))
def test_each_rule_finds_its_own_error(ideal: Ideal, catalogue: dict, rule_id: str) -> None:
    movement, edit = ERRORS[rule_id]
    points = ideal.points.copy()
    edit(ideal, points)
    result = ideal.evaluate(catalogue, points)[movement, rule_id]
    mode = next(rule["check"]["mode"] for rule in catalogue["rules"] if rule["id"] == rule_id)
    assert result["state"] == (DEVIATION if mode == DEVIATION else "candidate"), (
        result["state"], result["reason"], result["value"], result["uncertainty"], result["limits"],
    )
    assert result["score_effect"] is None and result["deduction_points"] is None


def test_every_two_sided_limit_has_both_sides_tried(catalogue: dict) -> None:
    assert set(OTHER_SIDE) == {rule["id"] for rule in catalogue["rules"] if rule["check"]["operator"] == "range"}


@pytest.mark.parametrize("rule_id", sorted(OTHER_SIDE))
def test_the_other_side_of_a_limit_is_found_too(ideal: Ideal, catalogue: dict, rule_id: str) -> None:
    """A side no body can pass would be a check in name only (AD-069: MA-06, EM-03)."""
    found = {}
    for name, (movement, edit) in (("first", ERRORS[rule_id]), ("other", OTHER_SIDE[rule_id])):
        points = ideal.points.copy()
        edit(ideal, points)
        found[name] = ideal.evaluate(catalogue, points)[movement, rule_id]
    low, high = found["other"]["limits"]
    sides = {name: "low" if result["value"] < low else "high" if result["value"] > high else "inside"
             for name, result in found.items()}
    assert set(sides.values()) == {"low", "high"}, sides
    mode = next(rule["check"]["mode"] for rule in catalogue["rules"] if rule["id"] == rule_id)
    expected = "boundary" if rule_id in ONLY_TO_LOOK_AT else DEVIATION if mode == DEVIATION else "candidate"
    assert found["other"]["state"] == expected, (found["other"]["value"], found["other"]["uncertainty"])


# Errors of the whole form. Here the movements are found again with the error in the points: a
# mistake that hides itself from the movement finder never reaches a rule.
FORM_ERRORS: dict[str, tuple[Scenario, list[tuple[str, str, list[str]]]]] = {
    "clean": (Scenario("clean", seed=71, noise_m=0.010, still_end=150), []),
    "waits_in_every_chamber": (Scenario("waits", seed=72, noise_m=0.010, chamber_pause=20), []),
    **{f"repeated_{name}": (Scenario("repeated", seed=73 + index, noise_m=0.010, repeated=(name,)), [("repeated", "candidate", [name])])
       for index, name in enumerate(("M02", "M05", "M09", "M13", "M14", "M18"))},
    "restarted": (Scenario("restarted", seed=81, noise_m=0.010, restart_after=4), [("restarted", "candidate", ["M01"])]),
    **{f"left_out_{name}": (Scenario("left_out", seed=82 + index, noise_m=0.010, left_out=(name,), still_end=150), [("left_out", "candidate", [name])])
       for index, name in enumerate(("M01", "M10", "M18"))},
    **{f"without_kick_{name}": (Scenario("without_kick", seed=86 + index, noise_m=0.010, without_kick=(name,)), [("kick_missing", "candidate", [name])])
       for index, name in enumerate(("M14", "M16"))},
}


@pytest.mark.parametrize("name", sorted(FORM_ERRORS))
def test_each_form_error_is_found_from_the_points_on(ideal: Ideal, catalogue: dict, name: str) -> None:
    scenario, expected = FORM_ERRORS[name]
    data = generate_performance(ideal.spec["movements"], scenario)
    pose = {"keypoints_3d_world": data["points"], "sample_fps": data["fps"], **data["quality"]}
    segmentation, _ = build_automatic_segmentation_diagnostics(pose, ideal.spec)
    timeline = build_segmentation_timeline(
        segmentation, ideal.spec, timeline_id="form-error", source_binding=ideal.timeline["source_binding"])
    direction = derive_athlete_local_direction_reference(pose, ideal.spec, timeline, load_direction_reference_config(PROFILE_PATH))
    assert direction["status"] == "derived", direction["reason"]
    report = evaluate_technique_rules(
        pose, ideal.spec, timeline, catalogue, direction_reference=direction["reference"], foot_length_m=ideal.foot)
    assert [(item["kind"], item["state"], item["movement_ids"]) for item in report["form_findings"]] == expected
    assert all(item["score_effect"] is None and item["deduction_points"] is None for item in report["form_findings"])
    assert {item["rule_id"] for item in report["form_findings"]} <= {"G-02", "G-08"}

    # A finding is an event in the video and on the page, before the measured results.
    events = build_rule_events(report, timeline)["events"]
    shown = [event for event in events if event["evidence_window"]["scope"] == "form_finding_window"]
    assert shown == events[:len(expected)] and len(shown) == len(expected)
    assert all(expected[0][2][0] in event["user_explanation"]["title"] or name == "restarted" for event in shown)

    rows = {(item["movement_id"], item["rule_id"]): item for section in report["sections"] for item in section["results"]}
    assert len(rows) == 502  # a finding adds no rule result
    kicks = {key: item["reason"] for key, item in rows.items() if key[1].startswith("AC-") and key[1] != "AC-09"}
    for movement in ("M14", "M16"):
        reasons = {reason for key, reason in kicks.items() if key[0] == movement}
        assert (reasons == {"kick_not_seen"}) is (name == f"without_kick_{movement}")
    if name == "left_out_M01":
        # The ready stance before M02 still says which way is forward.
        assert direction["anchor"]["movement_id"] == "M02"
        assert rows["M02", "SQ-02"]["state"] == "conforms" and rows["READY", "HZ-05"]["state"] == "conforms"


# A hand or a direction exchanged for a moment is no mistake an athlete makes, and the finder then
# ends the movement outside that moment. ``WRONG_MOVEMENTS`` makes these errors from the start.
ONLY_FROM_THE_START = {"JR-10", "JR-11", "SQ-02"}


def _packed_errors() -> list[dict[str, str]]:
    """Every error, spread over few forms: at most one in a movement, and none beside the ready stance's."""
    forms: list[dict[str, str]] = []
    for rule_id, (movement, _edit) in ERRORS.items():
        if rule_id in ONLY_FROM_THE_START:
            continue
        beside = {"READY": "M01", "M01": "READY"}.get(movement)
        form = next((item for item in forms if movement not in item and beside not in item), None)
        if form is None:
            forms.append(form := {})
        form[movement] = rule_id
    return forms


def _eased(before: np.ndarray, after: np.ndarray, frames: int = 8) -> np.ndarray:
    """The same edit, but reached and left within some frames instead of from one to the next.

    The finder may end the movement a little earlier or later than the edit assumed. At a jump the
    reading window would then hold two poses.
    """
    edited = np.flatnonzero(np.any(np.abs(after - before) > 1e-9, axis=(1, 2)))
    result = after.copy()
    for frame in range(len(before)):
        nearest = edited[np.argmin(np.abs(edited - frame))]
        distance = abs(int(nearest) - frame)
        if 0 < distance < frames:
            weight = 0.5 + 0.5 * np.cos(np.pi * distance / frames)
            result[frame] = before[frame] + weight * (after[nearest] - before[nearest])
    return result


@pytest.mark.parametrize("form", _packed_errors(), ids=lambda form: "+".join(form.values()))
def test_every_error_is_found_when_the_movements_are_found_with_it(ideal: Ideal, catalogue: dict, form: dict[str, str]) -> None:
    """The tests above put the error in after the movements were found; here it comes first."""
    points = ideal.points.copy()
    for movement, rule_id in form.items():
        edited = points.copy()
        ERRORS[rule_id][1](ideal, edited)
        points = _eased(points, edited)
    shape = points.shape[:2]
    pose = {"keypoints_3d_world": points, "sample_fps": ideal.fps, "reliability_valid_mask": np.ones(shape, dtype=bool),
            "used_cameras": np.full(shape, 2), "reprojection_error": np.ones(shape)}
    segmentation, _ = build_automatic_segmentation_diagnostics(pose, ideal.spec)
    timeline = build_segmentation_timeline(
        segmentation, ideal.spec, timeline_id="packed", source_binding=ideal.timeline["source_binding"])
    direction = derive_athlete_local_direction_reference(pose, ideal.spec, timeline, load_direction_reference_config(PROFILE_PATH))
    report = evaluate_technique_rules(
        pose, ideal.spec, timeline, catalogue, direction_reference=direction["reference"], foot_length_m=ideal.foot)
    states = {(section["movement_id"], item["rule_id"]): item["state"] for section in report["sections"] for item in section["results"]}
    assert {rule_id: states[movement, rule_id] for movement, rule_id in form.items()
            if states[movement, rule_id] not in {"candidate", DEVIATION}} == {}


# The athlete does the movement itself wrongly from the start; the finder has to place it all the same.
WRONG_MOVEMENTS: dict[str, tuple[Scenario, str, str, list[tuple[str, list[str]]]]] = {
    "M03 the other way": (Scenario("turned", seed=101, noise_m=0.010, turned=(("M03", 180),)), "M03", "SQ-02", []),
    "M09 a quarter too far": (Scenario("turned", seed=102, noise_m=0.010, turned=(("M09", 90),)), "M09", "SQ-02", []),
    "M18 the other way": (Scenario("turned", seed=103, noise_m=0.010, turned=(("M18", 180),), still_end=150), "M18", "SQ-02", []),
    "M08 the other hand": (Scenario("hand", seed=104, noise_m=0.010, other_hand=("M08",)), "M08", "JR-11", []),
    "M11 the other hand": (Scenario("hand", seed=105, noise_m=0.010, other_hand=("M11",)), "M11", "", [("wrong_hand", ["M11"])]),
    # Two errors at once: the hand is said beside the direction.
    "M03 the other way and hand": (
        Scenario("both", seed=106, noise_m=0.010, turned=(("M03", 180),), other_hand=("M03",)), "M03", "SQ-02", [("wrong_hand", ["M03"])]),
    # Left foot, right hand, middle height, to the right: M08 again looks the same (AD-107).
    "M09 the other way": (Scenario("turned", seed=107, noise_m=0.010, turned=(("M09", 180),)), "M09", "SQ-02", [("repeated", ["M08"])]),
}


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("name", sorted(WRONG_MOVEMENTS))
def test_a_movement_done_wrongly_keeps_its_place_and_is_found(ideal: Ideal, catalogue: dict, name: str, step: int) -> None:
    scenario, movement_id, rule_id, findings = WRONG_MOVEMENTS[name]
    data = generate_performance(ideal.spec["movements"], scenario)
    pose = {"keypoints_3d_world": data["points"][::step], "sample_fps": data["fps"] / step,
            **{key: value[::step] for key, value in data["quality"].items()}}
    segmentation, _ = build_automatic_segmentation_diagnostics(pose, ideal.spec)
    ends = {item["movement_id"]: item["anchors"]["fixation"] * step for item in segmentation["segments"]}
    assert max(abs(ends[row["movement_id"]] - row["fixation"]) for row in data["truth"]) <= 10
    timeline = build_segmentation_timeline(
        segmentation, ideal.spec, timeline_id="wrong", source_binding=ideal.timeline["source_binding"])
    direction = derive_athlete_local_direction_reference(pose, ideal.spec, timeline, load_direction_reference_config(PROFILE_PATH))
    report = evaluate_technique_rules(
        pose, ideal.spec, timeline, catalogue, direction_reference=direction["reference"], foot_length_m=ideal.foot)
    assert [(item["kind"], item["movement_ids"]) for item in report["form_findings"]] == findings
    flagged = {(section["movement_id"], item["rule_id"]) for section in report["sections"] for item in section["results"]
               if item["state"] == "candidate" and item["rule_id"] in {"SQ-02", "JR-10", "JR-11"}}
    assert flagged == ({(movement_id, rule_id)} if rule_id else set())
    title = {"M11 the other hand": "M11 öbür elle yapılmış görünüyor", "M03 the other way and hand": "M03 öbür elle yapılmış olabilir",
             "M09 the other way": "M08 iki kez yapılmış olabilir"}.get(name)
    if title:
        event = build_rule_events(report, timeline)["events"][0]
        assert title in event["user_explanation"]["title"]
        assert name != "M09 the other way" or "M08 tekrarlanıp M09 atlandı ya da M09 yanlış yöne yapıldı" in event["description"]


def test_a_movement_done_twice_in_the_place_of_the_next_is_not_only_called_a_wrong_direction(ideal: Ideal) -> None:
    data = generate_performance(ideal.spec["movements"], Scenario("twice", seed=108, noise_m=0.010, left_out=("M09",), repeated=("M08",)))
    pose = {"keypoints_3d_world": data["points"], "sample_fps": data["fps"], **data["quality"]}
    finding, = build_automatic_segmentation_diagnostics(pose, ideal.spec)[0]["sequence_findings"]
    assert (finding["kind"], finding["state"], finding["movement_ids"], finding["instead_of"]) == ("repeated", "boundary", ["M08"], "M09")


def test_an_error_at_only_one_of_two_possible_ends_is_not_called_an_error(ideal: Ideal, catalogue: dict) -> None:
    """The fist is ahead of the belt around the end only; the short step stays until the movement is over."""
    points, timeline = ideal.points.copy(), ideal.timeline
    ERRORS["AM-06"][1](ideal, points)
    ERRORS["AS-01"][1](ideal, points)
    sure = ideal.evaluate(catalogue, points)
    assert sure["M01", "AM-06"]["state"] == DEVIATION and sure["M02", "AS-01"]["state"] == "candidate"

    def ends(reach: dict[str, tuple[int, int]]) -> dict:
        ideal.timeline = {**timeline, "segments": [
            {**item, "end_moment_range": [item["anchors"]["fixation"] - reach[item["movement_id"]][0], item["anchors"]["fixation"] + reach[item["movement_id"]][1]]}
            if item["movement_id"] in reach else item for item in timeline["segments"]]}
        try:
            return {key: item for key, item in ideal.evaluate(catalogue, points).items() if item != sure[key]}
        finally:
            ideal.timeline = timeline

    assert ends({"M01": (3, 3), "M02": (3, 3)}) == {}
    changed = ends({"M01": (3, 22), "M02": (3, 22)})
    assert set(changed) == {("M01", "AM-06")}
    result = changed["M01", "AM-06"]
    assert (result["state"], result["reason"], result["value"]) == ("boundary", "end_moment_uncertain", sure["M01", "AM-06"]["value"])
    assert "yalnız birinde" in REASON_LABELS["end_moment_uncertain"]


def test_a_performance_over_ninety_seconds_is_found(ideal: Ideal, catalogue: dict) -> None:
    rule = next(item for item in catalogue["rules"] if item["id"] == "G-09")
    ordered = sorted(ideal.segments.values(), key=lambda item: item["start_frame"])
    frames = ordered[-1]["anchors"]["fixation"] - ordered[0]["start_frame"]
    assert _evaluate_performance(rule, ordered, frames / 89.0, True)["state"] == "conforms"
    assert _evaluate_performance(rule, ordered, frames / 90.0, True)["state"] == "boundary"
    assert _evaluate_performance(rule, ordered, frames / 91.0, True)["state"] == "candidate"
    assert _evaluate_performance(rule, ordered, frames / 91.0, False)["state"] == "not_in_recording"


# --- the second half of the form, never yet recorded ------------------------------------


def test_a_turned_head_does_not_hide_the_other_errors_of_the_movement(ideal: Ideal, catalogue: dict) -> None:
    """The head alone lifted the mean of head and foot over the limit and silenced ten rules."""
    points = ideal.points.copy()
    ideal.turn_head(points, ideal.window("M18"), 90.0)
    ideal.lean(points, ideal.window("M18"), 45.0)
    before, after = ideal.evaluate(catalogue), ideal.evaluate(catalogue, points)
    assert after["M18", "G-06"]["state"] == after["M18", "AG-06"]["state"] == "candidate"
    hidden = {key for key, result in after.items() if result["state"] == "not_measurable"}
    assert hidden == {key for key, result in before.items() if result["state"] == "not_measurable"}


def test_the_punch_after_a_kick_has_a_preparation(ideal: Ideal, catalogue: dict) -> None:
    """The punch leaves as the foot lands, so its chamber lies before the landing."""
    results = ideal.evaluate(catalogue)
    for movement in ("M14", "M16"):
        assert ideal.segments[movement]["anchors"]["punch_execution"] <= ideal.segments[movement]["anchors"]["landing"] + 1
        for rule_id in ("JR-01", "JR-02", "JR-09"):
            assert results[movement, rule_id]["state"] == "measured_only", (movement, rule_id)


@pytest.mark.parametrize(("movement", "rule_id"), [("M02", "AS-03"), ("M05", "AG-03")])
def test_a_rear_foot_turned_inward_is_not_called_right(ideal: Ideal, catalogue: dict, movement: str, rule_id: str) -> None:
    """The source gives 30 degrees outward at most; 45 degrees inward passed that limit."""
    states = {}
    for outward in (-45.0, 0.0, 20.0, 60.0):
        points = ideal.points.copy()
        ideal.turn_foot(points, ideal.whole(movement), "left" if ideal.lead(movement) == "right" else "right", outward)
        states[outward] = ideal.evaluate(catalogue, points)[movement, rule_id]
    assert [item["state"] for item in states.values()] == ["measured_only", "conforms", "boundary", "candidate"]
    assert "içe dönük" in REASON_LABELS[states[-45.0]["reason"]] and states[-45.0]["value"] < -30.0


@pytest.mark.parametrize(("sway", "state"), [(0.0, "candidate"), (0.06, "boundary")])
def test_a_small_sway_does_not_end_a_long_pause(ideal: Ideal, catalogue: dict, sway: float, state: str) -> None:
    """Four more seconds after M03. A sway of the trunk in the middle was read as the start of M04: 2 s, "conforms"."""
    at = ideal.segments["M03"]["anchors"]["fixation"] + 15
    pause = np.repeat(ideal.points[at:at + 1], 240, axis=0)
    trunk = [*range(13), *range(23, 133)]
    pause[110:140, trunk, 0] += sway * np.sin(np.linspace(0.0, np.pi, 30))[:, None]
    points = np.concatenate([ideal.points[:at], pause, ideal.points[at:]])
    shape = points.shape[:2]
    pose = {"keypoints_3d_world": points, "sample_fps": ideal.fps, "reliability_valid_mask": np.ones(shape, dtype=bool),
            "used_cameras": np.full(shape, 2), "reprojection_error": np.ones(shape)}
    segmentation, _ = build_automatic_segmentation_diagnostics(pose, ideal.spec)
    timeline = build_segmentation_timeline(segmentation, ideal.spec, timeline_id="pause", source_binding=ideal.timeline["source_binding"])
    report = evaluate_technique_rules(pose, ideal.spec, timeline, catalogue, direction_reference=None, foot_length_m=ideal.foot)
    pauses = {item["movement_id"]: item for section in report["sections"] for item in section["results"] if item["rule_id"] == "G-05"}
    assert pauses["M03"]["state"] == state
    assert {item["state"] for movement, item in pauses.items() if movement != "M03"} == {"conforms"}
    if state == "boundary":
        assert pauses["M03"]["value"] < 3.0 < pauses["M03"]["evidence"]["second_reading"]
        assert "iki biçimde" in REASON_LABELS[pauses["M03"]["reason"]]
    else:
        assert "second_reading" not in pauses["M03"]["evidence"]


def _turned_body(ideal: Ideal, points: np.ndarray, movement: str, degrees: float) -> None:
    window = ideal.whole(movement)
    centre = (points[window, 11] + points[window, 12]) / 2.0 * [1.0, 1.0, 0.0]
    offset = points[window] - centre[:, None]
    points[window] = centre[:, None] + turn(offset, degrees, np.broadcast_to(UP, offset.shape))


@pytest.mark.parametrize("degrees", [-30.0, 30.0])
@pytest.mark.parametrize("movement", ["M02", "M05", "M07", "M13"])
def test_a_correct_technique_of_a_turned_body_is_no_stance_or_hand_error(ideal: Ideal, catalogue: dict, movement: str, degrees: float) -> None:
    """Read along the required direction alone, a correct stance turned by 30 degrees is a short and a wide one."""
    points = ideal.points.copy()
    _turned_body(ideal, points, movement, degrees)
    report = ideal.report(catalogue, points)
    section = next(item for item in report["sections"] if item["movement_id"] == movement)
    assert abs(section["body_turned_deg"]) == pytest.approx(30.0, abs=1.0)
    assert not [row["rule_id"] for row in section["results"] if row["state"] in {"candidate", DEVIATION}]
    unsure = [row for row in section["results"] if row["reason"] == "body_turned"]
    assert all(row["state"] == "boundary" and row["evidence"]["body_turned_deg"] == section["body_turned_deg"] for row in unsure)
    assert all(item["body_turned_deg"] is None for item in report["sections"] if item["movement_id"] not in {movement, "READY", "PERFORMANCE"})


def test_a_real_error_stays_one_when_the_body_is_turned_or_only_the_head_is(ideal: Ideal, catalogue: dict) -> None:
    short = ideal.points.copy()
    ERRORS["AG-01"][1](ideal, short)
    turned, looking = short.copy(), short.copy()
    _turned_body(ideal, turned, "M05", 20.0)
    ideal.turn_head(looking, ideal.whole("M05"), 25.0)
    for points in (short, turned, looking):
        assert ideal.evaluate(catalogue, points)["M05", "AG-01"]["state"] == "candidate"


def test_a_kick_whose_landing_was_not_seen_is_still_measured_at_its_apex(ideal: Ideal, catalogue: dict) -> None:
    """A floor read two degrees askew left M16 without a landing, and all eleven kick measures with it."""
    points, timeline = ideal.points.copy(), ideal.timeline
    ERRORS["AC-06"][1](ideal, points)  # support knee, at the apex of M14
    seen = ideal.evaluate(catalogue, points)
    ideal.timeline = {**timeline, "segments": [
        {**item, "anchors": {name: frame for name, frame in item["anchors"].items() if name != "landing"}}
        if item["movement_id"] in {"M14", "M16"} else item for item in timeline["segments"]]}
    try:
        lost = ideal.evaluate(catalogue, points)
    finally:
        ideal.timeline = timeline
    kick_rules = {rule for movement, rule in seen if movement == "M14" and (seen[movement, rule]["measure"] or "").startswith("kick_")}
    assert len(kick_rules) == 11 and lost["M14", "AC-06"]["state"] == "candidate"
    for movement in ("M14", "M16"):
        changed = {rule for rule in kick_rules if lost[movement, rule] != seen[movement, rule]}
        # After the apex until the landing: only these two cannot be read without it.
        assert changed == {"AC-07", "AC-10"} and {lost[movement, rule]["state"] for rule in changed} == {"not_measurable"}


def test_kick_errors_are_shown_at_the_kick(ideal: Ideal, catalogue: dict, tmp_path: Path) -> None:
    """At the technique's end the support leg is straight again: the picture would contradict the error."""
    points = ideal.points.copy()
    ERRORS["AC-06"][1](ideal, points)  # support knee, at the apex
    ERRORS["AC-07"][1](ideal, points)  # no re-chamber, after the apex
    ideal.arm(points, ideal.window("M14"), "right", (0.45, 0.20, 1.30), (0.65, 0.35, 1.28))  # JR-05, at the end
    report = ideal.report(catalogue, points)
    events = {item["rule_id"]: item for item in build_rule_events(report, ideal.timeline)["events"]
              if item["movement_id"] == "M14" and item["rule_id"]}
    _, apex, landing = ideal.kick("M14")
    fixation = ideal.segments["M14"]["anchors"]["fixation"]
    frames = {key: item["evidence_window"]["anchor_frame"] for key, item in events.items()}
    assert frames["AC-06"] == apex and apex <= frames["AC-07"] <= landing and frames["JR-05"] == fixation
    assert {apex, frames["AC-07"], fixation} <= set(_reading_pause_anchors(list(events.values())))

    import cv2

    video, csv = tmp_path / "a.avi", tmp_path / "points.csv"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 60.0, (64, 48))
    for _ in range(len(points)):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    rows = [f"{frame},a,1,{joint},{10 + joint},{5 + 2 * joint},0.9,True" for frame in (apex, fixation) for joint in range(17)]
    csv.write_text("\n".join(["frame_idx,camera_id,person_id,joint_idx,x,y,score,valid", *rows]), encoding="utf-8")
    only = {**report, "sections": [item for item in report["sections"] if item["movement_id"] in {"M13", "M14"}]}
    plain, kick = (Image.open(path) for path in render_rule_pictures(only, [("a", video)], csv, tmp_path / "pictures"))
    rows_of = {item["movement_id"]: sum(r["state"] != "not_observable" for r in item["results"]) for item in only["sections"]}
    assert kick.height - plain.height - 34 * (rows_of["M14"] - rows_of["M13"]) == 800  # one more row of cameras


# --- limits taken from the guideline pictures -------------------------------------------


def test_picture_limits_come_from_the_stored_readings(catalogue: dict) -> None:
    readings = load_picture_readings(RULES / "guideline_picture_readings.yaml")
    rules = {rule["id"]: rule for rule in catalogue["rules"]}
    pictures = {key for key, rule in rules.items() if rule["check"]["mode"] == "picture"}
    assert set(readings) - pictures == {"MA-06"}  # read, but its limit lies beyond a wrist's reach (AD-069)
    assert pictures <= set(readings)
    for rule_id, reading in readings.items():
        check = rules[rule_id]["check"]
        assert any(f"s.{page}" in rules[rule_id]["source"] for page in reading["pages"]), rule_id
        if rule_id == "MA-06":
            assert reading["limits"][0] + check["uncertainty"] > 95.0  # 67 +/- 14 degrees is a normal wrist
        elif rule_id == "EM-03":  # a distance cannot be below zero, so the near side could never decide
            assert reading["limits"][0] - check["uncertainty"] < 0.0
            assert (check["operator"], check["limits"]) == ("max", reading["limits"][1:])
        else:
            assert (check["operator"], check["limits"]) == (reading["operator"], reading["limits"]), rule_id
    # A described form without its own picture borrows the limit of the picture that shows the same fault.
    borrowed = {
        "HZ-03": "AC-06", "AS-04": "AC-06", "AG-09": "AC-06", "HZ-06": "JR-06",
        "AS-02": "HZ-02", "AG-02": "HZ-02", "MA-03": "JR-05",
    }
    for rule_id, picture in borrowed.items():
        assert rules[rule_id]["check"]["limits"] == readings[picture]["limits"], rule_id
    assert rules["AC-11"]["check"]["limits"] == [max(abs(limit) for limit in readings["AG-06"]["limits"])]


def test_two_pictured_errors_are_left_unchecked(catalogue: dict) -> None:
    pictured = {rule["id"]: rule["check"] for rule in catalogue["rules"] if rule["basis"] == "pictured_minor_2014"}
    assert len(pictured) == 26
    unchecked = {key: check["reason"] for key, check in pictured.items() if check["mode"] not in DECIDING_MODES}
    assert unchecked == {"AM-04": "same_picture_as_another_rule", "MA-06": "limit_beyond_body_reach"}


def test_every_rule_that_only_measures_says_why(catalogue: dict) -> None:
    open_decisions = {key for key, value in catalogue["decisions"].items() if value["status"] == "open"}
    for rule in catalogue["rules"]:
        if rule["check"]["mode"] != "measure":
            continue
        assert rule["check"]["reason"] in REASON_LABELS, rule["id"]
        if rule["check"]["reason"] == "open_expert_decision":
            assert set(rule["decisions"]) & open_decisions, rule["id"]


# --- measurement allowances -------------------------------------------------------------

KICK_RULES = {"AC-02", "AC-04", "AC-06", "AC-07", "AC-11"}  # read at the fastest moment
# These angles cannot go below 0 or above 180 degrees, so their spread on a perfect pose is
# too small; the allowance is the spread near the limit, worked out from the bone lengths.
NEAR_LIMIT = {
    "G-06": 13.7, "HZ-05": 13.7, "HZ-03": 6.4, "AS-04": 6.4, "AG-09": 6.4, "HZ-06": 17.6,
    "JR-03": 26.2, "JR-06": 17.6, "AC-02": 12.8, "AC-06": 12.8, "AC-07": 10.4,
}


def _shifted(ideal: Ideal, seed: int, metres: float) -> np.ndarray:
    """Every point keeps one wrong offset during a movement: averaging frames cannot remove it."""
    rng = np.random.default_rng(seed)
    points = ideal.points.copy()
    starts = sorted(segment["start_frame"] for segment in ideal.segments.values())
    for first, last in zip([0, *starts], [*starts, len(points)], strict=True):
        points[first:last] += rng.normal(0.0, metres, points.shape[1:])
    return points


def test_allowances_cover_a_realistic_point_error(ideal: Ideal, catalogue: dict) -> None:
    checks = {rule["id"]: rule["check"] for rule in catalogue["rules"] if rule["id"] in ERRORS}
    baseline = ideal.evaluate(catalogue)
    changes: dict[str, list[float]] = {}
    for metres in (0.01, 0.02):
        for seed in range(10):
            for key, result in ideal.evaluate(catalogue, _shifted(ideal, 700 + seed, metres)).items():
                rule_id = key[1]
                if rule_id in checks and (rule_id in KICK_RULES) == (metres == 0.02) and (
                    result["value"] is not None and baseline[key]["value"] is not None
                ):
                    changes.setdefault(rule_id, []).append(result["value"] - baseline[key]["value"])
    assert set(changes) == set(checks)
    for rule_id, values in changes.items():
        needed = 1.96 * float(np.std(values)) * (100.0 * ideal.foot if checks[rule_id]["unit"] == "foot_length" else 1.0)
        # Ten runs give the spread to about 20 percent.
        assert checks[rule_id]["uncertainty"] >= needed / 1.25, (rule_id, needed)
        assert checks[rule_id]["uncertainty"] >= NEAR_LIMIT.get(rule_id, 0.0), rule_id


@pytest.mark.parametrize("seed", range(4))
def test_a_realistic_point_error_raises_no_false_alarm(ideal: Ideal, catalogue: dict, seed: int) -> None:
    points = _shifted(ideal, 900 + seed, 0.01)
    points += np.random.default_rng(seed).normal(0.0, 0.01, points.shape)  # and it trembles
    results = ideal.evaluate(catalogue, points)
    assert {key for key, result in results.items() if result["state"] in {"candidate", DEVIATION}} == set()


def test_an_unclear_chamber_moment_is_part_of_the_trunk_turns_allowance(ideal: Ideal, catalogue: dict) -> None:
    """A few millimetres move the chamber to another frame, in which the trunk has already turned."""
    segment, wrist = ideal.segments["M05"], ARM[ideal.active("M05")][2]
    usual = ideal.evaluate(catalogue)["M05", "AM-07"]
    frames = np.arange(segment["start_frame"] + 2, segment["anchors"]["execution"] - 2)
    top = float(np.max(ideal.points[frames, wrist, 2]))
    level = frames[ideal.points[frames, wrist, 2] > top - 0.005]
    values = []
    for frame in (level[0], level[-1]):
        points = ideal.points.copy()
        points[frame - 1:frame + 2, wrist, 2] = top + 0.001
        values.append(ideal.evaluate(catalogue, points)["M05", "AM-07"]["value"])
    assert max(abs(value - usual["value"]) for value in values) > 6.0
    assert all(usual["interval"][0] <= value <= usual["interval"][1] for value in values)


def test_a_palm_measured_too_narrow_does_not_give_a_sure_direction(ideal: Ideal, catalogue: dict) -> None:
    """The knuckles of a fist lie close together in the image; the same error then turns the palm further."""
    window, first = ideal.window("M02"), ARM[ideal.active("M02")][3]

    def narrowed(width_m: float, roll: float = 0.0) -> dict:
        points = ideal.points.copy()
        ideal.hand(points, window, ideal.active("M02"), roll=roll)
        index, little = points[window, first + 5].copy(), points[window, first + 17].copy()
        middle, half = (index + little) / 2.0, (index - little) * width_m / 0.06 / 2.0
        points[window, first + 5], points[window, first + 17] = middle + half, middle - half
        return ideal.evaluate(catalogue, points)["M02", "JR-03"]

    usual, narrow, collapsed = narrowed(0.06), narrowed(0.04), narrowed(0.02)
    assert usual["uncertainty"] == pytest.approx(27.0, abs=1.0)
    assert narrow["value"] == pytest.approx(usual["value"], abs=0.5)
    assert narrow["uncertainty"] == pytest.approx(usual["uncertainty"] + 10.0, abs=1.0)
    assert (collapsed["state"], collapsed["value"]) == ("not_measurable", None)
    # A palm clearly facing sideways is still reported when it is measured at its own width.
    assert narrowed(0.06, roll=90.0)["state"] == DEVIATION
    assert narrowed(0.02, roll=90.0)["state"] == "not_measurable"


@pytest.mark.parametrize("degrees", [10.0, 30.0, 45.0])
def test_the_head_tilt_is_the_real_tilt_of_the_head(ideal: Ideal, catalogue: dict, degrees: float) -> None:
    """The line from an ear to the nose runs sideways too and showed 27 degrees for a tilt of 40."""
    points = ideal.points.copy()
    ideal.lower_head(points, ideal.window("M03"), degrees)
    assert ideal.evaluate(catalogue, points)["M03", "G-12"]["value"] == pytest.approx(degrees, abs=1.0)


def test_the_ideal_athlete_passes_every_rule_that_can_pass(ideal: Ideal, catalogue: dict) -> None:
    """A limit as small as its own allowance could never say that a correct athlete is right."""
    modes = {rule["id"]: rule["check"]["mode"] for rule in catalogue["rules"]}
    unsure = {
        key: (result["value"], result["uncertainty"], result["limits"])
        for key, result in ideal.evaluate(catalogue).items()
        if modes[key[1]] == "detection" and result["state"] == "boundary"
    }
    assert unsure == {}

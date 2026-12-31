"""Source-bound technique rules: catalogue contract, decision logic and known errors.

The synthetic athlete exercises all 18 movements end to end (automatic segmentation,
direction reference, rules). It checks the logic, not the accuracy on recordings.
"""

from __future__ import annotations

import html
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.poomsae_scoring.direction_reference import load_direction_reference_config
from src.poomsae_scoring import (
    ScoringContractError,
    derive_athlete_local_direction_reference,
    load_poomsae_spec,
)
from src.poomsae_scoring.automatic_segmentation import build_segmentation_timeline, detect_automatic_segments
from src.poomsae_scoring.error_video import _index_events, _reading_pause_anchors
from src.poomsae_scoring.review_report import build_review_html
from src.poomsae_scoring.rule_events import (
    EVENT_KINDS,
    REASON_LABELS,
    STATE_LABELS,
    build_rule_events,
    format_value,
)
from src.poomsae_scoring.synthetic_performance import Scenario, generate_performance
from src.poomsae_scoring.technique_rule_measures import MEASURED_ALLOWANCES, RULE_MEASURES
from src.poomsae_scoring.technique_rules import (
    DECIDING_MODES,
    DEVIATION,
    check_catalogue_matches_spec,
    classify_interval,
    evaluate_technique_rules,
    group_results,
    in_foot_lengths,
    load_technique_rules,
    parse_foot_length,
    validate_technique_rules,
)
from tests.ideal_athlete import Ideal

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE_PATH = ROOT / "config" / "scoring" / "technique_rules" / "taegeuk_1_technique_rules_v1.yaml"
SPEC_PATH = ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml"
PROFILE_PATH = ROOT / "config" / "scoring" / "engineering" / "athlete_direction_reference_v1.yaml"

F, L, R, B = "initial_forward", "initial_left", "initial_right", "initial_backward"
# Kukkiwon textbook pp. 244-251, checked against the Kukkiwon demonstration video.
# Written here by hand so that neither the spec nor the catalogue can vouch for itself.
BOOK_DIRECTIONS = dict(zip(
    [f"M{index:02d}" for index in range(1, 19)],
    [L, L, R, R, F, F, R, R, L, L, F, F, L, L, R, R, B, B],
    strict=True,
))
SHA = "a" * 64


@pytest.fixture(scope="module")
def spec() -> dict:
    return load_poomsae_spec(SPEC_PATH)


@pytest.fixture(scope="module")
def catalogue() -> dict:
    return load_technique_rules(CATALOGUE_PATH)


def _raw() -> dict:
    return yaml.safe_load(CATALOGUE_PATH.read_text(encoding="utf-8"))


def _rule(payload: dict, rule_id: str) -> dict:
    return next(rule for rule in payload["rules"] if rule["id"] == rule_id)


# --- directions -------------------------------------------------------------------


def test_spec_and_catalogue_directions_match_the_textbook(spec: dict, catalogue: dict) -> None:
    """M07-M10 were mirrored in the spec; the synthetic bench shares the spec and could not see it."""
    assert {item["movement_id"]: item["direction"] for item in spec["movements"]} == BOOK_DIRECTIONS
    assert {key: value["direction"] for key, value in catalogue["movements"].items()} == BOOK_DIRECTIONS
    check_catalogue_matches_spec(catalogue, spec)

    mirrored = deepcopy(spec)
    for movement in mirrored["movements"]:
        if movement["movement_id"] in {"M07", "M08"}:
            movement["direction"] = L
    with pytest.raises(ScoringContractError, match=r"\['M07', 'M08'\]"):
        check_catalogue_matches_spec(catalogue, mirrored)


# --- catalogue contract -----------------------------------------------------------


def test_catalogue_covers_every_rule_and_never_carries_points(catalogue: dict) -> None:
    rules = catalogue["rules"]
    assert len(rules) == 95
    assert catalogue["policy"] == {
        "score_effect": None, "deductions_enabled": False, "candidate_meaning": "review_candidate_not_deduction",
    }
    used = {rule["check"]["measure"] for rule in rules} - {None, "total_duration_sec"}
    assert used == set(RULE_MEASURES), "every measure must serve a rule and every rule a measure"
    for rule in rules:
        if rule["measurable"] == "no":
            assert rule["check"]["mode"] == "none", rule["id"]
        if rule["check"]["mode"] in DECIDING_MODES:
            assert catalogue["bases"][rule["basis"]]["decidable"], rule["id"]
            assert all(catalogue["decisions"][item]["status"] != "open" for item in rule["decisions"]), rule["id"]
    # Numbers that decide must be numbers printed in a source (K-03, K-08, K-09, WT 16-3.1).
    assert {rule["id"]: rule["check"]["limits"] for rule in rules if rule["check"]["mode"] == "limit"} == {
        "G-05": [3.0], "G-09": [90.0], "AS-03": [30.0], "AG-01": [4.0, 4.5], "AG-03": [30.0], "MA-05": [90.0, 120.0],
    }
    # Read from an official error picture, not printed: never a pass (AD-063). Their limits come
    # from the stored readings (tests/test_rule_error_coverage.py).
    pictures = {rule["id"]: rule for rule in rules if rule["check"]["mode"] == "picture"}
    assert len(pictures) == 18 and pictures["AS-01"]["check"]["limits"] == [1.29, 3.07]
    assert all(rule["check"]["reason"] in REASON_LABELS for rule in pictures.values())
    # A training source describes the correct form but no error: never a candidate (AD-064).
    deviations = {rule["id"]: rule for rule in rules if rule["check"]["mode"] == DEVIATION}
    assert {key: rule["check"]["limits"] for key, rule in deviations.items()} == {
        "G-12": [15.0], "AM-06": [8.0], "MA-08": [8.0], "EM-06": [8.0], "JR-08": [8.0], "SQ-10": [0.2],
        "HZ-03": [160.0], "AS-04": [160.0], "AG-09": [160.0], "HZ-06": [35.0], "AS-02": [-45.0, 50.0],
        "AG-02": [-45.0, 50.0], "MA-03": [-20.0, 50.0], "AC-11": [30.0], "JR-03": [45.0], "AC-07": [90.0],
    }
    for rule in deviations.values():
        assert not catalogue["bases"][rule["basis"]]["decidable"], rule["id"]
        assert "(sınır" in rule["source"], f"{rule['id']} must name where its limit comes from"
    # No step (M06, M12) and the landing after a kick (M14, M16) are outside the timing rule.
    assert set(BOOK_DIRECTIONS) - set(deviations["SQ-10"]["applies_to"]["movements"]) == {"M06", "M12", "M14", "M16"}


def _decide(rule: dict, measure: str, unit: str) -> None:
    rule["check"].update(mode="limit", measure=measure, operator="max", limits=[1.0], unit=unit, reason=None)


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda p: _decide(_rule(p, "JR-12"), "torso_opening_deg", "deg"), "advisory"),
    (lambda p: (_decide(_rule(p, "AG-10"), "torso_opening_deg", "deg"),
                _rule(p, "AG-10").update(basis="book_definition")), "open expert decisions"),
    (lambda p: _rule(p, "AS-03")["check"].update(measure="invented_deg"), "unknown measure"),
    (lambda p: _rule(p, "AS-03")["check"].update(unit="cm"), "does not match"),
    (lambda p: _rule(p, "AS-03")["check"].update(unit="foot_length"), "does not match"),
    (lambda p: _rule(p, "AS-03")["check"].update(uncertainty=0.0), "above zero"),
    (lambda p: _rule(p, "AS-03")["check"].update(limits=[20.0, 30.0]), "do not match"),
    (lambda p: _rule(p, "AC-01")["check"].update(operator="min", limits=[170.0]), "cannot carry a limit"),
    (lambda p: _rule(p, "MA-05")["check"].update(limits=[120.0, 90.0]), "inverted"),
    (lambda p: _rule(p, "AS-07")["check"].update(reason="because"), "known reason"),
    (lambda p: _rule(p, "G-06")["check"].update(mode="picture", reason="any"), "official error picture"),
    (lambda p: _rule(p, "AS-01")["check"].update(reason=None), "non-empty string"),
    (lambda p: _rule(p, "SQ-10").update(basis="book_definition"), "does not need a deviation"),
    (lambda p: _rule(p, "SQ-10")["check"].update(reason=None), "non-empty string"),
    (lambda p: _rule(p, "SQ-10")["check"].update(uncertainty=0.0), "above zero"),
    (lambda p: _rule(p, "SQ-10")["check"].update(mode="detection"), "advisory"),
    (lambda p: _rule(p, "G-12").update(decisions=["K-02"]), "open expert decisions"),
    (lambda p: _rule(p, "AS-01")["check"].update(uncertainty=0.0), "above zero"),
    (lambda p: _rule(p, "AS-03").update(source="Z s.1"), "unknown sources"),
    (lambda p: _rule(p, "AS-03").update(decisions=["K-99"]), "unknown decisions"),
    (lambda p: p["rules"].append(deepcopy(p["rules"][0])), "duplicate technique rule"),
    (lambda p: p["policy"].update(deductions_enabled=True), "free of points"),
    (lambda p: _rule(p, "AS-03")["applies_to"].update(movements=["M19"]), "unknown movements"),
])
def test_catalogue_rejects_unsafe_rules(mutate, match: str) -> None:
    payload = _raw()
    mutate(payload)
    with pytest.raises(ScoringContractError, match=match):
        validate_technique_rules(payload)


def test_a_candidate_needs_the_whole_interval_outside_the_limit() -> None:
    assert classify_interval("max", [30.0], [31.0, 50.0]) == "candidate"
    assert classify_interval("max", [30.0], [25.0, 35.0]) == "boundary"
    assert classify_interval("max", [30.0], [10.0, 30.0]) == "conforms"
    assert classify_interval("min", [0.0], [-9.0, -1.0]) == "candidate"
    assert classify_interval("min", [0.0], [-1.0, 1.0]) == "boundary"
    assert classify_interval("min", [0.0], [0.0, 4.0]) == "conforms"
    assert classify_interval("range", [90.0, 120.0], [60.0, 80.0]) == "candidate"
    assert classify_interval("range", [90.0, 120.0], [121.0, 130.0]) == "candidate"
    assert classify_interval("range", [90.0, 120.0], [85.0, 95.0]) == "boundary"
    assert classify_interval("range", [90.0, 120.0], [95.0, 115.0]) == "conforms"


def test_one_root_cause_becomes_one_candidate_group() -> None:
    def row(movement: str, rule: str, group: str, state: str = "candidate") -> dict:
        return {"movement_id": movement, "rule_id": rule, "error_group": group, "state": state}

    groups = group_results([
        row("M06", "G-03", "foot_placement"), row("M06", "SQ-03", "foot_placement"),
        row("M06", "MA-05", "ma_05"), row("M12", "SQ-03", "foot_placement"),
        row("M12", "G-03", "foot_placement", "boundary"),
    ], "candidate")
    assert [(item["movement_id"], item["rule_ids"]) for item in groups] == [
        ("M06", ["G-03", "SQ-03"]), ("M06", ["MA-05"]), ("M12", ["SQ-03"]),
    ]


# --- synthetic performance, end to end --------------------------------------------


class Performance:
    """A segmented synthetic Taegeuk 1 whose points a test may change."""

    def __init__(self, spec: dict) -> None:
        self.spec = spec
        data = generate_performance(spec["movements"], Scenario("rules", seed=3))
        self.points = data["points"]
        self.fps = data["fps"]
        # The generic synthetic elbow is nearly straight; the inner block needs 90-120 deg.
        detected = detect_automatic_segments(
            self.points, fps=self.fps, movements=spec["movements"], quality=data["quality"]
        )
        self.timeline = build_segmentation_timeline(
            {**detected, "frame_count": data["frame_count"], "fps": self.fps}, spec, timeline_id="synthetic-rules",
            source_binding={"session_id": "synthetic", "run_id": "synthetic",
                            "pose_file": "outputs/synthetic/pose.json", "pose_file_sha256": SHA},
        )
        self.segments = {item["movement_id"]: item for item in self.timeline["segments"]}
        for movement_id, elbow, shoulder, wrist in (("M07", 7, 5, 9), ("M09", 8, 6, 10)):
            self.bend_elbow(self.points, movement_id, elbow, shoulder, wrist, 105.0)
        # Its wrists are bent and its kicking knee never folds again: real errors for the rules.
        for side in ("left", "right"):
            Ideal.hand(self.points, slice(0, len(self.points)), side)
        for movement_id in ("M14", "M16"):
            anchors = self.segments[movement_id]["anchors"]
            kick = next(
                item["side"] for movement in spec["movements"] if movement["movement_id"] == movement_id
                for item in movement["techniques"] if item["technique_id"] == "ap_chagi"
            )
            Ideal.fold_leg(self.points, slice(anchors["kick_apex"] + 8, anchors["landing"] - 1), kick, 60.0)

    def frames(self, movement_id: str, radius: int = 12) -> slice:
        segment = self.segments[movement_id]
        centre = segment["anchors"]["fixation"]
        return slice(max(segment["start_frame"], centre - radius), min(segment["end_frame"], centre + radius) + 1)

    def bend_elbow(self, points: np.ndarray, movement_id: str, elbow: int, shoulder: int, wrist: int, angle: float) -> None:
        window = self.frames(movement_id)
        a, b = points[window, shoulder], points[window, wrist]
        half = np.linalg.norm(b - a, axis=1, keepdims=True) / 2.0
        points[window, elbow] = (a + b) / 2.0 - np.asarray([0.0, 0.0, 1.0]) * half / np.tan(np.radians(angle / 2.0))

    def evaluate(self, catalogue: dict, points: np.ndarray | None = None, **options) -> dict:
        points = self.points if points is None else points
        shape = points.shape[:2]
        pose = {
            "keypoints_3d_world": points,
            "reliability_valid_mask": np.ones(shape, dtype=bool),
            "used_cameras": np.full(shape, 2),
            "reprojection_error": np.ones(shape),
        }
        envelope = derive_athlete_local_direction_reference(
            pose, self.spec, self.timeline, load_direction_reference_config(PROFILE_PATH)
        )
        assert envelope["status"] == "derived", envelope["reason"]
        return evaluate_technique_rules(
            pose, self.spec, self.timeline, catalogue, direction_reference=envelope["reference"], **options
        )


@pytest.fixture(scope="module")
def performance(spec: dict) -> Performance:
    result = Performance(spec)
    assert len(result.segments) == 18
    return result


def _results(report: dict) -> dict[tuple[str, str], dict]:
    return {
        (section["movement_id"], result["rule_id"]): result
        for section in report["sections"] for result in section["results"]
    }


def _candidates(report: dict) -> set[tuple[str, str]]:
    return {key for key, result in _results(report).items() if result["state"] == "candidate"}


def test_a_correct_full_performance_has_no_candidate(performance: Performance, catalogue: dict) -> None:
    report = performance.evaluate(catalogue)
    results = _results(report)

    assert _candidates(report) == set()
    assert report["candidate_groups"] == [] and report["deviation_groups"] == []
    assert all(item["state"] != DEVIATION for item in results.values())
    assert report["score"] is None and report["deductions"] == []
    assert all(item["score_effect"] is None and item["deduction_points"] is None for item in results.values())
    assert report["summary"]["rule_count"] == 95
    # Every movement's direction, foot and hand are confirmed, M07-M10 included.
    for movement_id in BOOK_DIRECTIONS:
        assert results[movement_id, "SQ-02"]["state"] == "conforms", movement_id
        assert results[movement_id, "G-03"]["state"] == "conforms", movement_id
        assert results[movement_id, "G-02"]["state"] == "conforms", movement_id
    for movement_id in ("M14", "M16"):
        assert results[movement_id, "AC-02"]["state"] == "measured_only"
        assert results[movement_id, "AC-09"]["state"] == "conforms"
        # The synthetic ankle peaks at 0.93 m; hips are at 0.95 m and shoulders at 1.45 m.
        # The three-frame median lowers this very fast peak by about 0.8 cm (1.6 %).
        assert results[movement_id, "AC-12"]["value"] == pytest.approx(-4.0, abs=2.0)
    assert results["PERFORMANCE", "G-09"]["state"] == "conforms"
    # Foot-length rules wait for a ruler measurement and still show centimetres.
    assert results["M05", "AG-01"]["state"] == "unit_unverified"
    assert results["M05", "AG-01"]["unit"] == "cm"


def test_foot_length_rules_decide_only_with_a_consistent_ruler_length(performance: Performance, catalogue: dict) -> None:
    skeleton = float(np.median(np.linalg.norm(performance.points[:, 17] - performance.points[:, 19], axis=1)))
    length_cm = _results(performance.evaluate(catalogue))["M05", "AG-01"]["value"]

    matching = _results(performance.evaluate(catalogue, foot_length_m=skeleton))["M05", "AG-01"]
    assert matching["unit"] == "foot_length"
    assert matching["value"] == pytest.approx(length_cm / (100.0 * skeleton))
    assert matching["state"] in {"conforms", "boundary", "candidate"}

    # A ruler length that disagrees with the skeleton widens the interval instead of deciding.
    wrong = _results(performance.evaluate(catalogue, foot_length_m=skeleton * 1.4))["M05", "AG-01"]
    assert wrong["evidence"]["local_foot_scale_error"] == pytest.approx(1 - 1 / 1.4, abs=0.02)
    assert wrong["uncertainty"] > 0.25 * wrong["value"]
    with pytest.raises(ScoringContractError, match="foot_length_m"):
        performance.evaluate(catalogue, foot_length_m=26.5)


def test_a_foot_length_is_one_value_or_an_ordered_range() -> None:
    assert parse_foot_length(None) is None
    assert parse_foot_length(0.265) == parse_foot_length([0.265]) == (0.265, 0.265)
    assert parse_foot_length([0.26, 0.28]) == parse_foot_length((0.26, 0.28)) == (0.26, 0.28)
    for wrong in ([0.28, 0.26], [0.26, 0.27, 0.28], [], [0.26, 0.45], 26.5, True, "0.26", [0.26, None]):
        with pytest.raises(ScoringContractError, match="foot_length_m"):
            parse_foot_length(wrong)


def test_a_foot_length_range_decides_only_when_every_length_agrees(catalogue: dict) -> None:
    limits = _rule(catalogue, "AG-01")["check"]["limits"]
    assert limits == [4.0, 4.5]

    def decide(value: float, foot_length: tuple[float, float], local: list[float]) -> tuple[str, float, float]:
        centre, allowance, _ = in_foot_lengths(value, 4.5, local, foot_length)
        low, high = centre - allowance, centre + allowance
        return classify_interval("range", limits, [low, high]), low, high

    # Real M05: 74.5 cm is too short for every length that EU size 43 shoes allow.
    local = [24.2, 23.6]
    assert decide(74.5, (0.26, 0.28), local)[0] == "candidate"
    # The range covers every single length in it, not only its two ends.
    _, low, high = decide(74.5, (0.24, 0.30), local)
    for length in np.linspace(0.24, 0.30, 61):
        centre, allowance, _ = in_foot_lengths(74.5, 4.5, local, (length, length))
        assert low <= centre - allowance + 1e-9 and centre + allowance <= high + 1e-9

    # 96 cm is too short for the longest foot but not for the shortest: no decision.
    assert decide(96.0, (0.29, 0.29), [29.0])[0] == "candidate"
    assert decide(96.0, (0.23, 0.23), [23.0])[0] != "candidate"
    assert decide(96.0, (0.23, 0.29), [23.0, 29.0])[0] == "boundary"
    # A single value keeps its own allowance.
    value, allowance, error = in_foot_lengths(108.0, 4.0, [27.0], (0.27, 0.27))
    assert (value, allowance, error) == pytest.approx((4.0, 4.0 / 27.0, 0.0))


def test_the_report_records_the_foot_length_range_it_used(performance: Performance, catalogue: dict) -> None:
    skeleton = float(np.median(np.linalg.norm(performance.points[:, 17] - performance.points[:, 19], axis=1)))
    report = performance.evaluate(catalogue, foot_length_m=[skeleton - 0.005, skeleton + 0.005])
    expected = pytest.approx([skeleton - 0.005, skeleton + 0.005])
    assert report["foot_length_range_m"] == expected
    results = _results(report)
    assert results["M05", "AG-01"]["evidence"]["foot_length_range_m"] == expected
    assert results["M05", "AG-01"]["unit"] == "foot_length"
    assert results["M02", "AS-01"]["unit"] == "foot_length"

    unknown = performance.evaluate(catalogue)
    assert unknown["foot_length_range_m"] is None
    assert _results(unknown)["M05", "AG-01"]["state"] == "unit_unverified"
    assert _results(unknown)["M05", "AG-01"]["reason"] in REASON_LABELS
    assert "local_foot_scale_not_measurable" in REASON_LABELS


def _space_feet(performance: Performance, movement_id: str, lengths: float) -> tuple[np.ndarray, float]:
    """Slide the front foot until the big toes are this many foot lengths apart."""
    points = performance.points.copy()
    foot = float(np.median(np.linalg.norm(points[:, 17] - points[:, 19], axis=1)))
    movement = next(item for item in performance.spec["movements"] if item["movement_id"] == movement_id)
    left_leads = movement["stance"].startswith("left")
    front, rear_toe = ((15, 17, 18, 19), 20) if left_leads else ((16, 20, 21, 22), 17)
    window = performance.frames(movement_id)
    forward = (points[window, front[1]] - points[window, front[3]]) * [1.0, 1.0, 0.0]
    forward = np.rint(forward / np.linalg.norm(forward, axis=1, keepdims=True))  # the model walks along the axes
    now = np.sum((points[window, front[1]] - points[window, rear_toe]) * forward, axis=1, keepdims=True)
    for joint in front:
        points[window, joint] += forward * (lengths * foot - now)
    return points, foot


@pytest.mark.parametrize("movement_id", ["M01", "M02"])  # the left and the right foot in front
@pytest.mark.parametrize(("lengths", "state"), [
    (1.0, "candidate"), (1.25, "boundary"), (1.35, "measured_only"), (2.0, "measured_only"),
    (3.0, "measured_only"), (3.15, "boundary"), (3.5, "candidate"),
])
def test_the_space_between_the_feet_is_compared_with_the_error_pictures(
    performance: Performance, catalogue: dict, movement_id: str, lengths: float, state: str,
) -> None:
    points, foot = _space_feet(performance, movement_id, lengths)
    result = _results(performance.evaluate(catalogue, points, foot_length_m=foot))[movement_id, "AS-01"]
    assert result["value"] == pytest.approx(lengths, abs=0.05)
    assert result["state"] == state  # between the correct form and the picture nothing is passed
    assert result["reason"] == {
        "measured_only": "not_as_bad_as_error_picture", "boundary": "possible_error",
    }.get(state)
    assert result["score_effect"] is None and result["deduction_points"] is None


def test_a_short_stance_needs_a_known_foot_length_and_the_right_foot_in_front(
    performance: Performance, catalogue: dict,
) -> None:
    points, foot = _space_feet(performance, "M02", 1.0)
    assert ("M02", "AS-01") in _candidates(performance.evaluate(catalogue, points, foot_length_m=foot))
    assert _results(performance.evaluate(catalogue, points))["M02", "AS-01"]["state"] == "unit_unverified"
    # Too short for a long foot, not for a short one: no decision.
    wide = performance.evaluate(catalogue, points, foot_length_m=[0.155, 0.30])
    assert _results(wide)["M02", "AS-01"]["state"] == "boundary"
    # With the other foot in front the distance belongs to another stance.
    reversed_feet, _ = _space_feet(performance, "M02", -1.0)
    blocked = _results(performance.evaluate(catalogue, reversed_feet, foot_length_m=foot))["M02", "AS-01"]
    assert (blocked["state"], blocked["reason"]) == ("not_measurable", "expected_lead_foot_is_not_in_front")


def test_a_foot_length_is_not_rounded_onto_its_limit() -> None:
    assert format_value(1.25, None, "foot_length") == "1,25 ayak boyu"  # the real M03 bound; its limit is 1.3
    assert format_value(0.97, 0.28, "foot_length") == "0,97 ± 0,28 ayak boyu"
    assert format_value(-27.04, 26.93, "deg") == "−27,0 ± 26,9°"


def test_toe_distance_ignores_where_the_skeleton_puts_the_toes_and_heels(
    performance: Performance, catalogue: dict,
) -> None:
    points, foot = _space_feet(performance, "M02", 2.0)
    before = _results(performance.evaluate(catalogue, points))["M02", "AS-01"]["value"]
    shrunk = points.copy()
    for toe, heel in ((17, 19), (20, 22)):  # both skeleton feet end 2 cm inside the real toes
        axis = (points[:, toe] - points[:, heel]) / np.linalg.norm(points[:, toe] - points[:, heel], axis=1)[:, None]
        shrunk[:, toe] -= 0.02 * axis
    after = _results(performance.evaluate(catalogue, shrunk))["M02", "AS-01"]["value"]
    assert after == pytest.approx(before, abs=0.5)  # centimetres


# --- deviations from the described correct form -------------------------------------

LEFT_FOOT, RIGHT_FOOT = (15, 17, 18, 19), (16, 20, 21, 22)


def _earlier_feet(performance: Performance, movement_id: str, frames: int) -> np.ndarray:
    """Both feet reach their final place this many frames earlier; the hands keep their time."""
    points = performance.points.copy()
    segment = performance.segments[movement_id]
    own = np.arange(segment["start_frame"], segment["anchors"]["fixation"])
    source = np.minimum(own + frames, segment["anchors"]["fixation"])
    for joint in LEFT_FOOT + RIGHT_FOOT:
        points[own, joint] = performance.points[source, joint]
    return points


@pytest.mark.parametrize(("frames", "state"), [(0, "measured_only"), (9, "boundary"), (16, "deviation")])
def test_a_hand_that_ends_after_the_step_is_a_deviation(
    performance: Performance, catalogue: dict, frames: int, state: str,
) -> None:
    natural = _results(performance.evaluate(catalogue))["M02", "SQ-10"]["value"]
    assert natural == pytest.approx(7 / 60.0, abs=0.02)  # the synthetic hand ends 7 frames after the foot
    report = performance.evaluate(catalogue, _earlier_feet(performance, "M02", frames))
    result = _results(report)["M02", "SQ-10"]
    assert result["value"] == pytest.approx(natural + frames / 60.0, abs=0.02)
    assert result["state"] == state
    assert result["reason"] == {"measured_only": "no_clear_deviation", "boundary": "possible_deviation"}.get(state)
    assert ("M02", "SQ-10") not in _candidates(report)
    assert result["score_effect"] is None and result["deduction_points"] is None
    # The evidence is the delay itself, not the whole movement.
    segment, evidence = performance.segments["M02"], result["evidence"]
    assert segment["start_frame"] < evidence["start_frame"] < evidence["end_frame"] <= segment["anchors"]["fixation"]
    assert (evidence["end_frame"] - evidence["start_frame"]) / 60.0 == pytest.approx(result["value"])


def test_the_step_is_finished_only_when_both_feet_are_in_place(performance: Performance, catalogue: dict) -> None:
    """On the real M03 the rear foot still turned half a second after the front foot landed."""
    points = _earlier_feet(performance, "M02", 16)
    segment = performance.segments["M02"]
    fixation = segment["anchors"]["fixation"]
    assert _results(performance.evaluate(catalogue, points))["M02", "SQ-10"]["state"] == "deviation"

    turning = points.copy()
    for joint in LEFT_FOOT:  # the rear foot of M02
        turning[segment["start_frame"]:fixation - 9, joint, 0] += 0.06
    late = _results(performance.evaluate(catalogue, turning))["M02", "SQ-10"]
    assert late["state"] == "measured_only" and late["value"] < 0.2

    jumping = points.copy()
    jumping[fixation - 3, 17] += 0.2  # one hidden toe point jumps; the other two points stay
    jumping[fixation - 4, 17] += 0.2
    assert _results(performance.evaluate(catalogue, jumping))["M02", "SQ-10"]["state"] == "deviation"

    standing = performance.points.copy()
    for joint in LEFT_FOOT + RIGHT_FOOT:
        standing[segment["start_frame"]:fixation + 10, joint] = standing[fixation, joint]
    assert _results(performance.evaluate(catalogue, standing))["M02", "SQ-10"]["state"] == "not_measurable"


def test_a_foot_resting_near_the_settling_threshold_makes_the_delay_only_possible(
    performance: Performance, catalogue: dict,
) -> None:
    """On the real M02 a heel stayed 3-5 cm from its final place: 1 cm of point error decides the delay."""
    points = _earlier_feet(performance, "M02", 16)
    clear = _results(performance.evaluate(catalogue, points))["M02", "SQ-10"]
    assert clear["state"] == "deviation"
    segment = performance.segments["M02"]
    sliding = points.copy()
    for joint in LEFT_FOOT:  # 3.5 cm from its final place until 9 frames before the end
        sliding[segment["start_frame"]:segment["anchors"]["fixation"] - 9, joint, 0] += 0.035
    result = _results(performance.evaluate(catalogue, sliding))["M02", "SQ-10"]
    assert result["value"] == pytest.approx(clear["value"], abs=0.02)  # the 4 cm reading is unchanged
    assert result["uncertainty"] > clear["uncertainty"] + 0.1
    assert (result["state"], result["reason"]) == ("boundary", "possible_deviation")


@pytest.mark.parametrize(("degrees", "state"), [(10.0, "measured_only"), (20.0, "boundary"), (40.0, "deviation")])
def test_a_lowered_head_is_compared_with_the_ready_stance(
    performance: Performance, catalogue: dict, degrees: float, state: str,
) -> None:
    points = performance.points.copy()
    # The ready stance is 5 degrees down: it is the zero, not the horizontal.
    Ideal.lower_head(points, slice(0, performance.segments["M01"]["start_frame"]), 5.0)
    Ideal.lower_head(points, performance.frames("M03"), 5.0 + degrees)
    report = performance.evaluate(catalogue, points)
    result = _results(report)["M03", "G-12"]
    assert result["value"] == pytest.approx(degrees, abs=0.5)
    assert result["state"] == state
    assert ("M03", "G-12") not in _candidates(report)


def test_a_badly_placed_hidden_ear_cannot_lower_the_head(performance: Performance, catalogue: dict) -> None:
    points = performance.points.copy()
    window = performance.frames("M03")
    points[window, 4, 2] += 0.06  # this ear alone would read far down
    result = _results(performance.evaluate(catalogue, points))["M03", "G-12"]
    assert result["value"] == pytest.approx(0.0, abs=0.5)
    assert result["state"] == "measured_only"


@pytest.mark.parametrize(("movement_id", "rule_id", "wrist", "hip"), [("M01", "AM-06", 10, 12), ("M02", "JR-08", 9, 11)])
@pytest.mark.parametrize(("forward_cm", "state"), [(5.0, "measured_only"), (12.0, "boundary"), (24.0, "deviation")])
def test_a_pulling_hand_left_in_front_is_a_deviation(
    performance: Performance, catalogue: dict, movement_id: str, rule_id: str, wrist: int, hip: int,
    forward_cm: float, state: str,
) -> None:
    points = performance.points.copy()
    window = performance.frames(movement_id)
    across = (points[window, 12] - points[window, 11]) * [1.0, 1.0, 0.0]
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    forward = np.cross([0.0, 0.0, 1.0], across)
    now = np.sum((points[window, wrist] - points[window, hip]) * forward, axis=1, keepdims=True)
    points[window, wrist] += forward * (forward_cm / 100.0 - now)
    report = performance.evaluate(catalogue, points)
    result = _results(report)[movement_id, rule_id]
    assert result["value"] == pytest.approx(forward_cm, abs=0.5)
    assert result["uncertainty"] > 4.0  # the pelvis facing widens it with the hand's distance
    assert result["state"] == state
    assert (movement_id, rule_id) not in _candidates(report)


def test_a_wide_interval_alone_is_not_a_possible_deviation(performance: Performance, catalogue: dict) -> None:
    """A hidden hand with a large spread says nothing while its value is within the limit."""
    uncertain = deepcopy(catalogue)
    _rule(uncertain, "JR-08")["check"]["uncertainty"] = 20.0
    result = _results(performance.evaluate(uncertain))["M02", "JR-08"]
    assert result["interval"][1] > 8.0 > result["value"]
    assert (result["state"], result["reason"]) == ("measured_only", "no_clear_deviation")


def test_a_bent_inner_block_elbow_is_one_candidate(performance: Performance, catalogue: dict) -> None:
    points = performance.points.copy()
    performance.bend_elbow(points, "M07", 7, 5, 9, 70.0)
    assert _candidates(performance.evaluate(catalogue, points)) == {("M07", "MA-05")}


def test_the_elbow_rule_can_no_longer_say_conforms_and_says_so(performance: Performance, catalogue: dict) -> None:
    """Its allowance, measured against motion capture (AD-098), is wider than the accepted 90-120 degrees."""
    check = _rule(catalogue, "MA-05")["check"]
    assert 2.0 * check["uncertainty"] > check["limits"][1] - check["limits"][0]
    assert "“uygun” denemez" in check["target"]
    result = _results(performance.evaluate(catalogue))["M07", "MA-05"]
    assert result["value"] == pytest.approx(105.0, abs=2.0)  # the middle of the range
    assert (result["state"], result["reason"]) == ("boundary", "allowance_wider_than_the_accepted_range")
    assert "uygun" in REASON_LABELS[result["reason"]]
    # A range the allowance fits into keeps its plain states.
    narrow = deepcopy(catalogue)
    _rule(narrow, "MA-05")["check"]["uncertainty"] = 8.0
    result = _results(performance.evaluate(narrow))["M07", "MA-05"]
    assert (result["state"], result["reason"]) == ("conforms", None)


def test_allowances_measured_against_motion_capture_are_kept_together(catalogue: dict) -> None:
    """AD-098. The same measure has the same allowance; a limit is not touched by it."""
    measured = {"elbow_angle_deg": 18.0, "hikite_forward_cm": 8.0, "elbow_above_wrist_cm": 4.0, "knee_past_toe_cm": 6.0}
    assert set(measured) == MEASURED_ALLOWANCES
    found: dict[str, set[float]] = {}
    for rule in catalogue["rules"]:
        if rule["check"]["measure"] in measured:
            found.setdefault(rule["check"]["measure"], set()).add(rule["check"]["uncertainty"])
    assert found == {measure: {allowance} for measure, allowance in measured.items()}
    pulled = [rule for rule in catalogue["rules"] if rule["check"]["measure"] == "hikite_forward_cm"]
    assert len(pulled) == 4 and all("kaçırabilir" in rule["check"]["target"] for rule in pulled)


def test_an_open_rear_foot_and_a_lifted_heel_are_found(performance: Performance, catalogue: dict) -> None:
    points = performance.points.copy()
    # M05: left foot in front; turn the right (rear) foot outward and lift its heel.
    window = performance.frames("M05")
    heel = points[window, 22].copy()
    angle = np.radians(-65.0)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for toe in (20, 21):
        points[window, toe, :2] = heel[:, :2] + (points[window, toe, :2] - heel[:, :2]) @ rotation.T
    points[window, 22, 2] += 0.10
    assert _candidates(performance.evaluate(catalogue, points)) == {("M05", "AG-03"), ("M05", "AG-04")}


def test_an_inward_rear_foot_is_not_an_open_rear_foot(performance: Performance, catalogue: dict) -> None:
    points = performance.points.copy()
    window = performance.frames("M05")
    angle = np.radians(50.0)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for toe in (20, 21):
        points[window, toe, :2] = points[window, 22, :2] + (points[window, toe, :2] - points[window, 22, :2]) @ rotation.T
    result = _results(performance.evaluate(catalogue, points))["M05", "AG-03"]
    # Not an error, and not right either: the source limits only the outward side.
    assert result["value"] < -20.0 and (result["state"], result["reason"]) == ("measured_only", "foot_turned_inward_has_no_limit")


def test_a_step_in_m12_is_one_root_cause_and_blocks_stance_measures(performance: Performance, catalogue: dict) -> None:
    """The real M06 of the recording shows this error: a step where the feet must stay."""
    points = performance.points.copy()
    segment = performance.segments["M12"]
    fixation = segment["anchors"]["fixation"]
    left_leg = [15, 17, 18, 19]
    # M12 stands in right ap-gubi facing +y: the left (rear) foot steps 1.6 m ahead.
    ramp = np.zeros(points.shape[0])
    ramp[segment["start_frame"] + 8:fixation - 12] = np.linspace(0.0, 1.6, fixation - 12 - segment["start_frame"] - 8)
    ramp[fixation - 12:segment["end_frame"] + 1] = 1.6
    points[:, left_leg, 1] += ramp[:, None]
    report = performance.evaluate(catalogue, points)
    results = _results(report)

    assert {("M12", "SQ-03"), ("M12", "G-03")} <= _candidates(report)
    group = [item for item in report["candidate_groups"] if item["movement_id"] == "M12"]
    assert len(group) == 1 and group[0]["error_group"] == "foot_placement"
    # JR-11 names the fist on the rear foot's side, so reversed feet void it as well.
    for rule_id in ("AG-01", "AG-03", "AG-04", "AG-08", "AG-09", "JR-11"):
        assert results["M12", rule_id]["state"] == "not_measurable", rule_id
        assert results["M12", rule_id]["reason"] == "expected_lead_foot_is_not_in_front"


def _step_in_m12(performance: Performance) -> np.ndarray:
    points = performance.points.copy()
    segment = performance.segments["M12"]
    stop = segment["anchors"]["fixation"] - 12
    start = segment["start_frame"] + 8
    ramp = np.zeros(points.shape[0])
    ramp[start:stop] = np.linspace(0.0, 1.6, stop - start)
    ramp[stop:segment["end_frame"] + 1] = 1.6
    points[:, [15, 17, 18, 19], 1] += ramp[:, None]
    return points


def test_one_mistake_is_one_video_and_review_event_without_points(performance: Performance, catalogue: dict) -> None:
    report = performance.evaluate(catalogue, _step_in_m12(performance))
    timeline = performance.timeline
    events = build_rule_events(report, timeline)

    candidates = [item for item in events["events"] if item["event_kind"] == EVENT_KINDS["candidate"]]
    assert len(candidates) == len(report["candidate_groups"]) == events["summary"]["candidate_event_count"]
    event = next(item for item in candidates if item["movement_id"] == "M12")
    assert set(event["rule_ids"]) >= {"G-03", "SQ-03"}
    # The clearest evidence is shown: the step, far beyond its own measurement allowance.
    assert event["rule_id"] == "SQ-03"
    assert "G-03" in event["user_explanation"]["comparison"]
    assert event["deduction_points"] is None
    assert event["visual_geometry"]["joint_indices"]
    window, segment = event["evidence_window"], performance.segments["M12"]
    assert segment["start_frame"] <= window["start_frame"] <= window["anchor_frame"] <= window["end_frame"]
    assert window["anchor_frame"] == segment["anchors"]["fixation"]

    indexed, _, joints = _index_events(events["events"], timeline["frame_count"])
    assert window["anchor_frame"] in indexed and joints
    assert window["anchor_frame"] in _reading_pause_anchors(events["events"])
    with pytest.raises(ValueError, match="another movement timeline"):
        build_rule_events(report, {**timeline, "timeline_id": "other"})

    clean = build_rule_events(performance.evaluate(catalogue), timeline)
    assert {item["event_kind"] for item in clean["events"]} <= {EVENT_KINDS["boundary"]}


def test_deviations_and_boundary_results_get_their_own_events(performance: Performance, catalogue: dict) -> None:
    points = _earlier_feet(performance, "M02", 16)
    Ideal.lower_head(points, performance.frames("M02"), 20.0)
    report = performance.evaluate(catalogue, points)
    events = build_rule_events(report, performance.timeline)
    own = {item["event_kind"]: item for item in events["events"] if item["movement_id"] == "M02"}
    assert set(own) == {EVENT_KINDS["deviation"], EVENT_KINDS["boundary"]}

    deviation, check = own[EVENT_KINDS["deviation"]], own[EVENT_KINDS["boundary"]]
    assert (deviation["rule_id"], deviation["display_color"]) == ("SQ-10", "amber")
    assert "hata sayılmadı" in deviation["display_label"] and "puan yok" in deviation["display_label"]
    assert check["display_color"] == "blue" and "G-12" in check["rule_ids"]
    boundary = {
        item["rule_id"] for section in report["sections"] if section["movement_id"] == "M02"
        for item in section["results"] if item["state"] == "boundary"
    }
    assert set(check["rule_ids"]) == boundary == {text.split(" ")[0] for text in check["user_explanation"]["items"]}
    # A joint that an error already marks keeps the error's colour.
    assert not set(check["visual_geometry"]["joint_indices"]) & set(deviation["visual_geometry"]["joint_indices"])
    assert all(item["deduction_points"] is None for item in events["events"])
    assert [deviation["event_id"], check["event_id"]] == sorted([check["event_id"], deviation["event_id"]])
    assert "RULE-M02-x" < deviation["event_id"]  # candidates are drawn first

    # Both cards share one pause at the technique's end, although the hand stopped earlier.
    fixation = performance.segments["M02"]["anchors"]["fixation"]
    assert {item["evidence_window"]["anchor_frame"] for item in own.values()} == {fixation}
    assert all(item["evidence_window"]["end_frame"] >= fixation for item in own.values())
    assert fixation in _reading_pause_anchors(events["events"])


def test_every_state_and_reason_has_a_readable_label(performance: Performance, catalogue: dict) -> None:
    report = performance.evaluate(catalogue, _step_in_m12(performance))
    results = _results(report).values()
    assert {item["state"] for item in results} <= set(STATE_LABELS)
    assert {item["reason"] for item in results if item["reason"]} <= set(REASON_LABELS)
    assert {rule["check"]["reason"] for rule in catalogue["rules"] if rule["check"]["reason"]} <= set(REASON_LABELS)


def test_the_review_page_shows_only_the_catalogue(performance: Performance, catalogue: dict) -> None:
    report = performance.evaluate(catalogue, _step_in_m12(performance))
    timeline = performance.timeline
    events = build_rule_events(report, timeline)
    evidence = {"timeline": {"timeline_id": timeline["timeline_id"]}, "segments": [], "observability": {}}
    readiness = {"movement_timeline": {"timeline_id": timeline["timeline_id"]}, "blockers": []}

    def page(**options) -> str:
        return build_review_html(
            performance.spec, timeline, evidence, readiness, {"A": "a.mp4", "B": "b.mp4"},
            decision_evidence_report=events, technique_rules_report=report,
            technique_rule_picture_urls={"M12": "technique_rules/M12.png"}, **options,
        )

    rendered = page()
    assert 'data-review-event="RULE-M12-foot_placement"' in rendered
    assert "Gözle bakılacaklar" in rendered and "Sapmalar" not in rendered  # only lists that have an entry
    assert 'src="technique_rules/M12.png"' in rendered
    assert rendered.count('data-rule-section="M') == 18
    for rule in catalogue["rules"]:
        assert f"<code>{rule['id']}</code>" in rendered, rule["id"]
    for source in catalogue["sources"].values():
        assert html.escape(source["title"]) in rendered
    partial = deepcopy(report)
    next(section for section in partial["sections"] if section["movement_id"] == "M18")["present"] = False
    shown = build_review_html(
        performance.spec, timeline, evidence, readiness, {"A": "a.mp4", "B": "b.mp4"},
        decision_evidence_report=events, technique_rules_report=partial,
    )
    assert 'data-rule-section="M18"' not in shown
    assert "Kayıtta olmadığı için değerlendirilmeyenler: M18." in shown
    for old in ("Teknik kural envanteri", "Hareket bazlı teknik uygunluk", "Hareket ve duruş kimliği",
                "WholeBody ölçümleri", "kesinti adayı"):
        assert old not in rendered, old

    with pytest.raises(ScoringContractError, match="older rule reports"):
        page(wholebody_diagnostics_report={
            "status": "wholebody_diagnostics_only", "movement_timeline_id": timeline["timeline_id"],
        })
    with pytest.raises(ScoringContractError, match="same MovementTimeline"):
        build_review_html(
            performance.spec, timeline, evidence, readiness, {"A": "a.mp4", "B": "b.mp4"},
            decision_evidence_report=events, technique_rules_report={**report, "movement_timeline_id": "other"},
        )


def test_the_wrong_punching_hand_is_found(performance: Performance, catalogue: dict) -> None:
    points = performance.points.copy()
    window = performance.frames("M08", radius=20)
    # M08 punches with the right hand; swap the hands at the end of the punch.
    for left, right in ((9, 10), (7, 8)):
        points[window, left], points[window, right] = points[window, right].copy(), points[window, left].copy()
    assert ("M08", "JR-11") in _candidates(performance.evaluate(catalogue, points))


def test_a_mirrored_direction_is_found_and_blocks_direction_measures(
    performance: Performance, catalogue: dict, spec: dict,
) -> None:
    """Turn the whole athlete by 180 degrees in M07: the old spec error, made visible."""
    points = performance.points.copy()
    window = performance.frames("M07")
    centre = points[window][:, [11, 12], :2].mean(axis=1, keepdims=True)
    points[window, :, :2] = 2.0 * centre - points[window, :, :2]
    report = performance.evaluate(catalogue, points)
    results = _results(report)

    assert {("M07", "SQ-02"), ("M07", "G-06")} <= _candidates(report)
    assert results["M07", "AS-03"]["state"] == "not_measurable"
    assert results["M07", "MA-05"]["value"] == pytest.approx(105.0, abs=2.0)  # a joint angle needs no direction
    assert len([item for item in report["candidate_groups"] if item["movement_id"] == "M07"]) == 1


def test_a_long_pause_is_found_at_the_movement_before_it(performance: Performance, catalogue: dict) -> None:
    slow = deepcopy(performance.timeline)
    following = next(item for item in slow["segments"] if item["movement_id"] == "M09")
    paused = next(item for item in slow["segments"] if item["movement_id"] == "M08")
    gap = (following["start_frame"] - paused["anchors"]["fixation"]) / performance.fps
    assert gap < 3.0
    original = performance.timeline
    stretched = Performance.__new__(Performance)
    stretched.__dict__.update(performance.__dict__)
    # The same poses at a fifth of the frame rate: every hold lasts five times longer.
    slow["fps"] = performance.fps / 8.0
    stretched.timeline = slow
    found = {key for key in _candidates(stretched.evaluate(catalogue)) if key[1] == "G-05"}
    expected = {
        (first["movement_id"], "G-05")
        for first, second in zip(original["segments"], original["segments"][1:], strict=False)
        if (second["start_frame"] - first["anchors"]["fixation"]) / slow["fps"] - 0.1 > 3.0
    }
    assert found == expected and expected


def test_missing_evidence_is_unmeasurable_and_never_a_candidate(performance: Performance, catalogue: dict) -> None:
    points = performance.points.copy()
    points[:, :] = np.where(np.isin(np.arange(133), [15, 16])[None, :, None], np.nan, points)
    results = _results(performance.evaluate(catalogue, points))
    for rule_id in ("G-03", "AS-04"):
        assert results["M01", rule_id]["state"] == "not_measurable"
    assert results["M06", "SQ-03"]["state"] == "not_measurable"


def test_an_unrecorded_movement_is_reported_as_not_in_the_recording(
    performance: Performance, catalogue: dict,
) -> None:
    partial = Performance.__new__(Performance)
    partial.__dict__.update(performance.__dict__)
    timeline = deepcopy(performance.timeline)
    timeline["segments"] = timeline["segments"][:6]
    observed = [item["movement_id"] for item in timeline["segments"]]
    timeline["coverage"] = {
        "recording_scope": "partial_sequence", "observed_movement_ids": observed,
        "missing_movement_ids": [key for key in BOOK_DIRECTIONS if key not in observed],
        "source_end_reason": "synthetic test prefix",
    }
    partial.timeline = timeline
    results = _results(partial.evaluate(catalogue))
    assert results["M14", "AC-02"]["state"] == "not_in_recording"
    assert results["PERFORMANCE", "G-09"]["state"] == "not_in_recording"
    assert results["M06", "G-05"]["state"] == "not_measurable"  # nothing follows M06 here


def test_without_a_direction_reference_direction_rules_do_not_decide(
    performance: Performance, catalogue: dict,
) -> None:
    shape = performance.points.shape[:2]
    report = evaluate_technique_rules(
        {"keypoints_3d_world": performance.points, "reliability_valid_mask": np.ones(shape, dtype=bool),
         "used_cameras": np.full(shape, 2), "reprojection_error": np.ones(shape)},
        performance.spec, performance.timeline, catalogue, direction_reference=None,
    )
    results = _results(report)
    assert report["direction_reference_status"] == "missing"
    for rule_id in ("SQ-02", "G-03", "G-06"):
        assert results["M07", rule_id]["state"] == "not_measurable"
    assert results["M07", "MA-05"]["value"] == pytest.approx(105.0, abs=2.0)
    assert _candidates(report) == set()


@pytest.mark.parametrize(("end_moment", "said"), [("not_seen", "noktalar o anda kayıp"), ("not_clear", "eller görünüyor ama durmadı")])
def test_rules_stay_silent_at_an_end_moment_that_was_not_seen(
    performance: Performance, catalogue: dict, end_moment: str, said: str,
) -> None:
    timeline, segments = performance.timeline, performance.timeline["segments"]
    marked = [{**item, "end_moment": end_moment} if item["movement_id"] == "M14" else item for item in segments]
    before = _results(performance.evaluate(catalogue))
    performance.timeline = {**timeline, "segments": marked}
    try:
        results = _results(performance.evaluate(catalogue))
    finally:
        performance.timeline = timeline
    changed = {key: item for key, item in results.items() if item != before[key]}
    assert changed and {movement for movement, _rule in changed} == {"M14"}
    assert {(item["state"], item["reason"]) for item in changed.values()} == {("not_measurable", f"end_moment_{end_moment}")}
    assert said in REASON_LABELS[f"end_moment_{end_moment}"]
    # The kick is read at its own moment and keeps its measurement.
    assert results["M14", "AC-02"] == before["M14", "AC-02"] and results["M14", "AC-02"]["state"] == "measured_only"


def test_without_the_first_movement_there_is_no_ready_stance(performance: Performance, catalogue: dict) -> None:
    spec, timeline = performance.spec, performance.timeline
    names = [item["movement_id"] for item in spec["movements"]]
    late = {**timeline, "segments": timeline["segments"][6:], "coverage": {
        "recording_scope": "partial_sequence", "observed_movement_ids": names[6:], "missing_movement_ids": names[:6],
        "not_found_movement_ids": names[:6], "source_end_reason": "The recording starts at M07."}}
    shape = performance.points.shape[:2]
    pose = {"keypoints_3d_world": performance.points, "reliability_valid_mask": np.ones(shape, dtype=bool),
            "used_cameras": np.full(shape, 2), "reprojection_error": np.ones(shape)}
    envelope = derive_athlete_local_direction_reference(pose, spec, late, load_direction_reference_config(PROFILE_PATH))
    assert envelope["reference"] is None  # forward is read from M01's ready stance only
    report = evaluate_technique_rules(pose, spec, late, catalogue, direction_reference=None)
    ready = next(section for section in report["sections"] if section["movement_id"] == "READY")
    assert ready["present"] is False and _candidates(report) == set()

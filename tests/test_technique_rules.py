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

from src.poomsae_scoring import (
    ScoringContractError,
    derive_athlete_local_direction_reference,
    load_poomsae_spec,
    load_technical_accuracy_profile,
)
from src.poomsae_scoring.automatic_segmentation import build_segmentation_timeline, detect_automatic_segments
from src.poomsae_scoring.error_video import _index_events, _reading_pause_anchors
from src.poomsae_scoring.review_report import build_review_html
from src.poomsae_scoring.rule_events import REASON_LABELS, STATE_LABELS, build_rule_events
from src.poomsae_scoring.synthetic_performance import Scenario, generate_performance
from src.poomsae_scoring.technique_rule_measures import RULE_MEASURES
from src.poomsae_scoring.technique_rules import (
    check_catalogue_matches_spec,
    classify_interval,
    evaluate_technique_rules,
    group_candidates,
    load_technique_rules,
    validate_technique_rules,
)

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE_PATH = ROOT / "config" / "scoring" / "technique_rules" / "taegeuk_1_technique_rules_v1.yaml"
SPEC_PATH = ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml"
PROFILE_PATH = ROOT / "config" / "scoring" / "engineering" / "taegeuk_1_wholebody_diagnostics_v3.yaml"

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
    assert len(rules) == 93
    assert catalogue["policy"] == {
        "score_effect": None, "deductions_enabled": False, "candidate_meaning": "review_candidate_not_deduction",
    }
    used = {rule["check"]["measure"] for rule in rules} - {None, "total_duration_sec"}
    assert used == set(RULE_MEASURES), "every measure must serve a rule and every rule a measure"
    for rule in rules:
        if rule["measurable"] == "no":
            assert rule["check"]["mode"] == "none", rule["id"]
        if rule["check"]["mode"] in {"limit", "detection"}:
            assert catalogue["bases"][rule["basis"]]["decidable"], rule["id"]
            assert all(catalogue["decisions"][item]["status"] != "open" for item in rule["decisions"]), rule["id"]
    # Numbers that decide must be numbers printed in a source (K-03, K-08, K-09, WT 16-3.1).
    assert {rule["id"]: rule["check"]["limits"] for rule in rules if rule["check"]["mode"] == "limit"} == {
        "G-05": [3.0], "G-09": [90.0], "AS-03": [30.0], "AG-01": [4.0, 4.5], "AG-03": [30.0], "MA-05": [90.0, 120.0],
    }


def _decide(rule: dict, measure: str, unit: str) -> None:
    rule["check"].update(mode="limit", measure=measure, operator="max", limits=[1.0], unit=unit, reason=None)


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda p: _decide(_rule(p, "JR-12"), "torso_opening_deg", "deg"), "advisory"),
    (lambda p: (_decide(_rule(p, "AG-10"), "torso_opening_deg", "deg"),
                p["bases"]["correct_form_2014"].update(decidable=True)), "open expert decisions"),
    (lambda p: _rule(p, "AS-03")["check"].update(measure="invented_deg"), "unknown measure"),
    (lambda p: _rule(p, "AS-03")["check"].update(unit="cm"), "does not match"),
    (lambda p: _rule(p, "AS-03")["check"].update(unit="foot_length"), "does not match"),
    (lambda p: _rule(p, "AS-03")["check"].update(uncertainty=0.0), "above zero"),
    (lambda p: _rule(p, "AS-03")["check"].update(limits=[20.0, 30.0]), "do not match"),
    (lambda p: _rule(p, "AS-04")["check"].update(operator="min", limits=[170.0]), "cannot carry a limit"),
    (lambda p: _rule(p, "MA-05")["check"].update(limits=[120.0, 90.0]), "inverted"),
    (lambda p: _rule(p, "AS-07")["check"].update(reason="because"), "known reason"),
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

    groups = group_candidates([
        row("M06", "G-03", "foot_placement"), row("M06", "SQ-03", "foot_placement"),
        row("M06", "MA-05", "ma_05"), row("M12", "SQ-03", "foot_placement"),
        row("M12", "G-03", "foot_placement", "boundary"),
    ])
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
            pose, self.spec, self.timeline, load_technical_accuracy_profile(PROFILE_PATH)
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
    assert report["candidate_groups"] == []
    assert report["score"] is None and report["deductions"] == []
    assert all(item["score_effect"] is None and item["deduction_points"] is None for item in results.values())
    assert report["summary"]["rule_count"] == 93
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


def test_a_bent_inner_block_elbow_is_one_candidate(performance: Performance, catalogue: dict) -> None:
    points = performance.points.copy()
    performance.bend_elbow(points, "M07", 7, 5, 9, 70.0)
    assert _candidates(performance.evaluate(catalogue, points)) == {("M07", "MA-05")}


def test_an_open_rear_foot_and_a_lifted_heel_are_found(performance: Performance, catalogue: dict) -> None:
    points = performance.points.copy()
    # M05: left foot in front; turn the right (rear) foot outward and lift its heel.
    window = performance.frames("M05")
    heel = points[window, 22].copy()
    angle = np.radians(-65.0)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for toe in (20, 21):
        points[window, toe, :2] = heel[:, :2] + (points[window, toe, :2] - heel[:, :2]) @ rotation.T
    points[window, 22, 2] += 0.08
    assert _candidates(performance.evaluate(catalogue, points)) == {("M05", "AG-03"), ("M05", "AG-04")}


def test_an_inward_rear_foot_is_not_an_open_rear_foot(performance: Performance, catalogue: dict) -> None:
    points = performance.points.copy()
    window = performance.frames("M05")
    angle = np.radians(50.0)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for toe in (20, 21):
        points[window, toe, :2] = points[window, 22, :2] + (points[window, toe, :2] - points[window, 22, :2]) @ rotation.T
    result = _results(performance.evaluate(catalogue, points))["M05", "AG-03"]
    assert result["value"] < -20.0 and result["state"] == "conforms"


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

    assert len(events["events"]) == len(report["candidate_groups"])
    event = next(item for item in events["events"] if item["movement_id"] == "M12")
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
    assert _reading_pause_anchors(events["events"])[window["anchor_frame"]] == "review_only"
    with pytest.raises(ValueError, match="another movement timeline"):
        build_rule_events(report, {**timeline, "timeline_id": "other"})

    clean = build_rule_events(performance.evaluate(catalogue), timeline)
    assert clean["events"] == []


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
        page(technical_accuracy_diagnostics_report={
            "status": "technical_accuracy_diagnostics_only", "movement_timeline_id": timeline["timeline_id"],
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
    assert results["M07", "MA-05"]["state"] == "conforms"  # a joint angle needs no direction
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
    assert results["M07", "MA-05"]["state"] == "conforms"
    assert _candidates(report) == set()

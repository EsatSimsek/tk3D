from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from timeline_review_support import reviewed_timeline

from src.data_structures import (
    COCO_BODY_JOINTS,
    COCO_FACE_INDICES,
    COCO_FOOT_JOINTS,
    COCO_LEFT_HAND_OFFSET,
    COCO_WHOLEBODY_KEYPOINTS,
)
from src.poomsae_scoring import ScoringContractError, load_movement_timeline, load_poomsae_spec
from src.poomsae_scoring.technical_accuracy import (
    build_technical_accuracy_diagnostics,
    derive_athlete_local_direction_reference,
    evaluate_temporary_threshold,
    load_technical_accuracy_profile,
    resolve_movement_accuracy_contracts,
    validate_athlete_local_direction_reference,
    validate_technical_accuracy_profile,
)
from src.poomsae_scoring.technical_accuracy_metrics import (
    METRIC_REGISTRY,
    _side_displacement_match,
    measure_observable_accuracy_metrics,
    resolve_metric_landmarks,
)


ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "config" / "scoring" / "engineering" / "taegeuk_1_wholebody_diagnostics_v3.yaml"
SPEC_PATH = ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml"
TIMELINE_PATH = ROOT / "config" / "scoring" / "timelines" / "poomsae1_zed2i_rgbd_rerun_20260802_draft.yaml"


def test_v3_profile_has_strict_complete_score_neutral_rule_inventory() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    rules = profile["resolved_rules"]
    catalog = [metric_id for metric_ids in profile["metric_catalog"].values() for metric_id in metric_ids]
    active = set(profile["active_rules"])
    direction = set(profile["direction_bound_rules"])
    not_observable = set(profile["not_observable_rules"])

    # Counts come from the profile and the registry, never from literals.
    assert len(rules) == len(catalog) == len(set(catalog)) == len(METRIC_REGISTRY)
    assert {rule["metric_id"] for rule in rules} == set(METRIC_REGISTRY)
    by_status = {
        "active_diagnostic": active,
        "blocked_missing_reference": direction,
        "not_observable_with_current_pipeline": not_observable,
        "measurement_only": set(profile["measurement_only_reasons"]),
    }
    for status, expected in by_status.items():
        assert {rule["metric_id"] for rule in rules if rule["status"] == status} == expected, status
    assert sum(len(ids) for ids in by_status.values()) == len(rules)

    def screens(rule: dict) -> bool:
        return rule["threshold"] is not None or rule["expected_boolean"] is not None or bool(rule["contextual_thresholds"])

    implemented = {metric_id for metric_id, spec in METRIC_REGISTRY.items() if spec.implemented}
    # The active rules are exactly the rules that have an implemented evaluator and a
    # screening target, minus the ones explicitly demoted (with a written reason) or
    # waiting for a direction binding.
    screenable = {rule["metric_id"] for rule in rules if rule["metric_id"] in implemented and screens(rule)}
    assert active == screenable - direction - set(profile["measurement_only_reasons"])
    assert active <= implemented and all(screens(rule) for rule in rules if rule["metric_id"] in active)
    for rule in rules:
        assert rule["metric_id"] != rule["criterion_id"]
        assert rule["score_effect"] is None
        assert rule["deduction_points"] is None
        assert rule["deduction_enabled"] is False
        assert rule["numeric_score_enabled"] is False
        assert rule["evidence_quality_requirements"]
        assert rule["failure_behavior"] == "emit_state_and_reason_without_candidate"
        spec = METRIC_REGISTRY[rule["metric_id"]]
        assert rule["unit"] == spec.unit and rule["value_kind"] == spec.kind
        assert rule["required_landmarks"] == resolve_metric_landmarks(spec)
        if rule["status"] == "not_observable_with_current_pipeline":
            assert rule["measurement_evaluator_status"] == "not_applicable_pipeline_limit"
            assert rule["measurement_evaluator_id"] is None
        elif spec.implemented:
            assert rule["measurement_evaluator_status"] == "implemented"
            assert rule["measurement_evaluator_id"]
        else:
            assert rule["measurement_evaluator_status"] == "not_implemented"
            assert rule["measurement_evaluator_id"] is None
            assert rule["status"] == "measurement_only"

    measurement_only = {
        rule["metric_id"]: rule for rule in rules if rule["status"] == "measurement_only"
    }
    assert set(measurement_only) == set(profile["measurement_only_reasons"])
    assert all(rule["screening_exclusion_reason"].strip() for rule in measurement_only.values())
    assert not {
        "valid_sample_ratio",
        "median_confidence",
        "median_camera_support",
        "median_reprojection_error_px",
    } & active


def test_side_displacement_match_is_polarity_correct_and_fail_closed_on_ties() -> None:
    # The noise floor is exercised separately; here it is zero so only polarity is tested.
    assert _side_displacement_match("left", "left", 0.4, 0.1, noise_floor=0.0) is True
    assert _side_displacement_match("left", "left", 0.1, 0.4, noise_floor=0.0) is False
    assert _side_displacement_match("left", "left", 0.1, 0.4, support=True, noise_floor=0.0) is True
    assert _side_displacement_match("left", "left", 0.4, 0.1, support=True, noise_floor=0.0) is False
    assert _side_displacement_match("left", "left", 0.2, 0.2, noise_floor=0.0) is None
    assert _side_displacement_match(None, None, 0.2, 0.1, noise_floor=0.0) is None


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda profile: profile.update({"unknown": 1}), "keys must be exactly"),
        (lambda profile: profile["thresholds"]["torso_lean_p95_deg"].update({"unit": "pixels"}), "invalid threshold unit"),
        (lambda profile: profile["thresholds"]["torso_lean_p95_deg"].update({"value": -1}), "non-negative"),
        (lambda profile: profile["metric_catalog"]["head_orientation"].append("head_target_yaw_error_deg"), "duplicate rule"),
        (lambda profile: profile["active_rules"].pop(), "must have an explicit reason"),
        (
            lambda profile: (
                profile["active_rules"].append("kick_direction_error_deg"),
                profile["measurement_only_reasons"].pop("kick_direction_error_deg"),
            ),
            "no implemented evaluator",
        ),
    ],
)
def test_v3_profile_rejects_invalid_configuration(mutator, match: str) -> None:
    raw = _raw_profile()
    mutator(raw)
    with pytest.raises(ScoringContractError, match=match):
        validate_technical_accuracy_profile(raw)


@pytest.mark.parametrize("expected", [True, False])
@pytest.mark.parametrize("value", [True, False, None, 0, 1, "true", float("nan"), float("inf")])
def test_boolean_truth_table_preserves_unknown_and_rejects_numeric_coercion(expected, value) -> None:
    actual = evaluate_temporary_threshold(value, None, expected_boolean=expected)
    target = "unmeasurable" if type(value) is not bool else "within_screening_range" if value == expected else "out_of_range"
    assert actual == target


@pytest.mark.parametrize("mutation", ["missing", "numeric", "threshold_overlap"])
def test_boolean_profile_requires_explicit_typed_expectations(mutation) -> None:
    raw = _raw_profile()
    if mutation == "missing":
        raw["boolean_expectations"].pop("head_wrong_direction_stable_state")
    elif mutation == "numeric":
        raw["boolean_expectations"]["head_wrong_direction_stable_state"] = 0
    else:
        raw["thresholds"]["head_wrong_direction_stable_state"] = raw["thresholds"]["head_target_yaw_error_deg"]
    with pytest.raises(ScoringContractError, match="boolean"):
        validate_technical_accuracy_profile(raw)


def test_every_active_threshold_has_pass_boundary_fail_and_fail_closed_behavior() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    rules = {rule["metric_id"]: rule for rule in profile["resolved_rules"]}
    active = set(profile["active_rules"])
    boolean_rules = active & set(profile["boolean_expectations"])
    assert boolean_rules == {metric_id for metric_id in active if METRIC_REGISTRY[metric_id].kind == "boolean"}

    for metric_id in active & set(profile["thresholds"]):
        threshold = rules[metric_id]["threshold"]
        operator = threshold["operator"]
        value = threshold["value"]
        uncertainty = threshold["uncertainty_band"]
        if operator == "range":
            passing = (value[0] + value[1]) / 2.0
            boundary = value[1]
            failing = value[1] + uncertainty + 1.0
        elif operator == "min":
            passing = value + uncertainty + 1.0
            boundary = value
            failing = value - uncertainty - 1.0
        else:
            passing = max(0.0, value - uncertainty - 1e-3)
            boundary = value
            failing = value + uncertainty + 1.0
        assert evaluate_temporary_threshold(passing, threshold) == "within_screening_range"
        assert evaluate_temporary_threshold(boundary, threshold) == "boundary_uncertain"
        assert evaluate_temporary_threshold(failing, threshold) == "out_of_range"
        assert evaluate_temporary_threshold(None, threshold) == "unmeasurable"
        assert evaluate_temporary_threshold(float("nan"), threshold) == "unmeasurable"
        assert evaluate_temporary_threshold(float("inf"), threshold) == "unmeasurable"
        assert evaluate_temporary_threshold(float("-inf"), threshold) == "unmeasurable"
        assert evaluate_temporary_threshold("5", threshold) == "unmeasurable"
        assert evaluate_temporary_threshold(True, threshold) == "unmeasurable"
    for metric_id in boolean_rules:
        expected = profile["boolean_expectations"][metric_id]
        assert evaluate_temporary_threshold(expected, None, expected_boolean=expected) == "within_screening_range", metric_id
        assert evaluate_temporary_threshold(not expected, None, expected_boolean=expected) == "out_of_range", metric_id
        assert evaluate_temporary_threshold(None, None) == "unmeasurable", metric_id
        assert evaluate_temporary_threshold("true", None) == "unmeasurable", metric_id


def test_athlete_local_direction_reference_is_session_bound_orthogonal_and_fail_closed() -> None:
    reference = {
        "schema_version": 1,
        "session_id": "session-a",
        "reference_pose_sha256": "a" * 64,
        "gravity_up_vector": [0.0, 0.0, 1.0],
        "initial_forward_vector": [0.0, 2.0, 0.1],
        "basis_source": "manually_declared_session_bound",
        "provenance": "manual diagnostic declaration; not production calibration",
        "quality_status": "validated_diagnostic_reference",
    }
    validated = validate_athlete_local_direction_reference(
        reference,
        expected_session_id="session-a",
        expected_pose_sha256="a" * 64,
    )
    assert validated is not None
    assert np.dot(validated["initial_forward_vector"], validated["gravity_up_vector"]) == pytest.approx(0.0)
    assert validated["production_calibration_claim"] is False
    assert validate_athlete_local_direction_reference(None) is None

    invalid = deepcopy(reference)
    invalid["initial_forward_vector"] = [0.0, 0.0, 2.0]
    with pytest.raises(ScoringContractError, match="degenerate after horizontal projection"):
        validate_athlete_local_direction_reference(invalid)


def test_all_m01_m18_contracts_resolve_without_inventing_spec_techniques() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    contracts = resolve_movement_accuracy_contracts(spec, profile)

    assert [item["movement_id"] for item in contracts] == [movement["movement_id"] for movement in spec["movements"]]
    assert all(item["contract_resolution_status"] == "resolved" for item in contracts)
    assert contracts[13]["technique_types"] == ["ap_chagi", "momtong_jireugi"]
    assert contracts[15]["technique_types"] == ["ap_chagi", "momtong_jireugi"]
    assert contracts[17]["technique_types"] == ["momtong_jireugi", "kihap"]


def test_real_scope_shape_report_keeps_m07_m18_blocked_and_every_candidate_score_neutral() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    pose = _synthetic_pose(timeline["frame_count"])
    wholebody = _synthetic_wholebody(timeline)

    report = build_technical_accuracy_diagnostics(pose, spec, timeline, profile, wholebody)

    assert report["total_score"] is None
    assert report["presentation_score"] is None
    assert report["deductions"] == []
    contracts = resolve_movement_accuracy_contracts(spec, profile)
    observed_ids = [segment["movement_id"] for segment in timeline["segments"]]
    assert report["summary"]["movement_contract_count"] == len(spec["movements"])
    assert report["summary"]["observed_movement_count"] == len(observed_ids)
    assert report["summary"]["configuration_only_movement_count"] == len(spec["movements"]) - len(observed_ids)
    assert report["summary"]["landmark_inventory_count"] == COCO_WHOLEBODY_KEYPOINTS
    inventory = report["landmark_inventory"]
    assert [row["landmark_index"] for row in inventory] == list(range(COCO_WHOLEBODY_KEYPOINTS))
    # A landmark is declared exactly when some rule's evaluator reads it in some movement.
    read_by = {
        rule["metric_id"]: {
            index
            for contract in contracts
            if _applies(rule["metric_id"], contract)
            for index in resolve_metric_landmarks(rule["metric_id"], contract)
        }
        for rule in report["rule_inventory"]
    }
    declared_any = set().union(*read_by.values())
    declared_active = set().union(*(read_by[metric_id] for metric_id in profile["active_rules"]))
    assert {row["landmark_index"] for row in inventory if row["declared_rule_count"] > 0} == declared_any
    assert report["summary"]["landmarks_declared_by_any_rule_count"] == len(declared_any)
    assert report["summary"]["landmarks_declared_by_active_rule_count"] == len(declared_active)
    assert all(
        row["usage_status"] == "not_declared_by_any_rule" and row["blocking_or_scope_reason"]
        for row in inventory
        if row["declared_rule_count"] == 0
    )
    assert all(
        inventory[index]["active_diagnostic_rule_count"] > 0
        for index in COCO_FOOT_JOINTS.values()
    )
    active_hand_local = {0, 5, 9, 13, 17}
    assert all(
        (inventory[index]["active_diagnostic_rule_count"] > 0)
        == ((index - offset) in active_hand_local)
        for offset in (COCO_LEFT_HAND_OFFSET, COCO_LEFT_HAND_OFFSET + 21)
        for index in range(offset, offset + 21)
    )
    assert any(
        inventory[index]["active_diagnostic_rule_count"] > 0 for index in COCO_FACE_INDICES
    )
    not_observable = set(profile["not_observable_rules"])
    assert report["summary"]["implemented_measurement_evaluator_rule_count"] == sum(
        spec.implemented and metric_id not in not_observable for metric_id, spec in METRIC_REGISTRY.items()
    )
    assert report["summary"]["evaluator_not_implemented_rule_count"] == sum(
        not spec.implemented and metric_id not in not_observable for metric_id, spec in METRIC_REGISTRY.items()
    )
    observed_by_id = {movement["movement_id"]: movement for movement in report["movements"]}
    m01_rules = {rule["metric_id"]: rule for rule in observed_by_id["M01"]["rules"]}
    m02_rules = {rule["metric_id"]: rule for rule in observed_by_id["M02"]["rules"]}
    m05_rules = {rule["metric_id"]: rule for rule in observed_by_id["M05"]["rules"]}
    assert m01_rules["stance_length_leg_ratio"]["threshold_context"] == "ap_seogi"
    assert m01_rules["stance_length_leg_ratio"]["threshold"]["value"] == [0.2, 0.6]
    assert m05_rules["stance_length_leg_ratio"]["threshold_context"] == "ap_gubi"
    assert m05_rules["stance_length_leg_ratio"]["threshold"]["value"] == [0.45, 0.95]
    assert m01_rules["elbow_flexion_deg"]["threshold_context"] == "arae_makki"
    assert m01_rules["elbow_flexion_deg"]["threshold"]["value"] == [150, 180]
    assert m02_rules["elbow_flexion_deg"]["threshold_context"] == "momtong_jireugi"
    assert m02_rules["elbow_flexion_deg"]["threshold"]["value"] == [155, 180]
    assert not any(
        row["blocking_reason"] == "evaluator_not_implemented"
        for row in report["coverage_matrix"]
        if row["applies"] and row["movement_id"] in set(observed_ids)
    )
    assert all(
        movement["present_in_current_timeline"] == (movement["movement_id"] in observed_ids)
        for movement in report["movements"]
    )
    assert all(
        row["blocking_reason"] == "movement_not_present_in_timeline"
        for row in report["coverage_matrix"]
        if row["movement_id"] not in observed_ids and row["applies"]
    )
    for candidate in report["candidate_events"]:
        assert candidate["decision_status"] == "review_candidate_not_deduction"
        assert candidate["score_effect"] is None
        assert candidate["deduction_points"] is None
    serialized = json.dumps(report, allow_nan=False)
    assert "NaN" not in serialized and "Infinity" not in serialized


def test_technical_accuracy_rejects_body17_only_input() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    pose = _synthetic_pose(timeline["frame_count"])
    pose["keypoints_3d_world"] = np.zeros((timeline["frame_count"], 17, 3)).tolist()

    with pytest.raises(ScoringContractError, match="exactly 133|shape"):
        build_technical_accuracy_diagnostics(pose, spec, timeline, profile, _synthetic_wholebody(timeline))


def test_direction_bound_rules_evaluate_only_with_valid_session_local_basis() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    pose = _synthetic_pose(timeline["frame_count"])
    binding = timeline["source_binding"]
    reference = {
        "schema_version": 1,
        "session_id": binding["session_id"],
        "reference_pose_sha256": binding["pose_file_sha256"],
        "gravity_up_vector": [0.0, 0.0, 1.0],
        "initial_forward_vector": [0.0, 1.0, 0.0],
        "basis_source": "manually_declared_session_bound",
        "provenance": "synthetic test binding; not production calibration",
        "quality_status": "validated_diagnostic_reference",
    }

    report = build_technical_accuracy_diagnostics(
        pose,
        spec,
        timeline,
        profile,
        _synthetic_wholebody(timeline),
        direction_reference=reference,
    )

    direction_ids = set(profile["direction_bound_rules"])
    observed = [
        row
        for row in report["coverage_matrix"]
        if row["movement_id"] == "M01" and row["metric_id"] in direction_ids
    ]
    assert observed
    assert not any(row["blocking_reason"] == "missing_athlete_local_direction_binding" for row in observed)
    assert any(row["measured"] and row["evaluated"] for row in observed)
    assert report["summary"]["score_effect_count"] == 0
    assert report["total_score"] is None

    foreign = deepcopy(reference)
    foreign["session_id"] = "another-session"
    with pytest.raises(ScoringContractError, match="session binding mismatch"):
        build_technical_accuracy_diagnostics(
            pose,
            spec,
            timeline,
            profile,
            _synthetic_wholebody(timeline),
            direction_reference=foreign,
        )


def test_direction_reference_is_derived_from_ready_stance_and_stays_session_bound() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    pose = _synthetic_pose(timeline["frame_count"])
    binding = timeline["source_binding"]

    envelope = derive_athlete_local_direction_reference(pose, spec, timeline, profile)

    assert envelope["status"] == "derived"
    assert envelope["reason"] is None
    assert envelope["production_calibration_claim"] is False
    assert envelope["anchor"]["movement_id"] == "M01"
    assert envelope["anchor"]["phase"] == "preparation"
    reference = envelope["reference"]
    assert reference["basis_source"] == "derived_session_bound"
    assert reference["quality_status"] == "validated_diagnostic_reference"
    assert reference["session_id"] == binding["session_id"]
    assert reference["reference_pose_sha256"] == binding["pose_file_sha256"]
    # The synthetic athlete faces +y; the derived basis must stay horizontal and unit.
    forward = np.asarray(reference["initial_forward_vector"], dtype=float)
    assert forward == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    assert np.linalg.norm(forward) == pytest.approx(1.0)
    assert np.dot(forward, reference["gravity_up_vector"]) == pytest.approx(0.0)

    report = build_technical_accuracy_diagnostics(
        pose,
        spec,
        timeline,
        profile,
        _synthetic_wholebody(timeline),
        direction_reference=reference,
    )
    assert report["direction_reference_status"] == "validated_session_bound_diagnostic"
    assert report["total_score"] is None


def test_direction_reference_fails_closed_without_measurable_ready_stance() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)

    missing_anchor = derive_athlete_local_direction_reference(
        _synthetic_pose(timeline["frame_count"]), spec, timeline, profile, anchor_phase="kick_apex"
    )
    assert missing_anchor["status"] == "not_derived"
    assert missing_anchor["reason"] == "movement_contract_incomplete"
    assert missing_anchor["reference"] is None

    blind = _synthetic_pose(timeline["frame_count"])
    points = np.asarray(blind["keypoints_3d_world"], dtype=float)
    points[:, [COCO_BODY_JOINTS["left_shoulder"], COCO_BODY_JOINTS["right_shoulder"]], :] = np.nan
    blind["keypoints_3d_world"] = points.tolist()

    # The pelvis and the planted feet still show the ready facing without the shoulders.
    two_cues = derive_athlete_local_direction_reference(blind, spec, timeline, profile)
    assert two_cues["status"] == "derived"
    assert set(two_cues["anchor"]["cue_offsets_deg"]) == {"pelvis", "feet"}

    # One remaining cue is not enough for the ready median, and the fallback needs shoulders.
    points[:, [COCO_BODY_JOINTS["left_hip"], COCO_BODY_JOINTS["right_hip"]], :] = np.nan
    blind["keypoints_3d_world"] = points.tolist()
    unmeasurable = derive_athlete_local_direction_reference(blind, spec, timeline, profile)
    assert unmeasurable["status"] == "not_derived"
    assert unmeasurable["reason"] == "insufficient_valid_samples"
    assert unmeasurable["reference"] is None
    assert unmeasurable["reason"] in profile["skip_reason_codes"]


def test_direction_reference_ignores_a_torso_that_turns_before_the_first_movement() -> None:
    """Real recording: the torso had drifted from the planted feet by the M01 start frame."""
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    pose = _synthetic_pose(timeline["frame_count"])
    points = np.asarray(pose["keypoints_3d_world"], dtype=float)
    angle = np.radians(20.0)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    shoulders = [COCO_BODY_JOINTS["left_shoulder"], COCO_BODY_JOINTS["right_shoulder"]]
    points[:, shoulders, :2] = points[:, shoulders, :2] @ rotation.T
    pose["keypoints_3d_world"] = points.tolist()

    envelope = derive_athlete_local_direction_reference(pose, spec, timeline, profile)

    start = next(item for item in timeline["segments"] if item["movement_id"] == "M01")["start_frame"]
    assert envelope["measurement"] == "median_of_ready_torso_pelvis_and_foot_headings"
    assert envelope["anchor"]["window"][1] == start - 1
    assert envelope["reference"]["initial_forward_vector"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    assert envelope["anchor"]["cue_offsets_deg"]["torso"] == pytest.approx(20.0, abs=1e-6)


def test_punch_midline_is_measured_across_the_movement_not_across_an_opened_torso() -> None:
    """Real M02: the fist was 0.3 cm off the midline, but 29 cm off along the shoulder line."""
    from src.poomsae_scoring.technical_accuracy_metrics import _technique_target_error

    pose = _synthetic_pose(20)
    points = np.asarray(pose["keypoints_3d_world"], dtype=float)
    angle = np.radians(30.0)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    trunk = [COCO_BODY_JOINTS[name] for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
    points[:, trunk, :2] = points[:, trunk, :2] @ rotation.T
    points[:, 112:133] = [0.0, 0.6, 1.2]  # right fist straight ahead of the trunk centre
    pose["keypoints_3d_world"] = points.tolist()
    contract = {"active_hand_expected_height": "solar_plexus_proxy"}
    frames = np.arange(5, 15)
    arrays = _arrays(pose)

    along = _technique_target_error(arrays, frames, contract, "right", "lateral", target=np.asarray([0.0, 1.0, 0.0]))
    assert along == pytest.approx(0.0, abs=1e-6)
    assert _technique_target_error(arrays, frames, contract, "right", "lateral") is None
    assert _technique_target_error(arrays, frames, contract, "right", "height") is not None


def test_facing_is_decided_only_when_head_and_lead_foot_agree() -> None:
    from src.poomsae_scoring.technical_accuracy_metrics import FACING_SECTOR_HALF_WIDTH_DEG, _facing_within

    assert FACING_SECTOR_HALF_WIDTH_DEG == 45.0
    # Real M05: both cues are near the target while the foot-to-foot line is 36 degrees off.
    assert _facing_within(45.0, 14.6, 23.3) is True
    assert _facing_within(45.0, 95.0, 88.0) is False
    assert _facing_within(45.0, 20.0, 70.0) is None
    assert _facing_within(45.0, None, 10.0) is None


def test_detailed_hand_and_foot_quality_fail_closed_with_specific_evidence_reason() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    pose = _synthetic_pose(timeline["frame_count"])
    valid = np.asarray(pose["reliability_valid_mask"], dtype=bool)
    valid[:, 17:23] = False
    valid[:, 91:133] = False
    pose["reliability_valid_mask"] = valid.tolist()

    report = build_technical_accuracy_diagnostics(
        pose,
        spec,
        timeline,
        profile,
        _synthetic_wholebody(timeline),
    )
    rules = {rule["metric_id"]: rule for rule in report["movements"][0]["rules"]}
    for metric_id in (
        "active_hand_fixation_stability",
        "reaction_hand_fixation_stability",
        "foot_fixation_slip_body_ratio",
        "stance_fixation_dispersion_body_ratio",
    ):
        assert rules[metric_id]["state"] == "unmeasurable"
        assert rules[metric_id]["skip_or_block_reason"] == "insufficient_valid_landmark_evidence"
        assert rules[metric_id]["decision_status"] == "no_candidate"


def test_missing_numeric_technique_target_is_blocked_not_mislabeled_as_bad_evidence() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    report = build_technical_accuracy_diagnostics(
        _synthetic_pose(timeline["frame_count"]),
        spec,
        timeline,
        profile,
        _synthetic_wholebody(timeline),
    )
    rules = {rule["metric_id"]: rule for rule in report["movements"][0]["rules"]}
    for metric_id in ("elbow_target_angle_error_deg", "fist_target_depth_error_body_ratio"):
        assert rules[metric_id]["state"] == "blocked_missing_reference"
        assert rules[metric_id]["quality_status"] == "blocked"
        assert rules[metric_id]["skip_or_block_reason"].startswith("missing_numeric_")


def test_declared_kick_contract_has_geometry_evaluators_without_current_video_claim() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    contract = resolve_movement_accuracy_contracts(spec, profile)[13]
    pose = _synthetic_pose(30)
    arrays = {
        "points": np.asarray(pose["keypoints_3d_world"], dtype=float),
        "quality_mask": np.asarray(pose["reliability_valid_mask"], dtype=bool),
    }
    segment = {
        "start_frame": 0,
        "end_frame": 29,
        "anchors": {
            "preparation": 3,
            "kick_execution": 7,
            "kick_apex": 10,
            "rechamber": 14,
            "landing": 18,
            "punch_execution": 21,
            "fixation": 24,
        },
    }
    measurements = measure_observable_accuracy_metrics(
        arrays,
        contract,
        segment,
        profile,
        None,
        60.0,
    )
    expected = {
        "chamber_knee_height_body_ratio",
        "chamber_hip_flexion_deg",
        "chamber_knee_flexion_deg",
        "support_leg_stability",
        "kick_extension_deg",
        "kick_target_height_body_ratio",
        "kick_retraction_state",
        "kick_landing_stance_restoration",
        "kick_direction_error_deg",
    }
    assert expected <= set(measurements)
    assert contract["movement_id"] == "M14"
    assert contract["kicking_leg"] == "right"


def _applies(metric_id: str, contract: dict) -> bool:
    applicability = METRIC_REGISTRY[metric_id].applies_to
    if applicability == "kick":
        return "ap_chagi" in contract["technique_types"]
    if applicability == "expected_moving_foot":
        return contract["expected_moving_foot"] is not None
    return True


def _raw_profile() -> dict:
    import yaml

    return yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8"))


def _synthetic_pose(frame_count: int) -> dict:
    points = np.zeros((frame_count, 133, 3), dtype=float)
    body = COCO_BODY_JOINTS
    base = {
        "nose": [0.0, 0.0, 1.75],
        "left_eye": [-0.03, 0.0, 1.78],
        "right_eye": [0.03, 0.0, 1.78],
        # Ears sit behind the nose, so nose - ear midpoint faces the athlete's forward (+y).
        "left_ear": [-0.075, -0.06, 1.76],
        "right_ear": [0.075, -0.06, 1.76],
        "left_shoulder": [-0.20, 0.0, 1.45],
        "right_shoulder": [0.20, 0.0, 1.45],
        "left_elbow": [-0.35, 0.0, 1.20],
        "right_elbow": [0.35, 0.0, 1.20],
        "left_wrist": [-0.45, 0.0, 1.05],
        "right_wrist": [0.45, 0.0, 1.05],
        "left_hip": [-0.14, 0.0, 0.95],
        "right_hip": [0.14, 0.0, 0.95],
        "left_knee": [-0.14, 0.05, 0.52],
        "right_knee": [0.14, -0.05, 0.52],
        "left_ankle": [-0.14, 0.15, 0.08],
        "right_ankle": [0.14, -0.15, 0.08],
    }
    for name, value in base.items():
        points[:, body[name], :] = value
    points[:, 17:23, :] = np.array([[-0.14, 0.28, 0.04], [-0.10, 0.28, 0.04], [-0.14, 0.10, 0.04], [0.14, -0.02, 0.04], [0.10, -0.02, 0.04], [0.14, -0.20, 0.04]])
    points[:, 23:91, :] = [0.0, 0.0, 1.75]
    points[:, 23 + 8, :] = [0.0, 0.0, 1.68]
    # iBUG-68 face points are labelled from the viewer: local 17-21 / 36-41 are the
    # athlete's RIGHT brow / eye (+x here, like body right_eye), 22-26 / 42-47 the LEFT.
    points[:, 23 + 17 : 23 + 22, :] = [0.03, 0.0, 1.82]
    points[:, 23 + 22 : 23 + 27, :] = [-0.03, 0.0, 1.82]
    points[:, 23 + 27 : 23 + 36, :] = [0.0, 0.03, 1.76]
    points[:, 23 + 36 : 23 + 42, :] = [0.03, 0.0, 1.78]
    points[:, 23 + 42 : 23 + 48, :] = [-0.03, 0.0, 1.78]
    for offset, sign in ((91, -1.0), (112, 1.0)):
        wrist = np.array([0.45 * sign, 0.0, 1.05])
        points[:, offset, :] = wrist
        for local_index in range(1, 21):
            finger = min(4, (local_index - 1) // 4)
            depth = 0.065 + 0.025 * (1 + (local_index - 1) % 4)  # knuckles 9 cm from the wrist
            points[:, offset + local_index, :] = wrist + [0.008 * (finger - 2), depth, 0.0]
    shape = (frame_count, 133)
    return {
        "keypoints_3d_world": points.tolist(),
        "reliability_valid_mask": np.ones(shape, dtype=bool).tolist(),
        "used_cameras": np.full(shape, 2, dtype=int).tolist(),
        "reprojection_error": np.full(shape, 2.0).tolist(),
    }


def _synthetic_wholebody(timeline: dict) -> dict:
    metrics = {
        "head_torso_yaw_mismatch_deg": (5.0, "deg"),
        "shoulder_hip_twist_deg": (5.0, "deg"),
        "torso_lean_p95_deg": (5.0, "deg"),
        "wrist_forearm_alignment_deg": (5.0, "deg"),
        "hand_foot_settle_difference_sec": (0.05, "sec"),
        "fixation_wrist_jitter_ratio": (0.01, "body_scale"),
        "executing_wrist_height_torso_ratio": (0.5, "torso_height"),
        "executing_elbow_deg": (165.0, "deg"),
        "reaction_hand_hip_distance_ratio": (0.1, "body_scale"),
        "stance_span_ratio": (0.5, "body_scale"),
        "front_knee_deg": (165.0, "deg"),
    }
    return {
        "status": "wholebody_diagnostics_only",
        "movement_timeline_id": timeline["timeline_id"],
        "movements": [
            {
                "movement_id": segment["movement_id"],
                "metrics": [
                    {"metric_id": metric_id, "value": value, "unit": unit, "measurement_evidence": {"scope": "synthetic"}}
                    for metric_id, (value, unit) in metrics.items()
                ],
            }
            for segment in timeline["segments"]
        ],
    }


JUDGE_SIGNATURE = {
    "origin": "judge_supplied_validated_threshold",
    "judge_name": "Test Referee",
    "judge_credential": "WT international poomsae referee, 1st class",
    "decision_date": "2026-09-04",
    "approval_reference": "TK3D-JUDGE-REVIEW-2026-09-04-torso-lean",
    "score_effect": "deduction_candidate",
    "deduction_points": 0.1,
}
JUDGE_METRIC = "torso_lean_p95_deg"


def _judge_signed_profile(
    *,
    metric_id: str = JUDGE_METRIC,
    value: float | None = None,
    declare: bool = True,
    sign: bool = True,
    **signature_overrides,
) -> dict:
    raw = _raw_profile()
    if sign:
        raw["thresholds"][metric_id]["judge_source"] = {**JUDGE_SIGNATURE, **signature_overrides}
    if value is not None:
        raw["thresholds"][metric_id]["value"] = value
    if declare:
        raw["judge_validated_rules"] = [metric_id]
    return raw


def test_unsigned_profile_cannot_produce_any_score_effect() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    report = build_technical_accuracy_diagnostics(
        _synthetic_pose(timeline["frame_count"]), spec, timeline, profile, _synthetic_wholebody(timeline)
    )

    assert profile["judge_validated_rules"] == []
    assert report["numeric_score_enabled"] is False
    assert report["deduction_enabled"] is False
    assert report["deductions"] == []
    assert report["scoring_status"] == "not_scored_diagnostic_candidates_only"
    assert report["summary"]["judge_validated_rule_count"] == 0
    assert report["summary"]["score_effect_count"] == 0
    assert all(rule["judge_source"] is None for rule in report["rule_inventory"])
    assert any("no applicable rule has both" in line.lower() for line in report["limitations"])


def test_judge_signature_cannot_bypass_unreviewed_timeline() -> None:
    profile = validate_technical_accuracy_profile(_judge_signed_profile(value=0.0))
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    pose = _synthetic_pose(timeline["frame_count"])
    wholebody = _synthetic_wholebody(timeline)
    blocked = build_technical_accuracy_diagnostics(pose, spec, timeline, profile, wholebody)
    reviewed = build_technical_accuracy_diagnostics(pose, spec, reviewed_timeline(timeline), profile, wholebody)
    assert blocked["deductions"] == []
    assert blocked["numeric_score_enabled"] is False
    assert blocked["deduction_enabled"] is False
    assert reviewed["deductions"]
    for before, after in zip(blocked["movements"], reviewed["movements"], strict=True):
        for raw, checked in zip(before["rules"], after["rules"], strict=True):
            assert raw.get("value") == checked.get("value")
            assert raw["score_effect"] is None
            assert raw["deduction_points"] is None
            assert raw["deduction_enabled"] is False
            assert raw["numeric_score_enabled"] is False


def test_judge_signed_threshold_scores_and_names_the_referee_that_authorised_it() -> None:
    profile = validate_technical_accuracy_profile(_judge_signed_profile(value=0.0))
    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    timeline = reviewed_timeline(timeline)
    report = build_technical_accuracy_diagnostics(
        _synthetic_pose(timeline["frame_count"]), spec, timeline, profile, _synthetic_wholebody(timeline)
    )

    assert report["numeric_score_enabled"] is True
    assert report["deduction_enabled"] is True
    assert report["scoring_status"] == "judge_validated_deduction_candidates_present"
    assert report["summary"]["judge_validated_rule_count"] == 1
    assert report["deductions"]
    assert report["summary"]["deduction_effect_count"] == len(report["deductions"])

    for deduction in report["deductions"]:
        assert deduction["metric_id"] == JUDGE_METRIC
        assert deduction["provenance"] == "judge_supplied_validated_threshold"
        assert deduction["judge_name"] == JUDGE_SIGNATURE["judge_name"]
        assert deduction["judge_credential"] == JUDGE_SIGNATURE["judge_credential"]
        assert deduction["decision_date"] == JUDGE_SIGNATURE["decision_date"]
        assert deduction["approval_reference"] == JUDGE_SIGNATURE["approval_reference"]
        assert deduction["deduction_points"] == JUDGE_SIGNATURE["deduction_points"]
        assert deduction["decision_status"] == "judge_validated_deduction"

    # One signed rule must not turn the rest of the profile into a scoring rule.
    for rule in report["rule_inventory"]:
        if rule["metric_id"] == JUDGE_METRIC:
            continue
        assert rule["judge_source"] is None
        assert rule["origin"] == "self_authored_temporary_accuracy_rule"
        assert rule["score_effect"] is None
        assert rule["numeric_score_enabled"] is False
    for candidate in report["candidate_events"]:
        if candidate["metric_id"] == JUDGE_METRIC:
            continue
        assert candidate["decision_status"] == "review_candidate_not_deduction"
        assert candidate["score_effect"] is None

    # The diagnostic layer still refuses to claim an official accuracy score.
    assert report["accuracy_score"] is None
    assert report["total_score"] is None
    assert report["official_accuracy_claim_allowed"] is False


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (lambda: _judge_signed_profile(declare=False), "signed_without_declaration"),
        (lambda: _judge_signed_profile(sign=False), "declared_without_signature"),
        (
            lambda: _judge_signed_profile(metric_id="foot_landing_position_error_body_ratio"),
            "must also be active diagnostics",
        ),
        (lambda: _judge_signed_profile(origin="self_authored_temporary_accuracy_rule"), "origin must be"),
        (lambda: _judge_signed_profile(judge_name="  "), "judge_name must be a non-empty string"),
        (lambda: _judge_signed_profile(approval_reference=""), "approval_reference must be a non-empty string"),
        (lambda: _judge_signed_profile(decision_date="04.09.2026"), "must be an ISO date"),
        (lambda: _judge_signed_profile(score_effect="full_deduction"), "score_effect must be one of"),
        (lambda: _judge_signed_profile(deduction_points=0), "deduction_points must be positive"),
    ],
)
def test_judge_signature_is_rejected_unless_complete_declared_and_active(factory, match: str) -> None:
    with pytest.raises(ScoringContractError, match=match):
        validate_technical_accuracy_profile(factory())


def test_judge_signature_cannot_carry_unknown_or_missing_fields() -> None:
    raw = _judge_signed_profile()
    raw["thresholds"][JUDGE_METRIC]["judge_source"]["signed_by_engineer"] = True
    with pytest.raises(ScoringContractError, match="keys must be exactly"):
        validate_technical_accuracy_profile(raw)

    raw = _judge_signed_profile()
    del raw["thresholds"][JUDGE_METRIC]["judge_source"]["judge_credential"]
    with pytest.raises(ScoringContractError, match="keys must be exactly"):
        validate_technical_accuracy_profile(raw)

    raw = _raw_profile()
    raw["thresholds"][JUDGE_METRIC]["reviewed"] = True
    with pytest.raises(ScoringContractError, match="has invalid keys"):
        validate_technical_accuracy_profile(raw)


def test_profile_level_score_lock_survives_a_judge_signature() -> None:
    """A referee signs one threshold, not the whole profile's no-score semantics."""
    for key, value in (
        ("numeric_score_enabled", True),
        ("deduction_enabled", True),
        ("provenance", "judge_supplied_validated_threshold"),
        ("score_effect", "deduction_candidate"),
    ):
        raw = _judge_signed_profile()
        raw["policy"][key] = value
        with pytest.raises(ScoringContractError, match="preserve exact no-score semantics"):
            validate_technical_accuracy_profile(raw)

    raw = _judge_signed_profile()
    raw["threshold_policy"]["origin"] = "judge_supplied_validated_threshold"
    with pytest.raises(ScoringContractError, match="self-authored and score-neutral"):
        validate_technical_accuracy_profile(raw)


def test_no_measurement_literal_repeats_a_value_the_profile_already_defines() -> None:
    """A limit lives in the profile or it lives nowhere.

    A copy in the code is invisible while nothing can change the profile. Once a
    referee-signed threshold can change one, the numeric rule moves and the boolean
    rule keeps answering from the stale copy, so one report carries two answers for
    one limit. This test fails when such a copy reappears.
    """
    import re

    profile = load_technical_accuracy_profile(PROFILE_PATH)
    defined: dict[float, str] = {}
    ambiguous_arithmetic_literals = {0.0, 0.5, 1.0}
    for metric_id, threshold in profile["thresholds"].items():
        value = threshold["value"]
        if isinstance(value, (int, float)):
            numeric = float(value)
            if numeric not in ambiguous_arithmetic_literals:
                defined.setdefault(numeric, metric_id)
        else:
            for bound in value:
                numeric = float(bound)
                if numeric not in ambiguous_arithmetic_literals:
                    defined.setdefault(numeric, metric_id)
    # Only the gate that acts as a measurement limit belongs here. The camera count
    # and the frame-jump gate are pipeline settings whose values (2.0, 0.5) are also
    # ordinary arithmetic, so including them would flag every midpoint in the module.
    # The expanded profile also contains 0.0 and 0.5 threshold bounds; those values
    # cannot be attributed to a rule by literal equality alone and are excluded above.
    defined.setdefault(
        float(profile["quality_gates"]["min_group_valid_ratio"]),
        "quality_gates.min_group_valid_ratio",
    )

    module = ROOT / "src" / "poomsae_scoring" / "technical_accuracy_metrics.py"
    offenders: list[str] = []
    for number, line in enumerate(module.read_text(encoding="utf-8").splitlines(), start=1):
        if line.lstrip().startswith("#"):
            continue
        for match in re.finditer(r"(?<![\w.])(\d+\.\d+)(?![\w.])", line):
            literal = float(match.group(1))
            if literal in defined:
                offenders.append(f"{module.name}:{number} repeats {literal} from {defined[literal]}")

    assert not offenders, (
        "measurement code must read these limits from the profile instead of repeating them: "
        + "; ".join(offenders)
    )


def test_every_profile_limit_used_by_the_measurement_layer_is_read_from_the_profile() -> None:
    from src.poomsae_scoring.technical_accuracy_metrics import _profile_limits

    profile = load_technical_accuracy_profile(PROFILE_PATH)
    limits = _profile_limits(profile)
    thresholds = profile["thresholds"]

    assert limits["head_settled_deg"] == thresholds["head_fixation_orientation_dispersion_p95_deg"]["value"]
    assert limits["torso_settled_deg"] == thresholds["torso_fixation_orientation_dispersion_p95_deg"]["value"]
    assert limits["pelvis_settled_deg"] == thresholds["pelvis_fixation_orientation_dispersion_p95_deg"]["value"]
    # Facing is decided by the spec geometry, not by the line between the feet.
    assert "stance_direction_deg" not in limits
    # arm_late_correction_body_ratio is a measurement-only duplicate of this rule.
    assert limits["late_correction_ratio"] == thresholds["late_post_fixation_correction"]["value"]
    assert limits["hand_still_ratio"] == thresholds["active_hand_fixation_stability"]["value"]
    assert limits["foot_still_ratio"] == thresholds["foot_fixation_slip_body_ratio"]["value"]
    assert limits["group_quality_ratio"] == profile["quality_gates"]["min_group_valid_ratio"]

    # A changed profile must move every limit with it; nothing may hold a stale copy.
    raw = _raw_profile()
    raw["thresholds"]["head_fixation_orientation_dispersion_p95_deg"]["value"] = 6.0
    moved = _profile_limits(validate_technical_accuracy_profile(raw))
    assert moved["head_settled_deg"] == 6.0


# --- Rule-correctness regressions (hold window, eye sides, shoulder angles,
# --- duplicate rules, units, displacement noise floor).

def _arrays(pose: dict) -> dict:
    return {
        "points": np.asarray(pose["keypoints_3d_world"], dtype=float),
        "quality_mask": np.asarray(pose["reliability_valid_mask"], dtype=bool),
    }


def _m01_contract(profile: dict) -> dict:
    return resolve_movement_accuracy_contracts(load_poomsae_spec(SPEC_PATH), profile)[0]


def test_post_fixation_metrics_use_the_profile_hold_window_not_the_whole_tail() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    hold = profile["quality_gates"]["post_fixation_hold_window_frames"]
    assert hold == 2 * profile["quality_gates"]["anchor_window_radius_frames"]
    contract = _m01_contract(profile)
    active = contract["active_arm"]
    frame_count, fixation = 80, 20
    pose = _synthetic_pose(frame_count)
    points = np.asarray(pose["keypoints_3d_world"], dtype=float)
    # Still during the hold window, then the athlete leaves the pose for the next
    # movement: hand, feet, knees and shoulders all travel during the tail.
    leave = np.arange(fixation + hold + 1, frame_count)
    travel = np.linspace(0.0, 0.6, len(leave))
    hand = slice(COCO_LEFT_HAND_OFFSET, COCO_LEFT_HAND_OFFSET + 21) if active == "left" else slice(112, 133)
    for index in (hand, slice(17, 23), slice(5, 17)):
        points[leave, index, 1] += travel[:, None]
    pose["keypoints_3d_world"] = points.tolist()
    segment = {"start_frame": 0, "end_frame": frame_count - 1,
               "anchors": {"preparation": 5, "execution": 15, "fixation": fixation}}
    result = measure_observable_accuracy_metrics(_arrays(pose), contract, segment, profile, None, 30.0)

    for metric_id in (
        "active_hand_fixation_stability", "foot_fixation_slip_body_ratio",
        "lower_body_fixation_dispersion", "late_post_fixation_correction",
        "torso_translation_after_fixation_body_ratio", "torso_post_fixation_drift_deg",
    ):
        assert result[metric_id]["value"] == pytest.approx(0.0, abs=1e-9), metric_id
        window = result[metric_id]["evidence"]["window"]
        assert window["name"] == "post_fixation_hold"
        assert (window["start_frame"], window["end_frame"]) == (fixation, fixation + hold)
        assert window["configured_length_frames"] == hold
    assert result["fixation_pose_stability"]["value"] is True
    # Leaving before the next movement is a different question and keeps its own,
    # explicitly named window up to the segment end.
    premature = result["premature_next_movement_transition"]
    assert premature["value"] is True
    assert premature["evidence"]["window"]["name"] == "post_fixation_tail_to_segment_end"
    assert premature["evidence"]["window"]["end_frame"] == frame_count - 1

    raw = _raw_profile()
    del raw["quality_gates"]["post_fixation_hold_window_frames"]
    with pytest.raises(ScoringContractError, match="quality_gates keys must be exactly"):
        validate_technical_accuracy_profile(raw)
    raw = _raw_profile()
    raw["quality_gates"]["post_fixation_hold_window_frames"] = 0
    with pytest.raises(ScoringContractError, match="post_fixation_hold_window_frames"):
        validate_technical_accuracy_profile(raw)


def _rotate_points(points: np.ndarray, indices, centre: np.ndarray, axis: np.ndarray, degrees: float) -> None:
    axis = axis / np.linalg.norm(axis)
    angle = np.deg2rad(degrees)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    rotation = np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)
    points[:, indices, :] = (points[:, indices, :] - centre) @ rotation.T + centre


def test_face_eye_clusters_are_named_by_the_athletes_own_side() -> None:
    from src.poomsae_scoring import technical_accuracy as accuracy
    from src.poomsae_scoring import technical_accuracy_metrics as metrics

    assert metrics.FACE_RIGHT_EYE_INDICES == tuple(range(23 + 36, 23 + 42))
    assert metrics.FACE_LEFT_EYE_INDICES == tuple(range(23 + 42, 23 + 48))
    pose = _synthetic_pose(12)
    arrays = _arrays(pose)
    points = arrays["points"]
    right_cluster = points[0, list(metrics.FACE_RIGHT_EYE_INDICES)].mean(axis=0)
    left_cluster = points[0, list(metrics.FACE_LEFT_EYE_INDICES)].mean(axis=0)
    # The fixture is anatomically consistent with body eyes 1 (left) and 2 (right).
    assert np.linalg.norm(right_cluster - points[0, COCO_BODY_JOINTS["right_eye"]]) < 1e-9
    assert np.linalg.norm(left_cluster - points[0, COCO_BODY_JOINTS["left_eye"]]) < 1e-9
    head_line = metrics._orientation_line(arrays, 0, "head")
    shoulder_line = metrics._orientation_line(arrays, 0, "shoulder")
    assert float(np.dot(head_line, shoulder_line)) == pytest.approx(1.0)
    assert float(np.dot(accuracy._orientation_vector(arrays, 0, "head"), shoulder_line)) == pytest.approx(1.0)

    head = [*metrics.FACE_RIGHT_EYE_INDICES, *metrics.FACE_LEFT_EYE_INDICES, *range(23 + 17, 23 + 36), 23 + 8]
    head_and_ears = [*head, *(COCO_BODY_JOINTS[name] for name in ("nose", "left_ear", "right_ear"))]
    head_centre = np.array([0.0, 0.0, 1.78])
    forward = np.array([0.0, 1.0, 0.0])
    # Head tilted 10 deg towards the athlete's left shoulder: the right eye rises.
    rolled = points.copy()
    _rotate_points(rolled, head, head_centre, forward, -10.0)
    assert accuracy._head_roll({"points": rolled}, 0) == pytest.approx(10.0, abs=1e-6)
    # Shoulders and head tilted together: no roll of the head relative to the shoulders.
    together = rolled.copy()
    _rotate_points(together, [COCO_BODY_JOINTS["left_shoulder"], COCO_BODY_JOINTS["right_shoulder"]],
                   np.array([0.0, 0.0, 1.45]), forward, -10.0)
    assert accuracy._line_roll({"points": together}, 0, "shoulder") == pytest.approx(10.0, abs=1e-6)
    assert accuracy._head_roll({"points": together}, 0) == pytest.approx(0.0, abs=1e-6)
    # Shoulders tilted, head level: the relative roll is the opposite of the shoulder roll.
    shoulders_only = points.copy()
    _rotate_points(shoulders_only, [COCO_BODY_JOINTS["left_shoulder"], COCO_BODY_JOINTS["right_shoulder"]],
                   np.array([0.0, 0.0, 1.45]), forward, -10.0)
    assert accuracy._head_roll({"points": shoulders_only}, 0) == pytest.approx(-10.0, abs=1e-6)

    # Head yawed 30 deg towards the athlete's right (+x): the head-forward vector turns
    # towards the right shoulder, and the unsigned yaw error is 30 deg either way.
    for yaw, sign in ((-30.0, 1.0), (30.0, -1.0)):
        turned = points.copy()
        _rotate_points(turned, head_and_ears, head_centre, np.array([0.0, 0.0, 1.0]), yaw)
        head_forward = metrics._head_forward({"points": turned}, 0)
        assert np.sign(head_forward[0]) == sign
        assert metrics._horizontal_angle(head_forward, forward) == pytest.approx(30.0, abs=1e-6)
        assert float(np.dot(metrics._torso_forward({"points": turned}, 0), forward)) == pytest.approx(1.0)

    # Regression (refined Poomsae run, M03): a head turned to the side or even facing
    # backwards must not flip the torso; its facing comes from the shoulder labels only.
    for yaw in (95.0, -95.0, 180.0):
        turned = points.copy()
        _rotate_points(turned, head_and_ears, head_centre, np.array([0.0, 0.0, 1.0]), yaw)
        assert float(np.dot(metrics._torso_forward({"points": turned}, 0), forward)) == pytest.approx(1.0)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("trunk", [(0.0, 0.0), (90.0, 25.0), (-140.0, -15.0)])
def test_shoulder_flexion_and_abduction_follow_the_anatomical_convention(side: str, trunk) -> None:
    from src.poomsae_scoring.technical_accuracy_metrics import _shoulder_angle

    yaw, lean = trunk
    body = COCO_BODY_JOINTS
    outward = -1.0 if side == "left" else 1.0
    shoulder = np.array([0.20 * outward, 0.0, 1.45])
    cases = {
        "hanging": (np.array([0.0, 0.0, -0.30]), 0.0, 0.0),
        "forward_90": (np.array([0.0, 0.30, 0.0]), 90.0, None),
        "sideways_90": (np.array([0.30 * outward, 0.0, 0.0]), None, 90.0),
        "forward_45": (np.array([0.0, 0.30, -0.30]), 45.0, 0.0),
        "across_body_45": (np.array([-0.30 * outward, 0.0, -0.30]), 0.0, -45.0),
    }
    for name, (humerus, flexion, abduction) in cases.items():
        pose = _synthetic_pose(1)
        points = np.asarray(pose["keypoints_3d_world"], dtype=float)
        points[:, body[f"{side}_elbow"]] = shoulder + humerus
        moved = [index for index in range(133)]
        # A rotated and leaning trunk must not change an anatomical joint angle.
        _rotate_points(points, moved, np.array([0.0, 0.0, 0.95]), np.array([1.0, 0.0, 0.0]), lean)
        _rotate_points(points, moved, np.array([0.0, 0.0, 0.95]), np.array([0.0, 0.0, 1.0]), yaw)
        arrays = {"points": points}
        for component, expected in (("flexion", flexion), ("abduction", abduction)):
            measured = _shoulder_angle(arrays, 0, side, component)
            if expected is None:
                assert measured is None, (name, component, measured)
            else:
                assert measured == pytest.approx(expected, abs=1e-6), (name, component)


DEMOTED_DUPLICATES = {
    "elbow_flare_body_ratio": "shoulder_elbow_wrist_plane_deviation_ratio",
    "stance_fixation_dispersion_body_ratio": "foot_fixation_slip_body_ratio",
    "post_landing_adjustment": "lower_body_fixation_dispersion",
    "knee_fixation_dispersion": "lower_body_fixation_dispersion",
    "active_arm_fixation_dispersion_body_ratio": "active_hand_fixation_stability",
    "reaction_arm_fixation_dispersion_body_ratio": "reaction_hand_fixation_stability",
    "arm_late_correction_body_ratio": "late_post_fixation_correction",
    "expected_support_or_pivot_foot_match": "moving_foot_side_match",
    "head_turn_direction_sign_match": "head_wrong_direction_stable_state",
}


def test_one_physical_quantity_has_one_screening_rule_and_one_implementation() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    rules = {rule["metric_id"]: rule for rule in profile["resolved_rules"]}
    screening = {"active_diagnostic", "blocked_missing_reference"}
    for duplicate, canonical in DEMOTED_DUPLICATES.items():
        assert rules[duplicate]["status"] == "measurement_only", duplicate
        assert rules[duplicate]["threshold"] is None and rules[duplicate]["expected_boolean"] is None
        assert canonical in profile["measurement_only_reasons"][duplicate], duplicate
        assert rules[canonical]["status"] in screening, canonical
    # Every "decided by" reference must point at a rule that can actually screen.
    marker = "karar şu kontrolde:"
    for metric_id, reason in profile["measurement_only_reasons"].items():
        if marker in reason:
            for named in reason.split(marker, 1)[1].replace("/", " ").split():
                assert rules[named]["status"] in screening, (metric_id, named)

    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    pose = _synthetic_pose(timeline["frame_count"])
    points = np.asarray(pose["keypoints_3d_world"], dtype=float)
    points += np.random.default_rng(7).normal(0.0, 0.004, points.shape)
    pose["keypoints_3d_world"] = points.tolist()
    report = build_technical_accuracy_diagnostics(pose, spec, timeline, profile, _synthetic_wholebody(timeline))
    contracts = resolve_movement_accuracy_contracts(spec, profile)
    arrays = _arrays(pose)
    series: dict[str, list] = {}
    for movement, contract, segment in zip(report["movements"], contracts, timeline["segments"], strict=False):
        direct = measure_observable_accuracy_metrics(arrays, contract, segment, profile, None, float(timeline["fps"]))
        by_metric = {rule["metric_id"]: rule for rule in movement["rules"]}
        for metric_id, measurement in direct.items():
            # One implementation: the report carries the measurement module's value.
            reported = by_metric[metric_id]
            if reported["state"] in {"active_diagnostic", "measurement_only"} and measurement["value"] is not None:
                assert reported["value"] == measurement["value"], (movement["movement_id"], metric_id)
        for metric_id, rule in by_metric.items():
            # WholeBody-bound aliases are synthetic constants in this fixture; skip them.
            if rules[metric_id]["status"] == "active_diagnostic" and isinstance(rule["value"], float) and rule.get("source_metric_id") is None:
                series.setdefault(metric_id, []).append(round(rule["value"], 12))
    identical = [
        (first, second)
        for index, first in enumerate(sorted(series))
        for second in sorted(series)[index + 1:]
        # A series that is constant (e.g. an in-range error of 0 everywhere) proves nothing.
        if len(series[first]) == len(series[second]) >= 3 and len(set(series[first])) > 1
        and series[first] == series[second]
    ]
    assert not identical


def test_every_metric_declares_one_unit_and_thresholds_must_agree_with_it() -> None:
    from src.poomsae_scoring.technical_accuracy_metrics import METRIC_UNITS

    profile = load_technical_accuracy_profile(PROFILE_PATH)
    for rule in profile["resolved_rules"]:
        assert rule["unit"] == METRIC_UNITS[rule["metric_id"]], rule["metric_id"]
        for threshold in rule["contextual_thresholds"].values():
            assert threshold["unit"] == rule["unit"], rule["metric_id"]
    for metric_id in (
        "elbow_flare_body_ratio", "shoulder_elbow_wrist_plane_deviation_ratio",
        "active_arm_fixation_dispersion_body_ratio", "reaction_arm_fixation_dispersion_body_ratio",
        "arm_late_correction_body_ratio",
    ):
        assert METRIC_UNITS[metric_id] == "arm_length"
    # Everything divided by the shoulder-centre to hip-centre distance is torso_length.
    for metric_id in (
        "shoulder_height_asymmetry_body_ratio", "torso_translation_after_fixation_body_ratio",
        "body_height_change_during_fixation_ratio", "active_arm_target_height_body_ratio",
        "active_hand_target_distance_body_ratio", "reaction_hand_target_distance_body_ratio",
        "foot_crossing_margin_body_ratio",
    ):
        assert METRIC_UNITS[metric_id] == "torso_length"
    assert "body_ratio" not in set(METRIC_UNITS.values())

    spec = load_poomsae_spec(SPEC_PATH)
    timeline = load_movement_timeline(TIMELINE_PATH, spec)
    report = build_technical_accuracy_diagnostics(
        _synthetic_pose(timeline["frame_count"]), spec, timeline, profile, _synthetic_wholebody(timeline)
    )
    for movement in report["movements"]:
        for rule in movement["rules"]:
            assert rule["unit"] == METRIC_UNITS[rule["metric_id"]], (movement["movement_id"], rule["metric_id"])

    raw = _raw_profile()
    raw["thresholds"]["shoulder_elbow_wrist_plane_deviation_ratio"]["unit"] = "torso_length"
    with pytest.raises(ScoringContractError, match="does not match the measurement unit"):
        validate_technical_accuracy_profile(raw)
    raw = _raw_profile()
    raw["technique_screening_thresholds"]["active_arm_extension_ratio"]["arae_makki"]["unit"] = "leg_length"
    with pytest.raises(ScoringContractError, match="does not match the measurement unit"):
        validate_technical_accuracy_profile(raw)
    raw = _raw_profile()
    raw["metric_catalog"]["kick"].append("undeclared_new_metric_deg")
    with pytest.raises(ScoringContractError, match="no metric registry record"):
        validate_technical_accuracy_profile(raw)


def test_displacement_comparison_is_unmeasurable_below_the_profile_noise_floor() -> None:
    from src.poomsae_scoring.technical_accuracy_metrics import _profile_limits

    profile = load_technical_accuracy_profile(PROFILE_PATH)
    floor = _profile_limits(profile)["foot_still_ratio"]
    assert _side_displacement_match("left", "left", floor * 0.9, floor * 0.2, noise_floor=floor) is None
    assert _side_displacement_match("left", "left", floor * 0.2, floor * 0.9, noise_floor=floor) is None
    assert _side_displacement_match("left", "left", floor * 3.0, floor * 0.5, noise_floor=floor) is True
    assert _side_displacement_match("left", "left", floor * 0.5, floor * 3.0, noise_floor=floor) is False
    # Real M01, an in-place turn: 7.7 % and 10.1 % of the leg. Both are above the floor,
    # but their difference is not, so neither foot is called the moving one.
    assert _side_displacement_match("left", "left", 0.0774, 0.1007, noise_floor=0.04) is None
    assert _side_displacement_match("left", "left", 0.0774, 0.1007, noise_floor=0.04, support=True) is None

    contract = _m01_contract(profile)
    pose = _synthetic_pose(40)
    points = np.asarray(pose["keypoints_3d_world"], dtype=float)
    # Both ankles shift by less than the "foot did not move" limit between preparation and fixation.
    leg = 0.86
    points[20:, COCO_BODY_JOINTS["left_ankle"], 1] += 0.5 * floor * leg
    points[20:, COCO_BODY_JOINTS["right_ankle"], 1] += 0.9 * floor * leg
    pose["keypoints_3d_world"] = points.tolist()
    segment = {"start_frame": 0, "end_frame": 39, "anchors": {"preparation": 5, "execution": 25, "fixation": 30}}
    result = measure_observable_accuracy_metrics(_arrays(pose), contract, segment, profile, None, 30.0)
    moving = result["moving_foot_side_match"]
    assert moving["value"] is None
    assert moving["not_measurable_reason"] == "displacement_difference_below_noise_floor"
    applied = moving["evidence"]["noise_floor"]
    assert applied["value"] == floor
    assert applied["unit"] == "leg_length"
    assert applied["source"] == "thresholds.foot_fixation_slip_body_ratio.value"
    assert applied["applied"] is True
    arm = result["active_arm_side_match"]
    assert arm["value"] is None
    assert arm["evidence"]["noise_floor"]["source"] == "thresholds.active_hand_fixation_stability.value"


def test_wholebody_side_dominance_is_unmeasurable_when_neither_wrist_moved() -> None:
    from src.poomsae_scoring.wholebody_diagnostics import _expected_side_dominance

    pose = _synthetic_pose(40)
    arrays = _arrays(pose)
    points = arrays["points"]
    points[20:, COCO_BODY_JOINTS["left_wrist"], 1] += 0.002
    points[20:, COCO_BODY_JOINTS["right_wrist"], 1] += 0.0005
    still = _expected_side_dominance(arrays, 5, 30, "left", "right", 0, 39, 5, 3, scale=0.5, noise_floor=0.05)
    assert still["value"] is None
    assert still["noise_floor_applied"] is True
    assert still["noise_floor_source"] == "thresholds.fixation_wrist_jitter_body_scale_max"
    points[20:, COCO_BODY_JOINTS["left_wrist"], 1] += 0.3
    moved = _expected_side_dominance(arrays, 5, 30, "left", "right", 0, 39, 5, 3, scale=0.5, noise_floor=0.05)
    assert moved["value"] > 1.0
    assert moved["noise_floor_applied"] is False


def test_a_collapsed_hand_is_dropped_and_a_real_hand_is_kept() -> None:
    """Real M04: the hidden right hand was a 0.3-3 cm blob on the shirt with good reprojection."""
    from src.poomsae_scoring.wholebody_diagnostics import _pose_arrays

    gates = {
        "min_used_cameras": 2, "max_reprojection_error_px": 8.0, "min_segment_group_valid_ratio": 0.75,
        "hand_palm_length_body_scale_min": 0.04, "hand_palm_length_body_scale_max": 0.25,
    }
    pose = _synthetic_pose(20)
    points = np.asarray(pose["keypoints_3d_world"], dtype=float)
    wrist = points[:, 112:113].copy()
    points[10:15, 112:133] = wrist[10:15] + 0.1 * (points[10:15, 112:133] - wrist[10:15])
    points[15:, 112:133] = wrist[15:] + 4.0 * (points[15:, 112:133] - wrist[15:])
    pose["keypoints_3d_world"] = points.tolist()

    arrays = _pose_arrays(pose, {"frame_count": 20}, gates)
    assert arrays["quality_mask"][:10, 112:133].all()
    assert not arrays["quality_mask"][10:, 112:133].any()
    assert np.isnan(arrays["points"][10:, 112:133]).all()
    # The other hand and the body wrist of the same arm are untouched.
    assert arrays["quality_mask"][:, 91:112].all()
    assert arrays["quality_mask"][:, COCO_BODY_JOINTS["right_wrist"]].all()


def test_a_straight_wrist_reads_zero_radial_deviation_with_slanted_knuckles() -> None:
    from src.poomsae_scoring.technical_accuracy_metrics import _wrist_components

    def components(degrees: float) -> dict:
        points = np.full((5, 133, 3), np.nan)
        points[:, COCO_BODY_JOINTS["right_elbow"]] = [0.0, 0.0, 1.0]
        wrist = np.array([0.0, 0.25, 1.0])
        # Index knuckle 9.5 cm and little-finger knuckle 7.8 cm from the wrist, 6 cm apart.
        hand = {0: [0.0, 0.0, 0.0], 5: [-0.03, 0.095, 0.0], 9: [0.0, 0.09, 0.0], 17: [0.03, 0.078, 0.0]}
        angle = np.radians(degrees)
        turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        for local, value in hand.items():
            points[:, 112 + local] = wrist + turn @ np.asarray(value)
        return _wrist_components({"points": points}, np.arange(5), "right")

    assert components(0.0)["radial"] == pytest.approx(0.0, abs=1e-6)
    assert abs(components(15.0)["radial"]) == pytest.approx(15.0, abs=1e-6)
    assert components(15.0)["radial"] == pytest.approx(-components(-15.0)["radial"], abs=1e-6)


def test_ready_stance_starts_only_after_both_feet_are_in_place() -> None:
    """Real recording: in a fixed 2 s window the athlete was still walking in and placing a foot."""
    from src.poomsae_scoring.technical_accuracy_metrics import planted_ready_frames

    def frames(pose: dict, first: int = 120) -> np.ndarray:
        return planted_ready_frames(_arrays(pose), first, 60.0, 0.04, maximum_sec=2.0, minimum_sec=0.5)

    pose = _synthetic_pose(140)
    still = frames(pose)
    assert (still[0], still[-1]) == (0, 119)

    points = np.asarray(pose["keypoints_3d_world"], dtype=float)
    ankle = COCO_BODY_JOINTS["left_ankle"]
    points[:70, ankle, 0] -= np.linspace(0.6, 0.1, 70)
    pose["keypoints_3d_world"] = points.tolist()
    stepped = frames(pose)
    assert stepped[-1] == 119
    assert 68 <= stepped[0] <= 72

    # Stepping until just before the first movement, or no visible ankle: no ready stance.
    points[:110, ankle, 0] -= 0.3
    pose["keypoints_3d_world"] = points.tolist()
    assert len(frames(pose)) == 0
    points[:, ankle] = np.nan
    pose["keypoints_3d_world"] = points.tolist()
    assert len(frames(pose)) == 0
    assert len(frames(_synthetic_pose(140), first=20)) == 0


def test_head_pitch_is_the_change_from_the_ready_stance() -> None:
    """Real recording: the raw angle was 23 degrees on an upright ready stance."""
    from src.poomsae_scoring import technical_accuracy as accuracy

    arrays = _arrays(_synthetic_pose(30))
    points = arrays["points"]
    points[:, 23 + 17 : 23 + 27, 1] += 0.06  # a face line that leans forward even when upright
    frames = np.arange(5, 15)
    neutral = accuracy._window_scalar(arrays, frames, accuracy._head_pitch)
    assert neutral > 20.0
    assert accuracy._head_pitch_change(arrays, frames) is None  # no ready stance, no decision

    arrays["ready_head_pitch_deg"] = neutral
    assert accuracy._head_pitch_change(arrays, frames) == pytest.approx(0.0, abs=1e-9)
    head = [COCO_BODY_JOINTS[name] for name in ("nose", "left_eye", "right_eye", "left_ear", "right_ear")]
    head += list(range(23, 91))
    _rotate_points(points, head, np.array([0.0, 0.0, 1.60]), np.array([1.0, 0.0, 0.0]), -25.0)
    assert accuracy._head_pitch_change(arrays, frames) == pytest.approx(25.0, abs=1e-6)


def test_leaving_the_pose_early_is_judged_only_from_an_observed_hold(monkeypatch) -> None:
    """Real M05: at the fixation anchor the block was still arriving and no hold followed."""
    from src.poomsae_scoring import technical_accuracy_metrics as metrics_module

    profile = load_technical_accuracy_profile(PROFILE_PATH)
    contract = _m01_contract(profile)
    pose = _synthetic_pose(60)
    points = np.asarray(pose["keypoints_3d_world"], dtype=float)
    offset = 91 if contract["active_arm"] == "left" else 112
    # The hand still arrives for 10 frames after the anchor, then stays in place.
    points[20:30, offset:offset + 21, 2] += np.linspace(0.30, 0.0, 10)[:, None]
    pose["keypoints_3d_world"] = points.tolist()
    segment = {"start_frame": 0, "end_frame": 59, "anchors": {"preparation": 5, "execution": 15, "fixation": 20}}
    arrays = {**_arrays(pose), "fixation_signals": {}}

    def measure(**hold) -> dict:
        record = {"status": "hold_observed", "onset_frame": 35, "end_frame": 50, "duration_sec": 0.25, "reason": None}
        monkeypatch.setattr(metrics_module, "observe_hold", lambda *_args: {**record, **hold})
        result = measure_observable_accuracy_metrics(arrays, contract, segment, profile, None, 60.0)
        return result["premature_next_movement_transition"]

    held = measure()
    assert held["value"] is False
    assert held["evidence"]["window"]["start_frame"] == 35
    assert held["evidence"]["window"]["starts_at"] == "observed_hold_onset"

    flowing = measure(status="components_disagree", onset_frame=None, end_frame=None)
    assert flowing["value"] is None
    assert flowing["not_measurable_reason"] == "hold_not_observed"
    assert flowing["evidence"]["hold_gate"]["withheld_value"] is True


def test_measures_that_cannot_support_a_decision_have_no_screening_limit() -> None:
    profile = load_technical_accuracy_profile(PROFILE_PATH)
    for metric_id in (
        "reaction_elbow_position_error_body_ratio", "wrist_forearm_alignment_deg",
        "wrist_flexion_extension_proxy_deg", "wrist_radial_ulnar_deviation_proxy_deg",
        "fist_target_direction_error_deg", "active_hand_stance_settle_offset",
    ):
        assert metric_id not in profile["thresholds"], metric_id
        assert profile["measurement_only_reasons"][metric_id], metric_id


def test_head_roll_is_not_read_when_the_eyes_have_collapsed_side_on() -> None:
    from src.poomsae_scoring import technical_accuracy as accuracy
    from src.poomsae_scoring import technical_accuracy_metrics as metrics

    # Refined Poomsae run, M01-M04: side-on to the cameras the eye clusters are 2-3 cm
    # apart and their roll read 28.7 deg on a level head; frontal (M05) they are ~6 cm.
    points = np.asarray(_synthetic_pose(1)["keypoints_3d_world"], dtype=float)
    frontal = accuracy._head_roll({"points": points}, 0, 0.12)
    assert frontal == pytest.approx(0.0, abs=1e-9)
    collapsed = points.copy()
    collapsed[:, list(metrics.FACE_RIGHT_EYE_INDICES), 0] = 0.01
    collapsed[:, list(metrics.FACE_LEFT_EYE_INDICES), 0] = -0.01
    assert accuracy._head_roll({"points": collapsed}, 0, 0.12) is None
    # Without the gate the collapsed line would still be read.
    assert accuracy._head_roll({"points": collapsed}, 0, 0.0) is not None

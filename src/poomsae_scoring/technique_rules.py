"""Source-bound Taegeuk 1 technique rules: catalogue loading and evaluation.

The catalogue (YAML) is the single place for the rules. Every rule carries its
source, how binding that source is, and exactly one check:

* ``limit``     a number printed in a decidable source;
* ``detection`` a categorical error the source names (wrong foot, hand, direction);
  its threshold only detects the event and is not a judging tolerance;
* ``picture``   an official error picture; better than the picture is never a pass;
* ``deviation`` a clear departure from what a training source or the guideline text
  describes as correct. The source names no error, so it is never a candidate; its
  limit comes from outside the recording (a demonstration, anatomy);
* ``measure``   the value is shown, because the source gives no tolerance or an
  expert decision is open;
* ``none``      nothing in the video skeleton can measure it.

The loader refuses a check that creates candidates on an advisory source, a deviation
on a deciding one, and either of them on a rule with an open expert decision. An error is only a review candidate: no result
here carries points, whatever the source says about deductions.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.data_structures import COCO_FOOT_JOINTS
from src.frame_windows import frames_at_rate, radius_at_rate
from src.poomsae_scoring.contracts import (
    ScoringContractError,
    _require_nonempty_string,
    load_yaml_mapping,
    validate_movement_timeline,
    validate_poomsae_spec,
)
from src.poomsae_scoring.direction_reference import validate_athlete_local_direction_reference
from src.poomsae_scoring.pose_geometry import (
    FACING_SECTOR_HALF_WIDTH_DEG,
    _centres,
    _resolve_landmark_token,
    covered_hand_views,
    covered_toe_views,
)
from src.poomsae_scoring.sequence_findings import form_findings, kick_evidence, kick_finding
from src.poomsae_scoring.technique_rule_measures import (
    BODY_TURN,
    RANGE,
    RULE_MEASURES,
    WINDOW,
    RuleContext,
    RuleMeasure,
    along_own_direction,
    measure_window,
    ready_head,
)
from src.poomsae_scoring.wholebody_diagnostics import _pose_arrays

TOP_LEVEL_KEYS = {
    "schema_version", "catalogue_id", "version", "status", "poomsae_id", "policy", "quality_gates",
    "bases", "sources", "decisions", "movements", "rules", "disclaimer",
}
POLICY = {"score_effect": None, "deductions_enabled": False, "candidate_meaning": "review_candidate_not_deduction"}
GATE_KEYS = {
    "min_used_cameras", "max_reprojection_error_px", "min_valid_ratio", "min_valid_samples",
    "window_radius_frames", "anchor_shift_frames", "ready_window_sec",
    "hand_palm_length_body_scale_min", "hand_palm_length_body_scale_max",
}
RULE_KEYS = {
    "id", "section", "measurable", "basis", "correct", "error", "source", "applies_to", "decisions",
    "error_group", "check",
}
CHECK_KEYS = {
    "mode", "measure", "operator", "limits", "unit", "uncertainty", "target", "reason", "params",
}
SCOPES = {"movement", "ready", "performance"}
DECIDING_MODES = {"limit", "detection", "picture"}
DEVIATION = "deviation"
MODES = DECIDING_MODES | {DEVIATION, "measure", "none"}
PICTURE_BASIS = "pictured_minor_2014"
OPERATORS = {"min": 1, "max": 1, "range": 2}
DECISION_STATES = {"resolved", "adopted", "open"}
MEASURABLE = {"yes", "partial", "no"}
NONE_REASONS = {
    "not_visible_in_skeleton", "needs_audio", "needs_human_review", "covered_by_other_rules",
    "needs_court_boundary", "informational_only",
}
PERFORMANCE_MEASURES = {"total_duration_sec": ("Poomsae süresi", "sec")}
FOOT_LENGTH_UNIT = "foot_length"
FOOT_LENGTH_RANGE_M = (0.15, 0.40)
FOOT_LENGTH_STEPS = 41  # a 2 cm range is checked every 0.5 mm
DIRECTIONS = {"initial_forward", "initial_left", "initial_right", "initial_backward"}


def load_technique_rules(path: str | Path) -> dict[str, Any]:
    return validate_technique_rules(load_yaml_mapping(path, label="technique rule catalogue"))


def validate_technique_rules(payload: dict[str, Any]) -> dict[str, Any]:
    data = deepcopy(payload)
    _keys(data, TOP_LEVEL_KEYS, "technique rule catalogue")
    if data["schema_version"] != 1 or data["status"] != "draft_pending_expert_review":
        raise ScoringContractError("technique rule catalogue must be schema 1 draft_pending_expert_review")
    if data["policy"] != POLICY:
        raise ScoringContractError("technique rule policy must keep every result free of points")
    for key in ("catalogue_id", "version", "poomsae_id", "disclaimer"):
        _require_nonempty_string(data[key], key)
    gates = data["quality_gates"]
    _keys(gates, GATE_KEYS, "quality_gates")
    for key in GATE_KEYS:
        gates[key] = _number(gates[key], f"quality_gates.{key}", minimum=0.0)
    if not 0.0 < gates["min_valid_ratio"] <= 1.0:
        raise ScoringContractError("min_valid_ratio must be in (0, 1]")
    if not 0.0 < gates["hand_palm_length_body_scale_min"] < gates["hand_palm_length_body_scale_max"]:
        raise ScoringContractError("hand_palm_length_body_scale_min must be positive and below its maximum")
    for key in ("min_used_cameras", "min_valid_samples", "window_radius_frames", "anchor_shift_frames"):
        gates[key] = int(gates[key])

    bases = data["bases"]
    for basis_id, basis in _mapping(bases, "bases").items():
        _keys(basis, {"label", "decidable"}, f"basis {basis_id}")
        _require_nonempty_string(basis["label"], f"basis {basis_id}.label")
        if type(basis["decidable"]) is not bool:
            raise ScoringContractError(f"basis {basis_id}.decidable must be a boolean")
    for source_id, source in _mapping(data["sources"], "sources").items():
        _keys(source, {"title", "date", "access"}, f"source {source_id}")
        for key in ("title", "date", "access"):
            _require_nonempty_string(source[key], f"source {source_id}.{key}")
    decisions = _mapping(data["decisions"], "decisions")
    for decision_id, decision in decisions.items():
        _keys(decision, {"topic", "status", "note"}, f"decision {decision_id}")
        if decision["status"] not in DECISION_STATES:
            raise ScoringContractError(f"decision {decision_id} has an unknown status")

    movements = _mapping(data["movements"], "movements")
    for movement_id, movement in movements.items():
        _keys(movement, {"direction", "turn_from_previous", "source"}, f"movement {movement_id}")
        if movement["direction"] not in DIRECTIONS:
            raise ScoringContractError(f"movement {movement_id} has an unknown direction")

    rules = data["rules"]
    if not isinstance(rules, list) or not rules:
        raise ScoringContractError("rules must be a non-empty list")
    seen: set[str] = set()
    for rule in rules:
        _keys(rule, RULE_KEYS, "technique rule")
        rule_id = _require_nonempty_string(rule["id"], "rule id")
        if rule_id in seen:
            raise ScoringContractError(f"duplicate technique rule id: {rule_id}")
        seen.add(rule_id)
        _validate_rule(rule, bases, decisions, set(movements), set(data["sources"]))
    return data


def _validate_rule(
    rule: dict[str, Any], bases: dict, decisions: dict, movements: set[str], sources: set[str],
) -> None:
    label = f"rule {rule['id']}"
    for key in ("section", "correct", "error", "source", "error_group"):
        _require_nonempty_string(rule[key], f"{label}.{key}")
    cited = {part.strip().split(" ", 1)[0] for part in rule["source"].split(";")}
    if not cited <= sources:
        raise ScoringContractError(f"{label} cites unknown sources: {sorted(cited - sources)}")
    if rule["measurable"] not in MEASURABLE or rule["basis"] not in bases:
        raise ScoringContractError(f"{label} has an unknown measurability or basis")
    unknown = set(rule["decisions"]) - set(decisions)
    if unknown:
        raise ScoringContractError(f"{label} references unknown decisions: {sorted(unknown)}")
    applies = rule["applies_to"]
    _keys(applies, {"scope", "stances", "techniques", "movements"}, f"{label}.applies_to")
    if applies["scope"] not in SCOPES:
        raise ScoringContractError(f"{label} has an unknown scope")
    if not set(applies["movements"]) <= movements:
        raise ScoringContractError(f"{label} names unknown movements")

    check = rule["check"]
    _keys(check, CHECK_KEYS, f"{label}.check")
    mode = check["mode"]
    if mode not in MODES:
        raise ScoringContractError(f"{label} has an unknown check mode")
    if mode == "none":
        if check["reason"] not in NONE_REASONS or any(
            check[key] is not None for key in ("measure", "operator", "limits", "unit", "uncertainty")
        ):
            raise ScoringContractError(f"{label}: an unmeasured rule needs only a known reason")
        return
    if rule["measurable"] == "no":
        raise ScoringContractError(f"{label} is declared unmeasurable but has a check")
    performance = check["measure"] in PERFORMANCE_MEASURES
    if performance != (applies["scope"] == "performance") or not (performance or check["measure"] in RULE_MEASURES):
        raise ScoringContractError(f"{label} reads an unknown measure for its scope: {check['measure']}")
    unit = PERFORMANCE_MEASURES[check["measure"]][1] if performance else RULE_MEASURES[check["measure"]].unit
    if check["unit"] != unit and not (check["unit"] == FOOT_LENGTH_UNIT and unit == "cm"):
        raise ScoringContractError(f"{label}: check unit {check['unit']!r} does not match {unit!r}")
    check["uncertainty"] = _number(check["uncertainty"], f"{label}.uncertainty", minimum=0.0)
    if not isinstance(check["params"], dict):
        raise ScoringContractError(f"{label}.params must be a mapping")
    if mode == "measure":
        if check["operator"] is not None or check["limits"] is not None:
            raise ScoringContractError(f"{label}: a measured-only rule cannot carry a limit")
        _require_nonempty_string(check["target"], f"{label}.target")
        _require_nonempty_string(check["reason"], f"{label}.reason")
        return
    decidable = bases[rule["basis"]]["decidable"]
    if mode == DEVIATION and decidable:
        raise ScoringContractError(f"{label}: basis {rule['basis']} can decide and does not need a deviation")
    if mode != DEVIATION and not decidable:
        raise ScoringContractError(f"{label}: basis {rule['basis']} is advisory and cannot create candidates")
    still_open = sorted(item for item in rule["decisions"] if decisions[item]["status"] == "open")
    if still_open:
        raise ScoringContractError(f"{label} has open expert decisions and cannot decide: {still_open}")
    if check["operator"] not in OPERATORS or not isinstance(check["limits"], list) or (
        len(check["limits"]) != OPERATORS[check["operator"]]
    ):
        raise ScoringContractError(f"{label}: operator and limits do not match")
    check["limits"] = [_number(value, f"{label}.limits") for value in check["limits"]]
    if check["operator"] == "range" and check["limits"][0] >= check["limits"][1]:
        raise ScoringContractError(f"{label}: range limits are inverted")
    if check["uncertainty"] <= 0.0:
        raise ScoringContractError(f"{label}: a deciding check needs a measurement allowance above zero")
    if mode == "picture" and rule["basis"] != PICTURE_BASIS:
        raise ScoringContractError(f"{label}: only a rule with an official error picture can use it")
    if mode in {"picture", DEVIATION}:
        _require_nonempty_string(check["reason"], f"{label}.reason")


def parse_foot_length(value: Any) -> tuple[float, float] | None:
    """One ruler length or a [low, high] range (for example from the shoe size), in metres."""
    if value is None:
        return None
    items = list(value) if isinstance(value, (list, tuple)) else [value]
    numbers = [_number(item, "foot_length_m") for item in items]
    low_limit, high_limit = FOOT_LENGTH_RANGE_M
    if len(numbers) not in {1, 2} or not low_limit <= numbers[0] <= numbers[-1] <= high_limit:
        raise ScoringContractError(
            f"foot_length_m must be one length or an ordered [low, high] range within {FOOT_LENGTH_RANGE_M} metres"
        )
    return numbers[0], numbers[-1]


def in_foot_lengths(
    value_cm: float, uncertainty_cm: float, local_cm: list[float], foot_length: tuple[float, float],
) -> tuple[float, float, float]:
    """Value, allowance and largest local scale error in foot lengths.

    The allowance covers the result of every foot length in the range, so a decision
    only stands when the whole range agrees. The skeleton's own foot length against
    the athlete's shows the local scale error.
    """
    lower, upper, errors = [], [], []
    for scale in 100.0 * np.linspace(*foot_length, FOOT_LENGTH_STEPS):
        relative = max(abs(length / scale - 1.0) for length in local_cm)
        allowance = math.hypot(uncertainty_cm, relative * abs(value_cm))
        lower.append((value_cm - allowance) / scale)
        upper.append((value_cm + allowance) / scale)
        errors.append(relative)
    value = value_cm / (50.0 * sum(foot_length))
    return value, max(value - min(lower), max(upper) - value), max(errors)


def rule_applies_to_movement(rule: dict[str, Any], movement: dict[str, Any]) -> bool:
    applies = rule["applies_to"]
    if applies["scope"] != "movement":
        return False
    techniques = {item["technique_id"] for item in movement["techniques"]}
    family = movement["stance"].split("_", 1)[1] if "_" in movement["stance"] else movement["stance"]
    return (
        (not applies["movements"] or movement["movement_id"] in applies["movements"])
        and (not applies["stances"] or family in applies["stances"])
        and (not applies["techniques"] or bool(techniques & set(applies["techniques"])))
    )


def evaluate_technique_rules(
    pose_payload: dict[str, Any],
    poomsae_spec: dict[str, Any],
    movement_timeline: dict[str, Any],
    catalogue_payload: dict[str, Any],
    *,
    direction_reference: dict[str, Any] | None,
    foot_length_m: float | list[float] | tuple[float, ...] | None = None,
    camera_centres: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate every catalogue rule on every movement it applies to.

    ``camera_centres`` [camera, xyz] in the pose's coordinates lets a foot direction read
    from a covered toe, and a pulled-back wrist behind the trunk, be withheld; without them the report says it was not checked.
    """
    spec = validate_poomsae_spec(poomsae_spec)
    timeline = validate_movement_timeline(movement_timeline, spec)
    catalogue = validate_technique_rules(catalogue_payload)
    if catalogue["poomsae_id"] != spec["poomsae_id"]:
        raise ScoringContractError("technique rule catalogue Poomsae id does not match")
    check_catalogue_matches_spec(catalogue, spec)
    foot_length = parse_foot_length(foot_length_m)
    # The catalogue writes its windows as frames of a 60 fps recording; here they become this one's.
    gates = {
        **catalogue["quality_gates"],
        "window_radius_frames": radius_at_rate(catalogue["quality_gates"]["window_radius_frames"], timeline["fps"]),
        "anchor_shift_frames": frames_at_rate(catalogue["quality_gates"]["anchor_shift_frames"], timeline["fps"], minimum=0),
    }
    arrays = _pose_arrays(pose_payload, timeline, {
        "min_used_cameras": gates["min_used_cameras"],
        "max_reprojection_error_px": gates["max_reprojection_error_px"],
        "min_segment_group_valid_ratio": gates["min_valid_ratio"],
        "hand_palm_length_body_scale_min": gates["hand_palm_length_body_scale_min"],
        "hand_palm_length_body_scale_max": gates["hand_palm_length_body_scale_max"],
    })
    binding = timeline["source_binding"]
    direction = validate_athlete_local_direction_reference(
        direction_reference, expected_session_id=binding["session_id"],
        expected_pose_sha256=binding["pose_file_sha256"],
    )
    segments = {segment["movement_id"]: segment for segment in timeline["segments"]}
    not_found = set(timeline["coverage"].get("not_found_movement_ids", []))
    ordered = sorted(segments.values(), key=lambda item: item["start_frame"])
    next_start = {a["movement_id"]: int(b["start_frame"]) for a, b in zip(ordered, ordered[1:], strict=False)}
    next_move = {a["movement_id"]: min(moves) for a, b in zip(ordered, ordered[1:], strict=False)
                 if (moves := [int(b["anchors"][name]) for name in ("turn", "step", "kick_execution") if name in b["anchors"]])}
    fps = float(timeline["fps"])
    foot_reference, trunk_reference = _skeleton_foot_length(arrays), _skeleton_trunk_length(arrays)

    sections: list[dict[str, Any]] = []
    kicks: list[dict[str, Any]] = []
    previous_end = {b["movement_id"]: int(a["anchors"].get("fixation", a["end_frame"])) for a, b in zip(ordered, ordered[1:], strict=False)}
    # Only the stance before the form's first movement is the ready stance; when that movement
    # was left out the detector says whether the ready stance was still seen.
    opens = bool(ordered) and ordered[0]["movement_id"] in {
        spec["movements"][0]["movement_id"], timeline["coverage"].get("ready_before_movement_id")}
    ready = _ready_context(arrays, ordered, direction, fps, gates, foot_reference, trunk_reference) if opens else None
    head = {} if ready is None else ready_head(ready)
    ready_rules = [rule for rule in catalogue["rules"] if rule["applies_to"]["scope"] == "ready"]
    sections.append({
        "movement_id": "READY", "movement_label": "Başlangıç hazır duruşu", "present": ready is not None,
        "results": [
            _evaluate(rule, ready, gates, foot_length, _covered_point_blocks(ready, gates, camera_centres))
            for rule in ready_rules
        ],
    })
    for movement in spec["movements"]:
        segment = segments.get(movement["movement_id"])
        ctx = None if segment is None else _movement_context(
            arrays, movement, segment, direction, next_start.get(movement["movement_id"]), fps, gates,
            foot_reference, trunk_reference, head, next_move.get(movement["movement_id"]),
        )
        blocks = {} if ctx is None else _movement_blocks(ctx, gates) | _covered_point_blocks(ctx, gates, camera_centres)
        turned = None if ctx is None else _body_turned(ctx, gates, blocks, catalogue)
        other_ends = [] if ctx is None else [
            replace(ctx, fixation=int(frame), anchors={**ctx.anchors, "fixation": int(frame)}) for frame in segment.get("end_moment_range", [])]
        if segment is not None and "end_moment" in segment:
            blocks["end_moment"] = f"end_moment_{segment['end_moment']}"
        if ctx is not None and ctx.kick is not None:
            # From the end of the movement before: the kick may start before this one's first frame.
            evidence = kick_evidence(
                arrays["points"], ctx.kick, previous_end.get(movement["movement_id"], ctx.start), ctx.end, fps, gates["min_valid_ratio"])
            finding = kick_finding(segment, evidence)
            if finding is not None:
                kicks.append(finding)
            if evidence["status"] == "not_seen":
                blocks["kick"] = "kick_not_seen"
        sections.append({
            "movement_id": movement["movement_id"], "movement_label": movement["display_name"],
            "present": segment is not None,
            "not_found": movement["movement_id"] in not_found,
            "fixation_frame": None if ctx is None else ctx.fixation,
            "kick_frame": None if ctx is None or ctx.kick is None else ctx.anchors.get("kick_apex"),
            "body_turned_deg": turned,
            "blocks": sorted(blocks),
            "results": [
                _not_found(_evaluate_every_way(rule, ctx, other_ends, turned, gates, foot_length, blocks), movement["movement_id"] in not_found)
                for rule in catalogue["rules"] if rule_applies_to_movement(rule, movement)
            ],
        })
    complete = timeline["coverage"]["recording_scope"] == "complete_performance"
    performance_rules = [rule for rule in catalogue["rules"] if rule["applies_to"]["scope"] == "performance"]
    sections.append({
        "movement_id": "PERFORMANCE", "movement_label": "Poomsae geneli", "present": True,
        "results": [_evaluate_performance(rule, ordered, fps, complete) for rule in performance_rules],
    })

    basis_labels = {key: value["label"] for key, value in catalogue["bases"].items()}
    for section in sections:
        for result in section["results"]:
            result["movement_id"] = section["movement_id"]
            result["basis_label"] = basis_labels[result["basis"]]
    rows = [result for section in sections for result in section["results"]]
    groups, deviations = group_results(rows, "candidate"), group_results(rows, DEVIATION)
    findings = form_findings(timeline, kicks, spec, catalogue)
    covered = {result["rule_id"] for result in rows}
    if covered != {rule["id"] for rule in catalogue["rules"]}:
        raise ScoringContractError("every catalogue rule must appear in the report")
    return _json_safe({
        "schema_version": 1,
        "status": "technique_rules_review_candidates_only",
        "catalogue": {key: catalogue[key] for key in ("catalogue_id", "version", "status")},
        "poomsae": {"poomsae_id": spec["poomsae_id"], "version": spec["version"]},
        "movement_timeline_id": timeline["timeline_id"],
        "direction_reference_status": "session_bound_diagnostic" if direction else "missing",
        "toe_visibility": "camera_positions_unknown" if camera_centres is None else "checked",
        "foot_length_range_m": None if foot_length is None else list(foot_length),
        "score": None,
        "deductions": [],
        "summary": {
            "rule_count": len(catalogue["rules"]),
            "deciding_rule_count": sum(r["check"]["mode"] in DECIDING_MODES for r in catalogue["rules"]),
            "deviation_rule_count": sum(r["check"]["mode"] == DEVIATION for r in catalogue["rules"]),
            "measured_only_rule_count": sum(r["check"]["mode"] == "measure" for r in catalogue["rules"]),
            "unmeasured_rule_count": sum(r["check"]["mode"] == "none" for r in catalogue["rules"]),
            "result_count": len(rows),
            "state_counts": dict(sorted(Counter(row["state"] for row in rows).items())),
            "candidate_count": sum(row["state"] == "candidate" for row in rows),
            "candidate_group_count": len(groups),
            "deviation_group_count": len(deviations),
            "form_finding_count": len(findings),
            "form_candidate_count": sum(item["state"] == "candidate" for item in findings),
        },
        "form_findings": findings,
        "candidate_groups": groups,
        "deviation_groups": deviations,
        "sections": sections,
        "sources": {
            key: {name: source[name] for name in ("title", "date")} for key, source in catalogue["sources"].items()
        },
        "open_decisions": {
            key: value for key, value in catalogue["decisions"].items() if value["status"] == "open"
        },
        "disclaimer": catalogue["disclaimer"],
    })


def check_catalogue_matches_spec(catalogue: dict[str, Any], spec: dict[str, Any]) -> None:
    """The catalogue's source-checked directions must equal the PoomsaeSpec's."""
    expected = {key: value["direction"] for key, value in catalogue["movements"].items()}
    actual = {movement["movement_id"]: movement["direction"] for movement in spec["movements"]}
    if expected != actual:
        wrong = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
        raise ScoringContractError(f"PoomsaeSpec directions differ from the rule catalogue: {wrong}")


def group_results(rows: list[dict[str, Any]], state: str) -> list[dict[str, Any]]:
    """Merge the results of one movement that have this state and share a root cause."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["state"] == state:
            groups.setdefault((row["movement_id"], row["error_group"]), []).append(row)
    return [
        {"movement_id": movement_id, "error_group": group, "rule_ids": [row["rule_id"] for row in members]}
        for (movement_id, group), members in groups.items()
    ]


# --- contexts ---------------------------------------------------------------------


def _skeleton_foot_length(arrays: dict[str, Any]) -> float | None:
    """The recording's median heel-to-big-toe length (a consistency reference, not a ruler)."""
    points = arrays["points"]
    lengths = np.concatenate([
        np.linalg.norm(
            points[:, COCO_FOOT_JOINTS[f"{side}_big_toe"]] - points[:, COCO_FOOT_JOINTS[f"{side}_heel"]], axis=1
        )
        for side in ("left", "right")
    ])
    lengths = lengths[np.isfinite(lengths)]
    return None if len(lengths) < 10 else float(np.median(lengths))


def _skeleton_trunk_length(arrays: dict[str, Any]) -> float | None:
    """The recording's median shoulder-to-hip length: the athlete's own scale against a drawing."""
    lengths = [
        float(np.linalg.norm(shoulders - hips))
        for shoulders, hips in (_centres(arrays, frame) for frame in range(len(arrays["points"])))
        if shoulders is not None and hips is not None
    ]
    return None if len(lengths) < 10 else float(np.median(lengths))


def _target(direction: dict[str, Any] | None, name: str) -> np.ndarray | None:
    return None if direction is None else np.asarray(direction[f"{name}_vector"], dtype=float)


def _ready_context(
    arrays: dict, ordered: list[dict], direction: dict | None, fps: float, gates: dict,
    foot_reference: float | None, trunk_reference: float | None,
) -> RuleContext | None:
    if not ordered:
        return None
    end = int(ordered[0]["start_frame"]) - 1
    start = end - max(3, int(round(gates["ready_window_sec"] * fps))) + 1
    if start < 0:
        return None
    forward = _target(direction, "initial_forward")
    return RuleContext(
        arrays=arrays, anchors={}, start=start, end=end, fixation=(start + end) // 2, fps=fps,
        lead="left", rear="right", active="right", reaction="left", target=forward,
        initial_forward=forward, foot_length_reference_m=foot_reference, trunk_length_m=trunk_reference,
        min_valid_ratio=gates["min_valid_ratio"],
    )


def _movement_context(
    arrays: dict, movement: dict, segment: dict, direction: dict | None, following: int | None,
    fps: float, gates: dict, foot_reference: float | None, trunk_reference: float | None,
    head: dict[str, float], next_move: int | None = None,
) -> RuleContext:
    sided = [item for item in movement["techniques"] if item["side"] in {"left", "right"}]
    kick = next((item["side"] for item in sided if item["technique_id"] == "ap_chagi"), None)
    hand = next((item for item in sided if item["technique_id"] != "ap_chagi"), None)
    lead = movement["stance"].split("_", 1)[0]
    if hand is None or lead not in {"left", "right"}:
        raise ScoringContractError(f"{movement['movement_id']} has no sided hand technique or stance")
    other = {"left": "right", "right": "left"}
    anchors = {name: int(frame) for name, frame in segment["anchors"].items()}
    return RuleContext(
        arrays=arrays, anchors=anchors, start=int(segment["start_frame"]), end=int(segment["end_frame"]),
        fixation=anchors.get("fixation", int(segment["end_frame"])), fps=fps, lead=lead, rear=other[lead],
        active=hand["side"], reaction=other[hand["side"]], kick=kick,
        target=_target(direction, movement["direction"]),
        initial_forward=_target(direction, "initial_forward"), technique=hand["technique_id"],
        next_start=following, next_move=next_move, foot_length_reference_m=foot_reference, trunk_length_m=trunk_reference,
        ready_head=head, min_valid_ratio=gates["min_valid_ratio"],
    )


def _movement_blocks(ctx: RuleContext, gates: dict[str, Any]) -> dict[str, str]:
    """Contradictions that make dependent measures read the wrong limb or axis."""
    blocks: dict[str, str] = {}
    advance = _window_value(ctx, RULE_MEASURES["lead_foot_advance_cm"], gates, ctx.fixation)
    if advance is not None and advance["value"] < 0.0:
        blocks["feet_order"] = "expected_lead_foot_is_not_in_front"
    facing = _window_value(ctx, RULE_MEASURES["facing_error_deg"], gates, ctx.fixation)
    foot = _window_value(ctx, RULE_MEASURES["front_foot_outward_deg"], gates, ctx.fixation)
    # The mean of head and foot also passes the limit when only the head is turned. The body
    # then still faces the movement, and its stance and hands must be checked as usual.
    foot_agrees = foot is not None and abs(foot["value"]) <= FACING_SECTOR_HALF_WIDTH_DEG
    if facing is not None and facing["value"] > FACING_SECTOR_HALF_WIDTH_DEG and not foot_agrees:
        blocks["facing"] = "athlete_faces_another_direction"
    return blocks


def _body_turned(ctx: RuleContext, gates: dict[str, Any], blocks: dict[str, str], catalogue: dict[str, Any]) -> float | None:
    """Degrees the athlete stands off the movement direction (right positive), or None unless that is certain.

    The allowance is the one of SQ-02, which reads the same head and foot.
    """
    reading = None if "lead_toe" in blocks else _window_value(ctx, BODY_TURN, gates, ctx.fixation)
    allowance = next((rule["check"]["uncertainty"] for rule in catalogue["rules"] if rule["check"]["measure"] == "facing_error_deg"), None)
    if reading is None or allowance is None:
        return None
    return reading["value"] if abs(reading["value"]) > math.hypot(allowance, 1.96 * reading["spread"]) + reading["extra"] else None


def _covered_point_blocks(ctx: RuleContext | None, gates: dict[str, Any], camera_centres: np.ndarray | None) -> dict[str, str]:
    """Toes, and the pulled-back wrist, that too few cameras can see at the end moment: their place is a guess."""
    if ctx is None or camera_centres is None:
        return {}
    radius = _window_radius(ctx, gates)
    frames = range(max(ctx.start, ctx.fixation - radius), min(ctx.end, ctx.fixation + radius) + 1)
    points = ctx.arrays["points"]

    def hidden(covered_views: list[int | None]) -> bool:
        seen = [len(camera_centres) - views >= gates["min_used_cameras"] for views in covered_views if views is not None]
        return bool(seen) and float(np.mean(seen)) < gates["min_valid_ratio"]

    blocks: dict[str, str] = {}
    if ctx.foot_length_reference_m:
        for role, side in (("lead", ctx.lead), ("rear", ctx.rear)):
            if hidden([covered_toe_views(points, camera_centres, frame, side, ctx.foot_length_reference_m) for frame in frames]):
                blocks[f"{role}_toe"] = blocks["both_toe"] = "toe_may_be_covered_by_the_other_foot"
    if ctx.reaction and ctx.trunk_length_m and hidden(
        [covered_hand_views(points, camera_centres, frame, ctx.reaction, ctx.trunk_length_m) for frame in frames]
    ):
        blocks["pulled_wrist"] = "pulled_wrist_is_behind_the_trunk"
    return blocks


def _window_radius(ctx: RuleContext, gates: dict[str, Any]) -> int:
    return max(gates["window_radius_frames"], (ctx.end - ctx.start) // 2) if not ctx.anchors else gates["window_radius_frames"]


def _window_value(ctx: RuleContext, measure: RuleMeasure, gates: dict, centre: int) -> dict[str, Any] | None:
    return measure_window(ctx, measure, centre, _window_radius(ctx, gates), gates["min_valid_samples"])


# --- evaluation -------------------------------------------------------------------


def _base(rule: dict[str, Any]) -> dict[str, Any]:
    check = rule["check"]
    measure = RULE_MEASURES.get(check["measure"]) if check["measure"] else None
    label = measure.label if measure else PERFORMANCE_MEASURES.get(check["measure"], (None,))[0]
    return {
        "rule_id": rule["id"], "section": rule["section"], "basis": rule["basis"],
        "measurable": rule["measurable"], "correct": rule["correct"], "error": rule["error"],
        "source": rule["source"], "decisions": rule["decisions"], "error_group": rule["error_group"],
        "mode": check["mode"], "measure": check["measure"], "measure_label": label,
        "operator": check["operator"], "limits": check["limits"], "target": check["target"],
        "unit": check["unit"], "value": None, "uncertainty": None, "interval": None,
        "state": None, "reason": None, "evidence": None, "score_effect": None, "deduction_points": None,
    }


def _evaluate(
    rule: dict[str, Any], ctx: RuleContext | None, gates: dict[str, Any],
    foot_length: tuple[float, float] | None, blocks: dict[str, str],
) -> dict[str, Any]:
    result, check = _base(rule), rule["check"]
    if check["mode"] == "none":
        return {**result, "state": "not_observable", "reason": check["reason"]}
    if ctx is None:
        return {**result, "state": "not_in_recording", "reason": "movement_not_in_recording"}
    measure = RULE_MEASURES[check["measure"]]
    if check["params"]:
        ctx = replace(ctx, params=check["params"])
    blocked = next(
        (blocks[name] for name, needed in (
            # Everything but the kick is read at the end moment.
            ("end_moment", not measure.at_kick), ("kick", measure.at_kick), ("feet_order", measure.needs_feet_order), ("facing", measure.needs_facing),
            (f"{measure.needs_seen_toe}_toe", measure.needs_seen_toe is not None),
            ("pulled_wrist", measure.needs_seen_wrist))
         if needed and name in blocks), None,
    )
    # A wrong foot or direction is itself decided by its own detection rule.
    if blocked is not None:
        return {**result, "state": "not_measurable", "reason": blocked}
    reading = _read(ctx, measure, gates)
    if reading is None:
        return {**result, "state": "not_measurable", "reason": "insufficient_valid_landmarks_or_anchors"}
    uncertainty = math.hypot(check["uncertainty"], 1.96 * reading["spread"], reading["shift"]) + reading["extra"]
    value = reading["value"]
    contract = _contract(ctx)
    evidence = {
        **{key: reading[key] for key in ("start_frame", "end_frame", "sample_count", "valid_ratio")},
        "anchor_shift_change": reading["shift"],
        "at_kick": measure.at_kick,
        "landmarks": sorted({
            index for token in measure.landmarks for index in _resolve_landmark_token(token, contract)
        }),
    }
    result = {**result, "evidence": evidence}
    if check["unit"] == FOOT_LENGTH_UNIT:
        if foot_length is None:
            return {
                **result, "state": "unit_unverified", "reason": "athlete_foot_length_unknown",
                "value": value, "unit": "cm", "uncertainty": uncertainty,
                "interval": [value - uncertainty, value + uncertainty],
            }
        local = _local_foot_length_cm(ctx, gates)
        if local is None:
            return {**result, "state": "not_measurable", "reason": "local_foot_scale_not_measurable"}
        value, uncertainty, evidence["local_foot_scale_error"] = in_foot_lengths(value, uncertainty, local, foot_length)
        evidence["foot_length_range_m"] = list(foot_length)
    result.update(value=value, uncertainty=uncertainty, interval=[value - uncertainty, value + uncertainty])
    decided = _decide(check, value, result["interval"])
    other = None if measure.second is None else measure.second(ctx)
    if other is not None and _decide(check, other, [other - uncertainty, other + uncertainty])["state"] != decided["state"]:
        evidence["second_reading"] = other
        decided = {"state": "boundary", "reason": "two_readings_of_the_pause_differ"}
    if decided["state"] == "conforms" and measure.silent_below is not None and result["interval"][1] < measure.silent_below:
        decided = {"state": "measured_only", "reason": "foot_turned_inward_has_no_limit"}
    return {**result, **decided}


def _evaluate_every_way(
    rule: dict[str, Any], ctx: RuleContext | None, other_ends: list[RuleContext], turned: float | None, gates: dict[str, Any],
    foot_length: tuple[float, float] | None, blocks: dict[str, str],
) -> dict[str, Any]:
    """An error is said only when it stands at every frame the technique may have ended at (AD-107).

    When the whole body stands off the movement direction, it must also stand along the athlete's
    own direction: a correct stance turned by 30 degrees reads as a short and wide one.
    """
    result = _evaluate(rule, ctx, gates, foot_length, blocks)
    if result["state"] in {"candidate", DEVIATION} and any(
        _evaluate(rule, other, gates, foot_length, blocks)["state"] != result["state"] for other in other_ends
    ):
        return {**result, "state": "boundary", "reason": "end_moment_uncertain"}
    if turned is not None and result["state"] in {"candidate", DEVIATION} and not RULE_MEASURES[result["measure"]].tells_direction:
        own = _evaluate(rule, along_own_direction(ctx, turned), gates, foot_length, blocks)
        if own["state"] != result["state"]:
            evidence = {**result["evidence"], "body_turned_deg": turned, "own_direction_reading": own["value"]}
            return {**result, "state": "boundary", "reason": "body_turned", "evidence": evidence}
    return result


def _decide(check: dict[str, Any], value: float, interval: list[float]) -> dict[str, Any]:
    """State of a measured value.

    A printed limit or a clear error also says what is right. An error picture and a
    described form do not: their limit is far on the wrong side, so a value within it
    is only measured, never passed. Beyond it, the value itself must be past the
    limit; a wide interval alone (a hidden hand) says nothing about the athlete.
    """
    mode = check["mode"]
    if mode in {"limit", "detection"}:
        state = classify_interval(check["operator"], check["limits"], interval)
        # No value could conform here; without a word "boundary" would look like the athlete's doing.
        wide = check["operator"] == "range" and interval[1] - interval[0] > check["limits"][1] - check["limits"][0]
        return {"state": state, "reason": "allowance_wider_than_the_accepted_range"} if state == "boundary" and wide else {"state": state}
    if mode in {"picture", DEVIATION}:
        if classify_interval(check["operator"], check["limits"], interval) == "candidate":
            return {"state": "candidate" if mode == "picture" else DEVIATION}
        if classify_interval(check["operator"], check["limits"], [value, value]) == "candidate":
            return {"state": "boundary", "reason": f"possible_{'error' if mode == 'picture' else DEVIATION}"}
    return {"state": "measured_only", "reason": check["reason"]}


def classify_interval(operator: str, limits: list[float], interval: list[float]) -> str:
    """A candidate only when the whole measurement interval is outside the limit."""
    low, high = interval
    if operator == "max":
        return "candidate" if low > limits[0] else "conforms" if high <= limits[0] else "boundary"
    if operator == "min":
        return "candidate" if high < limits[0] else "conforms" if low >= limits[0] else "boundary"
    if high < limits[0] or low > limits[1]:
        return "candidate"
    return "conforms" if low >= limits[0] and high <= limits[1] else "boundary"


def _read(ctx: RuleContext, measure: RuleMeasure, gates: dict[str, Any]) -> dict[str, Any] | None:
    if measure.kind == RANGE:
        raw = measure.fn(ctx)
        if raw is None:
            return None
        value, extra, *window = raw if isinstance(raw, tuple) else (raw, 0.0)
        if not (np.isfinite(value) and np.isfinite(extra)):
            return None
        start, end = window[0] if window else (ctx.start, ctx.end)
        return {
            "value": float(value), "extra": float(extra), "spread": 0.0, "shift": 0.0, "sample_count": None,
            "valid_ratio": None, "start_frame": start, "end_frame": end,
        }
    if measure.kind != WINDOW:
        raise ScoringContractError(f"unknown measure kind: {measure.kind}")
    reading = _window_value(ctx, measure, gates, ctx.fixation)
    if reading is None:
        return None
    shift = 0.0
    if ctx.anchors and gates["anchor_shift_frames"]:
        for offset in (-gates["anchor_shift_frames"], gates["anchor_shift_frames"]):
            moved = _window_value(ctx, measure, gates, ctx.fixation + offset)
            if moved is not None:
                shift = max(shift, abs(moved["value"] - reading["value"]))
    return {**reading, "shift": shift}


def _local_foot_length_cm(ctx: RuleContext, gates: dict[str, Any]) -> list[float] | None:
    lengths = []
    radius = gates["window_radius_frames"]
    frames = range(max(ctx.start, ctx.fixation - radius), min(ctx.end, ctx.fixation + radius) + 1)
    for heel, toe in ((COCO_FOOT_JOINTS[f"{side}_heel"], COCO_FOOT_JOINTS[f"{side}_big_toe"]) for side in ("left", "right")):
        values = [
            float(np.linalg.norm(ctx.arrays["points"][f, toe] - ctx.arrays["points"][f, heel])) for f in frames
        ]
        values = [value for value in values if np.isfinite(value)]
        if len(values) < gates["min_valid_samples"]:
            return None
        lengths.append(100.0 * float(np.median(values)))
    return lengths


def _not_found(result: dict[str, Any], not_found: bool) -> dict[str, Any]:
    """A movement missing before the last one found was not found, not cut off."""
    if not_found and result["state"] == "not_in_recording":
        return {**result, "reason": "movement_not_found"}
    return result


def _evaluate_performance(rule: dict[str, Any], ordered: list[dict], fps: float, complete: bool) -> dict[str, Any]:
    result, check = _base(rule), rule["check"]
    if check["mode"] == "none":
        return {**result, "state": "not_observable", "reason": check["reason"]}
    if not complete or not ordered:
        return {**result, "state": "not_in_recording", "reason": "recording_is_not_a_complete_performance"}
    value = (int(ordered[-1]["anchors"].get("fixation", ordered[-1]["end_frame"])) - int(ordered[0]["start_frame"])) / fps
    interval = [value - check["uncertainty"], value + check["uncertainty"]]
    result.update(value=value, uncertainty=check["uncertainty"], interval=interval)
    return {**result, **_decide(check, value, interval)}


def _contract(ctx: RuleContext) -> dict[str, Any]:
    return {
        "active_arm": ctx.active, "chamber_or_reaction_arm": ctx.reaction, "lead_leg": ctx.lead,
        "rear_or_support_leg": ctx.rear, "kicking_leg": ctx.kick,
    }


# --- small validators -------------------------------------------------------------


def _keys(value: Any, expected: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        actual = set(value) if isinstance(value, dict) else set()
        raise ScoringContractError(
            f"{label} keys are invalid: missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not value:
        raise ScoringContractError(f"{label} must be a non-empty mapping")
    return value


def _number(value: Any, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ScoringContractError(f"{label} must be a finite number")
    if minimum is not None and value < minimum:
        raise ScoringContractError(f"{label} must be at least {minimum}")
    return float(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

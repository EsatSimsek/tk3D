from __future__ import annotations

import numpy as np

from src.poomsae_scoring.automatic_segmentation import detect_automatic_segments
from src.poomsae_scoring.movement_phases import (
    align_sequence,
    direction_check,
    heading_deg,
    rise_onset,
)

FPS = 60.0


def _bump(frames: np.ndarray, start: int, end: int) -> np.ndarray:
    """0 -> 1 with a raised-cosine speed profile between start and end."""
    phase = np.clip((frames - start) / float(end - start), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * phase)


def _base_pose() -> np.ndarray:
    pose = np.zeros((133, 3), dtype=float)
    body = {
        0: (0.0, 0.08, 1.70), 1: (-0.03, 0.06, 1.74), 2: (0.03, 0.06, 1.74), 3: (-0.08, 0.0, 1.72), 4: (0.08, 0.0, 1.72),
        5: (-0.20, 0.0, 1.45), 6: (0.20, 0.0, 1.45), 7: (-0.25, 0.0, 1.15), 8: (0.25, 0.0, 1.15),
        9: (-0.25, 0.05, 0.90), 10: (0.25, 0.05, 0.90), 11: (-0.12, 0.0, 0.95), 12: (0.12, 0.0, 0.95),
        13: (-0.12, 0.0, 0.50), 14: (0.12, 0.0, 0.50), 15: (-0.12, 0.0, 0.08), 16: (0.12, 0.0, 0.08),
    }
    for joint, value in body.items():
        pose[joint] = value
    pose[17:20] = pose[15] + (0.0, 0.12, -0.06)
    pose[20:23] = pose[16] + (0.0, 0.12, -0.06)
    pose[23:91] = pose[0]
    pose[91:112] = pose[9]
    pose[112:133] = pose[10]
    return pose


def _rotate(points: np.ndarray, centre: np.ndarray, degrees: float) -> np.ndarray:
    angle = np.radians(degrees)
    rotation = np.asarray([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    return (points - centre) @ rotation.T + centre


def _performance() -> tuple[np.ndarray, dict[str, int]]:
    """Ready stance, then one movement with known event onsets, then a hold.

    The athlete turns 90 degrees left, steps with the left foot, and blocks with the
    left hand; the right hand chambers first. Every onset is placed by construction.
    """
    truth = {"start": 60, "turn": 72, "step": 80, "execution": 100, "completion_end": 115}
    frames = np.arange(220)
    base = _base_pose()
    points = np.repeat(base[None], len(frames), axis=0)
    chamber = _bump(frames, truth["start"], 95)
    turn = _bump(frames, truth["turn"], 98)
    step = _bump(frames, truth["step"], 104)
    strike = _bump(frames, truth["execution"], truth["completion_end"])
    pelvis = (base[11] + base[12]) / 2
    for index in range(len(frames)):
        pose = base.copy()
        # Right hand chambers up towards the hip first (preparation).
        pose[[8, 10]] += chamber[index] * np.asarray([0.0, -0.10, 0.10])
        pose[112:133] = pose[10]
        # Left foot (and knee) step forward.
        pose[[13, 15, 17, 18, 19]] += step[index] * np.asarray([0.0, 0.55, 0.0])
        # Left hand chambers to the right shoulder, then blocks down to the left thigh.
        pose[[7, 9]] += chamber[index] * np.asarray([0.30, 0.0, 0.45]) - strike[index] * np.asarray([0.45, -0.25, 0.70])
        pose[91:112] = pose[9]
        points[index] = _rotate(pose, pelvis, 90.0 * turn[index])
    return points, truth


def _quality(points: np.ndarray) -> dict:
    return {
        "reliability_valid_mask": np.ones(points.shape[:2], dtype=bool),
        "used_cameras": np.full(points.shape[:2], 2),
        "reprojection_error": np.zeros(points.shape[:2]),
    }


MOVEMENT = {
    "movement_id": "M01",
    "direction": "initial_left",
    "techniques": [{"technique_id": "arae_makki", "side": "left", "order": 1}],
    "phases": ["preparation", "turn", "step", "execution", "fixation"],
}


def test_onsets_of_a_constructed_movement_are_recovered() -> None:
    points, truth = _performance()
    result = detect_automatic_segments(points, fps=FPS, movements=[MOVEMENT], quality=_quality(points))

    assert result["selection"]["status"] == "cue_consistent_sequence"
    [segment] = result["segments"]
    anchors = segment["anchors"]
    # A raised-cosine burst crosses 25% of its rise about 1/6 of its duration after
    # the true onset; allow that plus the smoothing window.
    assert abs(segment["start_frame"] - truth["start"]) <= 8
    assert 0 <= anchors["turn"] - truth["turn"] <= 8
    # The left foot already moves with the turn before it steps, so the foot-speed
    # onset may come a few frames before the constructed step.
    assert abs(anchors["step"] - truth["step"]) <= 8
    # Execution is the fastest moment of the strike: the middle of its raised-cosine burst.
    assert abs(anchors["execution"] - (truth["execution"] + truth["completion_end"]) / 2) <= 4
    assert abs(segment["phase_evidence"]["execution"]["acceleration_onset_frame"] - truth["execution"]) <= 4
    assert truth["completion_end"] - 6 <= anchors["fixation"] <= truth["completion_end"] + 4
    assert anchors["preparation"] <= anchors["turn"] <= anchors["step"] <= anchors["execution"] <= anchors["fixation"]
    assert segment["phase_evidence"]["step"]["foot"] == "left"
    assert segment["direction_check"]["status"] == "match"


def test_rise_onset_ignores_a_gap_and_reports_none_without_a_burst() -> None:
    values = np.zeros(40)
    values[10:20] = np.linspace(0.1, 1.0, 10)
    # The 25% crossing is frame 12; the onset follows the rise back to frame 10.
    found = rise_onset(values, 0, 39)
    assert (found["crossing_frame"], found["onset_frame"]) == (12, 10)
    values[11] = np.nan
    # An unsupported sample ends the walk back: the burst never extends over a gap.
    assert rise_onset(values, 0, 39)["onset_frame"] == 12
    assert rise_onset(np.zeros(10), 0, 9) is None


def _cue(heading, ready, lead, active, left=1.0, right=1.0):
    return {"heading_deg": heading, "ready_heading_deg": ready, "lead_foot": lead, "active_hand": active,
            "completion_frame": 0, "hand_peaks": {"left": left, "right": right}}


def test_alignment_skips_stray_motion_and_merges_a_split_movement() -> None:
    movements = [
        {"movement_id": "M01", "direction": "initial_left", "stance": "left_ap_seogi",
         "techniques": [{"technique_id": "arae_makki", "side": "left"}]},
        {"movement_id": "M02", "direction": "initial_left", "stance": "right_ap_seogi",
         "techniques": [{"technique_id": "momtong_jireugi", "side": "right"}]},
        {"movement_id": "M03", "direction": "initial_right", "stance": "right_ap_seogi",
         "techniques": [{"technique_id": "arae_makki", "side": "right"}]},
    ]
    cues = [
        _cue(5.0, 0.0, None, None),                       # stray motion before the form
        _cue(60.0, 0.0, "left", "right", left=1.0),       # M01 chamber (mid-turn)
        _cue(88.0, 2.0, "left", "left", left=3.0),        # M01 strike
        _cue(95.0, 88.0, "right", "right", right=3.0),    # M02
        _cue(-85.0, 95.0, "right", "right", right=3.0),   # M03
    ]
    groups, info = align_sequence(cues, movements)
    # The chamber atom need not join M01's group: its start is searched before the
    # strike atom anyway. What matters is which atom completes each movement.
    assert [group[1] for group in groups] == [2, 3, 4]
    assert groups[0][0] in {1, 2}
    assert info["status"] == "cue_consistent_sequence"
    assert direction_check(170.0, -90.0)["status"] == "mismatch"


def test_alignment_reports_a_cue_contradiction() -> None:
    movements = [{"movement_id": "M01", "direction": "initial_left", "stance": "left_ap_seogi",
                  "techniques": [{"technique_id": "arae_makki", "side": "left"}]}]
    groups, info = align_sequence([_cue(90.0, 0.0, "right", "left")], movements)
    assert groups == [(0, 0)]
    assert info["status"] == "sequence_with_cue_mismatch"
    assert info["cue_checks"][0]["lead_foot"]["status"] == "mismatch"


def _kick_and_block(foot_in_air: bool):
    """A kick, the punch after it, the chamber of the next block and that block."""
    movements = [
        {"movement_id": "M01", "direction": "initial_left", "stance": "right_ap_seogi",
         "techniques": [{"technique_id": "ap_chagi", "side": "right"}, {"technique_id": "momtong_jireugi", "side": "right"}]},
        {"movement_id": "M02", "direction": "initial_left", "stance": "right_ap_seogi",
         "techniques": [{"technique_id": "eolgul_makki", "side": "right"}]},
    ]
    cues = [
        {**_cue(90.0, 0.0, "right", None), "foot_in_air": foot_in_air},  # the kick: its foot is in front
        _cue(90.0, 90.0, None, "right"),                                 # the punch, front foot not read
        _cue(90.0, 90.0, "right", "right"),                              # the block
    ]
    return cues, movements


def test_a_movement_does_not_end_while_its_kicking_foot_is_in_the_air() -> None:
    # Without the foot the punch is handed to the next movement.
    groups, _info = align_sequence(*_kick_and_block(False))
    assert groups[0] == (0, 0)
    groups, info = align_sequence(*_kick_and_block(True))
    assert groups == [(0, 1), (2, 2)]
    assert info["unclear_boundary_indices"] == []


def _two_left_techniques() -> list[dict]:
    return [{"movement_id": f"M0{index}", "direction": "initial_left", "stance": "left_ap_seogi",
             "techniques": [{"technique_id": technique, "side": "left"}]}
            for index, technique in ((1, "momtong_jireugi"), (2, "arae_makki"))]


def test_the_chamber_of_the_next_movement_ends_no_movement() -> None:
    # The second part ends at the wrong height for the punch and runs on: it is the chamber of the
    # low block. Its front foot fits the punch better, and until AD-103 that decided.
    cues = [
        {**_cue(90.0, 0.0, None, "left"), "level": "middle"},
        {**_cue(90.0, 90.0, "left", "left"), "level": "low", "continues_into_next": True},
        {**_cue(90.0, 90.0, "left", "left"), "level": "low"},
    ]
    groups, info = align_sequence(cues, _two_left_techniques())
    assert groups[0] == (0, 0) and groups[-1][1] == 2
    assert info["unclear_boundary_indices"] == []


def test_a_movement_done_the_wrong_way_round_keeps_its_place() -> None:
    """The next movement's chamber faces the right way, but it is not this movement."""
    cues = [
        {**_cue(-90.0, 0.0, "left", "left"), "level": "middle"},  # the punch, to the other side
        {**_cue(90.0, -90.0, None, "left"), "level": "high", "continues_into_next": True},
        {**_cue(90.0, 90.0, "right", "right"), "level": "low"},
    ]
    movements = _two_left_techniques()
    movements[1].update(stance="right_ap_seogi", techniques=[{"technique_id": "arae_makki", "side": "right"}])
    groups, info = align_sequence(cues, movements)
    assert groups[0] == (0, 0) and groups[-1][1] == 2
    assert info["cue_checks"][0]["heading"]["status"] == "mismatch"


def test_the_last_movement_done_the_wrong_way_round_is_not_dropped() -> None:
    first = {**_cue(90.0, 0.0, "left", "left"), "level": "middle"}
    for level, found in (("low", 2), ("high", 1)):  # another height: moving about after the form
        groups, _info = align_sequence([first, {**_cue(-90.0, 90.0, "left", "left"), "level": level}], _two_left_techniques())
        assert len(groups) == found


def test_heading_reads_shoulders_then_hips() -> None:
    pose = np.repeat(_base_pose()[None], 10, axis=0)
    assert abs(heading_deg(pose, 5)) < 1e-6
    turned = np.stack([_rotate(frame, np.zeros(3), 90.0) for frame in pose])
    assert abs(heading_deg(turned, 5) - 90.0) < 1e-6
    turned[:, 5:7] = np.nan
    assert abs(heading_deg(turned, 5) - 90.0) < 1e-6


def test_automatic_timeline_is_provisional_and_validates() -> None:
    from pathlib import Path

    import pytest
    import yaml

    from src.poomsae_scoring.automatic_segmentation import build_segmentation_timeline
    from src.poomsae_scoring.contracts import ScoringContractError

    root = Path(__file__).resolve().parents[1]
    spec = yaml.safe_load((root / "config/scoring/poomsae/taegeuk_1_jang_v0_draft.yaml").read_text(encoding="utf-8"))
    report = {"frame_count": 100, "fps": 60.0, "segments": [{
        "sequence_index": 1, "movement_id": "M01", "start_frame": 10, "end_frame": 99,
        "anchors": {"preparation": 10, "turn": 20, "execution": 40, "fixation": 50},
        "confidence": 0.8, "direction_check": {"status": "match"},
    }]}
    binding = {"session_id": "s1", "run_id": "r1", "pose_file": "pose.json", "pose_file_sha256": "0" * 64}
    timeline = build_segmentation_timeline(report, spec, source_binding=binding, timeline_id="auto-1")
    assert timeline["label_source"] == "automatic" and timeline["status"] == "draft"
    assert timeline["segments"][0]["label_status"] == "provisional"
    assert timeline["coverage"]["recording_scope"] == "partial_sequence"
    report["segments"][0]["direction_check"] = {"status": "mismatch"}
    assert build_segmentation_timeline(report, spec, source_binding=binding, timeline_id="auto-1")["segments"][0]["label_status"] == "ambiguous"
    report["segments"][0]["movement_id"] = "M02"
    with pytest.raises(ScoringContractError):
        build_segmentation_timeline(report, spec, source_binding=binding, timeline_id="auto-1")


def test_profile_timeline_source_defaults_to_manual_and_is_validated(tmp_path) -> None:
    from pathlib import Path

    import pytest
    import yaml

    from src.poomsae_scoring.application import WorkflowError, _load_profile

    root = Path(__file__).resolve().parents[1]
    default = _load_profile(root / "config/scoring/profiles/poomsae1_trimmed.yaml")
    assert default["timeline_source"] == "automatic"
    payload = yaml.safe_load((root / "config/scoring/profiles/poomsae1_trimmed_manual.yaml").read_text(encoding="utf-8"))
    payload.pop("timeline_source")
    payload["profile_id"] = "legacy"
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(yaml.safe_dump(payload), encoding="utf-8")
    assert _load_profile(legacy)["timeline_source"] == "manual"
    payload["timeline_source"] = "guess"
    legacy.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(WorkflowError):
        _load_profile(legacy)


def test_synthetic_benchmark_full_form_and_flowing_movements() -> None:
    """Regression bench: all 18 movements, identities and key phases recovered."""
    from pathlib import Path

    import yaml

    from src.poomsae_scoring.segmentation_benchmark import SCENARIOS, run_scenario

    root = Path(__file__).resolve().parents[1]
    spec = yaml.safe_load((root / "config/scoring/poomsae/taegeuk_1_jang_v0_draft.yaml").read_text(encoding="utf-8"))
    for name in ("clean_full_form", "no_hold_between_movements", "stray_motion_before_form"):
        row = run_scenario(spec["movements"], next(item for item in SCENARIOS if item.name == name))
        assert row["identity_and_count_correct"], name
        assert row["detected_movements"] == 18, name
        events = row["events"]
        assert events["fixation"]["max_abs_frames"] <= 3, name
        assert events["execution"]["max_abs_frames"] <= 3, name
        assert events["kick_apex"]["max_abs_frames"] <= 4, name
        assert events["start"]["max_abs_frames"] <= 12, name
        assert events["turn"]["max_abs_frames"] <= 8, name


def _gap_report() -> dict:
    """M01, M02 and M04 found; M03 not."""
    def segment(index: int, start: int) -> dict:
        return {"sequence_index": index, "movement_id": f"M{index:02d}", "start_frame": start, "end_frame": start + 59,
                "anchors": {"preparation": start, "execution": start + 30, "fixation": start + 40},
                "confidence": 0.8, "direction_check": {"status": "match"}}
    return {"frame_count": 400, "fps": 60.0, "segments": [segment(1, 10), segment(2, 80), segment(4, 150)]}


def test_automatic_timeline_names_a_movement_that_was_not_found() -> None:
    from pathlib import Path

    import pytest
    import yaml

    from src.poomsae_scoring.automatic_segmentation import build_segmentation_timeline
    from src.poomsae_scoring.contracts import ScoringContractError, validate_movement_timeline

    root = Path(__file__).resolve().parents[1]
    spec = yaml.safe_load((root / "config/scoring/poomsae/taegeuk_1_jang_v0_draft.yaml").read_text(encoding="utf-8"))
    binding = {"session_id": "s1", "run_id": "r1", "pose_file": "pose.json", "pose_file_sha256": "0" * 64}
    report = _gap_report()
    report["segments"][2]["presence"] = {"status": "unclear", "margin_to_opposite": 1.0}
    report["segments"][1]["boundary_status"] = "unclear"
    timeline = build_segmentation_timeline(report, spec, source_binding=binding, timeline_id="auto-gap")
    coverage = timeline["coverage"]
    assert coverage["not_found_movement_ids"] == ["M03"]
    assert coverage["observed_movement_ids"] == ["M01", "M02", "M04"]
    assert coverage["missing_movement_ids"][0] == "M03" and coverage["recording_scope"] == "partial_sequence"
    assert "bulunamayan: M03." in coverage["source_end_reason"]
    assert [segment["sequence_index"] for segment in timeline["segments"]] == [1, 2, 4]
    # A movement whose presence is a close call is never a plain proposal.
    assert timeline["segments"][2]["label_status"] == "ambiguous"
    # Neither is one that may sit on its neighbour's motion.
    assert [segment["label_status"] for segment in timeline["segments"][:2]] == ["provisional", "ambiguous"]
    # A gap must be named; a cut-off end must not be.
    unnamed = {**timeline, "coverage": {key: value for key, value in coverage.items() if key != "not_found_movement_ids"}}
    with pytest.raises(ScoringContractError, match="not_found_movement_ids"):
        validate_movement_timeline(unnamed, spec)
    overstated = {**timeline, "coverage": {**coverage, "not_found_movement_ids": ["M03", "M05"]}}
    with pytest.raises(ScoringContractError, match="not_found_movement_ids"):
        validate_movement_timeline(overstated, spec)
    # sequence_index is the movement's place in the form, not in the list.
    renumbered = {**timeline, "segments": [{**segment, "sequence_index": index}
                                           for index, segment in enumerate(timeline["segments"], start=1)]}
    with pytest.raises(ScoringContractError, match="sequence_index"):
        validate_movement_timeline(renumbered, spec)
    # A recording that ends early still has no not-found list.
    report["segments"] = report["segments"][:2]
    prefix = build_segmentation_timeline(report, spec, source_binding=binding, timeline_id="auto-prefix")
    assert "not_found_movement_ids" not in prefix["coverage"]


def test_the_expected_count_is_not_the_found_count() -> None:
    """The two were the same number, so a skipped movement still read "17/17"."""
    from src.poomsae_scoring.automatic_segmentation import movements_in_span

    order = [f"M{index:02d}" for index in range(1, 19)]
    skipped = [item for item in order[:6] if item != "M03"]
    assert len(movements_in_span(order, skipped, "form_start")) == 6
    assert movements_in_span(order, order[1:6], "form_start") == order[:6]  # the first one is missing
    assert movements_in_span(order, order[6:10], "recording_starts_later") == order[6:10]
    assert movements_in_span(order, [], None) == []


def test_rules_of_a_movement_not_found_say_so() -> None:
    from src.poomsae_scoring.rule_events import REASON_LABELS
    from src.poomsae_scoring.technique_rules import _not_found

    result = {"rule_id": "X", "state": "not_in_recording", "reason": "movement_not_in_recording"}
    assert _not_found(result, True)["reason"] == "movement_not_found"
    assert _not_found(result, False)["reason"] == "movement_not_in_recording"
    measured = {"rule_id": "X", "state": "conforms", "reason": None}
    assert _not_found(measured, True) == measured
    assert "yapılmamış olabilir" in REASON_LABELS["movement_not_found"]


def test_a_skipped_movement_is_not_found_and_a_full_form_has_none() -> None:
    """Synthetic athlete: leaving out an arm technique or a kick movement is reported."""
    from pathlib import Path

    import yaml

    from src.poomsae_scoring.segmentation_benchmark import SCENARIOS
    from src.poomsae_scoring.synthetic_performance import generate_performance

    root = Path(__file__).resolve().parents[1]
    movements = yaml.safe_load(
        (root / "config/scoring/poomsae/taegeuk_1_jang_v0_draft.yaml").read_text(encoding="utf-8"))["movements"]
    clean = next(item for item in SCENARIOS if item.name == "clean_full_form")
    flowing = next(item for item in SCENARIOS if item.name == "no_hold_between_movements")
    for scenario, skipped in ((clean, "M05"), (clean, "M13"), (flowing, None)):
        performed = [movement for movement in movements if movement["movement_id"] != skipped]
        data = generate_performance(performed, scenario)
        result = detect_automatic_segments(data["points"], fps=data["fps"], movements=movements, quality=data["quality"])
        assert [segment["movement_id"] for segment in result["segments"]] == [row["movement_id"] for row in data["truth"]]
        states = {key: row["status"] for key, row in result["movement_presence"].items()}
        assert [key for key, state in states.items() if state != "performed"] == ([skipped] if skipped else [])
        if skipped:
            assert states[skipped] == "not_found"
            # The movements around the gap keep their own technique completion.
            truth = {row["movement_id"]: row["fixation"] for row in data["truth"]}
            assert all(abs(segment["anchors"]["fixation"] - truth[segment["movement_id"]]) <= 3
                       for segment in result["segments"])
            index = int(skipped[1:])
            assert [segment["sequence_index"] for segment in result["segments"]][index - 2:index] == [index - 1, index + 1]


def test_review_page_lists_a_not_found_and_an_unclear_movement() -> None:
    from src.poomsae_scoring.review_report import _automatic_segmentation_html

    report = {**_gap_report(), "summary": {"selected_movement_count": 3, "expected_movement_count": 4},
              "reference_comparison": {"movements": []},
              "movement_presence": {"M01": {"status": "performed"}, "M02": {"status": "unclear"},
                                    "M03": {"status": "not_found"}, "M04": {"status": "performed"}}}
    report["segments"][0]["boundary_status"] = "unclear"
    _stat, section = _automatic_segmentation_html(report, 60.0)
    assert "M02 · yapılıp yapılmadığı belirsiz" in section
    assert "M01 · yeri şüpheli" in section and "M04 · yeri" not in section
    assert section.index("<code>M02") < section.index("<code>M03") < section.index("<code>M04")
    assert "Bulunamadı: yapılmamış olabilir" in section


def _dropout_form(**changes):
    from dataclasses import replace
    from pathlib import Path

    import yaml

    from src.poomsae_scoring.segmentation_benchmark import SCENARIOS
    from src.poomsae_scoring.synthetic_performance import generate_performance

    root = Path(__file__).resolve().parents[1]
    spec = yaml.safe_load((root / "config/scoring/poomsae/taegeuk_1_jang_v0_draft.yaml").read_text(encoding="utf-8"))
    scenario = replace(next(item for item in SCENARIOS if item.name == "noise_and_dropout"), **changes)
    return spec, generate_performance(spec["movements"], scenario)


def test_one_ankle_point_read_far_too_low_does_not_hide_the_form() -> None:
    """From the lowest sample on, that foot was in the air all the time: 1 of 18 movements was found."""
    from src.poomsae_scoring.movement_phases import raised_foot

    spec, data = _dropout_form(seed=11, dropout_ratio=0.0, noise_m=0.01)
    points = np.array(data["points"])
    points[int(data["truth"][3]["fixation"]) + 25, 15, 2] -= 0.5
    truth = {row["movement_id"]: row["fixation"] for row in data["truth"]}
    result = detect_automatic_segments(points, fps=data["fps"], movements=spec["movements"], quality=data["quality"])
    assert [segment["movement_id"] for segment in result["segments"]] == list(truth)
    assert max(abs(segment["anchors"]["fixation"] - truth[segment["movement_id"]]) for segment in result["segments"]) <= 10
    kick = next(row for row in data["truth"] if row["movement_id"] == "M14")
    assert raised_foot(points, int(kick["kick_execution"]), int(kick["landing"])) == "right"  # a kick is still one
    assert raised_foot(points, 0, 40) is None


def test_points_lost_in_the_strike_do_not_end_the_technique_at_its_chamber() -> None:
    """M07 of this form ended 24.5 frames early: its points vanish for a moment mid-strike."""
    spec, data = _dropout_form(seed=5)
    result = detect_automatic_segments(data["points"], fps=data["fps"], movements=spec["movements"], quality=data["quality"])
    truth = {row["movement_id"]: row["fixation"] for row in data["truth"]}
    assert max(abs(s["anchors"]["fixation"] - truth[s["movement_id"]]) for s in result["segments"]) <= 5


def test_an_end_moment_hidden_by_lost_points_is_said_to_be_unseen() -> None:
    from src.poomsae_scoring.automatic_segmentation import build_segmentation_timeline

    spec, data = _dropout_form(seed=1, dropout_ratio=0.0, noise_m=0.0, movement_count=4)
    quality = {key: np.array(value) if isinstance(value, np.ndarray) else value for key, value in data["quality"].items()}
    end = int(next(row for row in data["truth"] if row["movement_id"] == "M02")["fixation"])
    quality["reliability_valid_mask"][end - 6:end + 2, [9, 10]] = False
    result = detect_automatic_segments(data["points"], fps=data["fps"], movements=spec["movements"], quality=quality)
    status = {segment["movement_id"]: segment["end_moment"]["status"] for segment in result["segments"]}
    assert status == {"M01": "seen", "M02": "not_seen", "M03": "seen", "M04": "seen"}
    report = {"frame_count": len(data["points"]), "fps": data["fps"], "segments": result["segments"]}
    binding = {"session_id": "s1", "run_id": "r1", "pose_file": "pose.json", "pose_file_sha256": "0" * 64}
    timeline = build_segmentation_timeline(report, spec, source_binding=binding, timeline_id="auto-unseen")
    by_id = {segment["movement_id"]: segment for segment in timeline["segments"]}
    assert by_id["M02"]["end_moment"] == "not_seen" and by_id["M02"]["label_status"] == "ambiguous"
    assert "end_moment" not in by_id["M01"]


def test_hands_in_view_that_never_stop_are_not_called_lost_points() -> None:
    from src.poomsae_scoring.fixation import prepare_fixation_signals
    from src.poomsae_scoring.movement_phases import end_moment_evidence

    _spec, data = _dropout_form(seed=1, dropout_ratio=0.0, noise_m=0.0, movement_count=2)
    lost = {key: np.array(value) if isinstance(value, np.ndarray) else value for key, value in data["quality"].items()}
    lost["reliability_valid_mask"][80:95, 9] = False
    found = [
        end_moment_evidence(prepare_fixation_signals(data["points"], data["fps"], quality=quality), data["points"], "left",
                            start=60, fixation=100, end=120, slowdown_observed=False)
        for quality in (data["quality"], lost)
    ]
    assert [(item["status"], item["reason"]) for item in found] == [
        ("not_clear", "slowdown_not_observed"), ("not_seen", "slowdown_not_observed")]


def test_a_hand_that_slows_down_without_stopping_makes_the_end_moment_uncertain() -> None:
    from src.poomsae_scoring.automatic_segmentation import build_automatic_segmentation_diagnostics, build_segmentation_timeline
    from src.poomsae_scoring.review_report import _unlabelled_segmentation_section

    spec, data = _dropout_form(seed=1, dropout_ratio=0.0, noise_m=0.0, movement_count=4)
    clean = detect_automatic_segments(data["points"], fps=data["fps"], movements=spec["movements"], quality=data["quality"])
    assert {segment["end_moment"]["range"]["timing"] for segment in clean["segments"]} == {"clear"}
    # Both hands keep drifting for 0.25 s after M02: slower than the limit, but they do not stop.
    end = int(next(row for row in data["truth"] if row["movement_id"] == "M02")["fixation"])
    points, frames = np.array(data["points"]), np.arange(len(data["points"]))
    drift = 0.8 * np.clip(frames - (end - 3), 0, 15) / data["fps"] * (1 - np.clip((frames - (end + 40)) / 20, 0, 1))
    points[:, [9, 10, *range(91, 133)], 2] += drift[:, None]
    payload = {**data["quality"], "keypoints_3d_world": points, "sample_fps": data["fps"]}
    report, _rows = build_automatic_segmentation_diagnostics(payload, spec)
    before = {segment["movement_id"]: segment["anchors"]["fixation"] for segment in clean["segments"]}
    after = {segment["movement_id"]: segment["anchors"]["fixation"] for segment in report["segments"]}
    assert abs(after["M02"] - before["M02"]) <= 1  # evidence only, the anchor stays
    assert report["summary"]["end_moment_uncertain_ids"] == ["M02"]
    reach = next(segment for segment in report["segments"] if segment["movement_id"] == "M02")["end_moment"]["range"]
    assert reach["earliest_frame"] <= after["M02"] and reach["latest_frame"] >= end + 10
    assert "bitiş anı belirsiz" in _unlabelled_segmentation_section(report, 4, 4, data["fps"])[1]
    timeline = build_segmentation_timeline(
        report, spec, source_binding={"session_id": "s1", "run_id": "r1", "pose_file": "pose.json", "pose_file_sha256": "0" * 64}, timeline_id="auto-1")
    assert {segment["movement_id"]: segment.get("end_moment_range") for segment in timeline["segments"]} == {
        "M01": None, "M02": [reach["earliest_frame"], reach["latest_frame"]], "M03": None, "M04": None}


def test_an_unseen_end_moment_cannot_be_confirmed() -> None:
    import pytest
    import yaml
    from pathlib import Path

    from src.poomsae_scoring.automatic_segmentation import build_segmentation_timeline
    from src.poomsae_scoring.contracts import ScoringContractError, validate_movement_timeline

    root = Path(__file__).resolve().parents[1]
    spec = yaml.safe_load((root / "config/scoring/poomsae/taegeuk_1_jang_v0_draft.yaml").read_text(encoding="utf-8"))
    binding = {"session_id": "s1", "run_id": "r1", "pose_file": "pose.json", "pose_file_sha256": "0" * 64}
    timeline = build_segmentation_timeline(_gap_report(), spec, source_binding=binding, timeline_id="auto-1")
    for change in ({"end_moment": "seen"}, {"end_moment": "not_seen", "label_status": "confirmed"}):
        timeline["segments"][0] = {**timeline["segments"][0], "label_status": "provisional", **change}
        with pytest.raises(ScoringContractError, match="end_moment"):
            validate_movement_timeline(timeline, spec)
    first = {key: value for key, value in timeline["segments"][0].items() if key != "end_moment"} | {"label_status": "provisional"}
    start, end = first["start_frame"], first["end_frame"]
    timeline["segments"][0] = {**first, "end_moment_range": [start, end]}
    validate_movement_timeline(timeline, spec)
    for change in ({"end_moment_range": [end, start]}, {"end_moment_range": [start]}, {"end_moment_range": [start, end + 1]},
                   {"end_moment_range": [start, end], "label_status": "confirmed"}, {"end_moment_range": [start, end], "end_moment": "not_clear"}):
        timeline["segments"][0] = {**first, **change}
        with pytest.raises(ScoringContractError, match="end_moment"):
            validate_movement_timeline(timeline, spec)


def test_an_episode_runs_on_through_lost_points_only_until_it_is_seen_to_slow() -> None:
    from src.poomsae_scoring.automatic_segmentation import _through_lost_points

    energy = np.full(40, 0.1)
    energy[5:15] = 1.0
    energy[15:18] = np.nan
    energy[18] = 1.0
    assert _through_lost_points([(5, 14)], energy, 0.5, 9) == [(5, 18)]
    energy[15:40] = np.nan  # never seen again: at most the allowed gap is bridged
    assert _through_lost_points([(5, 14)], energy, 0.5, 9) == [(5, 14)]
    seen = np.full(40, 0.1)
    seen[5:15] = 1.0
    assert _through_lost_points([(5, 14)], seen, 0.5, 9) == [(5, 14)]


def test_a_recording_that_starts_in_the_middle_is_named_from_where_it_starts() -> None:
    from src.poomsae_scoring.automatic_segmentation import build_segmentation_timeline

    spec, data = _dropout_form(seed=1, dropout_ratio=0.0, noise_m=0.01)
    movements = spec["movements"]
    binding = {"session_id": "s1", "run_id": "r1", "pose_file": "pose.json", "pose_file_sha256": "0" * 64}
    for index in (6, 12):  # no ready stance: the athlete still faces the way of the movement before
        cut = int(data["truth"][index]["start"]) - 8
        quality = {key: value[cut:] if isinstance(value, np.ndarray) and len(value) == len(data["points"]) else value
                   for key, value in data["quality"].items()}
        result = detect_automatic_segments(data["points"][cut:], fps=data["fps"], movements=movements, quality=quality)
        names = [row["movement_id"] for row in data["truth"][index:]]
        assert [segment["movement_id"] for segment in result["segments"]] == names
        assert result["selection"]["start_status"] == "recording_starts_later"
        report = {"frame_count": len(data["points"]) - cut, "fps": data["fps"], "segments": result["segments"],
                  "recording_start": result["selection"]["start_status"]}
        timeline = build_segmentation_timeline(report, spec, source_binding=binding, timeline_id="auto-late")
        assert f"Kayıt {names[0]} ile başlıyor." in timeline["coverage"]["source_end_reason"]
        assert "bulunamayan" not in timeline["coverage"]["source_end_reason"]
    # Two movements alone do not settle it: the stance before them is a technique, not ready.
    cut, last = int(data["truth"][2]["start"]) - 8, int(data["truth"][4]["start"]) - 4
    quality = {key: value[cut:last] if isinstance(value, np.ndarray) and len(value) == len(data["points"]) else value
               for key, value in data["quality"].items()}
    short = detect_automatic_segments(data["points"][cut:last], fps=data["fps"], movements=movements, quality=quality)
    assert short["selection"]["start_status"] in {"unclear", "recording_starts_later"}
    whole = detect_automatic_segments(data["points"], fps=data["fps"], movements=movements, quality=data["quality"])
    assert whole["selection"]["start_status"] == "form_start" and len(whole["segments"]) == 18


def test_a_movement_skipped_in_a_form_without_pauses_is_not_called_performed() -> None:
    """M05 skipped while M04 runs straight on into M06: the punch's chamber is no low block."""
    spec, data = _dropout_form(seed=1, dropout_ratio=0.0, noise_m=0.01, flow_after=(1, 3, 5, 9, 11), left_out=("M05",))
    result = detect_automatic_segments(data["points"], fps=data["fps"], movements=spec["movements"], quality=data["quality"])
    assert result["movement_presence"]["M05"]["status"] != "performed"
    assert [s["movement_id"] for s in result["segments"]] == [row["movement_id"] for row in data["truth"]]
    spec, data = _dropout_form(seed=1, dropout_ratio=0.0, noise_m=0.01, flow_after=(1, 3, 5, 9, 11))
    whole = detect_automatic_segments(data["points"], fps=data["fps"], movements=spec["movements"], quality=data["quality"])
    assert not [key for key, row in whole["movement_presence"].items() if row["status"] == "not_found"]


def test_hand_height_bands_read_a_low_block_and_a_punch() -> None:
    from src.poomsae_scoring.movement_phases import _hand_level, expected_cues

    pose = np.repeat(_base_pose()[None], 3, axis=0)
    pose[:, 9, 2] = 0.80   # left wrist at the thigh: hips 0.95, shoulders 1.45
    pose[:, 10, 2] = 1.30  # right wrist at the chest
    assert (_hand_level(pose, 1, "left"), _hand_level(pose, 1, "right")) == ("low", "middle")
    pose[:, 10, 2] = 1.17  # between the bands: not read
    assert _hand_level(pose, 1, "right") is None
    assert expected_cues({"techniques": [{"technique_id": "arae_makki", "side": "left"}]})["level"] == "low"

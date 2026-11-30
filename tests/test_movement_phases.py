from __future__ import annotations

import numpy as np

from src.poomsae_scoring.automatic_segmentation import detect_automatic_segments
from src.poomsae_scoring.movement_phases import (
    acceleration_onset,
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
    flat = np.asarray([1.0, 0.4, 0.2, 0.5, 1.5, 3.0, 2.0])
    assert acceleration_onset(flat, 0, 6)["onset_frame"] == 2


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

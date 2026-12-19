from copy import deepcopy
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from src.poomsae_scoring.contracts import ScoringContractError
from src.poomsae_scoring.end_moment_strips import (
    STRIP_JS, WINDOW_FRAMES, annotation_template, build_strip_html, compare_annotations, extract_strips,
    strip_binding, strip_windows, validate_annotation, wrist_track,
)
from src.poomsae_scoring.fixation_validation import build_fixation_benchmark


def _report(execution=40, fixation=52):
    return {
        "frame_count": 120, "fps": 60.0,
        "bindings": {"videos": {"cam": {"sha256": "b" * 64}}},
        "segments": [{
            "movement_id": "M01", "anchors": {"execution": execution, "fixation": fixation},
            "phase_evidence": {"execution": {"side": "left"}}, "technique_completion": {"last_hand": "right_hand"},
        }],
    }


def _label(binding, status="marked", start=50, end=50, reviewer="r1", round_id="tur-1"):
    return {**annotation_template(binding), "reviewer": reviewer, "annotation_round": round_id,
            "reviewed_at": "2026-12-19T00:00:00Z",
            "movements": [{"movement_id": "M01", "status": status, "start_frame": start, "end_frame": end, "note": ""}]}


def test_window_is_placed_from_the_strike_and_does_not_reveal_the_automatic_end():
    [window] = strip_windows(_report())
    assert (window["start_frame"], window["side"], window["placed_from"]) == (36, "left", "execution")
    assert window["end_frame"] - window["start_frame"] + 1 == WINDOW_FRAMES
    # Another automatic end moment gives the very same strip.
    assert strip_windows(_report(fixation=60)) == [window]
    binding = strip_binding(_report(), [window])
    page = build_strip_html(binding, [window], {"M01": {"cam": [f"M01/cam_{f:06d}.jpg" for f in range(36, 66)]}})
    assert "fixation" not in page and "technique_completion" not in page and 'data-frame="52"' in page


def test_strips_show_the_right_frames_around_the_hand(tmp_path):
    video = tmp_path / "cam.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 60, (400, 300))
    for frame in range(120):  # brightness encodes the frame number
        writer.write(np.full((300, 400, 3), 2 * frame, np.uint8))
    writer.release()
    csv = tmp_path / "points.csv"
    rows = [f"{f},cam,{j},{x},{y},0.9" for f in range(120) for j, x, y in ((7, 200, 100), (9, 200, 150))]
    csv.write_text("frame_idx,camera_id,joint_idx,x,y,score\n" + "\n".join(rows), encoding="utf-8")
    windows = strip_windows(_report())
    files = extract_strips({"cam": video}, wrist_track(csv, ["cam"], 120), windows, tmp_path / "strips")["M01"]["cam"]
    assert len(files) == WINDOW_FRAMES
    for frame, name in zip(range(36, 66), files, strict=True):
        image = cv2.imread(str(tmp_path / "strips" / name))
        assert image.shape[0] == image.shape[1]
        assert abs(float(np.median(image)) - 2 * frame) <= 2, name


def test_comparison_is_signed_and_respects_an_uncertain_range():
    report = _report()
    binding = strip_binding(report, strip_windows(report))
    result = compare_annotations(report, binding, [
        _label(binding), _label(binding, "uncertain", 51, 54, round_id="tur-2"), _label(binding, "not_visible", None, None, reviewer="r2")])
    assert [entry["movements"][0].get("signed_error_frames") for entry in result["rounds"]] == [2, 0, None]
    assert result["rounds"][2]["summary"]["compared"] == 0 and result["accuracy_claim_allowed"] is False
    assert result["agreement"][0]["kind"] == "intra_rater_repeatability" and result["agreement"][0]["max_gap_frames"] == 1
    assert result["agreement"][1]["kind"] == "inter_rater_agreement" and result["agreement"][1]["compared"] == 0
    json.dumps(result, allow_nan=False)
    with pytest.raises(ScoringContractError, match="unique pair"):
        compare_annotations(report, binding, [_label(binding), _label(binding)])


def test_labels_survive_a_moved_strip_but_not_another_recording():
    report = _report()
    label = _label(strip_binding(report, strip_windows(report)))
    moved = _report(execution=30, fixation=51)
    result = compare_annotations(moved, strip_binding(moved, strip_windows(moved)), [label])
    assert result["rounds"][0]["movements"][0]["signed_error_frames"] == 1
    other = _report()
    other["bindings"]["videos"]["cam"]["sha256"] = "c" * 64
    with pytest.raises(ScoringContractError, match="another recording"):
        compare_annotations(other, strip_binding(other, strip_windows(other)), [label])


@pytest.mark.parametrize(("status", "start", "end", "message"), [
    ("marked", 50, 51, "one frame"), ("marked", 10, 10, "outside its strip"), ("marked", None, None, "integers"),
    ("not_visible", 50, 50, "no frames"), ("sure", 50, 50, "status"),
])
def test_invalid_labels_are_refused(status, start, end, message):
    report = _report()
    binding = strip_binding(report, strip_windows(report))
    with pytest.raises(ScoringContractError, match=message):
        validate_annotation(_label(binding, status, start, end), binding)


def test_benchmark_reads_the_end_moment_the_rules_read():
    report = _report()
    report["fixation_candidates"] = [{"candidate_episode_id": 0, "peak_frame": 40, "completion_candidate_frame": 70,
                                      "fixation_frame": None, "hold_end_frame": None, "status": "not_observed"}]
    from src.poomsae_scoring.fixation_validation import annotation_template as full_template, recording_binding

    label = {**full_template(recording_binding(report)), "reviewer": "r", "athlete_id": "a", "session_id": "s",
             "reviewed_at": "x", "coverage_complete": True,
             "events": [{"event_id": "E", "kind": "completion", "start_frame": 52, "end_frame": 52, "note": ""}]}
    result = build_fixation_benchmark(report, [label], [0])
    assert result["completion_prediction_source"] == "movement_fixation_anchor"
    assert result["per_reviewer"][0]["metrics"]["completion"][0]["true_positives"] == 1
    legacy = deepcopy(report)
    legacy["segments"] = []
    result = build_fixation_benchmark(legacy, [label], [0])
    assert result["completion_prediction_source"] == "episode_motion_exit"
    assert result["per_reviewer"][0]["metrics"]["completion"][0]["true_positives"] == 0


def test_strip_script_is_valid_javascript(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "strip.js"
    script.write_text(STRIP_JS, encoding="utf-8")
    subprocess.run([node, "--check", str(script)], check=True, capture_output=True)

"""The scoring side from the 3D points to the report, with nothing replaced.

``synthetic_rule_results_60.csv`` and ``_30.csv`` hold every rule result of one synthetic form with six
deliberate errors and noise. A change that alters a result shows here, row by row. When the change is
wanted, write the files again and look at the difference in git:

    .\\.venv312\\Scripts\\python.exe -m tests.test_scoring_chain

This does not replace looking at the real recording after a change to a rule or to the movement finder:
made points have no hidden joints and none of a real camera's errors.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest

from src.pixel_limits import REFERENCE_ERROR_KEY
from src.poomsae_scoring import application, derive_athlete_local_direction_reference
from src.poomsae_scoring.automatic_segmentation import build_automatic_segmentation_diagnostics, build_segmentation_timeline
from src.poomsae_scoring.direction_reference import load_direction_reference_config
from src.poomsae_scoring.technique_rules import evaluate_technique_rules, load_technique_rules
from scripts.run_poomsae_scoring import _print_summary
from tests.ideal_athlete import PROFILE_PATH, ROOT, Ideal
from tests.output_checks import check_run_outputs
from tests.synthetic_recording import write_recording
from tests.test_rule_error_coverage import ERRORS

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CATALOGUE = ROOT / "config" / "scoring" / "technique_rules" / "taegeuk_1_technique_rules_v1.yaml"
FORM_ERRORS = ("AS-01", "AG-01", "AM-06", "G-12", "SQ-03", "AC-07")
COLUMNS = ("movement", "rule", "state", "reason", "limits", "value", "uncertainty")


def _form(ideal: Ideal) -> np.ndarray:
    points = ideal.points.copy()
    for rule_id in FORM_ERRORS:
        ERRORS[rule_id][1](ideal, points)
    # 10 mm of jitter through the 11-frame average every recorded pose passes.
    jitter = np.random.default_rng(5).normal(0.0, 0.010, points.shape)
    return points + np.apply_along_axis(lambda column: np.convolve(column, np.ones(11) / 11, mode="same"), 0, jitter)


def _rule_rows(ideal: Ideal, points: np.ndarray, step: int = 1, **quality: np.ndarray) -> list[dict[str, str]]:
    points = points[::step]
    shape = points.shape[:2]
    pose = {"keypoints_3d_world": points, "sample_fps": ideal.fps / step, "reliability_valid_mask": np.ones(shape, dtype=bool),
            "used_cameras": np.full(shape, 2), "reprojection_error": np.ones(shape), **quality}
    segmentation, _ = build_automatic_segmentation_diagnostics(pose, ideal.spec)
    timeline = build_segmentation_timeline(
        segmentation, ideal.spec, timeline_id="chain", source_binding=ideal.timeline["source_binding"])
    direction = derive_athlete_local_direction_reference(pose, ideal.spec, timeline, load_direction_reference_config(PROFILE_PATH))
    report = evaluate_technique_rules(
        pose, ideal.spec, timeline, load_technique_rules(CATALOGUE), direction_reference=direction["reference"], foot_length_m=ideal.foot)

    def number(value: float | None) -> str:
        return "" if value is None else f"{value:.4f}"

    # The limits are kept too: a limit can move without a result moving with it.
    return [dict(zip(COLUMNS, (
        section["movement_id"], row["rule_id"], row["state"], row["reason"] or "", " ".join(f"{item:g}" for item in row["limits"] or []),
        number(row["value"]), number(row["uncertainty"])), strict=True)) for section in report["sections"] for row in section["results"]]


@pytest.mark.parametrize("step", [1, 2])
def test_every_rule_result_of_the_made_form_is_unchanged(step: int) -> None:
    with (FIXTURES / f"synthetic_rule_results_{60 // step}.csv").open(encoding="utf-8", newline="") as stream:
        stored = list(csv.DictReader(stream))
    ideal = Ideal()
    rows = _rule_rows(ideal, _form(ideal), step)
    assert len(rows) == len(stored) == 502

    def same(first: str, second: str) -> bool:
        if not first or not second:
            return first == second
        return float(first) == pytest.approx(float(second), rel=1e-3, abs=1e-3)

    changed = [(old, new) for old, new in zip(stored, rows, strict=True)
               if any(old[key] != new[key] for key in COLUMNS[:5]) or not all(same(old[key], new[key]) for key in COLUMNS[5:])]
    assert not changed, f"{len(changed)} results changed, the first: {changed[:3]}"


def test_a_larger_picture_changes_no_rule_result() -> None:
    """The same errors of direction, filmed in 720p, in 1080p and in 4K (AD-102)."""
    ideal = Ideal()
    points = _form(ideal)[:ideal.segments["M04"]["end_frame"] + 1]
    # Up to just above the 8 px of the rules, so the limit removes some points.
    errors = np.random.default_rng(8).uniform(3.0, 8.2, points.shape[:2])
    small = _rule_rows(ideal, points, reprojection_error=errors)
    for ratio in (1.42, 2.85):
        assert _rule_rows(ideal, points, **{"reprojection_error": errors * ratio, REFERENCE_ERROR_KEY: errors}) == small
    measured = [sum(bool(row["value"]) for row in rows) for rows in (small, _rule_rows(ideal, points, reprojection_error=errors * 1.42))]
    assert measured[0] > 40 and measured[1] < measured[0] / 2  # read as plain pixels the 1080p recording is refused


def test_the_whole_workflow_runs_from_the_points_to_the_page(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """All stages of the one command: a short step in the second of three movements, the third with the other hand."""
    ideal = Ideal()
    points = ideal.points.copy()
    ERRORS["AS-01"][1](ideal, points)
    ideal.swap(points, ideal.whole("M03"), ((7, 8), (9, 10), *zip(range(91, 112), range(112, 133), strict=True)))
    points = points[:ideal.segments["M03"]["end_frame"] + 1]
    points = points + np.random.default_rng(0).normal(0.0, 0.001, points.shape)
    summary_path = application.run_workflow(
        profile_value=str(write_recording(tmp_path, points, ideal.foot)), process_video=False, requested_run_id="chain")
    run = summary_path.parents[1]

    def read(name: str) -> dict:
        return json.loads((run / name).read_text(encoding="utf-8"))

    assert read("run_state.json")["status"] == "completed"
    report = read("json/technique_rules_report.json")
    assert sum(len(section["results"]) for section in report["sections"]) == 502
    assert {"movement_id": "M02", "error_group": "as_01", "rule_ids": ["AS-01"]} in report["candidate_groups"]
    assert report["score"] is None and report["deductions"] == []
    assert read("json/decision_evidence_events.json")["frame_count"] == len(points)
    page = (run / "review" / "poomsae_scoring_review.html").read_text(encoding="utf-8")
    assert "AS-01" in page and "RULE-M02-as_01" in page
    athlete = (run / "review" / "sporcu_sonuc.html").read_text(encoding="utf-8")
    assert "2. hareket: ayaklar" in athlete and athlete.count("data:image/jpeg") >= 1
    # The short step has a computed example: on a video frame, from the side and from above, on both pages.
    stances = read("json/corrected_stances.json")
    example, = stances["examples"]
    assert (example["movement_id"], example["rule_id"], example["status"]) == ("M02", "AS-01", "drawn")
    assert [item["view"] for item in example["pictures"]] == ["frame", "side", "above"]
    for picture in example["pictures"]:
        assert (run / "review" / "corrected_stances" / picture["file"]).stat().st_size > 5000
        assert f'src="corrected_stances/{picture["file"]}"' in page
    assert example["sentences"][0] in athlete and example["sentences"][0] in page and stances["label"] in athlete
    # The page on which an expert marks the end moments without our results does not know it.
    assert "hesaplanmış" not in (run / "fixation_quality" / "blind_annotation.html").read_text(encoding="utf-8").lower()
    summary = read("json/poomsae_scoring_summary.json")
    assert summary["athlete_page"] == {"status": "written", "reason": None}
    # What was done wrongly as a whole reaches every output, not only the pages.
    finding, = report["form_findings"]
    assert (finding["kind"], finding["state"], finding["movement_ids"]) == ("wrong_hand", "candidate", ["M03"])
    assert summary["results"]["form_candidate_count"] == 1 and "öbür elle" in summary["results"]["form_findings"][0]["title"]
    with (run / "csv" / "form_findings.csv").open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.DictReader(stream)
    assert (row["movement_ids"], row["state"], int(row["start_frame"])) == ("M03", "candidate", finding["start_frame"])
    capsys.readouterr()
    _print_summary(summary, summary_path)
    said = capsys.readouterr().out
    total = len(report["candidate_groups"]) + 1
    assert f"Hata adayı olayı (uzman incelemesi, puan yok): {total}\n" in said and "hata adayı: M03 öbür elle yapılmış görünüyor" in said
    assert read("json/run_history_report.json")["current"]["metrics"]["form_candidate_count"] == 1
    for name in ("videos/poomsae_scoring_annotated.mp4", "videos/browser/cam_a_browser.mp4", "review/run_history.html", "csv/technique_rules.csv"):
        assert (run / name).stat().st_size > 1000, name
    check_run_outputs(run)


def main() -> None:
    ideal = Ideal()
    for step in (1, 2):
        text = io.StringIO()
        writer = csv.DictWriter(text, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(_rule_rows(ideal, _form(ideal), step))
        target = FIXTURES / f"synthetic_rule_results_{60 // step}.csv"
        target.write_text(text.getvalue(), encoding="utf-8", newline="\n")
        print(target)


if __name__ == "__main__":
    main()

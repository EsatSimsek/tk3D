"""The computed stance example: where it is made, what it must keep, and when it must stay away."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from copy import deepcopy
from html import unescape
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.poomsae_scoring import ScoringContractError, application
from src.poomsae_scoring.athlete_page import build_athlete_page
from src.poomsae_scoring.corrected_stance import (
    BONES, LABEL, LEG, OTHER, REASON_TEXT, SOLE, CorrectedStance, StanceTarget, _check, correct_stances, load_stance_targets,
)
from src.poomsae_scoring.corrected_stance_picture import draw_corrected_stance
from src.poomsae_scoring.review_report import _corrected_stance_rows, _technique_rules_html
from tests.ideal_athlete import ROOT, Ideal
from tests.test_athlete_page import CATALOGUE, RULES, TEXT, UNPLAIN
from tests.test_rule_error_coverage import ERRORS

TARGETS_PATH = RULES / "taegeuk_1_corrected_stance.yaml"
TARGETS = load_stance_targets(TARGETS_PATH, CATALOGUE)


@pytest.fixture(scope="module")
def ideal() -> Ideal:
    return Ideal()


def _direction(ideal: Ideal) -> dict[str, Any]:
    """The four directions of the made recording, read from where the athlete's ready stance faces."""
    right = np.median(ideal.points[ideal.ready(), 12] - ideal.points[ideal.ready(), 11], axis=0) * [1.0, 1.0, 0.0]
    right /= np.linalg.norm(right)
    forward = np.cross([0.0, 0.0, 1.0], right)
    return {"initial_forward_vector": forward, "initial_backward_vector": -forward, "initial_right_vector": right, "initial_left_vector": -right}


def _stepped(ideal: Ideal, movement: str, feet: float) -> np.ndarray:
    """One stance longer or shorter by this many foot lengths, both knees on the new leg lines."""
    points = ideal.points.copy()
    ideal.move_foot(points, ideal.whole(movement), ideal.lead(movement), forward=feet * ideal.foot)
    for side in OTHER:
        ideal.bend_knee(points, ideal.whole(movement), side, 0.03)
    return points


def _examples(
    ideal: Ideal, points: np.ndarray, *, targets: dict[str, StanceTarget] | None = None, report: dict[str, Any] | None = None,
    evaluate: Callable[[np.ndarray], dict[str, Any]] | None = None, direction: dict[str, Any] | None = None,
) -> list[CorrectedStance]:
    return correct_stances(
        points, report or ideal.report(CATALOGUE, points), ideal.spec, ideal.timeline, direction or _direction(ideal), targets or TARGETS,
        evaluate or (lambda moved: ideal.report(CATALOGUE, moved)))


@pytest.fixture(scope="module")
def short_front_stance(ideal: Ideal) -> tuple[np.ndarray, dict[str, Any]]:
    points = _stepped(ideal, "M05", -1.5)
    return points, ideal.report(CATALOGUE, points)


# --- the target ---------------------------------------------------------------------


def test_the_length_of_the_example_stands_in_one_file_with_its_source() -> None:
    assert set(TARGETS) == {"AS-01", "AG-01"}
    assert TARGETS["AS-01"].foot_lengths == 2.0  # not 1.29, the limit read from the error picture
    assert TARGETS["AG-01"].foot_lengths is None  # the catalogue's own range says it
    sources = {rule["id"]: rule["source"] for rule in CATALOGUE["rules"]}
    assert all(target.source == sources[rule_id] for rule_id, target in TARGETS.items())


@pytest.mark.parametrize("change, match", [
    (lambda rules: rules.update({"AG-05": rules["AS-01"]}), "AG-05 is no stance length rule"),
    (lambda rules: rules.update({"XX-01": rules["AS-01"]}), "XX-01 is no stance length rule"),
    (lambda rules: rules["AS-01"].update(source="B s.6"), "AS-01 names another source"),
    (lambda rules: rules["AS-01"].update(foot_lengths="nearest_limit"), "AS-01 does not fit the check mode picture"),
    (lambda rules: rules["AG-01"].update(foot_lengths=4.2), "AG-01 does not fit the check mode limit"),
    (lambda rules: rules["AS-01"].update(foot_lengths=1.29), "AS-01 must lie within"),
    (lambda rules: rules["AS-01"].pop("reading"), "AS-01 needs"),
])
def test_a_target_that_does_not_fit_the_catalogue_is_refused(tmp_path: Path, change: Callable[[dict], Any], match: str) -> None:
    data = yaml.safe_load(TARGETS_PATH.read_text(encoding="utf-8"))
    change(data["rules"])
    path = tmp_path / "targets.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ScoringContractError, match=match):
        load_stance_targets(path, CATALOGUE)


# --- the example --------------------------------------------------------------------


@pytest.mark.parametrize("movement, rule_id, feet, length", [
    ("M02", "AS-01", -1.2, 2.0), ("M02", "AS-01", 1.7, 2.0), ("M05", "AG-01", -1.5, 4.0), ("M05", "AG-01", 1.3, 4.5),
])
def test_the_example_keeps_the_body_and_ends_the_error(ideal: Ideal, movement: str, rule_id: str, feet: float, length: float) -> None:
    points = _stepped(ideal, movement, feet)
    before = points.copy()
    stance, = _examples(ideal, points)
    entry = stance.report
    assert (entry["movement_id"], entry["rule_id"], entry["status"], entry["reasons"]) == (movement, rule_id, "drawn", [])
    np.testing.assert_array_equal(points, before)
    # Read here without the rule code: how long the example is along the movement direction.
    lead = ideal.lead(movement)
    rear_point = SOLE[OTHER[lead]][0 if rule_id == "AG-01" else 1]
    reached = float((stance.example[SOLE[lead][1]] - stance.example[rear_point]) @ stance.forward) / ideal.foot
    assert reached == pytest.approx(length, abs=0.05)
    assert entry["checks"]["foot_lengths_after"] == pytest.approx(length, abs=0.01)
    assert entry["checks"]["state_after"] not in {"candidate", "deviation"} and entry["checks"]["new_errors"] == []
    for first, second in BONES:
        assert np.linalg.norm(stance.example[first] - stance.example[second]) == pytest.approx(
            np.linalg.norm(stance.measured[first] - stance.measured[second]), abs=1e-6)
    for side in OTHER:
        hip, knee, ankle = (stance.measured[joint] for joint in LEG[side])
        new_hip, new_knee, new_ankle = (stance.example[joint] for joint in LEG[side])
        assert np.linalg.norm(new_hip - new_ankle) == pytest.approx(np.linalg.norm(hip - ankle), abs=1e-6)  # the same bend
        assert (new_knee - new_hip) @ (new_ankle - new_hip) == pytest.approx((knee - hip) @ (ankle - hip), abs=1e-6)
    still = [LEG[OTHER[lead]][2], *SOLE[OTHER[lead]]]
    np.testing.assert_allclose(stance.example[still], stance.measured[still])
    np.testing.assert_allclose(stance.example[SOLE[lead], 2], stance.measured[SOLE[lead], 2])
    # The upper body goes along as one piece.
    way = stance.example[:11] - stance.measured[:11]
    np.testing.assert_allclose(way, np.broadcast_to(way[0], way.shape), atol=1e-9)


def test_the_words_give_the_distance_its_allowance_and_what_was_left(ideal: Ideal, short_front_stance) -> None:
    stance, = _examples(ideal, short_front_stance[0], report=short_front_stance[1])
    entry, words = stance.report, " ".join(stance.report["sentences"])
    shift = (4.0 - entry["measured_foot_lengths"]) * ideal.foot
    assert entry["foot_shift_m"] == pytest.approx(shift)
    assert f"yaklaşık {100 * shift:.0f} cm daha ileride" in words and "ölçüm payıyla" in words
    assert "Öndeki dizin bükülmesi ölçüldüğü gibi bırakıldı" in words and "en kısa duruştur (4 ayak boyu)" in words
    assert all(part in entry["label"] for part in ("ölçüm değil", "ideal duruş değil", "puan yok"))
    walking, = _examples(ideal, _stepped(ideal, "M02", -1.2))
    words = " ".join(walking.report["sentences"])
    assert "bir ayak boyu boşluk" in words
    assert walking.report["shift_to_limit_m"] < walking.report["foot_shift_m"]
    assert f"hata resmindeki ölçüden çıkmaya yaklaşık {100 * walking.report['shift_to_limit_m']:.0f} cm yeterdi" in words
    assert not UNPLAIN.search(words)


def test_only_a_certain_error_of_these_two_rules_gets_one(ideal: Ideal, short_front_stance) -> None:
    points, report = short_front_stance
    for state in ("boundary", "not_measurable", "measured_only", "conforms"):
        other = deepcopy(report)
        for section in other["sections"]:
            for row in section["results"]:
                if row["state"] == "candidate":
                    row["state"] = state
        assert _examples(ideal, points, report=other) == []
    wide = ideal.points.copy()
    ERRORS["AG-05"][1](ideal, wide)
    found = ideal.report(CATALOGUE, wide)
    assert any(row["state"] == "candidate" for section in found["sections"] for row in section["results"])
    assert _examples(ideal, wide, report=found) == []


def test_the_rule_results_are_not_touched(ideal: Ideal, short_front_stance) -> None:
    points, report = short_front_stance
    kept = json.dumps(report, sort_keys=True)
    _examples(ideal, points, report=report)
    assert json.dumps(report, sort_keys=True) == kept
    assert json.dumps(ideal.report(CATALOGUE, points), sort_keys=True) == kept


# --- no example ---------------------------------------------------------------------


def _reasons(stances: list[CorrectedStance]) -> list[str]:
    stance, = stances
    assert stance.report["status"] == "not_drawn" and stance.report["sentences"] == [] and stance.report["pictures"] == []
    json.dumps(stance.report, allow_nan=False)
    assert set(stance.report["reasons"]) <= set(REASON_TEXT)
    return stance.report["reasons"]


def test_an_unseen_leg_point_is_not_made_up(ideal: Ideal, short_front_stance) -> None:
    points, report = short_front_stance
    hidden = points.copy()
    hidden[ideal.segments["M05"]["anchors"]["fixation"], LEG["left"][1]] = np.nan
    assert _reasons(_examples(ideal, hidden, report=report)) == ["leg_points_missing"]


def test_without_a_direction_or_a_possible_body_there_is_no_example(ideal: Ideal, short_front_stance) -> None:
    points, report = short_front_stance
    nothing = correct_stances(points, report, ideal.spec, ideal.timeline, None, TARGETS, lambda moved: report)
    assert _reasons(nothing) == ["movement_direction_missing"]
    far = {"AG-01": StanceTarget(12.0, "test", "test")}
    reason, = _reasons(_examples(ideal, points, report=report, targets=far))
    assert reason in {"knees_cannot_keep_their_bend", "hips_move_further_than_the_foot"}


def test_what_the_rules_say_about_the_example_decides(ideal: Ideal, short_front_stance) -> None:
    points, report = short_front_stance

    def answers(**changes: dict[str, Any]) -> Callable[[np.ndarray], dict[str, Any]]:
        def evaluate(moved: np.ndarray) -> dict[str, Any]:
            result = ideal.report(CATALOGUE, moved)
            section = next(item for item in result["sections"] if item["movement_id"] == "M05")
            for row in section["results"]:
                row.update(changes.get(row["rule_id"].replace("-", "_"), {}))
            return result
        return evaluate

    for state in ("candidate", "deviation"):
        assert _reasons(_examples(ideal, points, report=report, evaluate=answers(AG_09={"state": state}))) == ["another_error_appeared"]
    assert _reasons(_examples(ideal, points, report=report, evaluate=answers(AG_01={"state": "candidate"}))) == ["rule_still_says_error"]
    assert _reasons(_examples(ideal, points, report=report, evaluate=answers(AG_01={"value": None}))) == ["target_not_reached"]
    assert _reasons(_examples(ideal, points, report=report, evaluate=answers(AG_01={"value": 3.9}))) == ["target_not_reached"]


def test_a_failed_calculation_is_said_and_stops_nothing(ideal: Ideal, short_front_stance) -> None:
    def fails(_moved: np.ndarray) -> dict[str, Any]:
        raise RuntimeError("no rules today")

    stances = _examples(ideal, short_front_stance[0], report=short_front_stance[1], evaluate=fails)
    assert _reasons(stances) == ["calculation_failed"] and "no rules today" in stances[0].report["detail"]


@pytest.mark.parametrize("change, reason", [
    (lambda body: body.__setitem__((slice(None), 13), body[:, 13] + [0.0, 0.0, 0.01]), "bone_length_changed"),
    (lambda body: body.__setitem__((slice(None), [17, 18, 19]), body[:, [17, 18, 19]] + [0.0, 0.0, 0.01]), "foot_left_the_floor"),
    (lambda body: body.__setitem__((slice(None), [11, 12]), body[:, [11, 12]] + [3.0, 3.0, 0.0]), "hips_outside_the_feet"),
    (lambda body: body.__setitem__((slice(None), 13), body[:, 15] + [0.3, 0.3, 0.02]), "impossible_joint_angle"),
])
def test_an_odd_body_is_not_shown(ideal: Ideal, short_front_stance, change: Callable[[np.ndarray], None], reason: str) -> None:
    points, report = short_front_stance
    stance, = _examples(ideal, points, report=report)
    section = next(item for item in report["sections"] if item["movement_id"] == "M05")
    row = next(item for item in section["results"] if item["rule_id"] == "AG-01")
    frame = section["fixation_frame"]
    moved = points.copy()
    moved[:] = stance.example
    still = np.broadcast_to(stance.measured, points.shape)
    after = ideal.report(CATALOGUE, points)
    _checks, reasons = _check(still, moved, frame, "left", stance.forward, section, row, 4.0, after)
    assert reason not in reasons
    change(moved)
    _checks, reasons = _check(still, moved, frame, "left", stance.forward, section, row, 4.0, after)
    assert reason in reasons


# --- pages --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def drawn(ideal: Ideal, short_front_stance, tmp_path_factory) -> tuple[dict[str, Any], Path]:
    """The report of the examples and its pictures; no camera, so none on a video frame."""
    folder = tmp_path_factory.mktemp("stances")
    stance, = _examples(ideal, short_front_stance[0], report=short_front_stance[1])
    stance.report["pictures"] = draw_corrected_stance(stance, folder, None, lambda camera, frame: None)
    assert [item["view"] for item in stance.report["pictures"]] == ["side", "above"]
    with pytest.raises(FileExistsError):
        draw_corrected_stance(stance, folder, None, lambda camera, frame: None)
    return {"schema_version": 1, "status": "written", "reason": None, "examples": [stance.report]}, folder


def _plain(page: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<style>.*?</style>|<script>.*?</script>", "", page, flags=re.S))).split())


def test_the_athlete_sees_it_under_the_error_it_belongs_to(ideal: Ideal, short_front_stance, drawn) -> None:
    report, (stances, folder) = short_front_stance[1], drawn
    without = build_athlete_page(report, ideal.timeline, ideal.spec, TEXT)
    page = build_athlete_page(report, ideal.timeline, ideal.spec, TEXT, corrected_stances=stances, corrected_stance_pictures=folder)
    card = next(item for item in re.findall(r"<article class=card>.*?</article>", page, re.S) if "class=example" in item)
    assert "5. hareket: ayaklar" in card and page.count("class=example>") == 1 and card.count("data:image/png") == 2
    words = _plain(card)
    assert LABEL in words and "ölçüldüğü gibi bırakıldı" in words and not UNPLAIN.search(re.sub(r"src='[^']*'", "", words))
    assert "arkada başka biri de görünebilir" in _plain(page)
    missing = deepcopy(stances)
    missing["examples"][0].update(status="not_drawn", reasons=["another_error_appeared"], sentences=[], pictures=[])
    for other in (missing, {"status": "failed", "reason": "x", "examples": []}, None):
        assert build_athlete_page(report, ideal.timeline, ideal.spec, TEXT, corrected_stances=other, corrected_stance_pictures=folder) == without


def test_the_review_report_shows_it_or_says_why_not(short_front_stance, drawn) -> None:
    report, (stances, _folder) = short_front_stance[1], drawn

    def page(given: dict[str, Any] | None, notice: str = "") -> str:
        return _technique_rules_html(report, {}, {}, _corrected_stance_rows(given, "corrected_stances"), notice)[1]

    shown = page(stances)
    row = re.search(r"<code>AG-01</code>.*?</tr><tr data-corrected-stance=\"AG-01\">(.*?)</tr>", shown, re.S)[1]  # right below its own row
    assert 'src="corrected_stances/M05_AG-01_above.png"' in row and LABEL in row and "B s.7" in row
    missing = deepcopy(stances)
    missing["examples"][0].update(status="not_drawn", reasons=["another_error_appeared"], detail=None)
    said = page(missing)
    assert "Duruş örneği çizilmedi: örnekte başka bir hata çıktı." in said and "<img" not in said
    assert "data-corrected-stance" not in page(None)


def test_examples_that_cannot_be_made_do_not_fail_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def fails(*_args: Any) -> None:
        raise application.WorkflowError("stage failed with exit code 1.")

    outputs = application._output_paths(tmp_path)
    outputs["corrected_stances"].parent.mkdir(parents=True)
    application._write_corrected_stances(fails, outputs, [])
    assert "DURUŞ ÖRNEKLERİ ÜRETİLEMEDİ" in capsys.readouterr().out
    written = json.loads(outputs["corrected_stances"].read_text(encoding="utf-8"))
    assert written["status"] == "failed" and written["examples"] == [] and "exit code 1" in written["reason"]


def test_nothing_the_expert_gets_or_is_compared_with_knows_the_example() -> None:
    """The expert answers blind: neither the form, its package nor the comparison may carry a trace."""
    files = [ROOT / "scripts" / name for name in ("compare_expert_form.py", "build_rule_catalogue_pdf.py", "build_fixation_quality_workspace.py", "run_technique_rules.py")]
    files += [ROOT / "src" / "poomsae_scoring" / name for name in ("expert_form.py", "fixation_annotation.py", "end_moment_strips.py", "technique_rules.py", "rule_events.py")]
    files += [path for path in RULES.glob("*.yaml") if path != TARGETS_PATH]
    for path in files:
        text = path.read_text(encoding="utf-8").lower()
        assert "corrected_stance" not in text and "hesaplanmış örnek" not in text, path.name

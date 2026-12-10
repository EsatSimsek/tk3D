"""Blind second reading of the guideline pictures: the page stays blind, the comparison is exact."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from scripts.picture_second_reading import build_page, report_markdown
from src.poomsae_scoring import ScoringContractError
from src.poomsae_scoring.picture_readings import load_picture_readings
from src.poomsae_scoring.picture_second_reading import (
    ANSWER_KIND,
    DIRECTIONS,
    compare_second_reading,
    public_item,
    second_reading_items,
)

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "config" / "scoring" / "technique_rules"
READINGS = RULES / "guideline_picture_readings.yaml"
GUIDE = RULES / "picture_second_reading.yaml"
RAW = yaml.safe_load(READINGS.read_text(encoding="utf-8"))["rules"]


@pytest.fixture(scope="module")
def items() -> list[dict]:
    return second_reading_items(READINGS, GUIDE)


def _answers(items: list[dict], *, reading: int = 0) -> dict:
    """Answers that repeat one first reading of every figure."""
    answers = {}
    for item in items:
        points = RAW[item["rule"]][item["side"]][item["first"][min(reading, len(item["first"]) - 1)]]["points"]
        answers[item["id"]] = {"points": {name: list(points[name]) for name in points if name not in DIRECTIONS}}
    return {"schema_version": 1, "kind": ANSWER_KIND, "reader": "test", "date": "2026-12-10", "items": answers}


def test_every_first_reading_belongs_to_exactly_one_figure(items: list[dict]) -> None:
    seen = {(item["rule"], item["side"], index) for item in items for index in item["first"]}
    expected = {
        (rule_id, side, index) for rule_id, entry in RAW.items() if entry["formula"] != "value"
        for side in ("correct", "low", "high") for index in range(len(entry.get(side) or []))
    }
    assert seen == expected
    assert sum(len(item["first"]) for item in items) == len(expected)
    # The two feet of one drawing are two figures: the outward direction differs.
    assert [item["hint"] for item in items if item["rule"] == "HZ-02" and item["side"] == "low"] == [
        "Resmin solundaki ayak izini okuyun.", "Resmin sağındaki ayak izini okuyun."]


def test_the_marking_page_never_sees_the_first_reading(items: list[dict]) -> None:
    from PIL import Image

    images = {page: Image.new("RGB", (1191, 1684), "white") for page in {item["page"] for item in items}}
    html = build_page(items, images, "test")
    data = json.loads(html.split("const DATA = ", 1)[1].split(";\nconst KEY", 1)[0])
    for shown in data["items"]:
        assert set(shown) == {"id", "rule", "page", "title", "side_label", "figure", "hint", "points", "crop", "image"}
        assert all(set(point) == {"name", "text", "mode"} for point in shown["points"])
    text = json.dumps([{key: value for key, value in shown.items() if key != "image"} for shown in data["items"]])
    for item in items:
        for index in item["first"]:
            for name, point in RAW[item["rule"]][item["side"]][index]["points"].items():
                if name not in DIRECTIONS:
                    assert json.dumps(point) not in text, (item["id"], name)
    for key in ("limits", "values", "first", "fixed", "margin"):
        assert f'"{key}":' not in text, key


def test_repeating_a_single_first_reading_gives_the_same_limits(items: list[dict]) -> None:
    report = compare_second_reading(READINGS, GUIDE, _answers(items))
    single = {item["rule"] for item in items if len(item["first"]) > 1}
    for rule in report["rules"]:
        if rule["status"] == "not_marked":
            assert rule["rule"] in {"AS-01", "AG-05"}
        elif rule["rule"] not in single:
            assert rule["status"] == "same", rule
            assert rule["correct_inside_first"] and rule["correct_inside_second"] is not False
    assert all(row["difference"] == 0.0 for row in report["figures"])


def test_a_moved_point_changes_the_limit_and_is_reported(items: list[dict]) -> None:
    answers = _answers(items)
    # The most lenient "too high" low block: move the fist far from the thigh.
    answers["items"]["AM-03-high-1"]["points"]["point"] = [900, 760]
    report = compare_second_reading(READINGS, GUIDE, answers)
    rule = next(rule for rule in report["rules"] if rule["rule"] == "AM-03")
    first = load_picture_readings(READINGS)["AM-03"]["limits"]
    assert rule["status"] == "different" and rule["step_change"][0] == 0 and rule["step_change"][1] > 0
    assert rule["first_limits"] == first  # nothing in the catalogue changes
    assert rule["combined_limits"][1] == rule["second_limits"][1]  # the more lenient of the two
    assert "Farklı" in report_markdown(report, {"AM-03": "test"})


def test_unread_figures_leave_the_rule_incomplete(items: list[dict]) -> None:
    answers = _answers(items)
    answers["items"]["AC-06-low-1"] = {"unreadable": True, "note": "diz görünmüyor"}
    del answers["items"]["AG-06-high-1"]
    report = compare_second_reading(READINGS, GUIDE, answers)
    states = {rule["rule"]: rule["status"] for rule in report["rules"]}
    assert states["AC-06"] == states["AG-06"] == "incomplete"
    notes = {row["id"]: row["note"] for row in report["figures"]}
    assert notes["AC-06-low-1"] == "okunamadı: diz görünmüyor" and notes["AG-06-high-1"] == "işaretlenmedi"


def test_only_the_coordinate_a_point_is_read_for_counts(items: list[dict]) -> None:
    answers = _answers(items)
    moved = deepcopy(answers)
    moved["items"]["EM-03-high-1"]["points"]["first"][1] += 40  # forehead: horizontal position only
    moved["items"]["MA-04-low-1"]["points"]["shoulder"][0] += 300  # shoulder: height only
    same = compare_second_reading(READINGS, GUIDE, answers)["figures"]
    assert compare_second_reading(READINGS, GUIDE, moved)["figures"] == same


@pytest.mark.parametrize(("change", "match"), [
    (lambda answers: answers["items"].update({"XX-01-low-1": {"unreadable": True}}), "unknown figures"),
    (lambda answers: answers["items"]["AG-06-low-1"]["points"].pop("top"), "points must be exactly"),
    (lambda answers: answers["items"]["AG-06-low-1"]["points"].update(top=[1, float("nan")]), "two finite numbers"),
    (lambda answers: answers.update(kind="other"), "not second reading answers"),
])
def test_answers_that_do_not_fit_are_refused(items: list[dict], change, match: str) -> None:
    answers = _answers(items)
    change(answers)
    with pytest.raises(ScoringContractError, match=match):
        compare_second_reading(READINGS, GUIDE, answers)


def test_the_guide_must_describe_exactly_the_marked_points(tmp_path: Path) -> None:
    guide = yaml.safe_load(GUIDE.read_text(encoding="utf-8"))
    guide["rules"]["AG-06"]["points"].pop("bottom")
    path = tmp_path / "guide.yaml"
    path.write_text(yaml.safe_dump(guide, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ScoringContractError, match="points differ"):
        second_reading_items(READINGS, path)
    assert public_item(second_reading_items(READINGS, GUIDE)[0])["id"] == "HZ-01-correct-1"

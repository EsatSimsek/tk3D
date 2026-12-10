"""The rule PDFs: their text must fit the catalogue and the form must stay blind."""

from __future__ import annotations

import inspect
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from scripts.build_rule_catalogue_pdf import (
    MODES,
    _Pdf,
    _technique_figure,
    build_form,
    build_rule_check,
    load_referee_text,
    referee_answers,
    referee_deduction,
    referee_system,
    describe_check,
    form_video_label,
    load_document_text,
    movement_levels,
    movement_row,
    question_numbers,
    rule_check_limit,
    turkish_lower,
)
from src.poomsae_scoring import ScoringContractError, load_poomsae_spec
from src.poomsae_scoring.technique_rules import load_technique_rules

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "config" / "scoring" / "technique_rules"
TEXT_PATH = RULES / "taegeuk_1_document_text.yaml"


@pytest.fixture(scope="module")
def spec() -> dict:
    return load_poomsae_spec(ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml")


@pytest.fixture(scope="module")
def catalogue() -> dict:
    return load_technique_rules(RULES / "taegeuk_1_technique_rules_v1.yaml")


@pytest.fixture(scope="module")
def text(spec: dict, catalogue: dict) -> dict:
    return load_document_text(TEXT_PATH, catalogue, spec)


def test_every_decision_that_needs_approval_is_asked(text: dict, catalogue: dict) -> None:
    numbers = question_numbers(text)
    for key, decision in catalogue["decisions"].items():
        if decision["status"] != "resolved" and key not in text["owner_decisions"]:
            assert key in numbers, key


def _without_k08(text: dict) -> None:
    text["general_questions"] = [item for item in text["general_questions"] if "K-08" not in item["topics"]]


def _without_head_limit(text: dict) -> None:
    text["general_questions"] = [item for item in text["general_questions"] if "G-12" not in item["topics"]]


def _without_timing_limit(text: dict) -> None:
    for item in text["picture_questions"]:
        item.pop("asks", None)


@pytest.mark.parametrize(("change", "match"), [
    (lambda text: text["findings"].pop("K-05"), "findings differ"),
    (lambda text: text["sections"].pop("EM"), "sections differ"),
    (lambda text: text["general_questions"].pop(1), "without an expert question.*K-02"),
    (_without_k08, "without an expert question.*K-08"),
    (_without_head_limit, "limits without an expert question.*G-12"),
    (_without_timing_limit, "limits without an expert question.*SQ-10"),
    (lambda text: text["picture_questions"][0].update(asks=["SQ-99"]), "unknown asked rules"),
    (lambda text: text["general_questions"][0]["topics"].append("K-99"), "unknown question topics"),
    (lambda text: text["picture_questions"][0]["rules"].append(["M06", "SQ-99"]), "unknown result rules"),
    (lambda text: text["picture_questions"][0]["pictures"][0].update(crop="face"), "unknown crops"),
    (lambda text: text.update(sources=[item for item in text["sources"] if item["id"] != "K"]), "unknown source codes"),
])
def test_text_that_no_longer_fits_the_catalogue_is_refused(
    tmp_path: Path, text: dict, catalogue: dict, spec: dict, change, match: str,
) -> None:
    changed = deepcopy(text)
    change(changed)
    path = tmp_path / "text.yaml"
    path.write_text(yaml.safe_dump(changed, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ScoringContractError, match=match):
        load_document_text(path, catalogue, spec)


def test_movement_cards_show_the_corrected_directions_and_the_punch_kind(spec: dict, catalogue: dict) -> None:
    levels = movement_levels(spec)
    rows = {
        item["movement_id"]: movement_row(item, levels[item["movement_id"]], catalogue) for item in spec["movements"]
    }
    # Written by hand from the Kukkiwon textbook (pp. 244-251).
    assert [rows[key]["direction"] for key in ("M01", "M03", "M05", "M07", "M08", "M09", "M10", "M13", "M15", "M17")] == [
        "Sola (Da1)", "Sağa (Ra1)", "İleri (Ga)", "Sağa (Ra2)", "Sağa (Ra2)", "Sola (Da2)", "Sola (Da2)",
        "Sola (Da3)", "Sağa (Ra3)", "Geri (Na)",
    ]
    kinds = {key: "bandae" if "bandae" in row["technique"] else "baro"
             for key, row in rows.items() if "jireugi" in row["technique"]}
    assert kinds == {"M02": "bandae", "M04": "bandae", "M06": "baro", "M08": "baro", "M10": "baro", "M12": "baro",
                     "M14": "bandae", "M16": "bandae", "M18": "bandae"}
    assert rows["M06"]["rules"] == "AG, JR (JR-10, JR-12 hariç), SQ-02, SQ-03"


def test_every_rule_says_what_the_system_does(catalogue: dict) -> None:
    for rule in catalogue["rules"]:
        label, _, detail = describe_check(rule)
        assert label == MODES[rule["check"]["mode"]][0]
        assert detail.startswith("Neden:" if rule["check"]["mode"] == "none" else "Ölçüm:"), rule["id"]
        assert "_" not in detail, rule["id"]  # no untranslated code


def test_the_expert_form_cannot_show_a_system_result(text: dict) -> None:
    assert "report" not in inspect.signature(build_form).parameters
    source = inspect.getsource(build_form)
    for key in ("note", "rules", "findings"):
        assert f'["{key}"]' not in source, key
    asked = " ".join(
        str(value) for item in text["picture_questions"] for key, value in item.items() if key in {"title", "question"}
    ) + " ".join(item["question"] for item in text["general_questions"])
    assert "±" not in asked and "M06/M12" not in asked
    # The limits the project set itself are asked open, so the system's numbers cannot steer the answer.
    for number in ("160", "35°", "45°", "15°", "8 cm", "0,2", "90°"):
        assert number not in asked, number


def test_form_videos_show_the_time_written_under_the_form_pictures() -> None:
    assert form_video_label("Kamera 1", 221, 60.0) == "Kamera 1  3,68 sn"
    assert form_video_label("Kamera 2", 0, 60.0) == "Kamera 2  0,00 sn"


def test_turkish_lower_case() -> None:
    assert turkish_lower("İleri, SINIR") == "ileri, sınır"


REFEREE_PATH = RULES / "taegeuk_1_referee_text.yaml"


def test_the_referee_form_lists_every_measured_rule_with_its_deduction_and_limit(
    text: dict, catalogue: dict, spec: dict,
) -> None:
    referee = load_referee_text(REFEREE_PATH, catalogue)
    assert set(inspect.signature(build_rule_check).parameters) == {"pdf", "text", "catalogue", "spec", "referee"}
    story = build_rule_check(_Pdf(), text, catalogue, spec, referee)
    assert len(story) > len(referee["rules"])
    rules = {rule["id"]: rule for rule in catalogue["rules"]}
    measured = {key for key, rule in rules.items() if rule["check"]["mode"] != "none"}
    assert set(referee["rules"]) == measured  # nothing the system cannot measure
    # The deduction follows the source; a rule's own wording overrides it.
    assert referee_deduction(rules["AS-03"], referee).startswith("−0,1")
    assert referee_deduction(rules["G-05"], referee).startswith("−0,3")
    assert referee_deduction(rules["SQ-10"], referee).startswith("Kesinti yok")
    assert referee_deduction(rules["JR-10"], referee).startswith("−0,3 sayılabilir")
    # The system line carries the number the code uses, not the description.
    assert "Sınır: en çok 0,2 sn" in referee_system(rules["SQ-10"])
    assert "Sınır: 1,29 … 3,07 ayak boyu" in referee_system(rules["AS-01"])
    assert referee_system(rules["JR-02"]).startswith("Yalnız ölçer")
    assert rule_check_limit(rules["AM-05"]) == "%−30 … %35 (resimden)"


def test_referee_text_that_misses_a_rule_is_refused(tmp_path: Path, catalogue: dict) -> None:
    referee = yaml.safe_load(REFEREE_PATH.read_text(encoding="utf-8"))
    del referee["rules"]["JR-02"]
    path = tmp_path / "referee.yaml"
    path.write_text(yaml.safe_dump(referee, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ScoringContractError, match="referee text rules differ.*JR-02"):
        load_referee_text(path, catalogue)


def test_every_figure_named_in_the_referee_text_can_be_drawn() -> None:
    from reportlab.graphics.shapes import String
    from reportlab.pdfbase.pdfmetrics import stringWidth

    referee = yaml.safe_load(REFEREE_PATH.read_text(encoding="utf-8"))
    figures = {info["figure"] for info in referee["sections"].values() if info.get("figure")}
    assert {"jireugi", "arae_makki", "momtong_an_makki", "eolgul_makki", "ap_chagi"} <= figures
    pdf = _Pdf()
    for kind in figures - {"naranhi", "ap_seogi", "ap_gubi", "sequence"}:
        drawing = _technique_figure(pdf, kind)
        assert drawing.height > 0 and drawing.contents, kind
        for shape in drawing.contents:  # every label stays inside the drawing, which fits the section box
            if isinstance(shape, String):
                width = stringWidth(shape.text, shape.fontName, shape.fontSize)
                left = shape.x - {"start": 0, "middle": width / 2, "end": width}[shape.textAnchor]
                assert 0 <= left and left + width <= drawing.width, (kind, shape.text)
                assert shape.y + shape.fontSize <= drawing.height, (kind, shape.text)
    with pytest.raises(ValueError, match="no technique figure"):
        _technique_figure(pdf, "dwit_chagi")


def test_each_rule_asks_the_rule_the_deduction_and_its_limit_separately(catalogue: dict) -> None:
    rules = {rule["id"]: rule for rule in catalogue["rules"]}
    labels = {key: [label for label, _, _ in referee_answers(rule)] for key, rule in rules.items()}
    assert labels["AS-03"] == ["Kural", "Kesinti", "Sınır (en çok 30°)"]
    assert labels["SQ-10"][2] == "Sınır (en çok 0,2 sn)"
    assert labels["JR-02"][2] == "Hata sınırı gerekir mi?"  # no tolerance in the source: the referee may give one
    open_limit = dict((label, options) for label, options, _ in referee_answers(rules["JR-02"]))
    assert open_limit["Hata sınırı gerekir mi?"] == ["Hayır", "Evet, sınır (%):"]  # in the system's unit
    assert dict((label, options) for label, options, _ in referee_answers(rules["G-11"]))[
        "Hata sınırı gerekir mi?"][1] == "Evet, sınır (cm):"
    assert labels["G-02"] == ["Kural", "Kesinti"]  # a sign (the wrist inside its zone) is no limit to judge
    assert labels["G-06"][2] == "Sınır (en çok 45°)"  # a detection with a real tolerance shows it
    assert labels["SQ-03"][2] == "Sınır (en çok 15 cm)"
    assert "Sınır: en çok 5 cm" in referee_system(rules["AG-04"])
    assert "Sınır" not in referee_system(rules["JR-10"])
    deductions = dict((label, options) for label, options, _ in referee_answers(rules["AS-03"]))["Kesinti"]
    assert deductions == ["Yok", "−0,1", "−0,3", "Diğer:"]

"""The rule PDFs: their text must fit the catalogue and the form must stay blind."""

from __future__ import annotations

import inspect
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from scripts.build_rule_catalogue_pdf import (
    MODES,
    build_form,
    describe_check,
    load_document_text,
    movement_levels,
    movement_row,
    question_numbers,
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


@pytest.mark.parametrize(("change", "match"), [
    (lambda text: text["findings"].pop("K-05"), "findings differ"),
    (lambda text: text["sections"].pop("EM"), "sections differ"),
    (lambda text: text["general_questions"].pop(1), "without an expert question.*K-02"),
    (_without_k08, "without an expert question.*K-08"),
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


def test_turkish_lower_case() -> None:
    assert turkish_lower("İleri, SINIR") == "ileri, sınır"

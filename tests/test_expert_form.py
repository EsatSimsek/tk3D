"""The returned expert form against the rule results. Every answer here is made up."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts import compare_expert_form as cli
from src.poomsae_scoring import ScoringContractError, load_poomsae_spec
from src.poomsae_scoring.expert_form import blank_answers, compare_expert_form, exact_interval, load_form_comparison, rule_applies
from src.poomsae_scoring.technique_rules import load_technique_rules

CATALOGUE = load_technique_rules(cli.CATALOGUE)
SPEC = load_poomsae_spec(cli.SPEC)
MAPPING = load_form_comparison(cli.COMPARISON, CATALOGUE, SPEC)
TEXT = yaml.safe_load(cli.DOCUMENT_TEXT.read_text(encoding="utf-8"))
MOVEMENTS = {movement["movement_id"]: movement for movement in SPEC["movements"]}
FLAGS = {("M01", "AS-01"): "candidate", ("M05", "AG-01"): "candidate", ("M06", "G-03"): "candidate", ("M06", "SQ-03"): "candidate",
         ("M03", "AM-06"): "deviation", ("M02", "SQ-10"): "boundary", ("M01", "SQ-02"): "conforms", ("M01", "G-06"): "conforms",
         ("M03", "G-06"): "conforms", ("M04", "G-03"): "conforms"}


def _report(flags: dict[tuple[str, str], str] | None = None) -> dict[str, Any]:
    flags = FLAGS if flags is None else flags
    sections = [{"movement_id": movement_id, "results": [
        {"rule_id": rule["id"], "error_group": rule["error_group"], "state": flags.get((movement_id, rule["id"]), "measured_only")}
        for rule in CATALOGUE["rules"] if rule_applies(rule, movement_id, MOVEMENTS)
    ]} for movement_id in ("READY", *MOVEMENTS)]
    return {"catalogue": {"version": CATALOGUE["version"]}, "foot_length_range_m": [0.26, 0.28], "sections": sections}


@pytest.fixture
def answers() -> dict[str, Any]:
    empty = blank_answers(MAPPING)
    empty.update(ornek="evet", uzman={"kod": "ORNEK", "gorev": "hakem", "tarih": date(2027, 1, 5), "esas_kural": "güncel WT",
                                      "videolari_izledi": "evet", "sistemi_onceden_gordu": "hayır"},
                 geciren={"sistem_sonucunu_biliyor": "hayır"})
    return empty


def _compare(answers: dict[str, Any], report: dict[str, Any] | None = None) -> dict[str, Any]:
    return compare_expert_form(MAPPING, CATALOGUE, SPEC, report or _report(), answers)


def _a(answers: dict[str, Any], number: str, tick: str | None, *errors: tuple[str, Any], text: str | None = None) -> None:
    answers["A"][number] = {"isaret": tick, "metin": text or ("; ".join(words for words, _ in errors) or None),
                            "hatalar": [{"metin": words, "kurallar": rules} for words, rules in errors]}


def _c(answers: dict[str, Any], number: str, **values: Any) -> list[tuple[str, str]]:
    answers["C"][number]["metin"] = " ".join(str(value) for value in values.values())
    answers["C"][number]["yanitlar"].update(values)
    return [(row["rules"][0] if row["rules"] else "", row["outcome"]) for row in _compare(answers)["c"]
            if row["question"] == number and row["part"] in values]


def _outcomes(rows: list[dict[str, Any]], question: str) -> list[tuple[str | None, str]]:
    return [(row["group"], row["outcome"]) for row in rows if row["question"] == question]


def test_the_mapping_covers_the_form_and_was_written_for_it() -> None:
    assert MAPPING["form"]["edition"] == TEXT["form"]["edition"] and str(MAPPING["written"]) == "2026-12-29"
    assert list(MAPPING["section_a"].values()) == list(TEXT["blind_review"])
    assert list(MAPPING["section_b"]) == [f"B{number}" for number in range(1, len(TEXT["picture_questions"]) + 1)]
    for question, item in zip(MAPPING["section_b"].values(), TEXT["picture_questions"], strict=True):
        assert {rule for _, rule in question["pairs"]} <= {rule for _, rule in item["rules"]}
    assert list(MAPPING["section_c"]) == [f"C{number}" for number in range(1, len(TEXT["general_questions"]) + 1)]
    for parts, item in zip(MAPPING["section_c"].values(), TEXT["general_questions"], strict=True):
        asked = {topic for topic in item["topics"] if not topic.startswith("K-")}
        assert asked <= {rule for part in parts.values() for rule in part["rules"]}
    form = cli.ROOT / MAPPING["form"]["file"]
    if form.is_file():  # not in git
        assert hashlib.sha256(form.read_bytes()).hexdigest() == MAPPING["form"]["sha256"]


@pytest.mark.parametrize(("path", "value", "match"), [
    (("section_b", "B3", "pairs"), [["M02", "AM-06"]], "does not apply"),
    (("section_c", "C17", "a", "rules"), ["G-99"], "unknown rule"),
    (("section_c", "C17", "a", "unit"), "cm", "not measured in the unit"),
    (("section_c", "C17", "a", "checks"), [{"rules": ["G-12"], "side": "low"}], "no low limit"),
    (("section_c", "C2", "a", "outcome"), "good", "unknown outcome"),
])
def test_a_mapping_that_does_not_fit_the_catalogue_is_refused(tmp_path: Path, path: tuple[str, ...], value: Any, match: str) -> None:
    data = yaml.safe_load(cli.COMPARISON.read_text(encoding="utf-8"))
    entry = data
    for key in path[:-1]:
        entry = entry[key]
    entry[path[-1]] = value
    changed = tmp_path / "mapping.yaml"
    changed.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ScoringContractError, match=match):
        load_form_comparison(changed, CATALOGUE, SPEC)


def test_an_empty_form_is_neither_agreement_nor_conflict(answers: dict[str, Any]) -> None:
    report = _compare(answers)
    assert {row["outcome"] for row in report["a"] + report["b"] + report["c"]} == {"blank"}
    assert report["proposals"] == [] and report["score"] is None and report["changes_rules"] is False
    for count in report["summary"].values():
        assert count["agree"] == count["conflict"] == count["not_comparable"] == 0 and count["interval_95"] is None
    assert report["summary"]["system_events"]["blank"] == report["summary"]["system_events"]["total"] == 3


def test_section_a_agreement_conflict_and_silence(answers: dict[str, Any]) -> None:
    _a(answers, "A1", "hata var", ("Duruş kısa", ["AS-01"]), ("Yön yanlış", ["SQ-02"]), ("Bilek", ["G-12"]))
    _a(answers, "A3", "hata yok")
    _a(answers, "A4", "hata yok")
    _a(answers, "A5", "hata yok")
    _a(answers, "A6", "hata var", ("Kemer çözük", "yok"))
    report = _compare(answers)
    assert _outcomes(report["a"], "A1") == [("as_01", "both_error"), ("facing", "expert_only"), ("head_down", "system_measures_only")]
    assert _outcomes(report["a"], "A3") == [("am_06", "deviation_against_clear")]  # a deviation is no error
    assert _outcomes(report["a"], "A4") == [(None, "both_clear")]
    assert _outcomes(report["a"], "A5") == [("ag_01", "system_only_ticked")]
    assert _outcomes(report["a"], "A6") == [(None, "no_rule"), ("foot_placement", "system_only_unmentioned")]
    events, written = report["summary"]["system_events"], report["summary"]["expert_errors"]
    assert (events["total"], events["agree"], events["conflict"]) == (3, 1, 2)
    assert (written["total"], written["agree"], written["conflict"], written["not_comparable"]) == (4, 1, 1, 2)


def test_one_event_named_by_two_rules_or_twice_counts_once(answers: dict[str, Any]) -> None:
    _a(answers, "A6", "hata var", ("Öne adım", ["SQ-03"]), ("Duruş değişti", ["G-03"]))
    rows = _compare(answers)["a"]
    assert _outcomes(rows, "A6") == [("foot_placement", "both_error")]
    assert next(row for row in rows if row["question"] == "A6")["also"] == ["Duruş değişti"]


def test_unclear_text_stays_unclear_and_shields_the_unmentioned_event(answers: dict[str, Any]) -> None:
    _a(answers, "A1", "hata var", ("Olmamış", "belirsiz"))
    report = _compare(answers)
    assert _outcomes(report["a"], "A1") == [(None, "rule_unclear"), ("as_01", "may_be_unclear_error")]
    assert report["summary"]["system_events"]["conflict"] == 0
    assert report["a"][0]["text"] == "Olmamış"


@pytest.mark.parametrize(("tick", "errors", "text", "outcome"), [
    ("hata var", [], None, "incomplete"),
    (None, [], "Bir şey var", "incomplete"),
    ("anlaşılmıyor", [], None, "expert_undecided"),
    ("çelişkili", [], None, "self_conflict"),
    ("hata yok", [("Duruş kısa", ["AS-01"])], None, "self_conflict"),
    ("hata var", [("Duruş kısa", None)], None, "incomplete"),
])
def test_half_filled_and_contradicting_answers_decide_nothing(answers, tick, errors, text, outcome) -> None:
    _a(answers, "A1", tick, *errors, text=text)
    report = _compare(answers)
    outcomes = [value for _, value in _outcomes(report["a"], "A1")]
    assert outcomes[0] == outcome
    assert all(MAPPING["outcomes"][value]["class"] == "not_comparable" for value in outcomes)
    assert report["summary"]["system_events"]["total"] == 3


def test_an_error_written_under_another_movement_belongs_to_that_movement(answers: dict[str, Any]) -> None:
    _a(answers, "A2", "hata var", ("M05 kısa", ["AG-01"]), ("Başta dizler bükülü", ["HZ-03"]))
    answers["A"]["A2"]["hatalar"][0]["hareket"] = "M05"
    answers["A"]["A2"]["hatalar"][1]["hareket"] = "READY"
    rows = _compare(answers)["a"]
    assert [(row["movement"], row["outcome"]) for row in rows if row["question"] == "A2"] == [("M05", "both_error"), ("READY", "system_measures_only")]
    _a(answers, "A5", "hata yok")
    assert ("M05", "self_conflict") in [(row["movement"], row["outcome"]) for row in _compare(answers)["a"]]


def test_section_b_ticks(answers: dict[str, Any]) -> None:
    answers["B"]["B1"].update(isaret="hata", kesinti="-0,3")
    answers["B"]["B3"]["isaret"] = "doğru"
    answers["B"]["B4"].update(hatali=["M01", "M03"], metin="Baş dönük", kurallar={"M01": ["G-06"]})
    answers["B"]["B5"]["metin"] = "Bilemedim"
    rows = _compare(answers)["b"]
    assert _outcomes(rows, "B1") == [("foot_placement", "both_error")]
    assert _outcomes(rows, "B2") == [(None, "blank")]
    assert _outcomes(rows, "B3") == [("am_06", "deviation_against_clear")]
    by_movement = [(row["movement"], row["group"], row["outcome"]) for row in rows if row["question"] == "B4"]
    assert by_movement[0] == ("M01", "facing", "expert_only")
    assert ("M03", None, "rule_unclear") in by_movement  # two rules, none picked
    assert sum(movement == "M02" for movement, _, _ in by_movement) == 2
    assert _outcomes(rows, "B5") == [(None, "incomplete")]
    answers["B"]["B4"].update(hatali=["M01", "hiçbiri"], kurallar=None)
    assert {outcome for _, outcome in _outcomes(_compare(answers)["b"], "B4")} == {"self_conflict"}
    answers["B"]["B4"].update(hatali=["anlaşılmıyor"])
    assert {outcome for _, outcome in _outcomes(_compare(answers)["b"], "B4")} == {"expert_undecided"}


def test_different_answers_in_a_and_b_are_asked_again(answers: dict[str, Any]) -> None:
    _a(answers, "A6", "hata var", ("Adım attı", ["SQ-03"]))
    answers["B"]["B1"]["isaret"] = "doğru"
    report = _compare(answers)
    assert _outcomes(report["a"], "A6") == _outcomes(report["b"], "B1") == [("foot_placement", "self_conflict")]
    # Not written in A but called an error when asked: the prompted answer stands, the silence does not.
    _a(answers, "A6", "hata var", ("Kemer", "yok"))
    answers["B"]["B1"]["isaret"] = "hata"
    report = _compare(answers)
    assert ("foot_placement", "self_conflict") in _outcomes(report["a"], "A6")
    assert _outcomes(report["b"], "B1") == [("foot_placement", "both_error")]


def test_limits_are_compared_in_the_measure_of_the_rule(answers: dict[str, Any]) -> None:
    assert _c(answers, "C5", a=15, b=40) == [("HZ-03", "limit_same"), ("AS-04", "limit_same"), ("AG-09", "limit_expert_looser")]
    assert _c(answers, "C4", a=10, b="70") == [("AS-02", "limit_expert_stricter"), ("AG-02", "limit_expert_stricter"),
                                              ("AS-02", "limit_expert_looser"), ("AG-02", "limit_expert_looser")]
    assert _c(answers, "C3", a=[5, 10]) == [("AS-03", "limit_same"), ("AG-03", "limit_same")]
    assert _c(answers, "C3", a=[5, 40]) == [("AS-03", "answer_unclear"), ("AG-03", "answer_unclear")]
    # 4 cm of allowance is 0.15 of a 26 cm foot, not 4 feet.
    assert _c(answers, "C7", a="0,1") == [("AG-01", "limit_same")] * 2
    assert _c(answers, "C7", a="0,5") == [("AG-01", "limit_expert_looser")] * 2
    assert _c(answers, "C16", a=120) == [("AC-07", "limit_expert_stricter")]
    # The allowance of G-12 is wider than its limit: a small number proves nothing, a large one still differs.
    assert _c(answers, "C17", a=10) == [("G-12", "limit_not_distinguishable")]
    assert _c(answers, "C17", a=60) == [("G-12", "limit_expert_looser")]


def test_other_answers_in_c(answers: dict[str, Any]) -> None:
    assert _c(answers, "C11", a="hayır") == [("MA-05", "position_other")]
    assert _c(answers, "C11", a="evet") == [("MA-05", "position_same")]
    assert _c(answers, "C6", a=3, b="belirlenmedi") == [("AG-08", "no_system_limit"), ("AG-08", "not_set")]
    assert _c(answers, "C10", a=5, b="Belin arkasında") == [("AM-06", "different_measure"), ("", "text_only")]
    assert _c(answers, "C18", a="−0,1") == [("G-05", "deduction_only")]
    assert _c(answers, "C8", b="belirsiz") == [("HZ-06", "answer_unclear")]


def test_the_video_and_the_blind_order_matter(answers: dict[str, Any]) -> None:
    _a(answers, "A1", "hata var", ("Duruş kısa", ["AS-01"]))
    answers["B"]["B5"]["isaret"] = "doğru"
    answers["uzman"]["videolari_izledi"] = "hayır"
    report = _compare(answers)
    assert _outcomes(report["b"], "B5") == [("hand_after_feet", "video_not_watched")]
    assert _outcomes(report["a"], "A1") == [("as_01", "both_error")]
    answers["uzman"]["sistemi_onceden_gordu"] = None
    report = _compare(answers)
    assert report["summary"]["system_events"]["interval_95"] is None and "oran verilmedi" in " ".join(report["warnings"])
    answers["uzman"]["sistemi_onceden_gordu"] = "evet"
    report = _compare(answers)
    assert {row["outcome"] for row in report["a"] + report["b"]} == {"not_blind", "blank"}
    answers["uzman"]["tarih"] = date(2026, 12, 20)
    assert any("ölçüt yanıttan önce yazılmış sayılamaz" in item for item in _compare(answers)["warnings"])


def test_the_uncertainty_of_few_events() -> None:
    assert exact_interval(0, 0) is None
    assert exact_interval(4, 4) == [pytest.approx(0.398, abs=1e-3), 1.0]
    assert exact_interval(30, 30)[0] == pytest.approx(0.884, abs=1e-3)
    assert exact_interval(2, 4) == [pytest.approx(0.068, abs=1e-3), pytest.approx(0.932, abs=1e-3)]
    assert exact_interval(0, 4) == [0.0, pytest.approx(0.602, abs=1e-3)]


@pytest.mark.parametrize(("change", "match"), [
    (lambda a: a.pop("C"), "eksik alan: C"),
    (lambda a: a.update(form_sha256="0"), "başka bir form"),
    (lambda a: a.update(ornek="hayır"), "ad değil"),
    (lambda a: a["uzman"].update(kod="Ad Soyad"), "ORNEK olmalı"),
    (lambda a: a["uzman"].update(tarih="dün"), "YYYY-AA-GG"),
    (lambda a: a["A"].update(A7={}), "eksik alan: A7"),
    (lambda a: a["A"]["A1"].update(isaret="olabilir"), "geçersiz"),
    (lambda a: _a(a, "A1", "hata var", ("Duruş kısa", ["AS-99"])), "AS-99 diye bir kural yok"),
    (lambda a: _a(a, "A1", "hata var", ("Duruş kısa", ["AG-01"])), "bu hareketin kuralı değil"),
    (lambda a: _a(a, "A1", "hata var", ("Duruş kısa", ["AS-01", "AM-06"])), "ayrı yazın"),
    (lambda a: _a(a, "A1", "hata var", ("Duruş kısa", ["AS-01"]), text="Ayaklar yakın"), "aynen alınmalı"),
    (lambda a: a["A"]["A1"].update(hatalar=["Duruş kısa"]), "metin ve kurallar gerekli"),
    (lambda a: a["B"]["B4"].update(hatali="M01"), "listesi olmalı"),
    (lambda a: a["B"]["B4"].update(hatali=["M05"]), "listesi olmalı"),
    (lambda a: a["B"]["B1"].update(isaret="hata", kurallar=["AS-01"]), "seçilebilir"),
    (lambda a: a["B"]["B1"].update(isaret="doğru", kurallar=["SQ-03"]), "yalnız “hata” yanıtında"),
    (lambda a: a["C"]["C17"]["yanitlar"].update(a=10), "metni yazılmamış"),
    (lambda a: a["C"]["C17"].update(metin="on", yanitlar={"a": "on"}), "geçersiz"),
    (lambda a: a["C"]["C17"].update(metin="1500", yanitlar={"a": 1500}), "geçersiz"),
    (lambda a: a["C"]["C17"].update(metin="20-10", yanitlar={"a": [20, 10]}), "geçersiz"),
    (lambda a: a["C"]["C17"].update(metin="x", yanitlar={"a": float("nan")}), "geçersiz"),
    (lambda a: a["C"]["C11"].update(metin="belki", yanitlar={"a": "belki", "b": None, "c": None}), "geçersiz"),
    (lambda a: a["C"]["C12"].update(metin="aşağıda", yanitlar={"a": "yukarıda", "b": None}), "aynen alınmalı"),
])
def test_a_wrong_file_is_refused(answers: dict[str, Any], change, match: str) -> None:
    change(answers)
    with pytest.raises(ScoringContractError, match=match):
        _compare(answers)


def test_every_problem_is_named_at_once_and_a_real_code_is_accepted(answers: dict[str, Any]) -> None:
    real = deepcopy(answers)
    real.update(ornek="hayır")
    real["uzman"]["kod"] = "U1"
    assert _compare(real)["sample"] is False
    real["A"]["A1"]["isaret"] = "olabilir"
    real["A"]["A2"]["isaret"] = "belki"
    with pytest.raises(ScoringContractError, match=r"(?s)A1 isaret.*A2 isaret"):
        _compare(real)


def test_results_of_another_catalogue_are_refused(answers: dict[str, Any]) -> None:
    report = _report()
    report["catalogue"]["version"] = "0.1.0"
    with pytest.raises(ScoringContractError, match="catalogue 0.1.0"):
        _compare(answers, report)


def test_the_command_from_template_to_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "outputs"
    cli.main(["template", "--sample", "--output", str(out / "bos")], root=tmp_path)
    empty = yaml.safe_load((out / "bos" / "yanit_bos.yaml").read_text(encoding="utf-8"))
    assert empty == blank_answers(MAPPING)
    criterion = (out / "bos" / "olcut_ve_esleme.md").read_text(encoding="utf-8")
    rule_list = (out / "bos" / "kural_listesi.md").read_text(encoding="utf-8")
    assert criterion.count("Uzmana gösterilmez") == rule_list.count("Uzmana gösterilmez") == 1
    assert all(item["label"] in criterion for item in MAPPING["outcomes"].values())
    assert not any(label in rule_list for label in ("HATA ADAYI", "SINIRDA", "UYGUN"))  # the picker sees no result

    results = tmp_path / "run" / "json" / "technique_rules_report.json"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps(_report()), encoding="utf-8")
    sample = ["compare", "--answers", str(out / "bos" / "yanit_ornek.yaml"), "--technique-rules", str(results)]
    with pytest.raises(SystemExit, match="ornek"):
        cli.main([*sample, "--output", str(out / "rapor")], root=tmp_path)
    cli.main([*sample, "--output", str(out / "ornek_rapor")], root=tmp_path)
    page = (out / "ornek_rapor" / "karsilastirma.md").read_text(encoding="utf-8")
    assert page.startswith("# ÖRNEK, gerçek uzman yanıtı değildir")
    assert "%95 aralık" in page and "bu bir doğruluk oranı değildir" in page and "sabitlenen koşudan değil" in page
    saved = json.loads((out / "ornek_rapor" / "karsilastirma.json").read_text(encoding="utf-8"))
    assert saved["sample"] is True and saved["score"] is None and saved["provenance"]["fixed_run"] is False
    with pytest.raises(SystemExit, match="üzerine yazılmadı"):
        cli.main([*sample, "--output", str(out / "ornek_rapor")], root=tmp_path)


def test_answers_stay_below_outputs(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="altında tutulur"):
        cli.main(["template", "--output", str(tmp_path / "docs")], root=tmp_path)
    with pytest.raises(SystemExit, match="altında tutulur"):
        cli.main(["compare", "--answers", str(tmp_path / "yanit.yaml"), "--output", str(tmp_path / "outputs" / "x")], root=tmp_path)

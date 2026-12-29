"""Compare the returned expert form with the rule results, by a criterion written beforehand.

The criterion and the question-to-rule mapping are data
(``taegeuk_1_expert_form_comparison.yaml``). A person copies the paper answers into an
answer file and picks the rule each written error belongs to; nothing here reads a
meaning out of free text. The comparison gives no points and changes no rule: its only
result besides the comparison is a list of proposals.

Messages about the answer file are Turkish because the person filling it in reads them.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from scipy.stats import beta

from src.poomsae_scoring.contracts import ScoringContractError, load_yaml_mapping
from src.poomsae_scoring.technique_rules import rule_applies_to_movement

ANSWER_KIND = "tk3d_uzman_formu_yaniti"
SAMPLE_CODE = "ORNEK"
CLASSES = ("agree", "conflict", "not_comparable")
UNCLEAR, NO_RULE, NOT_SET = "belirsiz", "yok", "belirlenmedi"
CONFLICTING = "çelişkili"  # the paper has two ticks that exclude each other
TICKS_A = {"hata yok": "clear", "hata var": "error", "anlaşılmıyor": "undecided", CONFLICTING: "conflict"}
TICKS_B = {"doğru": "clear", "hata": "error", "anlaşılmıyor": "undecided", CONFLICTING: "conflict"}
READY = "READY"  # the expert may write about the ready stance, although no question asks about it
NONE_WRONG, CANNOT_TELL = "hiçbiri", "anlaşılmıyor"
UNIT_MAXIMUM = {"deg": 180.0, "cm": 200.0, "sec": 10.0, "foot_length": 10.0}
HEADER = {
    "kod": None, "gorev": ("hakem", "antrenör", "sporcu", "diğer"), "tarih": None,
    "esas_kural": ("güncel WT", "Türkiye Taekwondo Federasyonu", "diğer"),
    "videolari_izledi": ("evet", "hayır"), "sistemi_onceden_gordu": ("evet", "hayır"),
}
_STATUS_OUTCOME = {"undecided": "expert_undecided", "conflict": "self_conflict", "incomplete": "incomplete", "blank": "blank"}


def load_form_comparison(path: str | Path, catalogue: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Load criterion and mapping; refuse a mapping that no longer fits the catalogue."""
    data = load_yaml_mapping(Path(path), label="expert form comparison")
    keys = {"schema_version", "written", "form", "system", "criterion", "outcomes", "video_rules", "section_a", "section_b", "section_c"}
    if set(data) != keys or data["schema_version"] != 1 or not isinstance(data["written"], date):
        raise ScoringContractError(f"expert form comparison keys must be exactly {sorted(keys)}")
    rules = {rule["id"]: rule for rule in catalogue["rules"]}
    movements = {movement["movement_id"]: movement for movement in spec["movements"]}
    for key, outcome in data["outcomes"].items():
        if set(outcome) != {"class", "label", "action"} or outcome["class"] not in CLASSES:
            raise ScoringContractError(f"expert form outcome {key} is invalid")
    if set(data["video_rules"]) - set(rules) or set(data["section_a"].values()) - set(movements):
        raise ScoringContractError("expert form comparison names an unknown rule or movement")
    for number, question in data["section_b"].items():
        question.setdefault("pairs", [[m, rule] for m in question.get("movements", []) for rule in question.get("rules", [])])
        question.setdefault("parts", {})
        for movement_id, rule_id in question["pairs"]:
            if rule_id not in rules or not rule_applies_to_movement(rules[rule_id], movements[movement_id]):
                raise ScoringContractError(f"{number}: {rule_id} does not apply to {movement_id}")
    parts = [(f"{number}{key}", part) for number, group in data["section_c"].items() for key, part in group.items()]
    parts += [(f"{number} {key}", part) for number, question in data["section_b"].items() for key, part in question["parts"].items()]
    for label, part in parts:
        if "basis" in part:
            part["rules"] = [rule["id"] for rule in catalogue["rules"] if rule["basis"] == part["basis"]]
        if set(part["rules"]) - set(rules) or part["kind"] not in {"number", "choice", "text"}:
            raise ScoringContractError(f"{label}: unknown rule or kind")
        if part.get("outcome", "text_only") not in data["outcomes"]:
            raise ScoringContractError(f"{label}: unknown outcome")
        if part["kind"] == "number" and ("checks" in part) == ("outcome" in part):
            raise ScoringContractError(f"{label}: a number needs either checks or an outcome")
        if part["kind"] == "choice" and ("system" in part) == ("outcome" in part):
            raise ScoringContractError(f"{label}: a choice needs either the system's position or an outcome")
        for check in part.get("checks", []):
            for rule_id in check["rules"]:
                if rule_id not in part["rules"] or rules[rule_id]["check"]["unit"] != part["unit"]:
                    raise ScoringContractError(f"{label}: {rule_id} is not measured in the unit of the question")
                _limit(rules[rule_id], check["side"])
    return data


def rule_applies(rule: dict[str, Any], movement_id: str, movements: dict[str, dict[str, Any]]) -> bool:
    if movement_id == READY:
        return rule["applies_to"]["scope"] == "ready"
    return rule_applies_to_movement(rule, movements[movement_id])


def _limit(rule: dict[str, Any], side: str) -> float:
    check = rule["check"]
    sides = {"min": ("low",), "max": ("high",), "range": ("low", "high")}.get(check["operator"], ())
    if side not in sides:
        raise ScoringContractError(f"{rule['id']} has no {side} limit")
    return float(check["limits"][sides.index(side)])


def blank_answers(mapping: dict[str, Any]) -> dict[str, Any]:
    """The empty answer file as data; the script writes it with explanations."""
    return {
        "tur": ANSWER_KIND, "sema": 1, "form_sha256": mapping["form"]["sha256"], "ornek": "hayır",
        "uzman": dict.fromkeys(HEADER), "geciren": {"sistem_sonucunu_biliyor": None},
        "A": {number: {"isaret": None, "metin": None, "hatalar": []} for number in mapping["section_a"]},
        "B": {number: {("hatali" if "movements" in question else "isaret"): None, "kesinti": None, "metin": None, "kurallar": None,
                       **({"yanitlar": dict.fromkeys(question["parts"])} if question["parts"] else {})}
              for number, question in mapping["section_b"].items()},
        "C": {number: {"metin": None, "yanitlar": dict.fromkeys(parts)} for number, parts in mapping["section_c"].items()},
        "ek": None,
    }


def _plain(value: Any) -> str:
    return " ".join(str(value).split())


def _number(value: Any) -> float | None:
    if isinstance(value, str):
        value = value.strip().replace(",", ".").replace("−", "-")
        if not re.fullmatch(r"-?\d+(\.\d+)?", value):
            return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def validate_answers(answers: Any, mapping: dict[str, Any], catalogue: dict[str, Any], spec: dict[str, Any]) -> None:
    """Refuse a file that cannot be read safely, naming every problem at once.

    A blank, half-filled or self-contradicting *answer* is the expert's and is accepted.
    """
    problems: list[str] = []
    rules = {rule["id"]: rule for rule in catalogue["rules"]}
    movements = {movement["movement_id"]: movement for movement in spec["movements"]}

    def same_keys(found: Any, expected: Any, where: str) -> bool:
        if not isinstance(found, dict):
            problems.append(f"{where}: alanlar bekleniyordu")
            return False
        if set(found) != set(expected):
            problems.append(f"{where}: fazla ya da eksik alan: {', '.join(sorted(map(str, set(found) ^ set(expected))))}")
            return False
        return True

    def one_of(value: Any, allowed: Any, where: str) -> None:
        if value is not None and (not isinstance(value, str) or value not in allowed):
            problems.append(f"{where}: “{value}” geçersiz; şunlardan biri olmalı: {', '.join(allowed)}")

    def free_text(value: Any, where: str) -> None:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            problems.append(f"{where}: metin olmalı ya da boş (null) bırakılmalı")

    def quoted(value: Any, source: Any, where: str) -> None:
        if not isinstance(value, str) or not value.strip() or _plain(value) not in _plain(source or ""):
            problems.append(f"{where}: uzmanın metninden aynen alınmalı")

    def rule_choice(value: Any, movement_ids: list[str], where: str) -> None:
        if value in (None, UNCLEAR, NO_RULE):
            return
        if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
            problems.append(f"{where}: kural listesi, “{UNCLEAR}” ya da “{NO_RULE}” olmalı")
            return
        for rule_id in value:
            if rule_id not in rules:
                problems.append(f"{where}: {rule_id} diye bir kural yok")
            elif not all(rule_applies(rules[rule_id], item, movements) for item in movement_ids):
                problems.append(f"{where}: {rule_id} bu hareketin kuralı değil")

    def part_values(values: Any, parts: dict[str, Any], text: Any, where: str) -> None:
        if not same_keys(values, parts, f"{where} yanitlar"):
            return
        for key, part in parts.items():
            value, label = values[key], f"{where} {key}"
            if value is None:
                continue
            if text is None:
                problems.append(f"{label}: yanıt seçilmiş ama uzmanın metni yazılmamış")
            if value in (NOT_SET, UNCLEAR):
                continue
            if part["kind"] == "text":
                quoted(value, text, label)
            elif part["kind"] == "choice":
                one_of(value, part["options"], label)
            else:
                pair = value if isinstance(value, list) else [value, value]
                numbers = [_number(item) for item in pair]
                if len(pair) != 2 or None in numbers or not 0 <= numbers[0] <= numbers[1] <= UNIT_MAXIMUM[part["unit"]]:
                    problems.append(f"{label}: “{value}” geçersiz; 0 ile {UNIT_MAXIMUM[part['unit']]:g} arasında bir sayı, "
                                    f"[alt, üst], “{NOT_SET}” ya da “{UNCLEAR}” olmalı")

    empty = blank_answers(mapping)
    if not same_keys(answers, empty, "dosya"):
        raise ScoringContractError("Yanıt dosyası okunamadı:\n- " + "\n- ".join(problems))
    if answers["tur"] != ANSWER_KIND or answers["sema"] != 1:
        problems.append("dosya: bu bir uzman formu yanıt dosyası değil")
    if answers["form_sha256"] != mapping["form"]["sha256"]:
        problems.append("form_sha256: yanıt başka bir form için yazılmış")
    if answers["ornek"] not in ("evet", "hayır"):
        problems.append("ornek: “evet” ya da “hayır” olmalı")
    if same_keys(answers["uzman"], HEADER, "uzman"):
        code = answers["uzman"]["kod"]
        if answers["ornek"] == "evet" and code != SAMPLE_CODE:
            problems.append(f"uzman kod: örnek dosyada {SAMPLE_CODE} olmalı")
        if answers["ornek"] == "hayır" and not re.fullmatch(r"U\d{1,3}", str(code)):
            problems.append("uzman kod: ad değil, U1 gibi bir kod olmalı")
        for key, allowed in HEADER.items():
            if allowed:
                one_of(answers["uzman"][key], allowed, f"uzman {key}")
        if answers["uzman"]["tarih"] is not None and not isinstance(answers["uzman"]["tarih"], date):
            problems.append("uzman tarih: YYYY-AA-GG olmalı")
    if same_keys(answers["geciren"], empty["geciren"], "geciren"):
        one_of(answers["geciren"]["sistem_sonucunu_biliyor"], ("evet", "hayır"), "geciren sistem_sonucunu_biliyor")
    free_text(answers["ek"], "ek")

    for section in ("A", "B", "C"):
        if not same_keys(answers[section], empty[section], section):
            continue
        for number, item in answers[section].items():
            if not same_keys(item, empty[section][number], number):
                continue
            free_text(item["metin"], f"{number} metin")
            if section == "A":
                one_of(item["isaret"], TICKS_A, f"{number} isaret")
                if not isinstance(item["hatalar"], list):
                    problems.append(f"{number} hatalar: liste olmalı")
                    continue
                for index, error in enumerate(item["hatalar"], start=1):
                    where = f"{number} hata {index}"
                    if not isinstance(error, dict) or not {"metin", "kurallar"} <= set(error) <= {"metin", "kurallar", "hareket", "kesinti"}:
                        problems.append(f"{where}: metin ve kurallar gerekli; hareket ve kesinti isteğe bağlı")
                        continue
                    quoted(error["metin"], item["metin"], f"{where} metin")
                    movement_id = error.get("hareket") or mapping["section_a"][number]
                    if movement_id not in (READY, *mapping["section_a"].values()):
                        problems.append(f"{where}: {movement_id} bu kayıtta yok")
                        continue
                    rule_choice(error["kurallar"], [movement_id], where)
                    chosen = error["kurallar"] if isinstance(error["kurallar"], list) else []
                    if len({rules[rule_id]["error_group"] for rule_id in chosen if isinstance(rule_id, str) and rule_id in rules}) > 1:
                        problems.append(f"{where}: kurallar ayrı hatalar; her birini ayrı yazın")
            elif section == "B":
                question = mapping["section_b"][number]
                allowed_rules = {rule_id for _, rule_id in question["pairs"]}
                choice = item["kurallar"]
                if "movements" in question:
                    ticks = item["hatali"]
                    if ticks is not None and (not isinstance(ticks, list) or not ticks
                                              or not all(tick in (*question["movements"], NONE_WRONG, CANNOT_TELL) for tick in ticks)):
                        problems.append(f"{number} hatali: {', '.join(question['movements'])}, {NONE_WRONG} ya da {CANNOT_TELL} listesi olmalı")
                    if isinstance(choice, dict) and set(choice) - set(question["movements"]):
                        problems.append(f"{number} kurallar: soruda olmayan hareket")
                        choice = None
                else:
                    one_of(item["isaret"], TICKS_B, f"{number} isaret")
                    if choice is not None and item["isaret"] != "hata":
                        problems.append(f"{number} kurallar: yalnız “hata” yanıtında seçilir")
                for value in choice.values() if isinstance(choice, dict) and "movements" in question else [choice]:
                    rule_choice(value, [], f"{number} kurallar")
                    if isinstance(value, list) and {str(rule_id) for rule_id in value} - allowed_rules:
                        problems.append(f"{number} kurallar: bu soruda yalnız {', '.join(sorted(allowed_rules))} seçilebilir")
                if question["parts"]:
                    part_values(item["yanitlar"], question["parts"], item["metin"], number)
            else:
                part_values(item["yanitlar"], mapping["section_c"][number], item["metin"], number)
    if problems:
        raise ScoringContractError("Yanıt dosyası okunamadı:\n- " + "\n- ".join(problems))


class _System:
    """What the rule report says about one error of one movement."""

    def __init__(self, report: dict[str, Any], catalogue: dict[str, Any]) -> None:
        self.group = {rule["id"]: rule["error_group"] for rule in catalogue["rules"]}
        self.rows = {section["movement_id"]: section["results"] for section in report["sections"]}

    def state(self, movement_id: str, rule_ids: list[str]) -> tuple[str, list[str]]:
        """A flag of any rule of the error counts; otherwise only the rules that were named."""
        groups = {self.group[rule_id] for rule_id in rule_ids}
        rows = [row for row in self.rows.get(movement_id, []) if row["error_group"] in groups]
        for state in ("candidate", "deviation"):
            flagged = [row["rule_id"] for row in rows if row["state"] == state]
            if flagged:
                return state, flagged
        states = {row["state"] for row in rows if row["rule_id"] in rule_ids}
        return next((state for state in ("boundary", "conforms", "measured_only") if state in states), "none"), list(rule_ids)

    def flags(self, movement_id: str) -> dict[str, str]:
        found: dict[str, str] = {}
        for state in ("deviation", "candidate"):
            found.update({row["error_group"]: state for row in self.rows.get(movement_id, []) if row["state"] == state})
        return found

    def rules_of(self, movement_id: str, group: str) -> list[str]:
        return [row["rule_id"] for row in self.rows[movement_id] if row["error_group"] == group and row["state"] in ("candidate", "deviation")]


_AGAINST_ERROR = {"candidate": "both_error", "deviation": "both_error", "boundary": "system_undecided", "conforms": "expert_only",
                  "measured_only": "system_measures_only", "none": "system_cannot_measure"}
_AGAINST_CLEAR = {"candidate": "system_only_ticked", "deviation": "deviation_against_clear", "boundary": "system_undecided",
                  "conforms": "both_clear", "measured_only": "system_measures_only", "none": "system_cannot_measure"}


def _row(question: str, movement: str | None, rules: list[str], outcome: str, *, group: str | None = None, state: str | None = None,
         expert: str = "", text: str | None = None, deduction: Any = None, **more: Any) -> dict[str, Any]:
    return {"question": question, "movement": movement, "group": group, "rules": rules, "system_state": state, "expert": expert,
            "text": text, "deduction": deduction, "outcome": outcome, **more}


def _section_a(answers: dict[str, Any], mapping: dict[str, Any], system: _System) -> list[dict[str, Any]]:
    status: dict[str, str] = {}
    for number, movement_id in mapping["section_a"].items():
        item = answers["A"][number]
        tick = TICKS_A.get(item["isaret"])
        if tick is None:
            tick = "blank" if item["metin"] is None and not item["hatalar"] else "incomplete"
        elif tick == "error" and not item["hatalar"]:
            tick = "incomplete"
        elif tick in ("clear", "undecided") and item["hatalar"]:
            tick = "conflict"
        status[movement_id] = tick

    rows: list[dict[str, Any]] = []
    named: dict[tuple[str, str], dict[str, Any]] = {}
    unclear: set[str] = set()
    for number, home in mapping["section_a"].items():
        item = answers["A"][number]
        for error in item["hatalar"]:
            movement_id, choice = error.get("hareket") or home, error["kurallar"]
            common = {"expert": "hata", "text": error["metin"], "deduction": error.get("kesinti"), "side": "expert"}
            if status[home] != "error" or status.get(movement_id) == "clear":
                outcome = "self_conflict" if status[home] == "conflict" or status.get(movement_id) == "clear" else "incomplete"
                rules = choice if isinstance(choice, list) else []
                rows.append(_row(number, movement_id, rules, outcome, group=system.group[rules[0]] if rules else None, **common))
                if not rules:
                    unclear.add(movement_id)
                else:
                    named.setdefault((movement_id, system.group[rules[0]]), rows[-1])
                continue
            if not isinstance(choice, list):
                outcome = {UNCLEAR: "rule_unclear", NO_RULE: "no_rule", None: "incomplete"}[choice]
                rows.append(_row(number, movement_id, [], outcome, **common))
                if choice != NO_RULE:
                    unclear.add(movement_id)
                continue
            group = system.group[choice[0]]
            if (movement_id, group) in named:  # one error written twice is one error
                named[movement_id, group].setdefault("also", []).append(error["metin"])
                continue
            state, rules = system.state(movement_id, choice)
            row = _row(number, movement_id, rules, _AGAINST_ERROR[state], group=group, state=state, **common)
            row["chosen_rules"] = list(choice)
            rows.append(row)
            named[movement_id, group] = row

    for number, movement_id in mapping["section_a"].items():
        text = answers["A"][number]["metin"]
        tick, flags = status[movement_id], system.flags(movement_id)
        common = {"expert": answers["A"][number]["isaret"] or "", "text": text, "side": "system"}
        for group, state in sorted(flags.items()):
            if (movement_id, group) in named:
                continue
            if tick == "error":
                outcome = "deviation_against_clear" if state == "deviation" else "system_only_unmentioned"
                outcome = "may_be_unclear_error" if movement_id in unclear else outcome
            else:
                outcome = _AGAINST_CLEAR[state] if tick == "clear" else _STATUS_OUTCOME[tick]
            rows.append(_row(number, movement_id, system.rules_of(movement_id, group), outcome, group=group, state=state, **common))
        if tick != "error" and not any(row["question"] == number for row in rows):
            outcome = _STATUS_OUTCOME.get(tick)
            if outcome is None:
                undecided = any(row["state"] == "boundary" for row in system.rows.get(movement_id, []))
                outcome = "system_undecided" if undecided else "both_clear"
            rows.append(_row(number, movement_id, [], outcome, **{**common, "side": "movement"}))
    order = {number: index for index, number in enumerate(mapping["section_a"])}
    return sorted(rows, key=lambda row: order[row["question"]])


def _section_b(answers: dict[str, Any], mapping: dict[str, Any], system: _System) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, question in mapping["section_b"].items():
        item = answers["B"][number]
        movement_ids = list(dict.fromkeys(movement_id for movement_id, _ in question["pairs"]))
        if "movements" in question:
            ticks = set(item["hatali"] or [])
            wrong = ticks & set(movement_ids)
            if len(ticks & {NONE_WRONG, CANNOT_TELL}) + bool(wrong) > 1:
                status = dict.fromkeys(movement_ids, "conflict")
            elif CANNOT_TELL in ticks:
                status = dict.fromkeys(movement_ids, "undecided")
            elif not ticks:
                status = dict.fromkeys(movement_ids, "blank" if item["metin"] is None else "incomplete")
            else:
                status = {movement_id: "error" if movement_id in wrong else "clear" for movement_id in movement_ids}
        else:
            tick = TICKS_B.get(item["isaret"]) or ("blank" if item["metin"] is None and item["kesinti"] is None else "incomplete")
            status = dict.fromkeys(movement_ids, tick)
        for movement_id in movement_ids:
            groups: dict[str, list[str]] = {}
            for pair_movement, rule_id in question["pairs"]:
                if pair_movement == movement_id:
                    groups.setdefault(system.group[rule_id], []).append(rule_id)
            tick = status[movement_id]
            common = {"text": item["metin"], "deduction": item["kesinti"],
                      "expert": {"error": "hata", "clear": "doğru", "undecided": "anlaşılmıyor", "conflict": "çelişkili işaret"}.get(tick, "")}
            if tick not in ("error", "clear"):
                rows.append(_row(number, movement_id, sum(groups.values(), []), _STATUS_OUTCOME[tick], **common))
                continue
            if tick == "error":
                choice = item["kurallar"].get(movement_id) if isinstance(item["kurallar"], dict) else item["kurallar"]
                if choice is None and len(groups) > 1:
                    choice = UNCLEAR
                if choice in (UNCLEAR, NO_RULE):
                    outcome = "rule_unclear" if choice == UNCLEAR else "no_rule"
                    rows.append(_row(number, movement_id, sum(groups.values(), []) if choice == UNCLEAR else [], outcome, **common))
                    continue
                if choice:
                    groups = {group: [rule for rule in rules if rule in choice] for group, rules in groups.items() if set(rules) & set(choice)}
            for group, rules in groups.items():
                state, shown = system.state(movement_id, rules)
                outcome = (_AGAINST_ERROR if tick == "error" else _AGAINST_CLEAR)[state]
                rows.append(_row(number, movement_id, shown, outcome, group=group, state=state, **common))
    return rows


def _mark_a_against_b(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], answers: dict[str, Any], mapping: dict[str, Any]) -> None:
    """The same point answered differently in A and B is asked again, not decided here."""
    ticks = {movement_id: answers["A"][number]["isaret"] for number, movement_id in mapping["section_a"].items()}
    for b in rows_b:
        if b["group"] is None or b["expert"] not in ("hata", "doğru"):
            continue
        same = [a for a in rows_a if (a["movement"], a["group"]) == (b["movement"], b["group"])]
        written = any(a["side"] == "expert" for a in same)
        if (written and b["expert"] == "doğru") or (ticks.get(b["movement"]) == "hata yok" and b["expert"] == "hata"):
            changed = [b, *same]
        elif not written and b["expert"] == "hata":
            changed = same  # not written in A, called an error when asked: only the A row is open
        else:
            continue
        for row in changed:
            row["outcome"] = "self_conflict"
            row["note"] = "A ile B yanıtı farklı"


def _parts(number: str, parts: dict[str, Any], values: dict[str, Any], text: str | None, catalogue: dict[str, Any],
           foot_cm: float) -> list[dict[str, Any]]:
    rules = {rule["id"]: rule for rule in catalogue["rules"]}
    rows = []
    for key, part in parts.items():
        value = values[key]
        common = {"part": key, "ask": part["ask"], "text": text, "expert": value}
        if value in (None, NOT_SET, UNCLEAR):
            outcome = {None: "blank" if text is None else "incomplete", NOT_SET: "not_set", UNCLEAR: "answer_unclear"}[value]
            rows.append(_row(number, None, part["rules"], outcome, **common))
        elif part["kind"] == "choice" and "system" in part:
            outcome = "position_same" if value == part["system"] else "position_other"
            rows.append(_row(number, None, part["rules"], outcome, system_value=part["system"], **common))
        elif not part.get("checks"):
            rows.append(_row(number, None, part["rules"], part.get("outcome", "text_only"), unit=part.get("unit"), **common))
        else:
            pair = [_number(item) for item in (value if isinstance(value, list) else [value, value])]
            for check in part["checks"]:
                limits = sorted(check.get("start", 0.0) + check.get("sign", 1) * item for item in pair)
                for rule_id in check["rules"]:
                    system = _limit(rules[rule_id], check["side"])
                    allowance = float(rules[rule_id]["check"]["uncertainty"])
                    if part["unit"] == "foot_length":  # the catalogue keeps this allowance in centimetres
                        allowance /= foot_cm
                    # Positive: the expert accepts more than the system does.
                    looser = [(limit - system) * (1 if check["side"] == "high" else -1) for limit in limits]
                    if all(abs(item) <= allowance + 1e-9 for item in looser):
                        # A limit nearer to the faultless value than the allowance agrees with any small number.
                        distance = abs(system - check.get("start", 0.0))
                        outcome = "limit_not_distinguishable" if 0 < distance <= allowance else "limit_same"
                    elif min(looser) > allowance:
                        outcome = "limit_expert_looser"
                    elif max(looser) < -allowance:
                        outcome = "limit_expert_stricter"
                    else:
                        outcome = "answer_unclear"  # a range that lies on both sides
                    rows.append(_row(number, None, [rule_id], outcome, side=check["side"], system_value=system, unit=part["unit"],
                                     expert_limit=limits[0] if limits[0] == limits[1] else limits, allowance=round(allowance, 3), **common))
    return rows


def exact_interval(successes: int, total: int) -> list[float] | None:
    """Two-sided 95 % Clopper-Pearson interval of a proportion."""
    if total == 0:
        return None
    low = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(0.975, successes + 1, total - successes))
    return [low, high]


def _count(rows: list[dict[str, Any]], outcomes: dict[str, Any], with_rate: bool) -> dict[str, Any]:
    classes = Counter(outcomes[row["outcome"]]["class"] for row in rows if row["outcome"] != "blank")
    result: dict[str, Any] = {"total": len(rows), "blank": sum(row["outcome"] == "blank" for row in rows), **{name: classes[name] for name in CLASSES}}
    compared = classes["agree"] + classes["conflict"]
    result["interval_95"] = exact_interval(classes["agree"], compared) if with_rate else None
    return result


def compare_expert_form(
    mapping: dict[str, Any], catalogue: dict[str, Any], spec: dict[str, Any], report: dict[str, Any], answers: dict[str, Any],
) -> dict[str, Any]:
    validate_answers(answers, mapping, catalogue, spec)
    if report["catalogue"]["version"] != catalogue["version"]:
        raise ScoringContractError(f"the rule results are of catalogue {report['catalogue']['version']}, the limits of {catalogue['version']}")
    outcomes, expert = mapping["outcomes"], answers["uzman"]
    system = _System(report, catalogue)
    foot_cm = 100 * min(report["foot_length_range_m"] or [0.26])  # the shortest foot gives the widest allowance
    rows_a = _section_a(answers, mapping, system)
    rows_b = _section_b(answers, mapping, system)
    _mark_a_against_b(rows_a, rows_b, answers, mapping)
    for row in rows_a + rows_b:
        if row["outcome"] == "blank":
            continue
        if expert["sistemi_onceden_gordu"] == "evet":
            row["outcome"] = "not_blind"
        elif expert["videolari_izledi"] == "hayır" and set(row["rules"]) & set(mapping["video_rules"]):
            row["outcome"] = "video_not_watched"
    rows_c = []
    for number, question in mapping["section_b"].items():
        if question["parts"]:
            item = answers["B"][number]
            rows_c += _parts(number, question["parts"], item["yanitlar"], item["metin"], catalogue, foot_cm)
    for number, parts in mapping["section_c"].items():
        rows_c += _parts(number, parts, answers["C"][number]["yanitlar"], answers["C"][number]["metin"], catalogue, foot_cm)

    blind = expert["sistemi_onceden_gordu"] == "hayır"
    # A flagged event stands in one row: the expert's error row when it was written, else a system row.
    events = [row for row in rows_a if row["system_state"] == "candidate"
              or (row["group"] and system.flags(row["movement"]).get(row["group"]) == "candidate")]
    written = [row for row in rows_a if row["side"] == "expert"]
    warnings = []
    if expert["sistemi_onceden_gordu"] is None:
        warnings.append("Uzmanın sistemi önceden görüp görmediği yazılmamış; oran verilmedi.")
    elif not blind:
        warnings.append("Uzman sistemi önceden görmüş; A ve B bağımsız değerlendirme sayılmaz.")
    if answers["geciren"]["sistem_sonucunu_biliyor"] != "hayır":
        warnings.append("Yanıtı geçiren kişi sistemin sonucunu biliyor ya da bu yazılmamış; kural seçimleri kör değildir.")
    if expert["videolari_izledi"] != "evet":
        warnings.append("Uzmanın videoları izlediği yazılı değil.")
    if expert["esas_kural"] != "güncel WT":
        warnings.append("Uzmanın esas aldığı kural güncel WT değil ya da yazılmamış; sınır farkı kural farkından gelebilir.")
    if expert["tarih"] is None:
        warnings.append("Yanıt tarihi yazılmamış; ölçütün yanıttan önce yazıldığı bu dosyadan görülemiyor.")
    elif expert["tarih"] < mapping["written"]:
        warnings.append("Yanıt tarihi ölçütün tarihinden önce; ölçüt yanıttan önce yazılmış sayılamaz.")

    proposals = [
        {"question": row["question"] + row.get("part", ""), "movement": row["movement"], "rules": row["rules"], "outcome": row["outcome"],
         "action": outcomes[row["outcome"]]["action"], "status": "proposal"}
        for row in rows_a + rows_b + rows_c if row["outcome"] not in {"both_clear", "blank", "text_only", "not_set", "deduction_only"}
    ]
    return {
        "schema_version": 1, "sample": answers["ornek"] == "evet", "score": None, "changes_rules": False,
        "expert": {**expert, "tarih": None if expert["tarih"] is None else expert["tarih"].isoformat()}, "warnings": warnings,
        "summary": {
            "system_events": _count(events, outcomes, blind), "expert_errors": _count(written, outcomes, blind),
            "section_b": _count(rows_b, outcomes, False), "limits": _count(rows_c, outcomes, False),
        },
        "a": rows_a, "b": rows_b, "c": rows_c, "extra": answers["ek"], "proposals": proposals,
    }

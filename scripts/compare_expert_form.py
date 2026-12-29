"""Compare the returned expert form (4th edition) with the rule results.

``template`` writes the empty answer file, the criterion with the question-to-rule table and
             the rule list for the person who copies the answers. ``--sample`` adds a made-up,
             clearly marked answer file to try the comparison with.
``compare``  puts the answers next to the results of the run fixed in the criterion and writes
             a report. It gives no points and changes no rule.

UZMANA GÖSTERİLMEZ: none of these files may reach the expert before the filled form is back.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.poomsae_scoring import load_poomsae_spec  # noqa: E402
from src.poomsae_scoring.contracts import ScoringContractError, load_yaml_mapping  # noqa: E402
from src.poomsae_scoring.expert_form import (  # noqa: E402
    ANSWER_KIND,
    CANNOT_TELL,
    HEADER,
    NONE_WRONG,
    READY,
    SAMPLE_CODE,
    TICKS_A,
    TICKS_B,
    blank_answers,
    compare_expert_form,
    exact_interval,
    load_form_comparison,
    rule_applies,
)
from src.poomsae_scoring.rule_events import STATE_LABELS  # noqa: E402
from src.poomsae_scoring.technique_rules import load_technique_rules  # noqa: E402

RULES_DIR = ROOT / "config" / "scoring" / "technique_rules"
COMPARISON = RULES_DIR / "taegeuk_1_expert_form_comparison.yaml"
CATALOGUE = RULES_DIR / "taegeuk_1_technique_rules_v1.yaml"
SPEC = ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml"
DOCUMENT_TEXT = RULES_DIR / "taegeuk_1_document_text.yaml"
CLASS_LABELS = {"agree": "Uyum", "conflict": "Çelişki", "not_comparable": "Karşılaştırılamaz"}
UNITS = {"deg": "°", "cm": " cm", "sec": " sn", "foot_length": " ayak boyu"}
NOT_FOR_EXPERT = "**Uzmana gösterilmez.** Doldurulmuş form geri gelmeden uzman bu sayfayı, katalogu ya da sistemin sonucunu görmemeli."

# Made-up answers. They only show how the tool behaves; nobody gave them.
SAMPLE: dict[str, Any] = {
    "uzman": {"kod": SAMPLE_CODE, "gorev": "hakem", "tarih": None, "esas_kural": "güncel WT", "videolari_izledi": "evet",
              "sistemi_onceden_gordu": "hayır"},
    "geciren": {"sistem_sonucunu_biliyor": "evet"},
    "A": {
        "A1": {"isaret": "hata var", "metin": "Duruş çok kısa, -0,1. Bakış aşağıda.", "hatalar": [
            {"metin": "Duruş çok kısa", "kurallar": ["AS-01"], "kesinti": "-0,1"}, {"metin": "Bakış aşağıda", "kurallar": ["G-12"]}]},
        "A2": {"isaret": "hata yok"},
        "A3": {"isaret": "hata yok"},
        "A4": {"isaret": "hata var", "metin": "Biraz gevşek.", "hatalar": [{"metin": "Biraz gevşek", "kurallar": "belirsiz"}]},
        "A5": {"isaret": "anlaşılmıyor"},
    },
    "B": {
        "B1": {"isaret": "hata", "kesinti": "-0,3", "metin": "Fazladan adım var."},
        "B2": {"isaret": "doğru", "metin": "En fazla 30 derece.", "yanitlar": {"sinir": 30}},
        "B4": {"hatali": ["M01", "M03"], "metin": "Aşağı bakıyor.", "kurallar": ["G-12"]},
    },
    "C": {
        "C3": {"metin": "5 derece. Düz için belirlenmedi.", "yanitlar": {"a": 5, "b": "belirlenmedi"}},
        "C4": {"metin": "15 dereceden fazlası hatadır.", "yanitlar": {"a": 15, "b": 15}},
        "C11": {"metin": "Evet. Beş derece.", "yanitlar": {"a": "evet", "b": 5}},
    },
    "ek": "ÖRNEK DOSYA: bu yanıtları kimse vermedi.",
}


def sample_answers(mapping: dict[str, Any]) -> dict[str, Any]:
    def merge(base: Any, change: Any) -> Any:
        if isinstance(base, dict) and isinstance(change, dict):
            return {**base, **{key: merge(base.get(key), value) for key, value in change.items()}}
        return change

    return merge({**blank_answers(mapping), "ornek": "evet"}, SAMPLE)


def template_text(mapping: dict[str, Any], questions: dict[str, str]) -> str:
    """The empty answer file, with the explanation next to each field."""
    def options(values: Any) -> str:
        return " | ".join(values)

    lines = [
        f"# Uzman formu (4. sürüm) yanıt dosyası. Ölçüt tarihi: {mapping['written']}.",
        "# UZMANA GÖSTERİLMEZ. Kişisel veridir: outputs/ altında kalır, git'e ve internete girmez. Ad yazılmaz, kod yazılır.",
        "#",
        "# Nasıl geçirilir:",
        "# 1. metin: uzmanın yazdığı aynen, düzeltmeden. Çok satırlıysa  metin: |  yazıp alt satırlara girintili geçirin.",
        "# 2. Boş bırakılan yanıt null kalır. Kâğıtta birbirini dışlayan iki işaret varsa: çelişkili",
        "# 3. Program metni yorumlamaz. Hatanın kuralını siz seçersiniz (kural_listesi.md). Emin değilseniz: belirsiz",
        "#    Katalogda karşılığı yoksa: yok",
        "# 4. Metinde olmayan bir sayıyı ya da kuralı eklemeyin. Uzman “belirlenmedi” dediyse: belirlenmedi",
        "# 5. Mümkünse kuralları sistemin sonucunu bilmeyen biri seçsin.",
        "",
        f"tur: {ANSWER_KIND}", "sema: 1", f"form_sha256: {mapping['form']['sha256']}",
        "ornek: hayır   # uydurma deneme dosyasında: evet", "",
        "uzman:",
        "  kod: null   # U1, U2 ... (ad yazmayın)",
        f"  gorev: null   # {options(HEADER['gorev'])}",
        "  tarih: null   # formun doldurulduğu gün: YYYY-AA-GG",
        f"  esas_kural: null   # {options(HEADER['esas_kural'])}",
        "  videolari_izledi: null   # evet | hayır",
        "  sistemi_onceden_gordu: null   # evet | hayır (katalog, kural formu, sonuç, depo ya da bu dosyalar)",
        "geciren:",
        "  sistem_sonucunu_biliyor: null   # evet | hayır", "",
        "A:",
        f"  # isaret: {options(TICKS_A)}   (işaret yok ama hata yazılmışsa: hata var)",
        "  # hatalar: her hata ayrı satır, örneğin",
        "  #   hatalar:",
        "  #     - {metin: uzmanın sözü, kurallar: [AB-01], kesinti: \"-0,1\"}",
        "  #     - {metin: uzmanın sözü, kurallar: belirsiz}",
        "  # Hata başka harekete aitse satıra  hareket: M02  (hazır duruş: READY) ekleyin.",
    ]
    for number, movement_id in mapping["section_a"].items():
        lines += [f"  {number}:   # {movement_id}", "    isaret: null", "    metin: null", "    hatalar: []"]
    lines += ["", "B:", f"  # isaret: {options(TICKS_B)}   kesinti: kâğıttaki gibi, tırnak içinde",
              "  # kurallar: yalnız hata yanıtında; [AB-01] | belirsiz | yok"]
    for number, question in mapping["section_b"].items():
        allowed = ", ".join(dict.fromkeys(rule for _, rule in question["pairs"]))
        lines.append(f"  {number}:   # {question['title']}")
        if "movements" in question:
            lines.append(f"    hatali: null   # liste: [{', '.join(question['movements'])}] | [{NONE_WRONG}] | [{CANNOT_TELL}]")
        else:
            lines.append("    isaret: null")
        lines += ["    kesinti: null", "    metin: null", f"    kurallar: null   # {allowed}"
                  + (" (hareketlere göre ayrı da olabilir: {M01: [G-12], M03: belirsiz})" if "movements" in question else "")]
        if "note" in question:
            lines.append(f"    # {question['note']}")
        if question["parts"]:
            lines += ["    yanitlar:", *_part_lines(question["parts"], 6)]
    lines += ["", "C:", "  # Sayı: 15 ya da [10, 15]. Seçenek: yazılanlardan biri. Metin: uzmanın sözünden aynen.",
              "  # Her yerde belirlenmedi ve belirsiz de yazılabilir."]
    for number, parts in mapping["section_c"].items():
        lines += [f"  {number}:   # {questions[number]}", "    metin: null", "    yanitlar:", *_part_lines(parts, 6)]
    return "\n".join([*lines, "", "ek: null   # “Eklemek istedikleriniz”", ""])


def _part_lines(parts: dict[str, Any], indent: int) -> list[str]:
    kinds = {"number": lambda part: f"sayı,{UNITS[part['unit']]}", "text": lambda part: "metin", "choice": lambda part: " | ".join(part["options"])}
    return [f"{' ' * indent}{key}: null   # {part['ask']} ({kinds[part['kind']](part).replace(', ', ',').replace(',', ', ')})"
            for key, part in parts.items()]


def _percent(value: float) -> str:
    return f"%{100 * value:.0f}"


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    def cell(value: Any) -> str:
        return " ".join(str(value).split()).replace("|", "\\|")

    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(cell, row)) + " |" for row in rows)]


def _part_comparison(part: dict[str, Any], outcomes: dict[str, Any]) -> str:
    if part.get("checks"):
        return "sınırla karşılaştırılır"
    if "system" in part:
        return f"sistemin kabulü: {part['system']}"
    return outcomes[part.get("outcome", "text_only")]["label"].lower() if part["rules"] else "yok; yalnız saklanır"


def mapping_summary(mapping: dict[str, Any]) -> dict[str, int]:
    """How many of the things asked in C (and the two limits in B) the system can be held against."""
    groups = list(mapping["section_c"].values())
    parts = [part for group in groups for part in group.values()]
    compared = [bool(part.get("checks") or "system" in part) for part in parts]
    return {
        "questions": len(mapping["section_a"]) + len(mapping["section_b"]) + len(groups), "c_parts": len(parts),
        "c_compared": sum(compared), "c_rule_without_limit": sum(not ok and bool(part["rules"]) for ok, part in zip(compared, parts, strict=True)),
        "c_no_rule": sum(not part["rules"] for part in parts),
        "c_questions_without_comparison": sum(not any(part.get("checks") or "system" in part for part in group.values()) for group in groups),
    }


def criterion_markdown(mapping: dict[str, Any], questions: dict[str, str]) -> str:
    text, outcomes, system = mapping["criterion"], mapping["outcomes"], mapping["system"]
    lines = [
        "# Uzman formu: karşılaştırma ölçütü ve eşleme tablosu", "", NOT_FOR_EXPERT, "",
        f"Yazıldığı tarih: {mapping['written']}, form dönmeden önce. Form: {mapping['form']['edition']}. sürüm (`{mapping['form']['sha256'][:12]}`). "
        f"Karşılaştırılacak koşu önceden sabit: `{system['run_id']}`, katalog {system['catalogue_version']}.", "",
    ]
    for title, key in (("Körlük", "blind"), ("Sayma", "counting"), ("Sonuçla ne yapılır", "acting"),
                       ("Tek uzman ve altı hareket neyi gösterir", "shows"), ("Neyi göstermez", "does_not_show")):
        lines += [f"## {title}", "", *(f"- {item}" for item in text[key]), ""]
    lines += ["## Hedef sayılar", "", text["targets"]["note"], "", *_table(["Ne için", "Hedef", "Neden"], text["targets"]["rows"]), "",
              "Bütün karşılaştırmalar uysa bile söylenebilecek en az doğru oranı (%95 aralığın alt ucu):", "",
              *_table(["Uyan / karşılaştırılan", "Alt sınır"], [[f"{n} / {n}", _percent(exact_interval(n, n)[0])] for n in (1, 4, 10, 30, 100)]), "",
              "## Hangi yanıt ne sayılır", ""]
    for name, label in CLASS_LABELS.items():
        lines += [f"### {label}", "", *_table(["Durum", "Yapılacak"], [[item["label"], item["action"]] for item in outcomes.values() if item["class"] == name]), ""]
    counts = mapping_summary(mapping)
    lines += ["## Eşleme: hangi soru neye karşılık geliyor", "",
              *_table(["Soru", "Karşılığı"], [[number, f"{movement}: bu hareketin bütün kuralları (kural_listesi.md). Hangisi olduğunu yanıtı geçiren kişi seçer; "
                                               "karşılığı yoksa “yok”, emin değilse “belirsiz”."] for number, movement in mapping["section_a"].items()]), "",
              *_table(["Soru", "Konu", "Karşılığı", "Not"], [[number, item["title"], ", ".join(f"{m} {rule}" for m, rule in item["pairs"])
                                                            + "".join(f"; sınır: {', '.join(part['rules'])}" for part in item["parts"].values()), item.get("note", "")]
                                                            for number, item in mapping["section_b"].items()]), "",
              *_table(["Soru", "Sorulan", "Kural", "Karşılaştırma"], [[f"{number}{key}", part["ask"], ", ".join(part["rules"]) or "**yok**", _part_comparison(part, outcomes)]
                                                                      for number, parts in mapping["section_c"].items() for key, part in parts.items()]), "",
              f"“Eklemek istedikleriniz” kutusunun karşılığı **yok**; metin olduğu gibi saklanır. C'deki {len(questions)} soruda {counts['c_parts']} ayrı şey soruluyor: "
              f"{counts['c_compared']} tanesi sistemle karşılaştırılır, {counts['c_rule_without_limit']} tanesinin kuralı var ama karşılaştırılacak sınırı yok, "
              f"{counts['c_no_rule']} tanesinin karşılığı yok.", ""]
    return "\n".join(lines)


def rule_list_markdown(mapping: dict[str, Any], catalogue: dict[str, Any], spec: dict[str, Any]) -> str:
    """What the person who copies the answers picks from: no measured value and no result."""
    movements = {movement["movement_id"]: movement for movement in spec["movements"]}
    shown = [READY, *mapping["section_a"].values()]
    lines = ["# Yanıtı geçirirken kullanılacak kural listesi", "", NOT_FOR_EXPERT, "",
             "Sistemin sonucu burada yazmaz. Uzmanın sözüne uyan kural açık değilse `belirsiz`, listede yoksa `yok` yazın. "
             "READY hazır duruştur; uzman ondan söz ettiyse satıra `hareket: READY` ekleyin.", ""]
    rows = []
    for rule in catalogue["rules"]:
        used = [movement_id for movement_id in shown if rule_applies(rule, movement_id, movements)]
        if used:
            rows.append([rule["id"], ", ".join(used), rule["correct"], rule["error"]])
    return "\n".join([*lines, *_table(["Kural", "Hareket", "Doğrusu", "Hata"], rows), ""])


def _shown(row: dict[str, Any], value: Any) -> str:
    if isinstance(value, list):
        return "–".join(_shown(row, item) for item in value)
    if isinstance(value, (int, float)):
        return f"{value:g}".replace(".", ",").replace("-", "−") + UNITS.get(row.get("unit"), "")
    return str(value)


def _rate(count: dict[str, Any], what: str) -> str:
    compared = count["agree"] + count["conflict"]
    text = f"{what}: {count['total']}. Karşılaştırılabilen {compared}; uyum {count['agree']}, çelişki {count['conflict']}. Karşılaştırılamayan {count['not_comparable']}, yanıtsız {count['blank']}."
    if count["interval_95"]:
        low, high = count["interval_95"]
        text += f" Uyum {count['agree']}/{compared}; %95 aralık {_percent(low)} ile {_percent(high)} arası."
        if compared < 30:
            text += " Sayı küçük: bu bir doğruluk oranı değildir."
    return text


def report_markdown(report: dict[str, Any], mapping: dict[str, Any]) -> str:
    outcomes, summary = mapping["outcomes"], report["summary"]

    def result(row: dict[str, Any]) -> str:
        outcome = outcomes[row["outcome"]]
        note = f" ({row['note']})" if row.get("note") else ""
        return f"**{CLASS_LABELS[outcome['class']]}**: {outcome['label']}{note}"

    lines = ["# ÖRNEK, gerçek uzman yanıtı değildir" if report["sample"] else "# Uzman formu karşılaştırması", ""]
    if report["sample"]:
        lines += ["Yanıtlar uydurmadır; yalnız aracın nasıl çalıştığını gösterir. Hiçbir sayı kullanılmaz.", ""]
    lines += [NOT_FOR_EXPERT if report["sample"] else "Yanıtlar kişisel veridir: bu klasör `outputs/` altında kalır, git'e ve internete girmez.", "",
              f"Uzman: {report['expert']['kod']} · görev: {report['expert']['gorev'] or 'yazılmamış'} · tarih: {report['expert']['tarih'] or 'yazılmamış'} · "
              f"ölçüt: {mapping['written']} · koşu: `{report['provenance']['run']}`", "",
              "Puan verilmedi, hiçbir kural ya da sınır değişmedi.", ""]
    if report["warnings"]:
        lines += ["## Dikkat", "", *(f"- {item}" for item in report["warnings"]), ""]
    lines += ["## Özet", "", f"- {_rate(summary['system_events'], 'A, sistemin gösterdiği hata adayı olaylar')}",
              f"- {_rate(summary['expert_errors'], 'A, uzmanın yazdığı hatalar')}",
              f"- {_rate(summary['section_b'], 'B, sorulan noktalar')} Oran verilmez: soru uzmanı o noktaya yöneltir.",
              f"- {_rate(summary['limits'], 'Kural ve sınır yanıtları')} Oran verilmez: bir yanıt birkaç kurala bağlanabilir.", "",
              "Bu sonuç neyi göstermez:", "", *(f"- {item}" for item in mapping["criterion"]["does_not_show"]), ""]
    for title, rows in (("A. Genel değerlendirme", report["a"]), ("B. Görüntülü sorular", report["b"])):
        lines += [f"## {title}", "", *_table(["Soru", "Hareket", "Uzman", "Metin", "Kesinti", "Kural", "Sistem", "Sonuç"], [
            [row["question"], row["movement"], row["expert"] or "–", "; ".join([row["text"] or "–", *row.get("also", [])]),
             row["deduction"] if row["deduction"] is not None else "–", ", ".join(row["rules"]) or "–",
             "ölçülemedi ya da ölçülmüyor" if row["system_state"] == "none" else STATE_LABELS.get(row["system_state"], "–"), result(row)]
            for row in rows]), ""]
    lines += ["## C. Kural soruları ve B'deki sınırlar", ""]
    answered = [row for row in report["c"] if row["outcome"] != "blank"]
    lines += _table(["Soru", "Sorulan", "Uzman", "Metin", "Kural", "Uzmanın sınırı", "Sistemin sınırı (pay)", "Sonuç"], [
        [row["question"] + (row["part"] if row["question"][0] == "C" else ""), row["ask"], _shown(row, row["expert"]) if row["expert"] is not None else "–", row["text"],
         ", ".join(row["rules"]) if 0 < len(row["rules"]) <= 6 else (f"{len(row['rules'])} kural" if row["rules"] else "yok"),
         _shown(row, row["expert_limit"]) if "expert_limit" in row else "–",
         _shown(row, row["system_value"]) + (f" (±{_shown(row, row['allowance'])})" if "allowance" in row else "") if "system_value" in row else "–", result(row)]
        for row in answered]) if answered else ["Yanıtlanan soru yok."]
    lines += ["", f"Yanıtsız: {len({(row['question'], row['part']) for row in report['c'] if row['outcome'] == 'blank'})} soru parçası.", ""]
    if report["extra"]:
        lines += ["## Uzmanın eklediği", "", *(f"> {line}" for line in report["extra"].strip().splitlines()), ""]
    lines += ["## Öneri listesi", "", "Bunlar öneridir; hiçbiri uygulanmadı.", ""]
    grouped: dict[str, list[str]] = {}
    for item in report["proposals"]:
        where = f"{item['question']}{' ' + item['movement'] if item['movement'] else ''}"
        rules = f" ({', '.join(item['rules'])})" if 0 < len(item["rules"]) <= 6 else ""
        grouped.setdefault(item["outcome"], []).append(where + rules)
    ranked = sorted(grouped.items(), key=lambda pair: ("conflict", "not_comparable", "agree").index(outcomes[pair[0]]["class"]))
    lines += _table(["Durum", "Nerede", "Yapılacak"], [[outcomes[key]["label"], ", ".join(dict.fromkeys(where)), outcomes[key]["action"]] for key, where in ranked]) \
        if ranked else ["Öneri yok."]
    return "\n".join([*lines, ""])


def check_private(path: Path, root: Path) -> None:
    """Answers are personal data: only below the git-ignored outputs folder."""
    if not path.resolve().is_relative_to((root / "outputs").resolve()):
        raise SystemExit(f"Uzman yanıtı ve raporu yalnız {root / 'outputs'} altında tutulur: {path}")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description="Uzman formunun yanıtlarını sistemin sonucuyla karşılaştırır. Uzmana gösterilmez.")
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("template", help="boş yanıt dosyası, ölçüt ve eşleme, kural listesi")
    template.add_argument("--output", required=True, help="outputs altında yeni klasör")
    template.add_argument("--sample", action="store_true", help="uydurma bir örnek yanıt dosyası da yaz")
    compare = commands.add_parser("compare", help="karşılaştırma raporu")
    compare.add_argument("--answers", required=True)
    compare.add_argument("--output", required=True, help="outputs altında yeni klasör")
    compare.add_argument("--technique-rules", help="başka bir koşunun technique_rules_report.json dosyası (raporda uyarı çıkar)")
    args = parser.parse_args(argv)

    target = Path(args.output).resolve()
    check_private(target, root)
    if target.exists():
        raise SystemExit(f"Klasör zaten var, üzerine yazılmadı: {target}")
    catalogue, spec = load_technique_rules(CATALOGUE), load_poomsae_spec(SPEC)
    mapping = load_form_comparison(COMPARISON, catalogue, spec)
    text = load_yaml_mapping(DOCUMENT_TEXT, label="document text")
    if text["form"]["edition"] != mapping["form"]["edition"] or len(text["general_questions"]) != len(mapping["section_c"]):
        raise SystemExit("Eşleme tablosu formun bu sürümü için yazılmamış.")
    questions = {f"C{number}": " ".join(item["question"].split()) for number, item in enumerate(text["general_questions"], start=1)}

    if args.command == "template":
        files = {"yanit_bos.yaml": template_text(mapping, questions), "olcut_ve_esleme.md": criterion_markdown(mapping, questions),
                 "kural_listesi.md": rule_list_markdown(mapping, catalogue, spec)}
        if args.sample:
            files["yanit_ornek.yaml"] = "# ÖRNEK: uydurma yanıtlar, hiçbir uzman vermedi.\n" + yaml.safe_dump(
                sample_answers(mapping), allow_unicode=True, sort_keys=False, width=150)
        target.mkdir(parents=True)
        for name, content in files.items():
            (target / name).write_text(content, encoding="utf-8")
            print(target / name)
        return

    answers_path = Path(args.answers).resolve()
    check_private(answers_path, root)
    fixed = mapping["system"]
    rules_path = Path(args.technique_rules).resolve() if args.technique_rules else (
        root / "outputs" / fixed["session"] / "runs" / fixed["run_id"] / "json" / "technique_rules_report.json")
    if not rules_path.is_file():
        raise SystemExit(f"Kural sonuçları bulunamadı: {rules_path}")
    try:
        answers = load_yaml_mapping(answers_path, label="uzman yanıtı")
        if answers.get("ornek") == "evet" and "ornek" not in target.name.casefold():
            raise SystemExit("Örnek yanıtın rapor klasörünün adında “ornek” geçmeli; gerçek rapor sanılmasın.")
        report = compare_expert_form(mapping, catalogue, spec, json.loads(rules_path.read_text(encoding="utf-8")), answers)
    except ScoringContractError as error:
        raise SystemExit(str(error)) from error
    same_run = _sha256(rules_path) == fixed["report_sha256"]
    if not same_run:
        report["warnings"].insert(0, "Sonuçlar ölçütte önceden sabitlenen koşudan değil; bu karşılaştırma asıl sonuç yerine geçmez.")
    report["provenance"] = {
        "run": fixed["run_id"] if same_run else rules_path.parent.parent.name, "fixed_run": same_run, "rules_sha256": _sha256(rules_path),
        "criterion_written": mapping["written"].isoformat(), "criterion_sha256": _sha256(COMPARISON), "answers_sha256": _sha256(answers_path),
    }
    target.mkdir(parents=True)
    (target / "karsilastirma.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (target / "karsilastirma.md").write_text(report_markdown(report, mapping), encoding="utf-8")
    print(target / "karsilastirma.md")


if __name__ == "__main__":
    main()

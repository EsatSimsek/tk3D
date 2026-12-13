"""Build the Taegeuk 1 rule catalogue PDF and the expert form PDF.

Rules, limits, decisions and directions come from the rule catalogue and the
PoomsaeSpec, so the documents always match the code. The explanatory text comes from
``taegeuk_1_document_text.yaml``.

The expert form shows unmarked camera pictures and open questions only. It is built
without the rule results, so the expert's answers stay independent of the system. The
results belong to the catalogue's last part. ``--output-form-videos`` writes the two
camera videos under the names the form uses, with only the time written on them.
``--output-rule-check`` writes the referee's rule form: every rule the system measures, in a
referee's words (``taegeuk_1_referee_text.yaml``), with its deduction, the system's limit and
boxes to mark. It is opened after the evaluation form and shows no result of a recording.
Needs ``pip install -e ".[docs]"``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.poomsae_scoring import load_poomsae_spec  # noqa: E402
from src.poomsae_scoring.contracts import ScoringContractError, load_yaml_mapping  # noqa: E402
from src.poomsae_scoring.picture_readings import load_picture_readings  # noqa: E402
from src.poomsae_scoring.rule_events import STATE_LABELS, format_value, reason_label  # noqa: E402
from src.poomsae_scoring.technique_rule_measures import RULE_MEASURES  # noqa: E402
from src.poomsae_scoring.technique_rules import (  # noqa: E402
    DECIDING_MODES,
    DEVIATION,
    FOOT_LENGTH_UNIT,
    PERFORMANCE_MEASURES,
    check_catalogue_matches_spec,
    load_technique_rules,
    rule_applies_to_movement,
)

RULES_DIR = ROOT / "config" / "scoring" / "technique_rules"
REFEREE_TEXT_KEYS = {"schema_version", "title", "deductions", "sections", "rules"}
TEXT_KEYS = {
    "schema_version", "edition", "date", "form", "poomsae_title", "sections", "bases", "scoring", "presentation",
    "changes",
    "findings", "owner_decisions", "movement_notes", "general_questions", "blind_review", "picture_questions",
    "sources", "limits",
}
CROPS = {  # joints that set the crop, margin as a share of its size, width / height
    "body": (tuple(range(23)), 0.10, 0.75),
    "upper": ((0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), 0.22, 1.0),
    "head": ((0, 1, 2, 3, 4), 1.00, 1.0),
    "feet": (tuple(range(13, 23)), 0.12, 1.0),
}
MODES = {
    "limit": ("SINIRI DENETLER", "#A32E2A"),
    "detection": ("AÇIK HATAYI ARAR", "#A35A12"),
    "picture": ("HATA RESMİNE BAKAR", "#8A3B73"),
    "deviation": ("SAPMAYI GÖSTERİR", "#0F766E"),
    "measure": ("YALNIZ ÖLÇER", "#2F5F9E"),
    "none": ("ÖLÇMEZ", "#6B6B6B"),
}
DECISION_LABELS = {"resolved": "Çözüldü", "adopted": "Uygulanıyor", "open": "Uzmandan bekleniyor"}
DIRECTION_TEXT = {"initial_left": "Sola (Da{})", "initial_right": "Sağa (Ra{})",
                  "initial_forward": "İleri (Ga)", "initial_backward": "Geri (Na)"}
TECHNIQUES = {"arae_makki": "Arae-makki", "momtong_an_makki": "Momtong an-makki", "eolgul_makki": "Eolgul-makki",
              "ap_chagi": "Ap-chagi", "kihap": "kihap"}
SIDES = {"left": "Sol", "right": "Sağ"}


# --- content ----------------------------------------------------------------------


def load_document_text(path: str | Path, catalogue: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Load the text and refuse it when it no longer fits the catalogue."""
    text = load_yaml_mapping(Path(path), label="document text")
    if set(text) != TEXT_KEYS or text["schema_version"] != 1:
        raise ScoringContractError(f"document text keys must be exactly {sorted(TEXT_KEYS)}")
    rules = {rule["id"] for rule in catalogue["rules"]}
    decisions = catalogue["decisions"]
    movements = {item["movement_id"] for item in spec["movements"]}

    def same(found: Any, expected: Any, label: str) -> None:
        if set(found) != set(expected):
            raise ScoringContractError(f"document text {label} differ: {sorted(set(found) ^ set(expected))}")

    def known(found: Any, allowed: Any, label: str) -> None:
        if set(found) - set(allowed):
            raise ScoringContractError(f"document text has unknown {label}: {sorted(set(found) - set(allowed))}")

    same(text["sections"], {rule["section"] for rule in catalogue["rules"]}, "sections")
    same(text["bases"], catalogue["bases"], "bases")
    same(text["findings"], decisions, "findings")
    known(text["owner_decisions"], decisions, "owner decisions")
    known(text["movement_notes"], movements, "movements")
    known(text["blind_review"], movements, "movements")
    listed = {source["id"] for source in text["sources"]}
    codes = {"L1–L5" if re.fullmatch(r"L\d", code) else code for code in catalogue["sources"]}
    known(codes, listed, "source codes")

    asked: set[str] = set()
    for item in text["general_questions"]:
        known(item["topics"], rules | set(decisions), "question topics")
        asked.update(item["topics"])
    # A decision the system already applies still needs the expert's approval.
    unsettled = {key for key, value in decisions.items() if value["status"] != "resolved"}
    missing = unsettled - asked - set(text["owner_decisions"])
    if missing:
        raise ScoringContractError(f"decisions without an expert question: {sorted(missing)}")
    for item in text["picture_questions"]:
        known(item.get("asks", []), rules, "asked rules")
        asked.update(item.get("asks", []))
    # A limit the project set itself (not the current WT rule, not under a decision) is asked as well.
    own_limits = {
        rule["id"] for rule in catalogue["rules"]
        if rule["check"]["mode"] in {"limit", DEVIATION} and not rule["basis"].startswith("current_")
        and not rule["decisions"]
    }
    if own_limits - asked:
        raise ScoringContractError(f"limits without an expert question: {sorted(own_limits - asked)}")
    for item in text["picture_questions"]:
        known((rule for _, rule in item["rules"]), rules, "result rules")
        known((movement for movement, _ in item["rules"]), movements, "result movements")
        known((picture["crop"] for picture in item["pictures"]), CROPS, "crops")
    return text


def question_numbers(text: dict[str, Any]) -> dict[str, str]:
    numbers: dict[str, list[str]] = {}
    for number, item in enumerate(text["general_questions"], start=1):
        for topic in item["topics"]:
            numbers.setdefault(topic, []).append(f"C{number}")
    return {topic: ", ".join(items) for topic, items in numbers.items()}


def describe_check(rule: dict[str, Any]) -> tuple[str, str, str]:
    """Label, colour and one-sentence description of what the system does with a rule."""
    check = rule["check"]
    label, colour = MODES[check["mode"]]
    if check["mode"] == "none":
        return label, colour, f"Neden: {reason_label(check['reason'])}."
    measure = check["measure"]
    name = RULE_MEASURES[measure].label if measure in RULE_MEASURES else PERFORMANCE_MEASURES[measure][0]
    parts = [f"Ölçüm: {name}."]
    if check["target"]:
        parts.append(f"İstenen: {check['target']}.")
    if check["mode"] == "measure":
        parts.append(f"Neden: {reason_label(check['reason'])}.")
    elif check["unit"] == FOOT_LENGTH_UNIT:
        parts.append("Sporcunun ayak boyu ya da ayak boyu aralığı gerekir.")
    if check["mode"] == "picture":
        parts.append("Resim kadar kötü değilse yalnız ölçüm gösterir.")
    if check["mode"] == DEVIATION:
        parts.append("Açık sapmayı gösterir, hata saymaz.")
    return label, colour, " ".join(parts)


def turkish_lower(value: str) -> str:
    """``str.lower`` turns İ into two characters and I into i; Turkish needs i and ı."""
    return value.replace("İ", "i").replace("I", "ı").lower()


def movement_levels(spec: dict[str, Any]) -> dict[str, int]:
    """Da/Ra level of each movement: it grows when the athlete walks forward."""
    levels: dict[str, int] = {}
    level, previous = 1, None
    for item in spec["movements"]:
        if item["direction"] == "initial_forward" and previous != "initial_forward":
            level += 1
        levels[item["movement_id"]] = level
        previous = item["direction"]
    return levels


def movement_row(movement: dict[str, Any], level: int, catalogue: dict[str, Any]) -> dict[str, str]:
    lead, stance = movement["stance"].split("_", 1)
    names, hand = [], ""
    for item in movement["techniques"]:
        if item["technique_id"] == "momtong_jireugi":
            names.append("Momtong " + ("bandae" if item["side"] == lead else "baro") + " jireugi")
        else:
            names.append(TECHNIQUES[item["technique_id"]])
        if item["technique_id"] not in {"ap_chagi", "kihap"}:
            hand = SIDES[item["side"]]
    return {
        "id": movement["movement_id"],
        "direction": DIRECTION_TEXT[movement["direction"]].format(level),
        "step": catalogue["movements"][movement["movement_id"]]["turn_from_previous"],
        "stance": f"{SIDES[lead]} {stance.replace('_', '-')}",
        "technique": " + ".join(names),
        "hand": hand,
        "rules": _rule_summary(movement, catalogue),
    }


def _rule_summary(movement: dict[str, Any], catalogue: dict[str, Any]) -> str:
    sections: dict[str, list[tuple[str, bool]]] = {}
    for rule in catalogue["rules"]:
        if rule["section"] != "G" and rule["applies_to"]["scope"] == "movement":
            sections.setdefault(rule["section"], []).append((rule["id"], rule_applies_to_movement(rule, movement)))
    parts = []
    for section, items in sections.items():
        used = [rule_id for rule_id, applies in items if applies]
        unused = [rule_id for rule_id, applies in items if not applies]
        if not used:
            continue
        if not unused:
            parts.append(section)
        elif len(unused) < len(used) and section != "SQ":
            parts.append(f"{section} ({', '.join(unused)} hariç)")
        else:
            parts.extend(used)
    return ", ".join(parts)


# --- pictures ---------------------------------------------------------------------


def picture_requests(text: dict[str, Any]) -> list[tuple[int, str]]:
    wanted = {(frame, "body") for frame in text["blind_review"].values()}
    for item in text["picture_questions"]:
        wanted.update((picture["frame"], picture["crop"]) for picture in item["pictures"])
    return sorted(wanted)


def load_pictures(
    text: dict[str, Any], cameras: list[tuple[str, Path]], keypoints_csv: Path,
) -> dict[tuple[int, str, int], bytes]:
    """JPEG crops without any drawing on them, keyed by (frame, crop, camera number)."""
    import cv2
    import numpy as np

    from src.poomsae_scoring.error_video import _load_observed_2d
    from src.poomsae_scoring.rule_review import _read_frames

    wanted = picture_requests(text)
    frames = {frame for frame, _ in wanted}
    observed = _load_observed_2d(
        keypoints_csv, camera_ids={name for name, _ in cameras}, active_frames=frames, joint_indices=set(range(23)),
    )
    pictures: dict[tuple[int, str, int], bytes] = {}
    for number, (camera, path) in enumerate(cameras, start=1):
        images = _read_frames(path, frames)
        for frame, crop in wanted:
            joints, margin, aspect = CROPS[crop]
            points = np.asarray([
                observed[(camera, frame, joint)][:2] for joint in joints if (camera, frame, joint) in observed
            ])
            if len(points) < 2:
                raise ScoringContractError(f"{camera} frame {frame} has too few points for a {crop} crop")
            low, high = points.min(axis=0), points.max(axis=0)
            size = (high - low) * (1.0 + 2.0 * margin)
            if crop == "head":
                size[:] = size.max()
            # Stay inside the camera picture: no invented border around the athlete.
            image_height, image_width = images[frame].shape[:2]
            height = min(max(size[1], size[0] / aspect), image_height, image_width / aspect)
            half = np.array([height * aspect, height]) / 2.0
            centre = np.clip((low + high) / 2.0, half, np.array([image_width, image_height]) - half)
            out_height = 720
            out = (int(round(out_height * aspect)), out_height)
            scale = out_height / height
            matrix = np.array([[scale, 0.0, out[0] / 2 - scale * centre[0]],
                               [0.0, scale, out[1] / 2 - scale * centre[1]]])
            image = cv2.warpAffine(
                images[frame], matrix, out, flags=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
                borderMode=cv2.BORDER_REPLICATE,
            )
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                raise RuntimeError(f"picture could not be encoded: {camera} {frame}")
            pictures[(frame, crop, number)] = encoded.tobytes()
    return pictures


# --- PDF --------------------------------------------------------------------------


class _Pdf:
    """Shared fonts, styles and building blocks."""

    def __init__(self) -> None:
        try:
            from reportlab.lib import colors
            from reportlab.lib.styles import ParagraphStyle
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
        except ImportError as exc:
            raise SystemExit('reportlab is missing; install it with: pip install -e ".[docs]"') from exc
        fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for name, file in (("Doc", "arial.ttf"), ("Doc-Bold", "arialbd.ttf"), ("Doc-Korean", "malgun.ttf")):
            if not (fonts / file).is_file():
                raise SystemExit(f"Required font is missing: {fonts / file}")
            pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
        pdfmetrics.registerFontFamily("Doc", normal="Doc", bold="Doc-Bold", italic="Doc", boldItalic="Doc-Bold")
        self.colors = colors
        self.ink, self.muted = colors.HexColor("#1D2B36"), colors.HexColor("#5D6B76")
        self.blue, self.line = colors.HexColor("#1B4965"), colors.HexColor("#C9D3DA")

        def style(name: str, size: float, **extra: Any) -> ParagraphStyle:
            extra.setdefault("textColor", self.ink)
            return ParagraphStyle(name, fontName=extra.pop("fontName", "Doc"), fontSize=size, leading=size * 1.28, **extra)

        self.styles = {
            "title": style("title", 20, fontName="Doc-Bold", spaceAfter=4, textColor=self.blue),
            "h1": style("h1", 14, fontName="Doc-Bold", spaceBefore=10, spaceAfter=4, textColor=self.blue, keepWithNext=1),
            "h2": style("h2", 11, fontName="Doc-Bold", spaceBefore=9, spaceAfter=2, keepWithNext=1),
            "section": style("section", 11, fontName="Doc-Bold", spaceBefore=12, spaceAfter=2),
            "text": style("text", 9.2, spaceAfter=4),
            "note": style("note", 8, textColor=self.muted, spaceAfter=3),
            "cell": style("cell", 7.6),
            "cellb": style("cellb", 7.6, fontName="Doc-Bold"),
            "head": style("head", 7.8, fontName="Doc-Bold", textColor=colors.white),
            "form": style("form", 10, spaceAfter=4),
            "formb": style("formb", 10.5, fontName="Doc-Bold", spaceAfter=3),
            "caption": style("caption", 7.5, textColor=self.muted, alignment=1),
            "check": style("check", 8.4),
        }

    def p(self, text: str, style: str = "text", *, raw: bool = False) -> Any:
        from reportlab.platypus import Paragraph

        body = text if raw else escape(text)
        body = re.sub(r"([\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]+)", r'<font name="Doc-Korean">\1</font>', body)
        return Paragraph(body, self.styles[style])

    def table(self, head: list[str], rows: list[list[Any]], widths: list[float], *, zebra: bool = True) -> Any:
        from reportlab.platypus import LongTable, TableStyle

        data = [[self.p(item, "head") for item in head]]
        data += [[self.p(item, "cell") if isinstance(item, str) else item for item in row] for row in rows]
        commands: list[tuple] = [
            ("BACKGROUND", (0, 0), (-1, 0), self.blue), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, self.line),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        if zebra:
            commands.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [self.colors.white, self.colors.HexColor("#F4F7F9")]))
        return LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT", style=TableStyle(commands))

    def box(self, text: str, width: float, colour: str) -> Any:
        from reportlab.platypus import Table, TableStyle

        tone = self.colors.HexColor(colour)
        return Table([[self.p(text, "text", raw=True)]], colWidths=[width], hAlign="LEFT", style=TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.8, tone), ("LINEBEFORE", (0, 0), (0, -1), 4, tone),
            ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))

    def save(self, target: Path, story: list[Any], size: tuple[float, float], title: str, footer: str) -> int:
        from reportlab.platypus import SimpleDocTemplate

        def decorate(canvas: Any, document: Any) -> None:
            canvas.saveState()
            canvas.setFont("Doc", 7.5)
            canvas.setFillColor(self.muted)
            canvas.drawString(36, 20, footer)
            canvas.drawRightString(size[0] - 36, 20, f"Sayfa {document.page}")
            canvas.restoreState()

        target.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        document = SimpleDocTemplate(
            buffer, pagesize=size, leftMargin=36, rightMargin=36, topMargin=32, bottomMargin=38, title=title,
            author="TK3D",
        )
        document.build(story, onFirstPage=decorate, onLaterPages=decorate)
        with target.open("xb") as stream:  # never overwrites an earlier edition
            stream.write(buffer.getvalue())
        return document.page


def _flowables(pdf: _Pdf) -> tuple[type, type, type]:
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.platypus import Flowable

    class Choices(Flowable):
        """Empty boxes with labels, for pen or on-screen marking."""

        def __init__(self, label: str, options: list[str]) -> None:
            super().__init__()
            self.label, self.options, self.rows, self.height = label, options, [], 0.0

        def wrap(self, available: float, _height: float) -> tuple[float, float]:
            start = stringWidth(self.label, "Doc-Bold", 9) + 8 if self.label else 0.0
            x, y, self.rows = start, 0, []
            for option in self.options:
                needed = 12 + stringWidth(option, "Doc", 9) + 12
                if x + needed > available + 12 and x > start:
                    x, y = start, y + 1
                self.rows.append((x, y, option))
                x += needed
            self.height = 15.0 * (y + 1) + 2
            return available, self.height

        def draw(self) -> None:
            canvas = self.canv
            canvas.setFillColor(pdf.ink)
            canvas.setFont("Doc-Bold", 9)
            canvas.drawString(0, self.height - 12, self.label)
            canvas.setFont("Doc", 9)
            for x, row, option in self.rows:
                base = self.height - 12 - 15 * row
                canvas.setStrokeColor(pdf.ink)
                canvas.rect(x, base - 1, 8, 8, stroke=1, fill=0)
                canvas.drawString(x + 12, base, option)

    class Lines(Flowable):
        def __init__(self, count: int, gap: float = 17.0) -> None:
            super().__init__()
            self.count, self.gap = count, gap

        def wrap(self, available: float, _height: float) -> tuple[float, float]:
            self.width = available
            return available, self.count * self.gap

        def draw(self) -> None:
            self.canv.setStrokeColor(pdf.line)
            for index in range(self.count):
                self.canv.line(0, index * self.gap + 2, self.width, index * self.gap + 2)

    class Diagram(Flowable):
        """Bird's-eye order of the 18 movements, placed from the spec's directions."""

        def __init__(self, spec: dict[str, Any]) -> None:
            super().__init__()
            self.spec, self.levels = spec, movement_levels(spec)

        def wrap(self, available: float, _height: float) -> tuple[float, float]:
            self.width = available
            return available, 300

        def draw(self) -> None:
            canvas, centre = self.canv, self.width / 2
            row = {1: 40.0, 2: 135.0, 3: 230.0}
            canvas.setStrokeColor(pdf.muted)
            canvas.setLineWidth(1)
            canvas.line(centre, 40, centre, 268)
            for level, y in row.items():
                canvas.line(centre - 250, y, centre + 250, y)
                canvas.setFillColor(pdf.muted)
                canvas.setFont("Doc", 9)
                canvas.drawRightString(centre - 256, y - 3, f"Da{level}")
                canvas.drawString(centre + 256, y - 3, f"Ra{level}")
            used: Counter[tuple[str, int]] = Counter()
            for item in self.spec["movements"]:
                name, direction = item["movement_id"], item["direction"]
                level = self.levels[name]
                slot = used[direction, level]
                used[direction, level] += 1
                if direction in {"initial_left", "initial_right"}:
                    sign = -1 if direction == "initial_left" else 1
                    self._box(centre + sign * (95 + 100 * slot), row[level], name)
                elif direction == "initial_forward":
                    self._box(centre - 24 + 48 * slot, (row[level - 1] + row[level]) / 2, name, 42)
                else:
                    canvas.setFillColor(pdf.ink)
                    canvas.setFont("Doc", 9)
            back = [item["movement_id"] for item in self.spec["movements"] if item["direction"] == "initial_backward"]
            canvas.drawString(centre + 60, 182 - 3, f"Dönüş yolu: {' ve '.join(back)}, orta çizgiden geriye (Na)")
            canvas.setFont("Doc-Bold", 10)
            canvas.drawCentredString(centre, 280, "Ga (ileri)")
            canvas.drawString(centre - 330, 280, "Sporcunun SOLU (Da)")
            canvas.drawRightString(centre + 330, 280, "Sporcunun SAĞI (Ra)")
            canvas.setFont("Doc", 9)
            canvas.drawCentredString(centre, 14, "Na: başlangıç. Sporcu yukarıya (Ga) bakar.")

        def _box(self, x: float, y: float, name: str, width: float = 60) -> None:
            canvas = self.canv
            canvas.setFillColor(pdf.colors.HexColor("#E4EEF5"))
            canvas.setStrokeColor(pdf.blue)
            canvas.roundRect(x - width / 2, y - 11, width, 22, 4, stroke=1, fill=1)
            canvas.setFillColor(pdf.ink)
            canvas.setFont("Doc-Bold", 10)
            canvas.drawCentredString(x, y - 4, name)

    return Choices, Lines, Diagram


def build_form(
    pdf: _Pdf, text: dict[str, Any], catalogue: dict[str, Any], spec: dict[str, Any],
    pictures: dict[tuple[int, str, int], bytes], fps: float,
) -> list[Any]:
    """The expert form. It takes no rule results on purpose."""
    from reportlab.platypus import CondPageBreak, Image, KeepTogether, PageBreak, Spacer, Table, TableStyle

    Choices, Lines, _ = _flowables(pdf)
    width = 511.0  # A4 portrait minus the margins and the frame padding

    def picture(frame: int, crop: str, camera: int, box_width: float, label: str = "") -> Any:
        image = Image(io.BytesIO(pictures[(frame, crop, camera)]), width=box_width, height=box_width / CROPS[crop][2])
        seconds = f"{frame / fps:.2f}".replace(".", ",")
        caption = " · ".join(item for item in (label, f"Kamera {camera}", f"{seconds} sn") if item)
        return [image, pdf.p(caption, "caption")]

    plain = TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ])
    story: list[Any] = [
        pdf.p("Taegeuk 1 uzman değerlendirme formu", "title"),
        pdf.p(f"{text['form']['edition']}. sürüm · {text['form']['date']} · TK3D projesi", "note"),
        pdf.p("TK3D, Taegeuk 1'i iki kamerayla inceleyen bir araştırma projesidir. Puan vermez; yalnız incelenecek "
              "noktaları gösterir. Yanıtlarınız kuralların sınırlarını belirlemek ve sistemi bağımsız bir görüşle "
              "karşılaştırmak için kullanılacak. Bu yüzden formda sistemin sonuçları yer almıyor.", "form"),
        pdf.p("Nasıl doldurulur?", "h2"),
        pdf.p("<b>1.</b> Bölümleri sırayla doldurun: önce A, sonra B, en son C. Yeni bir bölüme geçtikten sonra "
              "öncekini değiştirmeyin.", "form", raw=True),
        pdf.p("<b>2.</b> A ve B için resimlerle birlikte iki kamera videosunu da izleyin: Kamera_1.mp4 ve "
              "Kamera_2.mp4. Videonun sol üst köşesinde kamera adı ve süre yazar; resimlerin altındaki süre, videodaki "
              "andır. Videoyu yavaşlatarak izleyebilirsiniz. Karar verilemiyorsa “Anlaşılmıyor” işaretleyin.",
              "form", raw=True),
        pdf.p("<b>3.</b> Bilmediğiniz bir sınır için tahmin yürütmeyin, “belirlenmedi” yazın. Dayandığınız kural veya "
              "kitap varsa adını ve sayfasını da yazın.", "form", raw=True),
        pdf.p("<b>4.</b> Yazdırıp elle doldurabilir ya da yanıtları numarasıyla mesaj olarak yazabilirsiniz. "
              "Örnek: “A3: hata yok”, “C2: belirlenmedi”. Doldurduğunuz formu, size gönderen kişiye geri gönderin.",
              "form", raw=True),
        pdf.p("Kayıt hakkında", "h2"),
        pdf.p(f"Tek sporcu ve tek deneme var. Kayıt yalnız ilk altı hareketi ({', '.join(text['blind_review'])}) içeriyor. "
              "Sporcu günlük kıyafetli ve ayakkabılı. A bölümündeki resimler, teknikten sonra ellerin en yavaş olduğu "
              "andan seçildi. M06'da başın üstü iki kamerada da görüntünün dışında kalıyor.",
              "form"),
        pdf.p("<b>Gizlilik:</b> Resimlerde ve videolarda sporcunun yüzü, bazı karelerde arkada oturan bir kişi "
              "görünüyor. Formu ve videoları başkalarıyla paylaşmayın.",
              "form", raw=True),
        pdf.p("Değerlendiren", "h2"),
        Table([
            [pdf.p("Ad veya kod", "form"), Lines(1, 20)],
            [pdf.p("Görev ve belge (hakem, antrenör, dan)", "form"), Lines(1, 20)],
            [pdf.p("Tarih", "form"), Lines(1, 20)],
        ], colWidths=[210, width - 210], hAlign="LEFT", style=TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ])),
        Choices("Esas aldığınız kural:", ["Güncel WT", "Türkiye Taekwondo Federasyonu", "Diğer (yazın)"]),
        Choices("İki kamera videosunu izlediniz mi?", ["Evet", "Hayır, yalnız resimlere baktım"]),
        Lines(1, 22),
        PageBreak(),
        pdf.p("A. Genel değerlendirme", "h1"),
        pdf.p("Her harekette gördüğünüz bütün hataları ve varsa kesintilerini yazın.", "form"),
    ]
    levels = movement_levels(spec)
    by_id = {item["movement_id"]: item for item in spec["movements"]}
    for number, (movement_id, frame) in enumerate(text["blind_review"].items(), start=1):
        row = movement_row(by_id[movement_id], levels[movement_id], catalogue)
        story.append(KeepTogether([
            pdf.p(f"A{number}. {movement_id}: " + turkish_lower(
                f"{row['direction'].split(' (')[0]}, {row['stance']}, {row['technique']} ({row['hand']} el)"
            ), "formb"),
            Table([[
                picture(frame, "body", 1, 138), picture(frame, "body", 2, 138),
                [Choices("", ["Hata yok", "Hata var", "Anlaşılmıyor"]),
                 pdf.p("Hatalar ve kesintileri:", "form"), Lines(8, 18)],
            ]], colWidths=[145, 145, width - 290], hAlign="LEFT", style=plain),
            Spacer(1, 6),
        ]))
    story += [
        PageBreak(),
        pdf.p("B. Görüntülü sorular", "h1"),
        pdf.p("Bu sorular belirli noktalara bakıyor. Sorulması, orada hata olduğu anlamına gelmez.", "form"),
    ]
    for number, item in enumerate(text["picture_questions"], start=1):
        shots = [
            (picture_item, camera)
            for picture_item in item["pictures"]
            for camera in ([picture_item["camera"]] if "camera" in picture_item else [1, 2])
        ]
        columns = min(len(shots), 4)
        cell = min(width / columns, 190.0)
        cells = [picture(shot["frame"], shot["crop"], camera, cell - 6, shot["label"]) for shot, camera in shots]
        grid = [cells[start:start + columns] for start in range(0, len(cells), columns)]
        story.append(KeepTogether([
            pdf.p(f"B{number}. {item['title']}", "formb"),
            pdf.p(item["question"], "form"),
            Table(grid, colWidths=[cell] * columns, hAlign="LEFT", style=plain),
            Choices("Hatalı olanlar:", item["options"]) if "options" in item
            else Choices("Değerlendirme:", ["Doğru", "Hata", "Anlaşılmıyor"]),
            Choices("Kesinti:", ["Yok", "−0,1", "−0,3", "Diğer (yazın)"]),
            pdf.p("Kabul sınırı, açıklama ve kaynak:", "form"), Lines(3),
            Spacer(1, 10),
        ]))
    rows = []
    for number, item in enumerate(text["general_questions"], start=1):
        rows.append([
            pdf.p(f"C{number}", "formb"),
            pdf.p(f'{escape(item["question"])} <font size="7" color="#5D6B76">({", ".join(item["topics"])})</font>',
                  "form", raw=True),
            Lines(3, 14),
        ])
    story += [
        CondPageBreak(260),
        pdf.p("C. Kural soruları", "h1"),
        pdf.p("Bu sorular resimlere değil, kuralın kendisine bakıyor. Kameranın ölçüm payı ayrıca hesaplanır; "
              "yanıtlarınıza eklemeyin.", "form"),
        Table(rows, colWidths=[30, 255, width - 285], hAlign="LEFT", style=TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, pdf.line),
            ("LEFTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 4),
        ])),
        pdf.p("Eklemek istedikleriniz", "h2"), Lines(3, 18),
    ]
    return story


def build_catalogue(
    pdf: _Pdf, text: dict[str, Any], catalogue: dict[str, Any], spec: dict[str, Any], report: dict[str, Any],
    run_name: str,
) -> list[Any]:
    from reportlab.platypus import CondPageBreak, PageBreak, Spacer

    if report["catalogue"]["version"] != catalogue["version"]:
        raise ScoringContractError("the rule report was made with another catalogue version")
    _, _, Diagram = _flowables(pdf)
    width = 757.0  # A4 landscape minus the margins and the frame padding
    rules, decisions = catalogue["rules"], catalogue["decisions"]
    modes = Counter(rule["check"]["mode"] for rule in rules)
    deciding = sum(modes[mode] for mode in DECIDING_MODES)
    numbers = question_numbers(text)

    def label(value: str, colour: str, detail: str = "") -> Any:
        return pdf.p(f'<font color="{colour}"><b>{escape(value)}</b></font><br/>{escape(detail)}', "cell", raw=True)

    matrix = []
    for key, name in (("yes", "Evet"), ("partial", "Kısmi"), ("no", "Hayır")):
        counts = Counter(rule["check"]["mode"] for rule in rules if rule["measurable"] == key)
        matrix.append([name, *(str(counts[mode]) for mode in MODES), str(sum(counts.values()))])
    matrix.append(["Toplam", *(str(modes[mode]) for mode in MODES), str(len(rules))])
    story: list[Any] = [
        pdf.p(f"{text['poomsae_title']} kural kataloğu · {text['edition']}. sürüm", "title"),
        pdf.p(f"{text['date']} · {len(rules)} kural · {len(spec['movements'])} hareket · {len(decisions)} karar · "
              f"kod kataloğu {catalogue['version']}", "note"),
        pdf.box("<b>Durum: taslak, uzman onayı bekliyor.</b> Bütün kurallar sistemde kayıtlı ve bu belge doğrudan "
                f"sistemin kataloğundan üretildi. {len(rules)} kuralın {deciding} tanesi hata adayı, "
                f"{modes[DEVIATION]} tanesi yalnız sapma gösterebilir. "
                "Sistem <b>puan veya kesinti üretmez</b>; her adayı uzman incelemelidir.", width, "#1B4965"),
        Spacer(1, 5),
        pdf.box("<b>Uzmana önce yalnız uzman formunu gönderin.</b> Bu belgenin 5. bölümünde sistemin sonuçları var; "
                "uzman bunları form dolmadan görürse yanıtı etkilenebilir.", width, "#A35A12"),
        pdf.p("Nasıl okunur?", "h1"),
        pdf.p("Her satır tek bir kuraldır. Kurallar kaynaklardan özetlenmiştir, birebir çeviri değildir. “Yorum” yazan "
              "yerlerde sonuç kaynakta doğrudan geçmez."),
        pdf.table(["Sistem ne yapıyor?", "Anlamı", "Kural"], [
            [label(*MODES["limit"]), "Kaynaktaki sayıyı denetler ve hata adayı gösterebilir. Bunun için ölçüm aralığının "
             "tamamı sınırın dışında olmalı; aralık sınırı içine alırsa sonuç “sınırda” olur.", str(modes["limit"])],
            [label(*MODES["detection"]), "Yanlış ayak, el, yön veya bölge gibi açık bir hatayı arar ve hata adayı "
             "gösterebilir. Eşiği yalnız olayı yakalamak içindir, hakem toleransı değildir.", str(modes["detection"])],
            [label(*MODES["picture"]), "Kılavuzun −0,1 hata resmiyle karşılaştırır. Hata adayı yalnız ölçüm payıyla "
             "birlikte resimden de kötüyse gösterilir; yalnız değer kötüyse sonuç “sınırda” olur. Resim kadar kötü "
             "değilse “uygun” demez, yalnız ölçümü gösterir. Sınırlar resimlerden okundu (bölüm 3.11), kaynakta yazmaz.",
             str(modes["picture"])],
            [label(*MODES[DEVIATION]), "Eğitim kaynağının ya da kılavuzun doğru tarifinden açık ayrılığı gösterir. Hata "
             "adayı değildir, çünkü kaynak bunu hata diye yazmaz. Sınır kaynakta yazmaz; Kukkiwon gösterisinden ya da "
             "başka bir kaynaktan hesaplandı. Değer sınırı geçer ama ölçüm payı yetmezse sonuç “sınırda” olur.",
             str(modes[DEVIATION])],
            [label(*MODES["measure"]), "Değeri gösterir, hata kararı vermez. Nedeni kuralın yanında yazar.",
             str(modes["measure"])],
            [label(*MODES["none"]), "Bu sistem ölçmez. Nedeni kuralın yanında yazar.", str(modes["none"])],
        ], [150, width - 200, 50]),
        Spacer(1, 6),
        pdf.table(["İskeletten ölçülebilir mi?", *(value[0] for value in MODES.values()), "Toplam"], matrix,
                  [117, 92, 100, 112, 104, 84, 62, 86]),
        pdf.p("“Kısmi” kurallar dolaylı ölçülür ya da el, yüz noktaları veya hakem kontrolü ister. Ölçülebilir olmak, "
              "ölçümün doğrulandığı anlamına gelmez.", "note"),
        PageBreak(),
        pdf.p("Dayanaklar", "h1"),
        pdf.table(["Dayanak", "Anlamı", "Hata adayı gösterebilir mi?"], [
            [pdf.p(value["label"], "cellb"), text["bases"][key],
             "Evet, kuralın ölçümü de uygunsa" if value["decidable"] else "Hayır"]
            for key, value in catalogue["bases"].items()
        ], [150, width - 300, 150]),
        pdf.p("Önceki sürümden beri ne değişti?", "h1"),
        pdf.table(["Tür", "Yer", "Değişiklik"], [
            [pdf.p(kind, "cellb"), where, change] for kind, where, change in text["changes"]
        ], [80, 130, width - 210]),
        PageBreak(),
        pdf.p("1. Puanlama (güncel WT kuralı, bilgi için)", "h1"),
        pdf.table(["Bölüm", "Puan", "Nasıl değerlendirilir?", "Kaynak"],
                  [[pdf.p(row[0], "cellb"), *row[1:]] for row in text["scoring"]], [150, 50, width - 320, 120]),
        pdf.p("Sunum: üç başlık, her biri 2,0 puan (A s.26–27)", "h2"),
        pdf.table(["Başlık", "Puan", "Beklenen", "Puanı düşüren özellikler"],
                  [[pdf.p(row[0], "cellb"), *row[1:]] for row in text["presentation"]],
                  [120, 45, (width - 165) / 2, (width - 165) / 2]),
        pdf.p("Sunum puanı otomatik hesaplanmaz; hakem puanlarıyla yapılmış bir kalibrasyon yok.", "note"),
        PageBreak(),
        pdf.p("2. 18 hareketin sırası ve yönleri", "h1"),
        pdf.p("Şema kuş bakışıdır. Sol ve sağ, başlangıçta Ga'ya bakan sporcuya göredir. Yerleşim sistemin kullandığı "
              "yönlerden çizildi."),
        Diagram(spec),
        pdf.p("Yönler, adımlar ve duruşlar: D s.244–251. Yön kontrolü: V (M02, M07–M09 ve M17). Dönüş açıları yön "
              "değişiminden hesaplandı. Blok yapan el kitaptaki fotoğraf ve tanımlardan, yumruk atan el bandae/baro "
              "tanımından (D s.181) alındı.", "note"),
        PageBreak(),
        pdf.p("Hareket kartları", "h1"),
    ]
    levels = movement_levels(spec)
    cards = []
    for movement in spec["movements"]:
        row = movement_row(movement, levels[movement["movement_id"]], catalogue)
        cards.append([
            pdf.p(row["id"], "cellb"), row["direction"], row["step"], row["stance"], row["technique"], row["hand"],
            row["rules"], text["movement_notes"].get(row["id"], ""),
        ])
    story += [
        pdf.table(["No", "Yön", "Adım / dönüş", "Duruş", "Teknik", "Aktif el", "Uygulanan kurallar", "Not"], cards,
                  [32, 66, 118, 76, 138, 42, 167, 118]),
        pdf.p("“AS”, “JR” gibi kısaltmalar o bölümdeki harekete özel bütün kuralları kapsar. Genel kurallar (G) "
              "tabloda ayrıca yazılmadı. Tekmeli hareketlerde aktif el, yumruğu atan eldir.", "note"),
        PageBreak(),
        pdf.p("3. Kurallar", "h1"),
    ]
    for number, (section, info) in enumerate(text["sections"].items(), start=1):
        rows = []
        for rule in (item for item in rules if item["section"] == section):
            related = f" Karar: {', '.join(rule['decisions'])}." if rule["decisions"] else ""
            if rule["id"] in numbers:
                related += f" Uzman formu: {numbers[rule['id']]}."
            basis = catalogue["bases"][rule["basis"]]["label"]
            rows.append([
                pdf.p(rule["id"], "cellb"), rule["correct"], rule["error"],
                pdf.p(f"<b>{escape(basis)}</b><br/>{escape(rule['source'])}.{escape(related)}", "cell", raw=True),
                label(*describe_check(rule)),
            ])
        # keepWithNext would move a whole table to the next page, so keep room instead.
        story += [
            CondPageBreak(130),
            pdf.p(f"3.{number} {info['title']} ({section})", "section"), pdf.p(info["intro"], "note"),
            pdf.table(["Kural", "Doğru uygulama", "Hata", "Dayanak ve kaynak", "Sistem ne yapıyor?"], rows,
                      [40, 195, 156, 134, 232]),
        ]
    story += [
        PageBreak(),
        pdf.p("3.11 Hata resimlerinden okunan sınırlar", "section"),
        pdf.p("2014 kılavuzundaki (B) çizimlerde eklemler iskelet gibi işaretlendi ve kuralın ölçüsü çizimden hesaplandı. "
              "Sınır, en hoşgörülü okumaya okuma payı dışa doğru eklenip sporcunun lehine yuvarlanarak bulunur (üç okuması olan AS-01 yuvarlanmaz). Doğru "
              "çizim her zaman sınırların içindedir. Yüzde, gövde boyunun (omuz–kalça) yüzdesidir. Bu sayılar kaynakta "
              "yazmaz ve uzman onayı bekler (K-01). Noktaların koordinatları guideline_picture_readings.yaml dosyasında.", "note"),
        pdf.table(["Kural", "Ölçü", "Sayfa", "Doğru çizim", "Hata resmi (az / alçak / içeri)", "Hata resmi (çok / yüksek / dışarı)",
                   "Okuma payı", "Sınır"], _picture_rows(pdf, rules), [40, 212, 40, 82, 124, 130, 52, 77]),
    ]
    decision_rows = []
    for key, value in decisions.items():
        owner = key in text["owner_decisions"]
        status = "Proje sahibinden bekleniyor" if owner else DECISION_LABELS[value["status"]]
        decision_rows.append([
            pdf.p(key, "cellb"), pdf.p(value["topic"], "cellb"), status, text["findings"][key], value["note"],
            numbers.get(key, "–"),
        ])
    story += [
        PageBreak(),
        pdf.p("4. Kaynak çelişkileri ve kararlar", "h1"),
        pdf.p("“Uzmandan bekleniyor” olan kararlara bağlı kurallar hata kararı vermez. “Soru” sütunu uzman formundaki "
              "numaradır. Uygulanan kararlarda da uzman onayı gerekir."),
        pdf.table(["No", "Konu", "Durum", "Kaynaklarda ne var?", "Sistemde şu an", "Soru"], decision_rows,
                  [34, 108, 80, 284, 216, 35]),
        PageBreak(),
        pdf.p("5. Sistemin sonuçları (uzman formu dolduktan sonra bakın)", "h1"),
        pdf.p(f"Koşu: {run_name}. Tek sporcunun M01–M06 kaydı. Bu sonuçlar puan değildir ve uzman değerlendirmesiyle "
              "henüz karşılaştırılmadı. “Uygun”, yalnız ölçülen kural için geçerlidir; hareketin hatasız olduğunu göstermez."),
        pdf.p("Bölüm A: hareketler", "h2"),
        pdf.table(["Soru", "Hata adayı", "Sapma", "Sınırda", "Uygun", "Yalnız ölçüm", "Ölçülemedi"],
                  _result_rows(pdf, text, report), [54, 180, 130, 220, 48, 62, 63]),
        pdf.p("Bölüm B: görüntülü sorular", "h2"),
        pdf.table(["Soru", "Kural sonuçları", "İnceleme notu (kural sonucu değildir)"],
                  _question_rows(pdf, text, report), [130, 313, 314]),
        PageBreak(),
        pdf.p("6. Kaynaklar ve sınırlar", "h1"),
        pdf.table(["Kod", "Kaynak", "Tarih", "Kullanım"], [
            [pdf.p(source["id"], "cellb"), pdf.p(_source_title(source), "cell", raw=True), source["date"], source["use"]]
            for source in text["sources"]
        ], [40, 340, 80, width - 460]),
        pdf.p("Sınırlar", "h2"),
        *(pdf.p(f"• {item}") for item in text["limits"]),
    ]
    return story


def rule_check_limit(rule: dict[str, Any]) -> str:
    """The number the code holds the rule to, or what it does instead, in a few words."""
    check = rule["check"]
    if check["mode"] == "none":
        return "Ölçülmüyor"
    if check["mode"] == "measure":
        return "Ölçülür, karar yok"
    if check["mode"] == "detection":
        return "Açık hata aranır"
    number = _plain_limits(check["limits"], check["operator"], check["unit"])
    return number + (" (resimden)" if check["mode"] == "picture" else "")


def _plain_limits(limits: list[float], operator: str, unit: str | None) -> str:
    """0,2 sn, %20, 45° and 1,29 … 3,07 ayak boyu: written as a referee would write them."""

    def number(value: float) -> str:
        return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",").replace("-", "−")

    def one(value: float, with_unit: bool = True) -> str:
        if unit == "percent":
            return "%" + number(value)
        suffix = {"deg": "°", "cm": " cm", "sec": " sn", "foot_length": " ayak boyu"}.get(unit or "", "")
        return number(value) + (suffix if with_unit or unit == "deg" else "")

    if operator == "min":
        return f"en az {one(limits[0])}"
    if operator == "max":
        return f"en çok {one(limits[0])}"
    return f"{one(limits[0], with_unit=False)} … {one(limits[1])}"


def load_referee_text(path: str | Path, catalogue: dict[str, Any]) -> dict[str, Any]:
    """The referee's wording; refused when a measured rule, a section or a basis is missing."""
    text = load_yaml_mapping(Path(path), label="referee text")
    if set(text) != REFEREE_TEXT_KEYS or text["schema_version"] != 1:
        raise ScoringContractError(f"referee text keys must be exactly {sorted(REFEREE_TEXT_KEYS)}")
    measured = [rule for rule in catalogue["rules"] if rule["check"]["mode"] != "none"]
    written = set(text["rules"])
    if written != {rule["id"] for rule in measured}:
        raise ScoringContractError(f"referee text rules differ: {sorted(written ^ {rule['id'] for rule in measured})}")
    if set(text["sections"]) != {rule["section"] for rule in measured}:
        raise ScoringContractError("referee text sections differ from the measured rules")
    missing = {rule["basis"] for rule in measured} - set(text["deductions"])
    if missing:
        raise ScoringContractError(f"referee text has no deduction for {sorted(missing)}")
    for rule_id, entry in text["rules"].items():
        if not {"name", "correct", "error"} <= set(entry) or set(entry) - {"name", "correct", "error", "deduction", "note"}:
            raise ScoringContractError(f"referee text of {rule_id}: keys are invalid")
    return text


def referee_deduction(rule: dict[str, Any], referee: dict[str, Any]) -> str:
    return referee["rules"][rule["id"]].get("deduction") or referee["deductions"][rule["basis"]]


def has_tolerance(check: dict[str, Any]) -> bool:
    """A detection holds a real tolerance (45°, 5 cm), not just a sign such as "the right foot is in front"."""
    return any(value != 0 for value in check["limits"])


def referee_system(rule: dict[str, Any]) -> str:
    """What the system does with the rule, in a referee's words. It never deducts."""
    check = rule["check"]
    measure = check["measure"]
    label = RULE_MEASURES[measure].label if measure in RULE_MEASURES else PERFORMANCE_MEASURES[measure][0]
    if check["mode"] == "detection":
        if not has_tolerance(check):
            return f"Açık hatayı arar, bulursa hata adayı olarak gösterir. Baktığı: {label}."
        number = _plain_limits(check["limits"], check["operator"], check["unit"])
        return f"Açık hatayı arar. Baktığı: {label}. Sınır: {number}. Dışındaysa hata adayı gösterir."
    if check["mode"] == "measure":
        return f"Yalnız ölçer ve değeri gösterir, karar vermez. Ölçtüğü: {label}."
    number = _plain_limits(check["limits"], check["operator"], check["unit"])
    if check["mode"] == "picture":
        return (f"Ölçtüğü: {label}. Sınır: {number}; kılavuzdaki hata resimlerinden ölçüldü. Dışındaysa hata adayı "
                "gösterir.")
    if check["mode"] == DEVIATION:
        return f"Ölçtüğü: {label}. Sınır: {number}. Dışındaysa yalnız “sapma” gösterir, kesinti önermez."
    return f"Ölçtüğü: {label}. Sınır: {number}. Dışındaysa hata adayı gösterir."


def _movement_ranges(movements: list[str]) -> str:
    """M01, M02, M03, M05 → M01–M03, M05."""
    numbers = sorted(int(item[1:]) for item in movements)
    parts, first = [], numbers[0]
    for previous, current in zip(numbers, numbers[1:] + [None], strict=True):
        if current != previous + 1:
            parts.append(f"M{first:02d}" if first == previous else f"M{first:02d}–M{previous:02d}")
            first = current
    return ", ".join(parts)


def _stance_figure(pdf: _Pdf, kind: str) -> Any:
    """Bird's-eye stance sketch drawn here from the written measures; the front is up."""
    import math

    from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, PolyLine, String

    foot, half = 40.0, 7.5  # foot length and half width in points
    ink, accent, muted = pdf.ink, pdf.colors.HexColor("#A35A12"), pdf.muted

    def footprint(cx: float, cy: float, turn: float) -> list[Any]:
        rad = math.radians(turn)

        def place(x: float, y: float) -> tuple[float, float]:
            return cx + x * math.cos(rad) - y * math.sin(rad), cy + x * math.sin(rad) + y * math.cos(rad)

        outline = []
        for step in range(40):
            angle = 2 * math.pi * step / 40
            outline += place(half * math.cos(angle) * (1.0 + 0.2 * math.sin(angle)), foot / 2 * math.sin(angle))
        toe = place(0, foot / 2 - 5)
        return [Polygon(outline, fillColor=pdf.colors.HexColor("#DCE6EE"), strokeColor=ink, strokeWidth=0.9),
                Circle(toe[0], toe[1], 2.2, fillColor=ink, strokeColor=ink)]

    def text(x: float, y: float, value: str, anchor: str = "start", colour: Any = muted, size: float = 7.8) -> String:
        return String(x, y, value, fontName="Doc", fontSize=size, fillColor=colour, textAnchor=anchor)

    def dashed(x: float, y1: float, y2: float) -> Line:
        return Line(x, y1, x, y2, strokeColor=muted, strokeWidth=0.6, strokeDashArray=[2, 2])

    def measure(x1: float, y1: float, x2: float, y2: float) -> list[Any]:
        vertical = x1 == x2
        ticks = [Line(x - 3, y, x + 3, y) if vertical else Line(x, y - 3, x, y + 3) for x, y in ((x1, y1), (x2, y2))]
        for tick in ticks:
            tick.strokeColor, tick.strokeWidth = accent, 0.9
        return [Line(x1, y1, x2, y2, strokeColor=accent, strokeWidth=0.9), *ticks]

    def opening(cx: float, cy: float, turn: float, label: str) -> list[Any]:
        """The back foot's opening: straight ahead, the foot's own line and the arc between them."""
        rad = math.radians(turn)
        heel = (cx + foot / 2 * math.sin(rad), cy - foot / 2 * math.cos(rad))
        reach = foot * 1.05
        ahead = 90.0 + turn  # turn < 0 is outward to the right
        arc = []
        for step in range(13):
            angle = math.radians(ahead + (90.0 - ahead) * step / 12)
            arc += [heel[0] + 0.8 * reach * math.cos(angle), heel[1] + 0.8 * reach * math.sin(angle)]
        middle = math.radians((ahead + 90.0) / 2)
        return [
            Line(heel[0], heel[1], heel[0], heel[1] + reach, strokeColor=accent, strokeWidth=0.7,
                 strokeDashArray=[3, 2]),
            Line(heel[0], heel[1], heel[0] + reach * math.cos(math.radians(ahead)),
                 heel[1] + reach * math.sin(math.radians(ahead)), strokeColor=accent, strokeWidth=0.7,
                 strokeDashArray=[3, 2]),
            PolyLine(arc, strokeColor=accent, strokeWidth=0.9),
            text(heel[0] + 0.95 * reach * math.cos(middle) + 2, heel[1] + 0.95 * reach * math.sin(middle), label,
                 colour=accent, size=7.5),
        ]

    shapes: list[Any] = []
    if kind == "naranhi":
        height = 100.0
        left, right = 200.0, 200.0 + 2 * half + foot
        shapes += footprint(left, 50, 0) + footprint(right, 50, 0)
        shapes += [dashed(left + half, 22, 78), dashed(right - half, 22, 78)]
        shapes += measure(left + half, 18, right - half, 18)
        shapes += [text((left + right) / 2, 6, "1 ayak boyu (iç kenarlar arası)", "middle", accent),
                   text(right + 24, 56, "ayak uçları düz ileri"), text(right + 24, 44, "dizler düz")]
    elif kind == "ap_seogi":
        height = 150.0
        inner, base = 200.0, 14.0
        back_y, front_y = base + foot / 2, base + 2.5 * foot
        shapes += footprint(inner + half + 2, back_y, -30) + footprint(inner - half, front_y, 0)
        shapes += opening(inner + half + 2, back_y, -30, "en fazla 30°")
        shapes += [dashed(inner, base - 6, base + 3 * foot + 4)]
        shapes += measure(110, base, 110, base + 3 * foot) + measure(150, base + foot, 150, base + 2 * foot)
        shapes += [text(104, base + 1.5 * foot - 3, "3 ayak boyu", "end", accent),
                   text(156, base + 1.5 * foot - 3, "1 ayak boyu", colour=accent, size=7),
                   text(inner + 52, back_y - 12, "arka ayak dışa açık"),
                   text(inner + 14, front_y + 6, "ön ayak düz ileri"), text(inner + 14, front_y - 6, "iki diz düz"),
                   text(inner + 4, base - 8, "iç kenarlar aynı çizgide")]
    else:
        height = 205.0
        base, length = 16.0, 4.25 * foot
        front_x, back_x = 190.0, 190.0 + 2 * half + 20
        back_y, front_y = base + foot / 2, base + length - foot / 2
        shapes += footprint(back_x + 3, back_y, -30) + footprint(front_x, front_y, 0)
        shapes += opening(back_x + 3, back_y, -30, "yaklaşık 30°")
        shapes += [dashed(front_x + half, base, base + length), dashed(back_x - half, base, base + length)]
        shapes += measure(110, base, 110, base + length) + measure(front_x + half, base + length / 2,
                                                                   back_x - half, base + length / 2)
        shapes += [text(104, base + length / 2 - 3, "4–4,5 ayak boyu", "end", accent),
                   text(back_x + 4, base + length / 2 - 3, "1–2 yumruk (iç kenarlar arası)", colour=accent, size=7),
                   text(back_x + 10, front_y + 6, "ön ayak ileri"), text(back_x + 10, front_y - 6, "ön diz bükülü"),
                   text(back_x + 52, back_y - 4, "arka ayağın tabanı yerde"),
                   text(back_x + 52, back_y - 16, "arka diz düz")]
    drawing = Drawing(490, height)
    for shape in shapes:
        drawing.add(shape)
    drawing.add(text(480, height - 10, "↑ ön", "end"))
    return drawing


def _technique_figure(pdf: _Pdf, kind: str) -> Any:
    """Schematic figure of a technique's end position: only what the rules look at, from the written measures."""
    import math

    from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, PolyLine, String

    ink, accent, muted = pdf.ink, pdf.colors.HexColor("#A35A12"), pdf.muted
    skin = pdf.colors.HexColor("#DCE6EE")
    hip, shoulder = 70.0, 140.0
    solar = hip + 0.69 * (shoulder - hip)  # JR-04: solar plexus, about 69 % of the trunk
    head = shoulder + 19

    def text(x: float, y: float, value: str, anchor: str = "start", colour: Any = muted, size: float = 7.8) -> String:
        return String(x, y, value, fontName="Doc", fontSize=size, fillColor=colour, textAnchor=anchor)

    def limb(*points: tuple[float, float], width: float = 2.4) -> list[Any]:
        return [Line(a[0], a[1], b[0], b[1], strokeColor=ink, strokeWidth=width, strokeLineCap=1)
                for a, b in zip(points, points[1:], strict=False)]

    def dashed(x1: float, y1: float, x2: float, y2: float, colour: Any = accent) -> Line:
        return Line(x1, y1, x2, y2, strokeColor=colour, strokeWidth=0.7, strokeDashArray=[3, 2])

    def fist(x: float, y: float, size: float = 5.5) -> Circle:
        return Circle(x, y, size, fillColor=ink, strokeColor=ink)

    def front_body(cx: float) -> list[Any]:
        return [Polygon([cx - 22, shoulder, cx + 22, shoulder, cx + 15, hip, cx - 15, hip], fillColor=skin,
                        strokeColor=ink, strokeWidth=0.9),
                Circle(cx, head, 11, fillColor=skin, strokeColor=ink, strokeWidth=0.9),
                *limb((cx - 9, hip), (cx - 16, 6)), *limb((cx + 9, hip), (cx + 16, 6))]

    def side_body(sx: float, legs: bool = True) -> list[Any]:
        shapes = [Polygon([sx - 10, shoulder, sx + 10, shoulder, sx + 9, hip, sx - 9, hip], fillColor=skin,
                          strokeColor=ink, strokeWidth=0.9),
                  Circle(sx + 2, head, 11, fillColor=skin, strokeColor=ink, strokeWidth=0.9)]
        if legs:
            shapes += limb((sx, hip), (sx + 30, 36), (sx + 36, 6)) + limb((sx, hip), (sx - 30, 6))
        return shapes

    def pulled_side(sx: float) -> list[Any]:
        return limb((sx - 4, shoulder - 4), (sx - 24, hip + 18), (sx - 6, hip + 6)) + [fist(sx - 6, hip + 6, 5)]

    def pulled_front(cx: float) -> list[Any]:
        return limb((cx - 22, shoulder - 2), (cx - 30, hip + 22), (cx - 21, hip + 6)) + [fist(cx - 21, hip + 6, 5)]

    def bracket(a: tuple[float, float], b: tuple[float, float]) -> list[Any]:
        dx, dy = b[0] - a[0], b[1] - a[1]
        size = math.hypot(dx, dy)
        nx, ny = -dy / size * 3, dx / size * 3
        return [Line(a[0], a[1], b[0], b[1], strokeColor=accent, strokeWidth=0.9),
                *(Line(x - nx, y - ny, x + nx, y + ny, strokeColor=accent, strokeWidth=0.9) for x, y in (a, b))]

    def angle_arc(centre: tuple[float, float], first: float, second: float, radius: float = 11) -> PolyLine:
        points = []
        for step in range(13):
            angle = math.radians(first + (second - first) * step / 12)
            points += [centre[0] + radius * math.cos(angle), centre[1] + radius * math.sin(angle)]
        return PolyLine(points, strokeColor=accent, strokeWidth=0.9)

    def titled(x: float, value: str) -> String:
        return text(x, -12, value, "middle", ink, 8.5)

    shapes: list[Any] = []
    cx, sx = 120.0, 330.0
    if kind == "jireugi":
        # Front: the punching fist on the midline at solar plexus height, the other fist at the waist.
        shapes += front_body(cx) + pulled_front(cx)
        shapes += limb((cx + 22, shoulder - 2), (cx + 6, solar + 2)) + [fist(cx, solar, 6.5)]
        shapes += [dashed(cx, 0, cx, shoulder + 36, muted), dashed(cx - 55, solar, cx + 60, solar)]
        shapes += [text(cx + 62, solar - 3, "solar pleksus", colour=accent), text(cx + 4, shoulder + 40, "orta çizgi"),
                   text(cx - 34, hip - 2, "çekilen yumruk", "end"), text(cx - 34, hip - 12, "belin yanında", "end"),
                   titled(cx, "Önden")]
        # Side, facing right: the arm reaches forward with a straight wrist, palm down.
        shapes += side_body(sx) + pulled_side(sx)
        shapes += limb((sx + 4, shoulder - 4), (sx + 88, solar))  # straight arm
        shapes += [Polygon([sx + 88, solar - 5, sx + 99, solar - 5, sx + 99, solar + 5, sx + 88, solar + 5],
                           fillColor=ink, strokeColor=ink), dashed(sx - 40, solar, sx + 125, solar)]
        shapes += [text(sx + 48, solar + 15, "kol uzanmış, bilek düz"), text(sx + 66, solar - 14, "avuç aşağı"),
                   text(sx - 30, hip + 30, "dirsek geride", "end"), titled(sx, "Yandan (sporcu sağa bakıyor)")]
    elif kind == "arae_makki":
        # Front: the straight arm ends beside the outer line of the leg; the other fist at the waist.
        side_line = cx + 24
        shapes += front_body(cx) + pulled_front(cx)
        shapes += limb((cx + 22, shoulder - 2), (side_line, hip - 30)) + [fist(side_line, hip - 30)]
        shapes += [dashed(side_line, 0, side_line, hip + 6)]
        shapes += [text(side_line + 8, hip - 34, "kol düz, bacağın"), text(side_line + 8, hip - 44, "yan hizasında"),
                   text(cx - 34, hip - 2, "çekilen yumruk", "end"), text(cx - 34, hip - 12, "belin yanında", "end"),
                   titled(cx, "Önden")]
        # Side, facing right: the fist two fists in front of the front thigh.
        shapes += side_body(sx) + pulled_side(sx)
        thigh = (sx + 15, hip - 17)  # middle of the front thigh
        normal = (0.75, 0.66)  # away from the thigh, forward and up
        reach = 22.0  # about two fists
        hand = (thigh[0] + normal[0] * reach, thigh[1] + normal[1] * reach)
        shapes += limb((sx + 4, shoulder - 4), hand) + [fist(*hand)]
        shapes += bracket((thigh[0] + normal[0] * 3, thigh[1] + normal[1] * 3),
                          (hand[0] - normal[0] * 6, hand[1] - normal[1] * 6))
        shapes += [text(hand[0] + 10, hand[1] - 3, "uyluktan 2 yumruk", colour=accent),
                   text(hand[0] + 10, hand[1] - 13, "(kabul: 1–2 yumruk)", colour=accent, size=7),
                   text(sx - 30, hip + 30, "dirsek geride", "end"), titled(sx, "Yandan (sporcu sağa bakıyor)")]
    elif kind == "momtong_an_makki":
        # Front: the fist on the midline at shoulder height, the elbow below it.
        shapes += front_body(cx) + pulled_front(cx)
        shapes += limb((cx + 22, shoulder - 2), (cx + 26, solar - 4), (cx + 3, shoulder + 2)) + [fist(cx + 3, shoulder + 2)]
        shapes += [dashed(cx, 0, cx, shoulder + 36, muted), dashed(cx - 50, shoulder, cx + 60, shoulder)]
        shapes += [text(cx + 62, shoulder - 3, "omuz hizası", colour=accent), text(cx + 4, shoulder + 40, "orta çizgi"),
                   text(cx + 32, solar - 14, "dirsek aşağı bakar"),
                   text(cx - 34, hip - 2, "çekilen yumruk", "end"), text(cx - 34, hip - 12, "belin yanında", "end"),
                   titled(cx, "Önden")]
        # Side, facing right: upper arm forward, forearm up; the elbow opens 90-120 degrees.
        shapes += side_body(sx) + pulled_side(sx)
        elbow, hand = (sx + 36, shoulder - 30), (sx + 66, shoulder)
        shapes += limb((sx + 4, shoulder - 4), elbow, hand) + [fist(*hand)]
        to_shoulder = math.degrees(math.atan2(shoulder - 4 - elbow[1], sx + 4 - elbow[0]))
        to_hand = math.degrees(math.atan2(hand[1] - elbow[1], hand[0] - elbow[0]))
        shapes += [angle_arc(elbow, to_hand, to_shoulder), dashed(sx - 40, shoulder, hand[0] + 14, shoulder, muted)]
        shapes += [text(elbow[0] + 6, elbow[1] - 14, "dirsek 90–120°", colour=accent),
                   text(hand[0] - 18, hand[1] + 11, "yumruk omuz hizasında"), text(hand[0] + 10, hand[1] - 10, "bilek düz"),
                   text(sx - 30, hip + 30, "dirsek geride", "end"), titled(sx, "Yandan (sporcu sağa bakıyor)")]
    elif kind == "eolgul_makki":
        # Front: the forearm crosses in front of the forehead; the wrist on its midline, the elbow lower.
        shapes += front_body(cx) + pulled_front(cx)
        elbow, wrist = (cx + 32, head - 6), (cx, head + 8)
        shapes += limb((cx + 22, shoulder - 2), elbow, wrist, (cx - 10, head + 11)) + [fist(cx - 10, head + 11)]
        shapes += [dashed(cx, 0, cx, head + 26, muted)]
        shapes += [text(cx + 4, head + 28, "bilek alnın orta çizgisinde"),
                   text(elbow[0] + 6, elbow[1] - 10, "dirsek bilekten aşağıda"),
                   text(cx - 34, hip - 2, "çekilen yumruk", "end"), text(cx - 34, hip - 12, "belin yanında", "end"),
                   titled(cx, "Önden")]
        # Side, facing right: the wrist one fist in front of the forehead.
        shapes += side_body(sx) + pulled_side(sx)
        forehead = (sx + 13, head + 4)
        wrist = (forehead[0] + 12, head + 9)
        shapes += limb((sx + 4, shoulder - 4), (sx + 24, head - 8), wrist) + [fist(*wrist)]
        shapes += bracket((forehead[0], head + 1), (wrist[0], head + 1))
        shapes += [text(wrist[0] + 10, head + 6, "bilek alından 1 yumruk", colour=accent),
                   text(sx - 30, hip + 30, "dirsek geride", "end"), titled(sx, "Yandan (sporcu sağa bakıyor)")]
    elif kind == "ap_chagi":
        # Knee raised to the chest, before the kick and again before the foot comes down.
        kx = 120.0
        shapes += side_body(kx, legs=False)
        knee = (kx + 34, solar - 4)
        shapes += limb((kx, hip), (kx + 2, 6)) + limb((kx, hip), knee, (kx + 18, hip + 8))
        # The guarding fist stays above the knee so the two do not overlap.
        shapes += limb((kx + 4, shoulder - 4), (kx + 9, solar + 4), (kx + 18, shoulder - 12)) + [fist(kx + 18, shoulder - 12, 4.5)]
        shapes += [dashed(kx - 30, solar - 4, knee[0] + 2, solar - 4, muted)]
        shapes += [text(knee[0] + 8, knee[1] + 4, "diz göğüs hizasında bükülü"),
                   text(knee[0] + 8, knee[1] - 8, "(kaldırırken ve geri çekerken)"),
                   text(kx - 6, 12, "destek dizi düz", "end"), titled(kx, "Diz kaldırma ve geri çekme")]
        # The kick: the leg fully stretched, instep straight, toes pulled back; the trunk upright.
        ax = 330.0
        shapes += side_body(ax, legs=False)
        ankle = (ax + 42, solar)
        shapes += limb((ax, hip), (ax + 2, 6)) + limb((ax, hip), (ax + 21, hip + 24), ankle)
        ball = (ankle[0] + 9, ankle[1] + 7)
        shapes += limb(ankle, ball, width=3.0) + limb(ball, (ball[0] - 1, ball[1] + 6), width=2.0)
        shapes += limb((ax + 4, shoulder - 4), (ax + 14, solar - 6), (ax + 20, solar + 2)) + [fist(ax + 20, solar + 2, 4.5)]
        shapes += [dashed(ax, hip - 10, ax, shoulder + 34, muted)]
        shapes += [text(ax + 30, shoulder + 34, "tabanın ön kısmıyla vurulur"),
                   text(ax + 30, shoulder + 22, "ayak üstü düz, parmaklar geride"),
                   text(ax + 30, shoulder + 10, "bacak tam uzanmış"),
                   text(ax - 6, 12, "destek dizi düz", "end"), text(ax - 14, shoulder + 2, "gövde dik", "end"),
                   text(ax - 14, shoulder - 10, "eller gövdenin önünde", "end"),
                   titled(ax, "Vuruş (sporcu sağa bakıyor)")]
    else:
        raise ValueError(f"no technique figure {kind}")
    drawing = Drawing(480, shoulder + 74)
    for shape in shapes:
        shape_y_shift(shape, 16)
        drawing.add(shape)
    return drawing


def shape_y_shift(shape: Any, dy: float) -> None:
    """Move a drawn shape up, so labels under the figure stay inside the drawing."""
    for name in ("y", "y1", "y2", "cy"):
        if hasattr(shape, name):
            setattr(shape, name, getattr(shape, name) + dy)
    if hasattr(shape, "points"):
        shape.points = [value + dy if index % 2 else value for index, value in enumerate(shape.points)]


def _scaled(flowable: Any, natural_width: float) -> Any:
    """Draw a wide flowable shrunk to the frame width."""
    from reportlab.platypus import Flowable

    class Scaled(Flowable):
        def wrap(self, available: float, _height: float) -> tuple[float, float]:
            self.scale = min(1.0, available / natural_width)
            _, height = flowable.wrap(natural_width, 1000)
            self.inner_height = height
            return natural_width * self.scale, height * self.scale

        def draw(self) -> None:
            self.canv.saveState()
            self.canv.scale(self.scale, self.scale)
            flowable.drawOn(self.canv, 0, 0)
            self.canv.restoreState()

    return Scaled()


REFEREE_TERMS = (
    ("Ap-seogi", "Yürüyüş duruşu."),
    ("Ap-gubi", "Ön bükük (uzun) duruş."),
    ("Naranhi-seogi, kibon junbi", "Hazır duruş; poomsae bununla başlar ve biter."),
    ("Arae-makki", "Alt blok."),
    ("Momtong an-makki", "İçe orta blok."),
    ("Eolgul-makki", "Yüz bloğu."),
    ("Momtong jireugi", "Orta yumruk."),
    ("Bandae jireugi", "Öndeki ayakla aynı taraftaki elle atılan yumruk."),
    ("Baro jireugi", "Arkadaki ayakla aynı taraftaki elle atılan yumruk."),
    ("Ap-chagi", "Ön tekme."),
    ("Çekilen yumruk", "Teknik yapılırken diğer elin belin yanına çekilmesi."),
    ("Solar pleksus", "Mide boşluğu; göğüs kemiğinin hemen altı."),
    ("Ga, Na, Da, Ra", "Planda yönler: Ga ileri (başta bakılan yön), Na geri ve başlangıç, Da sporcunun solu, "
                       "Ra sağı."),
    ("Ayak boyu", "Sporcunun kendi ayağının topuktan parmak ucuna uzunluğu."),
    ("Yumruk (ölçü)", "Sıkılı bir yumruğun eni."),
    ("Gövde boyu (%)", "Omuz ortası ile kalça ortası arasındaki uzunluk; yüzdeler buna göredir. “Kalça 0, omuz 100” "
                       "yazan ölçüler yüksekliktir: 0 kalça, 100 omuz hizası."),
    ("Hata adayı", "Sistemin “burada hata olabilir” diye gösterdiği yer; kararı hakem verir."),
    ("Sapma", "Kaynağın tarifinden açık ayrılık; sistem bunun için kesinti önermez."),
)


REFEREE_UNITS = {"cm": "cm", "deg": "°", "percent": "%", "sec": "sn", "cm_per_sec": "cm/sn",
                 "foot_length": "ayak boyu"}


def referee_answers(rule: dict[str, Any]) -> list[tuple[str, list[str], bool]]:
    """The questions under a rule: label, boxes and whether a value is written after them."""
    rows = [("Kural", ["Doğru", "Yanlış", "Bilmiyorum"], False), ("Kesinti", ["Yok", "−0,1", "−0,3", "Diğer:"], True)]
    check = rule["check"]
    if check["mode"] in {"limit", "picture", DEVIATION} or (check["mode"] == "detection" and has_tolerance(check)):
        number = _plain_limits(check["limits"], check["operator"], check["unit"])
        rows.append((f"Sınır ({number})", ["Uygun", "Değişmeli:"], True))
    elif check["mode"] == "measure":
        unit = REFEREE_UNITS[check["unit"]]
        rows.append(("Hata sınırı gerekir mi?", ["Hayır", f"Evet, sınır ({unit}):"], True))
    return rows


def build_rule_check(
    pdf: _Pdf, text: dict[str, Any], catalogue: dict[str, Any], spec: dict[str, Any], referee: dict[str, Any],
) -> list[Any]:
    """The referee's rule form: every rule the system measures. It takes no rule results on purpose."""
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import CondPageBreak, KeepTogether, Paragraph, Spacer, Table, TableStyle

    Choices, Lines, Diagram = _flowables(pdf)
    width = 511.0
    body = ParagraphStyle("ref", fontName="Doc", fontSize=9.4, leading=12.4, textColor=pdf.ink, spaceAfter=1.5)
    head = ParagraphStyle("refh", parent=body, fontName="Doc-Bold", fontSize=10.4, leading=13, spaceAfter=3)
    small = ParagraphStyle("refs", parent=body, fontSize=8.2, leading=10.6, textColor=pdf.muted)
    rules = [rule for rule in catalogue["rules"] if rule["check"]["mode"] != "none"]

    def para(label: str, value: str, style: Any = body) -> Any:
        return Paragraph(f"<b>{escape(label)}</b> {escape(value)}", style)

    bases = {rule["basis"] for rule in rules}
    legend_rows = [
        ("−0,1", "Küçük hata. Doğruluk puanından (4,0) düşülür.", True),
        ("−0,3", "Büyük hata. Doğruluk puanından düşülür.", True),
        ("−0,6", "Yeniden başlama.", "current_restart" in bases),
        ("Final −0,3", "Süre ya da alan ihlali; final puandan düşülür.", "current_final" in bases),
        ("Kesinti yok", "Kaynak bir öneri ya da tanımdır; hata olarak yazmaz.", True),
    ]
    legend = Table([
        [pdf.p(mark, "cellb"), pdf.p(meaning, "cell")] for mark, meaning, used in legend_rows if used
    ], colWidths=[70, width - 84], hAlign="LEFT", style=TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, pdf.line), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 2),
    ]))
    story: list[Any] = [
        pdf.p(referee["title"], "title"),
        pdf.p(f"Hakem kontrolü · {len(rules)} kural · kural kataloğu {catalogue['version']} · {text['date']}", "note"),
        Spacer(1, 4),
        Paragraph("Her kuralın altında üç soru var. <b>Kural:</b> doğru uygulama ve hata doğru yazılmış mı? "
                  "<b>Kesinti:</b> bu hata kaç puan kesilmeli? <b>Sınır:</b> sistemin sayısı uygun mu; değilse doğru "
                  "sayıyı yazın. Kaynağın sınır vermediği kurallarda bir hata sınırı gerekip gerekmediğini ve "
                  "gerekiyorsa ne olması gerektiğini yazın. Emin olmadığınız soruyu boş bırakın.", body),
        Paragraph("Kesintiler güncel WT kuralına (30 Eylül 2024) göre yazıldı. Türkiye Taekwondo Federasyonu "
                  "talimatında farklıysa lütfen not edin. Sistem puan vermez; ölçtüğünü hakeme gösterir. Sınırlara "
                  "kameranın ölçüm payı ayrıca eklenir. % değerleri, kartta başka yazmıyorsa gövde boyunun (omuz–kalça) "
                  "yüzdesidir; eksi değer içeri, aşağı ya da geri demektir.", body),
        Paragraph("Bu formu, değerlendirme formunu doldurduktan sonra okuyun.", small),
        Spacer(1, 4),
        legend,
        Spacer(1, 6),
        pdf.p("Terimler", "h2"),
        Table([[pdf.p(term, "cellb"), pdf.p(meaning, "cell")] for term, meaning in REFEREE_TERMS],
              colWidths=[130, width - 144], hAlign="LEFT", style=TableStyle([
                  ("LINEBELOW", (0, 0), (-1, -1), 0.4, pdf.line), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                  ("LEFTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 2),
              ])),
        Spacer(1, 8),
        Table([[pdf.p("Ad", "form"), Lines(1, 18), pdf.p("Tarih", "form"), Lines(1, 18)]],
              colWidths=[30, 260, 40, width - 330], hAlign="LEFT",
              style=TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])),
    ]
    for number, (section, info) in enumerate(referee["sections"].items(), start=1):
        intro = [Paragraph(f"<b>Nasıl yapılır?</b> {escape(info['how'])}", body)]
        figure = info.get("figure")
        if figure in {"naranhi", "ap_seogi", "ap_gubi"}:
            intro.append(_stance_figure(pdf, figure))
            caption = "Şema kuşbakışıdır; ön taraf yukarıda, siyah nokta ayak ucudur."
            if figure != "naranhi":
                caption += " Sol ayak öndeki duruş gösterildi."
            intro.append(Paragraph(caption, small))
        elif figure == "sequence":
            intro.append(_scaled(Diagram(spec), 700.0))
            intro.append(Paragraph("18 hareketin kuşbakışı planı. Sporcu Na'da başlar ve Ga'ya bakar; sol ve sağ, "
                                   "başlangıçta Ga'ya bakan sporcuya göredir. Plan ve tablo, sistemin kullandığı "
                                   "hareket tanımından çizildi.", small))
            levels = movement_levels(spec)
            moves = [movement_row(item, levels[item["movement_id"]], catalogue) for item in spec["movements"]]
            intro.append(Spacer(1, 4))
            intro.append(pdf.table(
                ["No", "Yön", "Adım / dönüş", "Duruş", "Teknik", "El"],
                [[pdf.p(row["id"], "cellb"), row["direction"], row["step"], row["stance"], row["technique"],
                  row["hand"]] for row in moves],
                [30, 62, 120, 70, 146, 39],
            ))
        elif figure:
            intro.append(_technique_figure(pdf, figure))
            intro.append(Paragraph("Şematiktir; yalnız kuralların baktığı yerleri gösterir, oranlar ölçekli "
                                   "değildir.", small))
        story += [
            CondPageBreak(230),
            pdf.p(f"{number}. {info['title']}", "h1"),
            Table([[intro]], colWidths=[width - 14], hAlign="LEFT", style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), pdf.colors.HexColor("#F4F7F9")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ])),
            Spacer(1, 6),
        ]
        for rule in (item for item in rules if item["section"] == section):
            words = referee["rules"][rule["id"]]
            moves = rule["applies_to"]["movements"]
            title = f"{rule['id']} · {escape(words['name'])}"
            if moves and _movement_ranges(moves) not in words["name"]:
                title += f" <font size='8' color='#5D6B76'>({_movement_ranges(moves)})</font>"
            answers = Table(
                [[pdf.p(label, "formb"), Choices("", options), Lines(1, 14) if line else ""]
                 for label, options, line in referee_answers(rule)]
                + [[pdf.p("Not", "formb"), Lines(1, 14), ""]],
                colWidths=[140, 250, width - 404], hAlign="LEFT", style=TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "BOTTOM"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                    ("SPAN", (1, -1), (2, -1)),
                    ("BACKGROUND", (0, 0), (-1, -1), pdf.colors.HexColor("#F8FAFB")),
                ]),
            )
            card = [
                Paragraph(title, head),
                para("Doğrusu:", words["correct"]),
                para("Hata:", words["error"]),
                para("Kesinti:", referee_deduction(rule, referee)),
                para("Sistem:", referee_system(rule), small),
                *([para("Dikkat:", words["note"])] if words.get("note") else []),
                Spacer(1, 4),
                answers,
            ]
            story.append(KeepTogether(Table(
                [[card]], colWidths=[width - 4], hAlign="LEFT", style=TableStyle([
                    ("LINEBELOW", (0, 0), (-1, -1), 0.6, pdf.line), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]),
            )))
    story += [CondPageBreak(200), pdf.p("Eklemek istedikleriniz", "h1"), Lines(8, 22)]
    return story


def _picture_rows(pdf: _Pdf, rules: list[dict[str, Any]]) -> list[list[Any]]:
    checks = {rule["id"]: rule["check"] for rule in rules}
    rows = []
    for rule_id, reading in load_picture_readings(RULES_DIR / "guideline_picture_readings.yaml").items():
        unit = checks[rule_id]["unit"]

        def shown(values: list[float], unit: str = unit) -> str:
            return "; ".join(format_value(value, None, unit) for value in values) or "–"

        values, limits = reading["values"], dict(zip(
            [side for side in ("low", "high") if side in reading["values"]], reading["limits"], strict=True,
        ))
        used = {"range": ("low", "high"), "min": ("low",), "max": ("high",)}.get(checks[rule_id]["operator"], ())
        limit = " / ".join(
            f"{format_value(limits[side], None, unit)} {word}" + ("" if side in used else " (kullanılmıyor)")
            for side, word in (("low", "altı"), ("high", "üstü")) if side in limits
        )
        rows.append([
            pdf.p(rule_id, "cellb"), RULE_MEASURES[checks[rule_id]["measure"]].label,
            "s." + ", ".join(str(page) for page in reading["pages"]), shown(values["correct"]),
            shown(values.get("low", [])), shown(values.get("high", [])), format_value(reading["margin"], None, unit), limit,
        ])
    return rows


def _source_title(source: dict[str, str]) -> str:
    parts = [escape(source["title"])]
    if source.get("url"):
        url = escape(source["url"], {'"': "&quot;"})
        parts.append(f'<link href="{url}"><font color="#2F5F9E" size="6.4">{url}</font></link>')
    if source.get("sha256"):
        parts.append(f'<font color="#5D6B76" size="6">SHA-256: {escape(source["sha256"])}</font>')
    return "<br/>".join(parts)


def _results(report: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(s["movement_id"], item["rule_id"]): item for s in report["sections"] for item in s["results"]}


def _with_value(item: dict[str, Any]) -> str:
    return f"{item['rule_id']} {item['measure_label']}: {format_value(item['value'], item['uncertainty'], item['unit'])}"


def _result_rows(pdf: _Pdf, text: dict[str, Any], report: dict[str, Any]) -> list[list[Any]]:
    sections = {section["movement_id"]: section for section in report["sections"]}
    rows = []
    for number, movement_id in enumerate(text["blind_review"], start=1):
        section = sections[movement_id]
        if not section["present"]:
            raise ScoringContractError(f"{movement_id} is not in the rule report")
        counts = Counter(item["state"] for item in section["results"])
        listed = {
            state: "; ".join(_with_value(item) for item in section["results"] if item["state"] == state) or "–"
            for state in ("candidate", DEVIATION, "boundary")
        }
        rows.append([
            pdf.p(f"A{number} · {movement_id}", "cellb"), listed["candidate"], listed[DEVIATION], listed["boundary"],
            str(counts["conforms"]), str(counts["measured_only"] + counts["unit_unverified"]),
            str(counts["not_measurable"]),
        ])
    return rows


def _question_rows(pdf: _Pdf, text: dict[str, Any], report: dict[str, Any]) -> list[list[Any]]:
    results = _results(report)
    rows = []
    for number, item in enumerate(text["picture_questions"], start=1):
        lines = []
        for movement_id, rule_id in item["rules"]:
            result = results[movement_id, rule_id]
            state = STATE_LABELS[result["state"]]
            lines.append(f"<b>{movement_id}</b> {escape(_with_value(result))} → <b>{escape(state)}</b>")
        rows.append([
            pdf.p(f"B{number} · {item['title']}", "cellb"),
            pdf.p("<br/>".join(lines) or "Bu konuda kural yok.", "cell", raw=True), item["note"],
        ])
    return rows


# --- command line -----------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the rule catalogue PDF and the expert form PDF.")
    parser.add_argument("--technique-rules", help="technique_rules_report.json of a completed run (catalogue)")
    parser.add_argument("--camera", action="append", default=[], metavar="CAMERA_ID=VIDEO")
    parser.add_argument("--keypoints-2d", help="2D keypoints CSV (form)")
    parser.add_argument("--catalogue", default=str(RULES_DIR / "taegeuk_1_technique_rules_v1.yaml"))
    parser.add_argument("--text", default=str(RULES_DIR / "taegeuk_1_document_text.yaml"))
    parser.add_argument(
        "--poomsae-spec", default=str(ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml"),
    )
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--output-catalogue")
    parser.add_argument("--output-form")
    parser.add_argument("--output-form-videos", help="new folder for Kamera_1.mp4 and Kamera_2.mp4")
    parser.add_argument("--output-rule-check", help="the referee's rule form (after the evaluation form)")
    parser.add_argument("--referee-text", default=str(RULES_DIR / "taegeuk_1_referee_text.yaml"))
    args = parser.parse_args()

    from reportlab.lib.pagesizes import A4, landscape

    wanted = {key: _resolve(value) for key, value in (
        ("catalogue", args.output_catalogue), ("form", args.output_form), ("videos", args.output_form_videos),
        ("rule_check", args.output_rule_check)) if value}
    if not wanted:
        raise SystemExit("Name at least one output.")
    for target in wanted.values():
        if target.exists():
            raise SystemExit(f"Output already exists; refusing to overwrite: {target}")
    if "catalogue" in wanted and not args.technique_rules:
        raise SystemExit("The catalogue needs --technique-rules.")
    cameras = [tuple(value.split("=", 1)) for value in args.camera]
    if {"form", "videos"} & set(wanted) and (len(cameras) != 2 or any(len(item) != 2 for item in cameras)):
        raise SystemExit("Exactly two --camera CAMERA_ID=VIDEO values are needed.")
    if "form" in wanted and not args.keypoints_2d:
        raise SystemExit("The form needs --keypoints-2d.")

    spec = load_poomsae_spec(_resolve(args.poomsae_spec))
    catalogue = load_technique_rules(_resolve(args.catalogue))
    check_catalogue_matches_spec(catalogue, spec)
    text = load_document_text(_resolve(args.text), catalogue, spec)
    pdf = _Pdf()
    title = text["poomsae_title"]
    edition = f"{text['edition']}. sürüm · {text['date']}"
    if "catalogue" in wanted:
        report_path = _resolve(args.technique_rules)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        story = build_catalogue(pdf, text, catalogue, spec, report, report_path.parent.parent.name)
        pages = pdf.save(wanted["catalogue"], story, landscape(A4), f"{title} kural kataloğu",
                         f"TK3D · Taegeuk 1 kural kataloğu · {edition} · Uzman onayı bekliyor")
        print(wanted["catalogue"], pages)
    if "form" in wanted:
        pictures = load_pictures(text, [(name, _resolve(path)) for name, path in cameras], _resolve(args.keypoints_2d))
        story = build_form(pdf, text, catalogue, spec, pictures, args.fps)
        pages = pdf.save(wanted["form"], story, A4, "Taegeuk 1 uzman değerlendirme formu",
                         f"TK3D · Taegeuk 1 uzman formu · {text['form']['edition']}. sürüm · {text['form']['date']}")
        print(wanted["form"], pages)
    if "videos" in wanted:
        for number, (_, video) in enumerate(cameras, start=1):
            print(write_form_video(_resolve(video), wanted["videos"] / f"Kamera_{number}.mp4", f"Kamera {number}",
                                   args.fps))
    if "rule_check" in wanted:
        story = build_rule_check(pdf, text, catalogue, spec, load_referee_text(_resolve(args.referee_text), catalogue))
        pages = pdf.save(wanted["rule_check"], story, A4, "Taegeuk 1 kural formu",
                         f"TK3D · Taegeuk 1 kural formu · {text['date']} · katalog {catalogue['version']}")
        print(wanted["rule_check"], pages)


def form_video_label(camera: str, frame: int, fps: float) -> str:
    """The text written on the form's videos; the time is the one under the form's pictures."""
    return f"{camera}  {frame / fps:.2f} sn".replace(".", ",")


def write_form_video(source: Path, target: Path, camera: str, fps: float) -> Path:
    """H.264 copy of a camera video with the camera name and the time in a corner, every frame kept."""
    import cv2
    import imageio_ffmpeg

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise SystemExit(f"camera video cannot be opened: {source}")
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    declared = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    if abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 1e-3:
        raise SystemExit(f"{source} is not {fps} frames per second; the form's times would not match")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.stem}.tmp{target.suffix}")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    frame = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        label = form_video_label(camera, frame, fps)
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(image, (0, 0), (text_width + 24, text_height + 24), (0, 0, 0), -1)
        cv2.putText(image, label, (12, text_height + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        encoder.stdin.write(image.tobytes())
        frame += 1
    capture.release()
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit(f"H.264 encoding failed for {source}")
    check = cv2.VideoCapture(str(temporary))
    written = int(round(check.get(cv2.CAP_PROP_FRAME_COUNT)))
    check.release()
    if not frame == declared == written:
        raise SystemExit(f"{target}: frame counts differ (declared {declared}, read {frame}, written {written})")
    temporary.replace(target)
    return target


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


if __name__ == "__main__":
    main()

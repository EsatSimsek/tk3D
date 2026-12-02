"""Build the Taegeuk 1 rule catalogue PDF and the expert form PDF.

Rules, limits, decisions and directions come from the rule catalogue and the
PoomsaeSpec, so the documents always match the code. The explanatory text comes from
``taegeuk_1_document_text.yaml``.

The expert form shows unmarked camera pictures and open questions only. It is built
without the rule results, so the expert's answers stay independent of the system. The
results belong to the catalogue's last part. Needs ``pip install -e ".[docs]"``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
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
TEXT_KEYS = {
    "schema_version", "edition", "date", "poomsae_title", "sections", "bases", "scoring", "presentation", "changes",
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
    from reportlab.platypus import Image, KeepTogether, PageBreak, Spacer, Table, TableStyle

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
        pdf.p(f"{text['edition']}. sürüm · {text['date']} · TK3D projesi", "note"),
        pdf.p("TK3D, Taegeuk 1'i iki kamerayla inceleyen bir araştırma projesidir. Puan vermez; yalnız incelenecek "
              "noktaları gösterir. Yanıtlarınız kuralların sınırlarını belirlemek ve sistemi bağımsız bir görüşle "
              "karşılaştırmak için kullanılacak. Bu yüzden formda sistemin sonuçları yer almıyor.", "form"),
        pdf.p("Nasıl doldurulur?", "h2"),
        pdf.p("<b>1.</b> Bölümleri sırayla doldurun: önce A, sonra B, en son C. Yeni bir bölüme geçtikten sonra "
              "öncekini değiştirmeyin.", "form", raw=True),
        pdf.p("<b>2.</b> A ve B için resimlerle birlikte iki kamera videosunu da izleyin. Resimlerin altındaki süre, "
              "videodaki andır. Tek kareden karar verilemiyorsa “Anlaşılmıyor” deyin.", "form", raw=True),
        pdf.p("<b>3.</b> Bilmediğiniz bir sınır için tahmin yürütmeyin, “belirlenmedi” yazın. Dayandığınız kural veya "
              "kitap varsa adını ve sayfasını da yazın.", "form", raw=True),
        pdf.p("<b>4.</b> Yazdırıp elle doldurabilir ya da yanıtları numarasıyla mesaj olarak gönderebilirsiniz. "
              "Örnek: “A3: hata yok”, “C2: belirlenmedi”.", "form", raw=True),
        pdf.p("Kayıt hakkında", "h2"),
        pdf.p(f"Tek sporcu ve tek deneme var. Kayıt yalnız ilk altı hareketi ({', '.join(text['blind_review'])}) içeriyor. "
              "Sporcu günlük kıyafetli ve ayakkabılı. A bölümündeki resimler, teknikten sonra ellerin en yavaş olduğu "
              "andan seçildi. M06'da başın üstü iki kamerada da görüntünün dışında kalıyor.",
              "form"),
        pdf.p("<b>Gizlilik:</b> Resimlerde sporcunun yüzü görünüyor. Formu ve videoları sporcunun izni olmadan "
              "başkalarıyla paylaşmayın.", "form", raw=True),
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
        PageBreak(),
        pdf.p("C. Kural soruları", "h1"),
        pdf.p("Kameranın ölçüm payı ayrıca hesaplanır; yanıtlarınıza eklemeyin.", "form"),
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
        limit = " / ".join(
            f"{format_value(limits[side], None, unit)} {word}" for side, word in (("low", "altı"), ("high", "üstü")) if side in limits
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
    parser.add_argument("--technique-rules", required=True, help="technique_rules_report.json of a completed run")
    parser.add_argument("--camera", action="append", required=True, metavar="CAMERA_ID=VIDEO")
    parser.add_argument("--keypoints-2d", required=True)
    parser.add_argument("--catalogue", default=str(RULES_DIR / "taegeuk_1_technique_rules_v1.yaml"))
    parser.add_argument("--text", default=str(RULES_DIR / "taegeuk_1_document_text.yaml"))
    parser.add_argument(
        "--poomsae-spec", default=str(ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml"),
    )
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--output-catalogue", required=True)
    parser.add_argument("--output-form", required=True)
    args = parser.parse_args()

    from reportlab.lib.pagesizes import A4, landscape

    outputs = [_resolve(args.output_catalogue), _resolve(args.output_form)]
    for target in outputs:
        if target.exists():
            raise SystemExit(f"Output already exists; refusing to overwrite: {target}")
    cameras = [tuple(value.split("=", 1)) for value in args.camera]
    if len(cameras) != 2 or any(len(item) != 2 for item in cameras):
        raise SystemExit("Exactly two --camera CAMERA_ID=VIDEO values are needed.")

    spec = load_poomsae_spec(_resolve(args.poomsae_spec))
    catalogue = load_technique_rules(_resolve(args.catalogue))
    check_catalogue_matches_spec(catalogue, spec)
    text = load_document_text(_resolve(args.text), catalogue, spec)
    report_path = _resolve(args.technique_rules)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    pictures = load_pictures(text, [(name, _resolve(path)) for name, path in cameras], _resolve(args.keypoints_2d))

    pdf = _Pdf()
    title = text["poomsae_title"]
    edition = f"{text['edition']}. sürüm · {text['date']}"
    catalogue_story = build_catalogue(pdf, text, catalogue, spec, report, report_path.parent.parent.name)
    form_story = build_form(pdf, text, catalogue, spec, pictures, args.fps)
    pages = pdf.save(outputs[0], catalogue_story, landscape(A4), f"{title} kural kataloğu",
                     f"TK3D · Taegeuk 1 kural kataloğu · {edition} · Uzman onayı bekliyor")
    print(outputs[0], pages)
    pages = pdf.save(outputs[1], form_story, A4, "Taegeuk 1 uzman değerlendirme formu",
                     f"TK3D · Taegeuk 1 uzman formu · {edition}")
    print(outputs[1], pages)


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


if __name__ == "__main__":
    main()

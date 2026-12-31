"""Typography and layout for evidence videos; no measurement or scoring logic."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = "#21373D"
MUTED = "#63757A"
PAPER = "#EEF1EF"
LINE = "#D7DFDC"
ACCENTS = {"red": "#B5483F", "amber": "#986417", "green": "#287158", "blue": "#346E91", "gray": "#64747A"}


def fit_picture(
    frame: np.ndarray, width: int, height: int, *, interpolation: int | None = None,
) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
    """A camera picture inside a pane without stretching it: the pane, the scale and where the picture starts.

    A phone held upright leaves dark bands at the sides. A picture of the pane's own shape fills it.
    """
    import cv2

    if interpolation is None:
        interpolation = cv2.INTER_AREA
    rows, columns = frame.shape[:2]
    if columns * height == rows * width:
        pane = cv2.resize(frame, (width, height), interpolation=interpolation)
        return pane, (width / columns, height / rows), (0, 0)
    ratio = min(width / columns, height / rows)
    size = (max(1, min(width, round(columns * ratio))), max(1, min(height, round(rows * ratio))))
    left, top = (width - size[0]) // 2, (height - size[1]) // 2
    pane = np.full((height, width, 3), 24, dtype=np.uint8)
    pane[top:top + size[1], left:left + size[0]] = cv2.resize(frame, size, interpolation=interpolation)
    return pane, (size[0] / columns, size[1] / rows), (left, top)


@lru_cache(maxsize=24)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / filename), size)


def _text(draw: ImageDraw.ImageDraw, text: Any, x: int, y: int, width: int,
          *, size: int = 18, color: str = INK, bold: bool = False, lines: int = 1) -> None:
    """Wrap within a fixed region, including unusually long metric identifiers."""
    font = _font(size, bold)
    pending = str(text or "—").strip()
    for row in range(lines):
        if not pending:
            break
        stop = len(pending)
        while stop > 0 and draw.textlength(pending[:stop], font=font) > width:
            stop -= 1
        if stop < len(pending) and " " in pending[:stop]:
            stop = pending.rfind(" ", 0, stop) or stop
        stop = max(stop, 1)
        part, pending = pending[:stop], pending[stop:].lstrip()
        if row == lines - 1 and pending:
            while part and draw.textlength(part + "…", font=font) > width:
                part = part[:-1]
            part += "…"
        draw.text((x, y + row * (size + 5)), part, font=font, fill=color)


def _item_list(
    draw: ImageDraw.ImageDraw, items: list[str], result: str, width: int, height: int, color: str,
) -> None:
    """Short lines instead of one measurement; what does not fit is counted, never dropped silently."""
    row, top = 46, 122
    fits = (height - 60 - top) // row
    shown = items if len(items) <= fits else items[:fits - 1]
    for index, item in enumerate(shown):
        _text(draw, item, 20, top + index * row, width - 40, size=15, lines=2)
    if len(shown) < len(items):
        _text(draw, f"+{len(items) - len(shown)} sonuç HTML raporunda", 20, top + len(shown) * row, width - 40,
              size=15, color=MUTED)
    _text(draw, result, 20, height - 50, width - 40, size=15, color=color, lines=2)


def _movement(event: dict) -> str:
    """Its id; the opening stance and the whole form have only a name."""
    name = str(event.get("movement_id") or "Performans")
    return name if name.startswith("M") else str(event.get("movement_name") or name)


@lru_cache(maxsize=48)
def _card(serialized: str, number: int, width: int, height: int) -> Image.Image:
    event = json.loads(serialized)
    explanation = event.get("user_explanation") or {}
    measurement = event.get("measurement") or {}
    color = ACCENTS.get(event.get("display_color"), MUTED)
    card = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=10, outline=LINE, width=1)
    draw.rounded_rectangle((18, 17, 47, 46), radius=7, fill=color)
    _text(draw, number, 26, 20, 23, size=17, color="white", bold=True)
    title = explanation.get("title") or event.get("description") or event.get("metric_id")
    # Results of two movements can meet in one frame, so every card names its own.
    _text(draw, f"{_movement(event)} · {title or '—'}", 58, 18, width - 76, size=20, bold=True)
    points = event.get("deduction_points")
    status = event.get("display_label") or "İnceleme"
    if points is not None:
        status += f" · −{float(points):g}"
    elif "puan yok" not in status.lower():
        status += " · puan kesintisi yok"
    visual_status = (event.get("visual_geometry") or {}).get("visual_status")
    if visual_status:
        status += f" · {visual_status}"
    _text(draw, status, 58, 46, width - 76, size=15, color=color)
    measured = explanation.get("measured") or str(measurement.get("value", "Ölçüm yok"))
    if measurement.get("value") is None:
        measured = "Ölçülemedi"
    _text(draw, measured, 20, 77, width - 40, size=29, bold=True)
    if explanation.get("items"):
        _item_list(draw, explanation["items"], explanation.get("result") or status, width, height, color)
        return card
    _text(draw, explanation.get("expected") or event.get("description"),
          20, 119, width - 40, size=17, lines=2)
    _text(draw, explanation.get("interval") or "Belirsizlik bilgisi yok.",
          20, 164, width - 40, size=15, lines=2, color=MUTED)
    _text(draw, explanation.get("comparison") or "Fark bilgisi yok.",
          20, 205, width - 40, size=16, lines=2, color=color)
    _text(draw, explanation.get("result") or status,
          20, 248, width - 40, size=16, lines=2)
    draw.line((20, 295, width - 20, 295), fill=LINE)
    text_width = width - 40
    _text(draw, "İNCELEME NOTU", 20, 307, text_width, size=11, bold=True, color=MUTED)
    phase_note = explanation.get("phase_approval_note")
    correction_top = 326
    if phase_note:
        # Shown in addition to the metric-specific correction, never instead of it.
        _text(draw, phase_note, 20, 324, text_width, size=13, lines=2, color=ACCENTS["amber"])
        correction_top = 362
    _text(draw, explanation.get("correction") or "Hareketi kaynak tanımıyla karşılaştırın.",
          20, correction_top, text_width, size=15, lines=2)
    _text(draw, explanation.get("source_note") or "Kaynak ayrıntıları karar raporundadır.",
          20, correction_top + 46, text_width, size=12, lines=1 if phase_note else 3, color=MUTED)
    return card


def draw_evidence_panel(canvas: np.ndarray, events: list[dict], frame: int, fps: float, top: int) -> None:
    width, height = canvas.shape[1], canvas.shape[0] - top
    panel = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(panel)
    _text(draw, "TK3D  /  HAREKET İNCELEMESİ", 24, 16, 480, size=15, bold=True, color=MUTED)
    _text(draw, f"{frame / fps:06.3f} s   ·   Kare {frame}", width - 310, 16, 286, size=16, color=MUTED)
    if not events:
        _text(draw, "Bu kare için aktif inceleme bulgusu yok.", 24, 103, width - 48, size=28, bold=True)
        _text(draw, "Bu ifade hareketin doğru olduğu anlamına gelmez. Kanıt pencereleri hareket boyunca değişir.",
              24, 155, width - 48, size=19, color=MUTED)
    else:
        names = {_movement(event): event.get("movement_name") or "" for event in events}
        header = "  ·  ".join(names if len(names) > 1 else [name for item in names.items() for name in dict.fromkeys(item) if name])
        _text(draw, header, 24, 43, width - 420, size=20, bold=True)
        if len(events) > 3:
            _text(draw, f"+{len(events) - 3} bulgu HTML raporunda", width - 350, 46, 326, size=15, color=MUTED)
        visible = events[:3]
        gap, margin = 16, 24
        card_width = (width - 2 * margin - gap * (len(visible) - 1)) // len(visible)
        for index, event in enumerate(visible):
            card = _card(json.dumps(event, sort_keys=True, ensure_ascii=False), index + 1, card_width, height - 104)
            panel.paste(card, (margin + index * (card_width + gap), 78))
    _text(draw, "Kamera çizgileri: gözlenen 2B iz  ·  Ölçümler: kalibre 3B  ·  Aday kararlar resmî puan değildir",
          24, height - 23, width - 48, size=13, color=MUTED)
    canvas[top:] = np.asarray(panel)[:, :, ::-1]


def draw_pause_banner(canvas: np.ndarray, seconds_left: float, top: int) -> None:
    """Pause notice in the panel header: over the camera panes it hid the athlete's head."""
    width, left = canvas.shape[1] * 3 // 8, canvas.shape[1] * 7 // 16
    banner = Image.new("RGB", (width, 58), "#21373D")
    draw = ImageDraw.Draw(banner)
    _text(draw, "İNCELEME DURAKLAMASI  ·  Onay bekliyor, puan yok", 18, 7, width - 36, size=18, color="white", bold=True)
    _text(draw, f"Okuma arası · {seconds_left:.1f} s", 18, 33, width - 36, size=15, color="#D9E4E1")
    canvas[top + 10:top + 68, left:left + width] = np.asarray(banner)[:, :, ::-1]

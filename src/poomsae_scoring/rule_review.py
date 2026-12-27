"""Review pictures for the technique rules: both cameras plus the rule results.

Every joint drawn is the camera's own 2D observation at that frame; nothing is
projected from 3D, so a missing joint stays missing. The picture exists to check a
measurement against what the cameras saw and carries no points.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.data_structures import COCO_BODY_JOINTS, COCO_FOOT_JOINTS
from src.poomsae_scoring.error_video import _load_observed_2d
from src.poomsae_scoring.phase_video import _font
from src.poomsae_scoring.rule_events import STATE_LABELS, format_value

STATE_STYLE = {
    "candidate": (196, 43, 43),
    "deviation": (138, 59, 115),
    "boundary": (201, 122, 18),
    "conforms": (40, 128, 70),
    "measured_only": (52, 101, 164),
    "unit_unverified": (115, 85, 160),
    "not_measurable": (110, 110, 110),
}
_ORDER = tuple(STATE_STYLE)
_BONES = [
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    *((f"{side}_{a}", f"{side}_{b}") for side in ("left", "right") for a, b in (
        ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"),
        ("ankle", "heel"), ("heel", "big_toe"))),
]
_JOINTS = {**COCO_BODY_JOINTS, **COCO_FOOT_JOINTS}
_SIDE_COLORS = {"left": (0, 190, 255), "right": (255, 150, 40), "centre": (220, 220, 220)}
_WIDTH, _PANE_HEIGHT, _ROW, _MARGIN = 1800, 760, 34, 24


def render_rule_pictures(
    report: dict[str, Any],
    cameras: list[tuple[str, Path]],
    keypoints_2d_csv: Path,
    output_dir: Path,
) -> list[Path]:
    """One PNG per observed movement: its kick (if any) and its fixation frame. Never overwrites."""
    sections = [
        section for section in report["sections"]
        if section["present"] and section.get("fixation_frame") is not None
    ]
    targets = [output_dir / f"{section['movement_id']}.png" for section in sections]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite: {existing}")
    shown = [_shown_frames(section) for section in sections]
    frames = {frame for moments in shown for _, frame in moments}
    observed = _load_observed_2d(
        keypoints_2d_csv, camera_ids={name for name, _ in cameras}, active_frames=frames,
        joint_indices=set(_JOINTS.values()),
    )
    images = {name: _read_frames(path, frames) for name, path in cameras}
    output_dir.mkdir(parents=True, exist_ok=True)
    for section, moments, target in zip(sections, shown, targets, strict=True):
        rows = [
            (title, frame, [
                (name, _camera_pane(images[name][frame], observed, name, frame, (_WIDTH - (len(cameras) + 1) * _MARGIN) // len(cameras)))
                for name, _ in cameras
            ])
            for title, frame in moments
        ]
        _compose(section, rows).save(target)
    return targets


def _shown_frames(section: dict[str, Any]) -> list[tuple[str, int]]:
    """Kick rules are read at the kick; at the technique's end the leg is already down."""
    kick = section.get("kick_frame")
    moments = [] if kick is None else [("Tekme anı", int(kick))]
    return [*moments, ("Teknik bitişi", int(section["fixation_frame"]))]


def _read_frames(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Decode sequentially: random seeking can return a neighbouring frame."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"video cannot be opened: {path}")
    found: dict[int, np.ndarray] = {}
    try:
        for index in range(max(wanted) + 1):
            if index in wanted:
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"video ended before frame {index}: {path}")
                found[index] = image
            elif not capture.grab():
                raise RuntimeError(f"video ended before frame {index}: {path}")
    finally:
        capture.release()
    return found


def _camera_pane(
    image: np.ndarray, observed: dict[tuple[str, int, int], tuple[float, float, float]],
    camera: str, frame: int, width: int,
) -> np.ndarray:
    points = {
        name: observed[(camera, frame, index)][:2]
        for name, index in _JOINTS.items() if (camera, frame, index) in observed
    }
    height, full_width = image.shape[:2]
    left, top, right, bottom = 0, 0, full_width, height
    if points:
        xy = np.asarray(list(points.values()))
        low, high = xy.min(axis=0), xy.max(axis=0)
        pad = 0.12 * float(high[1] - low[1]) + 10.0
        left, right = max(0, int(low[0] - pad)), min(full_width, int(high[0] + pad))
        top, bottom = max(0, int(low[1] - pad)), min(height, int(high[1] + pad))
    scale = min(width / (right - left), _PANE_HEIGHT / (bottom - top))
    crop = cv2.resize(image[top:bottom, left:right], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    place = {name: (int((x - left) * scale), int((y - top) * scale)) for name, (x, y) in points.items()}
    for a, b in _BONES:
        if a in place and b in place:
            side = "centre" if a.split("_")[0] != b.split("_")[0] else a.split("_")[0]
            cv2.line(crop, place[a], place[b], _SIDE_COLORS[side], 3, cv2.LINE_AA)
    for name in ("left_big_toe", "right_big_toe", "left_wrist", "right_wrist", "nose"):
        if name in place:
            cv2.circle(crop, place[name], 6, (60, 60, 230), -1, cv2.LINE_AA)
    pane = np.full((_PANE_HEIGHT, width, 3), 32, dtype=np.uint8)
    y0, x0 = (_PANE_HEIGHT - crop.shape[0]) // 2, (width - crop.shape[1]) // 2
    pane[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    return pane


def _compose(section: dict[str, Any], moments: list[tuple[str, int, list[tuple[str, np.ndarray]]]]) -> Image.Image:
    rows = sorted(
        (item for item in section["results"] if item["state"] in STATE_STYLE),
        key=lambda item: (_ORDER.index(item["state"]), item["rule_id"]),
    )
    top = 96
    table_top = top + len(moments) * (_PANE_HEIGHT + 40) + 16
    height = table_top + _ROW * (len(rows) + 1) + 64
    canvas = Image.new("RGB", (_WIDTH, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((_MARGIN, 18), f"{section['movement_id']} · {section['movement_label']}", font=_font(34), fill=(20, 40, 70))
    shown = ", ".join(f"{title.lower()} karesi: {frame}" for title, frame, _ in moments)
    draw.text((_MARGIN, 62), f"{shown[0].upper()}{shown[1:]}. Çizgiler kameraların kendi 2B noktaları: sarı = sporcunun solu, mavi = sağı.",
              font=_font(20), fill=(80, 80, 80))
    for row, (title, frame, panes) in enumerate(moments):
        y = top + row * (_PANE_HEIGHT + 40)
        for index, (name, pane) in enumerate(panes):
            x = _MARGIN + index * (pane.shape[1] + _MARGIN)
            canvas.paste(Image.fromarray(cv2.cvtColor(pane, cv2.COLOR_BGR2RGB)), (x, y))
            draw.text((x + 10, y + _PANE_HEIGHT + 6), f"{name} · {title}, kare {frame}", font=_font(20), fill=(80, 80, 80))
    columns = (_MARGIN, 125, 720, 960, 1520)
    for x, title in zip(columns, ("Kural", "Ölçüm", "Değer", "Kaynağın istediği", "Durum"), strict=True):
        draw.text((x, table_top), title, font=_font(20), fill=(20, 40, 70))
    for number, item in enumerate(rows, start=1):
        y = table_top + number * _ROW
        if number % 2:
            draw.rectangle((_MARGIN - 8, y - 4, _WIDTH - _MARGIN + 8, y + _ROW - 6), fill=(240, 244, 249))
        label, color = STATE_LABELS[item["state"]], STATE_STYLE[item["state"]]
        cells = (
            item["rule_id"], item["measure_label"],
            format_value(item["value"], item["uncertainty"], item["unit"]), item["target"], label,
        )
        for column, (x, text) in enumerate(zip(columns, cells, strict=True)):
            limit = (columns[column + 1] if column + 1 < len(columns) else _WIDTH - _MARGIN) - x - 12
            draw.text((x, y), _fit(draw, text or "", limit), font=_font(18), fill=color if column in (0, 4) else (45, 45, 45))
    draw.text(
        (_MARGIN, height - 40),
        "Puan değildir. Hata adayı uzman incelemesi içindir, sapma hata sayılmaz; ölçüm payları mühendislik tahminidir.",
        font=_font(19), fill=(110, 60, 20),
    )
    return canvas


def _fit(draw: ImageDraw.ImageDraw, text: str, width: int) -> str:
    font = _font(18)
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text.rstrip() + "…"

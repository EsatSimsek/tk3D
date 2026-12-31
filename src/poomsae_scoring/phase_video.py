"""Render the source cameras with each movement's phases labelled (Turkish).

The phases come from the reviewed timeline anchors only: each anchor starts a
phase that lasts until the next anchor, and fixation lasts until the segment
end. Nothing here measures or scores; the video only shows the segmentation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.poomsae_scoring.video_cards import fit_picture

from src.artifact_io import sha256_file

PHASE_LABELS = {
    "ready": "Hazır duruş",
    "preparation": "Hazırlık",
    "turn": "Dönüş",
    "step": "Adım",
    "weight_transfer": "Ağırlık aktarımı",
    "kick_execution": "Tekmenin kalkışı",
    "kick_apex": "Tekmenin tepesi",
    "rechamber": "Bacağı geri çekme",
    "landing": "Ayağın yere basması",
    "punch_execution": "Yumruk",
    "execution": "Uygulama",
    "fixation": "Sabitleme",
    "between": "Hareketler arası",
    "after_recording": "Kayıt sonu",
}
# BGR, chosen to stay distinct on the timeline bar.
PHASE_COLORS = {
    "ready": (110, 110, 110),
    "preparation": (200, 150, 40),
    "turn": (190, 80, 170),
    "step": (60, 160, 230),
    "weight_transfer": (150, 190, 60),
    "kick_execution": (30, 140, 250),
    "kick_apex": (20, 60, 180),
    "rechamber": (120, 120, 230),
    "landing": (170, 170, 90),
    "punch_execution": (90, 60, 210),
    "execution": (40, 90, 230),
    "fixation": (70, 190, 70),
    "between": (110, 110, 110),
    "after_recording": (110, 110, 110),
}
_FONT_CANDIDATES = (Path(r"C:\Windows\Fonts\arialbd.ttf"), Path(r"C:\Windows\Fonts\arial.ttf"))


def phase_intervals(segments: list[dict[str, Any]], frame_count: int) -> list[dict[str, Any]]:
    """Contiguous [start, end] phase intervals covering frames 0..frame_count-1.

    Frames before a segment's first anchor belong to that first anchor's phase;
    frames outside every segment are "ready" (before), "between" two of them or "after_recording" (after).
    """
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    ordered = sorted(segments, key=lambda item: int(item["start_frame"]))
    intervals: list[dict[str, Any]] = []
    cursor = 0
    for segment in ordered:
        start, end = int(segment["start_frame"]), int(segment["end_frame"])
        if start < cursor or end < start or end >= frame_count:
            raise ValueError(f"segment {segment.get('movement_id')} overlaps or leaves the video")
        if start > cursor:
            intervals.append({"movement_id": None, "phase": "ready" if not intervals else "between", "start": cursor, "end": start - 1})
        anchors = sorted(
            ((name, int(frame)) for name, frame in segment["anchors"].items() if frame is not None),
            key=lambda item: item[1],
        )
        if not anchors or any(not start <= frame <= end for _, frame in anchors):
            raise ValueError(f"segment {segment.get('movement_id')} anchors are missing or outside the segment")
        bounds = [start] + [frame for _, frame in anchors[1:]] + [end + 1]
        for (name, _), first, nxt in zip(anchors, bounds[:-1], bounds[1:], strict=True):
            if nxt > first:
                intervals.append({"movement_id": segment["movement_id"], "phase": name, "start": first, "end": nxt - 1})
        cursor = end + 1
    if cursor < frame_count:
        intervals.append({"movement_id": None, "phase": "after_recording", "start": cursor, "end": frame_count - 1})
    return intervals


def turkish_upper(text: str) -> str:
    """Upper-case with Turkish dotted/dotless i (str.upper turns i into I)."""
    return text.replace("i", "İ").replace("ı", "I").upper()


# The "fixation moment" banner stays this long after the anchor so it can be read.
ANCHOR_BANNER_SEC = 0.5


def _font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _draw_text(canvas: np.ndarray, items: list[tuple[tuple[int, int], str, int, tuple[int, int, int]]]) -> None:
    """Draw Unicode (Turkish) text with PIL; colours are BGR like the canvas."""
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for (x, y), text, size, color in items:
        draw.text((x, y), text, font=_font(size), fill=(color[2], color[1], color[0]))
    canvas[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _timeline_bar(intervals: list[dict[str, Any]], frame_count: int, width: int, height: int) -> np.ndarray:
    bar = np.full((height, width, 3), 30, dtype=np.uint8)
    top, bottom = 34, height - 30
    for interval in intervals:
        x0 = int(round(interval["start"] / frame_count * width))
        x1 = int(round((interval["end"] + 1) / frame_count * width))
        cv2.rectangle(bar, (x0, top), (max(x0, x1 - 1), bottom), PHASE_COLORS[interval["phase"]], -1)
    for interval in intervals:
        if interval["movement_id"] and interval is next(i for i in intervals if i["movement_id"] == interval["movement_id"]):
            x0 = int(round(interval["start"] / frame_count * width))
            cv2.line(bar, (x0, 26), (x0, bottom), (240, 240, 240), 2)
    return bar


def render_phase_video(
    *,
    camera_videos: dict[str, Path],
    segments: list[dict[str, Any]],
    movement_names: dict[str, str],
    fps: float,
    output_path: Path,
    slow_output_path: Path | None = None,
    slowdown: int = 4,
    source_label: str = "",
    reference_segments: list[dict[str, Any]] | None = None,
    reference_label: str = "Elle etiket (karşılaştırma)",
) -> dict[str, Any]:
    output_path = Path(output_path)
    targets = [output_path] + ([Path(slow_output_path)] if slow_output_path is not None else [])
    if slowdown < 1:
        raise ValueError("slowdown must be >= 1")
    for target in targets:
        if target.exists():
            raise FileExistsError(f"refusing to overwrite: {target}")
    captures = []
    try:
        counts = set()
        for camera_id, path in camera_videos.items():
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise RuntimeError(f"cannot open camera video: {path}")
            captures.append((camera_id, capture))
            counts.add(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        if len(counts) != 1:
            raise ValueError(f"camera videos differ in frame count: {sorted(counts)}")
        frame_count = counts.pop()
        intervals = phase_intervals(segments, frame_count)
        by_frame = np.empty(frame_count, dtype=object)
        for interval in intervals:
            for frame in range(interval["start"], interval["end"] + 1):
                by_frame[frame] = interval
        reference = None if reference_segments is None else phase_intervals(reference_segments, frame_count)
        pane_w, pane_h, header_h, bar_h = 960, 540, 120, 150
        ref_h = 0 if reference is None else 64
        width, height = pane_w * len(captures), header_h + pane_h + bar_h + ref_h
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # The slow copy keeps every frame and plays them at fps / slowdown.
        writers = [cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps if index == 0 else fps / slowdown, (width, height))
                   for index, target in enumerate(targets)]
        if not all(writer.isOpened() for writer in writers):
            raise RuntimeError(f"cannot create phase video: {targets}")
        bar = _timeline_bar(intervals, frame_count, width, bar_h)
        ref_bar = None
        if reference is not None:
            # A thinner second strip under the legend: the comparison labels.
            ref_bar = np.full((ref_h, width, 3), 30, dtype=np.uint8)
            for row in reference:
                x0 = int(round(row["start"] / frame_count * width))
                x1 = int(round((row["end"] + 1) / frame_count * width))
                cv2.rectangle(ref_bar, (x0, 28), (max(x0, x1 - 1), ref_h - 6), PHASE_COLORS[row["phase"]], -1)
        legend = [(phase, label) for phase, label in PHASE_LABELS.items() if any(i["phase"] == phase for i in intervals)]
        written = 0
        try:
            for frame_index in range(frame_count):
                panes = []
                for camera_id, capture in captures:
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"camera video ended early: {camera_id} at frame {frame_index}")
                    pane, _scale, _offset = fit_picture(frame, pane_w, pane_h)
                    cv2.putText(pane, camera_id, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)
                    panes.append(pane)
                interval = by_frame[frame_index]
                color = PHASE_COLORS[interval["phase"]]
                canvas = np.zeros((height, width, 3), dtype=np.uint8)
                canvas[:header_h] = (25, 25, 25)
                cv2.rectangle(canvas, (0, header_h - 10), (width, header_h), color, -1)
                canvas[header_h:header_h + pane_h] = np.hstack(panes)
                canvas[header_h + pane_h:header_h + pane_h + bar_h] = bar
                if ref_bar is not None:
                    canvas[header_h + pane_h + bar_h:] = ref_bar
                    cv2.line(canvas, (cursor_x := int(round((frame_index + 0.5) / frame_count * width)), height - ref_h + 24),
                             (cursor_x, height - 4), (255, 255, 255), 3)
                cursor = int(round((frame_index + 0.5) / frame_count * width))
                y0 = header_h + pane_h
                cv2.line(canvas, (cursor, y0 + 20), (cursor, y0 + bar_h - 26), (255, 255, 255), 3)
                movement = interval["movement_id"]
                title = f"{movement} — {movement_names.get(movement, '')}".rstrip(" —") if movement else ""
                phase_frames = interval["end"] - interval["start"] + 1
                position = frame_index - interval["start"] + 1
                items = [
                    ((24, 14), title or "Hareket dışı", 34, (235, 235, 235)),
                    ((24, 58), turkish_upper(PHASE_LABELS[interval["phase"]]), 44, color),
                    ((width - 420, 20), f"Kare {frame_index}  |  {frame_index / fps:6.2f} s", 26, (200, 200, 200)),
                    ((width - 420, 60), f"Faz içinde {position}/{phase_frames} kare", 24, (170, 170, 170)),
                ]
                if source_label:
                    items.append(((width - 820, 20), source_label, 24, (120, 210, 255)))
                if reference is not None:
                    ref_row = next(row for row in reference if row["start"] <= frame_index <= row["end"])
                    items.append(((16, height - ref_h + 2),
                                  f"{reference_label}: {ref_row['movement_id'] or '-'} {PHASE_LABELS[ref_row['phase']]}", 20,
                                  (200, 200, 200)))
                if movement and interval["phase"] == "fixation" and frame_index - interval["start"] < round(ANCHOR_BANNER_SEC * fps):
                    cv2.circle(canvas, (width // 2 - 185, 84), 12, (80, 255, 80), -1)
                    items.append(((width // 2 - 160, 60), f"SABİTLEME ANI (kare {interval['start']})", 40, (80, 255, 80)))
                x = 16
                for phase, label in legend:
                    cv2.rectangle(canvas, (x, y0 + bar_h - 22), (x + 16, y0 + bar_h - 8), PHASE_COLORS[phase], -1)
                    items.append(((x + 22, y0 + bar_h - 26), label, 18, (220, 220, 220)))
                    x += 22 + int(_font(18).getlength(label)) + 28
                for interval_row in intervals:
                    if interval_row["movement_id"] and interval_row is next(i for i in intervals if i["movement_id"] == interval_row["movement_id"]):
                        x0 = int(round(interval_row["start"] / frame_count * width))
                        items.append(((x0 + 6, y0 + 2), interval_row["movement_id"], 22, (240, 240, 240)))
                _draw_text(canvas, items)
                for writer in writers:
                    writer.write(canvas)
                written += 1
        finally:
            for writer in writers:
                writer.release()
    finally:
        for _, capture in captures:
            capture.release()
    if written != frame_count:
        raise RuntimeError("phase video did not preserve the complete timeline")
    return {
        "schema_version": 1,
        "status": "phase_video_rendered",
        "phase_source": "reviewed_timeline_anchors",
        "score_effect": False,
        "source_videos": {camera_id: {"path": str(path), "sha256": sha256_file(path)} for camera_id, path in camera_videos.items()},
        "output_video": {"path": str(output_path), "sha256": sha256_file(output_path)},
        "slow_output_video": None if slow_output_path is None else {
            "path": str(slow_output_path), "sha256": sha256_file(Path(slow_output_path)),
            "slowdown": slowdown, "playback_fps": fps / slowdown,
        },
        "frame_count": frame_count,
        "fps": fps,
        "duration_sec": round(frame_count / fps, 6),
        "phase_labels_tr": PHASE_LABELS,
        "phase_source_label": source_label,
        "intervals": intervals,
        "reference_intervals": reference,
    }


def write_phase_manifest(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path

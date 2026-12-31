"""What the athlete, the expert and the reader of a table see: the right value, state, moment, side and camera.

The results of the rules have their own tests. Here a small report is written by hand, and the pages, pictures and
videos made from it have to say what is in it. The checks read values, not sentences.
"""

from __future__ import annotations

import base64
import csv
import re
from copy import deepcopy
from html import unescape
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from src.poomsae_scoring import load_poomsae_spec
from src.poomsae_scoring.athlete_page import build_athlete_page, load_athlete_text
from src.poomsae_scoring.error_video import render_decision_evidence_video
from src.poomsae_scoring.review_report import _automatic_segmentation_html, _recording_label, _rule_section_block
from src.poomsae_scoring.rule_events import ALLOWANCE_NOTE, STATE_LABELS, build_rule_events
from src.poomsae_scoring.rule_review import render_rule_pictures
from src.poomsae_scoring.technique_rules import load_technique_rules
from src.poomsae_scoring.video_cards import draw_evidence_panel
from src.pose3d_html_viewer import _normalize_for_viewer
from src.visualization_3d import COCO_WHOLEBODY_EDGES
from tests.output_checks import STATE_WORDS, numbers_in

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "config" / "scoring" / "technique_rules"
CATALOGUE = load_technique_rules(RULES / "taegeuk_1_technique_rules_v1.yaml")
SPEC = load_poomsae_spec(ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml")
TEXT = load_athlete_text(
    RULES / "taegeuk_1_athlete_text.yaml", CATALOGUE, yaml.safe_load((RULES / "taegeuk_1_referee_text.yaml").read_text(encoding="utf-8")))
TIMELINE = {"timeline_id": "by-hand", "fps": 60.0, "frame_count": 1200, "segments": []}
LEFT_BODY, RIGHT_BODY = (5, 7, 9, 11, 13, 15, 17, 18, 19), (6, 8, 10, 12, 14, 16, 20, 21, 22)


def _row(rule_id: str, state: str, first: int, last: int, landmarks: list[int], *, at_kick: bool = False, value: float = 1.0) -> dict[str, Any]:
    rule = next(item for item in CATALOGUE["rules"] if item["id"] == rule_id)
    return {
        "rule_id": rule_id, "state": state, "reason": None, "value": value, "uncertainty": 0.5, "interval": [value - 0.5, value + 0.5],
        "evidence": {"start_frame": first, "end_frame": last, "landmarks": landmarks, "at_kick": at_kick},
        **{key: rule[key] for key in ("correct", "error", "source", "error_group", "basis")},
        **{key: rule["check"][key] for key in ("measure", "operator", "limits", "unit", "target")},
        "measure_label": rule["check"]["measure"], "basis_label": rule["basis"],
    }


def _report(rows: dict[str, list[dict[str, Any]]], ends: dict[str, int], kicks: dict[str, int] | None = None) -> dict[str, Any]:
    """A report of these results; movements without an end moment are not in the recording."""
    names = ["READY", *(movement["movement_id"] for movement in SPEC["movements"]), "PERFORMANCE"]
    return {
        "movement_timeline_id": TIMELINE["timeline_id"], "catalogue": {"version": CATALOGUE["version"]}, "form_findings": [],
        "sections": [{"movement_id": name, "movement_label": name, "present": name in ends, "results": rows.get(name, []),
                      "fixation_frame": ends.get(name), "kick_frame": (kicks or {}).get(name)} for name in names],
        **{f"{state}_groups": [{"movement_id": name, "error_group": row["error_group"], "rule_ids": [row["rule_id"]]}
                               for name, own in rows.items() for row in own if row["state"] == state] for state in ("candidate", "deviation")},
    }


def _write_points(path: Path, points: dict[tuple[str, int], dict[int, tuple[float, float]]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_idx", "camera_id", "person_id", "joint_idx", "x", "y", "score", "valid"])
        for (camera, frame), joints in points.items():
            writer.writerows([frame, camera, 1, joint, x, y, 0.9, True] for joint, (x, y) in joints.items())
    return path


def _write_video(path: Path, frames: int, size: tuple[int, int], step: int = 0, fps: float = 60.0) -> Path:
    """Grey pictures; with ``step`` the brightness tells the number of the frame."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for frame in range(frames):
        writer.write(np.full((size[1], size[0], 3), step * frame if step else 40, dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every text that is drawn into a picture, in order."""
    texts: list[str] = []
    draw_text = ImageDraw.ImageDraw.text

    def note(self, xy, text, *args, **options):
        texts.append(str(text))
        return draw_text(self, xy, text, *args, **options)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", note)
    return texts


# --- states and moments -----------------------------------------------------------------


def test_every_state_is_called_by_its_own_name() -> None:
    assert STATE_LABELS == STATE_WORDS


def _unclear_moments(report: dict[str, Any], heading: str) -> list[str]:
    page = build_athlete_page(report, TIMELINE, SPEC, TEXT)
    block = next(item for item in re.findall(r"<section class=points>(.*?)</section>", page, re.S) if f"<h3>{heading}</h3>" in item)
    return re.findall(r"\d+:\d\d,\d", unescape(block))


def test_what_is_not_clear_is_to_be_looked_at_where_the_technique_ends() -> None:
    rows = {name: [_row("AG-01", "boundary", end - 2, end + 2, [15, 16])] for name, end in (("M05", 360), ("M06", 444))}
    report = _report(rows, {"M05": 360, "M06": 444})
    assert _unclear_moments(report, "5. hareket") == ["0:06,0"]
    assert _unclear_moments(report, "6. hareket") == ["0:07,4"]


def test_what_is_not_clear_in_a_kick_is_to_be_looked_at_at_the_kick() -> None:
    """At the end of the technique the leg is down again."""
    report = _report({"M14": [_row("AC-02", "boundary", 535, 545, [12, 14, 16], at_kick=True)]}, {"M14": 600}, {"M14": 540})
    assert _unclear_moments(report, "14. hareket") == ["0:09,0"]


def test_the_video_stops_at_the_kick_for_a_kick_and_at_the_end_for_the_rest() -> None:
    rows = [_row("AC-02", "boundary", 535, 545, [12, 14, 16], at_kick=True), _row("JR-08", "boundary", 598, 602, [9, 11])]
    events = build_rule_events(_report({"M14": rows}, {"M14": 600}, {"M14": 540}), TIMELINE)["events"]
    stops = {tuple(event["rule_ids"]): event["evidence_window"]["anchor_frame"] for event in events}
    assert stops == {("AC-02",): 540, ("JR-08",): 600}


def test_the_picture_of_an_error_is_from_the_moment_it_was_measured(tmp_path: Path) -> None:
    body = {joint: (100.0 + 10 * (joint % 2), 40.0 + 8 * joint) for joint in range(23)}
    report = _report({"M05": [_row("AG-01", "candidate", 40, 44, [15, 16, 17, 20])]}, {"M05": 60})
    video = _write_video(tmp_path / "a.avi", 62, (320, 240), step=3)
    table = _write_points(tmp_path / "points.csv", {("a", frame): body for frame in range(62)})
    page = build_athlete_page(report, TIMELINE, SPEC, TEXT, cameras=[("a", video)], keypoints_2d=table)
    picture, = re.findall(r"data:image/jpeg;base64,([^']+)'", page)
    image = cv2.imdecode(np.frombuffer(base64.b64decode(picture), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert float(np.median(image)) / 3 == pytest.approx(42, abs=1)


@pytest.mark.parametrize(("degrees", "said"), [(-24.4, "24° sola"), (31.0, "31° sağa")])
def test_every_page_tells_how_far_the_body_was_turned(degrees: float, said: str) -> None:
    """Otherwise "undecided" would hide the very thing that was seen: the direction."""
    turned = _row("AG-01", "boundary", 358, 362, [15, 16])
    turned.update(reason="body_turned", evidence={**turned["evidence"], "body_turned_deg": degrees})
    report = _report({"M05": [turned], "M06": [_row("AG-01", "boundary", 442, 446, [15, 16])]}, {"M05": 360, "M06": 444})
    fifth, sixth = (next(item for item in report["sections"] if item["movement_id"] == name) for name in ("M05", "M06"))
    fifth["body_turned_deg"] = degrees
    page = build_athlete_page(report, TIMELINE, SPEC, TEXT)
    points = {name: next(item for item in re.findall(r"<section class=points>(.*?)</section>", page, re.S) if f"<h3>{name}" in item)
              for name in ("5. hareket", "6. hareket")}
    cards = {event["movement_id"]: " ".join(event["user_explanation"]["items"]) for event in build_rule_events(report, TIMELINE)["events"]}
    for own, other in ((_rule_section_block(fifth, None), _rule_section_block(sixth, None)), points.values(), cards.values()):
        assert said in own and "dönük" not in other


def test_a_whole_recording_is_not_called_a_partial_one() -> None:
    names = [movement["movement_id"] for movement in SPEC["movements"]]
    said = [_recording_label({"coverage": {"recording_scope": scope, "observed_movement_ids": seen}}, SPEC)
            for scope, seen in (("complete_performance", names), ("partial_sequence", names[:6]))]
    assert said == ["Tam kayıt · 18/18", "Kısmi kayıt · 6/18"]


def test_a_movement_nothing_was_measured_of_is_not_headed_measured_only() -> None:
    def head(*states: str) -> str:
        section = {"movement_id": "M05", "movement_label": "x", "results": [
            {**_row("AG-01", state, 1, 2, [15]), "rule_id": f"AG-0{number}"} for number, state in enumerate(states)]}
        return re.search(r"<small>(.*?)</small></summary>", _rule_section_block(section, None))[1]

    assert head("not_measurable", "not_measurable") == "2 ölçülemedi"
    assert head("measured_only", "not_measurable") == "yalnız ölçüm · 1 ölçülemedi"
    assert head("conforms", "measured_only") == "1 uygun"


# --- pictures and videos ----------------------------------------------------------------


def test_the_rule_picture_shows_the_value_and_tells_left_from_right(tmp_path: Path, drawn: list[str]) -> None:
    """The caption of the picture: yellow is the athlete's left, blue the right."""
    spots = {joint: (60.0 + 12 * (number % 3), 20.0 + 18 * number) for number, joint in enumerate(LEFT_BODY)}
    points = {("a", 5): spots, ("a", 9): dict(zip(RIGHT_BODY, spots.values(), strict=True))}
    rows = {"M01": [_row("AS-01", "boundary", 4, 6, [15], value=12.3)], "M02": [_row("AS-01", "conforms", 8, 10, [16], value=45.6)]}
    paths = render_rule_pictures(
        _report(rows, {"M01": 5, "M02": 9}), [("a", _write_video(tmp_path / "a.avi", 10, (160, 200)))],
        _write_points(tmp_path / "points.csv", points), tmp_path / "pictures")
    found = {}
    for path in paths:
        red, green, blue = np.asarray(Image.open(path).convert("RGB")).astype(int)[96:856].transpose(2, 0, 1)  # the camera, not the table
        found[path.stem] = int(((red > 200) & (green > 140) & (blue < 90)).sum()), int(((blue > 200) & (red < 110)).sum())
    assert found["M01"][0] > 500 > 20 > found["M01"][1] and found["M02"][1] > 500 > 20 > found["M02"][0], found
    values = [[number for number, _half in numbers_in(text)] for text in drawn]
    assert any(ALLOWANCE_NOTE in text for text in drawn)  # which allowances were measured, as on the review page
    assert [12.3, 0.5] in values and [45.6, 0.5] in values, values


def test_every_camera_of_the_video_has_its_own_points(tmp_path: Path) -> None:
    places = {"left_side": (60, 60), "right_side": (260, 120)}
    cameras = {name: _write_video(tmp_path / f"{name}.avi", 3, (320, 180), fps=2.0) for name in places}
    table = _write_points(tmp_path / "points.csv", {(name, 1): {9: place} for name, place in places.items()})
    event = {
        "event_id": "E1", "event_kind": "technique_rule_candidate", "movement_id": "M01", "movement_name": "", "display_color": "red",
        "deduction_points": None, "measurement": {"value": 1.0}, "visual_geometry": {"joint_indices": [9]},
        "evidence_window": {"start_frame": 1, "anchor_frame": 1, "end_frame": 1},
    }
    output = tmp_path / "out.mp4"
    render_decision_evidence_video(
        camera_videos=cameras, keypoints_2d_csv=table, output_path=output, deduction_freeze_seconds=0.0,
        evidence_events={"status": "decision_evidence_events", "frame_count": 3, "fps": 2.0, "events": [event], "measurement_space": "",
                         "camera_overlay_space": "", "camera_overlay_warning": ""})
    capture = cv2.VideoCapture(str(output))
    assert capture.read()[0]
    seen, frame = capture.read()
    capture.release()
    assert seen and frame.shape[1] == 1920

    def marked(pane: int, place: tuple[int, int]) -> bool:
        x, y = 960 * pane + 3 * place[0], 3 * place[1]  # 320 x 180 on a pane of 960 x 540
        spot = frame[y - 6:y + 7, x - 6:x + 7].astype(int)
        return bool(np.mean(spot[:, :, 2] > spot[:, :, 1] + 35) > 0.2)

    assert [[marked(pane, place) for place in places.values()] for pane in (0, 1)] == [[True, False], [False, True]]


def _panel(drawn: list[str], frame: int, value: float | None) -> list[str]:
    event = {"event_id": f"E{frame}", "movement_id": "M01", "movement_name": "", "display_color": "red", "deduction_points": None,
             "measurement": {"value": value}, "user_explanation": {"title": "x", "measured": "7,7 cm"}}
    draw_evidence_panel(np.zeros((540, 1280, 3), dtype=np.uint8), [event], frame, 60.0, 0)
    return drawn


def test_every_card_of_the_video_names_its_own_movement(drawn: list[str]) -> None:
    """M03 left out starts where M02 ends: the card of M02 stood under the title of M03."""
    events = [{"event_id": name, "movement_id": name, "movement_name": f"ad {name}", "display_color": "red", "deduction_points": None,
               "measurement": {"value": 1.0}, "user_explanation": {"title": f"olay {name}", "measured": "1 cm"}} for name in ("M03", "M02")]
    draw_evidence_panel(np.zeros((540, 1280, 3), dtype=np.uint8), events, 90, 60.0, 0)
    assert {"M03 · olay M03", "M02 · olay M02"} <= set(drawn)
    assert "ad M03" not in " ".join(drawn)  # no single movement heads the panel


def test_the_panel_of_the_video_tells_its_own_time_and_frame(drawn: list[str]) -> None:
    texts = _panel(drawn, 90, 7.7)
    assert "7,7 cm" in texts
    assert any({float(item) for item in re.findall(r"\d+(?:\.\d+)?", text)} == {1.5, 90.0} for text in texts), texts


def test_the_panel_shows_no_number_for_what_was_not_measured(drawn: list[str]) -> None:
    texts = _panel(drawn, 91, None)
    assert not [text for text in texts if "7,7" in text]
    assert [text for text in texts if re.fullmatch(r"[-−]?\d+(?:[.,]\d+)?\D{0,4}", text)] == ["1"]  # the number of the card


# --- the finder's doubts ----------------------------------------------------------------


@pytest.mark.parametrize("labelled", [False, True])
@pytest.mark.parametrize(("where", "doubt"), [
    ("segment", {"boundary_status": "unclear"}),
    ("segment", {"end_moment": {"status": "not_seen"}}),
    ("segment", {"end_moment": {"status": "not_clear"}}),
    ("segment", {"end_moment": {"status": "seen", "range": {"timing": "uncertain", "earliest_frame": 98, "latest_frame": 108}}}),
    ("presence", {"status": "unclear"}),
], ids=["place", "end not seen", "end not clear", "two ends", "performed or not"])
def test_a_doubt_about_a_movement_is_on_the_review_page(labelled: bool, where: str, doubt: dict[str, Any]) -> None:
    """With hand labels to compare with as well as without: the page of a sure movement and of a doubtful one differ."""
    sure = {
        "summary": {"selected_movement_count": 2, "expected_movement_count": 2, "detected_candidate_count": 2},
        "movement_presence": {name: {"status": "performed"} for name in ("M01", "M02")},
        "segments": [{"movement_id": name, "start_frame": start, "end_frame": start + 60, "anchors": {"fixation": start + 45}}
                     for name, start in (("M01", 10), ("M02", 71))],
        "reference_comparison": {"movements": [
            {"movement_id": name, "status": "compared", "start": {"proposed_frame": start, "reference_frame": start, "delta_frames": 0},
             "phases": {"fixation": {"delta_frames": 0}}} for name, start in (("M01", 10), ("M02", 71))] if labelled else []},
    }
    doubtful = deepcopy(sure)
    (doubtful["segments"][1] if where == "segment" else doubtful["movement_presence"]["M02"]).update(doubt)
    assert _automatic_segmentation_html(doubtful, 60.0)[1] != _automatic_segmentation_html(sure, 60.0)[1]


# --- 3D views ---------------------------------------------------------------------------


def test_the_3d_viewer_does_not_mirror_the_athlete() -> None:
    """x right, y forward, z up in the file; y up in the viewer. A mirror image would swap left and right."""
    points = np.zeros((1, 133, 3))
    points[0, 1], points[0, 2], points[0, 3] = np.eye(3)  # one step to the right, forward, up
    seen = _normalize_for_viewer(points)[0]
    right, forward, up = seen[1:4] - seen[0]
    assert np.linalg.det(np.stack([right, forward, up])) > 0.0
    assert up[1] > 0.0 and up[0] == up[2] == 0.0 and right[0] > 0.0 and right[1] == right[2] == 0.0


def test_the_drawn_skeleton_joins_no_left_limb_to_a_right_one() -> None:
    def side(joint: int) -> str:
        if joint == 0:
            return "middle"
        if joint < 17:
            return "left" if joint % 2 else "right"
        return "left" if joint < 20 or 91 <= joint < 112 else "right"

    crossing = {tuple(sorted(edge)) for edge in COCO_WHOLEBODY_EDGES if {side(joint) for joint in edge} == {"left", "right"}}
    assert crossing == {(5, 6), (11, 12)}  # shoulders and hips
    limbs = {(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)}
    assert limbs <= {tuple(sorted(edge)) for edge in COCO_WHOLEBODY_EDGES}

from __future__ import annotations

import pytest

from src.poomsae_scoring.phase_video import PHASE_COLORS, PHASE_LABELS, phase_intervals


def test_phases_cover_every_frame_in_anchor_order() -> None:
    segments = [
        {"movement_id": "M01", "start_frame": 10, "end_frame": 29,
         "anchors": {"fixation": 25, "preparation": 12, "execution": 20}},
        {"movement_id": "M02", "start_frame": 30, "end_frame": 39,
         "anchors": {"preparation": 30, "fixation": 36}},
    ]
    intervals = phase_intervals(segments, 45)
    assert [(row["movement_id"], row["phase"], row["start"], row["end"]) for row in intervals] == [
        (None, "ready", 0, 9),
        ("M01", "preparation", 10, 19),
        ("M01", "execution", 20, 24),
        ("M01", "fixation", 25, 29),
        ("M02", "preparation", 30, 35),
        ("M02", "fixation", 36, 39),
        (None, "after_recording", 40, 44),
    ]
    covered = [frame for row in intervals for frame in range(row["start"], row["end"] + 1)]
    assert covered == list(range(45))


def test_only_what_follows_the_last_movement_is_the_end_of_the_recording() -> None:
    segments = [{"movement_id": name, "start_frame": start, "end_frame": start + 9, "anchors": {"fixation": start + 5}}
                for name, start in (("M01", 10), ("M02", 30))]
    gaps = [(row["phase"], row["start"], row["end"]) for row in phase_intervals(segments, 50) if row["movement_id"] is None]
    assert gaps == [("ready", 0, 9), ("between", 20, 29), ("after_recording", 40, 49)]
    assert set(PHASE_LABELS) == set(PHASE_COLORS)


def test_overlapping_or_out_of_segment_anchors_are_rejected() -> None:
    with pytest.raises(ValueError):
        phase_intervals([{"movement_id": "M01", "start_frame": 0, "end_frame": 9, "anchors": {"fixation": 12}}], 20)
    with pytest.raises(ValueError):
        phase_intervals([
            {"movement_id": "M01", "start_frame": 0, "end_frame": 9, "anchors": {"fixation": 5}},
            {"movement_id": "M02", "start_frame": 8, "end_frame": 12, "anchors": {"fixation": 10}},
        ], 20)


def test_turkish_upper_keeps_dotted_i() -> None:
    from src.poomsae_scoring.phase_video import turkish_upper

    assert turkish_upper("Sabitleme") == "SABİTLEME"
    assert turkish_upper("Ağırlık aktarımı") == "AĞIRLIK AKTARIMI"


def test_every_phase_of_the_form_has_a_turkish_name_and_a_colour() -> None:
    from pathlib import Path

    from src.poomsae_scoring import load_poomsae_spec
    from src.poomsae_scoring.phase_video import PHASE_COLORS, PHASE_LABELS

    root = Path(__file__).resolve().parents[1]
    spec = load_poomsae_spec(root / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml")
    phases = {phase for movement in spec["movements"] for phase in movement["phases"]} - {"kihap"}  # a sound, never placed
    assert phases <= set(PHASE_LABELS) and set(PHASE_COLORS) == set(PHASE_LABELS)
    assert len(set(PHASE_LABELS.values())) == len(PHASE_LABELS)


def test_an_upright_phone_is_not_squashed_in_the_phase_video(tmp_path) -> None:
    import cv2
    import numpy as np

    from src.poomsae_scoring.phase_video import render_phase_video

    path = tmp_path / "phone.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (360, 640))
    for _frame in range(12):
        image = np.full((640, 360, 3), 60, dtype=np.uint8)
        cv2.circle(image, (180, 320), 100, (255, 255, 255), -1)
        writer.write(image)
    writer.release()
    segment = {"movement_id": "M14", "start_frame": 2, "end_frame": 11, "anchors": {
        "preparation": 2, "kick_execution": 3, "kick_apex": 5, "rechamber": 6, "landing": 7, "punch_execution": 8, "fixation": 10}}
    render_phase_video(camera_videos={"p1": path}, segments=[segment], movement_names={"M14": "tekme"}, fps=10.0, output_path=tmp_path / "phases.mp4")
    capture = cv2.VideoCapture(str(tmp_path / "phases.mp4"))
    ok, frame = capture.read()
    capture.release()
    assert ok
    pane = frame[120:660, :, 0] > 200
    pane[:40, :200] = False  # the camera's name
    rows, columns = np.flatnonzero(pane.any(axis=1)), np.flatnonzero(pane.any(axis=0))
    assert abs(len(rows) - len(columns)) <= 4 and abs(len(rows) - 200 * 540 / 640) <= 4
    assert abs(columns.mean() - 480) <= 2

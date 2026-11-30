from __future__ import annotations

import pytest

from src.poomsae_scoring.phase_video import phase_intervals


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

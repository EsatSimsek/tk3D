"""Three and four phone videos all the way through the alignment, with phones that stop at different moments.

The end of the poomsae is looked for in two phones only. What the others miss showed in no test with two phones.
The videos and the stand-in for the neural network are those of ``test_phone_chain``.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.artifact_io import load_json_object
from src.camera_calibration import load_calibration_bundle
from src.frame_times import read_recording
from src.phone_recordings import refuse_continued_videos
from src.refusals import Refusal
from src.video_io import load_session
from tests.test_phone_chain import DISTANCE_M, FPS, PLACES, _align, _painted_number, _reconstruct, _write_video

LAST_MOVE_SEC = 49.0  # the athlete steps until then, and stands still to the end of the videos


@pytest.fixture(scope="module")
def four_phones(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("dort") / "deneme"
    folder.mkdir()
    for name in PLACES:
        _write_video(folder / f"{name}.avi", name)
    return folder


@pytest.fixture(scope="module")
def output(tmp_path_factory) -> Path:
    """One place for all attempts: a video that did not change is read only once."""
    return tmp_path_factory.mktemp("cikti")


def _folder(four_phones: Path, target: Path, *names: str, **stops: float) -> Path:
    """The same recordings; a phone named in ``stops`` was switched off at that second of the first phone's clock."""
    folder = target / "deneme"
    folder.mkdir()
    for name in names or PLACES:
        if name in stops:
            _write_video(folder / f"{name}.avi", name, until=stops[name])
        else:
            os.link(four_phones / f"{name}.avi", folder / f"{name}.avi")
    return folder


def _start(first: str, name: str) -> float:
    return PLACES[name][1] - PLACES[first][1]


def test_four_phones_become_clips_of_the_whole_poomsae_and_a_3d_pose(four_phones, output, tmp_path, monkeypatch) -> None:
    root = _align(monkeypatch, four_phones, output, "dort")
    report = load_json_object(root / "json" / "alignment_report.json")
    offsets = report["start_refined"]["offsets_sec"]
    first = report["reference_camera"]
    assert offsets == pytest.approx({name: _start(first, name) for name in PLACES}, abs=0.008)
    centres = {name: -cv2.Rodrigues(camera.rotation_vector)[0].T @ camera.translation_vector
               for name, camera in load_calibration_bundle(root / "calibration" / "cameras.json").calibrations.items()}  # fmt: skip
    assert np.linalg.norm(centres["sag"] - centres["sol"]) == pytest.approx(DISTANCE_M * np.sqrt(2.0), abs=0.04)
    assert report["clips"]["end_sec"] + PLACES[first][1] > LAST_MOVE_SEC + 1.0
    assert report["performance"]["shorter_rest_sec"] == {}

    clips = load_session(root / "source" / "session.yaml")
    assert {camera.camera_id for camera in clips.cameras} == set(PLACES)
    shown = {camera.camera_id: _painted_number(cv2.VideoCapture(str(camera.video_path)).read()[1]) for camera in clips.cameras}
    common = [number / FPS + _start(first, name) for name, number in shown.items()]
    assert np.ptp(common) < 1.0 / FPS + 0.01, "every clip begins at the same instant"

    result = _reconstruct(monkeypatch, type("Aligned", (), {"root": root}), tmp_path)
    assert result.quality_passed
    pose = load_json_object(result.main_3d_path)
    assert np.median(np.array(pose["used_cameras"])[:, :17]) == 4


def test_the_third_phone_that_stops_during_the_poomsae_ends_the_command(four_phones, output, tmp_path, monkeypatch) -> None:
    """Before, the poomsae was cut to what ``sol`` had, and the command said that all was well."""
    folder = _folder(four_phones, tmp_path, "arka", "sag", "sol", sol=46.0)
    # On the clock of "arka", which started 0.73 s later: the last image at 45.2, the last movement at 48.3.
    with pytest.raises(SystemExit, match="Neden: sol kaydı 45.2. saniyede bitiyor .3.[4-9] saniye eksik.. .*hareketi 48.[1-5]. saniyede"):
        _align(monkeypatch, folder, output, "uc")
    root = output / "deneme" / "runs" / "uc"
    assert load_json_object(root / "run_state.json")["status"] == "failed"
    assert not (root / "source").exists() and not (root / "session_synced.yaml").exists()


def test_one_of_the_two_searched_phones_stops_and_the_others_tell_where_the_end_was(four_phones, output, tmp_path, monkeypatch) -> None:
    folder = _folder(four_phones, tmp_path, arka=46.0)
    with pytest.raises(SystemExit, match="Neden: arka kaydı 45.2. saniyede bitiyor .3.[4-9] saniye eksik."):
        _align(monkeypatch, folder, output, "ilk-kisa")


def test_a_phone_that_stops_before_the_poomsae_is_named_before_the_floor_is_searched(four_phones, output, tmp_path, monkeypatch) -> None:
    folder = _folder(four_phones, tmp_path, yan=27.0)
    with pytest.raises(SystemExit, match="Neden: yan kaydı 26.2. saniyede bitiyor. Tahta en son"):
        _align(monkeypatch, folder, output, "erken")
    readings = load_json_object(output / "deneme" / "runs" / "erken" / "json" / "alignment_report.json")["readings"]
    assert sum(entry["kind"] == "boards" for entry in readings) == len(PLACES), "read once, not again for the floor"


def test_the_second_file_of_one_recording_is_known_by_its_first_view(tmp_path) -> None:
    rng = np.random.default_rng(1)
    hall = {name: cv2.resize(rng.integers(30, 220, (9, 16), np.uint8), (320, 180)) for name in ("a", "b")}
    parts = {"a_1": ("a", 0, 40), "a_2": ("a", 40, 70), "b": ("b", 0, 70)}
    videos = {}
    for name, (place, begin, finish) in parts.items():
        videos[name] = tmp_path / f"{name}.avi"
        writer = cv2.VideoWriter(str(videos[name]), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (320, 180))
        for index in range(begin, finish):
            image = cv2.cvtColor(hall[place], cv2.COLOR_GRAY2BGR)
            cv2.circle(image, (40 + 3 * index, 90), 12, (255, 255, 255), -1)  # somebody walks by
            writer.write(image)
        writer.release()
    recordings = {name: read_recording(path) for name, path in videos.items()}
    assert [len(recording["times"]) for recording in recordings.values()] == [40, 30, 70]
    with pytest.raises(Refusal, match="a_2.avi goes on where a_1.avi ends"):
        refuse_continued_videos(recordings, videos)
    refuse_continued_videos({name: recordings[name] for name in ("a_2", "b")}, videos)

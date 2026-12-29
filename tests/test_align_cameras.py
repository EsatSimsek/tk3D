from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import align_cameras
from src.camera_calibration import MultiviewCalibration, load_calibration_bundle
from src.start_time_offsets import VideoClockError
from src.synchronized_clips import DiskFullError, VideoHeader, video_header
from src.video_io import load_session
from tests.test_start_time_offsets import PHONES, _camera, _errors_ms, _track, later_tracks

UP = np.eye(4)


def _command(
    tmp_path: Path, monkeypatch, raises: tuple[float, ...] = (15.0,), swap: bool = False, error: str = "",
    found: bool = True, wrong_clock: bool = False, later: dict | None = None,
    full_disk: bool = False, board_sec: float | None = 20.0,
) -> tuple:  # fmt: skip
    """The command with stored athlete readings and a finished board calibration of the simulated phones."""
    folder = tmp_path / "Taegeuk çekimi 1"
    folder.mkdir()
    for name in PHONES:
        (folder / f"{name}.MP4").write_bytes(b"")
    (folder / "notlar.txt").write_text("video değil", encoding="utf-8")
    asked = []
    clips = []

    def calibrate(session, config, find_floor, read_detections, check_cameras):
        asked.append((session, config, find_floor))
        if error:
            raise ValueError(error)
        cameras = {name: _camera(name) for name in PHONES}
        if swap:  # a phone was moved after the boards were shown
            cameras["p2"].rotation_vector, cameras["p2"].translation_vector = (
                cameras["p4"].rotation_vector, cameras["p4"].translation_vector,
            )
        check_cameras(list(cameras.values()), {"multiview_rms_px": 0.4})
        report = {"multiview_rms_px": 0.4, "floor": {"boards": 3, "height_difference_mm": 1.0}, "last_board_sec": 30.0}
        return MultiviewCalibration(list(cameras.values()), report, UP)

    def write_clips(session, offsets, window, directory):
        if full_disk:
            raise DiskFullError("The clips may need 72 GB and only 20 GB are free")
        directory.mkdir()
        clips.append((session, offsets, window))
        return directory / "session.yaml", {"start_sec": window[0], "end_sec": window[1], "frame_count": 900, "size_bytes": 1e9}

    def read_poses(session, windows, sample_fps, model_config, offsets_sec=None, stored=None, check=None):
        if check is not None:  # the first reading, which looks for the hand raise
            assert windows == [(0.0, 60.0)]
            tracks = {name: _track(name, raises=raises) for name in PHONES}
            for name, track in tracks.items():
                check(name, track)
            return [tracks]
        asked.append((session, windows))
        if offsets_sec is not None:
            assert _errors_ms(offsets_sec) < 4.0
            return [later_tracks(**(later or {}))]
        return [{camera.camera_id: None for camera in session.cameras}]

    def find(tracks, offsets, earliest):
        if not found:
            raise ValueError("The start and end of the performance were not found")
        assert earliest == 30.0
        return (41.0, 71.0), [(40.0, 43.0), (70.0, 72.0)]

    def refuse_clock(*_args):
        raise VideoClockError("The start-time difference changes during the recording")

    if wrong_clock:
        monkeypatch.setattr(align_cameras, "refine_offsets_with_calibration", refuse_clock)
    monkeypatch.setattr(align_cameras, "calibrate_session", calibrate)
    monkeypatch.setattr(align_cameras, "video_fps", lambda path: 30.0)
    monkeypatch.setattr(align_cameras, "video_header", lambda path: VideoHeader(30.0, 1920, 1080, 2700))
    monkeypatch.setattr(align_cameras, "first_board_sec", lambda path, pattern, interval: board_sec)
    monkeypatch.setattr(align_cameras, "video_frame_times", lambda path: np.arange(0.0, 90.0, 0.1))
    monkeypatch.setattr(align_cameras, "write_synchronized_clips", write_clips)
    monkeypatch.setattr(align_cameras, "read_poses", read_poses)
    monkeypatch.setattr(align_cameras, "save_poses", lambda path, parts: None)
    monkeypatch.setattr(align_cameras, "find_performance", find)
    monkeypatch.setattr(sys, "argv", [
        "align", "--videos", str(folder), "--square-size-m", "0.08",
        "--output-root", str(tmp_path / "out"), "--run-id", "r1",
    ])  # fmt: skip
    return asked, clips


def _root(tmp_path: Path) -> Path:
    return tmp_path / "out" / "Taegeuk_ekimi_1" / "runs" / "r1"


def test_a_folder_of_videos_becomes_a_session_nobody_had_to_edit(tmp_path, monkeypatch, capsys) -> None:
    asked, clips = _command(tmp_path, monkeypatch)

    align_cameras.main()

    root = _root(tmp_path)
    session = load_session(root / "session_synced.yaml")
    assert [camera.camera_id for camera in session.cameras] == list(PHONES)
    assert all(camera.video_path.is_file() for camera in session.cameras)
    assert _errors_ms({camera.camera_id: camera.time_offset_sec for camera in session.cameras}) < 4.0
    bundle = load_calibration_bundle(root / "calibration" / "cameras.json")
    assert set(bundle.calibrations) == set(PHONES)
    # The boards are read with the start times found first, and the floor is searched, not typed in.
    calibrated_session, config, find_floor = asked[0]
    assert find_floor is True
    assert config["checkerboard"]["square_size_m"] == 0.08
    assert _errors_ms({camera.camera_id: camera.time_offset_sec for camera in calibrated_session.cameras}) < 20.0
    assert json.loads((root / "run_state.json").read_text(encoding="utf-8"))["status"] != "failed"
    # The poomsae is looked for after the board is gone, in the clocks of two phones.
    looked_at, [(start, end)] = asked[1]
    assert [camera.camera_id for camera in looked_at.cameras] == list(PHONES)[:2]
    assert start <= 30.0 < end
    assert clips[0][2] == (41.0, 71.0)
    # Its last seconds are read once more from every phone.
    checked, parts = asked[2]
    assert [camera.camera_id for camera in checked.cameras] == list(PHONES)
    assert parts == [(56.0, 71.0)]
    shown = capsys.readouterr().out
    assert "41.0-71.0. saniyeleri" in shown
    assert "create_poomsae_profile.py" in shown
    assert "HİZALAMA TAMAM" in shown
    assert "p1: yerden yüksekliği 1.30 m" in shown
    assert "UYARI" not in shown


def test_a_phone_that_rose_a_few_centimetres_is_named_in_a_warning(tmp_path, monkeypatch, capsys) -> None:
    """Too little for a refusal here, but the 3D step has the narrower limit."""
    _command(tmp_path, monkeypatch, later={"moved": "p2", "aside_m": (0.0, -0.025, 0.0)})
    align_cameras.main()
    shown = capsys.readouterr().out
    assert "UYARI" in shown and "Şüpheli telefon: p2." in shown
    assert (_root(tmp_path) / "session_synced.yaml").is_file()


@pytest.mark.parametrize(
    ("changes", "advice"),
    [
        ({"raises": ()}, "elini hızla başının üstüne"),
        ({"error": "p2: need at least 12 checkerboard detections, got 3"}, "Tahtayı her telefona yakından"),
        ({"swap": True}, "bir telefon oynamış"),
        ({"wrong_clock": True}, "WhatsApp'tan geçmiş"),
        ({"later": {"moved": "p2", "turn_deg": (2.0, 0.0, 0.0)}}, "Şüpheli telefon: p2\nNe yapmalı: Bir telefon tahta gösterildikten sonra"),
        ({"later": {"late": "p4", "late_sec": 0.3}}, "Şüpheli telefon: p4\nNe yapmalı: Başlama farkı el kaldırmadan poomsae'ye"),
        ({"later": {"raises": ()}}, "son saniyelerinde telefonlar birbiriyle karşılaştırılamadı"),
        ({"raises": ()}, "en geç 60 saniye içinde son telefonu da başlatın .*--window 0 120"),
        ({"full_disk": True}, "72 GB(.|\n)*Ne yapmalı: Kayıtta sorun yok, yeniden çekmeyin"),
        ({"board_sec": None}, "9x6 board: p1, p2, p3, p4(.|\n)*--pattern"),
        ({"found": False}, "--performance BAŞLANGIÇ BİTİŞ ile verin \\(p1 videosunun"),
    ],
)
def test_a_failed_step_writes_no_result_and_says_what_to_film_again(tmp_path, monkeypatch, changes, advice) -> None:
    _command(tmp_path, monkeypatch, **changes)

    with pytest.raises(SystemExit, match=advice):
        align_cameras.main()

    root = _root(tmp_path)
    assert not (root / "session_synced.yaml").exists()
    assert not (root / "calibration" / "cameras.json").exists()
    assert json.loads((root / "run_state.json").read_text(encoding="utf-8"))["status"] == "failed"


def test_what_the_attempt_needs_is_told_before_anything_slow(tmp_path, monkeypatch, capsys) -> None:
    asked, _ = _command(tmp_path, monkeypatch)
    monkeypatch.setattr(align_cameras.shutil, "disk_usage", lambda path: SimpleNamespace(free=20e9))
    align_cameras.main()  # it may still be enough: how long the poomsae is shows later
    shown = capsys.readouterr().out
    # Four phones, 60 s of 1080p at 30 images a second.
    assert shown.index("18 GB yazılır; 20 GB boş") < shown.index("UYARI: Boş yer yetmeyebilir") < shown.index("[1/5]")
    assert "dakika sürer" in shown[: shown.index("[1/5]")]

    asked.clear()
    monkeypatch.setattr(align_cameras.shutil, "disk_usage", lambda path: SimpleNamespace(free=4e9))
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], "r2"])
    with pytest.raises(SystemExit, match="Only 4.0 GB are free(.|\n)*yer açıp aynı komutu"):
        align_cameras.main()
    assert not asked


def test_a_video_that_cannot_be_opened_is_named_before_anything_slow(tmp_path, monkeypatch) -> None:
    asked, _ = _command(tmp_path, monkeypatch)
    monkeypatch.setattr(align_cameras, "video_header", video_header)  # the videos of this test are empty files
    with pytest.raises(SystemExit, match="p1.MP4(.|\n)*asıl dosyayı USB"):
        align_cameras.main()
    assert not asked


def test_a_board_left_in_view_until_the_end_is_named(tmp_path, monkeypatch) -> None:
    _command(tmp_path, monkeypatch)
    monkeypatch.setattr(align_cameras, "video_frame_times", lambda path: np.arange(0.0, 25.0, 0.1))
    with pytest.raises(SystemExit, match="board was still seen at 30.0 s"):
        align_cameras.main()


def test_seconds_given_by_the_user_are_taken_as_they_are(tmp_path, monkeypatch) -> None:
    asked, clips = _command(tmp_path, monkeypatch, found=False)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--performance", "50", "80"])
    align_cameras.main()
    assert clips[0][2] == (50.0, 80.0)
    assert [windows for _, windows in asked[1:]] == [[(65.0, 80.0)]], "the given seconds are checked too"


def test_folders_that_cannot_be_used_are_named(tmp_path) -> None:
    (tmp_path / "ön.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match="at least two phones"):
        align_cameras.session_of_folder(tmp_path)
    (tmp_path / "ün.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match="names differ"):
        align_cameras.session_of_folder(tmp_path)

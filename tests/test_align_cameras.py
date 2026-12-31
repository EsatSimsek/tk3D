from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import align_cameras
from src.camera_calibration import MultiviewCalibration, load_calibration_bundle
from src.model_runtime import require_model_source
from src.refusals import Refusal
from src.start_time_offsets import VideoClockError
from src.synchronized_clips import DiskFullError, VideoHeader, video_header
from src.video_io import load_session
from tests.test_start_time_offsets import PHONES, _camera, _errors_ms, _track, later_tracks

UP = np.eye(4)


def _command(
    tmp_path: Path, monkeypatch, raises: tuple[float, ...] = (15.0,), swap: bool = False, error: Exception | None = None,
    found: bool = True, wrong_clock: bool = False, later: dict | None = None,
    full_disk: bool = False, no_model: bool = False, board_sec: float | None = 20.0, stops: dict[str, float] | None = None,
) -> tuple:  # fmt: skip
    """The command with stored athlete readings and a finished board calibration of the simulated phones."""
    folder = tmp_path / "Taegeuk çekimi 1"
    folder.mkdir()
    for name in PHONES:
        (folder / f"{name}.MP4").write_bytes(name.encode())
    (folder / "notlar.txt").write_text("video değil", encoding="utf-8")
    asked = []
    clips = []

    def calibrate(session, config, find_floor, read_detections, check_cameras):
        asked.append((session, config, find_floor))
        if error:
            raise error
        cameras = {name: _camera(name) for name in PHONES}
        if swap:  # a phone was moved after the boards were shown
            cameras["p2"].rotation_vector, cameras["p2"].translation_vector = (
                cameras["p4"].rotation_vector, cameras["p4"].translation_vector,
            )
        check_cameras(list(cameras.values()), {"multiview_rms_px": 0.4})
        report = {"multiview_rms_px": 0.4, "floor": {"boards": 3, "height_difference_mm": 1.0}, "last_board_sec": 30.0}
        return MultiviewCalibration(list(cameras.values()), report, UP)

    def write_clips(session, offsets, window, directory, frame_times):
        if full_disk:
            raise DiskFullError("disk_too_small", "The clips may need 72 GB", needed_gb=72.0, free_gb=20.0)
        directory.mkdir()
        clips.append((session, offsets, window))
        return directory / "session.yaml", {"start_sec": window[0], "end_sec": window[1], "frame_count": 900, "size_bytes": 1e9}

    def read_poses(session, windows, sample_fps, model_config, offsets_sec=None, stored=None, check=None):
        if check is not None:  # the first reading, which looks for the hand raise
            assert windows == [(0.0, 60.0)]
            if no_model:
                require_model_source(tmp_path / "vit_moe.py")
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
        assert earliest == 30.0
        until = min((stops or {}).get(name, 90.0) + offsets[name] for name in tracks)
        if not found or until < 71.1:
            raise Refusal("performance_not_found", "not found", after_sec=earliest, times=int(found))
        return (41.0, 71.0), [(40.0, 43.0), (70.0, 72.0)]

    def refuse_clock(*_args):
        raise VideoClockError("clock_changed", "The start-time difference changes", changes="p1-p2: 52 ms")

    if wrong_clock:
        monkeypatch.setattr(align_cameras, "refine_offsets_with_calibration", refuse_clock)
    monkeypatch.setattr(align_cameras, "calibrate_session", calibrate)
    monkeypatch.setattr(align_cameras, "video_fps", lambda path: 30.0)
    monkeypatch.setattr(align_cameras, "video_header", lambda path: VideoHeader(30.0, 1920, 1080, 2700))
    monkeypatch.setattr(align_cameras, "first_board_sec", lambda path, pattern, interval: board_sec)
    monkeypatch.setattr(align_cameras, "read_recording", lambda path: _recording(path, **(stops or {})))
    monkeypatch.setattr(align_cameras, "write_synchronized_clips", write_clips)
    monkeypatch.setattr(align_cameras, "read_poses", read_poses)
    monkeypatch.setattr(align_cameras, "save_poses", lambda path, parts: None)
    monkeypatch.setattr(align_cameras, "find_performance", find)
    monkeypatch.setattr(sys, "argv", [
        "align", "--videos", str(folder), "--square-size-m", "0.08",
        "--output-root", str(tmp_path / "out"), "--run-id", "r1",
    ])  # fmt: skip
    return asked, clips


def _recording(path: Path, seconds: float = 90.0, **stops: float) -> dict[str, np.ndarray]:
    """Images until this second of the phone's own video; every phone looks at another place."""
    view = np.random.default_rng(list(PHONES).index(path.stem)).integers(0, 255, (64, 64), np.uint8)
    times = np.arange(0.0, stops.get(path.stem, seconds) + 0.05, 0.1)
    return {"times": times, "size": np.array([1920, 1080]), "first_view": view, "last_view": view[::-1]}


def _require_turkish(text: str) -> None:
    """Every English sentence of the program has at least one of these words."""
    assert "Neden: " in text and "Ne yapmalı: " in text
    assert not re.search(r"\b(the|of|and|not|is|are|at|no|could|only|between)\b", text), text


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
        ({"error": Refusal("boards_too_few", "p2: 3 of 12", name="p2", found=3, needed=12)}, "p2: tahta 3 görüntüde.*\nNe yapmalı: Tahtayı her telefona yakından"),
        ({"swap": True}, "bir telefon oynamış"),
        ({"wrong_clock": True}, "WhatsApp'tan geçmiş"),
        ({"later": {"moved": "p2", "turn_deg": (2.0, 0.0, 0.0)}}, "Şüpheli telefon: p2\nNe yapmalı: Bir telefon tahta gösterildikten sonra"),
        ({"later": {"late": "p4", "late_sec": 0.3}}, "Şüpheli telefon: p4\nNe yapmalı: Başlama farkı el kaldırmadan poomsae'ye"),
        ({"later": {"raises": ()}}, "son saniyelerinde telefonlar birbiriyle karşılaştırılamadı"),
        ({"raises": ()}, "en geç 60 saniye içinde son telefonu da başlatın .*--window 0 120"),
        ({"full_disk": True}, "72 GB(.|\n)*Ne yapmalı: Kayıtta sorun yok, yeniden çekmeyin"),
        ({"board_sec": None}, "9x6 köşeli tahta bulunamayan telefon: p1, p2, p3, p4(.|\n)*--pattern"),
        ({"no_model": True}, "2B modelin kaynak kodu .external/vitpose. bu bilgisayarda yok(.|\\n)*Kayıtta sorun yok; kurulum eksik"),
        ({"found": False}, "--performance BAŞLANGIÇ BİTİŞ ile verin \\(p1 videosunun"),
    ],
)
def test_a_failed_step_writes_no_result_and_says_what_to_film_again(tmp_path, monkeypatch, changes, advice) -> None:
    _command(tmp_path, monkeypatch, **changes)

    with pytest.raises(SystemExit, match=advice) as refused:
        align_cameras.main()
    _require_turkish(str(refused.value))

    root = _root(tmp_path)
    assert not (root / "session_synced.yaml").exists()
    assert not (root / "calibration" / "cameras.json").exists()
    assert json.loads((root / "run_state.json").read_text(encoding="utf-8"))["status"] == "failed"


def test_a_stopped_attempt_is_stored_as_failed_and_hides_no_other_error(tmp_path, monkeypatch) -> None:
    _command(tmp_path, monkeypatch)

    def stopped(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(align_cameras, "_align", stopped)
    with pytest.raises(KeyboardInterrupt):
        align_cameras.main()
    state = json.loads((_root(tmp_path) / "run_state.json").read_text(encoding="utf-8"))
    assert (state["status"], state["error"]) == ("failed", "KeyboardInterrupt")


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
    with pytest.raises(SystemExit, match="Diskte yalnız 4.0 GB boş yer var(.|\n)*yer açıp aynı komutu"):
        align_cameras.main()
    assert not asked


def test_clips_of_earlier_attempts_are_listed_and_left_alone(tmp_path, monkeypatch, capsys) -> None:
    _command(tmp_path, monkeypatch)
    runs = _root(tmp_path).parent
    for run, folder, status in (("a1", "source", "completed"), ("a2", "source_yarim", "failed"), ("a3", "json", "failed")):
        (runs / run / folder).mkdir(parents=True)
        (runs / run / folder / "p1.avi").write_bytes(b"0" * 60_000_000)
        (runs / run / "run_state.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    align_cameras.main()
    shown = capsys.readouterr().out
    assert "Önceki denemelerin kesilmiş videoları 0.1 GB tutuyor; program silmez:" in shown
    assert f"{runs / 'a1' / 'source'}  0.1 GB (tamamlanmış hizalama)" in shown
    assert f"{runs / 'a2' / 'source_yarim'}  0.1 GB (yarıda kalmış deneme, silinebilir)" in shown
    assert str(runs / "a3") not in shown
    assert (runs / "a2" / "source_yarim" / "p1.avi").is_file()


def test_a_video_that_cannot_be_opened_is_named_before_anything_slow(tmp_path, monkeypatch) -> None:
    asked, _ = _command(tmp_path, monkeypatch)
    monkeypatch.setattr(align_cameras, "video_header", video_header)  # the videos of this test are empty files
    with pytest.raises(SystemExit, match="p1.MP4(.|\n)*asıl dosyayı USB"):
        align_cameras.main()
    assert not asked


def test_a_board_left_in_view_until_the_end_is_named(tmp_path, monkeypatch) -> None:
    _command(tmp_path, monkeypatch)
    monkeypatch.setattr(align_cameras, "read_recording", lambda path: _recording(path, 25.0))
    with pytest.raises(SystemExit, match="Tahta kaydın sonuna kadar görünüyor: en son 30.0. saniyede"):
        align_cameras.main()


def _own(name: str, seconds: float) -> float:
    """A second of the first phone's video on the clock of this phone's video."""
    return seconds - (PHONES[name][3] - PHONES["p1"][3])


@pytest.mark.parametrize(
    ("stops", "told", "searches"),
    [
        # The start and the end are looked for in p1 and p2; the others must have them too.
        ({"p3": 60.0}, "p3 kaydı 60.0. saniyede bitiyor .10.5 saniye eksik.. Poomsae'nin son hareketi 70.0. saniyede", 1),
        ({"p3": 60.0, "p4": 70.2}, "p3 kaydı 60.0. .*eksik.; p4 kaydı 70.2. saniyede bitiyor .0.3 saniye eksik.", 1),
        # When one of these two stopped, two that went on tell where the end was.
        ({"p1": 60.0}, "p1 kaydı 60.0. saniyede bitiyor .10.5 saniye eksik.", 2),
        ({"p1": 60.0, "p3": 62.0}, "p1 kaydı 60.0.*p3 kaydı 62.0", 2),
        ({"p4": 33.0}, "p4 kaydı 33.0. saniyede bitiyor. Tahta en son 30.0. saniyede görüldü", 0),
        # Only one phone went on, so where the end was stays unknown.
        ({"p1": 60.0, "p2": 60.4, "p3": 60.8}, "p1 kaydı 60.0.*p2 kaydı 60.4.*p3 kaydı 60.8.*öbür telefonlar 35.2 saniye daha", 1),
    ],
)
def test_a_phone_that_stopped_early_is_named_and_not_the_athlete_blamed(tmp_path, monkeypatch, stops, told, searches) -> None:
    asked, clips = _command(tmp_path, monkeypatch, stops={name: _own(name, seconds) for name, seconds in stops.items()})
    with pytest.raises(SystemExit, match=f"Neden: {told}(.|\n)*Sporcunun duruşunda sorun yok; bu telefonun videosu erken") as refused:
        align_cameras.main()
    _require_turkish(str(refused.value))
    assert "kıpırdamadan" not in str(refused.value).split("Ne yapmalı")[1]
    assert len(asked) == 1 + searches and not clips, "nothing is cut, and nothing more is read than was needed"


def test_a_shorter_rest_at_the_end_is_only_a_warning(tmp_path, monkeypatch, capsys) -> None:
    """The last movement ends at 70.0; p4 stops at 70.8, before the 71.0 that would be cut."""
    _, clips = _command(tmp_path, monkeypatch, stops={"p4": _own("p4", 70.8)})
    align_cameras.main()
    assert clips[0][2] == (41.0, pytest.approx(70.8, abs=0.06))
    assert "UYARI: Baştaki ya da sondaki duruş bütün telefonlarda tam değil (p4 0.2 sn eksik)" in capsys.readouterr().out


def test_given_seconds_that_a_phone_does_not_have_are_refused_before_the_boards(tmp_path, monkeypatch) -> None:
    asked, _ = _command(tmp_path, monkeypatch, stops={"p2": _own("p2", 70.0)})
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--performance", "50", "80"])
    with pytest.raises(SystemExit, match="p2 3.3-70.0. saniyeleri içeriyor .10.0 saniye eksik.(.|\n)*Bütün telefonlarda bulunan saniyeleri"):
        align_cameras.main()
    assert not asked


def test_the_same_video_twice_is_refused_before_anything_is_read(tmp_path, monkeypatch) -> None:
    asked, _ = _command(tmp_path, monkeypatch)
    folder = tmp_path / "Taegeuk çekimi 1"
    (folder / "p1 - Kopya.mp4").write_bytes((folder / "p1.MP4").read_bytes())
    monkeypatch.setattr(align_cameras, "read_recording", lambda path: pytest.fail("read"))
    with pytest.raises(SystemExit, match="Aynı video klasörde iki kez var: p1 - Kopya.mp4, p1.MP4(.|\n)*Kopyayı klasörden çıkarın"):
        align_cameras.main()
    assert not asked


def test_a_recording_split_into_two_files_is_refused_at_once(tmp_path, monkeypatch) -> None:
    asked, _ = _command(tmp_path, monkeypatch)

    def split(path: Path) -> dict[str, np.ndarray]:
        first = _recording(path.with_stem("p2"))
        return first | {"first_view": first["last_view"] // 2 * 2} if path.stem == "p3" else _recording(path)

    monkeypatch.setattr(align_cameras, "read_recording", split)
    with pytest.raises(SystemExit, match="p3.MP4, p2.MP4 videosunun bittiği yerden devam ediyor(.|\n)*bölünmüş kaydı birleştirmez"):
        align_cameras.main()
    assert not asked


def test_seconds_given_by_the_user_are_taken_as_they_are(tmp_path, monkeypatch) -> None:
    asked, clips = _command(tmp_path, monkeypatch, found=False)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--performance", "50", "80"])
    align_cameras.main()
    assert clips[0][2] == (50.0, 80.0)
    assert [windows for _, windows in asked[1:]] == [[(65.0, 80.0)]], "the given seconds are checked too"


def test_folders_that_cannot_be_used_are_named(tmp_path, monkeypatch) -> None:
    (tmp_path / "ön.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match="at least two phones"):
        align_cameras.session_of_folder(tmp_path)
    (tmp_path / "ün.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match="names differ"):
        align_cameras.session_of_folder(tmp_path)
    for folder, told in ((tmp_path, "aynı oluyor: ön.mp4, ün.mp4"), (tmp_path / "yok", "yok klasöründe 0 video var")):
        monkeypatch.setattr(sys, "argv", ["align", "--videos", str(folder), "--square-size-m", "0.08", "--output-root", str(tmp_path)])
        with pytest.raises(SystemExit, match=told) as refused:
            align_cameras.main()
        _require_turkish(str(refused.value))

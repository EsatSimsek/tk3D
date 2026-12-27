from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import align_cameras
from scripts.find_start_offsets import save_poses
from src.camera_calibration import MultiviewCalibration, load_calibration_bundle
from src.video_io import load_session
from tests.test_start_time_offsets import PHONES, _camera, _errors_ms, _track

UP = np.eye(4)


def _command(tmp_path: Path, monkeypatch, raises: tuple[float, ...] = (15.0,), swap: bool = False, error: str = "") -> list:
    """The command with stored athlete readings and a finished board calibration of the simulated phones."""
    folder = tmp_path / "Taegeuk çekimi 1"
    folder.mkdir()
    for name in PHONES:
        (folder / f"{name}.MP4").write_bytes(b"")
    (folder / "notlar.txt").write_text("video değil", encoding="utf-8")
    save_poses(tmp_path / "poses.npz", [{name: _track(name, raises=raises) for name in PHONES}])
    asked = []

    def calibrate(session, config, find_floor):
        asked.append((session, config, find_floor))
        if error:
            raise ValueError(error)
        cameras = {name: _camera(name) for name in PHONES}
        if swap:  # a phone was moved after the boards were shown
            cameras["p2"].rotation_vector, cameras["p2"].translation_vector = (
                cameras["p4"].rotation_vector, cameras["p4"].translation_vector,
            )
        floor = {"boards": 3, "height_difference_mm": 1.0}
        return MultiviewCalibration(list(cameras.values()), {"multiview_rms_px": 0.4, "floor": floor}, UP)

    monkeypatch.setattr(align_cameras, "calibrate_session", calibrate)
    monkeypatch.setattr(align_cameras, "video_fps", lambda path: 30.0)
    monkeypatch.setattr(sys, "argv", [
        "align", "--videos", str(folder), "--square-size-m", "0.08", "--poses", str(tmp_path / "poses.npz"),
        "--output-root", str(tmp_path / "out"), "--run-id", "r1",
    ])  # fmt: skip
    return asked


def _root(tmp_path: Path) -> Path:
    return tmp_path / "out" / "Taegeuk_ekimi_1" / "runs" / "r1"


def test_a_folder_of_videos_becomes_a_session_nobody_had_to_edit(tmp_path, monkeypatch, capsys) -> None:
    asked = _command(tmp_path, monkeypatch)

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
    shown = capsys.readouterr().out
    assert "HİZALAMA TAMAM" in shown
    assert "p1: yerden yüksekliği 1.30 m" in shown


@pytest.mark.parametrize(
    ("changes", "advice"),
    [
        ({"raises": ()}, "elini hızla başının üstüne"),
        ({"error": "p2: need at least 12 checkerboard detections, got 3"}, "Tahtayı her telefona yakından"),
        ({"swap": True}, "bir telefon oynamış"),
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


def test_folders_that_cannot_be_used_are_named(tmp_path) -> None:
    (tmp_path / "ön.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match="at least two phones"):
        align_cameras.session_of_folder(tmp_path)
    (tmp_path / "ün.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match="names differ"):
        align_cameras.session_of_folder(tmp_path)

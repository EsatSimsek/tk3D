from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import find_start_offsets
from src import stored_readings
from src.data_structures import CameraView, PersonPose2D, Session
from src.stored_readings import StoredReadings, source_files

SOURCES = source_files("src.frame_times")
ARRAYS = {"corners": np.float32([[1.1, 2.2]]), "seconds": np.array([0.1 + 0.2]), "none": np.zeros((0, 2))}


class _Store:
    def __init__(self, tmp_path: Path) -> None:
        self.directory = tmp_path / "stored"
        self.video = tmp_path / "p1.mp4"
        self.video.write_bytes(b"first content")
        self.reads = 0

    def get(self, settings=None, reuse: bool = True, during=lambda: None) -> dict[str, np.ndarray]:
        """As a new attempt does it: nothing is remembered but the files."""

        def read():
            self.reads += 1
            during()
            return ARRAYS

        return StoredReadings(self.directory, reuse).get("boards", self.video, settings or {"interval": 0.5}, SOURCES, read)

    @property
    def files(self) -> list[Path]:
        return list(self.directory.glob("*"))


@pytest.fixture
def store(tmp_path) -> _Store:
    return _Store(tmp_path)


def test_a_second_attempt_gets_the_same_numbers_without_reading(store) -> None:
    store.get()
    again = store.get()
    assert store.reads == 1
    assert list(again) == list(ARRAYS)
    for name, values in ARRAYS.items():
        assert again[name].dtype == values.dtype
        np.testing.assert_array_equal(again[name], values)
    store.get(reuse=False)
    assert store.reads == 2


def test_anything_the_reading_depends_on_makes_it_read_again(store, monkeypatch) -> None:
    store.get()
    store.get(settings={"interval": 0.25})
    assert store.reads == 2
    store.video.write_bytes(b"other content")
    store.get()
    assert store.reads == 3
    monkeypatch.setattr(stored_readings, "_digests", lambda sources: {"src/frame_times.py": "edited"})
    store.get()
    assert store.reads == 4
    monkeypatch.setattr(stored_readings, "_packages", lambda: "another OpenCV")
    store.get()
    assert store.reads == 5
    store.get()
    assert store.reads == 5


@pytest.mark.parametrize(
    "damage",
    [
        lambda content: b"",
        lambda content: content[: len(content) // 2],
        lambda content: content[:-1],
        lambda content: content[:200] + bytes([content[200] ^ 1]) + content[201:],
        lambda content: bytes([content[0] ^ 1]) + content[1:],
    ],
)
def test_a_damaged_or_half_written_file_is_never_used(store, damage) -> None:
    store.get()
    [file] = store.files
    good = file.read_bytes()
    file.write_bytes(damage(good))
    np.testing.assert_array_equal(store.get()["corners"], ARRAYS["corners"])
    assert store.reads == 2
    store.get()
    assert store.reads == 2, "the new reading took its place"


def test_a_reading_of_another_key_is_not_used_under_a_wrong_name(store) -> None:
    store.get()
    [first] = store.files
    store.get(settings={"interval": 0.25})
    [second] = set(store.files) - {first}
    second.write_bytes(first.read_bytes())
    store.get(settings={"interval": 0.25})
    assert store.reads == 3


def test_a_stopped_reading_leaves_nothing(store, monkeypatch) -> None:
    def stop():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store.get(during=stop)
    assert not store.files

    monkeypatch.setattr(stored_readings.os, "fsync", lambda _: stop())
    with pytest.raises(KeyboardInterrupt):
        store.get()
    assert not store.files


def test_a_video_changed_while_it_was_read_is_not_stored(store) -> None:
    store.get(during=lambda: store.video.write_bytes(b"still being copied"))
    assert not store.files


def test_a_full_disk_does_not_stop_the_work(store, monkeypatch, capsys) -> None:
    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(stored_readings.tempfile, "mkstemp", full)
    assert store.get() is ARRAYS
    assert "saklanamadı" in capsys.readouterr().out


def _names(*modules: str) -> set[str]:
    return {path.relative_to(stored_readings.ROOT).as_posix() for path in source_files(*modules)}


def test_a_reading_depends_on_the_code_that_makes_it_and_on_nothing_else() -> None:
    """A file more or less here is a decision: must every recording be read again when it changes?"""
    assert _names(*find_start_offsets.POSE_READERS) == {
        "src/pose_reading.py", "src/reframed_pose2d.py", "src/pose2d_estimator.py", "src/person_tracking.py", "src/pose_temporal.py",
        "src/vitpose_plus_runtime.py", "src/data_structures.py", "src/frame_times.py",
    }  # fmt: skip
    assert _names("src.board_reading") == {"src/board_reading.py", "src/frame_times.py"}
    assert _names("src.frame_times") == {"src/frame_times.py"}
    with pytest.raises(ValueError, match="src.missing"):
        source_files("src.missing")


def test_a_new_import_is_part_of_the_key_without_being_listed(tmp_path, monkeypatch) -> None:
    package = tmp_path / "src"
    package.mkdir()
    (package / "progress.py").write_text("from .helper import smooth\nclass ProgressBar: ...\n", encoding="utf-8")
    (package / "helper.py").write_text("def smooth(): ...\n", encoding="utf-8")
    monkeypatch.setattr(stored_readings, "ROOT", tmp_path)
    for line, expected in (
        ("from .progress import ProgressBar", {"src/reading.py"}),
        ("from .progress import ProgressBar, smooth", {"src/reading.py", "src/progress.py", "src/helper.py"}),
        ("from . import progress", {"src/reading.py", "src/progress.py", "src/helper.py"}),
        ("import src.progress", {"src/reading.py", "src/progress.py", "src/helper.py"}),
        ("def late():\n    from src.helper import smooth", {"src/reading.py", "src/helper.py"}),
    ):
        (package / "reading.py").write_text(line + "\n", encoding="utf-8")
        assert _names("src.reading") == expected, line


def test_names_left_out_of_the_key_exist_and_are_used() -> None:
    text = {path: path.read_text(encoding="utf-8") for path in source_files(*find_start_offsets.POSE_READERS, "src.board_reading")}
    for module, names in stored_readings.WITHOUT_EFFECT.items():
        defined = (stored_readings.ROOT / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8")
        for name in names:
            assert re.search(rf"^(class|def) {name}\b", defined, re.MULTILINE), name
            assert any(re.search(rf"\b{name}\b", source) for source in text.values()), name


def test_code_loaded_while_running_is_in_the_key_as_well(tmp_path) -> None:
    """Such code cannot be found by reading imports. There is one such file: the source of the ViTPose model."""
    loading = {path.name for path in source_files(*find_start_offsets.POSE_READERS, "src.board_reading")
               if re.search(r"\bexec\(|import_module\(|__import__\(|spec_from_file", path.read_text(encoding="utf-8"))}  # fmt: skip
    assert loading == {"vitpose_plus_runtime.py"}
    config = tmp_path / "model.yaml"
    config.write_text("pose2d: {config_path: none.py, checkpoint_path: none.pth}\n", encoding="utf-8")
    assert "vit_moe.py" in find_start_offsets.model_settings(config)["files"]


def test_only_the_replaced_video_is_read_again(tmp_path, monkeypatch) -> None:
    def write(name: str, brightness: int) -> CameraView:
        path = tmp_path / f"{name}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        for _ in range(20):
            writer.write(np.full((48, 64, 3), brightness, np.uint8))
        writer.release()
        return CameraView(camera_id=name, video_path=path)

    asked: list[str] = []

    class Reader:
        def predict(self, frame, camera_id, frame_idx):
            asked.append(camera_id)
            points = np.full((133, 2), float(frame.mean()))
            return PersonPose2D(camera_id, frame_idx, points, np.ones(133), np.ones(133, dtype=bool))

    built = []
    monkeypatch.setattr("src.reframed_pose2d.estimator_from_config", lambda config, fps: built.append(fps) or Reader())
    config = tmp_path / "model.yaml"
    config.write_text("pose2d: {config_path: none.py, checkpoint_path: none.pth}\n", encoding="utf-8")
    session = Session("s", "t", None, [write("p1", 50), write("p2", 90)])

    def read(model_config=config):
        asked.clear()
        checked = []
        stored = StoredReadings(tmp_path / "stored")
        [tracks] = find_start_offsets.read_poses(
            session, [(0.0, 2.0)], 10.0, model_config, stored=stored, check=lambda name, track: checked.append(name)
        )
        assert checked == ["p1", "p2"], "a stored reading is checked as well"
        return tracks

    first = read()
    assert asked == ["p1"] * 20 + ["p2"] * 20
    second = read()
    assert not asked and len(built) == 1, "the model is not even loaded"
    np.testing.assert_array_equal(first["p2"].keypoints_xy, second["p2"].keypoints_xy)
    write("p2", 200)
    third = read()
    assert set(asked) == {"p2"}
    assert third["p2"].keypoints_xy.mean() > second["p2"].keypoints_xy.mean() + 50
    config.write_text("pose2d: {config_path: none.py, checkpoint_path: none.pth, flip_test: false}\n", encoding="utf-8")
    read()
    assert set(asked) == {"p1", "p2"}

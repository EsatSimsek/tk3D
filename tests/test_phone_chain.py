"""Phone videos all the way: alignment, board, floor, cutting and the 3D step, on small rendered videos.

Everything runs as it does for a real recording. Only the neural network is replaced: the reader below takes
the frame number painted into the image, so a wrong image also gives a wrong pose.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import align_cameras
from src import camera_calibration, multiview_application
from src.artifact_io import load_json_object
from src.camera_calibration import checkerboard_object_points, load_calibration_bundle
from src.data_structures import PersonPose2D
from src.video_io import load_session

FPS = 15.0
SIZE = (640, 360)
FOCAL = 480.0
SQUARE_M = 0.08
BITS = 11
# Two phones in front of the athlete: angle, and when the second one starts on the clock of the first.
PHONES = {"sag": (45.0, 0.0), "sol": (-45.0, 1.37)}
# Two more for the tests with three and four phones; each sees the boards shown to the phone beside it.
BESIDE = {"arka": ("sag", 53.0, 0.73), "yan": ("sol", -37.0, 0.4)}
PLACES = PHONES | {name: place for name, (_, *place) in BESIDE.items()}
DISTANCE_M, HEIGHT_M = 3.2, 1.3
BOARD = checkerboard_object_points((9, 6), SQUARE_M)

# What happens when, in seconds of the first phone.
RAISES = (2.5, 41.5, 43.6, 46.4, 48.1)
VIEW_SEC = 8.0 / FPS  # the command reads the board every eighth frame at this rate; it rests around each reading
CLOSE_FROM, CLOSE_VIEWS = 8 * VIEW_SEC, 14
SHARED_FROM, SHARED_VIEWS = CLOSE_FROM + 2 * CLOSE_VIEWS * VIEW_SEC, 10
FLOOR_FROM = 26.0
FLOOR_PLACES = ((0.0, -0.2, 10.0), (0.6, -0.5, 50.0), (-0.6, -0.4, -25.0))
STEPPING = ((4.0, 25.0), (41.0, 49.0))  # the athlete also moves the left leg and hand; in between they stand still
END = 53.5
SHORT = 24  # images of the clips that go through the 3D step


def _camera(name: str, turned_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """World (z up, athlete at the origin) to camera."""
    angle = np.radians(PLACES[name][0])
    centre = np.array([DISTANCE_M * np.sin(angle), DISTANCE_M * np.cos(angle), HEIGHT_M])
    forward = np.array([0.0, 0.0, 0.7]) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation = cv2.Rodrigues(np.radians([turned_deg, 0.0, 0.0]))[0] @ np.stack([right, np.cross(forward, right), forward])
    return rotation, -rotation @ centre


def _project(rotation: np.ndarray, translation: np.ndarray, points: np.ndarray) -> np.ndarray:
    seen = points @ rotation.T + translation
    return seen[:, :2] / seen[:, 2:] * FOCAL + np.array(SIZE) / 2.0


def _board_pose(name: str, seconds: float) -> tuple[np.ndarray, np.ndarray] | None:
    """The board in the axes of this phone, or None when it is not in its view."""
    view = int(np.floor((seconds - CLOSE_FROM) / VIEW_SEC + 0.5))
    rng = np.random.default_rng(1000 + view)
    centre = np.array([4.0, 2.5, 0.0]) * SQUARE_M
    if 0 <= view < 2 * CLOSE_VIEWS:  # close to one phone, tilted another way every time
        shown_to = list(PHONES)[view // CLOSE_VIEWS]
        if name in BESIDE and BESIDE[name][0] == shown_to:
            (turned, place), (theirs, their_place), (ours, our_place) = _board_pose(shown_to, seconds), _camera(shown_to), _camera(name)
            return ours @ theirs.T @ turned, ours @ theirs.T @ (place - their_place) + our_place
        if shown_to != name:
            return None
        tilt = cv2.Rodrigues(np.radians(rng.uniform(-32.0, 32.0, 3)))[0]
        place = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.05, 0.05), rng.uniform(0.95, 1.25)])
        return tilt, place - tilt @ centre
    rotation, translation = _camera(name)
    if 0 <= view - 2 * CLOSE_VIEWS < SHARED_VIEWS:  # between the two phones, facing both
        # Its axes in the world when held upright: right, down and away for whoever looks at it.
        upright = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
        turn = cv2.Rodrigues(np.radians([rng.uniform(-15.0, 15.0), rng.uniform(-12.0, 12.0), rng.uniform(-10.0, 10.0)]))[0]
        board = upright @ turn
        place = np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.4), rng.uniform(0.8, 1.3)])
    else:
        spot, within = divmod(seconds - FLOOR_FROM, 4.0)
        if not (0 <= spot < len(FLOOR_PLACES) and within < 3.2):
            return None
        x, y, turned = FLOOR_PLACES[int(spot)]
        board = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(turned)]))[0] @ np.diag([1.0, -1.0, -1.0])
        place = np.array([x, y, 0.0])
    return rotation @ board, rotation @ (place - board @ centre) + translation


def _board_texture(cell: int = 24) -> np.ndarray:
    texture = np.full((9 * cell, 12 * cell), 235, np.uint8)
    for row in range(7):
        for column in range(10):
            if (row + column) % 2 == 0:
                texture[(row + 1) * cell : (row + 2) * cell, (column + 1) * cell : (column + 2) * cell] = 25
    return texture


def _write_video(path: Path, name: str, until: float = END) -> None:
    texture = _board_texture()
    outline = np.array([[-2.0, -2.0, 0.0], [10.0, -2.0, 0.0], [10.0, 7.0, 0.0], [-2.0, 7.0, 0.0]]) * SQUARE_M
    source = np.float32([[0, 0], [288, 0], [288, 216], [0, 216]]) - 0.5
    noise = np.random.default_rng(3).integers(-4, 5, (SIZE[1], SIZE[0]), dtype=np.int16)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    start = PLACES[name][1]
    for index in range(int((until - start) * FPS)):
        seconds = index / FPS + start
        image = np.full((SIZE[1], SIZE[0]), 115, np.uint8)
        pose = _board_pose(name, seconds)
        if pose is not None:
            corners = np.float32(_project(*pose, outline))
            twice = cv2.getPerspectiveTransform(source, corners * 2.0 + 0.5)
            large = cv2.warpPerspective(
                texture, twice, (2 * SIZE[0], 2 * SIZE[1]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=115
            )
            image = cv2.resize(large, SIZE, interpolation=cv2.INTER_AREA)
        image = np.clip(np.roll(noise, 7 * index, axis=1) + image, 0, 255).astype(np.uint8)
        for bit in range(BITS):
            image[:10, 12 * bit : 12 * bit + 12] = 255 * (index >> bit & 1)
        writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    writer.release()


def _painted_number(image: np.ndarray) -> int:
    return sum(1 << bit for bit in range(BITS) if image[2:8, 12 * bit + 3 : 12 * bit + 9].mean() > 127)


def _body(seconds: float) -> np.ndarray:
    """133 points of an athlete who faces +y; the right hand goes above the head at every raise."""
    side = {"left": -1.0, "right": 1.0}
    lift = {"right": sum(np.exp(-(((seconds - at) / 0.28) ** 4)) for at in RAISES), "left": 0.0}
    points = np.zeros((133, 3))
    points[0:5] = [[0, 0.1, 1.62], [-0.03, 0.08, 1.65], [0.03, 0.08, 1.65], [-0.07, 0, 1.62], [0.07, 0, 1.62]]
    for offset, (name, sign) in enumerate(side.items()):
        up = lift[name]
        points[5 + offset] = [0.18 * sign, 0.0, 1.42]
        points[7 + offset] = [(0.24 + 0.05 * up) * sign, 0.05 * up, 1.15 + 0.5 * up]
        points[9 + offset] = [0.26 * sign, 0.02 + 0.25 * up * (1.0 - up), 0.9 + 1.05 * up]
        points[11 + offset] = [0.12 * sign, 0.0, 0.92]
        points[13 + offset] = [0.13 * sign, 0.02, 0.5]
        points[15 + offset] = [0.14 * sign, 0.0, 0.09]
        points[17 + 3 * offset : 20 + 3 * offset] = [[0.13 * sign, 0.18, 0.02], [0.2 * sign, 0.15, 0.02], [0.14 * sign, -0.05, 0.02]]
        fingers = np.arange(21)
        hand = 91 + 21 * offset
        points[hand : hand + 21] = points[9 + offset] + np.c_[0.002 * (fingers % 5), 0.004 * (fingers // 4), 0.004 * fingers]
    turn = np.linspace(-1.2, 1.2, 68)
    points[23:91] = np.c_[0.07 * np.sin(turn), 0.02 + 0.08 * np.cos(turn), 1.6 + 0.05 * np.cos(3.0 * turn)]
    begun = next((seconds - start for start, end in STEPPING if start < seconds < end), 0.0)
    step = 0.18 * (1.0 - np.cos(5.0 * begun)) * min(begun, 1.0)
    for joints, share in (((13, 7), 0.6), ((15, 17, 18, 19), 1.0), ((9, *range(91, 112)), 0.8)):
        points[list(joints)] += [-0.3 * share * step, 0.4 * share * step, share * step]
    points[:, 0] += 0.02 * np.sin(0.7 * seconds)
    return points


class PaintedNumberReader:
    """Stands in for the network: the athlete as this phone sees them in the image it is given."""

    turned_after: tuple[str, float, float] | None = None  # phone, second, degrees

    def predict(self, frame: np.ndarray, camera_id: str, frame_idx: int) -> PersonPose2D:
        number = _painted_number(frame)
        seconds = number / FPS + PLACES[camera_id][1]
        turned = 0.0
        if self.turned_after and self.turned_after[0] == camera_id and seconds > self.turned_after[1]:
            turned = self.turned_after[2]
        noise = np.random.default_rng([number, list(PLACES).index(camera_id)]).normal(0.0, 0.3, (133, 2))
        points = _project(*_camera(camera_id, turned), _body(seconds)) + noise
        return PersonPose2D(camera_id, frame_idx, points, np.full(133, 0.9), np.ones(133, dtype=bool))

    def predict_many(self, frames, camera_ids, frame_indices):
        return [self.predict(*item) for item in zip(frames, camera_ids, frame_indices, strict=True)]


@pytest.fixture(scope="module")
def phone_videos(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("cekim") / "deneme"
    folder.mkdir()
    for name in PHONES:
        _write_video(folder / f"{name}.avi", name)
    return folder


def _align(monkeypatch, folder: Path, output: Path, run_id: str = "r1") -> Path:
    monkeypatch.setattr("src.reframed_pose2d.estimator_from_config", lambda config, fps: PaintedNumberReader())
    monkeypatch.setattr(sys, "argv", [
        "align", "--videos", str(folder), "--square-size-m", str(SQUARE_M), "--window", "0", "30",
        "--output-root", str(output), "--run-id", run_id,
    ])  # fmt: skip
    align_cameras.main()
    return output / "deneme" / "runs" / run_id


@pytest.fixture(scope="module")
def aligned(phone_videos, tmp_path_factory) -> SimpleNamespace:
    output = tmp_path_factory.mktemp("sonuc")
    with pytest.MonkeyPatch.context() as monkeypatch:
        root = _align(monkeypatch, phone_videos, output)
    return SimpleNamespace(root=root, output=output, report=load_json_object(root / "json" / "alignment_report.json"))


def test_two_phone_videos_are_aligned_calibrated_and_cut_from_the_images_alone(aligned) -> None:
    session = load_session(aligned.root / "session_synced.yaml")
    offsets = {camera.camera_id: camera.time_offset_sec for camera in session.cameras}
    assert offsets == pytest.approx({name: start for name, (_, start) in PHONES.items()}, abs=0.008)

    bundle = load_calibration_bundle(aligned.root / "calibration" / "cameras.json")
    to_floor = np.asarray(bundle.metadata["source_to_analysis"])
    centres = {}
    for name, camera in bundle.calibrations.items():
        assert camera.intrinsic_matrix[0, 0] == pytest.approx(FOCAL, rel=0.02)
        centre = -cv2.Rodrigues(camera.rotation_vector)[0].T @ camera.translation_vector
        centres[name] = (to_floor @ np.r_[centre, 1.0])[:3]
        assert centres[name][2] == pytest.approx(HEIGHT_M, abs=0.03)
    assert np.linalg.norm(centres["sag"] - centres["sol"]) == pytest.approx(DISTANCE_M * np.sqrt(2.0), abs=0.04)

    # The clips begin in the ready stance after the last board and show both phones at one instant.
    assert FLOOR_FROM + 11.0 < aligned.report["clips"]["start_sec"] < RAISES[1] - 0.5
    assert RAISES[-1] + 0.5 < aligned.report["clips"]["end_sec"] < END
    clips = load_session(aligned.root / "source" / "session.yaml")
    captures = {camera.camera_id: cv2.VideoCapture(str(camera.video_path)) for camera in clips.cameras}
    for index in range(aligned.report["clips"]["frame_count"]):
        wanted = clips.clips_start_sec + index / clips.fps
        for name, capture in captures.items():
            taken = _painted_number(capture.read()[1]) / FPS + PHONES[name][1]
            assert abs(taken - wanted) < 0.5 / FPS + 0.01


def test_a_phone_that_turns_after_the_boards_stops_the_command_and_leaves_no_result(phone_videos, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(PaintedNumberReader, "turned_after", ("sol", 38.0, 3.0))
    with pytest.raises(SystemExit, match="Şüpheli telefon: (.|\n)*tahta gösterildikten sonra oynamış"):
        _align(monkeypatch, phone_videos, tmp_path)
    root = tmp_path / "deneme" / "runs" / "r1"
    assert load_json_object(root / "run_state.json")["status"] == "failed"
    assert not (root / "session_synced.yaml").exists()
    assert not (root / "calibration" / "cameras.json").exists()
    assert not (root / "source").exists()


def _numbers(value, name: tuple = ()) -> dict:
    """Every single value of nested dictionaries and lists under its path."""
    if isinstance(value, (dict, list)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        return {path: leaf for key, item in items for path, leaf in _numbers(item, (*name, key)).items()}
    return {name: value}


def _require_same(found, expected) -> None:
    found, expected = _numbers(found), _numbers(expected)
    assert set(found) == set(expected)
    for name, value in found.items():  # with the same boards the solver itself changes by up to 2e-7
        close = pytest.approx(expected[name], rel=1e-6, abs=1e-5) if isinstance(value, float) else expected[name]
        assert value == close, name


def test_a_second_attempt_reads_nothing_again_and_gives_the_same_result(aligned, phone_videos, monkeypatch) -> None:
    def unexpected(*_args, **_kwargs):
        raise AssertionError("read again")

    monkeypatch.setattr(PaintedNumberReader, "predict", unexpected)
    monkeypatch.setattr(camera_calibration, "detect_checkerboard", unexpected)
    monkeypatch.setattr(camera_calibration, "detect_floor_board", unexpected)
    second = _align(monkeypatch, phone_videos, aligned.output, run_id="r2")

    report = load_json_object(second / "json" / "alignment_report.json")
    # Two phones: image times, first board, start, boards, floor, later check; and the still search in both.
    assert [entry["reused"] for entry in aligned.report["readings"]] == [False] * 14
    assert [entry["reused"] for entry in report["readings"]] == [True] * 14
    _require_same({**report, "readings": 0, "step_seconds": 0}, {**aligned.report, "readings": 0, "step_seconds": 0})
    files = ["session_synced.yaml", "source/session.yaml", *(f"source/{name}.avi" for name in PHONES)]
    for file in files:
        assert (second / file).read_bytes() == (aligned.root / file).read_bytes(), file
    first_cameras, second_cameras = (load_json_object(root / "calibration" / "cameras.json") for root in (aligned.root, second))
    _require_same(second_cameras["cameras"], first_cameras["cameras"])


def _reconstruct(monkeypatch, aligned, output: Path, **options) -> multiview_application.MultiviewRunResult:
    monkeypatch.setattr(multiview_application, "ViTPose2DEstimator", lambda config: PaintedNumberReader())
    # The weights are not read here and need not be on this computer.
    monkeypatch.setattr(multiview_application, "model_provenance", lambda name, artifact, config: {"logical_name": name})
    return multiview_application.run_multiview_pose(multiview_application.MultiviewRunOptions(**{
        "session": aligned.root / "source" / "session.yaml", "calibration": aligned.root / "calibration" / "cameras.json",
        "output_root": output, "run_id": "u1", "max_frames": SHORT, **options,
    }))  # fmt: skip


def _no_text_nan(root: Path) -> None:
    for path in root.rglob("*.json"):
        load_json_object(path)  # refuses NaN and Infinity
    for path in (root / "csv").glob("*.csv"):
        fields = {field.strip().lower() for line in path.read_text(encoding="utf-8").splitlines() for field in line.split(",")}
        assert not fields & {"nan", "inf", "-inf"}, path.name


def test_the_clips_become_a_3d_pose_that_passes_the_quality_gate(aligned, tmp_path, monkeypatch) -> None:
    result = _reconstruct(monkeypatch, aligned, tmp_path)

    assert result.quality_passed
    pose = load_json_object(result.main_3d_path)
    points = np.array(pose["keypoints_3d_world"], dtype=float)
    assert points.shape == (SHORT, 133, 3)
    assert np.isfinite(points).all(axis=2).mean() > 0.98
    times = np.array(pose["timestamps_sec"])
    assert times == pytest.approx(np.arange(SHORT) / FPS, abs=1e-3)
    # Metres, z up from the floor: the same athlete as in the videos, whatever the direction of x and y.
    true = np.stack([_body(aligned.report["clips"]["start_sec"] + seconds) for seconds in times])
    assert np.nanmedian(np.abs(points[..., 2] - true[..., 2])) < 0.03
    for first, second in ((5, 11), (11, 13), (13, 15), (5, 6)):
        lengths = [np.linalg.norm(body[:, first] - body[:, second], axis=1) for body in (points, true)]
        assert np.nanmedian(lengths[0]) == pytest.approx(np.median(lengths[1]), abs=0.02)
    _no_text_nan(result.run_root)
    assert load_json_object(tmp_path / "deneme" / "latest_run.json")["run_id"] == "u1"


def test_reading_few_images_keeps_the_length_of_the_recording(aligned, tmp_path, monkeypatch) -> None:
    result = _reconstruct(monkeypatch, aligned, tmp_path, max_frames=None, stride=6)
    pose = load_json_object(result.main_3d_path)
    assert pose["output_frame_count"] == aligned.report["clips"]["frame_count"]
    capture = cv2.VideoCapture(str(result.run_root / "videos" / "sag_vitpose_2d_overlay.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == pose["output_frame_count"]


def test_a_calibration_of_other_places_fails_the_gate_and_is_not_the_latest_run(aligned, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(PaintedNumberReader, "turned_after", ("sol", 0.0, 1.5))
    with pytest.raises(multiview_application.MultiviewQualityError, match="Kalibrasyon kayda uymuyor: sag ile sol"):
        _reconstruct(monkeypatch, aligned, tmp_path)
    root = tmp_path / "deneme" / "runs" / "u1"
    assert load_json_object(root / "run_state.json")["status"] == "failed"
    assert load_json_object(root / "json" / "run_quality_report.json")["status"] == "failed"
    _no_text_nan(root)
    assert not (tmp_path / "deneme" / "latest_run.json").exists()

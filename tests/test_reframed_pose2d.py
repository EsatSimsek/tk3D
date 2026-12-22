"""Re-reading a video in other framings: the way back to the image, and what the summary counts."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.data_structures import COCO_WHOLEBODY_KEYPOINTS, PersonPose2D
from src.reframed_pose2d import FRAMINGS, ReframedModel, SharedTracker, load_reframed, read_reframed, run_videos
from src.rule_stability import summarize_allowances

DOT = (210, 130)
BOX = np.array([100.0, 40.0, 300.0, 240.0])


class DotModel:
    """Finds the bright dot in whatever image it is given."""

    def __init__(self) -> None:
        self.boxes: list[np.ndarray] = []

    def predict_arrays(self, frame: np.ndarray, bbox_xyxy: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        self.boxes.append(bbox_xyxy)
        weight = frame[..., 0].astype(float) * (frame[..., 0] > 60)
        rows, columns = np.indices(weight.shape)
        point = np.array([(columns * weight).sum(), (rows * weight).sum()]) / weight.sum()
        return np.tile(point, (COCO_WHOLEBODY_KEYPOINTS, 1)), np.ones(COCO_WHOLEBODY_KEYPOINTS)


def _image() -> np.ndarray:
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.circle(image, DOT, 5, (255, 255, 255), -1)
    return image


@pytest.mark.parametrize("name", FRAMINGS)
def test_a_reframed_reading_is_given_in_the_original_image(name: str) -> None:
    inner = DotModel()
    model = ReframedModel(inner)
    model.framing = FRAMINGS[name]
    points, _ = model.predict_arrays(_image(), bbox_xyxy=BOX)
    assert points[0] == pytest.approx(DOT, abs=0.3)
    assert not np.allclose(inner.boxes[0], BOX)


def test_without_a_framing_the_model_is_called_unchanged() -> None:
    inner = DotModel()
    ReframedModel(inner).predict_arrays(_image(), bbox_xyxy=BOX)
    assert inner.boxes[0] is BOX


def test_the_athlete_is_searched_once_per_video_frame() -> None:
    calls = []
    shared = SharedTracker(SimpleNamespace(track=lambda frame, camera, index: calls.append((camera, index)) or len(calls)))
    found = [shared.track(None, name, index) for index in (0, 1) for name in ("a#unchanged", "a#wider", "a#left")]
    found.append(shared.track(None, "b#wider", 1))
    assert calls == [("a", 0), ("a", 1), ("b", 1)] and found == [1, 1, 1, 2, 2, 2, 3]


def _estimator() -> SimpleNamespace:
    estimator = SimpleNamespace(_model=DotModel())

    def predict(frame: np.ndarray, camera_id: str, frame_idx: int) -> PersonPose2D:
        points, scores = estimator._model.predict_arrays(frame, bbox_xyxy=BOX)
        return PersonPose2D(camera_id=camera_id, frame_idx=frame_idx, keypoints_xy=points, scores=scores, valid_mask=scores > 0)

    estimator.predict = predict
    return estimator


def _video(path, frames: int):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (400, 300))
    for _ in range(frames):
        writer.write(_image())
    writer.release()
    return path


def test_readings_are_saved_only_when_the_unchanged_one_repeats_the_run(tmp_path) -> None:
    video = _video(tmp_path / "a.avi", 3)
    capture = cv2.VideoCapture(str(video))
    stored = [_estimator().predict(capture.read()[1], "a", frame) for frame in range(3)]
    capture.release()
    read_reframed(_estimator(), {"a": video}, {"a": stored}, tmp_path / "readings")
    loaded = load_reframed(tmp_path / "readings", "turned_left", {"a": stored})
    assert [pose.frame_idx for pose in loaded["a"]] == [0, 1, 2] and loaded["a"][0].camera_id == "a"
    assert loaded["a"][2].keypoints_xy[0] == pytest.approx(DOT, abs=0.5)

    stored[1].keypoints_xy[0, 0] += 1.0
    with pytest.raises(ValueError, match="does not repeat"):
        read_reframed(_estimator(), {"a": video}, {"a": stored}, tmp_path / "other")


def test_a_session_with_camera_offsets_is_refused(tmp_path) -> None:
    session = tmp_path / "session.yaml"
    session.write_text("cameras:\n- {camera_id: a, video_path: videos/a.avi}\nsync: {offsets: {a: 0}}\n", encoding="utf-8")
    assert run_videos(session) == {"a": (tmp_path / "videos/a.avi").resolve()}
    session.write_text(session.read_text(encoding="utf-8").replace("a: 0", "a: 2"), encoding="utf-8")
    with pytest.raises(ValueError, match="offsets"):
        run_videos(session)


def test_the_summary_lists_a_value_that_moved_beyond_its_allowance() -> None:
    def results(first: float | None, second: float) -> dict:
        return {"results": [{"movement_id": "M01", "rule_id": "A", "state": "conforms", "value": first},
                            {"movement_id": "M01", "rule_id": "B", "state": "conforms", "value": second}]}

    official = {"sections": [{"results": [
        {"movement_id": "M01", "rule_id": "A", "uncertainty": 5.0, "unit": "deg"},
        {"movement_id": "M01", "rule_id": "B", "uncertainty": 5.0, "unit": "deg"}]}]}
    summary = summarize_allowances(official, results(10.0, 10.0), {
        "wider": results(12.0, 18.0), "tighter": results(None, 9.0)})
    assert summary["compared"] == 2
    assert [(row["rule_id"], row["largest_move"], row["framing"]) for row in summary["outside"]] == [("B", 8.0, "wider")]

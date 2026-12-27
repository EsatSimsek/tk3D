"""Re-read an analysed video with the athlete placed a little differently in the model's input.

The pose model sees a crop around the athlete. Moving, resizing or turning that crop a
little changes nothing about the athlete, so every change of a keypoint is the model's own
error. Light and sharpness moved the keypoints far less and are left out (AD-081). An error
that is the same in every framing stays invisible here: this is not accuracy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.config_validation import validate_model_config
from src.data_structures import PersonPose2D

ROOT = Path(__file__).resolve().parents[1]
UNCHANGED = "unchanged"
CHECK_FRAMES = 30
CHECK_TOLERANCE_PX = 1e-3


@dataclass(frozen=True, slots=True)
class Framing:
    """The crop's size, and its shift in shares of the athlete's box; the image's turn in degrees."""

    scale: float = 1.0
    right: float = 0.0
    down: float = 0.0
    turn_deg: float = 0.0


FRAMINGS: Mapping[str, Framing] = {
    "wider": Framing(scale=1.15),
    "tighter": Framing(scale=0.92),
    "right": Framing(scale=1.05, right=0.05, down=0.03),
    "left": Framing(scale=1.05, right=-0.05, down=-0.03),
    "turned_left": Framing(scale=1.05, turn_deg=8.0),
    "turned_right": Framing(scale=1.05, turn_deg=-8.0),
}


def reframe(image: np.ndarray, box: np.ndarray, framing: Framing) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """The changed image and box, and the way back to the original image's pixels."""
    size = np.array([box[2] - box[0], box[3] - box[1]], dtype=float)
    centre = np.array([box[0] + box[2], box[1] + box[3]], dtype=float) / 2.0
    moved = centre + size * (framing.right, framing.down)
    changed = np.concatenate([moved - size * framing.scale / 2.0, moved + size * framing.scale / 2.0])
    if not framing.turn_deg:
        return image, changed, lambda points: points
    forth = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), framing.turn_deg, 1.0)
    back = cv2.invertAffineTransform(forth)
    turned = cv2.warpAffine(image, forth, (image.shape[1], image.shape[0]))
    return turned, changed, lambda points: points @ back[:, :2].T + back[:, 2]


class ReframedModel:
    """Stands in for the estimator's model; the estimator around it works as usual."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.framing: Framing | None = None

    def predict_arrays(self, frame: np.ndarray, bbox_xyxy: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.framing is None or bbox_xyxy is None:
            return self.model.predict_arrays(frame, bbox_xyxy=bbox_xyxy)
        image, box, back = reframe(frame, np.asarray(bbox_xyxy, dtype=float), self.framing)
        points, scores = self.model.predict_arrays(image, bbox_xyxy=box)
        return back(np.asarray(points, dtype=float)), scores


class SharedTracker:
    """Finds the athlete once per video frame: every framing starts from the same box."""

    def __init__(self, tracker: Any) -> None:
        self.tracker = tracker
        self.key: tuple[str, int] | None = None
        self.person: Any = None

    def track(self, frame: np.ndarray, camera_id: str, frame_idx: int) -> Any:
        key = (camera_id.split("#", 1)[0], frame_idx)
        if key != self.key:
            self.key, self.person = key, self.tracker.track(frame, *key)
        return self.person


def read_reframed(
    estimator: Any, videos: Mapping[str, Path], raw_by_camera: Mapping[str, list[PersonPose2D]], directory: Path,
    framings: Mapping[str, Framing] = FRAMINGS,
) -> None:
    """Save the raw 2D keypoints of every framing; first check that the unchanged one repeats the run."""
    model = estimator._model = ReframedModel(estimator._model)
    if getattr(estimator, "_person_tracker", None) is not None:
        estimator._person_tracker = SharedTracker(estimator._person_tracker)
    directory.mkdir(parents=True)
    for camera, video in videos.items():
        capture = cv2.VideoCapture(str(video))
        stored = raw_by_camera[camera]
        readings: dict[str, list[PersonPose2D]] = {name: [] for name in framings}
        try:
            for position, expected in enumerate(stored):
                ok, image = capture.read()
                if not ok or expected.frame_idx != position:
                    raise ValueError(f"{video} does not give frame {expected.frame_idx} of the analysed run")
                if position < CHECK_FRAMES:
                    model.framing = None
                    pose = estimator.predict(image, f"{camera}#{UNCHANGED}", position)
                    if not np.allclose(pose.keypoints_xy, expected.keypoints_xy, atol=CHECK_TOLERANCE_PX, rtol=0.0, equal_nan=True):
                        raise ValueError(f"{camera} frame {position}: this video or model does not repeat the analysed run's keypoints")
                for name, framing in framings.items():
                    model.framing = framing
                    # The estimator keeps its person track and filter per camera name.
                    readings[name].append(estimator.predict(image, f"{camera}#{name}", position))
                if position % 50 == 49:
                    print(f"{camera} frame {position + 1}/{len(stored)}", flush=True)
        finally:
            capture.release()
        for name, poses in readings.items():
            np.savez(
                directory / f"{camera}_{name}.npz",
                keypoints_xy=np.stack([pose.keypoints_xy for pose in poses]),
                scores=np.stack([pose.scores for pose in poses]),
                valid_mask=np.stack([pose.valid_mask for pose in poses]),
            )


def load_reframed(directory: Path, name: str, raw_by_camera: Mapping[str, list[PersonPose2D]]) -> dict[str, list[PersonPose2D]]:
    output = {}
    for camera, poses in raw_by_camera.items():
        with np.load(directory / f"{camera}_{name}.npz") as saved:
            points, scores, valid = saved["keypoints_xy"], saved["scores"], saved["valid_mask"]
        if len(points) != len(poses):
            raise ValueError(f"{directory}: {camera} {name} has {len(points)} frames, the run has {len(poses)}")
        output[camera] = [
            PersonPose2D(camera_id=camera, frame_idx=pose.frame_idx, keypoints_xy=points[row], scores=scores[row],
                         valid_mask=valid[row], person_id=pose.person_id)
            for row, pose in enumerate(poses)
        ]
    return output


def run_videos(session_path: Path) -> dict[str, Path]:
    """The videos of the analysed session; a camera with a frame offset is refused."""
    session = yaml.safe_load(session_path.read_text(encoding="utf-8"))
    offsets = (session.get("sync") or {}).get("offsets") or {}
    if any(int(value) for value in offsets.values()):
        raise ValueError("Sessions with camera frame offsets cannot be re-read")
    return {
        str(camera["camera_id"]): (session_path.parent / camera["video_path"]).resolve() for camera in session["cameras"]
    }


def build_estimator(run_root: Path, fps: float) -> Any:
    """The 2D estimator with the analysed run's own settings."""
    return estimator_from_config(run_root / "config" / "model_config.yaml", fps)


def estimator_from_config(model_config_path: Path, fps: float) -> Any:
    """The 2D estimator with the settings of one model configuration file."""
    from src.person_tracking import person_detector_config_from_mapping
    from src.pose2d_estimator import Pose2DConfig, ViTPose2DEstimator

    model = validate_model_config(yaml.safe_load(model_config_path.read_text(encoding="utf-8")))
    settings = model["pose2d"]
    if settings.get("adapter_checkpoint_path"):
        raise ValueError("Model adapters are not supported here")
    return ViTPose2DEstimator(Pose2DConfig(
        model_name=settings["model_name"],
        config_path=ROOT / settings["config_path"],
        checkpoint_path=ROOT / settings["checkpoint_path"],
        device=settings.get("device", "cuda:0"),
        score_threshold=float(settings.get("score_threshold", 0.30)),
        input_size=tuple(int(value) for value in settings.get("input_size", [256, 192])),
        flip_test=bool(settings.get("flip_test", True)),
        temporal_filter_enabled=bool(settings.get("temporal_filter_enabled", True)),
        temporal_stabilize_left_right=bool(settings.get("temporal_stabilize_left_right", True)),
        person_detector=person_detector_config_from_mapping(model.get("person_detector"), frame_rate=fps),
    ))

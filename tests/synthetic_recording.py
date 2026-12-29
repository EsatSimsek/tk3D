"""Everything a scoring run reads, made from synthetic points: 3D file, 2D points, two small videos, profile.

No person and no real camera is in it. The files follow the contracts of a real run, so the one-command
workflow can run on them from end to end without a step being replaced.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.artifact_io import sha256_file
from src.coordinate_system import ANALYSIS_COORDINATE_SYSTEM
from src.run_manifest import RUN_MANIFEST_SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]
SESSION_ID = "synthetic_chain"
FPS = 60.0
CAMERAS = {"cam_a": -4.0, "cam_b": 4.0}  # metres to the side of the athlete
BONES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (16, 20), (0, 5), (0, 6))


def _camera(points: np.ndarray, side: float, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Intrinsics, rotation, translation and the 2D points of a camera that has the whole form in view."""
    width, height = size
    middle = np.nanmean(points[:, :17], axis=(0, 1))
    centre = np.asarray([middle[0] + side, float(np.nanmax(points[..., 1])) + 6.0, 1.5])
    ahead = (middle - centre) / np.linalg.norm(middle - centre)
    right = np.cross(ahead, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(ahead, right), ahead])
    translation = -rotation @ centre
    seen = points.reshape(-1, 3) @ rotation.T + translation
    plane = seen[:, :2] / seen[:, 2:]
    focal = 0.46 * min(width / np.nanmax(np.abs(plane[:, 0])), height / np.nanmax(np.abs(plane[:, 1])))
    intrinsic = np.asarray([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    pixels = plane * focal + [width / 2.0, height / 2.0]
    return intrinsic, rotation, translation, pixels.reshape(*points.shape[:2], 2)


def _write_video(path: Path, pixels: np.ndarray, size: tuple[int, int]) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, size)
    assert writer.isOpened()
    for frame in pixels.astype(int):
        image = np.full((size[1], size[0], 3), 90, dtype=np.uint8)
        for first, second in BONES:
            cv2.line(image, tuple(map(int, frame[first])), tuple(map(int, frame[second])), (230, 230, 230), 2)
        writer.write(image)
    writer.release()


def write_recording(root: Path, points: np.ndarray, foot_length_m: float, *, size: tuple[int, int] = (320, 180)) -> Path:
    """Write the recording below ``root`` and return its workflow profile."""
    run = root / "pose"
    for name in ("json", "csv", "calibration"):
        (run / name).mkdir(parents=True)
    frames, shape = len(points), points.shape[:2]
    cameras, rows = [], ["frame_idx,camera_id,person_id,joint_idx,x,y,score,valid"]
    for camera_id, side in CAMERAS.items():
        intrinsic, rotation, translation, pixels = _camera(points, side, size)
        cameras.append({
            "camera_id": camera_id, "image_size": list(size), "intrinsic_matrix": intrinsic.tolist(), "distortion_coefficients": [0.0] * 5,
            "rotation_vector": cv2.Rodrigues(rotation)[0].ravel().tolist(), "translation_vector": translation.tolist(),
            "projection_matrix": (intrinsic @ np.column_stack([rotation, translation])).tolist(), "reprojection_error_px": None,
        })
        _write_video(root / f"{camera_id}.avi", pixels, size)
        rows += [f"{frame},{camera_id},1,{joint},{x:.2f},{y:.2f},0.9,True"
                 for frame, joints in enumerate(pixels) for joint, (x, y) in enumerate(joints)]
    (run / "csv" / "vitpose_keypoints_2d_flat.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    calibration = run / "calibration" / "cameras.json"
    calibration.write_text(json.dumps({"schema_version": 2, "cameras": cameras, "metadata": {
        "schema_version": 2, "calibration_mode": "synthetic", "source_coordinate_system": ANALYSIS_COORDINATE_SYSTEM,
        "analysis_coordinate_system": ANALYSIS_COORDINATE_SYSTEM, "source_to_analysis": np.eye(4).tolist()}}), encoding="utf-8")

    model_config = ROOT / "config" / "model_config.yaml"
    pose = {
        "schema_version": 1, "session_id": SESSION_ID, "run_id": "synthetic-pose", "coordinate_system": ANALYSIS_COORDINATE_SYSTEM,
        "provenance": {"run_manifest": "run_manifest.json", "calibration_snapshot": str(calibration),
                       "calibration_sha256": sha256_file(calibration), "model_config_sha256": sha256_file(model_config)},
        "frame_indices": list(range(frames)), "timestamps_sec": [frame / FPS for frame in range(frames)], "sample_fps": FPS,
        "inference_sample_count": frames, "output_frame_count": frames, "shape": {"keypoints_3d_world": [frames, 133, 3]},
        "keypoints_3d_world": points.round(5).tolist(), "triangulation_score": np.full(shape, 0.9).tolist(),
        "reprojection_error": np.ones(shape).tolist(), "used_cameras": np.full(shape, len(CAMERAS)).tolist(),
        "reliability_valid_mask": np.ones(shape, dtype=bool).tolist(),
    }
    (run / "json" / "vitpose_session_3d.json").write_text(json.dumps(pose), encoding="utf-8")
    moment = "2027-01-01T00:00:00+00:00"
    (run / "json" / "run_manifest.json").write_text(json.dumps({
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION, "session_id": SESSION_ID, "run_id": "synthetic-pose",
        "invocation": {"executable": "synthetic", "started_at": moment, "completed_at": moment},
        "calibration": {"schema_version": 2, "snapshot_path": str(calibration), "sha256": sha256_file(calibration)},
        "configs": {"model_config": {"snapshot_path": str(model_config), "sha256": sha256_file(model_config)}},
        "models": [{"logical_name": "synthetic"}], "inputs": [{"path": "synthetic"}], "code": {}, "environment": {},
    }), encoding="utf-8")

    session = root / "session.yaml"
    session.write_text(yaml.safe_dump({"session_id": SESSION_ID, "task_name": "chain", "fps": FPS, "cameras": [
        {"camera_id": camera_id, "video_path": f"{camera_id}.avi", "calibration_video_path": None} for camera_id in CAMERAS]}), encoding="utf-8")
    pose_path = run / "json" / "vitpose_session_3d.json"
    profile = yaml.safe_load((ROOT / "config" / "scoring" / "profiles" / "poomsae1_trimmed.yaml").read_text(encoding="utf-8"))
    del profile["movement_timeline"]  # no labels: the movements are found
    profile.update(
        profile_id="chain", session=str(session), output_root=str(root / "outputs"), reference_pose=str(pose_path),
        athlete_foot_length_m=round(float(foot_length_m), 4),
        bindings={"session_sha256": sha256_file(session), "reference_pose_sha256": sha256_file(pose_path)},
        videos=[{"camera_id": camera_id, "label": camera_id, "path": str(root / f"{camera_id}.avi")} for camera_id in CAMERAS],
    )
    path = root / "chain.yaml"
    path.write_text(yaml.safe_dump(profile, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path

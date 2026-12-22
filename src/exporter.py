from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def export_session_json(payload: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(_json_ready(payload), file, indent=2, allow_nan=False)


def export_keypoints3d_csv(
    keypoints_3d_world: np.ndarray,
    output_path: str | Path,
    frame_indices: np.ndarray | None = None,
    timestamps_sec: np.ndarray | None = None,
) -> None:
    frame_count = keypoints_3d_world.shape[0]
    indices = np.arange(frame_count, dtype=int) if frame_indices is None else np.asarray(frame_indices, dtype=int)
    timestamps = None if timestamps_sec is None else np.asarray(timestamps_sec, dtype=float)
    if indices.shape != (frame_count,):
        raise ValueError(f"frame_indices must have shape {(frame_count,)}, got {indices.shape}")
    if timestamps is not None and timestamps.shape != (frame_count,):
        raise ValueError(f"timestamps_sec must have shape {(frame_count,)}, got {timestamps.shape}")
    points = np.asarray(keypoints_3d_world, dtype=float)
    joints = points.shape[1]
    columns = {
        "frame_idx": np.repeat(indices, joints),
        "joint_idx": np.tile(np.arange(joints), frame_count),
        "x_m": points[..., 0].reshape(-1),
        "y_m": points[..., 1].reshape(-1),
        "z_m": points[..., 2].reshape(-1),
    }
    if timestamps is not None:
        columns["timestamp_sec"] = np.repeat(timestamps, joints)
    if not frame_count:
        _write_csv([], output_path)
        return
    _write_columns(columns, output_path)


def export_keypoints2d_csv(poses_2d_by_frame: dict[int, dict[str, Any]], output_path: str | Path) -> None:
    blocks = [(frame_idx, camera_id, pose) for frame_idx, poses in poses_2d_by_frame.items() for camera_id, pose in poses.items()]
    if not blocks:
        _write_csv([], output_path)
        return
    counts = [pose.keypoints_xy.shape[0] for _frame, _camera, pose in blocks]
    xy = np.concatenate([np.asarray(pose.keypoints_xy, dtype=float) for _frame, _camera, pose in blocks])
    _write_columns({
        "frame_idx": np.repeat([frame for frame, _camera, _pose in blocks], counts),
        "camera_id": np.repeat(np.asarray([camera for _frame, camera, _pose in blocks], dtype=object), counts),
        "person_id": np.repeat([int(pose.person_id) for _frame, _camera, pose in blocks], counts),
        "joint_idx": np.concatenate([np.arange(count) for count in counts]),
        "x": xy[:, 0],
        "y": xy[:, 1],
        "score": np.concatenate([np.asarray(pose.scores, dtype=float) for _frame, _camera, pose in blocks]),
        "valid": np.concatenate([np.asarray(pose.valid_mask, dtype=bool) for _frame, _camera, pose in blocks]),
    }, output_path)


def export_pose3d_provenance_csv(
    provenance: np.ndarray,
    output_path: str | Path,
    frame_indices: np.ndarray | None = None,
    timestamps_sec: np.ndarray | None = None,
) -> None:
    values = np.asarray(provenance, dtype=np.uint8)
    if values.ndim != 2:
        raise ValueError(f"provenance must have shape [frames, joints], got {values.shape}")
    frame_count = values.shape[0]
    indices = np.arange(frame_count, dtype=int) if frame_indices is None else np.asarray(frame_indices, dtype=int)
    timestamps = None if timestamps_sec is None else np.asarray(timestamps_sec, dtype=float)
    if indices.shape != (frame_count,):
        raise ValueError(f"frame_indices must have shape {(frame_count,)}, got {indices.shape}")
    if timestamps is not None and timestamps.shape != (frame_count,):
        raise ValueError(f"timestamps_sec must have shape {(frame_count,)}, got {timestamps.shape}")
    labels = {
        0: "unavailable",
        1: "observed",
        2: "temporally_recovered_short_gap",
    }
    joints = values.shape[1]
    codes = values.reshape(-1).astype(int)
    columns = {
        "frame_idx": np.repeat(indices, joints),
        "joint_idx": np.tile(np.arange(joints), frame_count),
        "provenance_code": codes,
        "provenance": np.asarray([labels.get(int(code), "unknown") for code in codes], dtype=object),
    }
    if timestamps is not None:
        columns["timestamp_sec"] = np.repeat(timestamps, joints)
    if not frame_count:
        _write_csv([], output_path)
        return
    _write_columns(columns, output_path)


def export_pose2d_feedback_provenance_csv(
    provenance_by_camera: dict[str, np.ndarray],
    output_path: str | Path,
    frame_indices: np.ndarray,
) -> None:
    indices = np.asarray(frame_indices, dtype=int)
    labels = {
        0: "original_observation",
        1: "image_guided_heatmap_peak",
        2: "leave_one_camera_out_crossview_projection_visualization_only",
    }
    parts = []
    for camera_id, provenance in provenance_by_camera.items():
        values = np.asarray(provenance, dtype=np.uint8)
        if values.ndim != 2 or values.shape[0] != indices.size:
            raise ValueError(
                f"{camera_id}: provenance must have shape [frames, joints] with {indices.size} frames"
            )
        parts.append((camera_id, values))
    if not parts or not indices.size:
        _write_csv([], output_path)
        return
    codes = np.concatenate([values.reshape(-1).astype(int) for _camera, values in parts])
    _write_columns({
        "frame_idx": np.concatenate([np.repeat(indices, values.shape[1]) for _camera, values in parts]),
        "camera_id": np.concatenate([np.full(values.size, camera, dtype=object) for camera, values in parts]),
        "joint_idx": np.concatenate([np.tile(np.arange(values.shape[1]), values.shape[0]) for _camera, values in parts]),
        "provenance_code": codes,
        "provenance": np.asarray([labels.get(int(code), "unknown") for code in codes], dtype=object),
    }, output_path)


def export_depth_fusion_observations_csv(
    rows: list[dict[str, Any]], output_path: str | Path
) -> None:
    _write_csv(rows, output_path)


def _write_csv(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_csv_ready(rows)).to_csv(path, index=False, na_rep="")


def _write_columns(columns: dict[str, np.ndarray], output_path: str | Path) -> None:
    """Same file as ``_write_csv`` of the equivalent rows, built column by column."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        name: np.where(np.isfinite(values), values, np.nan) if values.dtype.kind == "f" else values
        for name, values in columns.items()
    })
    frame.to_csv(path, index=False, na_rep="")


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _json_ready(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _csv_ready(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: _csv_cell_ready(value) for key, value in row.items()} for row in rows]


def _csv_cell_ready(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value

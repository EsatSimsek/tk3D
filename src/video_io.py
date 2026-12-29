from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Iterator

import numpy as np
import yaml

from .data_structures import CameraView, Session
from .refusals import UnreadableVideo


_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


def load_session(session_path: str | Path) -> Session:
    path = Path(session_path).resolve()
    with path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    if not isinstance(raw, dict):
        raise ValueError("Session YAML root must be a mapping")
    session_id = _validated_id(raw.get("session_id"), "session_id")
    raw_cameras = raw.get("cameras")
    if not isinstance(raw_cameras, list) or not raw_cameras:
        raise ValueError("Session must define at least one camera")
    camera_ids = [_validated_id(item.get("camera_id") if isinstance(item, dict) else None, "camera_id") for item in raw_cameras]
    if len(camera_ids) != len(set(camera_ids)):
        raise ValueError("Session camera_id values must be unique")
    fps = raw.get("fps")
    if fps is not None and (not math.isfinite(float(fps)) or float(fps) <= 0.0):
        raise ValueError("Session fps must be positive when provided")

    root_dir = path.parent
    sync = raw.get("sync", {})
    if not isinstance(sync, dict):
        raise ValueError("Session sync must be a mapping")
    offsets = sync.get("offsets", {})
    time_offsets = sync.get("offsets_sec", {})
    if not isinstance(offsets, dict) or not isinstance(time_offsets, dict):
        raise ValueError("Session sync offsets and offsets_sec must be mappings")
    unknown_offset_cameras = (set(offsets) | set(time_offsets)) - set(camera_ids)
    if unknown_offset_cameras:
        raise ValueError(f"Session sync offsets reference unknown cameras: {sorted(unknown_offset_cameras)}")
    normalized_frame_offsets: dict[str, int] = {}
    normalized_time_offsets: dict[str, float] = {}
    for camera_id in camera_ids:
        raw_frame_offset = offsets.get(camera_id, 0)
        frame_offset = int(raw_frame_offset)
        if isinstance(raw_frame_offset, float) and not raw_frame_offset.is_integer():
            raise ValueError(f"{camera_id} frame offset must be an integer")
        time_offset = float(time_offsets.get(camera_id, 0.0))
        if not math.isfinite(time_offset):
            raise ValueError(f"{camera_id} time offset must be finite")
        normalized_frame_offsets[camera_id] = frame_offset
        normalized_time_offsets[camera_id] = time_offset
    cameras = [
        CameraView(
            camera_id=item["camera_id"],
            video_path=(root_dir / item["video_path"]).resolve(),
            calibration_video_path=(root_dir / item["calibration_video_path"]).resolve()
            if item.get("calibration_video_path")
            else None,
            frame_offset=normalized_frame_offsets[item["camera_id"]],
            time_offset_sec=normalized_time_offsets[item["camera_id"]],
        )
        for item in raw_cameras
    ]
    return Session(
        session_id=session_id,
        task_name=raw.get("task_name", "unknown_task"),
        root_dir=root_dir,
        cameras=cameras,
        fps=float(fps) if fps is not None else None,
        sync_method=str(sync.get("method", "timestamp")),
        image_time_errors_sec=_image_time_errors(root_dir, sync, camera_ids),
        clips_start_sec=float(sync["clips_start_sec"]) if sync.get("clips_start_sec") is not None else None,
    )


def _image_time_errors(root_dir: Path, sync: dict, camera_ids: list[str]) -> dict[str, np.ndarray] | None:
    if sync.get("image_time_errors") is None:
        return None
    if any(sync.get("offsets", {}).values()) or any(sync.get("offsets_sec", {}).values()):
        raise ValueError("Session image_time_errors belong to clips that start together; offsets are not allowed")
    raw = json.loads((root_dir / str(sync["image_time_errors"])).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != set(camera_ids):
        raise ValueError("Session image_time_errors must list every camera")
    errors = {name: np.asarray(values, dtype=float) for name, values in raw.items()}
    if any(values.ndim != 1 or not np.all(np.isfinite(values)) for values in errors.values()):
        raise ValueError("Session image_time_errors must be finite numbers")
    return errors


def ensure_output_tree(output_root: str | Path, session_id: str) -> dict[str, Path]:
    _validated_id(session_id, "session_id")
    root = Path(output_root).resolve() / session_id
    paths = {
        "root": root,
        "videos": root / "videos",
        "figures": root / "figures",
        "csv": root / "csv",
        "json": root / "json",
        "calibration": root / "calibration",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def iter_video_frames(video_path: str | Path, stride: int = 1) -> Iterator[tuple[int, float, object]]:
    import cv2

    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("stride must be a positive integer")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise UnreadableVideo("video_unopenable", f"Could not open video: {video_path}", file=Path(video_path).name)

    from .frame_times import FrameClock

    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    clock = FrameClock(capture) if fps > 0 else None
    frame_idx = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp_sec = clock.seconds() if clock is not None else 0.0
            if frame_idx % stride == 0:
                yield frame_idx, timestamp_sec, frame
            frame_idx += 1
    finally:
        capture.release()


def _validated_id(value: object, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{label} must contain only letters, numbers, dot, underscore, or hyphen")
    return value

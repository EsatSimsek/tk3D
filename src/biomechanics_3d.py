from __future__ import annotations

import numpy as np

from .smoothing_3d import moving_average_nan


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0 or not np.isfinite(denom):
        return float("nan")
    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def segment_length(a: np.ndarray, b: np.ndarray) -> float:
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return float("nan")
    return float(np.linalg.norm(a - b))


def joint_speed(keypoints_3d: np.ndarray, fps: float, smoothing_window: int = 5) -> np.ndarray:
    keypoints_3d = np.asarray(keypoints_3d, dtype=float)
    if keypoints_3d.shape[0] == 0:
        return np.empty(keypoints_3d.shape[:2], dtype=float)
    speed = np.full(keypoints_3d.shape[:2], np.nan, dtype=float)
    if keypoints_3d.shape[0] == 1:
        return speed
    if smoothing_window > 1 and keypoints_3d.shape[0] >= smoothing_window:
        filtered = moving_average_nan(keypoints_3d, window_size=smoothing_window)
    else:
        filtered = keypoints_3d
    valid_pairs = np.all(np.isfinite(filtered[1:]), axis=-1) & np.all(np.isfinite(filtered[:-1]), axis=-1)
    diffs = np.linalg.norm(np.diff(filtered, axis=0), axis=-1) * max(float(fps), 0.0)
    speed[1:] = np.where(valid_pairs, diffs, np.nan)
    return speed

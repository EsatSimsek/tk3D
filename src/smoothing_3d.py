from __future__ import annotations

import numpy as np

from .temporal_smoothing import robust_savgol_keypoints


def moving_average_pose(
    keypoints_3d: np.ndarray,
    window_size: int = 5,
    valid_mask: np.ndarray | None = None,
    min_valid_samples: int = 1,
) -> np.ndarray:
    """Smooth complete XYZ observations without mixing partial coordinates."""
    values = np.asarray(keypoints_3d, dtype=float)
    if values.ndim != 3 or values.shape[-1] != 3:
        raise ValueError(f"Expected [frames, joints, 3], got {values.shape}")
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd")
    valid = np.all(np.isfinite(values), axis=-1)
    if valid_mask is not None:
        supplied = np.asarray(valid_mask, dtype=bool)
        if supplied.shape != valid.shape:
            raise ValueError(f"valid_mask must have shape {valid.shape}, got {supplied.shape}")
        valid &= supplied
    if window_size <= 1:
        return np.where(valid[..., None], values, np.nan)
    if min_valid_samples < 1:
        raise ValueError("min_valid_samples must be at least 1")
    if values.shape[0] < window_size:
        return np.where(valid[..., None], values, np.nan)
    safe = np.where(valid[..., None], values, 0.0)
    radius = window_size // 2
    frame_count = values.shape[0]
    cumulative = np.concatenate([np.zeros((1,) + safe.shape[1:]), np.cumsum(safe, axis=0)], axis=0)
    counts = np.concatenate([np.zeros((1,) + valid.shape[1:]), np.cumsum(valid.astype(float), axis=0)], axis=0)
    starts = np.clip(np.arange(frame_count) - radius, 0, frame_count)
    ends = np.clip(np.arange(frame_count) + radius + 1, 0, frame_count)
    sums = cumulative[ends] - cumulative[starts]
    sample_counts = counts[ends] - counts[starts]
    return np.divide(
        sums,
        sample_counts[..., None],
        out=np.full_like(values, np.nan),
        where=(sample_counts >= min_valid_samples)[..., None],
    )


def robust_savgol_pose(
    keypoints_3d: np.ndarray,
    window_size: int = 7,
    polynomial_order: int = 2,
    valid_mask: np.ndarray | None = None,
    min_outlier_distance_m: float = 0.04,
) -> np.ndarray:
    """Zero-phase robust smoothing for stable joints and joint angles.

    Unlike a moving average, a centered polynomial fit preserves constant
    velocity and acceleration. This avoids phase lag at fast kicks and blocks
    while suppressing the high-frequency depth noise produced by triangulation.
    """
    values = np.asarray(keypoints_3d, dtype=float)
    if values.ndim != 3 or values.shape[-1] != 3:
        raise ValueError(f"Expected [frames, joints, 3], got {values.shape}")
    return robust_savgol_keypoints(
        values,
        window_size=window_size,
        polynomial_order=polynomial_order,
        valid_mask=valid_mask,
        min_outlier_distance=min_outlier_distance_m,
    )


def smooth_pose_sequence(
    keypoints_3d: np.ndarray,
    *,
    method: str,
    window_size: int,
    valid_mask: np.ndarray | None = None,
    polynomial_order: int = 2,
    min_outlier_distance_m: float = 0.04,
) -> np.ndarray:
    if method == "moving_average":
        return moving_average_pose(
            keypoints_3d,
            window_size=window_size,
            valid_mask=valid_mask,
        )
    if method == "robust_savgol":
        return robust_savgol_pose(
            keypoints_3d,
            window_size=window_size,
            polynomial_order=polynomial_order,
            valid_mask=valid_mask,
            min_outlier_distance_m=min_outlier_distance_m,
        )
    raise ValueError(f"Unsupported smoothing method: {method}")

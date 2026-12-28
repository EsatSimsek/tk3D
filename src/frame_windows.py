"""Windows written as frames, kept as the same time at every frame rate.

The windows of this project were set on recordings of 60 frames per second and are written
in the settings as frames of such a recording. At 30 frames per second the same number
of frames would last twice as long. These functions turn the number into the frames
that last as long in this recording; at 60 they return the number itself (AD-099).

Counts of samples that a statistic needs (a median of three, ten foot lengths) are not
durations and are not turned.
"""

from __future__ import annotations

import math

REFERENCE_FPS = 60.0


def frames_at_rate(reference_frames: int, fps: float, *, minimum: int = 1) -> int:
    """Frames that last as long as ``reference_frames`` do at 60 frames per second."""
    return max(int(minimum), int(round(int(reference_frames) * _checked(fps) / REFERENCE_FPS)))


def radius_at_rate(reference_radius: int, fps: float, *, minimum: int = 1) -> int:
    """Frames on each side of a centred window; the whole window keeps its time."""
    if int(reference_radius) < 1:
        return int(reference_radius)
    whole = (2 * int(reference_radius) + 1) * _checked(fps) / REFERENCE_FPS
    return max(int(minimum), int(round((whole - 1.0) / 2.0)))


def odd_window_at_rate(reference_window: int, fps: float, *, minimum: int = 3) -> int:
    """Length of an odd, centred window. A window of 1 means "no smoothing" and stays 1."""
    if int(reference_window) <= 1:
        return int(reference_window)
    return max(int(minimum), 2 * radius_at_rate((int(reference_window) - 1) // 2, fps) + 1)


def _checked(fps: float) -> float:
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("frame rate must be finite and positive")
    return float(fps)

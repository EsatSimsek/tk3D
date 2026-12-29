"""Where the checkerboard is in the images of one video.

Apart from the calibration that uses it, because what is read here is kept between attempts and read
again when this file changes (``stored_readings``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .frame_times import iter_video_frames
from .refusals import Refusal, UnreadableVideo

# Wide enough for the squares of a board several metres away; 4K adds only time.
_SEARCH_WIDTH_PX = 1920
_FLOOR_SEARCH_SEC = 0.5
_FLOOR_IMAGE_STRETCH = 4

def detect_checkerboard(gray: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray | None:
    """Inner corners of the board in one image, or None when it is not fully visible.

    The board is searched in at most ``_SEARCH_WIDTH_PX`` columns and refined in the
    full image. The refinement window follows the size of the squares in this image:
    a window larger than a square, as a fixed one is for a distant board, pulls
    corners onto their neighbours and spoils the lens estimate.
    """
    scale = min(1.0, _SEARCH_WIDTH_PX / gray.shape[1])
    search = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCornersSB(search, pattern_size)
    if not found:
        return None
    corners = np.asarray((corners + 0.5) / scale - 0.5, dtype=np.float32).reshape(-1, 1, 2)
    cols, rows = pattern_size
    grid = corners.reshape(rows, cols, 2)
    spacing = min(
        float(np.linalg.norm(np.diff(grid, axis=0), axis=2).min()),
        float(np.linalg.norm(np.diff(grid, axis=1), axis=2).min()),
    )
    half_window = int(np.clip(spacing / 2.0 - 1.0, 2, 11))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (half_window, half_window), (-1, -1), criteria)
    return _start_at_dark_square(gray, refined, pattern_size)


def detect_floor_board(gray: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray | None:
    """Like ``detect_checkerboard`` for a board lying on the floor.

    A phone at chest height sees such a board at a low angle: its squares are several
    times wider than high and the finder misses them. Stretching the image upwards
    makes them square enough. The finder's own sub-pixel corners are kept, because a
    refinement window in the original image would reach the next row of corners.
    """
    scale = min(1.0, _SEARCH_WIDTH_PX / gray.shape[1])
    stretched = cv2.resize(gray, None, fx=scale, fy=scale * _FLOOR_IMAGE_STRETCH, interpolation=cv2.INTER_LINEAR)
    found, corners = cv2.findChessboardCornersSB(stretched, pattern_size)
    if not found:
        return detect_checkerboard(gray, pattern_size)
    size_ratio = np.array([stretched.shape[1] / gray.shape[1], stretched.shape[0] / gray.shape[0]])
    corners = np.asarray((corners.reshape(-1, 2) + 0.5) / size_ratio - 0.5, dtype=np.float32).reshape(-1, 1, 2)
    return _start_at_dark_square(gray, corners, pattern_size)


def _start_at_dark_square(gray: np.ndarray, corners: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray:
    """Number the corners from the same end of the board in every camera.

    With one odd and one even count the two outermost squares on the board's diagonal
    have different colours, so a board held upside down can be told apart. Boards
    without that difference are returned unchanged.
    """
    cols, rows = pattern_size
    if (cols + rows) % 2 == 0:
        return corners
    grid = corners.reshape(rows, cols, 2)
    outer_squares = np.stack(
        [grid[0, 0] - (grid[1, 1] - grid[0, 0]) / 2.0, grid[-1, -1] + (grid[-1, -1] - grid[-2, -2]) / 2.0]
    )
    first, last = cv2.remap(
        gray, outer_squares[None].astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )[0]
    return corners if first <= last else corners[::-1].copy()


def collect_checkerboard_detections(
    video_path: str | Path,
    pattern_size: tuple[int, int],
    sample_interval_sec: float,
    start_sec: float = 0.0,
    floor_times_sec: Sequence[float] | None = (),
) -> tuple[dict[int, tuple[float, np.ndarray]], tuple[int, int]]:
    """Board corners at common instants: {instant number: (common time, corners)}.

    Every camera is read at the frame nearest to the same instants (0, 1, 2, ...
    times the interval), so recordings that start at different moments or run at
    different frame rates still describe the same board positions. ``start_sec`` is
    the common time of this video's first frame. Around ``floor_times_sec`` the board
    is searched as one lying on the floor; None searches the whole video that way.
    """
    if not np.isfinite(sample_interval_sec) or sample_interval_sec <= 0.0:
        raise ValueError("Checkerboard sample interval must be positive")
    half_frame_sec = 0.5 / video_fps(video_path)
    detections: dict[int, tuple[float, np.ndarray]] = {}
    image_size: tuple[int, int] | None = None
    last_instant: int | None = None
    previous_sec: float | None = None
    for _, local_sec, frame in iter_video_frames(video_path):
        if previous_sec is not None:  # a phone may take fewer frames than its header says
            near_sec = max(half_frame_sec, 0.5 * (local_sec - previous_sec))
        else:
            near_sec = half_frame_sec
        previous_sec = local_sec
        image_size = (frame.shape[1], frame.shape[0])
        common_sec = local_sec + start_sec
        instant = int(round(common_sec / sample_interval_sec))
        if instant == last_instant or abs(common_sec - instant * sample_interval_sec) > near_sec + 1e-9:
            continue
        last_instant = instant
        on_floor = floor_times_sec is None or any(
            near_floor_time(common_sec, floor_time, sample_interval_sec) for floor_time in floor_times_sec
        )
        find_board = detect_floor_board if on_floor else detect_checkerboard
        corners = find_board(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pattern_size)
        if corners is not None:
            detections[instant] = (common_sec, corners)
    if image_size is None:
        raise UnreadableVideo(
            "video_without_image", f"No frames found in calibration video: {video_path}", file=Path(video_path).name)
    return detections, image_size


def first_board_sec(video_path: str | Path, pattern_size: tuple[int, int], sample_interval_sec: float) -> float | None:
    """Time in the video at which the board is found first; None when no sampled image shows it."""
    next_sec = 0.0
    for _, seconds, frame in iter_video_frames(video_path):
        if seconds < next_sec - 1e-9:
            continue
        next_sec = seconds + sample_interval_sec
        if detect_checkerboard(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), pattern_size) is not None:
            return seconds
    return None


def near_floor_time(seconds: float, floor_time_sec: float, sample_interval_sec: float) -> bool:
    return abs(seconds - float(floor_time_sec)) <= max(_FLOOR_SEARCH_SEC, sample_interval_sec)


def video_fps(video_path: str | Path) -> float:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise UnreadableVideo("video_unopenable", f"Could not open video: {video_path}", file=Path(video_path).name)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        capture.release()
    if fps <= 0.0 or not np.isfinite(fps):
        raise Refusal("video_without_rate", f"Video does not report a valid FPS: {video_path}", file=Path(video_path).name)
    return fps

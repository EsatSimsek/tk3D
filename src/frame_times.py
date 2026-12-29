"""When each video frame was taken.

Phones may change their frame rate while recording, so a frame's number does not tell its
time. The time stored in the file does. Times count from the video's first frame.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .refusals import Refusal, UnreadableVideo

# Containers round their times to a millisecond or finer; below this the rate is constant.
_ROUNDING_SEC = 0.001
# A header rate this close to the typical frame distance is the video's rate.
_RATE_TOLERANCE = 0.05


class FrameClock:
    """Gives the time of the frame that was read last; ask once after every frame."""

    def __init__(self, capture: cv2.VideoCapture) -> None:
        self._capture = capture
        self._fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(self._fps) or self._fps <= 0.0:
            raise Refusal("video_without_rate", "The video does not report a valid FPS", file="Bir telefonun")
        self._index = -1
        self._first = 0.0
        self._last = -1.0 / self._fps

    def seconds(self) -> float:
        self._index += 1
        stamp = float(self._capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if self._index == 0:
            self._first = stamp if np.isfinite(stamp) else 0.0
            self._last = 0.0
            return 0.0
        elapsed = stamp - self._first
        if not np.isfinite(elapsed) or elapsed <= self._last:  # the file holds no usable time
            elapsed = self._last + 1.0 / self._fps
        regular = self._index / self._fps
        self._last = regular if abs(elapsed - regular) <= _ROUNDING_SEC else elapsed
        return self._last


def iter_video_frames(video_path: str | Path, stride: int = 1) -> Iterator[tuple[int, float, object]]:
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("stride must be a positive integer")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise UnreadableVideo("video_unopenable", f"Could not open video: {video_path}", file=Path(video_path).name)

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


def video_frame_times(video_path: str | Path) -> np.ndarray:
    """Time in seconds of every frame that can be read."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise UnreadableVideo("video_unopenable", f"Could not open video: {video_path}", file=Path(video_path).name)
        clock = FrameClock(capture)
        times = []
        while capture.grab():
            times.append(clock.seconds())
    finally:
        capture.release()
    return np.asarray(times, dtype=float)


def read_recording(video_path: str | Path) -> dict[str, np.ndarray]:
    """The time of every image that can be read, and small grey pictures of the first and the last view."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise UnreadableVideo("video_unopenable", f"Could not open video: {video_path}", file=Path(video_path).name)
        clock = FrameClock(capture)
        announced = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        times: list[float] = []
        first = last = None
        while capture.grab():
            # Turning an image into a picture is slow, so this is done now and then and for the announced end.
            if len(times) % 15 == 0 or len(times) >= announced - 2:
                ok, image = capture.retrieve()
                if ok:
                    last = image
                    first = image if first is None else first
            times.append(clock.seconds())
    finally:
        capture.release()
    if first is None:
        raise UnreadableVideo("video_without_image", f"The video has no readable image: {video_path}", file=Path(video_path).name)
    return {"times": np.asarray(times, dtype=float), "size": np.array(first.shape[1::-1]),
            "first_view": _small_view(first), "last_view": _small_view(last)}  # fmt: skip


def _small_view(image: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA)


def has_constant_rate(times_sec: np.ndarray, header_fps: float) -> bool:
    return bool(np.all(np.abs(times_sec - np.arange(len(times_sec)) / header_fps) <= _ROUNDING_SEC))


def typical_frame_rate(times_sec: np.ndarray, header_fps: float) -> float:
    """The header's rate, or the usual distance between frames where the header does not fit."""
    if len(times_sec) < 2:
        return header_fps
    measured = 1.0 / float(np.median(np.diff(times_sec)))
    return header_fps if abs(measured / header_fps - 1.0) <= _RATE_TOLERANCE else measured


def missing_tail_sec(times_sec: np.ndarray, header_frame_count: int, header_fps: float) -> float:
    """How much of the announced video cannot be read at its end.

    Some files count frames they never stored; those leave a gap in the times, not a missing end.
    """
    by_count = (header_frame_count - len(times_sec)) / header_fps
    if len(times_sec) == 0:
        return max(by_count, 0.0)
    by_time = (header_frame_count - 1) / header_fps - float(times_sec[-1])
    return max(min(by_count, by_time), 0.0)

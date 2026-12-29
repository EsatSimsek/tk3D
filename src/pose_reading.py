"""The athlete's body points in one part of one video, read for the alignment of the phones.

Apart from what is done with them, because the points are kept between attempts and read again when this
file or anything it uses changes (``stored_readings``).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .frame_times import FrameClock
from .progress import ProgressBar
from .refusals import Refusal, UnreadableVideo


def read_body_points(
    estimator, video_path: Path, camera_id: str, start: float, end: float, sample_fps: float
) -> dict[str, np.ndarray]:
    """Times, BODY-17 points and scores of one part of a video, in the seconds of that video."""
    times, points, scores = [], [], []
    progress = ProgressBar(f"{camera_id} {start:g}-{end:g} s", max(int((end - start) * sample_fps), 1))
    for frame_index, seconds, frame in _frames(video_path, start, end, sample_fps):
        pose = estimator.predict(frame, camera_id=camera_id, frame_idx=frame_index)
        times.append(seconds)
        points.append(pose.keypoints_xy[:17])
        scores.append(pose.scores[:17])
        if len(times) % 30 == 0:
            progress.print(len(times))
    progress.done()
    if len(times) < 10:
        raise Refusal(
            "seconds_not_in_video", f"{camera_id}: the video has no frames between {start:g} and {end:g} s",
            name=camera_id, start_sec=start, end_sec=end,
        )
    return {"times": np.array(times), "points": np.array(points, float), "scores": np.array(scores, float)}


def _frames(video_path: Path, start: float, end: float, sample_fps: float):
    """Decoded frames of one part; skipped frames are only stepped over, so frame numbers stay exact."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise UnreadableVideo("video_unopenable", f"Could not open video: {video_path}", file=Path(video_path).name)
        clock = FrameClock(capture)
        next_sec = start
        frame_index = 0
        while capture.grab():
            seconds = clock.seconds()
            if seconds > end:
                break
            if seconds >= next_sec - 0.25 / sample_fps:
                next_sec = max(next_sec + 1.0 / sample_fps, seconds)
                ok, frame = capture.retrieve()
                if ok:
                    yield frame_index, seconds, frame
            frame_index += 1
    finally:
        capture.release()

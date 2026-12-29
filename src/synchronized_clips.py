"""Cut the same part out of videos that started at different moments and run at different rates.

Later steps read frame ``i`` of every video as the same instant. The clips written here keep that
promise: frame ``i`` is the image each camera took nearest to instant ``i``. The images are stored
without loss, and how far each was from its instant is stored too, so that the 3D step can still
move the joints to the common instant.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import yaml

from .data_structures import CameraView, Session
from .frame_times import typical_frame_rate, video_frame_times
from .multiview_sync import synchronized_frame_map
from .refusals import Refusal, UnreadableVideo

IMAGE_TIMES_NAME = "image_time_errors.json"
# Added to the folder's name until every clip is in it: a program that was stopped leaves a folder that tells so.
UNFINISHED_SUFFIX = "_yarim"
# Largest expected size of a losslessly stored image, bytes per pixel, and what must stay free.
_BYTES_PER_PIXEL = 1.2
KEEP_FREE_BYTES = 5e9


class DiskFullError(Refusal):
    """The disk has no room for the clips; filming again would not help."""


class ClipNotWrittenError(Refusal):
    """The videos are good, but a clip could not be stored."""


class VideoHeader(NamedTuple):
    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0.0 else 0.0


def clip_bytes(headers: Iterable[VideoHeader], image_count: float) -> float:
    """Room to keep free for lossless clips of that many images per camera."""
    return sum(_BYTES_PER_PIXEL * header.width * header.height * image_count for header in headers)


def write_synchronized_clips(
    session: Session, offsets_sec: dict[str, float], window_sec: tuple[float, float], directory: Path,
    frame_times_sec: dict[str, np.ndarray] | None = None,
) -> tuple[Path, dict]:  # fmt: skip
    """Write one clip per camera and ``session.yaml``; return its path and a report.

    Every camera must have the whole window; ``frame_times_sec`` saves reading the videos for it once more.
    """
    names = [camera.camera_id for camera in session.cameras]
    times = frame_times_sec
    if times is None:
        with ThreadPoolExecutor(max_workers=min(len(names), 4)) as readers:
            times = dict(zip(names, readers.map(lambda camera: video_frame_times(camera.video_path), session.cameras), strict=True))
    headers = {camera.camera_id: video_header(camera.video_path) for camera in session.cameras}
    rates = {name: typical_frame_rate(times[name], headers[name].fps) for name in names}
    fps = min(rates.values())
    timeline = [
        frame
        for frame in synchronized_frame_map(
            {name: len(times[name]) for name in names}, rates,
            time_offsets_sec=offsets_sec, target_fps=fps, frame_times_sec=times,
        )
        if window_sec[0] <= frame.timestamp_sec <= window_sec[1]
    ]  # fmt: skip
    if len(timeline) < 2:
        raise Refusal(
            "seconds_not_shared", f"The cameras share no images between {window_sec[0]:.1f} and {window_sec[1]:.1f} s",
            start_sec=window_sec[0], end_sec=window_sec[1],
        )
    lost_sec = max(timeline[0].timestamp_sec - window_sec[0], window_sec[1] - timeline[-1].timestamp_sec)
    if lost_sec > 2.0 / fps:  # whoever asks for a window has to know that it is there; never cut it silently
        raise Refusal(
            "seconds_not_shared", f"The cameras do not share {lost_sec:.1f} s of the seconds {window_sec[0]:.1f} to {window_sec[1]:.1f}",
            start_sec=window_sec[0], end_sec=window_sec[1],
        )
    if directory.exists():
        raise FileExistsError(f"The clips would replace what is already there: {directory}")
    needed = clip_bytes(headers.values(), len(timeline))
    free = shutil.disk_usage(directory.parent).free
    if free < needed + KEEP_FREE_BYTES:
        raise DiskFullError(
            "disk_too_small", f"The clips may need {needed / 1e9:.0f} GB and only {free / 1e9:.0f} GB are free",
            needed_gb=needed / 1e9, free_gb=free / 1e9,
        )

    unfinished = directory.with_name(directory.name + UNFINISHED_SUFFIX)
    unfinished.mkdir()

    def write(camera: CameraView) -> Path:
        wanted = [frame.local_frame_indices[camera.camera_id] for frame in timeline]
        path = unfinished / f"{camera.camera_id}.avi"
        _write_clip(camera.video_path, wanted, path, fps, headers[camera.camera_id][1:3])
        return path

    with ThreadPoolExecutor(max_workers=min(len(names), 4)) as writers:
        clips = list(writers.map(write, session.cameras))
    errors = {name: [round(frame.image_time_errors_sec[name], 7) for frame in timeline] for name in names}
    (unfinished / IMAGE_TIMES_NAME).write_text(json.dumps(errors, allow_nan=False), encoding="utf-8")
    payload = {
        "session_id": session.session_id,
        "task_name": session.task_name,
        "fps": video_header(clips[0]).fps,
        "cameras": [{"camera_id": name, "video_path": path.name} for name, path in zip(names, clips, strict=True)],
        "sync": {"method": "synchronized_clips", "image_time_errors": IMAGE_TIMES_NAME,
                 "clips_start_sec": round(timeline[0].timestamp_sec, 3)},
    }
    (unfinished / "session.yaml").write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    report = {
        "start_sec": timeline[0].timestamp_sec,
        "end_sec": timeline[-1].timestamp_sec,
        "frame_count": len(timeline),
        "fps": fps,
        "source_fps": rates,
        "largest_image_time_error_ms": {name: 1000.0 * float(np.max(np.abs(values))) for name, values in errors.items()},
        "repeated_images": {
            name: len(timeline) - len({frame.local_frame_indices[name] for frame in timeline}) for name in names
        },
        "size_bytes": sum(path.stat().st_size for path in clips),
    }
    _rename(unfinished, directory)
    return directory / "session.yaml", report


def _rename(source: Path, target: Path) -> None:
    """A virus scanner may hold a video for a moment after it was written."""
    for _ in range(20):
        try:
            source.rename(target)
            return
        except PermissionError:
            time.sleep(0.5)
    source.rename(target)


def video_header(path: Path) -> VideoHeader:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise UnreadableVideo("video_unopenable", f"Could not open video: {path}", file=Path(path).name)
        # Reading one image settles the size of phone videos that are stored rotated.
        ok, image = capture.read()
        if not ok:
            raise UnreadableVideo("video_without_image", f"The video has no readable image: {path}", file=Path(path).name)
        frame_count = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
        return VideoHeader(float(capture.get(cv2.CAP_PROP_FPS)), image.shape[1], image.shape[0], frame_count)
    finally:
        capture.release()


def _write_clip(source: Path, wanted: list[int], target: Path, fps: float, size: tuple[int, int]) -> None:
    capture = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"FFV1"), fps, size)
    try:
        if not writer.isOpened():
            raise ClipNotWrittenError("clip_not_written", f"Could not write video: {target}", file=target.name)
        position, image = -1, None
        for index in wanted:
            while position < index:
                if not capture.grab():
                    raise UnreadableVideo("video_ended", f"{source} ended before frame {index}", file=Path(source).name, frame=index)
                position += 1
                if position == index:
                    ok, image = capture.retrieve()
                    if not ok:
                        raise UnreadableVideo(
                            "image_unreadable", f"{source}: frame {index} could not be read", file=Path(source).name, frame=index)
            writer.write(image)
    finally:
        capture.release()
        writer.release()
    check = cv2.VideoCapture(str(target))
    written = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
    check.release()
    if written != len(wanted):
        raise ClipNotWrittenError(
            "clip_incomplete", f"{target} holds {written} images instead of {len(wanted)}",
            file=target.name, written=written, wanted=len(wanted),
        )

"""What must hold for the videos of one folder together: one whole recording per phone, all of them long enough."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import permutations
from pathlib import Path

import numpy as np

from .refusals import Refusal
from .stored_readings import content_sha256

# One camera's images half a second apart differ by less than 0.4 grey levels and agree to 0.999. The most alike pair of
# different cameras in our real recordings (nine around one dancer, five around one walker) differs by 15 and agrees to 0.76.
_SAME_VIEW_GREY = 2.0
_SAME_VIEW_AGREEMENT = 0.98
_MIN_CONTRAST_GREY = 5.0
# The end of the last movement is known to about 0.2 s; the rest after it must be longer than that.
SEEN_REST_SEC = 0.5
# Seconds typed by hand and the last image of a video need not match to the frame.
_TYPED_TOLERANCE_SEC = 0.1


def refuse_copies(videos: Mapping[str, Path]) -> None:
    """The same file twice would count as two phones and give its errors two votes."""
    seen: dict[str, Path] = {}
    for path in videos.values():
        first = seen.setdefault(content_sha256(path), path)
        if first != path:
            raise Refusal("copied_video", f"The same video is there twice: {first.name}, {path.name}", files=f"{first.name}, {path.name}")


def refuse_continued_videos(recordings: Mapping[str, Mapping[str, np.ndarray]], videos: Mapping[str, Path]) -> None:
    """A phone may split a long recording into files: the second then begins with the view the first ended with."""
    for first, second in permutations(recordings, 2):
        if _same_view(recordings[first], recordings[second]):
            names = {"first": videos[first].name, "second": videos[second].name}
            raise Refusal("split_video", "{second} goes on where {first} ends: one phone, two files".format(**names), **names)


def _same_view(first: Mapping[str, np.ndarray], second: Mapping[str, np.ndarray]) -> bool:
    if not np.array_equal(first["size"], second["size"]):
        return False
    end, start = first["last_view"].astype(float), second["first_view"].astype(float)
    if min(end.std(), start.std()) < _MIN_CONTRAST_GREY:  # two dark images say nothing
        return False
    return np.abs(end - start).mean() <= _SAME_VIEW_GREY and np.corrcoef(end.ravel(), start.ravel())[0, 1] >= _SAME_VIEW_AGREEMENT


def common_spans(times_sec: Mapping[str, np.ndarray], offsets_sec: Mapping[str, float]) -> dict[str, tuple[float, float]]:
    """First and last image of every phone in seconds of the reference phone."""
    return {name: (float(times[0]) + offsets_sec[name], float(times[-1]) + offsets_sec[name]) for name, times in times_sec.items()}


def shared_performance(
    window_sec: tuple[float, float], moves_sec: tuple[float, float], spans_sec: Mapping[str, tuple[float, float]]
) -> tuple[tuple[float, float], dict[str, float]]:
    """The poomsae as all phones have it, and by how much a phone shortened the rest at its two ends.

    ``moves_sec`` is from the first movement to the end of the last one. A phone that misses any of it is
    refused. One that only misses part of the standing before or after gives a shorter window.
    """
    first_move, last_move = moves_sec
    late = {name: start - (first_move - SEEN_REST_SEC) for name, (start, _) in spans_sec.items()}
    late = {name: missing for name, missing in late.items() if missing > 0.0}
    if late:
        listing = "; ".join(f"{name} {spans_sec[name][0]:.1f}. saniyede başlıyor ({missing:.1f} saniye eksik)" for name, missing in late.items())
        raise Refusal("phone_started_late", f"Started after the poomsae: {', '.join(late)}", phones=listing,
                      move_start_sec=first_move, rest_sec=SEEN_REST_SEC)  # fmt: skip
    short = {name: last_move + SEEN_REST_SEC - end for name, (_, end) in spans_sec.items()}
    short = {name: missing for name, missing in short.items() if missing > 0.0}
    if short:
        raise Refusal("phone_stopped_early", f"Stopped before the end of the poomsae: {', '.join(short)}",
                      phones=_missing(short, spans_sec), move_end_sec=last_move, rest_sec=SEEN_REST_SEC)  # fmt: skip
    begin = max(window_sec[0], *(start for start, _ in spans_sec.values()))
    finish = min(window_sec[1], *(end for _, end in spans_sec.values()))
    shortened = {name: max(start - window_sec[0], window_sec[1] - end) for name, (start, end) in spans_sec.items()}
    return (begin, finish), {name: seconds for name, seconds in shortened.items() if seconds > 0.0}


def given_performance(window_sec: tuple[float, float], spans_sec: Mapping[str, tuple[float, float]]) -> tuple[float, float]:
    """Seconds typed by the user; what a phone does not have is refused, because only the user knows what happens there."""
    missing = {name: max(start - window_sec[0], window_sec[1] - end) for name, (start, end) in spans_sec.items()}
    missing = {name: seconds for name, seconds in missing.items() if seconds > _TYPED_TOLERANCE_SEC}
    if missing:
        listing = "; ".join(
            f"{name} {spans_sec[name][0]:.1f}-{spans_sec[name][1]:.1f}. saniyeleri içeriyor ({seconds:.1f} saniye eksik)"
            for name, seconds in missing.items()
        )
        raise Refusal("given_seconds_not_recorded", f"The given seconds are not in: {', '.join(missing)}", phones=listing,
                      start_sec=window_sec[0], end_sec=window_sec[1])  # fmt: skip
    return (
        max(window_sec[0], *(start for start, _ in spans_sec.values())),
        min(window_sec[1], *(end for _, end in spans_sec.values())),
    )


def _missing(missing_sec: Mapping[str, float], spans_sec: Mapping[str, tuple[float, float]]) -> str:
    return "; ".join(f"{ends((name,), spans_sec)} ({seconds:.1f} saniye eksik)" for name, seconds in missing_sec.items())


def ends(names: Iterable[str], spans_sec: Mapping[str, tuple[float, float]]) -> str:
    return "; ".join(f"{name} kaydı {spans_sec[name][1]:.1f}. saniyede bitiyor" for name in names)

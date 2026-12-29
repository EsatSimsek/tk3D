"""Every way the alignment can refuse a recording has a code, all its numbers and a Turkish sentence."""

from __future__ import annotations

import ast
import re
import string
from pathlib import Path

import pytest

from src.refusals import REASONS, Refusal, UnreadableVideo, in_turkish

ROOT = Path(__file__).resolve().parents[1]
# Everything ``scripts/align_cameras.py`` runs that can refuse a recording.
MODULES = (
    "scripts/align_cameras.py", "scripts/find_start_offsets.py", "src/board_reading.py", "src/camera_calibration.py",
    "src/frame_times.py", "src/model_runtime.py", "src/pose_reading.py",
    "src/performance_window.py", "src/phone_recordings.py", "src/start_time_offsets.py", "src/synchronized_clips.py",
)  # fmt: skip
REFUSALS = {"Refusal", "UnreadableVideo", "DiskFullError", "ClipNotWrittenError", "CameraMovedError", "VideoClockError", "ModelSourceMissingError"}
# Mistakes of a caller in this repository, and what only other commands reach; no recording leads there.
NOT_ABOUT_A_RECORDING = {
    "calibrate_multiview_cameras": 3, "collect_checkerboard_detections": 1, "shared_board_instants": 1,
    "calibrate_single_camera": 1, "representative_extrinsic_index": 1, "save_calibrations": 2, "load_calibration_bundle": 1,
    "_validate_calibration": 3, "load_poses": 1, "iter_video_frames": 1, "write_synchronized_clips": 1,
}  # fmt: skip


def _raises() -> list[tuple[str, str, ast.Call]]:
    found = []
    for module in MODULES:
        tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if isinstance(function, ast.FunctionDef):
                inner = {id(node) for part in ast.walk(function) if isinstance(part, ast.FunctionDef) and part is not function
                         for node in ast.walk(part)}  # fmt: skip
                found += [(module, function.name, node.exc) for node in ast.walk(function)
                          if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and id(node) not in inner]  # fmt: skip
    return found


def _calls_of_refusals() -> list[ast.Call]:
    return [call for module in MODULES for call in ast.walk(ast.parse((ROOT / module).read_text(encoding="utf-8")))
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in REFUSALS]  # fmt: skip


def test_no_plain_error_is_left_where_a_recording_can_be_refused() -> None:
    plain: dict[str, int] = {}
    for module, function, call in _raises():
        kind = call.func.id if isinstance(call.func, ast.Name) else "?"
        if kind not in REFUSALS | {"StepFailed"} and not (kind == "SystemExit" and function in ("main", "_find_and_save")):
            plain[function] = plain.get(function, 0) + 1
    assert plain == NOT_ABOUT_A_RECORDING, "give a new refusal a code in src/refusals.py"


def test_every_refusal_has_a_sentence_and_brings_its_numbers() -> None:
    used = set()
    for call in _calls_of_refusals():
        reason = ast.literal_eval(call.args[0])
        wanted = {name for _, name, _, _ in string.Formatter().parse(REASONS[reason]) if name}
        given = {keyword.arg for keyword in call.keywords} - {"suspects"}
        assert (given == wanted) or (None in given), (reason, wanted, given)
        used.add(reason)
    assert used == set(REASONS), "a sentence nobody uses"


@pytest.mark.parametrize("reason", REASONS)
def test_the_sentence_is_turkish_and_complete(reason) -> None:
    fields = {name: 1.0 if form else "p1" for _, name, form, _ in string.Formatter().parse(REASONS[reason]) if name} | {"unseen": ""}
    text = in_turkish(Refusal(reason, "english", **fields))
    assert text.endswith(".") and "{" not in text and "english" not in text
    assert not re.search(r"\b(the|of|and|not|is|are|at|no|could|only|between)\b", text)


def test_an_unreadable_video_is_a_missing_file_and_a_refusal() -> None:
    error = UnreadableVideo("video_unopenable", "Could not open video: a.mp4", file="a.mp4")
    assert isinstance(error, FileNotFoundError) and isinstance(error, ValueError)
    assert str(error) == "Could not open video: a.mp4" and in_turkish(error) == "a.mp4 videosu açılamıyor."
    assert in_turkish(ValueError("odd")) == "Beklenmeyen bir hata (ValueError: odd)."

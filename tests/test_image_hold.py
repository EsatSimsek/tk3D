import json

import cv2
import numpy as np
import pytest

from src.poomsae_scoring.contracts import ScoringContractError
from src.poomsae_scoring.image_hold import (
    BODY_AND_FEET_JOINTS, PARTS, REASON_LABELS, STATUS_LABELS, build_image_hold_report, hold_windows, image_hold_section, judge_hold,
)

FPS = 60.0


def _window(observed=40, recording_ends=False):
    return {"movement_id": "M01", "side": "left", "strike_frame": 102, "end_moment_frame": 110, "first_frame": 100,
            "last_frame": 109 + observed, "recording_ends": recording_ends}


def _speeds(after, observed=40):
    """Left hand strikes, then every part has speed ``after`` (a number or one per frame)."""
    speeds = {part: np.full((10 + observed, 2), 0.05) for part in PARTS}
    speeds["left_hand"][:10] = 2.0
    speeds["left_hand"][10:] = np.broadcast_to(np.asarray(after, dtype=float), (observed,))[:, None]
    return speeds


def test_a_stop_is_held_with_its_onset_and_length():
    after = np.full(40, 0.05)
    after[:6] = 1.0
    after[30:] = 1.0
    row = judge_hold(_window(), _speeds(after), FPS)
    assert (row["status"], row["onset_frame"], row["end_frame"]) == ("held", 116, 139)
    assert row["duration_sec"] == pytest.approx(24 / 60, abs=1e-3) and row["onset_delay_sec"] == pytest.approx(0.1)


def test_one_moving_part_prevents_a_hold_and_is_named():
    row = judge_hold(_window(), _speeds(0.8), FPS)
    assert row["status"] == "not_held" and row["moving_parts"] == ["left_hand"] and row["onset_frame"] is None
    # The end of the recording is not evidence that the athlete did not stop.
    assert judge_hold(_window(recording_ends=True), _speeds(0.8), FPS)["status"] == "unclear"


def test_a_result_that_depends_on_the_limit_is_unclear():
    assert judge_hold(_window(), _speeds(0.33), FPS)["status"] == "unclear"  # limit 0.35
    assert judge_hold(_window(), _speeds(0.38), FPS)["status"] == "unclear"
    # The image speed near the limit is 0.5-1.5 times the captured one: the body slowing down
    # for a moment while it changes direction must not be called a stop.
    assert judge_hold(_window(), _speeds(0.20), FPS)["status"] == "unclear"
    assert judge_hold(_window(), _speeds(0.50), FPS)["status"] == "unclear"
    assert judge_hold(_window(), _speeds(0.15), FPS)["status"] == "held"
    assert judge_hold(_window(), _speeds(0.60), FPS)["status"] == "not_held"


def test_still_needs_both_cameras_but_motion_needs_one():
    speeds = _speeds(0.05)
    speeds["right_foot"][:, 1] = np.nan
    assert judge_hold(_window(), speeds, FPS)["status"] == "insufficient_evidence"
    speeds["right_foot"][:, 0] = 0.9
    assert judge_hold(_window(), speeds, FPS)["status"] == "not_held"


def test_stillness_is_not_claimed_when_the_strike_itself_was_not_seen():
    speeds = _speeds(0.05)
    speeds["left_hand"][:] = 0.05  # flow that shows no motion at all, for example plain cloth
    row = judge_hold(_window(), speeds, FPS)
    assert (row["status"], row["reason"]) == ("insufficient_evidence", "finishing_hand_not_seen_moving_in_the_images")


def test_a_gap_shorter_than_the_minimum_cannot_be_judged():
    assert judge_hold(_window(observed=5), _speeds(0.05, 5), FPS)["status"] == "too_short_to_tell"


JOINTS = {5: (150, 90), 6: (210, 90), 11: (160, 170), 12: (200, 170), 13: (158, 220), 14: (202, 220), 15: (156, 270),
          16: (204, 270), 17: (140, 285), 19: (160, 285), 20: (220, 285), 22: (200, 285), 7: (130, 130), 8: (230, 130), 10: (240, 170)}


def _recording(tmp_path, hand_after_end, texture=True):
    """Two cameras, 90 frames: the left forearm strikes until frame 40, then moves by the given px/frame."""
    rng = np.random.default_rng(3)
    background = cv2.GaussianBlur(rng.integers(0, 255, (340, 420), np.uint8), (5, 5), 0) if texture else np.full((340, 420), 128, np.uint8)
    arm = cv2.GaussianBlur(rng.integers(0, 255, (70, 60), np.uint8), (5, 5), 0) if texture else np.full((70, 60), 128, np.uint8)
    rows, frames = ["frame_idx,camera_id,joint_idx,x,y,score"], []
    x = 60.0
    for frame in range(90):
        x += 4.0 if 25 < frame <= 40 else hand_after_end if frame > 40 else 0.0
        image = background.copy()
        left = int(round(x))
        image[125:195, left:left + 60] = arm
        frames.append(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        joints = {**JOINTS, 7: (left + 30, 135), 9: (left + 30, 175)}
        rows += [f"{frame},{camera},{joint},{px},{py},0.9" for camera in ("a", "b") for joint, (px, py) in joints.items()]
    videos = {}
    for camera in ("a", "b"):
        videos[camera] = tmp_path / f"{camera}.avi"
        writer = cv2.VideoWriter(str(videos[camera]), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (420, 340))
        for image in frames:
            writer.write(image)
        writer.release()
    csv = tmp_path / "points.csv"
    csv.write_text("\n".join(rows), encoding="utf-8")
    report = {"frame_count": 90, "fps": FPS, "segments": [{
        "movement_id": "M01", "end_frame": 80, "anchors": {"execution": 33, "fixation": 41},
        "phase_evidence": {"execution": {"side": "left"}}, "hold": {"status": "components_disagree"}}]}
    return report, videos, csv


def test_pixels_decide_between_a_stop_and_a_slow_drift(tmp_path):
    for name, speed, expected in (("still", 0.0, "held"), ("drift", 2.0, "not_held")):
        folder = tmp_path / name
        folder.mkdir()
        report, videos, csv = _recording(folder, speed)
        result = build_image_hold_report(report, videos, csv)
        [row] = result["movements"]
        assert row["status"] == expected, (name, row)
        assert row["hold_status_3d"] == "components_disagree"
        json.dumps(result, allow_nan=False)


def test_plain_cloth_is_not_read_as_stillness(tmp_path):
    report, videos, csv = _recording(tmp_path, 0.0, texture=False)
    [row] = build_image_hold_report(report, videos, csv)["movements"]
    assert row["status"] == "insufficient_evidence"
    one = build_image_hold_report(report, {"a": videos["a"]}, csv)
    assert one["movements"][0]["status"] == "insufficient_evidence"


def test_windows_run_from_the_strike_to_the_next_movement():
    segments = [{"movement_id": "M01", "end_frame": 80, "anchors": {"execution": 33, "fixation": 41},
                 "phase_evidence": {"execution": {"side": "left"}}},
                {"movement_id": "M02", "end_frame": 119, "anchors": {}}]
    [window] = hold_windows({"frame_count": 120, "fps": 60.0, "segments": segments})
    assert (window["first_frame"], window["last_frame"], window["side"], window["recording_ends"]) == (31, 80, "left", False)
    assert BODY_AND_FEET_JOINTS > max(joint for lines in PARTS.values() for line in lines for joint in line)


def test_section_explains_every_state_in_turkish():
    rows = [judge_hold(_window(), _speeds(value), FPS) for value in (0.05, 0.8, 0.33)]
    page = image_hold_section({"status": "image_hold_evidence_only", "interpretation": "Açıklama <1>", "movements": rows})
    assert "Durdu" in page and "Durmadı" in page and "Emin değil" in page and "Hareket eden: sol el." in page
    assert "Açıklama &lt;1&gt;" in page and image_hold_section(None) == ""
    assert all(row["status"] in STATUS_LABELS and row["reason"] in REASON_LABELS for row in rows)
    with pytest.raises(ScoringContractError):
        image_hold_section({"status": "other", "movements": []})

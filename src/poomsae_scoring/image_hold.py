"""Did the athlete stand still after the technique ended? Read from pixel motion.

The 3D hold test asks for hands, feet, pelvis and trunk to be slow together, but the 3D
points of a fist that stands still in the video keep moving by several millimetres per
frame, so real stops are missed. This module measures the same question in the images:
dense optical flow between consecutive frames, sampled along the skeleton in each camera.
The pose only says where to look; the motion itself comes from the pixels.

The limit, its unit (leg lengths per second) and the minimum duration are those of the 3D
test. A camera does not see motion along its own axis, so "still" needs two cameras while
"moving" needs one. Plain cloth shows no motion even when it moves: points without image
texture are left out, and the finishing hand must have been seen moving during its strike.
A result that changes when the limit is halved or raised by half is ``unclear``: that is how
far the image speed was from optical motion capture near the limit. This is separate evidence: it
changes no anchor, rule result or score.
"""
from __future__ import annotations

from collections.abc import Mapping
import html
from pathlib import Path
from typing import Any

import numpy as np

from src.frame_windows import frames_at_rate

from .contracts import ScoringContractError
from .fixation import FixationParameters

# The body parts of the 3D hold test, as lines between COCO WholeBody joints; hips are in
# the trunk. Feet run from the ankle to the big toe and the heel: trousers hide the shin.
PARTS: dict[str, tuple[tuple[int, int], ...]] = {
    "left_hand": ((7, 9),), "right_hand": ((8, 10),),
    "left_foot": ((15, 17), (15, 19)), "right_foot": ((16, 20), (16, 22)),
    "torso": ((5, 6), (5, 11), (6, 12), (11, 12)),
}
# Hands: from the outer forearm past the wrist joint to the middle of the fist.
HAND_SPAN = (0.6, 1.25)
BODY_AND_FEET_JOINTS = 23
POINTS_PER_LINE = 8
MINIMUM_POINTS = 4
MINIMUM_2D_SCORE = 0.3
# Grey-level spread of an 11 x 11 patch. Camera noise alone stays near 1-2.
MINIMUM_TEXTURE = 3.0
# Measured, not chosen: at 0.25-0.5 leg lengths/s the image speed of a hand was 0.49-1.55
# times the captured one (10th-90th percentile, 662 frames, six MADS katas; AD-079).
LIMIT_FACTORS = (0.5, 1.0, 1.5)
STRIKE_MARGIN_FRAMES = 2
MINIMUM_CAMERAS = 2


def hold_windows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """From the final strike of each movement to the start of the next movement."""
    windows = []
    for segment in report["segments"]:
        anchors = segment.get("anchors") or {}
        end_moment = anchors.get("fixation")
        if end_moment is None:
            continue
        strike_phase = next((name for name in ("punch_execution", "execution") if anchors.get(name) is not None), None)
        strike = int(end_moment) if strike_phase is None else min(int(anchors[strike_phase]), int(end_moment))
        side = ((segment.get("phase_evidence") or {}).get(strike_phase) or {}).get("side")
        windows.append({
            "movement_id": segment["movement_id"], "side": side if side in {"left", "right"} else None,
            "strike_frame": strike, "end_moment_frame": int(end_moment),
            "first_frame": max(1, strike - frames_at_rate(STRIKE_MARGIN_FRAMES, float(report["fps"]))), "last_frame": int(segment["end_frame"]),
            "end_moment": (segment.get("end_moment") or {}).get("status", "seen"),
            "recording_ends": int(segment["end_frame"]) >= int(report["frame_count"]) - 1,
        })
    return windows


def read_skeletons(keypoints_csv: Path, cameras: list[str], frame_count: int) -> dict[str, np.ndarray]:
    """Body and foot image positions per camera: [frame, joint, xy], NaN where unseen."""
    import pandas as pd

    table = pd.read_csv(keypoints_csv, usecols=["frame_idx", "camera_id", "joint_idx", "x", "y", "score"])
    table = table[(table.joint_idx < BODY_AND_FEET_JOINTS) & (table.score >= MINIMUM_2D_SCORE) & (table.frame_idx < frame_count)]
    result = {}
    for camera in cameras:
        rows = table[table.camera_id == camera]
        points = np.full((frame_count, BODY_AND_FEET_JOINTS, 2), np.nan)
        points[rows.frame_idx.values, rows.joint_idx.values] = rows[["x", "y"]].values
        result[camera] = points
    return result


def _leg_pixels(points: np.ndarray) -> float | None:
    legs = np.concatenate([
        np.linalg.norm(points[:, hip] - points[:, knee], axis=1) + np.linalg.norm(points[:, knee] - points[:, ankle], axis=1)
        for hip, knee, ankle in ((11, 13, 15), (12, 14, 16))])
    legs = legs[np.isfinite(legs)]
    return float(np.median(legs)) if legs.size and np.median(legs) > 20 else None


def _part_speed(motion: np.ndarray, grey: np.ndarray, pose: np.ndarray, part: str) -> float | None:
    """Upper-quartile pixel motion of the textured points of one body part (px/frame)."""
    span = HAND_SPAN if part.endswith("_hand") else (0.0, 1.0)
    values = []
    height, width = grey.shape
    for a, b in PARTS[part]:
        if not np.all(np.isfinite(pose[[a, b]])):
            continue
        for share in np.linspace(*span, POINTS_PER_LINE):
            x, y = np.round(pose[a] * (1 - share) + pose[b] * share).astype(int)
            if not (5 <= x < width - 5 and 5 <= y < height - 5):
                continue
            if float(grey[y - 5:y + 6, x - 5:x + 6].std()) < MINIMUM_TEXTURE:
                continue
            values.append(float(np.median(motion[y - 2:y + 3, x - 2:x + 3])))
    return float(np.percentile(values, 75)) if len(values) >= MINIMUM_POINTS else None


def measure_image_motion(
    videos: Mapping[str, Path], skeletons: Mapping[str, np.ndarray], windows: list[dict[str, Any]], fps: float,
) -> dict[str, dict[str, np.ndarray]]:
    """Speed per movement and part: [frame, camera] in leg lengths per second, NaN if not seen."""
    import cv2

    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    cameras = list(videos)
    result = {window["movement_id"]: {
        part: np.full((window["last_frame"] - window["first_frame"] + 1, len(cameras)), np.nan) for part in PARTS}
        for window in windows}
    last = max((window["last_frame"] for window in windows), default=-1)
    for index, (camera, video) in enumerate(videos.items()):
        points = skeletons[camera]
        boxes, scales = {}, {}
        for window in windows:
            block = points[window["first_frame"] - 1:window["last_frame"] + 1]
            scales[window["movement_id"]] = _leg_pixels(block)
            seen = block[np.all(np.isfinite(block), axis=2)]
            boxes[window["movement_id"]] = None if not len(seen) else (seen.min(axis=0) - 48, seen.max(axis=0) + 48)
        capture = cv2.VideoCapture(str(video))
        previous = None
        try:
            for frame in range(last + 1):  # seeking is not frame-exact in every container
                ok, image = capture.read()
                if not ok:
                    raise ScoringContractError(f"video {camera} ends before frame {frame}")
                active = next((w for w in windows if w["first_frame"] - 1 <= frame <= w["last_frame"]), None)
                grey = None if active is None else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                current = next((w for w in windows if w["first_frame"] <= frame <= w["last_frame"]), None)
                if current is not None and previous is not None:
                    movement = current["movement_id"]
                    if boxes[movement] is not None and scales[movement] is not None:
                        (x0, y0), (x1, y1) = boxes[movement]
                        x0, y0 = max(0, int(x0)), max(0, int(y0))
                        x1, y1 = min(grey.shape[1], int(x1)), min(grey.shape[0], int(y1))
                        if x1 - x0 >= 64 and y1 - y0 >= 64:
                            now = np.ascontiguousarray(grey[y0:y1, x0:x1])
                            field = flow.calc(np.ascontiguousarray(previous[y0:y1, x0:x1]), now, None)
                            motion = np.hypot(field[..., 0], field[..., 1])
                            for part in PARTS:
                                speed = _part_speed(motion, now, points[frame] - (x0, y0), part)
                                if speed is not None:
                                    result[movement][part][frame - current["first_frame"], index] = speed * fps / scales[movement]
                previous = grey
        finally:
            capture.release()
    return result


def _median3(values: np.ndarray) -> np.ndarray:
    """Centred 3-frame median; a frame that was not seen stays not seen."""
    output = np.full(len(values), np.nan)
    for index in np.flatnonzero(np.isfinite(values)):
        block = values[max(0, index - 1):index + 2]
        output[index] = np.median(block[np.isfinite(block)])
    return output


def _first_run(mask: np.ndarray, minimum: int) -> tuple[int, int] | None:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return next(((int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= minimum), None)


def judge_hold(
    window: dict[str, Any], speeds: dict[str, np.ndarray], fps: float, parameters: FixationParameters | None = None,
) -> dict[str, Any]:
    """Hold of one movement from its image speeds; see the module text for the rules."""
    params = parameters or FixationParameters()
    limit, minimum = params.maximum_speed_body_lengths_sec, max(2, int(np.ceil(params.minimum_hold_sec * fps - 1e-9)))
    first, end = window["first_frame"], window["end_moment_frame"]
    smooth = {part: np.column_stack([_median3(column) for column in values.T]) for part, values in speeds.items()}
    after = slice(end - first, None)
    observed = window["last_frame"] - end + 1
    row: dict[str, Any] = {
        "movement_id": window["movement_id"], "end_moment_frame": end, "last_frame": window["last_frame"],
        "observed_after_end_sec": round(observed / fps, 4), "status": "insufficient_evidence", "reason": None,
        "onset_frame": None, "end_frame": None, "duration_sec": None, "onset_delay_sec": None,
        "duration_range_sec": None, "moving_parts": [], "limit_leg_lengths_per_sec": limit, "minimum_hold_sec": params.minimum_hold_sec,
    }
    if window.get("end_moment", "seen") != "seen":
        return {**row, "reason": f"end_moment_{window['end_moment']}"}
    if observed < minimum:
        return {**row, "status": "too_short_to_tell", "reason": "next_movement_or_recording_end_follows_at_once"}
    hands = [f"{window['side']}_hand"] if window["side"] else ["left_hand", "right_hand"]
    strike = np.concatenate([smooth[hand][:max(1, end - first + 1)].ravel() for hand in hands])
    strike = strike[np.isfinite(strike)]
    if not strike.size or float(strike.max()) <= limit * max(LIMIT_FACTORS):
        return {**row, "reason": "finishing_hand_not_seen_moving_in_the_images"}

    def runs(factor: float, unseen_is_still: bool) -> tuple[int, int] | None:
        still = np.ones(observed, dtype=bool)
        for values in smooth.values():
            part = values[after]
            seen = np.isfinite(part)
            slow = np.all(~seen | (part <= limit * factor), axis=1)
            still &= slow if unseen_is_still else slow & (seen.sum(axis=1) >= MINIMUM_CAMERAS)
        return _first_run(still, minimum)

    found = [runs(factor, False) for factor in LIMIT_FACTORS]
    possible = [runs(factor, True) for factor in LIMIT_FACTORS]
    main = found[LIMIT_FACTORS.index(1.0)]
    if main is not None:
        row.update(onset_frame=end + main[0], end_frame=end + main[1], duration_sec=round((main[1] - main[0] + 1) / fps, 4),
                   onset_delay_sec=round(main[0] / fps, 4))
    lengths = [0.0 if run is None else (run[1] - run[0] + 1) / fps for run in found]
    row["duration_range_sec"] = [round(min(lengths), 4), round(max(lengths), 4)]
    row["moving_parts"] = [
        part for part, values in smooth.items()
        if np.any(np.isfinite(values[after])) and np.mean(np.nan_to_num(np.nanmax(np.where(np.isfinite(values[after]), values[after], -1.0), axis=1)) > limit) > 0.5]
    if all(run is not None for run in found):
        return {**row, "status": "held", "reason": "all_parts_still_in_both_cameras"}
    if any(run is None and other is not None for run, other in zip(found, possible, strict=True)):
        return {**row, "reason": "a_body_part_was_not_seen_in_both_cameras"}
    if window["recording_ends"]:
        return {**row, "status": "unclear", "reason": "recording_ends_before_a_clear_stop"}
    if all(run is None for run in found):
        return {**row, "status": "not_held", "reason": "no_common_still_interval"}
    return {**row, "status": "unclear", "reason": "result_depends_on_the_limit"}


def build_image_hold_report(
    report: dict[str, Any], videos: Mapping[str, Path], keypoints_csv: Path,
) -> dict[str, Any]:
    windows = hold_windows(report)
    fps = float(report["fps"])
    if len(videos) < MINIMUM_CAMERAS:
        speeds = {w["movement_id"]: {part: np.full((w["last_frame"] - w["first_frame"] + 1, 1), np.nan) for part in PARTS} for w in windows}
    else:
        skeletons = read_skeletons(keypoints_csv, list(videos), int(report["frame_count"]))
        speeds = measure_image_motion(videos, skeletons, windows, fps)
    by_3d = {segment["movement_id"]: (segment.get("hold") or {}).get("status") for segment in report["segments"]}
    rows = [{**judge_hold(window, speeds[window["movement_id"]], fps), "hold_status_3d": by_3d.get(window["movement_id"])}
            for window in windows]
    return {
        "schema_version": 1, "status": "image_hold_evidence_only", "frame_count": int(report["frame_count"]), "fps": fps,
        "cameras": list(videos), "method": "dis_optical_flow_along_skeleton_v1",
        "limit_factors": list(LIMIT_FACTORS), "minimum_texture_grey_levels": MINIMUM_TEXTURE,
        "parameter_origin": "engineering_defaults_not_expert_validated",
        "movements": rows, "score_effect": False, "automatic_deduction_allowed": False,
        "interpretation": (
            "Durma, bitiş anından sonra eller, ayaklar ve gövdenin iki kamerada birlikte en az "
            "0,10 saniye yavaş kalmasıdır. Piksel hareketinden ölçülür; uzman onaylı bir sınır değildir, "
            "hata veya puan anlamına gelmez."
        ),
    }


STATUS_LABELS = {
    "held": "Durdu", "not_held": "Durmadı", "unclear": "Emin değil",
    "insufficient_evidence": "Görüntü yetersiz", "too_short_to_tell": "Süre çok kısa",
}
REASON_LABELS = {
    "all_parts_still_in_both_cameras": "Eller, ayaklar ve gövde iki kamerada birlikte durdu.",
    "no_common_still_interval": "Vücudun tamamının birlikte durduğu bir aralık yok.",
    "result_depends_on_the_limit": "Sınıra yakın; fark, görüntüden hız ölçümünün payı içinde kalıyor.",
    "recording_ends_before_a_clear_stop": "Kayıt, belirgin bir durma görülmeden bitiyor.",
    "a_body_part_was_not_seen_in_both_cameras": "Vücudun bir bölümü iki kamerada birden ölçülemedi.",
    "finishing_hand_not_seen_moving_in_the_images": "Vuruşun hareketi görüntüde ölçülemedi; durma da söylenemez.",
    "end_moment_not_seen": "Tekniğin bitişi görülemedi; durma da aranmadı.",
    "end_moment_not_clear": "Tekniğin bittiği an belli değil; durma da aranmadı.",
    "next_movement_or_recording_end_follows_at_once": "Bitişten hemen sonra hareket ya da kayıt değişiyor.",
}
PART_LABELS = {"left_hand": "sol el", "right_hand": "sağ el", "left_foot": "sol ayak", "right_foot": "sağ ayak", "torso": "gövde"}


def image_hold_section(report: dict[str, Any] | None) -> str:
    """Turkish table of the image holds for the review and the quality page."""
    if report is None:
        return ""
    if report.get("status") != "image_hold_evidence_only":
        raise ScoringContractError("image hold report status is invalid")
    rows = []
    for row in report["movements"]:
        certain = row["status"] == "held"
        seconds = f"{row['duration_sec']:.2f} sn".replace(".", ",") if certain else "—"
        frames = f"{row['onset_frame']}–{row['end_frame']}" if certain else "—"
        moving = ", ".join(PART_LABELS[part] for part in row["moving_parts"])
        note = REASON_LABELS[row["reason"]] + (f" Hareket eden: {moving}." if moving and not certain else "")
        rows.append(f"<tr><td><code>{html.escape(row['movement_id'])}</code></td><td>{row['end_moment_frame']}</td>"
                    f"<td>{STATUS_LABELS[row['status']]}</td><td>{frames}</td><td>{seconds}</td><td>{html.escape(note)}</td></tr>")
    body = "".join(rows) or '<tr><td colspan="6">Otomatik hareket bulunamadı.</td></tr>'
    return f'''<section class="section" id="image-hold"><h2>Bitişten sonra durma (videodan)</h2>
      <p>{html.escape(report["interpretation"])}</p>
      <div class="metric-table-wrap"><table class="metric-table"><thead><tr><th>Hareket</th><th>Bitiş karesi</th><th>Sonuç</th>
      <th>Durduğu kareler</th><th>Süre</th><th>Açıklama</th></tr></thead><tbody>{body}</tbody></table></div></section>'''

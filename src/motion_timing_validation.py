"""Compare technique timing with optical motion capture: strike ends and stops.

Motion capture is the only reference here that does not come from this program or from a
person who had seen its result. Its joint positions are not used: the MADS joint centres
lie centimetres off the body and its thighs change length by a third. The *timing* of the
hands is robust to such an offset, so two questions are asked on the same recording:

* when does a hand fall below the completion fraction of its strike peak, and
* does the body stand still after the technique ended (against ``image_hold``)?

The offset between the video clock and the capture clock is read from the knee angles,
never from the hands, so an error of the hand timing cannot hide in it.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.data_structures import COCO_BODY_JOINT_NAMES
from src.poomsae_scoring.fixation import FixationParameters
from src.poomsae_scoring.image_hold import _first_run, _median3, judge_hold, measure_image_motion, read_skeletons

LIMBS = {f"{side}_{part}": COCO_BODY_JOINT_NAMES.index(f"{side}_{part}")
         for side in ("left", "right") for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")}
STILL_JOINTS = tuple(LIMBS[f"{side}_{part}"] for side in ("left", "right") for part in ("shoulder", "wrist", "hip", "ankle"))
# A strike: a local speed peak within +-PEAK_RADIUS_SEC, in leg lengths per second.
MINIMUM_STRIKE_SPEED = 1.5
PEAK_RADIUS_SEC = 0.1
SEARCH_SEC = 1.3
MAXIMUM_CLOCK_OFFSET_SEC = 0.3
MINIMUM_CLOCK_CORRELATION = 0.9
# The capture is far less noisy than the images; a stop this close to the limit is still no reference.
CAPTURE_LIMIT_FACTORS = (0.8, 1.0, 1.2)


def reference_wholebody(points: np.ndarray, names: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    """Place the captured joints in a [t, 133, 3] array; the head stands for the face joints."""
    result = np.full((len(points), 133, 3), np.nan)
    for name, joint in LIMBS.items():
        result[:, joint] = points[:, names.index(name)]
    if "head" in names:
        result[:, :5] = points[:, [names.index("head")]]
    valid = np.all(np.isfinite(result), axis=2)
    return result, {"reliability_valid_mask": valid, "used_cameras": np.where(valid, 3, 0),
                    "reprojection_error": np.zeros(valid.shape), "inference_stride": 1}


def _knee_angles(points: np.ndarray) -> list[np.ndarray]:
    rows = []
    for side in ("left", "right"):
        hip, knee, ankle = (points[:, LIMBS[f"{side}_{part}"]] for part in ("hip", "knee", "ankle"))
        a, b = hip - knee, ankle - knee
        with np.errstate(invalid="ignore", divide="ignore"):
            cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        rows.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return rows


def clock_offset_frames(system: np.ndarray, reference: np.ndarray, fps: float) -> dict[str, Any]:
    """How many frames later the same knee motion appears in the system than in the capture."""
    reach = max(1, int(round(MAXIMUM_CLOCK_OFFSET_SEC * fps)))
    offsets, correlations = [], []
    for first, second in zip(_knee_angles(system), _knee_angles(reference), strict=True):
        scores = []
        for shift in range(-reach, reach + 1):
            a = first[max(0, shift):len(first) + min(0, shift)]
            b = second[max(0, -shift):len(second) - max(0, shift)]
            known = np.isfinite(a) & np.isfinite(b)
            usable = known.sum() >= fps and np.std(a[known]) > 0 and np.std(b[known]) > 0
            scores.append(float(np.corrcoef(a[known], b[known])[0, 1]) if usable else -1.0)
        best = int(np.argmax(scores))
        offset = float(best - reach)
        if 0 < best < 2 * reach:
            left, middle, right = scores[best - 1:best + 2]
            curve = left - 2 * middle + right
            offset += 0.0 if curve == 0 else 0.5 * (left - right) / curve
        inside = 0 < best < 2 * reach
        if inside and scores[best] >= MINIMUM_CLOCK_CORRELATION:
            offsets.append(offset)
            correlations.append(scores[best])
    if not offsets:
        return {"status": "not_found", "frames": None, "correlation": None}
    return {"status": "found", "frames": float(np.mean(offsets)), "correlation": float(np.min(correlations)),
            "per_knee_frames": [round(value, 3) for value in offsets]}


def strike_end(speed: np.ndarray, peak: int, fraction: float, reach: int) -> tuple[float | None, str]:
    """Sub-frame moment at which the hand falls to ``fraction`` of its peak."""
    limit = fraction * speed[peak]
    for frame in range(peak + 1, min(len(speed), peak + reach + 1)):
        if not np.isfinite(speed[frame]):
            return None, "hand_lost"
        if speed[frame] > speed[peak] * 1.02:
            return None, "faster_strike_follows"
        if speed[frame] <= limit:
            before = speed[frame - 1]
            return frame - 1 + float((before - limit) / (before - speed[frame])), "read"
    return None, "no_slowdown"


def compare_strike_ends(system: dict[str, Any], reference: dict[str, Any], offset: float, fps: float) -> list[dict[str, Any]]:
    """One row per captured hand strike; both arguments come from ``prepare_fixation_signals``."""
    fraction = float(FixationParameters().completion_peak_fraction)
    radius, reach = max(1, int(round(PEAK_RADIUS_SEC * fps))), int(round(SEARCH_SEC * fps))
    rows = []
    for hand in ("left_hand", "right_hand"):
        truth = reference["hand_observations"][hand]["absolute"]
        speed = system["hand_observations"][hand]["absolute"]
        for peak in range(radius, len(truth) - radius):
            block = truth[peak - radius:peak + radius + 1]
            if not np.all(np.isfinite(block)) or truth[peak] < MINIMUM_STRIKE_SPEED or truth[peak] < block.max():
                continue
            end, reason = strike_end(truth, peak, fraction, reach)
            if end is None:
                continue  # the capture itself does not show where this strike ends
            row = {"hand": hand, "capture_peak_frame": peak, "capture_end_frame": round(end, 3),
                   "capture_peak_speed": round(float(truth[peak]), 3), "error_ms": None, "status": "hand_not_seen_at_strike"}
            centre = int(round(peak + offset))
            low, high = max(0, centre - radius), min(len(speed), centre + radius + 1)
            if low < high and np.any(np.isfinite(speed[low:high])):
                own = low + int(np.nanargmax(speed[low:high]))
                found, reason = strike_end(speed, own, fraction, reach)
                row["status"] = reason
                if found is not None:
                    row["error_ms"] = round((found - end - offset) * 1000 / fps, 1)
            rows.append(row)
    return rows


def captured_stop(reference: dict[str, Any], points: np.ndarray, first: int, last: int, fps: float) -> dict[str, Any]:
    """Did hands, feet, hips and shoulders stay slow together? ``unknown`` when a lost marker decides it."""
    params = FixationParameters()
    minimum = max(2, int(np.ceil(params.minimum_hold_sec * fps - 1e-9)))
    speeds = [_median3(np.r_[np.nan, np.linalg.norm(np.diff(points[:, joint], axis=0), axis=1) * fps / reference["body_scale_m"]])
              for joint in STILL_JOINTS]
    block = np.stack(speeds)[:, max(0, first):last + 1]
    if block.shape[1] < minimum:
        return {"status": "too_short_to_tell", "duration_sec": None}
    def runs(factor: float, lost_is_still: bool) -> tuple[int, int] | None:
        limit = params.maximum_speed_body_lengths_sec * factor
        return _first_run(np.all(np.where(np.isfinite(block), block <= limit, lost_is_still), axis=0), minimum)
    found, possible = ([runs(factor, lost) is not None for factor in CAPTURE_LIMIT_FACTORS] for lost in (False, True))
    if found != possible:
        return {"status": "unknown", "duration_sec": None}
    status = "held" if all(found) else "not_held" if not any(found) else "unclear"
    run = runs(1.0, False)
    return {"status": status, "duration_sec": None if run is None else round((run[1] - run[0] + 1) / fps, 3)}


def compare_stops(
    detection: dict[str, Any], reference: dict[str, Any], reference_points: np.ndarray, offset: float, fps: float,
    videos: Mapping[str, Path], keypoints_csv: Path,
) -> list[dict[str, Any]]:
    """The image stop after every detected technique end against the captured one."""
    episodes, count = detection["candidate_episodes"], len(reference_points)
    windows = []
    for index, (episode, evidence) in enumerate(zip(episodes, detection["fixation_candidates"], strict=True)):
        end = evidence["technique_completion"]["frame"]
        last = int(episodes[index + 1]["start_frame"]) - 1 if index + 1 < len(episodes) else count - 1
        if end is None or last <= int(end):
            continue
        strike = min(int(episode["peak_frame"]), int(end))
        windows.append({"movement_id": f"episode_{index:02d}", "side": None, "strike_frame": strike, "end_moment_frame": int(end),
                        "first_frame": max(1, strike - 2), "last_frame": last, "recording_ends": last >= count - 1,
                        "hold_3d": evidence["status"]})
    speeds = measure_image_motion(videos, read_skeletons(keypoints_csv, list(videos), count), windows, fps)
    shift = int(round(offset))
    rows = []
    for window in windows:
        image = judge_hold(window, speeds[window["movement_id"]], fps)
        truth = captured_stop(reference, reference_points, window["end_moment_frame"] - shift, window["last_frame"] - shift, fps)
        rows.append({"episode": window["movement_id"], "end_moment_frame": window["end_moment_frame"], "capture": truth["status"],
                     "capture_duration_sec": truth["duration_sec"], "image": image["status"], "image_duration_sec": image["duration_sec"],
                     "image_reason": image["reason"], "points_3d": window["hold_3d"]})
    return rows


def summarize_strikes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    errors = np.asarray([row["error_ms"] for row in rows if row["error_ms"] is not None], dtype=float)
    summary: dict[str, Any] = {"captured_strikes": len(rows), "read": int(errors.size),
                               "not_read": dict(Counter(row["status"] for row in rows if row["error_ms"] is None))}
    if errors.size:
        size = np.abs(errors)
        summary.update(median_error_ms=round(float(np.median(errors)), 1), median_absolute_error_ms=round(float(np.median(size)), 1),
                       p90_absolute_error_ms=round(float(np.percentile(size, 90)), 1), maximum_absolute_error_ms=round(float(size.max()), 1),
                       within_50_ms=round(float(np.mean(size <= 50)), 3), within_83_ms=round(float(np.mean(size <= 1000 * 5 / 60)), 3))
    return summary


def summarize_stops(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clear = {"held", "not_held"}
    decided = [row for row in rows if row["capture"] in clear and row["image"] in clear]
    return {
        "techniques": len(rows), "both_clear": len(decided), "agree": sum(row["capture"] == row["image"] for row in decided),
        "false_stop": sum(row["image"] == "held" and row["capture"] == "not_held" for row in rows),
        "missed_stop": sum(row["image"] == "not_held" and row["capture"] == "held" for row in rows),
        "table": {f"capture_{first}__image_{second}": number
                  for (first, second), number in sorted(Counter((row["capture"], row["image"]) for row in rows).items())},
        "points_3d_found_of_captured_stops": [sum(row["points_3d"] == "hold_observed" for row in rows if row["capture"] == "held"),
                                              sum(row["capture"] == "held" for row in rows)],
    }

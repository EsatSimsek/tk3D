"""Label-free movement boundaries, phase onsets and sequence identity.

Every phase anchor is the onset of a named physical event, measured on the
quality-gated speed signals of ``prepare_fixation_signals``:

* preparation / movement start: the whole-body motion leaves its valley between
  two techniques (first frame of the final rise to the movement's motion peak);
* turn: the pelvis yaw rotation burst begins;
* step: the speed burst of the foot that changes position begins;
* weight transfer: the stepping foot has landed and the turn has ended; without a
  measured landing, the hip-midpoint translation burst after the turn begins (the
  midpoint does not move when the pelvis only rotates);
* kick, its highest point, rechamber and landing: read from the kicking ankle's height;
* execution: the active hand's final strike/block is at its fastest (pelvis-relative
  speed peak of its final acceleration). The rules read the technique here, while it
  is being executed; the start of that acceleration is kept as evidence;
* fixation: the technique completion (see ``fixation.technique_completion``).

"Onset" is found in two steps: the burst is located where it crosses
``ONSET_RISE_FRACTION`` of the rise from the preceding minimum to its peak (robust
to noise), then followed back down its monotonic rise to where it leaves the
baseline (``BASELINE_FRACTION`` of the rise). A small preparatory motion that
flows into a large one therefore starts the phase, instead of the moment the
large motion becomes dominant. Both fractions are engineering defaults fixed
before comparing with any label; they are not fitted to the reference timeline.

The movement identity is found without labels: ``align_sequence`` maps the motion parts
onto the PoomsaeSpec in order, by three cues at each technique completion: the heading,
the front foot and the finishing hand. Whether a movement was performed at all also reads
kicks, the hand's final height and the pace of the motion. The heading is relative to the
ready stance before the first movement, not to the previous movement: blocks and punches
twist the torso in opposite directions (about 15-30 degrees), which a
movement-to-movement change would add up.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.frame_windows import REFERENCE_FPS, frames_at_rate, odd_window_at_rate, radius_at_rate

ONSET_RISE_FRACTION = 0.25
BASELINE_FRACTION = 0.05
# Search this far before the first movement's motion peak for its start valley.
FIRST_MOVEMENT_SEARCH_SEC = 1.5
# A heading change within this many degrees of the spec change matches; the spec
# changes are multiples of 90 degrees, so a match is unambiguous.
DIRECTION_MATCH_TOLERANCE_DEG = 45.0
# Every ``..._FRAMES`` below is written for 60 frames per second and read as the same time.
HEADING_WINDOW_FRAMES = 3
_DIRECTION_ANGLES = {"initial_forward": 0.0, "initial_left": 90.0, "initial_backward": 180.0, "initial_right": -90.0}


def rise_onset(values: np.ndarray, low: int, high: int, fraction: float = ONSET_RISE_FRACTION) -> dict[str, Any] | None:
    """Onset of the largest burst in ``values[low..high]``.

    The burst is located where it crosses ``fraction`` of its rise; its onset is the
    first frame of the contiguous run, ending at that crossing, that stays above the
    baseline floor (``BASELINE_FRACTION`` of the rise or ``NOISE_MULTIPLIER`` times
    the baseline noise, whichever is larger). An unsupported (NaN) sample ends the
    run, so a gap never extends a burst.
    """
    low, high = max(0, int(low)), min(len(values) - 1, int(high))
    if high <= low:
        return None
    window = values[low:high + 1]
    if not np.any(np.isfinite(window)):
        return None
    peak = low + int(np.nanargmax(window))
    floor_info = _baseline(values, low, peak, fraction)
    if floor_info is None:
        return None
    base, rise, threshold, floor = floor_info
    crossing = peak
    while crossing - 1 >= low and np.isfinite(values[crossing - 1]) and values[crossing - 1] >= threshold:
        crossing -= 1
    onset = crossing
    while onset - 1 >= low and np.isfinite(values[onset - 1]) and values[onset - 1] > floor:
        onset -= 1
    return {"onset_frame": int(onset), "crossing_frame": int(crossing), "peak_frame": int(peak), "base": base,
            "peak": float(values[peak]), "threshold": float(threshold), "floor": float(floor)}


NOISE_MULTIPLIER = 3.0
SUSTAINED_FRAMES = 3


def _baseline(values: np.ndarray, low: int, peak: int, fraction: float) -> tuple[float, float, float, float] | None:
    before = values[low:peak + 1]
    if not np.any(np.isfinite(before)):
        return None
    base = float(np.nanmin(before))
    rise = float(values[peak]) - base
    if not np.isfinite(rise) or rise <= 1e-9:
        return None
    threshold = base + fraction * rise
    # The floor is measured from the typical quiet level (median), not from the
    # single lowest sample, which noise pushes below the baseline.
    quiet = before[np.isfinite(before) & (before <= threshold)]
    level = float(np.median(quiet)) if quiet.size >= 5 else base
    noise = 1.4826 * float(np.median(np.abs(quiet - level))) if quiet.size >= 5 else 0.0
    floor = min(level + max(BASELINE_FRACTION * rise, NOISE_MULTIPLIER * noise), base + 0.5 * (threshold - base))
    return base, rise, threshold, max(floor, base + BASELINE_FRACTION * rise)


FINAL_PEAK_FRACTION = 0.5


def final_strike(values: np.ndarray, low: int, high: int) -> dict[str, Any] | None:
    """The last significant speed peak before ``high`` and the acceleration into it.

    A technique ends with its strike or block; the chambering before it can be as
    fast or faster (a block chambered at the opposite shoulder), so the largest peak
    is not the strike. The strike is the last local maximum reaching
    ``FINAL_PEAK_FRACTION`` of the window maximum.
    """
    low, high = max(0, int(low)), min(len(values) - 1, int(high))
    if high <= low or not np.any(np.isfinite(values[low:high + 1])):
        return None
    top = float(np.nanmax(values[low:high + 1]))
    peak = None
    for frame in range(high, low - 1, -1):
        value = values[frame]
        if not np.isfinite(value) or value < FINAL_PEAK_FRACTION * top:
            continue
        left = values[frame - 1] if frame - 1 >= low else -np.inf
        right = values[frame + 1] if frame + 1 <= high else -np.inf
        if (not np.isfinite(left) or value >= left) and (not np.isfinite(right) or value >= right):
            peak = frame
            break
    if peak is None:
        return None
    # A ripple on the decay can be a local maximum: climb to the burst's summit.
    while peak - 1 >= low and np.isfinite(values[peak - 1]) and values[peak - 1] >= values[peak]:
        peak -= 1
    onset = peak
    while onset - 1 >= low and np.isfinite(values[onset - 1]) and values[onset - 1] < values[onset]:
        onset -= 1
    return {"onset_frame": int(onset), "peak_frame": int(peak), "onset_value": float(values[onset]),
            "peak": float(values[peak])}


def centered_median(values: np.ndarray, window: int) -> np.ndarray:
    """Centred running median over supported samples only (no lag)."""
    half = window // 2
    result = np.full(len(values), np.nan)
    for index in range(len(values)):
        block = values[max(0, index - half):index + half + 1]
        block = block[np.isfinite(block)]
        if block.size and np.isfinite(values[index]):
            result[index] = float(np.median(block))
    return result


def heading_deg(points: np.ndarray, frame: int, fps: float = REFERENCE_FPS) -> float | None:
    """Body facing (yaw, degrees, counter-clockwise from +y) around ``frame``.

    Facing = up x (right - left) of the shoulders, from the anatomical labels only,
    or of the hips when the shoulders are not supported; the median over a few
    frames resists a single bad frame.
    """
    for left_joint, right_joint in ((5, 6), (11, 12)):
        value = _line_heading(points, frame, left_joint, right_joint, fps)
        if value is not None:
            return value
    return None


def _line_heading(points: np.ndarray, frame: int, left_joint: int, right_joint: int, fps: float) -> float | None:
    rows = []
    radius = radius_at_rate(HEADING_WINDOW_FRAMES, fps)
    for index in range(max(0, frame - radius), min(len(points), frame + radius + 1)):
        left, right = points[index, left_joint], points[index, right_joint]
        if not (np.all(np.isfinite(left)) and np.all(np.isfinite(right))):
            continue
        lateral = right - left
        facing = np.cross(np.asarray([0.0, 0.0, 1.0]), lateral)
        if np.hypot(facing[0], facing[1]) > 1e-6:
            rows.append(np.degrees(np.arctan2(-facing[0], facing[1])))
    if len(rows) < 2:
        return None
    radians = np.radians(rows)
    return float(np.degrees(np.arctan2(np.median(np.sin(radians)), np.median(np.cos(radians)))))


def signed_turn(first: float | None, second: float | None) -> float | None:
    if first is None or second is None:
        return None
    return float((second - first + 180.0) % 360.0 - 180.0)


def direction_check(measured: float | None, expected: float | None) -> dict[str, Any]:
    if measured is None or expected is None:
        return {"status": "not_measurable", "measured_heading_from_ready_deg": measured, "expected_heading_from_ready_deg": expected, "error_deg": None}
    error = abs((measured - expected + 180.0) % 360.0 - 180.0)
    return {
        "status": "match" if error <= DIRECTION_MATCH_TOLERANCE_DEG else "mismatch",
        "measured_heading_from_ready_deg": round(measured, 3), "expected_heading_from_ready_deg": expected, "error_deg": round(error, 3),
    }


def movement_start(energy: np.ndarray, low: int, peak: int, fps: float = REFERENCE_FPS) -> dict[str, Any] | None:
    """First sustained departure from the stillest frame in ``[low, peak]``.

    A movement often begins with a small chambering motion that pauses before the
    main technique; the start is the first time the whole-body motion leaves the
    valley's baseline for ``SUSTAINED_FRAMES`` frames, not the rise of the largest
    burst.
    """
    low, peak = max(0, int(low)), int(peak)
    if peak <= low or not np.any(np.isfinite(energy[low:peak + 1])):
        return None
    valley = low + int(np.nanargmin(energy[low:peak + 1]))
    floor_info = _baseline(energy, valley, peak, ONSET_RISE_FRACTION)
    if floor_info is None:
        return None
    base, rise, threshold, floor = floor_info
    sustained = frames_at_rate(SUSTAINED_FRAMES, fps, minimum=2)
    for frame in range(valley, peak + 1):
        block = energy[frame:frame + sustained]
        if len(block) == sustained and np.all(np.isfinite(block)) and np.all(block > floor):
            return {"onset_frame": int(frame), "peak_frame": int(peak), "valley_frame": valley, "base": base,
                    "floor": float(floor), "method": "whole_body_first_sustained_departure_from_valley"}
    return None


# The speeds are read over this many frames around each frame when the phases are placed.
PHASE_WINDOW_FRAMES = 7


def _signal_fps(signals: dict[str, Any]) -> float:
    times = np.asarray(signals["times"], dtype=float)
    return REFERENCE_FPS if len(times) < 2 else float((len(times) - 1) / (times[-1] - times[0]))


def phase_anchors(
    signals: dict[str, Any],
    points: np.ndarray,
    movement: dict[str, Any],
    *,
    start: int,
    fixation: int,
    end: int | None = None,
    active_end: int | None = None,
) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    """Frame of every spec phase of one movement, in spec order, fixation included.

    ``fixation`` is the episode's technique completion. When the final hand technique
    is found after it (a punch after a kick, or a completion caught on an earlier
    deceleration), the completion is measured again after that technique.

    ``active_end`` is the end of the motion episode. When the finishing hand strikes
    again inside it after ``fixation``, the hands had only slowed down between the
    chamber and the strike. Only the hand that finishes the technique is asked: the
    reaction hand jitters after the end.
    """
    end = fixation if end is None else int(end)
    phases = list(movement["phases"])
    fps = _signal_fps(signals)
    window = odd_window_at_rate(PHASE_WINDOW_FRAMES, fps)
    # Every phase lies before the technique completion; motion after it belongs to
    # the hold or to the next movement.
    bound = fixation
    side = _technique_side(movement, final=True)
    if side is not None and active_end is not None and int(active_end) > fixation:
        late = final_strike(centered_median(signals["hand_observations"][f"{side}_hand"]["body_frame"], window),
                            start, min(int(active_end), end))
        if late is not None and int(late["peak_frame"]) > fixation and int(late["onset_frame"]) >= fixation:
            bound = int(late["peak_frame"])
    found_rows: dict[str, dict[str, Any] | None] = {}
    turn_end = None
    for phase in phases:
        found: dict[str, Any] | None = None
        if phase == "preparation":
            found = {"onset_frame": start, "method": "movement_start"}
        elif phase == "turn":
            rotation = centered_median(signals["channels"]["pelvis_rotation"], window)
            found = rise_onset(rotation, start, bound)
            if found is not None:
                turn_end = int(found["peak_frame"])
                while turn_end < bound and np.isfinite(rotation[turn_end]) and rotation[turn_end] > found["threshold"]:
                    turn_end += 1
                found.update(method="pelvis_yaw_rotation_onset", turn_end_frame=turn_end)
        elif phase == "step":
            foot = _moving_foot(points, start, bound, fps)
            found = None if foot is None else rise_onset(
                centered_median(signals["foot_observations"][f"{foot}_foot"], window), start, bound)
            if found is not None:
                found.update(method="moving_foot_speed_onset", foot=foot)
        elif phase == "weight_transfer":
            # The weight moves onto the new front leg once the stepping foot has landed
            # (and the turn has ended): the pelvis keeps travelling over the planted
            # foot. Without a step, the onset of the hip-midpoint translation.
            low = turn_end if turn_end is not None else start
            foot = _moving_foot(points, start, bound, fps)
            landing = None if foot is None else _burst_end(
                centered_median(signals["foot_observations"][f"{foot}_foot"], window), start, bound)
            if landing is not None:
                found = {"onset_frame": max(int(landing), low), "peak_frame": int(landing),
                         "method": "stepping_foot_landed_after_turn", "foot": foot}
            else:
                found = rise_onset(centered_median(signals["foot_observations"]["pelvis_centre"], window), low, bound)
                if found is not None:
                    found["method"] = "hip_midpoint_translation_onset_after_turn"
        elif phase in {"kick_execution", "kick_apex", "rechamber", "landing"}:
            found = _kick_phase(phase, points, movement, found_rows, start=start, end=end, window=window, fps=fps)
        elif phase in {"execution", "punch_execution"}:
            side = _technique_side(movement, final=True)
            low = max([row["frame"] for key, row in found_rows.items()
                       if not key.startswith("_") and row is not None and "frame" in row] + [start])
            found = None if side is None else final_strike(
                centered_median(signals["hand_observations"][f"{side}_hand"]["body_frame"], window), low, bound)
            if found is not None:
                found.update(method="active_hand_final_acceleration_peak", side=side,
                             acceleration_onset_frame=found["onset_frame"], onset_frame=found["peak_frame"])
        elif phase == "fixation":
            continue
        if found is not None:
            found["frame"] = int(found["onset_frame"])
        found_rows[phase] = found

    # The technique ends after its final strike: measure the completion again when the
    # strike was found after the episode's completion estimate.
    final = next((found_rows[name] for name in ("punch_execution", "execution") if found_rows.get(name)), None)
    fixation_row: dict[str, Any] = {"onset_frame": int(fixation), "method": "both_hands_decelerated_below_peak_fraction"}
    if final is not None and int(final["peak_frame"]) >= int(fixation):
        completion = _completion_after(signals, int(final["acceleration_onset_frame"]), int(final["peak_frame"]), end)
        if completion is not None:
            fixation_row = {"onset_frame": completion, "method": "technique_completion_after_final_strike"}
    fixation_frame = int(min(max(fixation_row["onset_frame"], start), end))
    found_rows["fixation"] = {**fixation_row, "frame": fixation_frame}

    anchors: dict[str, int] = {}
    evidence: dict[str, dict[str, Any]] = {}
    previous = start
    for phase in phases:
        found = found_rows.get(phase)
        if found is None:
            evidence[phase] = {"status": "not_observed", "method": None}
            continue
        frame = int(found["frame"])
        status = "observed"
        upper = fixation_frame if phase != "fixation" else end
        if frame < previous or frame > upper:
            frame = int(min(max(frame, previous), upper))
            status = "clamped_to_phase_order"
        anchors[phase] = frame
        previous = frame
        evidence[phase] = {**{key: _plain(value) for key, value in found.items()}, "status": status, "frame": frame}
    return anchors, evidence


# Frames a hand may be unseen without hiding a technique's end.
MAX_UNSEEN_END_FRAMES = 2


def end_moment_evidence(
    signals: dict[str, Any], points: np.ndarray, side: str | None, *,
    start: int, fixation: int, end: int, slowdown_observed: bool,
) -> dict[str, Any]:
    """Whether the finishing hand was seen while it came to its end.

    An end moment found among lost points can be tens of frames wrong. It counts as seen
    when both hands were observed slowing down, the finishing hand was seen between its
    last fast frame and the end, and it did not travel during a later unseen gap (the
    real strike would then be hidden in that gap).
    """
    result: dict[str, Any] = {"status": "seen", "reason": None, "hand": side, "last_fast_frame": None}
    if not slowdown_observed:
        # Hands in view that never slow down are no lost points: the end is not clear, and that is what is said.
        speeds = [signals["hand_observations"][f"{hand}_hand"]["absolute"][start:end + 1] for hand in ("left", "right")]
        in_view = all(int((~np.isfinite(speed)).sum()) <= frames_at_rate(MAX_UNSEEN_END_FRAMES, _signal_fps(signals)) for speed in speeds)
        return {**result, "status": "not_clear" if in_view else "not_seen", "reason": "slowdown_not_observed"}
    if side is None:
        return result
    speed = signals["hand_observations"][f"{side}_hand"]["absolute"]
    seen = np.isfinite(speed)
    if not np.any(seen[start:fixation + 1]):
        return {**result, "status": "not_seen", "reason": "finishing_hand_not_seen"}
    top = float(np.nanmax(speed[start:fixation + 1]))
    fast = int(start + np.flatnonzero(np.nan_to_num(speed[start:fixation + 1], nan=-1.0) >= FINAL_PEAK_FRACTION * top)[-1])
    result["last_fast_frame"] = fast
    unseen_allowed = frames_at_rate(MAX_UNSEEN_END_FRAMES, _signal_fps(signals))
    if int((~seen[fast:fixation + 1]).sum()) > unseen_allowed:
        return {**result, "status": "not_seen", "reason": "finishing_hand_lost_at_the_end"}
    limit = float(signals["parameters"]["completion_peak_fraction"]) * top
    scale, times, wrist = signals["body_scale_m"], signals["times"], points[:, 9 if side == "left" else 10]
    known = fixation + np.flatnonzero(np.all(np.isfinite(wrist[fixation:end + 1]), axis=1))
    for before, after in zip(known, known[1:], strict=False):
        if after - before - 1 > unseen_allowed and scale:
            travel = float(np.linalg.norm(wrist[after] - wrist[before])) / scale / float(times[after] - times[before])
            if travel > limit:
                return {**result, "status": "not_seen", "reason": "finishing_hand_moved_while_unseen"}
    return result


# The end is also read where the hands fall to these fractions of their peak (the rules use 0.35).
END_RANGE_FRACTIONS = (0.25, 0.50)
# A rule reads 5 frames around the end and repeats that 4 frames earlier and later, at 60 fps.
END_RANGE_LIMIT_SEC = 0.15


def end_moment_range(
    signals: dict[str, Any], points: np.ndarray, movement: dict[str, Any], *,
    episode_start: int, episode_end: int, search_end: int, start: int, fixation: int, end: int,
) -> dict[str, Any]:
    """How far the end moves when the slowdown is read a little earlier or later.

    Hands that slow down without stopping and speed up again come close to the limit
    twice, and a small error decides which slowdown is taken. Against motion capture 24 %
    of such ends were outside the rules' window, of the others 5 % (AD-080). It moves no anchor;
    a rule calls something an error there only when it stands at every one of these ends (AD-107).
    """
    from dataclasses import asdict, replace

    from src.poomsae_scoring.fixation import FixationParameters, technique_completion

    frames = [int(fixation)]
    for fraction in END_RANGE_FRACTIONS:
        params = replace(FixationParameters(**signals["parameters"]), completion_peak_fraction=fraction)
        varied = {**signals, "parameters": asdict(params)}
        found = technique_completion(varied, int(episode_start), int(episode_end), int(search_end), params)["frame"]
        # Never that slow before the next movement: the end can lie anywhere up to there.
        found = end if found is None else min(max(int(found), start), end)
        anchors, _evidence = phase_anchors(varied, points, movement, start=start, fixation=found, end=end, active_end=int(episode_end))
        frames.append(int(anchors.get("fixation", found)))
    times = signals["times"]
    apart = max(float(times[max(frames)] - times[fixation]), float(times[fixation] - times[min(frames)]))
    return {"earliest_frame": min(frames), "latest_frame": max(frames), "limit_sec": END_RANGE_LIMIT_SEC,
            "timing": "uncertain" if apart > END_RANGE_LIMIT_SEC + 1e-9 else "clear"}


def _completion_after(signals: dict[str, Any], onset: int, peak: int, end: int) -> int | None:
    from src.poomsae_scoring.fixation import FixationParameters, technique_completion

    params = FixationParameters(**signals["parameters"])
    row = technique_completion(signals, int(onset), int(max(peak, onset + 1)), int(end), params)
    return None if row["frame"] is None else int(row["frame"])


LANDING_HEIGHT_TOLERANCE_M = 0.03


def _kick_phase(
    phase: str,
    points: np.ndarray,
    movement: dict[str, Any],
    found_rows: dict[str, dict[str, Any] | None],
    *,
    start: int,
    end: int,
    window: int,
    fps: float,
) -> dict[str, Any] | None:
    """Kick events from the kicking ankle's height above its standing height.

    kick_execution: the ankle leaves the floor on the rise to its highest point;
    kick_apex: the highest point; rechamber: the ankle has come down
    ``KICK_RECHAMBER_FRACTION`` of the way from the apex (the leg is pulled back);
    landing: the ankle is back within ``LANDING_HEIGHT_TOLERANCE_M`` of the floor.
    """
    side = next((item.get("side") for item in movement.get("techniques") or [] if item.get("technique_id") == "ap_chagi"), None)
    if side not in {"left", "right"}:
        return None
    events = found_rows.get("_kick_events")
    if events is None:
        events = _kick_events(points, 15 if side == "left" else 16, start, end, window, fps)
        found_rows["_kick_events"] = events
    row = events.get(phase)
    return None if row is None else {**row, "side": side}


KICK_RECHAMBER_FRACTION = 0.10


def _kick_events(points: np.ndarray, joint: int, start: int, end: int, window: int, fps: float) -> dict[str, Any]:
    height = centered_median(points[:, joint, 2], window)
    span = height[start:end + 1]
    radius, down = radius_at_rate(3, fps), frames_at_rate(4, fps, minimum=2)
    before = height[max(0, start - radius):start + radius + 1]
    if not np.any(np.isfinite(span)) or not np.any(np.isfinite(before)):
        return {}
    standing = float(np.nanmedian(before))
    apex = start + int(np.nanargmax(span))
    lifted = standing + LANDING_HEIGHT_TOLERANCE_M
    if not height[apex] > lifted + 0.05:
        return {}
    lift = apex
    while lift - 1 >= start and np.isfinite(height[lift - 1]) and height[lift - 1] > lifted:
        lift -= 1
    drop = height[apex] - KICK_RECHAMBER_FRACTION * (height[apex] - standing)
    rechamber = next((frame for frame in range(apex, end + 1) if np.isfinite(height[frame]) and height[frame] <= drop), None)
    landing = next((frame for frame in range(apex, end - down + 2)
                    if np.all(np.isfinite(height[frame:frame + down])) and np.all(height[frame:frame + down] <= lifted)), None)
    common = {"standing_height_m": standing, "apex_height_m": float(height[apex])}
    events: dict[str, Any] = {
        "kick_execution": {"onset_frame": lift, "peak_frame": apex, "method": "kicking_ankle_leaves_floor", **common},
        "kick_apex": {"onset_frame": apex, "peak_frame": apex, "method": "kicking_ankle_highest_point", **common},
    }
    if rechamber is not None:
        events["rechamber"] = {"onset_frame": rechamber, "peak_frame": apex, "method": "kicking_ankle_starts_down", **common}
    if landing is not None:
        events["landing"] = {"onset_frame": landing, "peak_frame": landing, "method": "kicking_ankle_back_on_floor", **common}
    return events


def _burst_end(values: np.ndarray, low: int, high: int) -> int | None:
    """First frame after the largest burst's peak where it falls back below its onset threshold."""
    found = rise_onset(values, low, high)
    if found is None:
        return None
    for frame in range(int(found["peak_frame"]), int(high) + 1):
        if np.isfinite(values[frame]) and values[frame] < found["threshold"]:
            return frame
    return None


def _moving_foot(points: np.ndarray, start: int, end: int, fps: float) -> str | None:
    """The foot whose ankle moved further horizontally between start and end."""
    moved = {}
    for side, joint in (("left", 15), ("right", 16)):
        first = _median_point(points, joint, start, fps)
        last = _median_point(points, joint, end, fps)
        if first is not None and last is not None:
            moved[side] = float(np.hypot(*(last - first)[:2]))
    return max(moved, key=moved.get) if moved else None


def _median_point(points: np.ndarray, joint: int, frame: int, fps: float = REFERENCE_FPS) -> np.ndarray | None:
    radius = radius_at_rate(HEADING_WINDOW_FRAMES, fps)
    block = points[max(0, frame - radius):frame + radius + 1, joint]
    block = block[np.all(np.isfinite(block), axis=1)]
    return None if len(block) < 2 else np.median(block, axis=0)


def _technique_side(movement: dict[str, Any], *, final: bool = False) -> str | None:
    """Side of the hand technique (the last one when ``final``); kicks and kihap excluded."""
    techniques = [item for item in movement.get("techniques") or []
                  if item.get("technique_id") not in {"ap_chagi", "kihap"} and item.get("side") in {"left", "right"}]
    if not techniques:
        return None
    return (techniques[-1] if final else techniques[0])["side"]


def _plain(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    return value


# --- Sequence alignment ---------------------------------------------------------
# Each detected motion atom is scored against a spec movement by three label-free
# cues read at the atom's technique completion: the heading (relative to the ready
# stance), which foot is in front, and which hand finished the technique (the
# reaction hand ends at the hip, the active hand away from it). Scores are fixed
# engineering weights; the heading dominates because a wrong heading is decisive.
HEADING_SCORE = (3.0, -4.0)
CUE_SCORE = (1.0, -1.5)
ASSIGN_BONUS = 0.5
SKIP_PENALTY = 2.0
MERGE_PENALTY = 0.5
MAX_MERGED_ATOMS = 4
# The last atom of a movement must carry its final strike: the active hand's peak
# there reaches this share of its peak over the whole group.
STRIKE_SHARE = 0.5
STRIKE_PENALTY = 2.0
MAX_SKIPPED_ATOMS = 3
AMBIGUITY_MARGIN = 1.0
# A movement the athlete did not perform: it takes no atom, at a price above any single
# cue contradiction, so a movement performed wrongly stays assigned (and wrong).
OMIT_PENALTY = 4.0
# A recording that starts after the first movements: one event, so one price however many
# movements came before it, above that of leaving out a single movement.
LATE_START_PENALTY = 6.0
# The chamber of a technique can look like the movement before it (the other hand is in
# front). Time tells them apart: an unbroken run of motion that lasts as long as one
# technique holds one technique, and an early atom of it is its chamber. A run long
# enough for two leaves the early atom alone.
CHAMBER_PART_OF_RUN = 0.65
ONE_TECHNIQUE_RUN_SHARE = (1.25, 1.5)
CHAMBER_PENALTY = 14.0
# Three or more atoms may also be a quick technique that flows into the next one: the
# penalty then ties both readings and the movement is reported as unclear.
CHAMBER_PENALTY_LONG_CHAIN = 9.5
MINIMUM_MOTION_RUNS = 4
# "Performed" or "not performed" is only stated when it beats the opposite by this much.
PERFORMED_MARGIN = 2.0
# Where each hand technique ends, as the finishing wrist's height between the hips (0) and
# the shoulders (1): a low block at the thigh, a punch or inner block at the chest, a high
# block above the head. Heights between the bands are not read.
TECHNIQUE_LEVELS = {"arae_makki": "low", "momtong_jireugi": "middle", "momtong_an_makki": "middle", "eolgul_makki": "high"}
LEVEL_BANDS = (("low", -np.inf, 0.35), ("middle", 0.45, 1.15), ("high", 1.35, np.inf))
# A front kick raises the ankle; a step does not come near this share of the leg length.
KICK_RAISE_LEG_SHARE = 0.45
KICK_SCORE = (1.0, -3.0)
# A walking or front stance ends with both feet down. A part that ends with a foot still
# at kicking height is the middle of a kick, whatever else it looks like.
FOOT_IN_AIR_PENALTY = 14.0
LEAD_FOOT_MARGIN_M = 0.08
ACTIVE_HAND_MARGIN_M = 0.08
SPLIT_VALLEY_RATIO = 0.6
SPLIT_MIN_PART_SEC = 0.25
HAND_SPLIT_RATIO = 0.35
# Both hand peaks around a split must be real techniques (leg lengths per second).
HAND_SPLIT_MIN_PEAK = 0.5


def split_atoms(
    energy: np.ndarray, episodes: list[tuple[int, int]], fps: float, hands: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Split motion episodes at deep internal valleys.

    Two movements performed without a hold can stay above the episode threshold
    throughout. A whole-body valley deeper than ``SPLIT_VALLEY_RATIO`` of both
    neighbouring peaks separates them; so does a hand valley deeper than
    ``HAND_SPLIT_RATIO`` (both hands slow down when a technique ends, even when the
    body keeps moving into the next one). Splitting too often is harmless: the
    alignment can merge atoms back into one movement.
    """
    minimum = max(2, int(round(SPLIT_MIN_PART_SEC * fps)))
    atoms: list[tuple[int, int]] = []
    for start, end in episodes:
        pending = [(int(start), int(end))]
        while pending:
            low, high = pending.pop(0)
            cut = _deepest_valley(energy, low, high, minimum)
            if cut is None and hands is not None:
                cut = _deepest_valley(hands, low, high, minimum, HAND_SPLIT_RATIO, HAND_SPLIT_MIN_PEAK)
            if cut is None:
                atoms.append((low, high))
            else:
                pending[:0] = [(low, cut - 1), (cut + 1, high)]
    return atoms


def _deepest_valley(
    energy: np.ndarray, low: int, high: int, minimum: int, ratio_limit: float = SPLIT_VALLEY_RATIO, min_peak: float = 0.0,
) -> int | None:
    best, best_ratio = None, ratio_limit
    for frame in range(low + minimum, high - minimum + 1):
        value = energy[frame]
        if not np.isfinite(value):
            continue
        left, right = energy[low:frame], energy[frame + 1:high + 1]
        if not (np.any(np.isfinite(left)) and np.any(np.isfinite(right))):
            continue
        smaller_peak = min(float(np.nanmax(left)), float(np.nanmax(right)))
        if smaller_peak <= min_peak:
            continue
        ratio = value / max(smaller_peak, 1e-9)
        if ratio < best_ratio:
            best, best_ratio = frame, ratio
    return best


def atom_cues(
    points: np.ndarray, completion_frame: int, ready_frame: int, hand_peaks: dict[str, float | None] | None = None,
    fps: float = REFERENCE_FPS,
) -> dict[str, Any]:
    """Heading, front foot and finishing hand at a technique completion."""
    heading = heading_deg(points, completion_frame, fps)
    ready = heading_deg(points, ready_frame, fps)
    lead = None
    left, right = _median_point(points, 15, completion_frame, fps), _median_point(points, 16, completion_frame, fps)
    if heading is not None and left is not None and right is not None:
        facing = np.asarray([-np.sin(np.radians(heading)), np.cos(np.radians(heading))])
        ahead = float(np.dot((left - right)[:2], facing))
        lead = "left" if ahead > LEAD_FOOT_MARGIN_M else "right" if ahead < -LEAD_FOOT_MARGIN_M else None
    # The finishing hand is the one further forward along the heading: the reaction
    # hand is pulled back to the hip, the striking or blocking hand ends in front
    # (low over the knee, at chest or head height). Distance from the hip alone does
    # not separate a low block, whose fist ends near the thigh.
    active = None
    reach = {}
    left_hip, right_hip = _median_point(points, 11, completion_frame, fps), _median_point(points, 12, completion_frame, fps)
    if heading is not None and left_hip is not None and right_hip is not None:
        facing = np.asarray([-np.sin(np.radians(heading)), np.cos(np.radians(heading))])
        pelvis = (left_hip + right_hip) / 2.0
        for side, wrist in (("left", 9), ("right", 10)):
            hand = _median_point(points, wrist, completion_frame, fps)
            if hand is not None:
                reach[side] = float(np.dot((hand - pelvis)[:2], facing))
    if len(reach) == 2 and abs(reach["left"] - reach["right"]) > ACTIVE_HAND_MARGIN_M:
        active = max(reach, key=reach.get)
    return {"heading_deg": heading, "ready_heading_deg": ready, "lead_foot": lead, "active_hand": active,
            "level": None if active is None else _hand_level(points, completion_frame, active, fps),
            "completion_frame": int(completion_frame), "hand_peaks": dict(hand_peaks or {})}


def _hand_level(points: np.ndarray, frame: int, side: str, fps: float = REFERENCE_FPS) -> str | None:
    """Height band of one wrist (see ``LEVEL_BANDS``), or None between bands or unseen."""
    wrist = _median_point(points, 9 if side == "left" else 10, frame, fps)
    hips = [_median_point(points, joint, frame, fps) for joint in (11, 12)]
    shoulders = [_median_point(points, joint, frame, fps) for joint in (5, 6)]
    if wrist is None or any(point is None for point in hips + shoulders):
        return None
    hip, shoulder = (hips[0][2] + hips[1][2]) / 2.0, (shoulders[0][2] + shoulders[1][2]) / 2.0
    if shoulder - hip <= 1e-6:
        return None
    height = (wrist[2] - hip) / (shoulder - hip)
    return next((name for name, low, high in LEVEL_BANDS if low <= height <= high), None)


def expected_cues(movement: dict[str, Any]) -> dict[str, Any]:
    stance = str(movement.get("stance") or "")
    prefix = stance.split("_", 1)[0]
    return {"heading_deg": _DIRECTION_ANGLES.get(movement.get("direction")),
            "lead_foot": prefix if prefix in {"left", "right"} else None,
            "active_hand": _technique_side(movement, final=True),
            "level": TECHNIQUE_LEVELS.get(_final_technique(movement))}


def _final_technique(movement: dict[str, Any]) -> str | None:
    techniques = [item.get("technique_id") for item in movement.get("techniques") or []
                  if item.get("technique_id") not in {"ap_chagi", "kihap"}]
    return techniques[-1] if techniques else None


def score_assignment(cues: dict[str, Any], expected: dict[str, Any], ready_heading: float | None) -> tuple[float, dict[str, Any]]:
    heading = direction_check(signed_turn(ready_heading, cues["heading_deg"]), expected["heading_deg"])
    score = ASSIGN_BONUS
    if heading["status"] == "match":
        score += HEADING_SCORE[0]
    elif heading["status"] == "mismatch":
        score += HEADING_SCORE[1]
    checks: dict[str, Any] = {"heading": heading}
    for key in ("lead_foot", "active_hand"):
        measured, wanted = cues[key], expected[key]
        status = "not_measurable" if measured is None or wanted is None else "match" if measured == wanted else "mismatch"
        score += CUE_SCORE[0] if status == "match" else CUE_SCORE[1] if status == "mismatch" else 0.0
        checks[key] = {"status": status, "measured": measured, "expected": wanted}
    return score, checks


def spec_has_identity_cues(movements: list[dict[str, Any]]) -> bool:
    """Whether any movement states a direction, stance or technique side to check."""
    return any(value is not None for movement in movements for value in expected_cues(movement).values())


def raised_foot(points: np.ndarray, low: int, high: int) -> str | None:
    """The foot lifted to kicking height between two frames, or None.

    The floor is the 5th percentile of the ankle, as in ``kick_evidence``: from the very lowest
    sample on, one point read too low would leave this foot in the air for the whole recording.
    """
    block = points[low:high + 1]
    raised: dict[str, float] = {}
    for side, hip, ankle in (("left", 11, 15), ("right", 12, 16)):
        rise = centered_median(block[:, ankle, 2], 3) - float(np.nanpercentile(points[:, ankle, 2], 5)) if np.any(
            np.isfinite(points[:, ankle, 2])) else np.full(len(block), np.nan)
        leg = np.linalg.norm(points[:, hip] - points[:, ankle], axis=1)
        if np.any(np.isfinite(rise)) and np.any(np.isfinite(leg)):
            raised[side] = float(np.nanmax(rise)) / max(float(np.nanpercentile(leg, 90)), 1e-9)
    side = max(raised, key=raised.get) if raised else None
    return side if side is not None and raised[side] >= KICK_RAISE_LEG_SHARE else None


def _kick_gain(cues: list[dict[str, Any]], low: int, high: int, movement: dict[str, Any]) -> float:
    """A kick belongs to the movement that names one, and to no other."""
    if any("raised_foot" not in cue for cue in cues[low:high + 1]):
        return 0.0
    expected = any(item.get("technique_id") == "ap_chagi" for item in movement.get("techniques") or [])
    seen = any(cue["raised_foot"] is not None for cue in cues[low:high + 1])
    if expected:
        return KICK_SCORE[0] if seen else KICK_SCORE[1]
    return KICK_SCORE[1] if seen else 0.0


def chamber_penalties(cues: list[dict[str, Any]]) -> tuple[list[float], float | None]:
    """How much each atom, as the end of a movement, contradicts the recording's own pace."""
    penalties = [0.0] * len(cues)
    if any("start_frame" not in cue for cue in cues):
        return penalties, None
    runs: list[list[int]] = []
    for index in range(len(cues)):
        if index and cues[index - 1].get("continues_into_next"):
            runs[-1].append(index)
        else:
            runs.append([index])
    lengths = [cues[run[-1]]["completion_frame"] - cues[run[0]]["start_frame"] for run in runs]
    if len(runs) < MINIMUM_MOTION_RUNS:
        return penalties, None
    typical = float(np.median(lengths))
    for run, length in zip(runs, lengths, strict=True):
        if length <= 0 or typical <= 0:
            continue
        certain, none = ONE_TECHNIQUE_RUN_SHARE
        weight = float(np.clip((none - length / typical) / (none - certain), 0.0, 1.0))
        for index in run[:-1]:
            part = (cues[index]["completion_frame"] - cues[run[0]]["start_frame"]) / length
            if part <= CHAMBER_PART_OF_RUN and not cues[index].get("hold_observed"):
                penalties[index] = weight * (CHAMBER_PENALTY if len(run) == 2 else CHAMBER_PENALTY_LONG_CHAIN)
                if len(run) > 2:
                    cues[index]["in_long_chain"] = True
    return penalties, typical


# score, first atom, movement indices, atom groups, cue checks
Reading = tuple[float, int, list[int], list[tuple[int, int]], list[dict[str, Any]]]


def align_sequence(cues: list[dict[str, Any]], movements: list[dict[str, Any]]) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Map the spec movements, in order, onto atom groups by dynamic programming.

    Each movement takes one to ``MAX_MERGED_ATOMS`` consecutive atoms (a kick and its
    punch can show as two motion bursts); up to ``MAX_SKIPPED_ATOMS`` stray atoms may
    be skipped between movements at a cost; motion before the first and after the
    last movement is free. The best total score wins; a different reading within
    ``AMBIGUITY_MARGIN`` marks the result ambiguous.

    Two more kinds of evidence keep the chamber of the next technique from passing for a
    movement: a kick belongs only to a movement that names one, and an early atom of a motion
    run as long as one technique, or one that ends at the wrong height and runs on, is a
    chamber. Without them a movement done the wrong way round was moved onto that chamber,
    whose heading fits (AD-103).

    Whether each movement was performed is a second question: every movement may then be left
    out at a price. A movement is ``not_found`` only when leaving it out beats the best reading
    that keeps it by ``PERFORMED_MARGIN``; otherwise it is kept and a close call is reported as
    ``unclear``. ``movement_indices`` names the movement of each group. Where keeping an unclear
    movement ends another one at a different atom, ``unclear_boundary_indices`` names it.

    The recording may also start in the middle of the form. The athlete then first
    stands in the ready stance, or still faces the way of the movement before. That
    reading is used only when it beats the form's own start by ``PERFORMED_MARGIN``;
    when the two are close, ``start_status`` is ``unclear``.
    """
    count = len(movements)
    expected = [expected_cues(movement) for movement in movements]
    chambers, typical_run = chamber_penalties(cues)
    cache: dict[tuple[float, int, int, int, int], tuple[float, dict[str, Any]]] = {}
    facing = 0.0  # where the athlete faces at the start, relative to the form's forward

    def gain(first: int, position: int, low: int, high: int) -> tuple[float, dict[str, Any]]:
        key = (facing, first, position, low, high)
        if key not in cache:
            ready = cues[first]["ready_heading_deg"]
            value, check = score_assignment(cues[high], expected[position], None if ready is None else ready - facing)
            side = expected[position]["active_hand"]
            if side is not None and high > low:
                peaks = [cues[atom]["hand_peaks"].get(side) for atom in range(low, high + 1)]
                known = [peak for peak in peaks if peak is not None]
                if known and (peaks[-1] is None or peaks[-1] < STRIKE_SHARE * max(known)):
                    value -= STRIKE_PENALTY
            if cues[high].get("foot_in_air") and expected[position]["lead_foot"] is not None:
                value -= FOOT_IN_AIR_PENALTY
            cue, wanted = cues[high], expected[position]
            height = None if wanted["level"] is None or cue.get("level") is None else cue["level"] == wanted["level"]
            # In a chain of three or more parts timing alone cannot tell a quick technique
            # from a chamber; the right hand ending at the right height can.
            confirmed = height is True and cue.get("active_hand") == wanted["active_hand"] and cue.get("in_long_chain")
            value += _kick_gain(cues, low, high, movements[position]) - (0.0 if confirmed else chambers[high])
            # A part that ends at the wrong height and runs straight on into the next
            # motion is that motion's chamber. A wrong height with a pause after it is
            # the athlete's error and keeps the movement.
            if height is False and cue.get("continues_into_next") and not cue.get("hold_observed"):
                value -= CHAMBER_PENALTY
            cache[key] = value - (high - low) * MERGE_PENALTY, check
        return cache[key]

    endings = _readings(cues, expected, gain)
    if not endings:
        return [], {"status": "no_motion_episode", "method": "dynamic_programming_alignment"}
    presence_best = _readings(cues, expected, gain, omit=True)[0]
    start_status, start_facing, late_best = "form_start", 0.0, None
    # The form opens from the ready stance. Standing in a technique instead contradicts
    # this start with two cues, the foot and the hand.
    mid_form = bool(cues[presence_best[1]].get("starts_from_technique"))
    form_score = presence_best[0] + (2 * CUE_SCORE[1] if mid_form else 0.0)
    for option in sorted({0.0, *(row["heading_deg"] for row in expected if row["heading_deg"] is not None)}):
        facing = option
        # Facing forward is the ready stance and allows any first movement; otherwise the
        # athlete still faces the way of the movement before the recording.
        late = frozenset(index for index in range(1, count) if option == 0.0 or expected[index - 1]["heading_deg"] == option)
        found = _readings(cues, expected, gain, omit=True, late_starts=late)
        if found and (late_best is None or found[0][0] > late_best[0]):
            late_best, start_facing = found[0], option
    if late_best is not None and late_best[0] - form_score >= PERFORMED_MARGIN:
        start_status, presence_best = "recording_starts_later", late_best
    elif mid_form or (late_best is not None and form_score - late_best[0] < PERFORMED_MARGIN and late_best[2] != presence_best[2]):
        start_status, start_facing = "unclear", 0.0
    else:
        start_facing = 0.0
    facing = start_facing
    late_starts = frozenset({presence_best[2][0]}) if start_status == "recording_starts_later" else frozenset()
    if late_starts:
        endings = _readings(cues, expected, gain, late_starts=late_starts)
    presence: list[dict[str, Any]] = []
    for index in range(presence_best[2][-1] + 1):
        performed = index in presence_best[2]
        if late_starts and index < presence_best[2][0]:
            presence.append({"movement_index": index, "status": "not_found", "margin_to_opposite": None})
            continue
        opposite = _readings(cues, expected, gain, omit=True, late_starts=late_starts,
                             **({"forbidden": frozenset({index})} if performed else {"required": index}))
        difference = round(presence_best[0] - opposite[0][0], 3) if opposite else None
        presence.append({
            "movement_index": index,
            "status": ("unclear" if difference is not None and difference < PERFORMED_MARGIN
                       else "performed" if performed else "not_found"),
            "margin_to_opposite": difference,
        })
    omitted = frozenset(row["movement_index"] for row in presence if row["status"] == "not_found")
    if omitted:
        endings = _readings(cues, expected, gain, forbidden=omitted, late_starts=late_starts) or endings
    # Keeping a movement that may have been left out must not lose the one found after it.
    endings = [row for row in endings if row[2][-1] >= presence_best[2][-1]] or endings
    best = endings[0]
    # A rival is a different reading of the recording: other movements or other atoms
    # completing them. Absorbing a stray atom into the first movement is the same reading.
    def reading(row: Reading) -> tuple:
        return tuple(zip(row[2], (group[1] for group in row[3]), strict=True))

    rival = next((row for row in endings[1:] if reading(row) != reading(best)), None)
    margin = None if rival is None else round(best[0] - rival[0], 3)
    # A movement that ends elsewhere once every movement may be left out may sit on its
    # neighbour's motion: that is said, not settled.
    careful_ends = {index: group[1] for index, group in zip(presence_best[2], presence_best[3], strict=True)}
    unclear_boundaries = [index for index, group in zip(best[2], best[3], strict=True) if careful_ends.get(index) != group[1]]
    mismatches = sum(check[key]["status"] == "mismatch" for check in best[4] for key in ("heading", "lead_foot", "active_hand"))
    status = ("ambiguous_alignment" if margin is not None and margin < AMBIGUITY_MARGIN
              else "cue_consistent_sequence" if mismatches == 0 else "sequence_with_cue_mismatch")
    return list(best[3]), {
        "method": "dynamic_programming_alignment",
        "status": status,
        "score": round(best[0], 3),
        "margin_to_best_alternative": margin,
        "alternative": None if rival is None else {"first_atom": rival[1], "movement_count": len(rival[2]),
                                                   "movement_indices": list(rival[2]), "score": round(rival[0], 3)},
        "start_status": start_status,
        "start_facing_deg": start_facing,
        "first_atom": best[1],
        "movement_count": len(best[2]),
        "movement_indices": list(best[2]),
        "omitted_movement_indices": sorted(index for index in omitted if index < best[2][-1]),
        "movement_presence": [row for row in presence if row["movement_index"] <= best[2][-1]],
        "unclear_boundary_indices": unclear_boundaries,
        "typical_motion_run_frames": typical_run,
        "atom_groups": [list(group) for group in best[3]],
        "cue_mismatches": mismatches,
        "cue_checks": best[4],
        "weights": {"heading": HEADING_SCORE, "cue": CUE_SCORE, "assign_bonus": ASSIGN_BONUS,
                    "skip_penalty": SKIP_PENALTY, "merge_penalty": MERGE_PENALTY, "omit_penalty": OMIT_PENALTY, "late_start_penalty": LATE_START_PENALTY,
                    "chamber_penalty": CHAMBER_PENALTY, "kick": KICK_SCORE, "foot_in_air_penalty": FOOT_IN_AIR_PENALTY},
    }


def _next_was_done(rest: list[dict[str, Any]], wanted: dict[str, Any]) -> bool:
    """Whether a part after the last movement ends with the next one's foot, hand and height.

    Motion after the form is free, but this is no such motion: done the wrong way round, the
    form's last movement would otherwise be cheaper to drop than to keep.
    """
    keys = ("lead_foot", "active_hand", "level")
    return any(not cue.get("continues_into_next") and all(wanted[key] is not None and cue.get(key) == wanted[key] for key in keys) for cue in rest)


def _readings(
    cues: list[dict[str, Any]], expected: list[dict[str, Any]], gain: Any, *, omit: bool = False,
    required: int | None = None, forbidden: frozenset[int] = frozenset(), late_starts: frozenset[int] = frozenset(),
) -> list[Reading]:
    """Every best reading by its last movement and atom, highest score first.

    With ``omit`` any movement may be left out at ``OMIT_PENALTY``; ``forbidden``
    movements are always left out and ``required`` never is. With ``late_starts`` the
    recording begins at one of those movements, at ``LATE_START_PENALTY``.
    """
    n, count = len(cues), len(expected)
    endings: list[Reading] = []
    for first in range(n):
        unstarted: Reading = (0.0, first, [], [], [])
        states: dict[int, Reading] = {} if late_starts else {first: unstarted}
        for position in range(count):
            if position in late_starts:
                # Motion before the first named movement speaks against this reading.
                fresh = (-LATE_START_PENALTY - first * SKIP_PENALTY, *unstarted[1:])
                if first not in states or states[first][0] < fresh[0]:
                    states[first] = fresh
            # Leaving this movement out keeps every state where it is.
            leave_out = position in forbidden or (omit and position != required)
            following: dict[int, Reading] = {
                atom: (state[0] - OMIT_PENALTY, *state[1:]) for atom, state in states.items()} if leave_out else {}
            for atom, (score, _first, taken, groups, checks) in states.items() if position not in forbidden else ():
                for skip in range(0, MAX_SKIPPED_ATOMS + 1 if groups else 1):
                    low = atom + skip
                    for high in range(low, min(low + MAX_MERGED_ATOMS, n)):
                        value, check = gain(first, position, low, high)
                        total = score + value - skip * SKIP_PENALTY
                        if high + 1 not in following or total > following[high + 1][0]:
                            following[high + 1] = (total, first, [*taken, position], [*groups, (low, high)], [*checks, check])
            states = following
            for score, _first, taken, groups, checks in states.values():
                if not taken or taken[-1] != position or (required is not None and required not in taken):
                    continue
                # Motion after the last movement is free only after a pause: an atom
                # that continues straight on is part of that movement (or the next).
                if cues[groups[-1][1]].get("continues_into_next"):
                    score -= SKIP_PENALTY
                if position + 1 < count and _next_was_done(cues[groups[-1][1] + 1:], expected[position + 1]):
                    score -= OMIT_PENALTY
                endings.append((score, first, taken, groups, checks))
    endings.sort(key=lambda row: row[0], reverse=True)
    return endings

"""What was left out of the form, or done more than once.

The movement finder gives every movement of the form at most one place. A technique done
twice, a second start and a kick that never came therefore left no trace: the extra part
was merged into its neighbour and the movement counted as performed. This module looks
at what the finder leaves over and says it.

* An extra technique is a motion part that no movement ends with, although it ends like
  one: heading, front foot, finishing hand and that hand's height are all read, and the
  athlete pauses after it. A chamber also shows a hand in front, but it runs on into its
  strike without a pause.
* The same technique counts as repeated only when the finishing hand left its end place
  and came back to it. A hand that only settles is one technique.
* A kick is missing only when the leg was seen all the time and the foot never rose in
  front of the body further than in a step (AD-097). A leg that was not seen, or a foot
  that rose more than in a step but less than in a kick, is not called a missing kick.

* A low block done with the other hand is said here, because its rule cannot see it (AD-103).
* A movement done the wrong way round can end just like the movement before it. Whether that one
  was done twice instead is then not told apart: both are said (AD-107).

Everything here is a review candidate or something to look at. Nothing carries points.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.poomsae_scoring.movement_phases import (
    ACTIVE_HAND_MARGIN_M,
    KICK_RAISE_LEG_SHARE,
    LEAD_FOOT_MARGIN_M,
    SPLIT_MIN_PART_SEC,
    STRIKE_SHARE,
    _median_point,
    centered_median,
    direction_check,
    expected_cues,
    heading_deg,
    signed_turn,
)

CUES = ("lead_foot", "active_hand", "level")
# How far the foot rises in front of the hips, as a share of the leg length. Steps: 0.12 at
# most in the walking of nine people (OpenCap), 0.17 in six karate forms (MADS). Kicks there:
# 0.68 and more. Above this and below ``KICK_RAISE_LEG_SHARE`` it can be a low kick.
STEP_FRONT_RISE_LEG_SHARE = 0.20
# The ankle behind or under the body (0.29 in the same walking) and the knee (0.13, 0.20 in
# the forms) also rise in a step; more than this can be a kick that was chambered only.
STEP_ANKLE_RISE_LEG_SHARE = 0.30
STEP_KNEE_RISE_LEG_SHARE = 0.25
# The foot counts as in front of the hips from this share of the leg length.
FRONT_LEG_SHARE = 0.10
# Half of the shortest time (0.2 s) a real kick kept the foot above a step in those forms: a
# longer gap could hide a kick.
MAX_UNSEEN_KICK_SEC = 0.10
# A movement is only called left out where the wrists and ankles were in view: this share of the
# frames, and never lost for longer than the shortest motion part the finder keeps. Nor where a hand
# came as far as a technique (``_hand_travelled``).
SEEN_RATIO = 0.75
# The stance before the first movement is a ready stance when it lasts this long.
READY_SEC = 0.5


def extra_techniques(
    cues: list[dict[str, Any]], groups: list[tuple[int, int]], performed: list[dict[str, Any]],
    movements: list[dict[str, Any]], segments: list[dict[str, Any]], points: np.ndarray, start_facing_deg: float,
) -> list[dict[str, Any]]:
    """Techniques the athlete did besides the one place given to each movement."""
    if not groups:
        return []
    ready = cues[groups[0][0]]["ready_heading_deg"]
    ready = None if ready is None else ready - start_facing_deg
    order = [movement["movement_id"] for movement in movements]
    expected = {movement["movement_id"]: expected_cues(movement) for movement in movements}
    ends = {group[1]: movement["movement_id"] for group, movement in zip(groups, performed, strict=True)}
    own = {segment["movement_id"]: segment for segment in segments}

    kicks = {movement["movement_id"] for movement in movements
             if any(item.get("technique_id") == "ap_chagi" for item in movement.get("techniques") or [])}

    done: list[dict[str, Any]] = []  # every technique in time order: the kept ones and the extra ones
    chambers: set[int] = set()  # kept places that turned out to be the chamber of a repeat
    for index, cue in enumerate(cues):
        if index in ends:
            # A place that is not read, or contradicts its movement, does not show that the movement was done.
            agrees = all(cue[key] == expected[ends[index]][key] for key in CUES)
            done.append({"cue": cue, "kept": ends[index], "names": {ends[index]} if agrees else set()})
            continue
        if cue.get("foot_in_air") or cue["heading_deg"] is None or any(cue[key] is None for key in CUES):
            continue
        before = next((item for item in range(index - 1, -1, -1) if item in ends), None)
        after = next((item for item in range(index + 1, len(cues)) if item in ends), None)
        if before is not None and before in chambers and _alike(cue, cues[before]):
            chambers.discard(before)
            done.append({"cue": cue, "kept": ends[before], "names": {ends[before]}})
            continue  # here that movement was really done
        earlier = next((item for item in range(before - 1, -1, -1) if item in ends), None) if before is not None else None
        if (earlier is not None and cues[before].get("continues_into_next") and done[-1]["kept"] == ends[before]
                and _alike(cues[earlier], cue) and _matches(cues[earlier], expected[ends[earlier]], ready)
                and _left_and_came_back(points, cues[earlier]["completion_frame"], cue["completion_frame"], cue["active_hand"],
                                        own.get(ends[earlier]))):
            # The place between two ends of one technique ran straight into the second: it was its chamber.
            done[-1]["names"] = set()
            chambers.add(before)
            done.append({"cue": cue, "kept": None, "names": {ends[earlier]}, "beside": [ends[earlier]], "before": True})
            continue
        flows = bool(cue.get("continues_into_next"))
        # The technique right before it, extra ones included: after a repeat the hand may still settle.
        # Where lost points leave a neighbour partly unread, what can be read must not differ.
        alike = [(done[-1]["cue"], ends[before])] if before is not None and _alike(cue, done[-1]["cue"], strict=flows) else []
        alike += [(cues[after], ends[after])] if after is not None and _alike(cue, cues[after], strict=flows) else []
        if alike and flows and before is not None and _alike(cues[index + 1], cues[before]) and (
                not _alike(cue, cues[before])):
            continue  # the chamber of a repeated block looks like the punch that follows the block
        if alike:
            if not all(_left_and_came_back(points, cue["completion_frame"], other["completion_frame"], cue["active_hand"], own.get(name))
                       for other, name in alike):
                continue  # the same technique, still settling
            names = {name for _other, name in alike}
        elif flows:
            continue  # no pause after it: a chamber looks the same
        elif any(item is not None and _same_stance(cue, cues[item]) for item in (before, after)):
            continue  # in its neighbour's stance: waiting in a chamber looks the same
        else:
            names = {name for name in order if _matches(cue, expected[name], ready)}
        if not names and (before is None or after is None or ends[after] in kicks):
            continue  # moving about before or after the form, or getting ready to kick
        done.append({"cue": cue, "kept": None, "names": names,
                     "beside": [ends[item] for item in (before, after) if item is not None], "before": before is not None})

    findings: list[dict[str, Any]] = []
    explained = _second_start(done, order)
    if explained is not None:
        first, reached = explained
        findings.append(_finding("restarted", "candidate", order[0], done[first]["cue"], after_movement=reached))
        # What both runs hold is said once, by the second start.
        run = set(order[:order.index(reached) + 1])
        done = [item for item in done if item["kept"] is not None or not item["names"] & run]
    shown = {item["kept"] for item in done if item["names"]}
    for item in done:
        if item["kept"] is not None:
            continue
        name = next((beside for beside in item["beside"] if beside in item["names"] & shown), None)
        if name is not None:
            findings.append(_finding("repeated", "candidate", name, item["cue"]))
        elif item["before"]:
            findings.append(_finding("extra", "boundary", item["beside"][0], item["cue"], looks_like=sorted(item["names"])))
    return findings


def _second_start(done: list[dict[str, Any]], order: list[str]) -> tuple[int, str] | None:
    """The form's first movement done again after at least the second one: where, and after which movement."""
    began = next((index for index, item in enumerate(done) if order[0] in item["names"]), None)
    if began is None:
        return None
    reached = 1
    for index in range(began + 1, len(done)):
        places = [order.index(name) + 1 for name in done[index]["names"]]
        if 1 in places and reached >= 2:
            return index, order[reached - 1]
        # A technique with two possible names counts as the next one of the run.
        following = [place for place in places if place > reached]
        if following:
            reached = min(following)
    return None


def _matches(cue: dict[str, Any], wanted: dict[str, Any], ready: float | None) -> bool:
    return all(wanted[key] is not None and cue[key] == wanted[key] for key in CUES) and (
        direction_check(signed_turn(ready, cue["heading_deg"]), wanted["heading_deg"])["status"] == "match")


def _alike(first: dict[str, Any], second: dict[str, Any], *, strict: bool = True) -> bool:
    unread = () if strict else (None,)
    return all(first[key] == second[key] or second[key] in unread for key in CUES) and (
        direction_check(first["heading_deg"], second["heading_deg"])["status"] in ("match",) + (("not_measurable",) if not strict else ()))


def _same_stance(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return first["lead_foot"] == second["lead_foot"] and (
        direction_check(first["heading_deg"], second["heading_deg"])["status"] == "match")


def _left_and_came_back(points: np.ndarray, first: int, second: int, side: str, segment: dict[str, Any] | None) -> bool:
    """Whether the finishing hand went back to a chamber between two ends of the same technique.

    How far is judged by the movement itself: the hand must leave its end place by at least
    ``STRIKE_SHARE`` of the way it came from in that movement, and be back by as much. Where
    lost points cut one strike in two the hand leaves its place too, but does not come back.
    """
    if segment is None:
        return False
    low, high = sorted((int(first), int(second)))
    wrist = _in_body_frame(points, 9 if side == "left" else 10)

    def place(frame: int) -> np.ndarray | None:
        block = wrist[max(0, frame - 1):frame + 2]
        block = block[np.all(np.isfinite(block), axis=1)]
        return np.median(block, axis=0) if len(block) else None

    home, back = place(low), place(high)
    if home is None or back is None:
        return False
    away = np.linalg.norm(wrist - home, axis=1)
    own, between = away[int(segment["start_frame"]):max(high, int(segment["start_frame"])) + 1], away[low:high + 1]
    if not np.isfinite(own).any() or not np.isfinite(between).any():
        return False
    furthest = float(np.nanmax(between))
    return furthest >= STRIKE_SHARE * float(np.nanmax(own)) and float(np.linalg.norm(back - home)) <= (1.0 - STRIKE_SHARE) * furthest


def _finding(kind: str, state: str, movement_id: str, cue: dict[str, Any], **details: Any) -> dict[str, Any]:
    start, end = int(cue["start_frame"]), int(cue["completion_frame"])
    return {"kind": kind, "state": state, "movement_ids": [movement_id],
            "start_frame": min(start, end), "end_frame": max(start, end), **details}


# --- left-out movements -----------------------------------------------------------------


def stands_ready(points: np.ndarray, frame: int, fps: float) -> bool:
    """Both feet side by side and both fists alike for ``READY_SEC`` before a frame, all of it seen."""
    first = frame - max(3, int(round(READY_SEC * fps)))
    if first < 0:
        return False
    return all(_feet_and_fists_alike(points, item, fps) for item in np.linspace(first, frame - 1, 5).round().astype(int))


def _feet_and_fists_alike(points: np.ndarray, frame: int, fps: float) -> bool:
    heading = heading_deg(points, frame, fps)
    feet = [_median_point(points, joint, frame, fps) for joint in (15, 16)]
    fists = [_median_point(points, joint, frame, fps) for joint in (9, 10)]
    if heading is None or any(point is None for point in feet + fists):
        return False
    forward = np.asarray([-np.sin(np.radians(heading)), np.cos(np.radians(heading))])
    return (abs(float(np.dot((feet[0] - feet[1])[:2], forward))) <= LEAD_FOOT_MARGIN_M
            and abs(float(np.dot((fists[0] - fists[1])[:2], forward))) <= ACTIVE_HAND_MARGIN_M)


def _in_body_frame(points: np.ndarray, joint: int) -> np.ndarray:
    """One joint seen from the pelvis (right, forward, up): a turn moves it in the room, not here."""
    way = points[:, joint] - (points[:, 11] + points[:, 12]) / 2.0
    across = points[:, 12] - points[:, 11]
    with np.errstate(invalid="ignore", divide="ignore"):
        across = across[:, :2] / np.linalg.norm(across[:, :2], axis=1, keepdims=True)
    return np.stack([np.sum(way[:, :2] * across, axis=1), way[:, 1] * across[:, 0] - way[:, 0] * across[:, 1], way[:, 2]], axis=1)


def _hand_travelled(points: np.ndarray, start: int, end: int, segments: list[dict[str, Any]]) -> bool:
    """Whether a hand came as far between two movements as a technique takes it in this recording.

    The finder looks at the body's speed, and a wrist that is lost while it strikes takes its speed
    with it. A technique on the spot can then stay unseen. Where the hand was before and after the
    loss still shows that something was done there: that is no movement left out for sure.
    """
    ways = [_in_body_frame(points, joint) for joint in (9, 10)]

    def furthest(low: int, high: int) -> float:
        reached = 0.0
        for way in ways:
            block = way[low:high + 1]
            block = block[np.isfinite(block).all(axis=1)]
            if len(block) > 1:
                reached = max(reached, float(np.linalg.norm(block - block[0], axis=1).max()))
        return reached

    usual = [furthest(int(item["start_frame"]), int(item["anchors"].get("fixation", item["end_frame"]))) for item in segments]
    return furthest(start, end) > STRIKE_SHARE * float(np.median(usual))


def left_out_movements(
    segments: list[dict[str, Any]], order: list[str], points: np.ndarray, *, ready_before_first: bool, fps: float,
) -> list[dict[str, Any]]:
    """Movements missing where the recording shows that their time has passed.

    Before the first movement found this needs the ready stance, otherwise the recording
    may simply start later. After the last one it needs the athlete in view for longer than
    any movement of this recording took, otherwise the recording may simply end there.
    """
    if not segments:
        return []
    found = {segment["movement_id"]: segment for segment in segments}
    ends = [int(segment["anchors"].get("fixation", segment["end_frame"])) for segment in segments]
    # Wrists and ankles: a technique cannot be done without them, and where they are lost it can be missed.
    seen = np.isfinite(points[:, [9, 10, 15, 16]]).all(axis=(1, 2))
    findings = []

    def add(names: list[str], start: int, end: int, where: str) -> None:
        if names and start <= end:
            in_view = seen[int(start):int(end) + 1]
            sure = bool(in_view.mean() >= SEEN_RATIO and _longest_gap(in_view) <= SPLIT_MIN_PART_SEC * fps)
            if not sure:
                where = "not_in_view"
            elif where == "between" and _hand_travelled(points, int(start), int(end), segments):
                sure, where = False, "moved"
            findings.append({"kind": "left_out", "state": "candidate" if sure else "boundary", "movement_ids": names,
                             "start_frame": int(start), "end_frame": int(end), "where": where})

    first = order.index(segments[0]["movement_id"])
    if first and ready_before_first:
        add(order[:first], max(0, int(segments[0]["start_frame"]) - int(round(READY_SEC * fps))), int(segments[0]["start_frame"]), "before_first")
    for before, after, end in zip(segments, segments[1:], ends, strict=False):
        low, high = order.index(before["movement_id"]), order.index(after["movement_id"])
        # Motion the finder did not see belongs to the next movement's run-up: look on to where that one's own motion begins.
        begins = (after.get("motion_episode") or {}).get("active_start_frame", after["start_frame"])
        add([name for name in order[low + 1:high] if name not in found], end, max(end, int(after["start_frame"]), int(begins)), "between")
    missing = order[order.index(segments[-1]["movement_id"]) + 1:]
    if missing and len(ends) >= 2:
        longest = max(after - before for before, after in zip(ends, ends[1:], strict=False))
        if int(seen[ends[-1] + 1:].sum()) > longest:
            add(missing, ends[-1], min(len(points) - 1, ends[-1] + longest), "after_last")
    return findings


def wrong_hand_blocks(
    segments: list[dict[str, Any]], findings: list[dict[str, Any]], cues: list[dict[str, Any]], movements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Low blocks finished by the other hand.

    G-02 asks whether the movement's own hand ends in the technique's zone. The pulled fist at
    the belt lies in the zone of the low block, so there it cannot tell the hands apart. The
    other hand in front, at the height of the low block, in the right stance and direction can.
    When the direction differs too, only the stance speaks for the movement: that is to be looked at.
    """
    wanted = {movement["movement_id"]: expected_cues(movement) for movement in movements}
    result = []
    for segment in segments:
        checks, expected = segment.get("identity_checks") or {}, wanted[segment["movement_id"]]
        cue = cues[segment["motion_episode"]["candidate_episode_id"]]
        if expected["level"] != "low" or cue["level"] != "low" or segment["end_moment"]["status"] != "seen":
            continue
        if [checks.get(key, {}).get("status") for key in ("lead_foot", "active_hand")] != ["match", "mismatch"]:
            continue
        heading = checks.get("heading", {}).get("status")
        if heading not in {"match", "mismatch"} or any(segment["movement_id"] in item["movement_ids"] for item in findings):
            continue
        result.append(_finding("wrong_hand", "candidate" if heading == "match" else "boundary", segment["movement_id"], cue))
    return result


def repeats_of_the_one_before(
    segments: list[dict[str, Any]], findings: list[dict[str, Any]], cues: list[dict[str, Any]], movements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Movements in another direction than theirs that end just like the movement right before them.

    Foot, hand and that hand's height are the same in both, so the wrong direction and "the one
    before twice, this one left out" leave the same trace. SQ-02 says the first, this the second.
    """
    order = [movement["movement_id"] for movement in movements]
    wanted = {movement["movement_id"]: expected_cues(movement) for movement in movements}
    result = []
    for before, segment in zip(segments, segments[1:], strict=False):
        name, earlier = segment["movement_id"], before["movement_id"]
        cue, other = (cues[item["motion_episode"]["candidate_episode_id"]] for item in (segment, before))
        if order.index(name) != order.index(earlier) + 1 or any(wanted[name][key] != wanted[earlier][key] for key in CUES):
            continue
        if ((segment.get("identity_checks") or {}).get("heading") or {}).get("status") != "mismatch" or not _alike(cue, other):
            continue
        if any({name, earlier} & set(item["movement_ids"]) for item in findings):
            continue
        result.append(_finding("repeated", "boundary", earlier, cue, instead_of=name))
    return result


def _only_the_way_differs(segment: dict[str, Any], cues: list[dict[str, Any]], wanted: dict[str, dict[str, Any]]) -> bool:
    """Foot, hand and the hand's height are the movement's own: it was done (AD-103). SQ-02 asks about its direction."""
    cue = cues[segment["motion_episode"]["candidate_episode_id"]]
    return all(cue[key] is not None and cue[key] == wanted[segment["movement_id"]][key] for key in CUES)


def doubtful_movements(
    segments: list[dict[str, Any]], findings: list[dict[str, Any]], cues: list[dict[str, Any]], movements: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Movements the finder cannot say were performed, and whose foot, hand or heading speaks against them.

    One of two neighbours was then left out, but not which. Where the athlete ran on into them
    without a pause the finder can be just as unsure although nothing is missing (a punch in
    place moves the body too little to be a part of its own), so nothing is said there. Nor is
    anything said when only the direction differs: that is a question about how, not whether. The
    page marks unclear movements in its list either way.
    """
    wanted = {movement["movement_id"]: expected_cues(movement) for movement in movements}
    groups: list[tuple[int, list[dict[str, Any]]]] = []
    for index, segment in enumerate(segments):
        if (segment.get("presence") or {}).get("status") == "unclear":
            if not groups or groups[-1][1][-1] is not segments[index - 1]:
                groups.append((index, []))
            groups[-1][1].append(segment)
    result: list[dict[str, Any]] = []
    for index, group in groups:
        checks = [check["status"] for segment in group for check in (segment.get("identity_checks") or {}).values()]
        if "mismatch" not in checks or all(_only_the_way_differs(segment, cues, wanted) for segment in group):
            continue
        if index:
            before = segments[index - 1]["motion_episode"]["candidate_episode_id"]
            if cues[before].get("continues_into_next"):
                continue
        start, end = int(group[0]["start_frame"]), int(group[-1]["end_frame"])
        if any(item["start_frame"] <= end and start <= item["end_frame"] for item in findings):
            continue
        result.append({"kind": "left_out", "state": "boundary", "movement_ids": [segment["movement_id"] for segment in group],
                       "start_frame": start, "end_frame": end, "where": "unclear"})
    return result


# --- kicks -------------------------------------------------------------------------------


def kick_evidence(points: np.ndarray, side: str, start: int, end: int, fps: float, min_valid_ratio: float) -> dict[str, Any]:
    """Whether one leg kicked between two frames: ``seen``, ``not_seen``, ``unclear`` or ``not_visible``.

    ``points`` are quality-gated. The heights are shares of the leg's own length above the
    lowest standing height of the recording.
    """
    hip, knee, ankle = (11, 13, 15) if side == "left" else (12, 14, 16)
    result: dict[str, Any] = {"status": "not_visible", "side": side, "front_rise": None, "ankle_rise": None, "knee_rise": None,
                              "start_frame": int(start), "end_frame": int(end), "peak_frame": None}
    lengths = np.linalg.norm(points[:, hip] - points[:, knee], axis=1) + np.linalg.norm(points[:, knee] - points[:, ankle], axis=1)
    if np.isfinite(lengths).sum() < 10 or end <= start:
        return result
    leg = float(np.nanmedian(lengths))
    window = slice(int(start), int(end) + 1)
    feet = centered_median(points[window, ankle, 2], 3) - float(np.nanpercentile(points[:, ankle, 2], 5))
    knees = centered_median(points[window, knee, 2], 3) - float(np.nanpercentile(points[:, knee, 2], 20))
    across = points[window, 12] - points[window, 11]
    across = np.where(np.isfinite(across), across, points[window, 6] - points[window, 5])
    forward = np.stack([-across[:, 1], across[:, 0]], axis=1)
    length = np.linalg.norm(forward, axis=1)
    centre = (points[window, 11, :2] + points[window, 12, :2]) / 2.0
    centre = np.where(np.isfinite(centre), centre, points[window, hip, :2])
    with np.errstate(invalid="ignore", divide="ignore"):
        ahead = np.sum((points[window, ankle, :2] - centre) * forward, axis=1) / length / leg
    seen = np.isfinite(feet) & np.isfinite(knees) & np.isfinite(ahead)
    if not seen.any():
        return result
    front = np.where(seen & (ahead > FRONT_LEG_SHARE), feet, np.nan)
    rises = {"front_rise": float(np.nanmax(front)) / leg if np.isfinite(front).any() else 0.0,
             "ankle_rise": float(np.nanmax(feet[seen])) / leg, "knee_rise": float(np.nanmax(knees[seen])) / leg}
    result.update({key: round(value, 4) for key, value in rises.items()},
                  peak_frame=int(start + np.flatnonzero(seen)[int(np.argmax(feet[seen]))]))
    if max(rises["front_rise"], rises["ankle_rise"]) >= KICK_RAISE_LEG_SHARE:
        return {**result, "status": "seen"}
    if float(seen.mean()) < min_valid_ratio or _longest_gap(seen) > int(MAX_UNSEEN_KICK_SEC * fps + 1e-9):
        return result
    step = (rises["front_rise"] <= STEP_FRONT_RISE_LEG_SHARE and rises["ankle_rise"] <= STEP_ANKLE_RISE_LEG_SHARE
            and rises["knee_rise"] <= STEP_KNEE_RISE_LEG_SHARE)
    return {**result, "status": "not_seen" if step else "unclear"}


# --- what the rules report says ------------------------------------------------------------

# The catalogue's SQ-01 counts a missing, extra or displaced movement as a wrong movement
# (G-02); a second start has its own rule. A finding is a candidate for that rule.
FINDING_RULES = {"repeated": "G-02", "extra": "G-02", "left_out": "G-02", "wrong_hand": "G-02", "kick_missing": "G-02", "restarted": "G-08"}


def kick_finding(segment: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any] | None:
    """The finding of a movement whose kick was not seen, or None when nothing can be said."""
    if evidence["status"] not in {"not_seen", "unclear"}:
        return None
    # Where the movement's own place is in doubt, its kick may lie outside it.
    sure = evidence["status"] == "not_seen" and segment["label_status"] != "ambiguous"
    return {"kind": "kick_missing", "state": "candidate" if sure else "boundary", "movement_ids": [segment["movement_id"]],
            "start_frame": evidence["start_frame"], "end_frame": evidence["end_frame"], "evidence": evidence}


def form_findings(
    timeline: dict[str, Any], kicks: list[dict[str, Any]], spec: dict[str, Any], catalogue: dict[str, Any],
) -> list[dict[str, Any]]:
    """Every finding with the rule it is a candidate for, in time order. None carries points."""
    names = {movement["movement_id"]: movement["display_name"] for movement in spec["movements"]}
    rules = {rule["id"]: rule for rule in catalogue["rules"]}
    rows = []
    for number, item in enumerate(sorted([*timeline.get("sequence_findings", []), *kicks], key=lambda row: row["start_frame"]), start=1):
        rule = rules[FINDING_RULES[item["kind"]]]
        related = None if item["kind"] in {"restarted", "kick_missing", "wrong_hand"} else rules["SQ-01"]
        rows.append({
            "finding_id": f"SEQ{number:02d}", **item,
            "movement_id": item["movement_ids"][0], "movement_label": "; ".join(names[name] for name in item["movement_ids"]),
            "rule_id": rule["id"], "related_rule_id": related and related["id"],
            "source": "; ".join(entry["source"] for entry in (rule, related) if entry), "basis_label": catalogue["bases"][rule["basis"]]["label"],
            "score_effect": None, "deduction_points": None,
        })
    return rows


def _longest_gap(seen: np.ndarray) -> int:
    longest = current = 0
    for value in seen:
        current = 0 if value else current + 1
        longest = max(longest, current)
    return longest

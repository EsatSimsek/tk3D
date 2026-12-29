"""Synthetic WholeBody-133 performances with known phase events.

A test bench for the stand-alone segmentation: every movement of a PoomsaeSpec is
performed by a simple kinematic athlete (rigid upper body, feet that step, hands
that chamber and strike, kicks that rise, extend, retract and land), so the true
frame of every event is known by construction. Scenarios add what makes real
recordings hard: noise, missing samples, stray motion before the form, long pauses
and movements that flow into each other without a hold.

This is test data. It is never presented as a recording and never calibrates a
threshold against real labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

FPS = 60.0
PIPELINE_SMOOTHING_WINDOW = 11
_DIRECTIONS = {"initial_forward": 0.0, "initial_left": 90.0, "initial_backward": 180.0, "initial_right": -90.0}
_STANCES = {"ap_seogi": (0.65, 0.12), "ap_gubi": (0.95, 0.30)}
# Hand target in the body frame (x right, y forward, z up; pelvis centre at the origin
# horizontally). ``side`` is +1 for the right hand, -1 for the left.
_TARGETS = {
    "arae_makki": lambda side: (0.22 * side, 0.38, 0.72),
    "momtong_jireugi": lambda side: (0.0, 0.62, 1.30),
    "momtong_an_makki": lambda side: (0.02 * side, 0.38, 1.30),
    "eolgul_makki": lambda side: (0.05 * side, 0.22, 1.86),
}


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int = 0
    movement_count: int | None = None
    noise_m: float = 0.0
    dropout_ratio: float = 0.0
    hold_frames: tuple[int, int] = (18, 30)
    tempo: tuple[float, float] = (1.0, 1.0)
    stray_start: bool = False
    long_pause_after: tuple[int, ...] = ()
    flow_after: tuple[int, ...] = field(default_factory=tuple)
    # Movements the athlete leaves out (a skipped movement, an error the detector must name).
    left_out: tuple[str, ...] = ()
    # Movements done twice in a row, and movements done without the kick they should have.
    repeated: tuple[str, ...] = ()
    without_kick: tuple[str, ...] = ()
    # Movements done the wrong way round (degrees to the left of the right direction, in steps of
    # 90) and movements whose last technique the other hand does.
    turned: tuple[tuple[str, int], ...] = ()
    other_hand: tuple[str, ...] = ()
    # After this many movements the athlete goes back to the ready stance and starts again.
    restart_after: int | None = None
    # Frames the athlete waits in the chamber before striking (no error, only slow).
    chamber_pause: int = 0
    # Frames the athlete stays in the last stance, as the filming steps ask for.
    still_end: int = 0


def _bump(frames: np.ndarray, start: float, end: float) -> np.ndarray:
    phase = np.clip((frames - start) / max(end - start, 1e-9), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * phase)


def _rotation(degrees: float) -> np.ndarray:
    angle = np.radians(degrees)
    return np.asarray([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])


def _facing(degrees: float) -> np.ndarray:
    angle = np.radians(degrees)
    return np.asarray([-np.sin(angle), np.cos(angle)])


def _right(degrees: float) -> np.ndarray:
    angle = np.radians(degrees)
    return np.asarray([np.cos(angle), np.sin(angle)])


def _stance(movement: dict[str, Any]) -> tuple[str, float, float]:
    lead, _, kind = movement["stance"].partition("_")
    length, width = _STANCES[kind]
    return lead, length, width


def _side(name: str | None) -> float:
    return 1.0 if name == "right" else -1.0


def generate_performance(movements: list[dict[str, Any]], scenario: Scenario) -> dict[str, Any]:
    """Points [t,133,3], quality arrays and the true event frames of each movement."""
    rng = np.random.default_rng(scenario.seed)
    count = scenario.movement_count or len(movements)
    plan = _plan(movements[:count], scenario)
    # Key states over time, filled movement by movement.
    events: list[dict[str, Any]] = []
    cursor = 0
    stray = None
    if scenario.stray_start:
        stray = (10, 60)
        cursor = 70 + int(rng.integers(40, 80))
    else:
        cursor = 60
    heading = 0.0
    feet = {"left": np.asarray([-0.12, 0.0]), "right": np.asarray([0.12, 0.0])}
    for index, movement in enumerate(plan):
        tempo = float(rng.uniform(*scenario.tempo))
        start = cursor
        if movement["movement_id"] == _READY_AGAIN:
            home = {"left": np.asarray([-0.12, 0.0]), "right": np.asarray([0.12, 0.0])}
            events.append({"movement": movement, "start": start, "back": (start, start + 60), "heading_from": heading,
                           "feet_from": {key: value.copy() for key, value in feet.items()}, "feet_to": home})
            heading, feet, cursor = 0.0, {key: value.copy() for key, value in home.items()}, start + 60 + 90
            continue
        target_heading = _DIRECTIONS[movement["direction"]]
        turn = float((target_heading - heading + 180.0) % 360.0 - 180.0)
        lead, length, width = _stance(movement)
        rear = "right" if lead == "left" else "left"
        forward, right = _facing(target_heading), _right(target_heading)
        new_lead = feet[rear] + forward * length + right * (width * (-1.0 if lead == "left" else 1.0))
        moves_foot = float(np.linalg.norm(new_lead - feet[lead])) > 0.05
        techniques = [item for item in movement["techniques"] if item["technique_id"] != "kihap"]
        kick = next((item for item in techniques if item["technique_id"] == "ap_chagi"), None)
        hand = next((item for item in techniques if item["technique_id"] != "ap_chagi"), None)
        chamber_end = start + 18 * tempo
        truth: dict[str, Any] = {"movement_id": movement["movement_id"], "start": start}
        row: dict[str, Any] = {
            "movement": movement, "start": start, "heading_from": heading, "heading_to": target_heading,
            "feet_from": {key: value.copy() for key, value in feet.items()}, "lead": lead, "rear": rear,
            "new_lead": new_lead, "moves_foot": moves_foot, "hand": hand, "kick": kick,
        }
        if abs(turn) > 1.0:
            row["turn"] = (start + 4 * tempo, start + (8 + abs(turn) / 6.0) * tempo)
            truth["turn"] = row["turn"][0]
        if kick is not None:
            kick_on = start + 6 * tempo
            apex = kick_on + 16 * tempo
            retract_end = apex + 10 * tempo
            land = retract_end + 10 * tempo
            row["kick"] = {"on": kick_on, "apex": apex, "retract_end": retract_end, "land": land,
                           "side": kick["side"]}
            truth.update(kick_execution=kick_on, kick_apex=apex, rechamber=apex, landing=land)
            motion_end = land
        elif moves_foot:
            step_on = start + (6 + (abs(turn) / 12.0 if abs(turn) > 1 else 2)) * tempo
            row["step"] = (step_on, step_on + 24 * tempo)
            truth["step"] = step_on
            motion_end = row["step"][1]
        else:
            motion_end = chamber_end
        if "turn" in row:
            motion_end = max(motion_end, row["turn"][1])
        if movement["stance"].endswith("ap_gubi") and "weight_transfer" in movement["phases"]:
            wt_on = motion_end - 2 * tempo
            row["weight_transfer"] = (wt_on, wt_on + 14 * tempo)
            truth["weight_transfer"] = wt_on
            motion_end = row["weight_transfer"][1]
        exec_on = max(chamber_end, motion_end - 8 * tempo) + scenario.chamber_pause
        exec_end = exec_on + 15 * tempo
        row["execution"] = (exec_on, exec_end)
        execution_key = "punch_execution" if kick is not None else "execution"
        truth[execution_key] = (exec_on + exec_end) / 2.0
        truth["fixation"] = exec_end
        hold = 0 if index in scenario.flow_after else int(rng.integers(*scenario.hold_frames))
        if index in scenario.long_pause_after:
            hold += 180
        row["end"] = exec_end
        cursor = int(np.ceil(exec_end)) + hold
        events.append(row)
        truth = {key: (round(float(value), 2) if isinstance(value, (int, float)) and key != "movement_id" else value)
                 for key, value in truth.items()}
        row["truth"] = truth
        heading = target_heading
        if moves_foot or kick is not None:
            feet[lead] = new_lead
    frame_count = cursor + 40 + scenario.still_end
    points = _render(events, frame_count, stray)
    valid = np.ones(points.shape[:2], dtype=bool)
    if scenario.noise_m > 0:
        # Per-frame jitter of ``noise_m`` passed through the pipeline's centred
        # moving average (smoothing_window 11), as the recorded 3D pose is.
        jitter = rng.normal(0.0, scenario.noise_m, size=points.shape)
        kernel = np.ones(PIPELINE_SMOOTHING_WINDOW) / PIPELINE_SMOOTHING_WINDOW
        jitter = np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="same"), 0, jitter)
        points = points + jitter
    if scenario.dropout_ratio > 0:
        drop = rng.random(points.shape[:2]) < scenario.dropout_ratio
        valid &= ~drop
        points[drop] = np.nan
    quality = {
        "reliability_valid_mask": valid,
        "used_cameras": np.where(valid, 2, 0),
        "reprojection_error": np.where(valid, 1.0, np.nan),
    }
    return {"points": points, "quality": quality, "fps": FPS, "frame_count": frame_count,
            "truth": [row["truth"] for row in events if "truth" in row], "scenario": scenario.name}


_READY_AGAIN = "READY"


def _plan(movements: list[dict[str, Any]], scenario: Scenario) -> list[dict[str, Any]]:
    """What the athlete really does, the errors of the scenario included."""
    plan = []
    for movement in movements:
        name = movement["movement_id"]
        if name in scenario.left_out:
            continue
        if name in scenario.without_kick:
            movement = {**movement, "techniques": [item for item in movement["techniques"] if item["technique_id"] != "ap_chagi"]}
        for turned, degrees in scenario.turned:
            if name == turned:
                ways = sorted(_DIRECTIONS, key=lambda way: _DIRECTIONS[way] % 360.0)
                movement = {**movement, "direction": ways[(ways.index(movement["direction"]) + degrees // 90) % 4]}
        if name in scenario.other_hand:
            movement = {**movement, "techniques": [
                item if item["technique_id"] in {"ap_chagi", "kihap"} else {**item, "side": "left" if item["side"] == "right" else "right"}
                for item in movement["techniques"]]}
        plan += [movement] * (2 if name in scenario.repeated else 1)
    if scenario.restart_after is not None:
        plan = [*plan[:scenario.restart_after], {"movement_id": _READY_AGAIN}, *plan]
    return plan


def _body_pose() -> np.ndarray:
    pose = np.zeros((133, 3), dtype=float)
    body = {
        0: (0.0, 0.09, 1.66), 1: (-0.03, 0.07, 1.70), 2: (0.03, 0.07, 1.70), 3: (-0.08, 0.0, 1.68), 4: (0.08, 0.0, 1.68),
        5: (-0.20, 0.0, 1.45), 6: (0.20, 0.0, 1.45), 7: (-0.24, 0.02, 1.17), 8: (0.24, 0.02, 1.17),
        11: (-0.12, 0.0, 0.95), 12: (0.12, 0.0, 0.95),
    }
    for joint, value in body.items():
        pose[joint] = value
    pose[23:91] = pose[0] + np.linspace([-0.06, 0.0, -0.08], [0.06, 0.02, 0.06], 68)
    return pose


_READY_HANDS = {"left": np.asarray([-0.12, 0.18, 1.0]), "right": np.asarray([0.12, 0.18, 1.0])}
_HAND_OFFSETS = np.linspace([-0.03, 0.02, -0.02], [0.03, 0.08, 0.02], 21)


def _render(events: list[dict[str, Any]], frame_count: int, stray: tuple[int, int] | None) -> np.ndarray:
    frames = np.arange(frame_count, dtype=float)
    base = _body_pose()
    points = np.zeros((frame_count, 133, 3), dtype=float)
    for frame in range(frame_count):
        state = _state_at(events, float(frame))
        heading, pelvis_xy, feet, hands, lift = state
        if stray is not None and frame < stray[1] + 10:
            walk = _bump(frames[frame:frame + 1], *stray)[0]
            heading = heading + 30.0 * (1.0 - walk)
            pelvis_xy = pelvis_xy + np.asarray([0.0, -0.8]) * (1.0 - walk)
            feet = {key: value + np.asarray([0.0, -0.8]) * (1.0 - walk) for key, value in feet.items()}
        rotation = _rotation(heading)
        pose = base.copy()
        for side, joint_wrist, joint_elbow, offset in (("left", 9, 7, 91), ("right", 10, 8, 112)):
            pose[joint_wrist] = hands[side]
            pose[joint_elbow] = (pose[5 if side == "left" else 6] + hands[side]) / 2.0 + np.asarray([0.0, -0.04, -0.05])
            pose[offset:offset + 21] = hands[side] + _HAND_OFFSETS * np.asarray([_side(side), 1.0, 1.0])
        world = pose @ rotation.T
        world[:, :2] += pelvis_xy
        for side, hip, knee, ankle, toes in (("left", 11, 13, 15, (17, 18, 19)), ("right", 12, 14, 16, (20, 21, 22))):
            foot = np.asarray([feet[side][0], feet[side][1], 0.08 + lift.get(side, 0.0)])
            reach = lift.get(f"{side}_reach")
            if reach is not None:
                foot = reach
            world[ankle] = foot
            world[knee] = (world[hip] + foot) / 2.0 + np.append(_facing(heading) * 0.05, 0.0)
            toe_dir = np.append(_facing(heading) * 0.13, -0.06)
            world[toes[0]] = foot + toe_dir + np.append(_right(heading) * 0.02, 0.0)
            world[toes[1]] = foot + toe_dir - np.append(_right(heading) * 0.03, 0.0)
            world[toes[2]] = foot - np.append(_facing(heading) * 0.06, 0.06)
        points[frame] = world
    return points


def _state_at(events: list[dict[str, Any]], frame: float):
    heading = 0.0
    feet = {"left": np.asarray([-0.12, 0.0]), "right": np.asarray([0.12, 0.0])}
    hands = {key: value.copy() for key, value in _READY_HANDS.items()}
    lift: dict[str, Any] = {}
    shift = 0.0
    for row in events:
        if frame < row["start"]:
            break
        movement = row["movement"]
        f = np.asarray([frame])
        if "back" in row:
            amount = _bump(f, *row["back"])[0]
            heading = row["heading_from"] + float((0.0 - row["heading_from"] + 180) % 360 - 180) * amount
            feet = {key: row["feet_from"][key] + (row["feet_to"][key] - row["feet_from"][key]) * amount for key in feet}
            hands = {key: hands[key] + (_READY_HANDS[key] - hands[key]) * amount for key in hands}
            shift, lift = shift * (1.0 - amount), {}
            continue
        if "turn" in row:
            heading = row["heading_from"] + float((row["heading_to"] - row["heading_from"] + 180) % 360 - 180) * _bump(f, *row["turn"])[0]
        else:
            heading = row["heading_to"]
        feet = {key: value.copy() for key, value in row["feet_from"].items()}
        lead = row["lead"]
        if row.get("kick") is not None and isinstance(row["kick"], dict):
            kick = row["kick"]
            side = kick["side"]
            start_xy = row["feet_from"][side]
            target = row["new_lead"] if side == lead else start_xy
            forward = np.append(_facing(row["heading_to"]), 0.0)
            ground = np.append(start_xy, 0.08)
            apex = ground + forward * 0.55 + np.asarray([0.0, 0.0, 0.85])
            chamber = ground + forward * 0.25 + np.asarray([0.0, 0.0, 0.45])
            landing = np.append(target, 0.08)
            if frame < kick["on"]:
                position = ground
            elif frame < kick["apex"]:
                position = ground + (apex - ground) * _bump(f, kick["on"], kick["apex"])[0]
            elif frame < kick["retract_end"]:
                position = apex + (chamber - apex) * _bump(f, kick["apex"], kick["retract_end"])[0]
            else:
                position = chamber + (landing - chamber) * _bump(f, kick["retract_end"], kick["land"])[0]
            lift = {f"{side}_reach": position}
            if frame >= kick["land"]:
                feet[side] = target
                lift = {}
        elif "step" in row:
            amount = _bump(f, *row["step"])[0]
            feet[lead] = row["feet_from"][lead] + (row["new_lead"] - row["feet_from"][lead]) * amount
            lift = {lead: 0.06 * np.sin(np.pi * amount)}
        shift = 0.15 * _bump(f, *row["weight_transfer"])[0] if "weight_transfer" in row else (0.15 if movement["stance"].endswith("ap_gubi") else 0.0)
        hand = row["hand"]
        side = hand["side"] if hand else "right"
        other = "left" if side == "right" else "right"
        sign = _side(side)
        chamber_hand = np.asarray([-0.18 * sign, 0.05, 1.40]) if "makki" in (hand or {}).get("technique_id", "") else np.asarray([0.18 * sign, -0.04, 1.02])
        target = np.asarray(_TARGETS.get((hand or {}).get("technique_id"), _TARGETS["momtong_jireugi"])(sign))
        hip = np.asarray([0.18 * -sign, -0.02, 1.0])
        chamber_amount = _bump(f, row["start"], row["start"] + 18)[0]
        strike = _bump(f, *row["execution"])[0]
        previous_active = hands[side].copy()
        previous_other = hands[other].copy()
        hands[side] = previous_active + (chamber_hand - previous_active) * chamber_amount
        hands[side] = hands[side] + (target - hands[side]) * strike
        hands[other] = previous_other + (np.asarray([0.10 * -sign, 0.40, 1.25]) - previous_other) * chamber_amount
        hands[other] = hands[other] + (hip - hands[other]) * strike
    pelvis = (feet["left"] + feet["right"]) / 2.0
    if events and frame >= events[0]["start"]:
        lead_xy = feet[[row for row in events if row["start"] <= frame][-1].get("lead", "left")]
        pelvis = pelvis + (lead_xy - pelvis) * shift
    return heading, pelvis, feet, hands, lift

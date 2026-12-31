"""Geometric measures read by the Taegeuk 1 technique-rule catalogue.

Each measure follows the source definition of its rule and its reference frame:

* stance, foot and midline quantities use the horizontal movement direction, never
  the shoulder line or the line between the feet (an opened torso is correct, and
  stance width alone turns the foot-to-foot line);
* heights use gravity; joint angles need no frame;
* a length that is compared with a drawing is divided by the athlete's own trunk
  length, because a drawing has no centimetres.

Positions are read from joint centres. The skeleton has no skin surface, so a
"one fist of space" gap is never measured as a gap: it is compared, between the same
joint centres, with the drawing that shows the mistake.

A measure returns ``None`` when a required point is missing. It may return
``(value, extra_uncertainty)`` when its own geometry adds uncertainty; a range measure
may add the ``(first, last)`` frames it read.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from src.frame_windows import frames_at_rate, radius_at_rate
from src.poomsae_scoring.pose_geometry import (
    FACE_OFFSET,
    _angle,
    _centres,
    _idx,
    _foot_axis,
    _foot_centre,
    _foot_part,
    _hand_centre,
    _hand_point,
    _head_forward,
    _horizontal_angle,
    _pt,
    _torso_forward,
    _unit,
)

UP = np.asarray([0.0, 0.0, 1.0])
CM = 100.0
BROWS = tuple(FACE_OFFSET + index for index in range(17, 27))
MIN_BROW_POINTS = 6
# Engineering estimate, not a validated error: the movement directions come from the
# athlete's own ready stance. It widens the lateral offset of points far in front.
DIRECTION_REFERENCE_UNCERTAINTY_DEG = 8.0
# Engineering estimate for the facing read from the two hip points.
PELVIS_FACING_UNCERTAINTY_DEG = 8.0
MIN_HEAD_DEPTH_M = 0.05  # a shorter nose-to-ears distance is a collapsed head
# A point counts as "in its final place" from its last frame further away than this.
SETTLED_M = 0.04
# The point error every allowance must cover (AD-065). A 1 cm error moves a point's
# distance from its final place by up to 1 cm, so the settling frame is also read with
# thresholds 1 cm tighter and looser; the spread of those readings is added to the
# timing allowance.
POINT_ERROR_M = 0.01
# How far that error can move one side of the palm against the other (1.96 sigma, two points).
PALM_EDGE_ERROR_M = 1.96 * math.sqrt(2.0) * POINT_ERROR_M
# Measures whose allowance was read against motion capture (AD-098: everyday movements, two
# cameras), not estimated. The page says so.
MEASURED_ALLOWANCES = frozenset({"elbow_angle_deg", "hikite_forward_cm", "elbow_above_wrist_cm", "knee_past_toe_cm"})
# Index to little-finger knuckle of the palm on which the catalogue's allowance was computed.
PALM_WIDTH_M = 0.06

WINDOW, RANGE = "fixation_window", "movement_range"


@dataclass(frozen=True)
class RuleContext:
    """Everything a measure may read for one movement (or the ready stance)."""

    arrays: Mapping[str, Any]
    anchors: Mapping[str, int]
    start: int
    end: int
    fixation: int
    fps: float
    lead: str
    rear: str
    active: str
    reaction: str
    kick: str | None = None
    target: np.ndarray | None = None
    initial_forward: np.ndarray | None = None
    technique: str | None = None
    next_start: int | None = None
    next_move: int | None = None  # the next movement's first step, turn or kick
    foot_length_reference_m: float | None = None
    trunk_length_m: float | None = None
    # A factory: Python 3.11 refuses a mapping proxy as a plain default.
    ready_head: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    min_valid_ratio: float = 0.75
    params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def support(self) -> str | None:
        return None if self.kick is None else ("right" if self.kick == "left" else "left")

    @property
    def strike(self) -> int:
        return int(next((self.anchors[name] for name in ("punch_execution", "execution") if name in self.anchors), self.fixation))


@dataclass(frozen=True)
class RuleMeasure:
    measure_id: str
    label: str
    unit: str
    kind: str
    fn: Callable[..., Any]
    landmarks: tuple[str, ...]
    needs_feet_order: bool = False
    needs_facing: bool = False
    needs_seen_toe: str | None = None  # "lead", "rear" or "both": the foot whose heading it reads
    needs_seen_wrist: bool = False  # reads the exact place of the pulled-back wrist
    at_kick: bool = False  # read during the kick, not at the technique's end
    # The same thing read another way; None where that is not possible. A state holds only when both agree.
    second: Callable[[RuleContext], float | None] | None = None
    # A one-sided limit says nothing about values below this: they are measured, never called right.
    silent_below: float | None = None
    # Says itself where the athlete looks or points; it cannot also be read along the athlete's own direction.
    tells_direction: bool = False


# --- geometry helpers -------------------------------------------------------------


def _point(ctx: RuleContext, frame: int, name: str) -> np.ndarray | None:
    return _pt(ctx.arrays, frame, name)


def _direction(vector: np.ndarray | None) -> np.ndarray | None:
    return None if vector is None else _unit(np.asarray([vector[0], vector[1], 0.0], dtype=float))


def _lateral(ctx: RuleContext) -> np.ndarray | None:
    """The athlete's right when facing the movement direction."""
    forward = _direction(ctx.target)
    return None if forward is None else np.cross(forward, UP)


def _outward_sign(side: str) -> float:
    return 1.0 if side == "right" else -1.0


def _joint_angle(ctx: RuleContext, frame: int, side: str, joints: tuple[str, str, str]) -> float | None:
    a, b, c = (_point(ctx, frame, f"{side}_{joint}") for joint in joints)
    return None if a is None or b is None or c is None else _angle(a - b, c - b)


def _knee(ctx: RuleContext, frame: int, side: str) -> float | None:
    return _joint_angle(ctx, frame, side, ("hip", "knee", "ankle"))


def _elbow(ctx: RuleContext, frame: int, side: str) -> float | None:
    return _joint_angle(ctx, frame, side, ("shoulder", "elbow", "wrist"))


def _trunk_centre(ctx: RuleContext, frame: int) -> np.ndarray | None:
    shoulders, hips = _centres(ctx.arrays, frame)
    return None if shoulders is None or hips is None else (shoulders + hips) / 2.0


def _trunk_percent(ctx: RuleContext, frame: int, point: np.ndarray | None) -> float | None:
    """Height on the trunk: 0 at the hip line, 100 at the shoulder line."""
    shoulders, hips = _centres(ctx.arrays, frame)
    if point is None or shoulders is None or hips is None or shoulders[2] - hips[2] <= 0.1:
        return None
    return float(100.0 * (point[2] - hips[2]) / (shoulders[2] - hips[2]))


def _of_trunk(ctx: RuleContext, result: Any) -> Any:
    """A length in centimetres, with its extra allowance, as a percentage of the trunk length."""
    if result is None or not ctx.trunk_length_m:
        return None
    value, extra = result if isinstance(result, tuple) else (result, 0.0)
    return value / ctx.trunk_length_m, extra / ctx.trunk_length_m


def _lateral_offset(ctx: RuleContext, point: np.ndarray | None, origin: np.ndarray | None, side: str) -> Any:
    """Signed offset across the movement direction; positive is towards ``side``."""
    forward, lateral = _direction(ctx.target), _lateral(ctx)
    if point is None or origin is None or forward is None or lateral is None:
        return None
    delta = point - origin
    depth = abs(float(np.dot(delta, forward)))
    extra = CM * depth * float(np.tan(np.radians(DIRECTION_REFERENCE_UNCERTAINTY_DEG)))
    return CM * float(np.dot(delta, lateral)) * _outward_sign(side), extra


def _outward_foot_angle(ctx: RuleContext, frame: int, side: str) -> Any:
    """Signed foot heading from the movement direction; positive turns outward.

    A foot has one length, so a locally wrong skeleton foot length shows the size of
    the point error there; the same error across the foot turns its heading.
    """
    forward, lateral, axis = _direction(ctx.target), _lateral(ctx), _direction(_foot_axis(ctx.arrays, frame, side))
    if forward is None or lateral is None or axis is None:
        return None
    angle = float(np.degrees(np.arctan2(np.dot(axis, lateral), np.dot(axis, forward))))
    extra = 0.0
    heel, toe = _foot_part(ctx.arrays, frame, side, "heel"), _foot_part(ctx.arrays, frame, side, "big_toe")
    if ctx.foot_length_reference_m and heel is not None and toe is not None:
        relative = float(np.linalg.norm(toe - heel)) / ctx.foot_length_reference_m - 1.0
        extra = float(np.degrees(np.arctan(abs(relative))))
    return angle * _outward_sign(side), extra


def _wrist_bend(ctx: RuleContext, frame: int, side: str) -> float | None:
    elbow, wrist = _point(ctx, frame, f"{side}_elbow"), _hand_point(ctx.arrays, frame, side, "wrist")
    middle = _hand_point(ctx.arrays, frame, side, "middle_mcp")
    return None if elbow is None or wrist is None or middle is None else _angle(wrist - elbow, middle - wrist)


def _heel_lift(ctx: RuleContext, frame: int, side: str | None) -> float | None:
    if side is None:
        return None
    heel, toe = _foot_part(ctx.arrays, frame, side, "heel"), _foot_part(ctx.arrays, frame, side, "big_toe")
    return None if heel is None or toe is None else CM * float(heel[2] - toe[2])


def _brow_centre(ctx: RuleContext, frame: int) -> np.ndarray | None:
    points = [point for index in BROWS if (point := _idx(ctx.arrays, frame, index)) is not None]
    return None if len(points) < MIN_BROW_POINTS else np.median(np.asarray(points), axis=0)


def _distance_cm(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    return None if a is None or b is None else CM * float(np.linalg.norm(a - b))


def _minmax(values: tuple[float | None, ...], choose: Callable[..., float]) -> float | None:
    return None if any(value is None for value in values) else float(choose(values))


# --- fixation-window measures (one value per frame) -------------------------------


def torso_opening(ctx: RuleContext, frame: int) -> float | None:
    return _horizontal_angle(_torso_forward(ctx.arrays, frame), _direction(ctx.target))


def head_error(ctx: RuleContext, frame: int) -> float | None:
    return _horizontal_angle(_head_forward(ctx.arrays, frame), _direction(ctx.target))


def _head_pitch(ctx: RuleContext, frame: int, side: str, depth: float) -> float | None:
    """Head pitch from one ear: its height below the nose over the head's own depth.

    The line from an ear to the nose also runs sideways, which hides about a third of
    the tilt. Only its height is read here, so the sideways part cannot matter.
    """
    ear, nose = _point(ctx, frame, f"{side}_ear"), _point(ctx, frame, "nose")
    if ear is None or nose is None:
        return None
    return float(np.degrees(np.arcsin(np.clip((nose[2] - ear[2]) / depth, -1.0, 1.0))))


def ready_head(ctx: RuleContext) -> dict[str, float]:
    """Head depth (metres) and each ear's pitch in the ready stance, where both ears are seen."""
    frames = range(ctx.start, ctx.end + 1)
    depths = []
    for frame in frames:
        left, right, nose = (_point(ctx, frame, name) for name in ("left_ear", "right_ear", "nose"))
        if left is not None and right is not None and nose is not None:
            depths.append(float(np.linalg.norm(nose - (left + right) / 2.0)))
    if not depths or len(depths) < ctx.min_valid_ratio * len(frames) or np.median(depths) < MIN_HEAD_DEPTH_M:
        return {}
    depth = float(np.median(depths))
    pitches = {
        side: [pitch for frame in frames if (pitch := _head_pitch(ctx, frame, side, depth)) is not None]
        for side in ("left", "right")
    }
    return {"depth": depth, **{side: float(np.median(values)) for side, values in pitches.items()}}


def head_down(ctx: RuleContext, frame: int) -> float | None:
    """Head tilt below the athlete's own ready stance; positive is down.

    In profile the far ear is hidden and its guessed point exaggerated the tilt by
    about 10 degrees, so each ear is compared with itself and the smaller tilt is kept.
    """
    if not ctx.ready_head:
        return None
    drops = [
        ctx.ready_head[side] - pitch for side in ("left", "right")
        if (pitch := _head_pitch(ctx, frame, side, ctx.ready_head["depth"])) is not None
    ]
    return min(drops) if drops else None


def facing_error(ctx: RuleContext, frame: int) -> Any:
    """Mean of the head and lead-foot errors; their disagreement widens the interval."""
    head = head_error(ctx, frame)
    foot = _horizontal_angle(_direction(_foot_axis(ctx.arrays, frame, ctx.lead)), _direction(ctx.target))
    return None if head is None or foot is None else ((head + foot) / 2.0, abs(head - foot) / 2.0)


def body_turn(ctx: RuleContext, frame: int) -> Any:
    """Signed turn of the athlete away from the movement direction, positive to the athlete's right.

    Mean of the head and the front foot, as in SQ-02; half their difference widens it, so a head
    or a foot turned alone is no turned body. Neither moves when a stance is short, long, narrow
    or wide, or a hand is off the middle. The trunk and the pelvis turn with the technique, and a
    line through both feet is the stance itself, so none of them can tell the two apart.
    """
    forward, lateral = _direction(ctx.target), _lateral(ctx)
    lines = _head_forward(ctx.arrays, frame), _direction(_foot_axis(ctx.arrays, frame, ctx.lead))
    if forward is None or lateral is None or any(line is None for line in lines):
        return None
    head, foot = (float(np.degrees(np.arctan2(np.dot(line, lateral), np.dot(line, forward)))) for line in lines)
    return (head + foot) / 2.0, abs(head - foot) / 2.0


def along_own_direction(ctx: RuleContext, turned_deg: float) -> RuleContext:
    """The same movement, read as if the athlete's own direction were the required one."""
    forward, lateral, angle = _direction(ctx.target), _lateral(ctx), np.radians(turned_deg)
    return ctx if forward is None or lateral is None else replace(ctx, target=forward * np.cos(angle) + lateral * np.sin(angle))


def front_foot_angle(ctx: RuleContext, frame: int) -> Any:
    return _outward_foot_angle(ctx, frame, ctx.lead)


def rear_foot_angle(ctx: RuleContext, frame: int) -> Any:
    return _outward_foot_angle(ctx, frame, ctx.rear)


def largest_toe_out(ctx: RuleContext, frame: int) -> Any:
    values = [_outward_foot_angle(ctx, frame, side) for side in ("left", "right")]
    return None if any(value is None for value in values) else max(values, key=lambda item: abs(item[0]))


def least_knee_angle(ctx: RuleContext, frame: int) -> float | None:
    return _minmax((_knee(ctx, frame, "left"), _knee(ctx, frame, "right")), min)


def rear_knee_angle(ctx: RuleContext, frame: int) -> float | None:
    return _knee(ctx, frame, ctx.rear)


def stance_length(ctx: RuleContext, frame: int) -> float | None:
    """Rear heel to front big toe along the movement direction."""
    toe = _foot_part(ctx.arrays, frame, ctx.lead, "big_toe")
    heel = _foot_part(ctx.arrays, frame, ctx.rear, "heel")
    forward = _direction(ctx.target)
    return None if toe is None or heel is None or forward is None else CM * float(np.dot(toe - heel, forward))


def toe_to_toe(ctx: RuleContext, frame: int) -> float | None:
    """Rear to front big toe along the movement direction: the space between the feet plus the front foot.

    Skeleton toes and heels lie inside the foot outline, which makes a toe-to-heel space
    look larger than it is. Between the same point of both feet that offset cancels.
    """
    lead = _foot_part(ctx.arrays, frame, ctx.lead, "big_toe")
    rear = _foot_part(ctx.arrays, frame, ctx.rear, "big_toe")
    forward = _direction(ctx.target)
    return None if lead is None or rear is None or forward is None else CM * float(np.dot(lead - rear, forward))


def heel_gap(ctx: RuleContext, frame: int) -> Any:
    """Heel-centre spacing across the direction; negative means crossed."""
    lead = _foot_part(ctx.arrays, frame, ctx.lead, "heel")
    rear = _foot_part(ctx.arrays, frame, ctx.rear, "heel")
    return _lateral_offset(ctx, lead, rear, ctx.lead)


def ready_foot_gap(ctx: RuleContext, frame: int) -> float | None:
    left, right = (_foot_centre(ctx.arrays, frame, side) for side in ("left", "right"))
    lateral = _lateral(ctx)
    return None if left is None or right is None or lateral is None else CM * abs(float(np.dot(right - left, lateral)))


def ready_fist_gap(ctx: RuleContext, frame: int) -> float | None:
    return _distance_cm(_hand_centre(ctx.arrays, frame, "left"), _hand_centre(ctx.arrays, frame, "right"))


def largest_wrist_bend(ctx: RuleContext, frame: int) -> float | None:
    return _minmax((_wrist_bend(ctx, frame, "left"), _wrist_bend(ctx, frame, "right")), max)


def torso_lean(ctx: RuleContext, frame: int) -> float | None:
    shoulders, hips = _centres(ctx.arrays, frame)
    return None if shoulders is None or hips is None else _angle(shoulders - hips, UP)


def torso_lean_forward(ctx: RuleContext, frame: int) -> float | None:
    """Trunk lean along the movement direction; negative leans backward."""
    (shoulders, hips), forward = _centres(ctx.arrays, frame), _direction(ctx.target)
    if shoulders is None or hips is None or forward is None:
        return None
    trunk = shoulders - hips
    return float(np.degrees(np.arctan2(np.dot(trunk, forward), trunk[2])))


def knee_past_toe(ctx: RuleContext, frame: int) -> float | None:
    """Front knee minus big toe along the front foot; 0 is vertically above the toe."""
    knee = _point(ctx, frame, f"{ctx.lead}_knee")
    toe = _foot_part(ctx.arrays, frame, ctx.lead, "big_toe")
    axis = _direction(_foot_axis(ctx.arrays, frame, ctx.lead))
    return None if knee is None or toe is None or axis is None else CM * float(np.dot(knee - toe, axis))


def rear_heel_lift(ctx: RuleContext, frame: int) -> float | None:
    return _heel_lift(ctx, frame, ctx.rear)


def fist_lateral(ctx: RuleContext, frame: int) -> Any:
    return _of_trunk(
        ctx,
        _lateral_offset(ctx, _hand_centre(ctx.arrays, frame, ctx.active), _trunk_centre(ctx, frame), ctx.active),
    )


def fist_height_from_shoulder(ctx: RuleContext, frame: int) -> float | None:
    fist, shoulders = _hand_centre(ctx.arrays, frame, ctx.active), _centres(ctx.arrays, frame)[0]
    return None if fist is None or shoulders is None else CM * float(fist[2] - shoulders[2])


def fist_trunk_height(ctx: RuleContext, frame: int) -> float | None:
    return _trunk_percent(ctx, frame, _hand_centre(ctx.arrays, frame, ctx.active))


def technique_zone_margin(ctx: RuleContext, frame: int) -> float | None:
    """Distance from the striking wrist to the nearest zone edge; negative is outside."""
    height = _trunk_percent(ctx, frame, _point(ctx, frame, f"{ctx.active}_wrist"))
    zone = ctx.params.get("zones", {}).get(ctx.technique)
    if height is None or zone is None:
        return None
    low, high = zone
    margins = [] if low is None else [height - low]
    margins += [] if high is None else [high - height]
    return min(margins) if margins else None


def fist_to_thigh_axis(ctx: RuleContext, frame: int) -> Any:
    fist = _hand_centre(ctx.arrays, frame, ctx.active)
    hip, knee = _point(ctx, frame, f"{ctx.active}_hip"), _point(ctx, frame, f"{ctx.active}_knee")
    if fist is None or hip is None or knee is None:
        return None
    thigh = knee - hip
    length = float(np.dot(thigh, thigh))
    if length <= 1e-9:
        return None
    nearest = hip + float(np.clip(np.dot(fist - hip, thigh) / length, 0.0, 1.0)) * thigh
    return _of_trunk(ctx, _distance_cm(fist, nearest))


def arm_to_leg_lateral(ctx: RuleContext, frame: int) -> Any:
    return _of_trunk(ctx, _lateral_offset(
        ctx, _point(ctx, frame, f"{ctx.active}_wrist"), _point(ctx, frame, f"{ctx.active}_knee"), ctx.active
    ))


def elbow_angle(ctx: RuleContext, frame: int) -> float | None:
    return _elbow(ctx, frame, ctx.active)


def wrist_bend(ctx: RuleContext, frame: int) -> float | None:
    return _wrist_bend(ctx, frame, ctx.active)


def elbow_above_wrist(ctx: RuleContext, frame: int) -> float | None:
    elbow, wrist = _point(ctx, frame, f"{ctx.active}_elbow"), _point(ctx, frame, f"{ctx.active}_wrist")
    return None if elbow is None or wrist is None else CM * float(elbow[2] - wrist[2])


def hikite_forward(ctx: RuleContext, frame: int) -> Any:
    """Pulling wrist ahead of the hip joint on its side, along the pelvis facing."""
    hips = {side: _point(ctx, frame, f"{side}_hip") for side in ("left", "right")}
    wrist = _point(ctx, frame, f"{ctx.reaction}_wrist")
    if wrist is None or hips["left"] is None or hips["right"] is None:
        return None
    across = _direction(hips["right"] - hips["left"])
    if across is None:
        return None
    delta = wrist - hips[ctx.reaction]
    extra = CM * abs(float(np.dot(delta, across))) * float(np.tan(np.radians(PELVIS_FACING_UNCERTAINTY_DEG)))
    return CM * float(np.dot(delta, np.cross(UP, across))), extra


def wrist_to_brow(ctx: RuleContext, frame: int) -> float | None:
    return _distance_cm(_point(ctx, frame, f"{ctx.active}_wrist"), _brow_centre(ctx, frame))


def forearm_above_brow(ctx: RuleContext, frame: int) -> Any:
    elbow, wrist = _point(ctx, frame, f"{ctx.active}_elbow"), _point(ctx, frame, f"{ctx.active}_wrist")
    brow = _brow_centre(ctx, frame)
    if elbow is None or wrist is None or brow is None:
        return None
    return _of_trunk(ctx, CM * float((elbow[2] + wrist[2]) / 2.0 - brow[2]))


def wrist_to_head_midline(ctx: RuleContext, frame: int) -> Any:
    return _of_trunk(ctx, _lateral_offset(
        ctx, _point(ctx, frame, f"{ctx.active}_wrist"), _brow_centre(ctx, frame), ctx.active
    ))


def forearm_tilt(ctx: RuleContext, frame: int) -> float | None:
    """Elevation of elbow-to-wrist above horizontal."""
    elbow, wrist = _point(ctx, frame, f"{ctx.active}_elbow"), _point(ctx, frame, f"{ctx.active}_wrist")
    if elbow is None or wrist is None:
        return None
    forearm = wrist - elbow
    return float(np.degrees(np.arctan2(forearm[2], np.linalg.norm(forearm[:2]))))


def palm_from_down(ctx: RuleContext, frame: int) -> Any:
    """Angle between the palm normal and straight down (0 = palm faces the floor).

    The same point error turns a palm that is measured narrow further, so the allowance
    grows with it. Once the error is as large as the palm it alone can turn the palm by
    45 degrees, and the direction says nothing (AD-082).
    """
    wrist, middle, index, pinky = (
        _hand_point(ctx.arrays, frame, ctx.active, name) for name in ("wrist", "middle_mcp", "index_mcp", "pinky_mcp")
    )
    if any(point is None for point in (wrist, middle, index, pinky)):
        return None
    normal, width = _unit(np.cross(middle - wrist, index - pinky)), float(np.linalg.norm(index - pinky))
    if normal is None or width <= PALM_EDGE_ERROR_M:
        return None
    extra = math.atan(PALM_EDGE_ERROR_M / width) - math.atan(PALM_EDGE_ERROR_M / PALM_WIDTH_M)
    # The product points to the back of the right hand and to the palm of the left.
    return _angle(-normal if ctx.active == "right" else normal, -UP), max(0.0, math.degrees(extra))


def striking_hand_lead(ctx: RuleContext, frame: int) -> float | None:
    """Expected hand ahead of the other. Bandae/baro is defined against the front foot."""
    active, other = _point(ctx, frame, f"{ctx.active}_wrist"), _point(ctx, frame, f"{ctx.reaction}_wrist")
    forward = _direction(ctx.target)
    return None if active is None or other is None or forward is None else CM * float(np.dot(active - other, forward))


def lead_foot_advance(ctx: RuleContext, frame: int) -> float | None:
    lead, rear = _point(ctx, frame, f"{ctx.lead}_ankle"), _point(ctx, frame, f"{ctx.rear}_ankle")
    forward = _direction(ctx.target)
    return None if lead is None or rear is None or forward is None else CM * float(np.dot(lead - rear, forward))


# --- range measures (one value per movement) --------------------------------------


def _series(ctx: RuleContext, first: int, last: int, fn: Callable[[int], Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """Three-frame-median series; None when the range is short or poorly observed."""
    frames = np.arange(int(first), int(last) + 1)
    if len(frames) < 3:
        return None
    raw = [fn(int(frame)) for frame in frames]
    valid = np.asarray([value is not None for value in raw])
    if np.mean(valid) < ctx.min_valid_ratio:
        return None
    width = np.atleast_1d(np.asarray(next(value for value in raw if value is not None), dtype=float)).shape[0]
    values = np.full((len(frames), width), np.nan)
    for row, value in enumerate(raw):
        if value is not None:
            values[row] = value
    smooth = np.full_like(values, np.nan)
    for row in range(1, len(frames) - 1):
        window = values[row - 1:row + 2]
        if np.sum(np.isfinite(window[:, 0])) >= 2:
            smooth[row] = np.nanmedian(window, axis=0)
    keep = np.isfinite(smooth[:, 0])
    return (frames[keep], smooth[keep]) if np.sum(keep) >= 3 else None


def _extreme(ctx: RuleContext, first: int, last: int, fn: Callable[[int], float | None], *, largest: bool) -> tuple[int, float] | None:
    series = _series(ctx, first, last, fn)
    if series is None:
        return None
    frames, values = series
    row = int(np.argmax(values[:, 0]) if largest else np.argmin(values[:, 0]))
    return int(frames[row]), float(values[row, 0])


def _preparation_start(ctx: RuleContext) -> int:
    """First frame in which the technique may be prepared.

    After a kick the hand is chambered while the foot comes down, and the punch may
    leave as the foot lands: a window from the landing on would be empty.
    """
    return int(ctx.anchors.get("rechamber", ctx.anchors.get("landing", ctx.start)))


def _chamber(ctx: RuleContext) -> tuple[int, float] | None:
    """Frame of the technique's own chamber before the strike, and its extreme value."""
    course = _chamber_course(ctx)
    return None if course is None else _extreme(ctx, *course[:3], largest=course[3])


def _chamber_course(ctx: RuleContext) -> tuple[int, int, Callable[[int], float | None], bool, float] | None:
    """First and last frame, the value whose extreme is the chamber, its side, and 1 cm in its unit."""
    start = _preparation_start(ctx)
    last = ctx.strike - 1
    wrist = f"{ctx.active}_wrist"
    if ctx.technique in {"arae_makki", "eolgul_makki"}:
        percent = 100.0 * POINT_ERROR_M / ctx.trunk_length_m if ctx.trunk_length_m else 0.0
        return start, last, lambda f: _trunk_percent(ctx, f, _point(ctx, f, wrist)), ctx.technique == "arae_makki", percent
    if ctx.technique == "momtong_an_makki":
        def outward(frame: int) -> float | None:
            left, right = _point(ctx, frame, "left_shoulder"), _point(ctx, frame, "right_shoulder")
            hand = _point(ctx, frame, wrist)
            if left is None or right is None or hand is None:
                return None
            line = _direction(right - left)
            return None if line is None else float(np.dot(hand - (left + right) / 2.0, line)) * _outward_sign(ctx.active)
        return start, last, outward, True, POINT_ERROR_M
    if ctx.technique == "momtong_jireugi":
        return (
            start, last, lambda f: _distance_cm(_point(ctx, f, wrist), _point(ctx, f, f"{ctx.active}_hip")), False,
            CM * POINT_ERROR_M,
        )
    return None


def _chamber_plateau(ctx: RuleContext) -> range:
    """Frames around the chamber that a 1 cm point error cannot tell from it."""
    course = _chamber_course(ctx)
    series = None if course is None else _series(ctx, *course[:3])
    if series is None:
        return range(0)
    frames, values = series[0], series[1][:, 0] * (1.0 if course[3] else -1.0)
    first = last = int(np.argmax(values))
    level = values[first] - course[4]
    while first > 0 and values[first - 1] >= level:
        first -= 1
    while last < len(values) - 1 and values[last + 1] >= level:
        last += 1
    return range(int(frames[first]), int(frames[last]) + 1)


def _at(frame: int, fn: Callable[[int], Any]) -> Any:
    """Median over the frame and its two neighbours."""
    values = [value for offset in (-1, 0, 1) if (value := fn(frame + offset)) is not None]
    if len(values) < 2:
        return None
    result = np.median(np.asarray(values, dtype=float), axis=0)
    return float(result) if np.ndim(result) == 0 else tuple(float(item) for item in result)


def _at_chamber(ctx: RuleContext, fn: Callable[[int], Any]) -> Any:
    chamber = _chamber(ctx)
    return None if chamber is None or chamber[0] <= ctx.start else _at(chamber[0], fn)


def chamber_fist_to_opposite_shoulder(ctx: RuleContext) -> float | None:
    result = _extreme(
        ctx, _preparation_start(ctx), ctx.strike - 1,
        lambda f: _distance_cm(_hand_centre(ctx.arrays, f, ctx.active), _point(ctx, f, f"{ctx.reaction}_shoulder")),
        largest=False,
    )
    return None if result is None else result[1]


def chamber_reaction_to_active_elbow(ctx: RuleContext) -> float | None:
    return _at_chamber(
        ctx, lambda f: _distance_cm(_hand_centre(ctx.arrays, f, ctx.reaction), _point(ctx, f, f"{ctx.active}_elbow"))
    )


def chamber_fist_from_shoulder(ctx: RuleContext) -> float | None:
    return _at_chamber(ctx, lambda f: fist_height_from_shoulder(ctx, f))


def chamber_fist_trunk_height(ctx: RuleContext) -> float | None:
    return _at_chamber(ctx, lambda f: fist_trunk_height(ctx, f))


def chamber_reaction_trunk_height(ctx: RuleContext) -> float | None:
    return _at_chamber(ctx, lambda f: _trunk_percent(ctx, f, _hand_centre(ctx.arrays, f, ctx.reaction)))


def reaction_peak_trunk_height(ctx: RuleContext) -> float | None:
    """Highest point of the pulling fist before the strike.

    When the striking fist is closest to the hip, the other hand may not have been
    raised yet, so the chamber frame would miss its preparation.
    """
    result = _extreme(
        ctx, _preparation_start(ctx), ctx.strike - 1,
        lambda f: _trunk_percent(ctx, f, _hand_centre(ctx.arrays, f, ctx.reaction)), largest=True,
    )
    return None if result is None else result[1]


def chamber_reaction_lateral(ctx: RuleContext) -> Any:
    return _at_chamber(
        ctx,
        lambda f: _lateral_offset(ctx, _hand_centre(ctx.arrays, f, ctx.reaction), _trunk_centre(ctx, f), ctx.reaction),
    )


def chamber_fist_to_hip(ctx: RuleContext) -> float | None:
    chamber = _chamber(ctx)
    return None if chamber is None else chamber[1]


def torso_rotation_in_strike(ctx: RuleContext) -> Any:
    """Trunk turn from the chamber to the end.

    The hand rests near its chamber for several frames while the trunk already turns, so
    the turn within those frames is part of the uncertainty (AD-084).
    """
    chamber = _chamber(ctx)
    if chamber is None:
        return None
    before = _at(chamber[0], lambda f: _torso_forward(ctx.arrays, f))
    after = _at(ctx.fixation, lambda f: _torso_forward(ctx.arrays, f))
    value = None if before is None or after is None else _horizontal_angle(np.asarray(before), np.asarray(after))
    if value is None:
        return None
    others = [
        _horizontal_angle(forward, np.asarray(after)) for frame in _chamber_plateau(ctx)
        if (forward := _torso_forward(ctx.arrays, frame)) is not None
    ]
    return value, max((abs(other - value) for other in others if other is not None), default=0.0)


def wrist_distance_from_trunk(ctx: RuleContext) -> float | None:
    """Largest horizontal wrist distance from the trunk line while the arm rises."""
    chamber = _chamber(ctx)

    def horizontal(frame: int) -> float | None:
        wrist, centre = _point(ctx, frame, f"{ctx.active}_wrist"), _trunk_centre(ctx, frame)
        return None if wrist is None or centre is None else CM * float(np.linalg.norm((wrist - centre)[:2]))

    result = None if chamber is None else _extreme(ctx, chamber[0], ctx.fixation, horizontal, largest=True)
    return None if result is None else result[1]


def _path_deviation(series: tuple[np.ndarray, np.ndarray] | None, minimum_chord_m: float = 0.15) -> float | None:
    """Largest distance from the straight chord, as a percentage of its length."""
    if series is None:
        return None
    points = series[1]
    chord = points[-1] - points[0]
    length = float(np.linalg.norm(chord))
    if length < minimum_chord_m:
        return None
    relative = points - points[0]
    along = np.outer(relative @ (chord / length), chord / length)
    return float(100.0 * np.max(np.linalg.norm(relative - along, axis=1)) / length)


def punch_path_deviation(ctx: RuleContext) -> float | None:
    """Fist path relative to the shoulder centre, so walking does not bend it."""
    chamber = _chamber(ctx)

    def relative(frame: int) -> np.ndarray | None:
        wrist, shoulders = _point(ctx, frame, f"{ctx.active}_wrist"), _centres(ctx.arrays, frame)[0]
        return None if wrist is None or shoulders is None else wrist - shoulders

    return None if chamber is None else _path_deviation(_series(ctx, chamber[0], ctx.fixation, relative))


def _median_position(ctx: RuleContext, centre: int, name: str) -> np.ndarray | None:
    # At the first frame of a movement only one side of the window exists, and three points are needed.
    radius = radius_at_rate(3, ctx.fps, minimum=2)
    points = [
        point for frame in range(max(ctx.start, centre - radius), min(ctx.end, centre + radius) + 1)
        if (point := _point(ctx, frame, name)) is not None
    ]
    return None if len(points) < 3 else np.median(np.asarray(points), axis=0)


def largest_foot_shift(ctx: RuleContext) -> float | None:
    """Larger displacement of the two ankles from the movement start to fixation."""
    shifts = []
    for side in ("left", "right"):
        before = _median_position(ctx, ctx.start, f"{side}_ankle")
        after = _median_position(ctx, ctx.fixation, f"{side}_ankle")
        if before is None or after is None:
            return None
        shifts.append(CM * float(np.linalg.norm((after - before)[:2])))
    return max(shifts)


def _pelvis(ctx: RuleContext, frame: int) -> np.ndarray | None:
    return _centres(ctx.arrays, frame)[1]


def pelvis_backward_shift(ctx: RuleContext) -> float | None:
    """Largest pelvis travel against the ready direction after the start."""
    forward = _direction(ctx.initial_forward)
    series = _series(ctx, ctx.start, ctx.fixation, lambda f: _pelvis(ctx, f))
    if forward is None or series is None:
        return None
    travel = (series[1] - series[1][0]) @ forward
    return CM * max(0.0, float(-np.min(travel)))


def _pelvis_vertical_speed(ctx: RuleContext, sign: float) -> float | None:
    series = _series(ctx, ctx.start, ctx.fixation, lambda f: _pelvis(ctx, f))
    if series is None:
        return None
    frames, points = series
    step = max(1, int(round(0.1 * ctx.fps)))
    if len(frames) <= step:
        return None
    speed = CM * (points[step:, 2] - points[:-step, 2]) * ctx.fps / (frames[step:] - frames[:-step])
    return max(0.0, float(np.max(sign * speed)))


def pelvis_drop_speed(ctx: RuleContext) -> float | None:
    return _pelvis_vertical_speed(ctx, -1.0)


def pelvis_rise_speed(ctx: RuleContext) -> float | None:
    return _pelvis_vertical_speed(ctx, 1.0)


def pelvis_sway(ctx: RuleContext) -> float | None:
    """Horizontal pelvis travel just after fixation."""
    last = min(ctx.end, ctx.fixation + max(3, int(round(0.2 * ctx.fps))))
    series = _series(ctx, ctx.fixation, last, lambda f: _pelvis(ctx, f))
    if series is None:
        return None
    points = series[1][:, :2]
    return CM * float(np.percentile(np.linalg.norm(points - points[0], axis=1), 95))


def _settled(ctx: RuleContext, fn: Callable[[int], Any], threshold: float = SETTLED_M) -> int | None:
    """First frame from which a point stays at its final place until the technique ends.

    The start of the movement means it never left that place; None means it was not seen.
    """
    series = _series(ctx, ctx.start, min(ctx.end, ctx.fixation + frames_at_rate(5, ctx.fps)), fn)
    if series is None:
        return None
    frames, points = series
    final = points[frames >= ctx.fixation - frames_at_rate(2, ctx.fps)]
    if not len(final):
        return None
    away = np.linalg.norm(points - np.median(final, axis=0), axis=1) > threshold
    rows = np.flatnonzero(away & (frames <= ctx.fixation))
    return int(ctx.start) if not len(rows) else int(frames[min(rows[-1] + 1, len(frames) - 1)])


def _foot_settled(ctx: RuleContext, side: str, threshold: float = SETTLED_M) -> int | None:
    """Settling frame of a foot: the second latest of ankle, heel and big toe.

    One hidden point can jump while the foot stands still, so it cannot decide alone.
    """
    readers: tuple[Callable[[int], Any], ...] = (
        lambda f: _point(ctx, f, f"{side}_ankle"),
        lambda f: _foot_part(ctx.arrays, f, side, "heel"),
        lambda f: _foot_part(ctx.arrays, f, side, "big_toe"),
    )
    found = sorted(frame for fn in readers if (frame := _settled(ctx, fn, threshold)) is not None)
    return None if len(found) < 2 else found[1]


def hand_after_feet(ctx: RuleContext) -> Any:
    """Seconds from both feet being in place to the technique's end, with that frame range.

    Both feet count: a rear foot still turning means that the step is not finished. A foot
    that stays near the threshold (a small slide, or point error) makes the settling frame
    ill-defined; the readings with a 1 cm tighter and looser threshold give that spread.
    """
    readings = {threshold: _hand_after_feet_frames(ctx, threshold)
                for threshold in (SETTLED_M - POINT_ERROR_M, SETTLED_M, SETTLED_M + POINT_ERROR_M)}
    main = readings[SETTLED_M]
    if main is None:
        return None
    stance, hand = main
    value = (hand - stance) / ctx.fps
    spread = max(
        (abs((other[1] - other[0]) / ctx.fps - value) for other in readings.values() if other is not None),
        default=0.0,
    )
    return value, spread, (min(stance, hand), max(stance, hand))


def _hand_after_feet_frames(ctx: RuleContext, threshold: float) -> tuple[int, int] | None:
    feet = [_foot_settled(ctx, side, threshold) for side in ("left", "right")]
    hand = _settled(ctx, lambda f: _point(ctx, f, f"{ctx.active}_wrist"), threshold)
    if hand is None or any(frame is None for frame in feet):
        return None
    stance = max(feet)
    if stance <= ctx.start or hand <= ctx.start:
        return None  # no step or no hand technique to compare
    return stance, hand


def idle_before_next(ctx: RuleContext) -> float | None:
    """Seconds from this technique's completion to the next movement's start."""
    return None if ctx.next_start is None else max(0.0, (ctx.next_start - ctx.fixation) / ctx.fps)


def idle_before_next_move(ctx: RuleContext) -> float | None:
    """The same pause up to the next movement's first step, turn or kick.

    A movement starts with the first stir after the stillest frame. Someone who has forgotten the form
    does not stand like a statue: a small sway in the middle of the pause became that start.
    """
    return None if ctx.next_move is None else max(0.0, (ctx.next_move - ctx.fixation) / ctx.fps)


# --- kick measures ----------------------------------------------------------------


def _kick_frames(ctx: RuleContext) -> tuple[int, int, int | None] | None:
    """Kick start, apex and landing; None without a kick, its start or its apex.

    The landing alone may be missing: a foot lost as it comes down, or read a few centimetres
    too high, does not hide what was seen at the apex. Measures that need it ask for it.
    """
    if ctx.kick is None or any(name not in ctx.anchors for name in ("kick_execution", "kick_apex")):
        return None
    start, apex = int(ctx.anchors["kick_execution"]), int(ctx.anchors["kick_apex"])
    landing = int(ctx.anchors["landing"]) if "landing" in ctx.anchors else None
    return (start, apex, landing) if start < apex and (landing is None or apex < landing) else None


def _landed_kick_frames(ctx: RuleContext) -> tuple[int, int, int] | None:
    frames = _kick_frames(ctx)
    return None if frames is None or frames[2] is None else (frames[0], frames[1], frames[2])


Moment = tuple[float, float, tuple[int, int]]  # value, extra allowance, frames it was read in


def _moment(result: tuple[int, float] | None) -> Moment | None:
    return None if result is None else (result[1], 0.0, (result[0] - 1, result[0] + 1))


def kick_knee_height(ctx: RuleContext) -> Moment | None:
    frames = _kick_frames(ctx)
    if frames is None:
        return None
    result = _extreme(
        ctx, frames[0], frames[1], lambda f: _trunk_percent(ctx, f, _point(ctx, f, f"{ctx.kick}_knee")), largest=True
    )
    return _moment(result)


def kick_extension(ctx: RuleContext) -> Moment | None:
    """Largest knee angle while the kicking foot is near its highest point."""
    frames = _kick_frames(ctx)
    if frames is None:
        return None
    radius = max(3, int(round(0.1 * ctx.fps)))
    result = _extreme(
        ctx, max(frames[0], frames[1] - radius), min(ctx.end if frames[2] is None else frames[2], frames[1] + radius),
        lambda f: _knee(ctx, f, ctx.kick), largest=True,
    )
    return _moment(result)


def kick_path_deviation(ctx: RuleContext) -> Moment | None:
    frames = _kick_frames(ctx)
    if frames is None:
        return None
    chamber = _extreme(ctx, frames[0], frames[1], lambda f: _knee(ctx, f, ctx.kick), largest=False)
    if chamber is None:
        return None
    value = _path_deviation(_series(ctx, chamber[0], frames[1], lambda f: _point(ctx, f, f"{ctx.kick}_ankle")))
    return None if value is None else (value, 0.0, (chamber[0], frames[1]))


def _at_apex(ctx: RuleContext, fn: Callable[[int], float | None]) -> Moment | None:
    frames = _kick_frames(ctx)
    value = None if frames is None else _at(frames[1], fn)
    return None if value is None else _moment((frames[1], value))


def kick_ankle_angle(ctx: RuleContext) -> Moment | None:
    def angle(frame: int) -> float | None:
        knee, ankle = _point(ctx, frame, f"{ctx.kick}_knee"), _point(ctx, frame, f"{ctx.kick}_ankle")
        toe = _foot_part(ctx.arrays, frame, ctx.kick, "big_toe")
        return None if knee is None or ankle is None or toe is None else _angle(knee - ankle, toe - ankle)

    return _at_apex(ctx, angle)


def kick_support_heel_lift(ctx: RuleContext) -> Moment | None:
    return _at_apex(ctx, lambda f: _heel_lift(ctx, f, ctx.support))


def kick_support_knee(ctx: RuleContext) -> Moment | None:
    return _at_apex(ctx, lambda f: _knee(ctx, f, ctx.support))


def kick_rechamber_knee(ctx: RuleContext) -> Moment | None:
    frames = _landed_kick_frames(ctx)
    result = None if frames is None else _extreme(
        ctx, frames[1], frames[2], lambda f: _knee(ctx, f, ctx.kick), largest=False
    )
    return _moment(result)


def kick_fists_in_front(ctx: RuleContext) -> Moment | None:
    """The rearmost wrist's distance in front of the trunk line at the apex."""
    def ahead(frame: int) -> float | None:
        centre, forward = _trunk_centre(ctx, frame), _torso_forward(ctx.arrays, frame)
        wrists = [_point(ctx, frame, f"{side}_wrist") for side in ("left", "right")]
        if centre is None or forward is None or any(wrist is None for wrist in wrists):
            return None
        return min(CM * float(np.dot(wrist - centre, forward)) for wrist in wrists)

    return _at_apex(ctx, ahead)


def kick_support_foot_shift(ctx: RuleContext) -> Moment | None:
    frames = _landed_kick_frames(ctx)
    series = None if frames is None else _series(
        ctx, frames[0], frames[2], lambda f: _point(ctx, f, f"{ctx.support}_ankle")
    )
    if series is None:
        return None
    points = series[1][:, :2]
    shift = CM * float(np.percentile(np.linalg.norm(points - np.median(points, axis=0), axis=1), 95))
    return shift, 0.0, (frames[0], frames[2])


def kick_torso_lean(ctx: RuleContext) -> Moment | None:
    return _at_apex(ctx, lambda f: torso_lean(ctx, f))


def kick_height(ctx: RuleContext) -> Moment | None:
    """Highest ankle of the kick; one anchor frame could sit a few frames off the peak."""
    frames = _kick_frames(ctx)
    result = None if frames is None else _extreme(
        ctx, frames[0], ctx.end if frames[2] is None else frames[2],
        lambda f: _trunk_percent(ctx, f, _point(ctx, f, f"{ctx.kick}_ankle")), largest=True,
    )
    return _moment(result)


# --- registry ---------------------------------------------------------------------

_FEET = ("foot:lead", "foot:rear")
_HEAD = ("nose_body", "ear:both")
_KICK = ("leg:kick",)


def _w(measure_id: str, label: str, unit: str, fn: Callable[..., Any], *landmarks: str, **flags: Any) -> RuleMeasure:
    return RuleMeasure(measure_id, label, unit, WINDOW, fn, landmarks, **flags)


def _r(measure_id: str, label: str, unit: str, fn: Callable[..., Any], *landmarks: str, **flags: Any) -> RuleMeasure:
    return RuleMeasure(measure_id, label, unit, RANGE, fn, landmarks, **flags)


_STANCE = {"needs_feet_order": True, "needs_facing": True}
_RECORDS = (
    _w("torso_opening_deg", "Gövdenin hareket yönünden açılması", "deg", torso_opening, "torso", needs_facing=True, tells_direction=True),
    _w("head_direction_error_deg", "Başın bakması gereken yönden sapması", "deg", head_error, *_HEAD, tells_direction=True),
    _w("head_down_deg", "Başın hazır duruşa göre aşağı eğimi", "deg", head_down, *_HEAD),
    _w("facing_error_deg", "Bakılan yönün sapması (baş ve ön ayak)", "deg", facing_error, *_HEAD, "foot:lead", tells_direction=True),
    _w("front_foot_outward_deg", "Ön ayağın dışa açısı", "deg", front_foot_angle, "foot:lead", needs_seen_toe="lead", tells_direction=True, **_STANCE),
    _w("rear_foot_outward_deg", "Arka ayağın dışa açısı", "deg", rear_foot_angle, "foot:rear", needs_seen_toe="rear", silent_below=0.0, **_STANCE),
    _w("ready_toe_out_deg", "En çok dönen ayağın dışa açısı", "deg", largest_toe_out, "foot:both", needs_seen_toe="both"),
    _w("least_knee_angle_deg", "Daha bükülü dizin açısı", "deg", least_knee_angle, "leg:both"),
    _w("rear_knee_angle_deg", "Arka diz açısı", "deg", rear_knee_angle, "leg:rear", needs_feet_order=True),
    _w("stance_length_cm", "Arka topuktan ön parmağa uzunluk", "cm", stance_length, *_FEET, **_STANCE),
    _w("toe_to_toe_cm", "Arka başparmaktan ön başparmağa uzaklık", "cm", toe_to_toe, *_FEET, **_STANCE),
    _w("heel_gap_cm", "Topuk ortaları arası yan mesafe", "cm", heel_gap, *_FEET, **_STANCE),
    _w("ready_foot_gap_cm", "Ayak ortaları arası mesafe", "cm", ready_foot_gap, "foot:both"),
    _w("ready_fist_gap_cm", "Yumruk merkezleri arası mesafe", "cm", ready_fist_gap, "palm:both"),
    _w("ready_wrist_bend_deg", "Daha bükülü bileğin açısı", "deg", largest_wrist_bend, "elbow:both", "palm:both"),
    _w("torso_lean_forward_deg", "Gövdenin öne eğimi (negatif: geriye)", "deg", torso_lean_forward, "torso", needs_facing=True),
    _w("knee_past_toe_cm", "Ön dizin ayak ucuna göre yeri", "cm", knee_past_toe, "knee:lead", "foot:lead", needs_feet_order=True),
    _w("rear_heel_lift_cm", "Arka topuğun ayak ucundan yüksekliği", "cm", rear_heel_lift, "foot:rear", needs_feet_order=True),
    _w("fist_lateral_pct", "Yumruğun orta çizgiye uzaklığı (gövde boyunun yüzdesi)", "percent", fist_lateral, "torso", "palm:active", needs_facing=True),
    _w("fist_trunk_height_pct", "Yumruk yüksekliği (kalça 0, omuz 100)", "percent", fist_trunk_height, "torso", "palm:active"),
    _w("technique_zone_margin_pct", "Bileğin tekniğin bölgesindeki payı (negatif: dışında)", "percent", technique_zone_margin, "torso", "wrist:active"),
    _w("fist_thigh_axis_pct", "Yumruktan uyluk eksenine mesafe (gövde boyunun yüzdesi)", "percent", fist_to_thigh_axis, "palm:active", "hip:active", "knee:active"),
    _w("arm_leg_lateral_pct", "Bileğin dize yan uzaklığı (gövde boyunun yüzdesi)", "percent", arm_to_leg_lateral, "wrist:active", "knee:active", needs_facing=True),
    _w("elbow_angle_deg", "Dirsek açısı", "deg", elbow_angle, "arm:active"),
    _w("wrist_bend_deg", "Bilek bükülmesi", "deg", wrist_bend, "elbow:active", "hand_wrist:active", "hand_middle_mcp:active"),
    _w("elbow_above_wrist_cm", "Dirseğin bilekten yüksekliği", "cm", elbow_above_wrist, "elbow:active", "wrist:active"),
    _w("hikite_forward_cm", "Çekilen bileğin kalça ekleminden öne uzaklığı", "cm", hikite_forward, "wrist:reaction", "hip:both", needs_seen_wrist=True),
    _w("wrist_brow_cm", "Bilekten kaş ortasına mesafe", "cm", wrist_to_brow, "wrist:active", "face_brows"),
    _w("forearm_above_brow_pct", "Ön kolun kaştan yüksekliği (gövde boyunun yüzdesi)", "percent", forearm_above_brow, "elbow:active", "wrist:active", "face_brows"),
    _w("wrist_head_midline_pct", "Bileğin baş ortasına uzaklığı (gövde boyunun yüzdesi)", "percent", wrist_to_head_midline, "wrist:active", "face_brows", needs_facing=True),
    _w("forearm_tilt_deg", "Ön kolun yataydan yükselmesi", "deg", forearm_tilt, "elbow:active", "wrist:active"),
    _w("palm_from_down_deg", "Avucun aşağı yönden sapması", "deg", palm_from_down, "palm:active"),
    _w("striking_hand_lead_cm", "Tekniği yapan elin öne geçmesi", "cm", striking_hand_lead, "wrist:active", "wrist:reaction", **_STANCE),
    _w("lead_foot_advance_cm", "Beklenen ön ayağın öne geçmesi", "cm", lead_foot_advance, "ankle:lead", "ankle:rear", needs_facing=True),
    _r("chamber_fist_opposite_shoulder_cm", "Hazırlıkta yumruğun karşı omza en yakın mesafesi", "cm", chamber_fist_to_opposite_shoulder, "palm:active", "shoulder:reaction"),
    _r("chamber_reaction_elbow_cm", "Hazırlıkta diğer yumruktan dirseğe mesafe", "cm", chamber_reaction_to_active_elbow, "palm:reaction", "elbow:active"),
    _r("chamber_fist_shoulder_cm", "Hazırlıkta yumruğun omza göre yüksekliği", "cm", chamber_fist_from_shoulder, "torso", "palm:active"),
    _r("chamber_fist_height_pct", "Hazırlıkta yumruk yüksekliği (kalça 0, omuz 100)", "percent", chamber_fist_trunk_height, "torso", "palm:active"),
    _r("chamber_reaction_height_pct", "Hazırlıkta diğer yumruğun yüksekliği (kalça 0, omuz 100)", "percent", chamber_reaction_trunk_height, "torso", "palm:reaction"),
    _r("reaction_peak_height_pct", "Vuruştan önce diğer yumruğun en yüksek yeri (kalça 0, omuz 100)", "percent", reaction_peak_trunk_height, "torso", "palm:reaction"),
    _r("chamber_reaction_lateral_cm", "Hazırlıkta diğer yumruğun orta çizgiye mesafesi", "cm", chamber_reaction_lateral, "torso", "palm:reaction", needs_facing=True),
    _r("chamber_fist_hip_cm", "Hazırlıkta bilekten kalça eklemine en kısa mesafe", "cm", chamber_fist_to_hip, "wrist:active", "hip:active"),
    _r("torso_rotation_deg", "Hazırlıktan bitişe gövde dönüşü", "deg", torso_rotation_in_strike, "shoulder:both"),
    _r("wrist_trunk_distance_cm", "Kol yükselirken bileğin gövdeden en uzak mesafesi", "cm", wrist_distance_from_trunk, "torso", "wrist:active"),
    _r("punch_path_deviation_pct", "Yumruk yolunun düz çizgiden sapması (yolun yüzdesi)", "percent", punch_path_deviation, "wrist:active", "torso"),
    _r("largest_foot_shift_cm", "En çok kayan ayağın yer değiştirmesi", "cm", largest_foot_shift, "ankle:both"),
    _r("pelvis_backward_shift_cm", "Leğen kemiğinin geriye kayması", "cm", pelvis_backward_shift, "hip:both"),
    _r("pelvis_drop_speed_cm_s", "Leğen kemiğinin en hızlı alçalması", "cm_per_sec", pelvis_drop_speed, "hip:both"),
    _r("pelvis_rise_speed_cm_s", "Leğen kemiğinin en hızlı yükselmesi", "cm_per_sec", pelvis_rise_speed, "hip:both"),
    _r("pelvis_sway_cm", "Bitişten sonra leğen kemiği salınımı", "cm", pelvis_sway, "hip:both"),
    _r("hand_after_feet_sec", "Ayaklar yerleştikten sonra elin bitmesine kadar geçen süre", "sec", hand_after_feet, "wrist:active", "ankle:both", "foot:both"),
    _r("idle_before_next_sec", "Teknik bitişinden sonraki harekete geçen süre", "sec", idle_before_next, second=idle_before_next_move),
    _r("kick_knee_height_pct", "Tekmede diz yüksekliği (kalça 0, omuz 100)", "percent", kick_knee_height, *_KICK, "torso", at_kick=True),
    _r("kick_extension_deg", "Vuruşta tekme dizinin en açık hâli", "deg", kick_extension, *_KICK, at_kick=True),
    _r("kick_path_deviation_pct", "Tekme yolunun düz çizgiden sapması (yolun yüzdesi)", "percent", kick_path_deviation, *_KICK, at_kick=True),
    _r("kick_ankle_angle_deg", "Vuruşta ayak bileği açısı", "deg", kick_ankle_angle, *_KICK, "foot:kick", at_kick=True),
    _r("kick_support_heel_lift_cm", "Vuruşta destek topuğunun yüksekliği", "cm", kick_support_heel_lift, "foot:both", at_kick=True),
    _r("kick_support_knee_deg", "Vuruşta destek dizi açısı", "deg", kick_support_knee, "leg:both", at_kick=True),
    _r("kick_rechamber_knee_deg", "Vuruştan sonra dizin en bükülü hâli", "deg", kick_rechamber_knee, *_KICK, at_kick=True),
    _r("kick_fists_front_cm", "Vuruşta geride kalan yumruğun gövdenin önündeki yeri", "cm", kick_fists_in_front, "wrist:both", "torso", at_kick=True),
    _r("kick_support_shift_cm", "Tekmede destek ayağının kayması", "cm", kick_support_foot_shift, "ankle:both", at_kick=True),
    _r("kick_torso_lean_deg", "Vuruşta gövdenin dikeyden eğimi", "deg", kick_torso_lean, "torso", at_kick=True),
    _r("kick_height_pct", "Tekme yüksekliği (kalça 0, omuz 100)", "percent", kick_height, *_KICK, "torso", at_kick=True),
)

# Serves no rule of its own: it says whether the others are also read along the athlete's own direction.
BODY_TURN = _w("body_turn_deg", "Vücudun hareket yönünden dönüklüğü (sağa artı)", "deg", body_turn, *_HEAD, "foot:lead", tells_direction=True)

RULE_MEASURES: Mapping[str, RuleMeasure] = MappingProxyType({record.measure_id: record for record in _RECORDS})
if len(RULE_MEASURES) != len(_RECORDS):
    raise RuntimeError("duplicate technique-rule measure id")


def measure_window(ctx: RuleContext, measure: RuleMeasure, centre: int, radius: int, min_samples: int) -> dict[str, Any] | None:
    """Robust window value: median, robust spread and valid ratio; None if thin."""
    frames = range(max(ctx.start, centre - radius), min(ctx.end, centre + radius) + 1)
    values, extras = [], []
    for frame in frames:
        result = measure.fn(ctx, frame)
        if result is None:
            continue
        value, extra = result if isinstance(result, tuple) else (result, 0.0)
        if np.isfinite(value) and np.isfinite(extra):
            values.append(float(value))
            extras.append(float(extra))
    count = len(frames)
    if count == 0 or len(values) < min_samples or len(values) / count < ctx.min_valid_ratio:
        return None
    middle = float(np.median(values))
    spread = 1.4826 * float(np.median(np.abs(np.asarray(values) - middle)))
    return {
        "value": middle, "spread": spread, "extra": float(np.median(extras)),
        "sample_count": len(values), "valid_ratio": len(values) / count,
        "start_frame": int(frames[0]), "end_frame": int(frames[-1]),
    }

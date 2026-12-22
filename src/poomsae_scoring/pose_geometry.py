"""Body geometry shared by the technique rules and the direction reference.

Points of the WholeBody-133 skeleton by name, hand and foot centres, body headings and
the ready stance. Moved unchanged from the retired v3 rule layer (AD-077).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from src.data_structures import (
    COCO_BODY_JOINTS,
    COCO_FACE_INDICES,
    COCO_FOOT_JOINTS,
    COCO_HAND_LOCAL_JOINTS,
    COCO_LEFT_HAND_OFFSET,
    COCO_RIGHT_HAND_OFFSET,
    coco_hand_joint,
)


# The 68-point face block (WholeBody 23..90) follows the iBUG-300W layout, which is
# labelled from the viewer's side: face-local 36..41 is the athlete's RIGHT eye and
# 42..47 the LEFT eye (on the real ZED recording the 36..41 cluster sits ~4 mm from
# body right_eye and ~63 mm from body left_eye). Every eye-line consumer reads these
# two constants so the sides are named once, the same way as body joints 1 and 2.
FACE_OFFSET = COCO_FACE_INDICES[0]


FACE_RIGHT_EYE_LOCAL = tuple(range(36, 42))


FACE_LEFT_EYE_LOCAL = tuple(range(42, 48))


FACE_RIGHT_EYE_INDICES = tuple(FACE_OFFSET + index for index in FACE_RIGHT_EYE_LOCAL)


FACE_LEFT_EYE_INDICES = tuple(FACE_OFFSET + index for index in FACE_LEFT_EYE_LOCAL)


_ROLE_FIELDS = {
    "active": "active_arm",
    "reaction": "chamber_or_reaction_arm",
    "lead": "lead_leg",
    "rear": "rear_or_support_leg",
    "kick": "kicking_leg",
}


_BODY_PARTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "eye", "ear")


_SIDED_GROUPS: dict[str, Callable[[str], tuple[int, ...]]] = {
    **{part: (lambda side, part=part: (COCO_BODY_JOINTS[f"{side}_{part}"],)) for part in _BODY_PARTS},
    "arm": lambda side: tuple(COCO_BODY_JOINTS[f"{side}_{part}"] for part in ("shoulder", "elbow", "wrist")),
    "leg": lambda side: tuple(COCO_BODY_JOINTS[f"{side}_{part}"] for part in ("hip", "knee", "ankle")),
    "foot": lambda side: tuple(COCO_FOOT_JOINTS[f"{side}_{part}"] for part in ("big_toe", "small_toe", "heel")),
    "hand": lambda side: tuple(range(_hand_offset(side), _hand_offset(side) + 21)),
    "palm": lambda side: tuple(
        _hand_offset(side) + COCO_HAND_LOCAL_JOINTS[name]
        for name in ("wrist", "index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp")
    ),
    **{
        f"hand_{joint}": (lambda side, joint=joint: (_hand_offset(side) + COCO_HAND_LOCAL_JOINTS[joint],))
        for joint in ("wrist", "index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp")
    },
}


_UNSIDED_GROUPS: dict[str, tuple[int, ...]] = {
    "torso": tuple(COCO_BODY_JOINTS[name] for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")),
    "nose_body": (COCO_BODY_JOINTS["nose"],),
    "body17": tuple(range(17)),
    "face_all": tuple(COCO_FACE_INDICES),
    "face_eyes": tuple(sorted(FACE_RIGHT_EYE_INDICES + FACE_LEFT_EYE_INDICES)),
    "face_nose": tuple(FACE_OFFSET + index for index in range(27, 36)),
    "face_brows": tuple(FACE_OFFSET + index for index in range(17, 27)),
    "face_chin": (FACE_OFFSET + 8,),
}


def _role_sides(role: str, contract: dict[str, Any] | None) -> tuple[str, ...]:
    if role == "both":
        return ("left", "right")
    if role in {"left", "right"}:
        return (role,)
    if role not in _ROLE_FIELDS:
        raise ValueError(f"unknown landmark role: {role}")
    if contract is None:
        # Contract-independent view: every side the role can take.
        return ("left", "right")
    side = contract.get(_ROLE_FIELDS[role])
    return (side,) if side in {"left", "right"} else ()


def _resolve_landmark_token(token: str, contract: dict[str, Any] | None) -> tuple[int, ...]:
    if token in _UNSIDED_GROUPS:
        return _UNSIDED_GROUPS[token]
    group, _, role = token.partition(":")
    if group == "technique_target":
        # The fist height / lateral target of the active hand depends on the
        # technique contract: brows above the forehead, the active knee below the
        # pelvis, otherwise the torso centre (already read through ``torso``).
        height = None if contract is None else contract.get("active_hand_expected_height")
        indices: tuple[int, ...] = ()
        if contract is None or height == "above_forehead":
            indices += _UNSIDED_GROUPS["face_brows"]
        if contract is None or height == "below_pelvis":
            indices += tuple(COCO_BODY_JOINTS[f"{side}_knee"] for side in _role_sides(role, contract))
        return indices
    if group not in _SIDED_GROUPS or not role:
        raise ValueError(f"unknown landmark token: {token}")
    return tuple(index for side in _role_sides(role, contract) for index in _SIDED_GROUPS[group](side))


# Taegeuk 1 movement directions are 90 degrees apart, so beyond 45 degrees the athlete
# faces another direction. This is the spec's geometry, not a judging tolerance.
MOVEMENT_DIRECTION_SPACING_DEG = 90.0


FACING_SECTOR_HALF_WIDTH_DEG = MOVEMENT_DIRECTION_SPACING_DEG / 2.0


def measure_athlete_forward_vector(
    arrays: dict[str, Any],
    frames: np.ndarray,
    min_valid_samples: int,
) -> np.ndarray | None:
    """Median horizontal facing of the athlete over a window; None when evidence is thin.

    The per-frame estimate is the existing torso-forward geometry: the shoulder line
    crossed with world up, sign-resolved by the observed face direction. This measures
    where the athlete faced; it does not claim any world or judging reference.
    """
    vectors = [
        value
        for frame in frames
        if (value := _torso_forward(arrays, int(frame))) is not None
    ]
    if len(vectors) < max(3, int(min_valid_samples)):
        return None
    return _unit(np.median(np.asarray(vectors, dtype=float), axis=0))


def planted_ready_frames(
    arrays: dict[str, Any], first_frame: int, fps: float, foot_still_ratio: float, *,
    maximum_sec: float, minimum_sec: float,
) -> np.ndarray:
    """Frames right before ``first_frame`` in which both feet already stand in place.

    A fixed window is not a ready stance: in the first half of a fixed 2 s window the
    reference recording still showed the athlete walking in and placing the left foot.
    Goes back from the first movement while both ankles stay within the profile's
    "did not move" limit of their final position. Empty when the stance is too short
    or the ankles are not seen.
    """
    minimum = max(3, int(round(minimum_sec * fps)))
    last = np.arange(max(0, first_frame - minimum), first_frame, dtype=int)
    nothing = np.arange(0, dtype=int)
    if len(last) < minimum:
        return nothing
    sides = ("left", "right")
    leg = _median_scalar(arrays, last, lambda a, f: _limb_scale(a, f, "leg", "left"))
    feet = [_median_point(arrays, last, f"{side}_ankle") for side in sides]
    if leg is None or any(foot is None for foot in feet):
        return nothing
    begin = first_frame
    low = max(0, first_frame - int(round(maximum_sec * fps)))
    for frame in range(first_frame - 1, low - 1, -1):
        nearby = np.arange(max(low, frame - 2), min(first_frame, frame + 3), dtype=int)
        now = [_median_point(arrays, nearby, f"{side}_ankle") for side in sides]
        if any(
            point is None or float(np.linalg.norm(point - foot)) > foot_still_ratio * leg
            for point, foot in zip(now, feet, strict=True)
        ):
            break
        begin = frame
    frames = np.arange(begin, first_frame, dtype=int)
    return frames if len(frames) >= minimum else nothing


def measure_ready_forward_vector(
    arrays: dict[str, Any], frames: np.ndarray, min_valid_ratio: float,
) -> tuple[np.ndarray, dict[str, float]] | None:
    """Ready-stance facing: the median heading of the torso, pelvis and foot bisector.

    On the refined recording the torso alone had drifted about 6 degrees from the
    planted feet by the time the first movement started. One drifting cue cannot
    move the median of three. Needs at least two well-observed cues.
    """

    def feet(a: dict[str, Any], frame: int) -> np.ndarray | None:
        axes = [_foot_axis(a, frame, side) for side in ("left", "right")]
        if any(axis is None for axis in axes):
            return None
        flat = [_unit(np.asarray([axis[0], axis[1], 0.0])) for axis in axes]
        return None if any(axis is None for axis in flat) else _unit(flat[0] + flat[1])

    headings: dict[str, np.ndarray] = {}
    for name, cue in (("torso", _torso_forward), ("pelvis", _pelvis_forward), ("feet", feet)):
        values = [value for frame in frames if (value := cue(arrays, int(frame))) is not None]
        if len(values) >= max(3, min_valid_ratio * len(frames)):
            heading = _unit(np.median(np.asarray(values), axis=0))
            if heading is not None:
                headings[name] = heading
    if len(headings) < 2:
        return None
    base = next(iter(headings.values()))
    lateral = np.cross(np.asarray([0.0, 0.0, 1.0]), base)
    angles = {
        name: float(np.degrees(np.arctan2(np.dot(value, lateral), np.dot(value, base))))
        for name, value in headings.items()
    }
    middle = np.radians(np.median(list(angles.values())))
    forward = _unit(np.cos(middle) * base + np.sin(middle) * lateral)
    if forward is None:
        return None
    centre = float(np.degrees(middle))
    return forward, {name: angle - centre for name, angle in angles.items()}


def _pt(arrays: dict[str, Any], frame: int, name: str) -> np.ndarray | None:
    value = arrays["points"][frame, COCO_BODY_JOINTS[name]]
    return value if np.all(np.isfinite(value)) else None


def _idx(arrays: dict[str, Any], frame: int, index: int) -> np.ndarray | None:
    value = arrays["points"][frame, index]
    return value if np.all(np.isfinite(value)) else None


def _median_scalar(arrays: dict[str, Any], frames: np.ndarray, fn: Callable[[dict[str, Any], int], float | None]) -> float | None:
    values = [value for frame in frames if (value := fn(arrays, int(frame))) is not None and np.isfinite(value)]
    return None if len(values) < 3 else float(np.median(values))


def _unit(vector: np.ndarray | None) -> np.ndarray | None:
    if vector is None:
        return None
    norm = float(np.linalg.norm(vector))
    return None if norm <= 1e-8 else vector / norm


def _limb_scale(arrays: dict[str, Any], frame: int, kind: str, side: str | None) -> float | None:
    if side not in {"left", "right"}:
        return None
    parts = ("shoulder", "elbow", "wrist") if kind == "arm" else ("hip", "knee", "ankle")
    points = [_pt(arrays, frame, f"{side}_{part}") for part in parts]
    if any(point is None for point in points):
        return None
    first, second = _positive_norm(points[0] - points[1]), _positive_norm(points[1] - points[2])
    return None if first is None or second is None else first + second


def _positive_norm(vector: np.ndarray) -> float | None:
    value = float(np.linalg.norm(vector))
    return value if value > 1e-8 else None


def _centres(arrays: dict[str, Any], frame: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    ls, rs, lh, rh = (_pt(arrays, frame, name) for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    if any(point is None for point in (ls, rs, lh, rh)):
        return None, None
    return (ls + rs) / 2.0, (lh + rh) / 2.0


def _orientation_line(arrays: dict[str, Any], frame: int, part: str) -> np.ndarray | None:
    # "head" is the body ear line: the face eye clusters collapse in 3D when the athlete
    # is side-on and showed 14-25 deg of false dispersion during real holds (ears: 4-5).
    part = "ear" if part == "head" else part
    left, right = _pt(arrays, frame, f"left_{part}"), _pt(arrays, frame, f"right_{part}")
    return None if left is None or right is None else _unit(right - left)


def _angle(first: np.ndarray | None, second: np.ndarray | None) -> float | None:
    if first is None or second is None:
        return None
    denom = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denom <= 1e-8:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(first, second) / denom, -1.0, 1.0))))


def _horizontal_angle(first: np.ndarray | None, second: np.ndarray | None) -> float | None:
    if first is None or second is None:
        return None
    return _angle(_unit(np.asarray([first[0], first[1], 0.0])), _unit(np.asarray([second[0], second[1], 0.0])))


def _foot_part(arrays: dict[str, Any], frame: int, side: str, part: str) -> np.ndarray | None:
    return _idx(arrays, frame, COCO_FOOT_JOINTS[f"{side}_{part}"])


def _toe_centre(arrays: dict[str, Any], frame: int, side: str) -> np.ndarray | None:
    big, small = _foot_part(arrays, frame, side, "big_toe"), _foot_part(arrays, frame, side, "small_toe")
    return None if big is None or small is None else (big + small) / 2.0


def _foot_centre(arrays: dict[str, Any], frame: int, side: str) -> np.ndarray | None:
    heel, toe = _foot_part(arrays, frame, side, "heel"), _toe_centre(arrays, frame, side)
    return None if heel is None or toe is None else (heel + toe) / 2.0


def _foot_axis(arrays: dict[str, Any], frame: int, side: str | None) -> np.ndarray | None:
    if side not in {"left", "right"}:
        return None
    heel, toe = _foot_part(arrays, frame, side, "heel"), _toe_centre(arrays, frame, side)
    return None if heel is None or toe is None else _unit(toe - heel)


def _median_point(arrays: dict[str, Any], frames: np.ndarray, name: str) -> np.ndarray | None:
    values = [value for frame in frames if (value := _pt(arrays, int(frame), name)) is not None]
    return None if len(values) < 3 else np.median(np.asarray(values), axis=0)


def _hand_offset(side: str) -> int:
    return COCO_LEFT_HAND_OFFSET if side == "left" else COCO_RIGHT_HAND_OFFSET


def _hand_point(arrays: dict[str, Any], frame: int, side: str | None, joint: str) -> np.ndarray | None:
    if side not in {"left", "right"}:
        return None
    return _idx(arrays, frame, _hand_offset(side) + COCO_HAND_LOCAL_JOINTS[joint])


def _hand_centre(arrays: dict[str, Any], frame: int, side: str | None) -> np.ndarray | None:
    points = [_hand_point(arrays, frame, side, name) for name in ("wrist", "index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp")]
    return None if any(point is None for point in points) else np.mean(points, axis=0)


def _head_forward(arrays: dict[str, Any], frame: int) -> np.ndarray | None:
    """Horizontal head facing: body nose relative to the midpoint of the two ears.

    The face eye clusters are not used: when the athlete is side-on to the cameras
    they collapse in 3D (about 2-3 cm apart instead of ~6 cm), and a nose-minus-eyes
    vector then points anywhere. The nose-to-ear-midpoint baseline is ~10 cm and
    stayed within 10 deg of the torso facing on every observed movement.
    """
    nose = _pt(arrays, frame, "nose")
    left_ear, right_ear = _pt(arrays, frame, "left_ear"), _pt(arrays, frame, "right_ear")
    if nose is None or left_ear is None or right_ear is None:
        return None
    facing = nose - (left_ear + right_ear) / 2.0
    return _unit(np.asarray([facing[0], facing[1], 0.0]))


def _torso_forward(arrays: dict[str, Any], frame: int) -> np.ndarray | None:
    """Horizontal facing from the anatomical shoulder line: up x (right - left).

    The sign comes from the left/right labels alone. Resolving it with the face
    (nose minus eye midpoint) flipped the torso by 180 deg whenever the head was
    turned or seen in profile, because that vector is short and often nearly
    perpendicular to the shoulder normal.
    """
    lateral = _orientation_line(arrays, frame, "shoulder")
    if lateral is None:
        return None
    return _unit(np.cross(np.asarray([0.0, 0.0, 1.0]), lateral))


def _pelvis_forward(arrays: dict[str, Any], frame: int) -> np.ndarray | None:
    lateral = _orientation_line(arrays, frame, "hip")
    torso = _torso_forward(arrays, frame)
    candidate = None if lateral is None else _unit(np.cross(np.asarray([0.0, 0.0, 1.0]), lateral))
    return -candidate if candidate is not None and torso is not None and np.dot(candidate, torso) < 0 else candidate


# A toe point this close to the other, nearer foot in a camera's image may be covered by
# it: the skeleton lies inside the shoes, so their outlines meet earlier than the points.
# In units of the skeleton's heel-to-big-toe length. Re-reading one recording in six other
# framings turned the foot by up to 75 degrees below this distance and by at most 23 above
# it (AD-081).
COVERED_TOE_FOOT_LENGTHS = 0.6


def covered_toe_views(
    points: np.ndarray, camera_centres: np.ndarray, frame: int, side: str, foot_length_m: float,
) -> int | None:
    """In how many cameras the other foot may cover this foot's big toe; None without the points.

    The model still places a covered toe, with a high score, but by guessing.
    """
    other = "right" if side == "left" else "left"
    toe, heel, toe_b, small_b, heel_b = (points[frame, COCO_FOOT_JOINTS[name]] for name in (
        f"{side}_big_toe", f"{side}_heel", f"{other}_big_toe", f"{other}_small_toe", f"{other}_heel"))
    ankle_b = points[frame, COCO_BODY_JOINTS[f"{other}_ankle"]]
    if not np.isfinite(np.stack([toe, heel, toe_b, small_b, heel_b, ankle_b])).all():
        return None
    covered = 0
    for centre in np.asarray(camera_centres, dtype=float):
        depth = float(np.linalg.norm(toe - centre))
        ray = (toe - centre) / depth
        if float(np.dot((toe_b + heel_b) / 2.0 - centre, ray)) >= depth:
            continue  # the other foot is behind the toe
        # The other foot as this camera sees it, at the toe's distance.
        seen = [centre + (point - centre) * depth / float(np.dot(point - centre, ray))
                for point in (toe_b, small_b, heel_b, ankle_b)]
        gap = min(_segment_distance(toe, seen[2], end) for end in (seen[0], seen[1], seen[3]))
        covered += gap < COVERED_TOE_FOOT_LENGTHS * foot_length_m
    return covered


# The trunk as an upright elliptic column over the hips. An adult's waist is about 0.44 of
# the hip-to-shoulder length deep, the pelvis reaches some 6 cm beyond the hip joints, and
# hips and thighs still cover a hand somewhat below them.
TRUNK_HALF_DEPTH = 0.22
TRUNK_BELOW_HIPS = 0.25
PELVIS_BEYOND_HIP_M = 0.06
COVERED_HAND_TRUNK_M = 0.03
KNUCKLE = {side: coco_hand_joint(side, "middle_mcp") for side in ("left", "right")}


def covered_hand_views(
    points: np.ndarray, camera_centres: np.ndarray, frame: int, side: str, trunk_length_m: float,
) -> int | None:
    """In how many cameras the trunk hides this wrist and its fist; None without wrist or hips.

    The model still places a hidden wrist, with a high score, but by guessing. A fist that
    shows beside the trunk fixes the wrist, so both must be hidden (AD-083).
    """
    wrist, left_hip, right_hip = points[frame, [COCO_BODY_JOINTS[name] for name in (f"{side}_wrist", "left_hip", "right_hip")]]
    if not np.isfinite([wrist, left_hip, right_hip]).all():
        return None
    across = (right_hip - left_hip) * [1.0, 1.0, 0.0]
    width = float(np.linalg.norm(across))
    if width < 1e-6:
        return None
    across = across / width
    # In these units the column is a unit circle seen from above, cut at two heights.
    scale = np.stack([
        across / (width / 2.0 + PELVIS_BEYOND_HIP_M),
        np.array([-across[1], across[0], 0.0]) / (TRUNK_HALF_DEPTH * trunk_length_m),
    ])
    base, low = (left_hip + right_hip) / 2.0, -TRUNK_BELOW_HIPS * trunk_length_m
    knuckle = points[frame, KNUCKLE[side]]
    hand = [wrist, knuckle] if np.isfinite(knuckle).all() else [wrist]
    return sum(
        all(_length_inside_column(point - base, np.asarray(centre, dtype=float) - base, scale, low, trunk_length_m)
            > COVERED_HAND_TRUNK_M for point in hand)
        for centre in camera_centres
    )


def _length_inside_column(point: np.ndarray, camera: np.ndarray, scale: np.ndarray, low: float, high: float) -> float:
    """How much of the straight line from the point to the camera runs inside the column."""
    distance = float(np.linalg.norm(camera - point))
    ray = (camera - point) / distance
    start, step = scale @ point, scale @ ray
    a, b, c = float(step @ step), float(start @ step), float(start @ start) - 1.0
    enter, leave = 0.0, distance
    if a > 1e-12:
        inside = b * b - a * c
        if inside <= 0.0:
            return 0.0
        enter, leave = max(enter, (-b - inside**0.5) / a), min(leave, (-b + inside**0.5) / a)
    elif c >= 0.0:
        return 0.0
    if abs(ray[2]) > 1e-12:
        first, last = sorted(((low - point[2]) / ray[2], (high - point[2]) / ray[2]))
        enter, leave = max(enter, float(first)), min(leave, float(last))
    elif not low < point[2] < high:
        return 0.0
    return max(0.0, leave - enter)


def _segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    along = end - start
    share = float(np.clip(np.dot(point - start, along) / max(float(np.dot(along, along)), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(point - start - share * along))

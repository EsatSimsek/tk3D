"""A computed example for a stance that is certainly too short or too long.

The front foot moves along the movement direction until the rule reads the length the source
asks for. Both knees keep the bend that was measured, so the hips follow the foot and the upper
body goes with them; the rear foot stays. The moved points go back through the rule code, and
nothing is drawn unless the error is gone, no other one has appeared and the body is possible.

The example is computed, not measured. It is no ideal stance and carries no points, and no rule
result is changed by it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.data_structures import COCO_BODY_JOINTS, COCO_FOOT_JOINTS
from src.poomsae_scoring.contracts import ScoringContractError, load_yaml_mapping
from src.poomsae_scoring.pose_geometry import _angle
from src.poomsae_scoring.technique_rules import DEVIATION, FOOT_LENGTH_UNIT

LABEL = "Hesaplanmış örnek: ölçüm değil, ideal duruş değil, puan yok."
NEAREST_LIMIT = "nearest_limit"
# The two measures that one shift of the front foot changes by exactly that shift.
LENGTH_MEASURES = {"toe_to_toe_cm", "stance_length_cm"}
ERROR_STATES = {"candidate", DEVIATION}
UP = np.asarray([0.0, 0.0, 1.0])
OTHER = {"left": "right", "right": "left"}
SIDES = {"left": "sol", "right": "sağ"}
LEG = {side: tuple(COCO_BODY_JOINTS[f"{side}_{part}"] for part in ("hip", "knee", "ankle")) for side in OTHER}
SOLE = {side: tuple(COCO_FOOT_JOINTS[f"{side}_{part}"] for part in ("heel", "big_toe", "small_toe")) for side in OTHER}
SHOULDERS = (COCO_BODY_JOINTS["left_shoulder"], COCO_BODY_JOINTS["right_shoulder"])
HIPS = (LEG["left"][0], LEG["right"][0])
LOWER_BODY = {joint for side in OTHER for joint in (*LEG[side], *SOLE[side])}
BONES = tuple(
    pair for side in OTHER for pair in (
        LEG[side][:2], LEG[side][1:], (LEG[side][2], SOLE[side][0]), (LEG[side][2], SOLE[side][1]),
        *((COCO_BODY_JOINTS[f"{side}_{a}"], COCO_BODY_JOINTS[f"{side}_{b}"]) for a, b in (("shoulder", "elbow"), ("elbow", "wrist"))),
    )
)

# Engineering limits without a source. They only sort out an odd body that must not be drawn;
# they say nothing about the athlete and decide no rule. One that the measured stance already
# exceeds stops the example only when the example makes it worse.
MAX_BONE_CHANGE_M = 0.002
MAX_FOOT_HEIGHT_CHANGE_M = 0.002
MAX_ANKLE_BEND_DEG = 50.0
MAX_HIP_BEND_DEG = 130.0
MAX_KNEE_OFF_FOOT_DEG = 60.0  # the way the knee bends against the way its foot points
MIN_KNEE_BEND_M = 0.05  # a straighter leg has no readable bending direction
MAX_HIPS_OUTSIDE_FEET_M = 0.03
MAX_WORSE_DEG = 1.0
MAX_TARGET_MISS = 0.01  # foot lengths

REASON_TEXT = {
    "leg_points_missing": "bitiş anında bacak noktalarından biri güvenilir görülmedi",
    "movement_direction_missing": "hareket yönü kurulamadı",
    "knees_cannot_keep_their_bend": "diz açıları korunarak bu duruş kurulamadı",
    "hips_move_further_than_the_foot": "kalçanın ayaktan çok yol gitmesi gerekti",
    "hips_outside_the_feet": "kalça iki ayağın arasında kalmadı",
    "target_not_reached": "kural, örnekte hedef uzunluğu okumadı",
    "rule_still_says_error": "kural örnekte de hata diyor",
    "another_error_appeared": "örnekte başka bir hata çıktı",
    "bone_length_changed": "kemik boyu korunamadı",
    "foot_left_the_floor": "ayak yerden ayrıldı",
    "impossible_joint_angle": "örnekte olanaksız bir eklem açısı çıktı",
    "calculation_failed": "hesap tamamlanamadı",
    "picture_failed": "resim çizilemedi",
}


@dataclass(frozen=True)
class StanceTarget:
    foot_lengths: float | None  # None: the nearer end of the catalogue's accepted range
    source: str
    reading: str


@dataclass
class CorrectedStance:
    """What is reported, and the two point sets at the end moment for the picture."""

    report: dict[str, Any]
    measured: np.ndarray | None = None
    example: np.ndarray | None = None
    forward: np.ndarray | None = None


class _NotPossible(Exception):
    """Carries the reason no example can be shown."""


def load_stance_targets(path: str | Path, catalogue: dict[str, Any]) -> dict[str, StanceTarget]:
    """The length each example has, with its source; refused when it does not fit the catalogue."""
    data = load_yaml_mapping(Path(path), label="corrected stance targets")
    if set(data) != {"schema_version", "rules"} or data["schema_version"] != 1 or not isinstance(data["rules"], dict):
        raise ScoringContractError("corrected stance targets need schema_version 1 and rules")
    rules = {rule["id"]: rule for rule in catalogue["rules"]}
    targets = {}
    for rule_id, entry in data["rules"].items():
        check = rules.get(rule_id, {}).get("check")
        if check is None or check["measure"] not in LENGTH_MEASURES or check["unit"] != FOOT_LENGTH_UNIT or check["operator"] != "range":
            raise ScoringContractError(f"corrected stance target {rule_id} is no stance length rule of the catalogue")
        if not isinstance(entry, dict) or set(entry) != {"foot_lengths", "source", "reading"}:
            raise ScoringContractError(f"corrected stance target {rule_id} needs foot_lengths, source and reading")
        if entry["source"] != rules[rule_id]["source"]:
            raise ScoringContractError(f"corrected stance target {rule_id} names another source than the catalogue")
        value = entry["foot_lengths"]
        # A limit read from an error picture is not a correct stance; a printed range is.
        if (value == NEAREST_LIMIT) != (check["mode"] == "limit"):
            raise ScoringContractError(f"corrected stance target {rule_id} does not fit the check mode {check['mode']}")
        if value != NEAREST_LIMIT and (type(value) is not float or not check["limits"][0] < value < check["limits"][1]):
            raise ScoringContractError(f"corrected stance target {rule_id} must lie within the limits of its rule")
        targets[rule_id] = StanceTarget(None if value == NEAREST_LIMIT else value, entry["source"], entry["reading"])
    return targets


def certain_length_errors(report: dict[str, Any], targets: dict[str, StanceTarget]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Section and result of every certain error an example is made for."""
    return [
        (section, row) for section in report["sections"] for row in section["results"]
        if row["rule_id"] in targets and row["state"] == "candidate" and row["unit"] == FOOT_LENGTH_UNIT
    ]


def correct_stances(
    points: np.ndarray,
    report: dict[str, Any],
    spec: dict[str, Any],
    timeline: dict[str, Any],
    direction: dict[str, Any] | None,
    targets: dict[str, StanceTarget],
    evaluate: Callable[[np.ndarray], dict[str, Any]],
) -> list[CorrectedStance]:
    """One entry per certain stance length error; ``evaluate`` runs every rule on other points.

    ``points`` holds NaN where a point is not reliable. ``direction`` is the validated reference.
    """
    movements = {movement["movement_id"]: movement for movement in spec["movements"]}
    segments = {segment["movement_id"]: segment for segment in timeline["segments"]}
    results = []
    for section, row in certain_length_errors(report, targets):
        name = section["movement_id"]
        try:
            results.append(_correct(
                points, section, row, movements[name], segments[name], float(timeline["fps"]), direction, targets[row["rule_id"]],
                float(np.mean(report["foot_length_range_m"])), evaluate,
            ))
        except Exception as error:  # an extra: whatever goes wrong here must not take the analysis with it
            entry = _entry(section, row, movements[name], targets[row["rule_id"]], float(np.mean(report["foot_length_range_m"])))
            results.append(CorrectedStance({**entry, "reasons": ["calculation_failed"], "detail": f"{type(error).__name__}: {error}"}))
    return results


def _entry(
    section: dict[str, Any], row: dict[str, Any], movement: dict[str, Any], target: StanceTarget, foot_m: float,
) -> dict[str, Any]:
    low, high = row["limits"]
    nearest = low if row["value"] < low else high
    length = nearest if target.foot_lengths is None else target.foot_lengths
    return {
        "movement_id": section["movement_id"], "rule_id": row["rule_id"], "status": "not_drawn", "reasons": [], "detail": None,
        "frame": section["fixation_frame"], "front_foot": movement["stance"].split("_", 1)[0], "foot_length_m": foot_m,
        "measured_foot_lengths": row["value"], "uncertainty_foot_lengths": row["uncertainty"],
        "target_foot_lengths": length, "target_source": target.source, "target_reading": target.reading,
        "limits_foot_lengths": [low, high], "limit_is_error_picture": row["mode"] == "picture",
        "foot_shift_m": (length - row["value"]) * foot_m,
        "foot_shift_allowance_m": row["uncertainty"] * foot_m,
        "shift_to_limit_m": (nearest - row["value"]) * foot_m,
        "hip_shift_m": None, "checks": None, "sentences": [], "pictures": [], "label": LABEL,
    }


def _correct(
    points: np.ndarray, section: dict[str, Any], row: dict[str, Any], movement: dict[str, Any], segment: dict[str, Any], fps: float,
    direction: dict[str, Any] | None, target: StanceTarget, foot_m: float, evaluate: Callable[[np.ndarray], dict[str, Any]],
) -> CorrectedStance:
    entry = _entry(section, row, movement, target, foot_m)
    if direction is None:
        return CorrectedStance({**entry, "reasons": ["movement_direction_missing"]})
    forward = np.asarray(direction[f"{movement['direction']}_vector"], dtype=float) * [1.0, 1.0, 0.0]
    forward /= np.linalg.norm(forward)
    frame, front, shift = entry["frame"], entry["front_foot"], entry["foot_shift_m"]
    if not np.isfinite(points[frame, sorted(LOWER_BODY)]).all():
        return CorrectedStance({**entry, "reasons": ["leg_points_missing"]})
    try:
        moved, hips = _move_front_foot(points, segment, frame, front, shift, forward, fps)
    except _NotPossible as reason:
        return CorrectedStance({**entry, "reasons": [str(reason)]})
    checks, reasons = _check(points, moved, frame, front, forward, section, row, entry["target_foot_lengths"], evaluate(moved))
    entry.update(hip_shift_m={"forward": float(hips @ forward), "up": float(hips[2])}, checks=checks, reasons=reasons)
    if not reasons:
        entry.update(status="drawn", sentences=_sentences(entry))
    return CorrectedStance(entry, points[frame].copy(), moved[frame].copy(), forward)


# --- moving the body --------------------------------------------------------------


def _move_front_foot(
    points: np.ndarray, segment: dict[str, Any], frame: int, front: str, shift: float, forward: np.ndarray, fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """All points with the longer or shorter step, and the hip shift at the end moment.

    The step grows with the foot's own way to its place, so the timing of the movement stays
    what it was. Once the foot stands, both knees keep their bend in every frame.
    """
    start, end = int(segment["start_frame"]), int(segment["end_frame"])
    share = _step_share(points, segment, frame, LEG[front][2], fps)
    at_end = _hip_shift(points[frame], front, shift * forward, forward)
    if np.linalg.norm(at_end) > abs(shift) + 1e-9:
        raise _NotPossible("hips_move_further_than_the_foot")
    moved = points.copy()
    upper_body = [joint for joint in range(points.shape[1]) if joint not in LOWER_BODY]
    for index in range(start, end + 1):
        part = float(share[index - start])
        if part <= 0.0:
            continue
        step = part * shift * forward
        hips = part * at_end
        if part == 1.0 and np.isfinite(points[index, [joint for side in OTHER for joint in LEG[side]]]).all():
            hips = _hip_shift(points[index], front, step, forward)
        moved[index, [LEG[front][2], *SOLE[front]]] += step
        moved[index, [*upper_body, *HIPS]] += hips
        for side in OTHER:
            moved[index, LEG[side][1]] = _knee_place(points[index], moved[index], side)
    return moved, at_end


def _step_share(points: np.ndarray, segment: dict[str, Any], frame: int, ankle: int, fps: float) -> np.ndarray:
    """0 before the step, 1 from shortly before the end moment on, in between how far the foot has come."""
    start, end = int(segment["start_frame"]), int(segment["end_frame"])
    first = int(segment["anchors"].get("landing", start))  # a kick keeps its path; the step is what follows
    path = points[first:frame + 1, ankle]
    away = np.linalg.norm(path - np.nanmedian(points[max(first, frame - 3):frame + 4, ankle], axis=0), axis=1)
    away = np.where(np.isfinite(away), away, np.nanmax(away))
    furthest = int(np.argmax(away))
    standing = 0.04  # metres; nearer than this the foot counts as in its place, as in the timing rules
    come = np.clip(1.0 - (away - standing) / max(float(away[furthest]) - standing, 1e-6), 0.0, 1.0)
    come[:furthest] = 0.0
    # Whatever the foot does, the whole step is there before the first frame a rule reads the stance in.
    seconds = (np.arange(first, frame + 1) - frame) / fps
    ramp = np.clip((seconds + 0.45) / 0.30, 0.0, 1.0)
    share = np.ones(end - start + 1)
    share[:first - start] = 0.0
    share[first - start:frame - start + 1] = np.maximum(np.maximum.accumulate(come), ramp * ramp * (3.0 - 2.0 * ramp))
    return share


def _hip_shift(body: np.ndarray, front: str, step: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Shortest hip shift, forward and up or down, that leaves both hip-to-ankle distances as they are."""
    lines, constants = [], []
    for side, moved in ((front, step), (OTHER[front], np.zeros(3))):
        hip, _, ankle = LEG[side]
        before = body[hip] - body[ankle]
        after = before - moved
        # |after + a*forward + b*UP| = |before|, written as a² + b² + 2(a, b)·line + constant = 0
        lines.append(np.asarray([after @ forward, after[2]]))
        constants.append(float(after @ after - before @ before))
    normal, offset = 2.0 * (lines[0] - lines[1]), constants[0] - constants[1]
    length = float(np.linalg.norm(normal))
    if length < 1e-9:
        raise _NotPossible("knees_cannot_keep_their_bend")
    on_line, along = -offset * normal / length**2, np.asarray([-normal[1], normal[0]]) / length
    half = float(along @ (on_line + lines[1]))
    rest = half**2 - float(on_line @ on_line + 2.0 * on_line @ lines[1] + constants[1])
    if rest < 0.0:
        raise _NotPossible("knees_cannot_keep_their_bend")
    shifts = [on_line + (-half + sign * np.sqrt(rest)) * along for sign in (-1.0, 1.0)]
    shortest = min(shifts, key=lambda item: float(item @ item))
    return shortest[0] * forward + shortest[1] * UP


def _knee_place(before: np.ndarray, after: np.ndarray, side: str) -> np.ndarray:
    """The knee between the moved hip and ankle: same bones, bent the same way as before."""
    hip, knee, ankle = LEG[side]
    if not np.isfinite([before[hip], before[knee], before[ankle], after[hip], after[ankle]]).all():
        return np.full(3, np.nan)
    old, new = before[ankle] - before[hip], after[ankle] - after[hip]
    thigh, shank, reach = np.linalg.norm(before[knee] - before[hip]), np.linalg.norm(before[ankle] - before[knee]), np.linalg.norm(new)
    old, new = old / np.linalg.norm(old), new / reach
    bend = before[knee] - before[hip]
    bend = bend - (bend @ old) * old
    size = float(np.linalg.norm(bend))
    if size < 1e-6:
        return after[hip] + new * reach * thigh / (thigh + shank)
    bend /= size
    bend = bend - (bend @ new) / (1.0 + old @ new) * (old + new)  # the smallest turn from the old leg line to the new one
    along = (thigh**2 + reach**2 - shank**2) / (2.0 * reach)
    return after[hip] + along * new + np.sqrt(max(thigh**2 - along**2, 0.0)) * bend


# --- checking the example ---------------------------------------------------------


def _check(
    points: np.ndarray, moved: np.ndarray, frame: int, front: str, forward: np.ndarray, section: dict[str, Any], row: dict[str, Any],
    target: float, after: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """What the example changed, and every reason not to show it."""
    before_rows = {item["rule_id"]: item for item in section["results"]}
    after_rows = {
        item["rule_id"]: item for other in after["sections"] if other["movement_id"] == section["movement_id"] for item in other["results"]
    }
    result = after_rows[row["rule_id"]]
    new_errors = [name for name, item in after_rows.items()
                  if item["state"] in ERROR_STATES and before_rows[name]["state"] not in ERROR_STATES]
    evidence = row["evidence"]
    window = slice(evidence["start_frame"], evidence["end_frame"] + 1)
    bone_change = max(
        float(np.nanmax(change)) for first, second in BONES
        if np.isfinite(change := np.abs(_length(moved, window, first, second) - _length(points, window, first, second))).any()
    )
    soles = [joint for side in OTHER for joint in SOLE[side]]
    foot_height_change = float(np.max(np.abs(moved[frame, soles, 2] - points[frame, soles, 2])))
    hips_outside = _hips_outside_feet(moved[frame], forward)
    checks = {
        "state_after": result["state"], "foot_lengths_after": result["value"], "new_errors": new_errors,
        "other_results_changed": sorted(
            name for name, item in after_rows.items() if name != row["rule_id"] and item["state"] != before_rows[name]["state"]),
        "bone_change_mm": 1000.0 * bone_change, "foot_height_change_mm": 1000.0 * foot_height_change,
        "knee_angles_deg": {side: {"before": _knee_angle(points[frame], side), "after": _knee_angle(moved[frame], side)} for side in OTHER},
    }
    failed = {
        "target_not_reached": result["value"] is None or abs(result["value"] - target) > MAX_TARGET_MISS,
        "rule_still_says_error": result["state"] in ERROR_STATES,
        "another_error_appeared": bool(new_errors),
        "bone_length_changed": bone_change > MAX_BONE_CHANGE_M,
        "foot_left_the_floor": foot_height_change > MAX_FOOT_HEIGHT_CHANGE_M,
        "impossible_joint_angle": any(_odd_leg(points[frame], moved[frame], side) for side in OTHER),
        "hips_outside_the_feet": hips_outside > max(_hips_outside_feet(points[frame], forward), MAX_HIPS_OUTSIDE_FEET_M),
    }
    return checks, [reason for reason, is_so in failed.items() if is_so]


def _length(points: np.ndarray, window: slice, first: int, second: int) -> np.ndarray:
    return np.linalg.norm(points[window, first] - points[window, second], axis=1)


def _knee_angle(body: np.ndarray, side: str) -> float | None:
    hip, knee, ankle = LEG[side]
    return _angle(body[hip] - body[knee], body[ankle] - body[knee])


def _hips_outside_feet(body: np.ndarray, forward: np.ndarray) -> float:
    """How far the middle of the hips lies in front of or behind both ankles."""
    hips, ankles = float(body[list(HIPS)].mean(axis=0) @ forward), body[[LEG[side][2] for side in OTHER]] @ forward
    return float(max(ankles.min() - hips, hips - ankles.max(), 0.0))


def _odd_leg(before: np.ndarray, after: np.ndarray, side: str) -> bool:
    for limit, angle in (
        (MAX_ANKLE_BEND_DEG, _ankle_bend), (MAX_HIP_BEND_DEG, _hip_bend), (MAX_KNEE_OFF_FOOT_DEG, _knee_off_foot),
    ):
        was, now = angle(before, side), angle(after, side)
        if now is not None and now > limit and (was is None or now > was + MAX_WORSE_DEG):
            return True
    return False


def _ankle_bend(body: np.ndarray, side: str) -> float | None:
    """Shin over the foot: 0 when they stand at a right angle, positive when the knee is forward."""
    heel, big_toe, _ = SOLE[side]
    angle = _angle(body[LEG[side][1]] - body[LEG[side][2]], body[big_toe] - body[heel])
    return None if angle is None else 90.0 - angle


def _hip_bend(body: np.ndarray, side: str) -> float | None:
    """Thigh against the trunk: 0 when the leg hangs in line with it."""
    trunk = body[list(SHOULDERS)].mean(axis=0) - body[list(HIPS)].mean(axis=0)
    if not np.isfinite(trunk).all():
        return None
    angle = _angle(body[LEG[side][1]] - body[LEG[side][0]], trunk)
    return None if angle is None else 180.0 - angle


def _knee_off_foot(body: np.ndarray, side: str) -> float | None:
    hip, knee, ankle = (body[joint] for joint in LEG[side])
    line = (ankle - hip) / np.linalg.norm(ankle - hip)
    bend = (knee - hip) - ((knee - hip) @ line) * line
    if np.linalg.norm(bend) <= MIN_KNEE_BEND_M:
        return None
    heel, *toes = SOLE[side]
    return _angle(bend * [1.0, 1.0, 0.0], (body[toes].mean(axis=0) - body[heel]) * [1.0, 1.0, 0.0])


# --- words ------------------------------------------------------------------------


def _cm(metres: float) -> str:
    return f"{abs(100.0 * metres):.0f}"


def _sentences(entry: dict[str, Any]) -> list[str]:
    """The main sentence first. A plain page shows these words as they are."""
    shift, allowance = abs(entry["foot_shift_m"]), entry["foot_shift_allowance_m"]
    longer = entry["foot_shift_m"] > 0.0
    length = f"{entry['target_foot_lengths']:g}".replace(".", ",")
    sentences = [
        f"Öndeki ({SIDES[entry['front_foot']]}) ayak yaklaşık {_cm(shift)} cm daha {'ileride' if longer else 'geride'} olmalıydı "
        f"(ölçüm payıyla {_cm(shift - allowance)}–{_cm(shift + allowance)} cm)."
    ]
    if entry["limit_is_error_picture"]:
        sentences.append(
            f"{entry['target_reading']} "
            f"Kaynağın hata resmindeki ölçüden çıkmaya yaklaşık {_cm(entry['shift_to_limit_m'])} cm yeterdi, ama duruş yine {'kısa' if longer else 'uzun'} kalırdı."
        )
    else:
        sentences.append(f"Bu, kaynağın kabul ettiği en {'kısa' if longer else 'uzun'} duruştur ({length} ayak boyu).")
    hips, height = entry["hip_shift_m"]["forward"], entry["hip_shift_m"]["up"]
    way = f"Bu yüzden kalça ve üst gövde yaklaşık {_cm(hips)} cm {'öne' if hips > 0.0 else 'arkaya'} kayar"
    if abs(height) >= 0.005:
        way += f", {_cm(height)} cm {'alçalır' if height < 0.0 else 'yükselir'}"
    sentences.append(f"Öndeki dizin bükülmesi ölçüldüğü gibi bırakıldı; daha çok bükülmesi gerekip gerekmediğini bu örnek söylemez. {way}.")
    return sentences

"""Limits read from the error pictures of the 2014 WTF scoring guidelines.

The joints of a drawing are marked like skeleton points, and the rule's own quantity
is computed from them. The limit is the most lenient error picture plus a reading
margin, rounded outward: always in the athlete's favour. Nothing here is a printed
number; the points stay in a file so that anyone can check or redo a reading.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from src.poomsae_scoring.contracts import ScoringContractError, load_yaml_mapping

RULE_KEYS = {"formula", "margin", "step", "correct"}
HEAD_HEIGHT_CM = 24.0  # crown to chin with hair, only to scale the high-block drawings


def _direction(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _between(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(_direction(first), _direction(second)), -1.0, 1.0))))


def _trunk(p: dict[str, np.ndarray]) -> float:
    return float(p["hip_level"][1] - p["shoulder"][1])


def _foot(p: dict[str, np.ndarray]) -> float:
    return float(np.linalg.norm(p["foot_end"] - p["foot_start"]))


def _foot_centres(p: dict[str, np.ndarray]) -> float:
    centres = [(p[f"{s}_heel"] + (p[f"{s}_big"] + p[f"{s}_small"]) / 2.0) / 2.0 for s in ("left", "right")]
    return abs(float(centres[1][0] - centres[0][0])) / _foot(p)


def _foot_heading(p: dict[str, np.ndarray]) -> float:
    axis = (p["big"] + p["small"]) / 2.0 - p["heel"]  # the drawn athlete faces down the page
    return float(np.degrees(np.arctan2(np.dot(axis, p["outward"]), axis[1])))


def _heel_gap(p: dict[str, np.ndarray]) -> float:
    return abs(float(np.dot(p["second_heel"] - p["first_heel"], p["across"]))) / _foot(p)


def _lean(p: dict[str, np.ndarray]) -> float:
    trunk = p["top"] - p["bottom"]
    return float(np.degrees(np.arctan2(np.dot(trunk, p["forward"]), -trunk[1])))


def _axis_distance(p: dict[str, np.ndarray]) -> float:
    thigh, fist = p["knee"] - p["hip"], p["point"] - p["hip"]
    along = float(np.clip(np.dot(fist, thigh) / np.dot(thigh, thigh), 0.0, 1.0))
    return 100.0 * float(np.linalg.norm(fist - along * thigh)) / _trunk(p)


FORMULAS: dict[str, Callable[[dict[str, np.ndarray]], float]] = {
    "foot_centres": _foot_centres,
    "foot_heading": _foot_heading,
    "heel_gap": _heel_gap,
    "lean": _lean,
    "axis_distance": _axis_distance,
    "side_offset": lambda p: 100.0 * float(np.dot((p["point"] - p["line"]) * [1.0, 0.0], p["outward"])) / _trunk(p),
    "trunk_height": lambda p: 100.0 * float(p["hip_level"][1] - p["point"][1]) / _trunk(p),
    "above_line": lambda p: 100.0 * float(p["line"][1] - p["point"][1]) / _trunk(p),
    "head_scaled_cm": lambda p: (
        HEAD_HEIGHT_CM * float(np.linalg.norm(p["first"] - p["second"])) / float(p["chin"][1] - p["crown"][1])
    ),
    "joint_angle": lambda p: _between(p["start"] - p["joint"], p["end"] - p["joint"]),
    "bend": lambda p: _between(p["joint"] - p["start"], p["end"] - p["joint"]),
}


def load_picture_readings(path: str | Path) -> dict[str, dict[str, Any]]:
    """Every rule with its readings and the limits they give."""
    data = load_yaml_mapping(path, label="guideline picture readings")
    if set(data) != {"schema_version", "source", "rules"} or data["schema_version"] != 1 or data["source"] != "B":
        raise ScoringContractError("guideline picture readings must be schema 1 of source B")
    return {rule_id: _rule(rule_id, entry) for rule_id, entry in data["rules"].items()}


def _rule(rule_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    label = f"picture readings of {rule_id}"
    sides = [side for side in ("low", "high") if side in entry]
    if set(entry) - {"low", "high"} != RULE_KEYS or not sides:
        raise ScoringContractError(f"{label}: keys are invalid")
    if entry["formula"] != "value" and entry["formula"] not in FORMULAS:
        raise ScoringContractError(f"{label}: unknown formula {entry['formula']!r}")
    margin, step = float(entry["margin"]), float(entry["step"])
    if not (margin > 0.0 and step > 0.0):
        raise ScoringContractError(f"{label}: margin and step must be above zero")
    values = {side: [_value(label, entry["formula"], item) for item in entry[side]] for side in ("correct", *sides)}
    if any(not values[side] for side in sides):
        raise ScoringContractError(f"{label}: an error side has no reading")
    limits = limits_from_values(values, margin, step)
    for value in values["correct"]:
        if value <= limits.get("low", -math.inf) or value >= limits.get("high", math.inf):
            raise ScoringContractError(f"{label}: the correct drawing would be an error")
    return {
        "values": values, "pages": sorted({item["page"] for side in values for item in entry[side]}),
        "operator": "range" if len(limits) == 2 else "min" if "low" in limits else "max",
        "limits": [round(limit, 6) for limit in limits.values()], "margin": margin,
    }


def limits_from_values(values: dict[str, list[float]], margin: float, step: float) -> dict[str, float]:
    """The most lenient error reading plus the margin, rounded outward to the step: the athlete's favour."""
    limits = {}
    if values.get("low"):
        limits["low"] = _outward((min(values["low"]) - margin) / step, math.floor) * step
    if values.get("high"):
        limits["high"] = _outward((max(values["high"]) + margin) / step, math.ceil) * step
    return limits


def reading_value(formula: str, points: dict[str, Any]) -> float:
    """The rule's quantity from one set of marked points."""
    return FORMULAS[formula]({name: np.asarray(point, dtype=float) for name, point in points.items()})


def _outward(steps: float, rounding: Callable[[float], int]) -> int:
    return rounding(round(steps, 6))  # 14.000000001 steps are 14


def _value(label: str, formula: str, item: dict[str, Any]) -> float:
    if formula == "value":
        if set(item) != {"page", "value"}:
            raise ScoringContractError(f"{label}: a direct reading needs a page and a value")
        return float(item["value"])
    if set(item) != {"page", "points"}:
        raise ScoringContractError(f"{label}: a reading needs a page and points")
    return reading_value(formula, item["points"])

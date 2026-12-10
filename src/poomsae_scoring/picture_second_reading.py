"""Blind second reading of the error pictures of the 2014 WTF scoring guidelines.

The limits of the picture rules come from points one person marked on the guideline
drawings (``guideline_picture_readings.yaml``). Here a second person marks the same
drawings without seeing those points, and the two readings are compared rule by rule.

The marking page gets only the drawing, the order of the points and what each point
is; never a first-reading coordinate, value or limit. Nothing here changes a limit:
the comparison only reports what the second reading would give.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from src.poomsae_scoring.contracts import ScoringContractError, load_yaml_mapping
from src.poomsae_scoring.picture_readings import limits_from_values, load_picture_readings, reading_value

SIDES = ("correct", "low", "high")
SIDE_LABELS = {
    "correct": "Doğru çizim",
    "low": "Hata resmi (az / alçak / içeri / geriye)",
    "high": "Hata resmi (çok / yüksek / dışarı / öne)",
}
DIRECTIONS = {"outward", "across", "forward"}  # given with the drawing, not marked
MODE_OVERRIDES = {("EM-03", "first"): "x", ("EM-03", "second"): "x"}  # a horizontal distance
SAME_FIGURE_PX = 150.0
CROP_PX = (560.0, 600.0)
CROP_MARGIN_PX = 110.0
ANSWER_KIND = "tk3d_picture_second_reading"


def load_guide(path: str | Path) -> dict[str, Any]:
    data = load_yaml_mapping(Path(path), label="picture second reading guide")
    if set(data) != {"schema_version", "source", "rules"} or data["schema_version"] != 1 or data["source"] != "B":
        raise ScoringContractError("the second reading guide must be schema 1 of source B")
    for rule_id, entry in data["rules"].items():
        if set(entry) != {"title", "figures", "points"} or set(entry["figures"]) - set(SIDES):
            raise ScoringContractError(f"second reading guide of {rule_id}: keys are invalid")
    return data["rules"]


def second_reading_items(readings_path: str | Path, guide_path: str | Path) -> list[dict[str, Any]]:
    """One item per drawn figure. Readings of the same figure by the first reader share one item."""
    raw = load_yaml_mapping(Path(readings_path), label="guideline picture readings")["rules"]
    guide = load_guide(guide_path)
    marked = {rule_id for rule_id, entry in raw.items() if entry["formula"] != "value"}
    if set(guide) != marked:
        raise ScoringContractError(f"second reading guide and readings differ: {sorted(set(guide) ^ marked)}")
    items: list[dict[str, Any]] = []
    for rule_id in guide:
        entry, text = raw[rule_id], guide[rule_id]
        for side in SIDES:
            readings = entry.get(side) or []
            if readings and side not in text["figures"]:
                raise ScoringContractError(f"second reading guide of {rule_id} does not say which {side} figure")
            figures: list[dict[str, Any]] = []
            for index, reading in enumerate(readings):
                points = reading["points"]
                marked_names = [name for name in points if name not in DIRECTIONS]
                if set(marked_names) != set(text["points"]):
                    raise ScoringContractError(f"second reading guide of {rule_id}: points differ from the readings")
                fixed = {name: list(points[name]) for name in points if name in DIRECTIONS}
                centre = _centre(points)
                for figure in figures:
                    if (figure["page"] == reading["page"] and figure["fixed"] == fixed
                            and math.dist(figure["centre"], centre) < SAME_FIGURE_PX):
                        figure["first"].append(index)
                        figure["all_points"].append(points)
                        break
                else:
                    figures.append({"page": reading["page"], "fixed": fixed, "centre": centre, "first": [index],
                                    "all_points": [points]})
            for number, figure in enumerate(figures, start=1):
                first_points = figure["all_points"][0]
                items.append({
                    "id": f"{rule_id}-{side}-{number}",
                    "rule": rule_id,
                    "side": side,
                    "formula": entry["formula"],
                    "page": figure["page"],
                    "title": text["title"],
                    "side_label": SIDE_LABELS[side],
                    "figure": text["figures"][side],
                    "hint": _hint(entry["formula"], figure["fixed"]),
                    "points": [
                        {"name": name, "text": description, "mode": _mode(rule_id, name, first_points[name])}
                        for name, description in text["points"].items()
                    ],
                    "fixed": figure["fixed"],
                    "first": figure["first"],
                    "crop": _crop(figure["all_points"]),
                })
    return items


def public_item(item: dict[str, Any]) -> dict[str, Any]:
    """What the marking page may know: no first-reading index, value or direction."""
    keys = ("id", "rule", "page", "title", "side_label", "figure", "hint", "points", "crop")
    return {key: item[key] for key in keys}


def compare_second_reading(
    readings_path: str | Path, guide_path: str | Path, answers: dict[str, Any],
) -> dict[str, Any]:
    """Values and limits of the second reading next to the first one. Changes nothing."""
    items = second_reading_items(readings_path, guide_path)
    _check_answers(answers, items)
    raw = load_yaml_mapping(Path(readings_path), label="guideline picture readings")["rules"]
    first = load_picture_readings(readings_path)
    figures, rules = [], []
    for rule_id, reading in first.items():
        entry = raw[rule_id]
        if entry["formula"] == "value":
            rules.append({"rule": rule_id, "status": "not_marked", "first_limits": reading["limits"],
                          "note": "değerler elle bulundu, AD-063"})
            continue
        second: dict[str, list[float]] = {side: [] for side in SIDES}
        complete = {side: True for side in SIDES}
        for item in (item for item in items if item["rule"] == rule_id):
            answer = answers["items"].get(item["id"])
            first_values = [reading["values"][item["side"]][index] for index in item["first"]]
            row = {"id": item["id"], "rule": rule_id, "side": item["side"], "first": first_values,
                   "second": None, "difference": None, "note": ""}
            if answer is None or answer.get("unreadable"):
                complete[item["side"]] = False
                row["note"] = "okunamadı" if answer else "işaretlenmedi"
                if answer and answer.get("note"):
                    row["note"] += f": {answer['note']}"
            else:
                value = reading_value(entry["formula"], {**_points(item, answer["points"]), **item["fixed"]})
                second[item["side"]].append(value)
                row["second"] = round(value, 4)
                low, high = min(first_values), max(first_values)
                row["difference"] = round(value - low if value < low else value - high if value > high else 0.0, 4)
            figures.append(row)
        margin, step = reading["margin"], float(entry["step"])
        error_sides = [side for side in ("low", "high") if reading["values"].get(side)]
        status, second_limits, steps = "incomplete", None, None
        if all(complete[side] and second[side] for side in error_sides):
            limits = limits_from_values(second, margin, step)
            second_limits = [round(limits[side], 6) for side in error_sides]
            steps = [round((new - old) / step) for new, old in zip(second_limits, reading["limits"], strict=True)]
            status = "same" if not any(steps) else "different"
        combined = limits_from_values(
            {side: reading["values"].get(side, []) + second[side] for side in error_sides}, margin, step,
        )
        rules.append({
            "rule": rule_id, "status": status, "operator": reading["operator"], "first_limits": reading["limits"],
            "second_limits": second_limits, "step_change": steps,
            "combined_limits": [round(combined[side], 6) for side in error_sides], "step": step,
            "correct_second": [round(value, 4) for value in second["correct"]],
            "correct_inside_first": all(_inside(value, reading["limits"], error_sides) for value in second["correct"]),
            "correct_inside_second": None if second_limits is None else all(
                _inside(value, second_limits, error_sides) for value in second["correct"]),
        })
    return {
        "schema_version": 1, "kind": "tk3d_picture_second_reading_comparison", "reader": answers.get("reader", ""),
        "date": answers.get("date", ""), "rules": rules, "figures": figures,
        "summary": {status: sum(rule["status"] == status for rule in rules)
                    for status in ("same", "different", "incomplete", "not_marked")},
    }


def _check_answers(answers: dict[str, Any], items: list[dict[str, Any]]) -> None:
    if answers.get("kind") != ANSWER_KIND or answers.get("schema_version") != 1 or not isinstance(
            answers.get("items"), dict):
        raise ScoringContractError("these are not second reading answers of schema 1")
    known = {item["id"]: item for item in items}
    unknown = set(answers["items"]) - set(known)
    if unknown:
        raise ScoringContractError(f"answers for unknown figures: {sorted(unknown)}")
    for item_id, answer in answers["items"].items():
        if answer.get("unreadable"):
            continue
        names = {point["name"] for point in known[item_id]["points"]}
        points = answer.get("points") or {}
        if set(points) != names:
            raise ScoringContractError(f"{item_id}: points must be exactly {sorted(names)}")
        for name, point in points.items():
            if len(point) != 2 or not all(isinstance(value, int | float) and math.isfinite(value) for value in point):
                raise ScoringContractError(f"{item_id}: point {name} is not two finite numbers")


def _points(item: dict[str, Any], marked: dict[str, list[float]]) -> dict[str, list[float]]:
    """Only the coordinate a point is read for counts, as in the first reading."""
    points = {}
    for point in item["points"]:
        x, y = (float(value) for value in marked[point["name"]])
        points[point["name"]] = [x if point["mode"] != "y" else 0.0, y if point["mode"] != "x" else 0.0]
    return points


def _inside(value: float, limits: list[float], sides: list[str]) -> bool:
    by_side = dict(zip(sides, limits, strict=True))
    return by_side.get("low", -math.inf) < value < by_side.get("high", math.inf)


def _mode(rule_id: str, name: str, point: list[float]) -> str:
    if (rule_id, name) in MODE_OVERRIDES:
        return MODE_OVERRIDES[rule_id, name]
    return "y" if point[0] == 0 else "x" if point[1] == 0 else "xy"


def _hint(formula: str, fixed: dict[str, list[float]]) -> str:
    if formula == "foot_heading" and "outward" in fixed:
        return "Resmin solundaki ayak izini okuyun." if fixed["outward"][0] < 0 else "Resmin sağındaki ayak izini okuyun."
    return ""


def _centre(points: dict[str, list[float]]) -> tuple[float, float]:
    xs = [p[0] for name, p in points.items() if name not in DIRECTIONS and p[0] != 0]
    ys = [p[1] for name, p in points.items() if name not in DIRECTIONS and p[1] != 0]
    return (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0


def _crop(readings: list[dict[str, list[float]]]) -> list[int]:
    """A window of fixed size around the figure, so its edges do not show where the points were."""
    xs = [p[0] for points in readings for name, p in points.items() if name not in DIRECTIONS and p[0] != 0]
    ys = [p[1] for points in readings for name, p in points.items() if name not in DIRECTIONS and p[1] != 0]
    width = max(CROP_PX[0], max(xs) - min(xs) + 2 * CROP_MARGIN_PX)
    height = max(CROP_PX[1], max(ys) - min(ys) + 2 * CROP_MARGIN_PX)
    centre_x, centre_y = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    return [int(round(centre_x - width / 2)), int(round(centre_y - height / 2)), int(round(width)), int(round(height))]

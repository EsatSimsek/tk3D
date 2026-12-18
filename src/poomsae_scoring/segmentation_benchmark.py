"""Benchmark the stand-alone segmentation on synthetic performances with known events."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.poomsae_scoring.automatic_segmentation import detect_automatic_segments
from src.poomsae_scoring.synthetic_performance import Scenario, generate_performance

SCENARIOS = (
    Scenario("clean_full_form", seed=1),
    Scenario("noise_15mm", seed=2, noise_m=0.015),
    Scenario("noise_and_dropout", seed=3, noise_m=0.020, dropout_ratio=0.03),
    Scenario("stray_motion_before_form", seed=4, stray_start=True),
    Scenario("long_pause_mid_form", seed=5, long_pause_after=(7,)),
    Scenario("no_hold_between_movements", seed=6, flow_after=(1, 3, 5, 9, 11), noise_m=0.010),
    Scenario("fast_and_slow_tempo", seed=7, tempo=(0.75, 1.35), noise_m=0.010),
    Scenario("truncated_after_m06", seed=8, movement_count=6, noise_m=0.010),
    Scenario("left_out_m05", seed=9, noise_m=0.010, left_out=("M05",)),
    Scenario("left_out_kick_m13", seed=10, noise_m=0.010, left_out=("M13",)),
)
EVENT_KEYS = ("start", "turn", "step", "weight_transfer", "execution", "kick_execution", "kick_apex",
              "rechamber", "landing", "punch_execution", "fixation")


def run_scenario(movements: list[dict[str, Any]], scenario: Scenario) -> dict[str, Any]:
    data = generate_performance(movements, scenario)
    result = detect_automatic_segments(data["points"], fps=data["fps"], movements=movements, quality=data["quality"])
    detected = {segment["movement_id"]: segment for segment in result["segments"]}
    errors: dict[str, list[float]] = {key: [] for key in EVENT_KEYS}
    missing: dict[str, int] = {key: 0 for key in EVENT_KEYS}
    identity_ok = [segment["movement_id"] for segment in result["segments"]] == [row["movement_id"] for row in data["truth"]]
    phases_by_id = {movement["movement_id"]: set(movement["phases"]) | {"start"} for movement in movements}
    for truth in data["truth"]:
        segment = detected.get(truth["movement_id"])
        for key in EVENT_KEYS:
            # Only events the spec names as a phase of this movement are scored.
            if key not in truth or key not in phases_by_id[truth["movement_id"]]:
                continue
            if segment is None:
                missing[key] += 1
                continue
            frame = segment["start_frame"] if key == "start" else segment["anchors"].get(
                "preparation" if key == "start" else key)
            if frame is None:
                missing[key] += 1
                continue
            errors[key].append(float(frame) - float(truth[key]))
    return {
        "scenario": scenario.name,
        "expected_movements": len(data["truth"]),
        "detected_movements": len(result["segments"]),
        "identity_and_count_correct": identity_ok,
        "selection_status": result["selection"]["status"],
        "left_out_movement_ids": list(scenario.left_out),
        "not_found_movement_ids": [key for key, row in result["movement_presence"].items() if row["status"] == "not_found"],
        "unclear_movement_ids": [key for key, row in result["movement_presence"].items() if row["status"] == "unclear"],
        "events": {
            key: {
                "count": len(values), "missing": missing[key],
                "mean_signed_frames": round(float(np.mean(values)), 2) if values else None,
                "mae_frames": round(float(np.mean(np.abs(values))), 2) if values else None,
                "max_abs_frames": round(float(np.max(np.abs(values))), 2) if values else None,
            }
            for key, values in errors.items() if values or missing[key]
        },
    }


def run_benchmark(movements: list[dict[str, Any]], scenarios: tuple[Scenario, ...] = SCENARIOS) -> dict[str, Any]:
    rows = [run_scenario(movements, scenario) for scenario in scenarios]
    return {
        "schema_version": 1,
        "status": "synthetic_segmentation_benchmark",
        "fps": 60.0,
        "data_kind": "synthetic_kinematic_athlete_not_recording",
        "scenario_count": len(rows),
        "identity_and_count_correct": sum(row["identity_and_count_correct"] for row in rows),
        "left_out_named_exactly": sum(row["not_found_movement_ids"] == row["left_out_movement_ids"] for row in rows),
        "scenarios": rows,
    }

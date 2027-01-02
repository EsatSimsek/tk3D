"""Compute and draw an example for every certain stance length error of a technique-rule report.

The example is computed, not measured; it changes no result and carries no points. The report
says for each error whether an example was drawn and, if not, why. The pictures show the athlete
and whoever stands behind: they stay below outputs/. UZMANA GÖSTERİLMEZ: not before the expert's
independent review is finished.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifact_contracts import load_run_bound_main_3d_artifact  # noqa: E402
from src.artifact_io import sha256_file, write_json_exclusive  # noqa: E402
from src.camera_calibration import CalibrationBundle, camera_centres_in_analysis, load_calibration_bundle  # noqa: E402
from src.poomsae_scoring import load_movement_timeline, load_poomsae_spec  # noqa: E402
from src.poomsae_scoring.corrected_stance import (  # noqa: E402
    LABEL,
    REASON_TEXT,
    CorrectedStance,
    certain_length_errors,
    correct_stances,
    load_stance_targets,
)
from src.poomsae_scoring.corrected_stance_picture import draw_corrected_stance  # noqa: E402
from src.poomsae_scoring.direction_reference import validate_athlete_local_direction_reference  # noqa: E402
from src.poomsae_scoring.rule_review import _read_frames  # noqa: E402
from src.poomsae_scoring.technique_rules import evaluate_technique_rules, load_technique_rules  # noqa: E402

TARGETS = ROOT / "config" / "scoring" / "technique_rules" / "taegeuk_1_corrected_stance.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Kesin duruş boyu hatasına hesaplanmış örnek (puan yok).")
    parser.add_argument("--report", required=True, help="technique_rules_report.json of the run")
    parser.add_argument("--camera", action="append", default=[], help="camera_id=video path; repeatable")
    parser.add_argument("--targets", default=str(TARGETS))
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    videos = {}
    for item in args.camera:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--camera must be camera_id=path: {item}")
        videos[name] = _resolve(path)
    output = _resolve(args.output_json)
    if output.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite: {output}")

    report_path, targets_path = _resolve(args.report), _resolve(args.targets)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    paths = {label: Path(item["path"]) for label, item in report["bindings"].items()}
    changed = [label for label, path in paths.items() if not path.is_file() or sha256_file(path) != report["bindings"][label]["sha256"]]
    if changed:
        raise SystemExit(f"The report was made from other files: {', '.join(changed)}")
    catalogue = load_technique_rules(paths["catalogue"])
    targets = load_stance_targets(targets_path, catalogue)
    stances = []
    if certain_length_errors(report, targets):
        calibration = load_calibration_bundle(paths["calibration"]) if "calibration" in paths else None
        stances = _examples(report, paths, catalogue, targets, calibration)
        for stance in stances:
            if stance.report["status"] == "drawn":
                _draw(stance, _resolve(args.output_dir), calibration, videos)
    write_json_exclusive(output, {
        "schema_version": 1, "status": "written", "reason": None, "label": LABEL, "score_effect": None,
        "targets": {"path": str(targets_path), "sha256": sha256_file(targets_path)},
        "technique_rules": {"path": str(report_path), "sha256": sha256_file(report_path)},
        "examples": [stance.report for stance in stances],
    })
    print(output)


def _examples(
    report: dict[str, Any], paths: dict[str, Path], catalogue: dict[str, Any], targets: dict[str, Any], calibration: CalibrationBundle | None,
) -> list[CorrectedStance]:
    pose, _ = load_run_bound_main_3d_artifact(paths["pose"])
    spec = load_poomsae_spec(paths["poomsae_spec"])
    timeline = load_movement_timeline(paths["movement_timeline"], spec)
    direction = json.loads(paths["direction_reference"].read_text(encoding="utf-8")) if "direction_reference" in paths else None
    centres = None if calibration is None else camera_centres_in_analysis(calibration)
    points = np.asarray(pose["keypoints_3d_world"], dtype=float)
    points = np.where(np.asarray(pose["reliability_valid_mask"], dtype=bool)[..., None], points, np.nan)

    def evaluate(moved: np.ndarray) -> dict[str, Any]:
        return evaluate_technique_rules(
            {**pose, "keypoints_3d_world": moved}, spec, timeline, catalogue, direction_reference=direction,
            foot_length_m=report["foot_length_range_m"], camera_centres=centres)

    binding = timeline["source_binding"]
    reference = validate_athlete_local_direction_reference(
        direction, expected_session_id=binding["session_id"], expected_pose_sha256=binding["pose_file_sha256"])
    return correct_stances(points, report, spec, timeline, reference, targets, evaluate)


def _draw(stance: CorrectedStance, folder: Path, calibration: CalibrationBundle | None, videos: dict[str, Path]) -> None:
    """An example whose picture cannot be made is not shown at all, and the report says why."""
    def read_frame(camera: str, frame: int) -> np.ndarray | None:
        return _read_frames(videos[camera], {frame})[frame] if camera in videos else None

    try:
        stance.report["pictures"] = draw_corrected_stance(stance, folder, calibration, read_frame)
    except Exception as error:
        stance.report.update(status="not_drawn", reasons=["picture_failed"], detail=f"{type(error).__name__}: {error}", sentences=[])
        print(f"Örnek çizilemedi ({stance.report['movement_id']}): {REASON_TEXT['picture_failed']}: {error}")


def _resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


if __name__ == "__main__":
    main()

"""Evaluate the source-bound Taegeuk 1 technique rules on one analysed recording.

The report lists review candidates and measurements; it never contains points.
Rules written in foot lengths need the athlete's foot length: one ruler value
(``--foot-length-m 0.265``) or a range (``--foot-length-m 0.26 0.28``). A range decides
only when every length in it agrees; without a length they only report centimetres.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.artifact_contracts import load_run_bound_main_3d_artifact  # noqa: E402
from src.artifact_io import sha256_file  # noqa: E402
from src.camera_calibration import camera_centres_in_analysis, load_calibration_bundle  # noqa: E402
from src.poomsae_scoring import load_movement_timeline, load_poomsae_spec  # noqa: E402
from src.poomsae_scoring.rule_events import build_rule_events, form_finding_rows  # noqa: E402
from src.poomsae_scoring.technique_rules import evaluate_technique_rules, load_technique_rules  # noqa: E402

CSV_FIELDS = (
    "movement_id", "rule_id", "state", "measure_label", "value", "uncertainty", "unit", "target", "operator",
    "limits", "basis_label", "source", "reason", "correct", "error",
)
FORM_FIELDS = (
    "finding_id", "kind", "state", "movement_ids", "title", "start_time_sec", "end_time_sec", "start_frame", "end_frame", "rule_id", "source",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Source-bound Taegeuk 1 technique rules (no points).")
    parser.add_argument("--pose", required=True)
    parser.add_argument("--poomsae-spec", required=True)
    parser.add_argument("--timeline", required=True)
    parser.add_argument("--catalogue", required=True)
    parser.add_argument("--direction-reference")
    parser.add_argument(
        "--foot-length-m", type=float, nargs="+", metavar="METRES",
        help="Athlete's foot length in metres: one ruler value, or a low and a high value (for example from the shoe size).",
    )
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-form-csv", help="Also write what was left out, repeated or done wrongly as a whole.")
    parser.add_argument("--output-events", help="Also write the video and review events.")
    args = parser.parse_args()

    inputs = {
        "pose": args.pose, "poomsae_spec": args.poomsae_spec, "movement_timeline": args.timeline,
        "catalogue": args.catalogue,
    }
    if args.direction_reference:
        inputs["direction_reference"] = args.direction_reference
    paths = {label: _resolve(value) for label, value in inputs.items()}
    for label, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"Input file is missing ({label}): {path}")
    form_csv = _resolve(args.output_form_csv) if args.output_form_csv else None
    events_json = _resolve(args.output_events) if args.output_events else None
    outputs = [_resolve(args.output_json), _resolve(args.output_csv), *(path for path in (form_csv, events_json) if path is not None)]
    for target in outputs:
        if target.exists():
            raise SystemExit(f"Output already exists; refusing to overwrite: {target}")

    pose, _ = load_run_bound_main_3d_artifact(paths["pose"])
    spec = load_poomsae_spec(paths["poomsae_spec"])
    direction = (
        json.loads(paths["direction_reference"].read_text(encoding="utf-8")) if "direction_reference" in paths else None
    )
    timeline = load_movement_timeline(paths["movement_timeline"], spec)
    calibration = _pose_calibration(pose, paths["pose"])
    if calibration is None:
        print("Uyarı: pozun kalibrasyon dosyası bulunamadı; ayak ucunun örtülmesi denetlenmedi.")
    else:
        paths["calibration"] = calibration
    report = evaluate_technique_rules(
        pose, spec, timeline, load_technique_rules(paths["catalogue"]),
        direction_reference=direction, foot_length_m=args.foot_length_m,
        camera_centres=None if calibration is None else camera_centres_in_analysis(load_calibration_bundle(calibration)),
    )
    report["bindings"] = {label: {"path": str(path), "sha256": sha256_file(path)} for label, path in paths.items()}
    for target in outputs:
        target.parent.mkdir(parents=True, exist_ok=True)
    with outputs[0].open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with outputs[1].open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for section in report["sections"]:
            for result in section["results"]:
                writer.writerow({
                    **result,
                    "limits": None if result["limits"] is None else "-".join(f"{item:g}" for item in result["limits"]),
                })
    if form_csv is not None:
        with form_csv.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FORM_FIELDS)
            writer.writeheader()
            for row in form_finding_rows(report, float(timeline["fps"])):
                writer.writerow({**row, "movement_ids": " ".join(row["movement_ids"])})
    if events_json is not None:
        with events_json.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(build_rule_events(report, timeline), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    for target in outputs:
        print(target)


def _pose_calibration(pose: dict, pose_path: Path) -> Path | None:
    """The exact calibration the pose was made with; the project folder may have moved since."""
    provenance = pose["provenance"]
    for path in (
        Path(provenance["calibration_snapshot"]),
        pose_path.parents[1] / "calibration" / "cameras.json",
        ROOT / "outputs" / pose["session_id"] / "calibration" / "cameras.json",
    ):
        if path.is_file() and sha256_file(path) == provenance["calibration_sha256"]:
            return path.resolve()
    return None


def _resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


if __name__ == "__main__":
    main()

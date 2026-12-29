"""Check strike ends and stops of one or more runs against optical motion capture (MADS)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.exporter import export_session_json
from src.ground_truth_io import load_pose_sequence_json
from src.motion_timing_validation import (
    clock_offset_frames, compare_stops, compare_strike_ends, reference_wholebody, summarize_stops, summarize_strikes,
)
from src.pixel_limits import REFERENCE_ERROR_KEY
from src.poomsae_scoring.automatic_segmentation import detect_automatic_segments
from src.poomsae_scoring.contracts import load_poomsae_spec
from src.poomsae_scoring.fixation import prepare_fixation_signals

SPEC = ROOT / "config" / "scoring" / "poomsae" / "taegeuk_1_jang_v0_draft.yaml"


def validate_run(session_path: Path, run_dir: Path) -> dict:
    session = yaml.safe_load(session_path.read_text(encoding="utf-8"))
    pose = load_pose_sequence_json(run_dir / "json" / "vitpose_session_3d.json", "keypoints_3d_world")
    truth = load_pose_sequence_json(session["mads"]["ground_truth_path"], "keypoints_3d_ground_truth", require_joint_names=True)
    fps, count = float(pose.fps), len(pose.points_m)
    if count != len(truth.points_m) or not np.isclose(fps, float(truth.fps)):
        raise SystemExit(f"{run_dir}: poz ve hareket yakalama aynı kare sayısı ve hızda olmalı (stride 1 ile çalıştırın)")
    quality = {key: np.asarray(pose.metadata[key], dtype=kind) for key, kind in
               (("reliability_valid_mask", bool), ("used_cameras", float), ("reprojection_error", float), (REFERENCE_ERROR_KEY, float))
               if key != REFERENCE_ERROR_KEY or key in pose.metadata}
    quality["inference_stride"] = pose.metadata.get("inference_stride", 1)
    reference_points, reference_quality = reference_wholebody(truth.points_m, truth.joint_names)
    system = prepare_fixation_signals(pose.points_m, fps, quality=quality)
    reference = prepare_fixation_signals(reference_points, fps, quality=reference_quality)
    for name, signals in (("poz", system), ("hareket yakalama", reference)):
        if signals["blocking_reason"]:
            raise SystemExit(f"{run_dir}: {name} kullanılamıyor: {signals['blocking_reason']}")
    clock = clock_offset_frames(pose.points_m, reference_points, fps)
    if clock["status"] != "found":
        raise SystemExit(f"{run_dir}: video ile hareket yakalama arasındaki zaman farkı bulunamadı")
    detection = detect_automatic_segments(
        pose.points_m, fps=fps, movements=list(load_poomsae_spec(SPEC)["movements"]), quality=quality)
    strikes = compare_strike_ends(system, reference, clock["frames"], fps)
    stops = compare_stops(
        detection, reference, reference_points, clock["frames"], fps,
        {camera["camera_id"]: Path(camera["video_path"]) for camera in session["cameras"]},
        run_dir / "csv" / "vitpose_keypoints_2d_raw_flat.csv")
    return {"session_id": session["session_id"], "run_id": run_dir.name, "fps": fps, "clock_offset": clock,
            "strike_ends": strikes, "stops": stops}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, action="append", required=True, help="MADS session YAML; repeat for more recordings")
    parser.add_argument("--run-id", required=True, help="run that was made with stride 1 for every session")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"çıktı zaten var: {args.output}")
    recordings = []
    for session in args.session:
        row = validate_run(session, args.output_root / session.stem / "runs" / args.run_id)
        row["summary"] = {"strike_ends": summarize_strikes(row["strike_ends"]), "stops": summarize_stops(row["stops"])}
        recordings.append(row)
        ends, stops = row["summary"]["strike_ends"], row["summary"]["stops"]
        print(f"{row['session_id']}: zaman farkı {row['clock_offset']['frames']:+.2f} kare | vuruş bitişi {ends['read']}/{ends['captured_strikes']}, "
              f"ortanca hata {ends.get('median_absolute_error_ms')} ms, p90 {ends.get('p90_absolute_error_ms')} ms | "
              f"durma: ikisi de net {stops['both_clear']}, aynı {stops['agree']}")
    strikes = [item for row in recordings for item in row["strike_ends"]]
    stops = [item for row in recordings for item in row["stops"]]
    report = {
        "schema_version": 1, "status": "motion_capture_timing_check", "recordings": recordings,
        "summary": {"strike_ends": summarize_strikes(strikes), "stops": summarize_stops(stops)},
        "scope": "MADS karate, 30 fps, 512x384, three RGB cameras; joint positions and angles are not validated here",
        "score_effect": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_session_json(report, args.output)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"rapor: {args.output.resolve()}")


if __name__ == "__main__":
    main()

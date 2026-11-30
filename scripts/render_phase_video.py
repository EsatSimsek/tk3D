"""Render both cameras with each movement's phases labelled (Turkish).

Example:
    .\\.venv312\\Scripts\\python.exe scripts\\render_phase_video.py `
        --timeline config\\scoring\\timelines\\poomsae1_zed2i_refined_calibration_20261113_draft.yaml `
        --poomsae config\\scoring\\poomsae\\taegeuk_1_jang_v0_draft.yaml `
        --camera zed_35151067=data\\poomsae_1_zed2i_20260731_trimmed\\videos\\zed_35151067.avi `
        --camera zed_37137479=data\\poomsae_1_zed2i_20260731_trimmed\\videos\\zed_37137479.avi `
        --run-id phase-video-YYYYMMDD-01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.poomsae_scoring.phase_video import render_phase_video, write_phase_manifest  # noqa: E402


def _resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the cameras with movement phases labelled.")
    parser.add_argument("--timeline", required=True)
    parser.add_argument("--poomsae", required=True, help="Poomsae spec with movement display names.")
    parser.add_argument("--camera", action="append", required=True, metavar="CAMERA_ID=VIDEO")
    parser.add_argument("--run-id", required=True, help="New, unique run id under outputs/<session_id>/runs/.")
    parser.add_argument("--reference-timeline", help="Optional second timeline drawn as a comparison strip.")
    args = parser.parse_args()

    timeline_path = _resolve(args.timeline)
    timeline = yaml.safe_load(timeline_path.read_text(encoding="utf-8"))
    spec = yaml.safe_load(_resolve(args.poomsae).read_text(encoding="utf-8"))
    names = {item["movement_id"]: item.get("display_name", "") for item in spec["movements"]}
    reference = (yaml.safe_load(_resolve(args.reference_timeline).read_text(encoding="utf-8"))
                 if args.reference_timeline else None)
    cameras = {}
    for value in args.camera:
        camera_id, separator, path = value.partition("=")
        if not separator or not camera_id or camera_id in cameras:
            raise SystemExit(f"invalid or repeated --camera: {value}")
        cameras[camera_id] = _resolve(path)
    run_root = ROOT / "outputs" / timeline["source_binding"]["session_id"] / "runs" / args.run_id
    if run_root.exists():
        raise SystemExit(f"run already exists, choose a new --run-id: {run_root}")
    report = render_phase_video(
        camera_videos=cameras,
        segments=timeline["segments"],
        movement_names=names,
        fps=float(timeline["fps"]),
        output_path=run_root / "videos" / "poomsae_phases.mp4",
        slow_output_path=run_root / "videos" / "poomsae_phases_slow4x.mp4",
        slowdown=4,
        source_label="Fazlar: " + ("otomatik tespit" if timeline["label_source"] == "automatic" else "elle etiket"),
        reference_segments=reference["segments"] if reference is not None else None,
    )
    if report["frame_count"] != int(timeline["frame_count"]):
        raise SystemExit("video frame count does not match the timeline")
    report["timeline"] = {"path": str(timeline_path), "timeline_id": timeline["timeline_id"], "status": timeline["status"],
                          "label_source": timeline["label_source"]}
    report["reference_timeline"] = None if reference is None else {"path": str(_resolve(args.reference_timeline)), "timeline_id": reference["timeline_id"]}
    manifest = write_phase_manifest(run_root / "videos" / "poomsae_phases_manifest.json", report)
    print(report["output_video"]["path"])
    print(report["slow_output_video"]["path"])
    print(manifest)


if __name__ == "__main__":
    main()

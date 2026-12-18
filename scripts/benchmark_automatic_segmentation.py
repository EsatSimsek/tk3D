"""Benchmark the stand-alone movement/phase segmentation on synthetic performances.

Every scenario performs the PoomsaeSpec movements with a kinematic athlete whose
event frames are known by construction, then compares the automatic boundaries
and phases with them. The data is synthetic: the report measures the detector's
logic under controlled difficulty, not its accuracy on recordings.

Example:
    .\\.venv312\\Scripts\\python.exe scripts\\benchmark_automatic_segmentation.py `
        --poomsae-spec config\\scoring\\poomsae\\taegeuk_1_jang_v0_draft.yaml `
        --output outputs\\benchmarks\\segmentation-YYYYMMDD-01.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.poomsae_scoring import load_poomsae_spec  # noqa: E402
from src.poomsae_scoring.segmentation_benchmark import run_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic benchmark of the automatic segmentation.")
    parser.add_argument("--poomsae-spec", required=True)
    parser.add_argument("--output", required=True, help="New JSON report path (never overwritten).")
    args = parser.parse_args()
    output = Path(args.output)
    output = output if output.is_absolute() else ROOT / output
    if output.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite: {output}")
    spec_path = Path(args.poomsae_spec)
    spec = load_poomsae_spec(spec_path if spec_path.is_absolute() else ROOT / spec_path)
    report = run_benchmark(spec["movements"])
    report["poomsae"] = {"poomsae_id": spec["poomsae_id"], "version": spec["version"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    for row in report["scenarios"]:
        events = row["events"]
        print(f"{row['scenario']:28s} {row['detected_movements']:2d}/{row['expected_movements']:2d} "
              f"identity={'ok' if row['identity_and_count_correct'] else 'WRONG'} "
              f"not_found={','.join(row['not_found_movement_ids']) or '-'} "
              f"execution_mae={events.get('execution', {}).get('mae_frames')} "
              f"fixation_mae={events.get('fixation', {}).get('mae_frames')} "
              f"start_mae={events.get('start', {}).get('mae_frames')}")
    print(output)


if __name__ == "__main__":
    main()

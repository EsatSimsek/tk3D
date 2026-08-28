from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.artifact_io import sha256_file
from src.poomsae_scoring import (
    build_presentation_diagnostics,
    load_movement_timeline,
    load_poomsae_spec,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build judge-uncalibrated Poomsae Presentation diagnostics. "
            "This command never produces an official Presentation score."
        )
    )
    parser.add_argument("--wholebody-diagnostics", required=True)
    parser.add_argument("--poomsae-spec", required=True)
    parser.add_argument("--timeline", required=True)
    parser.add_argument(
        "--output",
        "--output-json",
        dest="output",
        required=True,
        help="Output JSON path; --output-json is retained for compatibility.",
    )
    args = parser.parse_args()

    paths = {
        "wholebody_diagnostics": _resolve(args.wholebody_diagnostics),
        "poomsae_spec": _resolve(args.poomsae_spec),
        "movement_timeline": _resolve(args.timeline),
    }
    for label, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"Input file is missing ({label}): {path}")
    output = _resolve(args.output)
    if output.exists():
        raise SystemExit(f"Output already exists; refusing to overwrite: {output}")

    diagnostics = _read_json(paths["wholebody_diagnostics"])
    spec = load_poomsae_spec(paths["poomsae_spec"])
    timeline = load_movement_timeline(paths["movement_timeline"], spec)
    report = build_presentation_diagnostics(diagnostics, spec, timeline)
    if report.get("total_score") is not None or report.get("safety_contract", {}).get(
        "score_claim_allowed"
    ):
        raise SystemExit("Presentation report violated its no-score contract; refusing to write it.")
    report["bindings"] = {
        label: {"path": str(path), "sha256": sha256_file(path)}
        for label, path in paths.items()
    }
    _write_json(output, report)
    print(output)


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"JSON root must be an object: {path}")
    return payload


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


if __name__ == "__main__":
    main()

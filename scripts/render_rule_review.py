"""Render one review picture per movement from a technique-rule report.

Example:
    .\\.venv312\\Scripts\\python.exe scripts\\render_rule_review.py `
        --report <run>\\json\\technique_rules_report.json `
        --camera zed_35151067=<video> --camera zed_37137479=<video> `
        --keypoints-2d <csv> --output-dir <run>\\review\\rules
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.poomsae_scoring.rule_review import render_rule_pictures  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Technique-rule review pictures (no points).")
    parser.add_argument("--report", required=True)
    parser.add_argument("--camera", action="append", required=True, help="camera_id=video path; repeatable")
    parser.add_argument("--keypoints-2d", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    cameras = []
    for item in args.camera:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--camera must be camera_id=path: {item}")
        cameras.append((name, _resolve(path)))
    report = json.loads(_resolve(args.report).read_text(encoding="utf-8"))
    for path in render_rule_pictures(report, cameras, _resolve(args.keypoints_2d), _resolve(args.output_dir)):
        print(path)


def _resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from src.artifact_io import sha256_file  # noqa: E402

from src.poomsae_scoring import build_review_html, load_movement_timeline, load_poomsae_spec  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a synchronized two-camera Poomsae review page.")
    parser.add_argument("--poomsae-spec", required=True)
    parser.add_argument("--timeline", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--readiness", required=True)
    parser.add_argument("--wholebody-diagnostics")
    parser.add_argument("--technical-accuracy-diagnostics")
    parser.add_argument("--accuracy-decisions")
    parser.add_argument("--decision-evidence-events")
    parser.add_argument("--technique-rules", help="Technique rule report; the page then has no other rule layer.")
    parser.add_argument("--technique-rule-pictures", help="Folder with one picture per movement (M01.png ...).")
    parser.add_argument("--categorical-diagnostics")
    parser.add_argument("--technical-conformance")
    parser.add_argument("--presentation-diagnostics")
    parser.add_argument("--automatic-segmentation")
    parser.add_argument("--fixation-quality-url")
    parser.add_argument("--independent-fixation-url")
    parser.add_argument("--end-moment-url")
    parser.add_argument("--image-hold", help="image_hold.json of the same run")
    parser.add_argument("--run-history-url")
    parser.add_argument("--analysis-run-id", help="Analysis run identity (distinct from the source pose run).")
    parser.add_argument("--video-a", required=True)
    parser.add_argument("--video-a-label", default="Kamera A")
    parser.add_argument("--video-b", required=True)
    parser.add_argument("--video-b-label", default="Kamera B")
    parser.add_argument(
        "--video-extra",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Add another synchronized camera; may be repeated.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    inputs = {
        "poomsae_spec": _resolve(args.poomsae_spec),
        "movement_timeline": _resolve(args.timeline),
        "evidence_report": _resolve(args.evidence),
        "readiness_report": _resolve(args.readiness),
        "video_a": _resolve(args.video_a),
        "video_b": _resolve(args.video_b),
    }
    if args.wholebody_diagnostics:
        inputs["wholebody_diagnostics_report"] = _resolve(args.wholebody_diagnostics)
    if args.technical_accuracy_diagnostics:
        inputs["technical_accuracy_diagnostics_report"] = _resolve(
            args.technical_accuracy_diagnostics
        )
    if args.accuracy_decisions:
        inputs["accuracy_decisions"] = _resolve(args.accuracy_decisions)
    if args.decision_evidence_events:
        inputs["decision_evidence_events"] = _resolve(args.decision_evidence_events)
    if args.technique_rules:
        inputs["technique_rules"] = _resolve(args.technique_rules)
    if args.categorical_diagnostics:
        inputs["categorical_diagnostics"] = _resolve(args.categorical_diagnostics)
    if args.technical_conformance:
        inputs["technical_conformance"] = _resolve(args.technical_conformance)
    if args.presentation_diagnostics:
        inputs["presentation_diagnostics"] = _resolve(args.presentation_diagnostics)
    if args.image_hold:
        inputs["image_hold"] = _resolve(args.image_hold)
    if args.automatic_segmentation:
        inputs["automatic_segmentation"] = _resolve(args.automatic_segmentation)
    extra_videos: list[tuple[str, Path]] = []
    for index, value in enumerate(args.video_extra, start=1):
        label, path = _parse_extra_video(value)
        extra_videos.append((label, path))
        inputs[f"video_extra_{index:02d}"] = path
    for label, path in inputs.items():
        if not path.is_file():
            raise SystemExit(f"Input file is missing ({label}): {path}")
    output = _resolve(args.output)
    manifest = _resolve(args.manifest)
    for target in (output, manifest):
        if target.exists():
            raise SystemExit(f"Output already exists; refusing to overwrite: {target}")

    spec = load_poomsae_spec(inputs["poomsae_spec"])
    timeline = load_movement_timeline(inputs["movement_timeline"], spec)
    evidence = _read_json(inputs["evidence_report"])
    readiness = _read_json(inputs["readiness_report"])
    wholebody_diagnostics = (
        _read_json(inputs["wholebody_diagnostics_report"])
        if "wholebody_diagnostics_report" in inputs
        else None
    )
    technical_accuracy_diagnostics = (
        _read_json(inputs["technical_accuracy_diagnostics_report"])
        if "technical_accuracy_diagnostics_report" in inputs
        else None
    )
    accuracy_decisions = (
        _read_json(inputs["accuracy_decisions"]) if "accuracy_decisions" in inputs else None
    )
    decision_evidence_events = (
        _read_json(inputs["decision_evidence_events"])
        if "decision_evidence_events" in inputs
        else None
    )
    categorical_diagnostics = (
        _read_json(inputs["categorical_diagnostics"])
        if "categorical_diagnostics" in inputs
        else None
    )
    technical_conformance = (
        _read_json(inputs["technical_conformance"])
        if "technical_conformance" in inputs
        else None
    )
    presentation_diagnostics = (
        _read_json(inputs["presentation_diagnostics"])
        if "presentation_diagnostics" in inputs
        else None
    )
    automatic_segmentation = (
        _read_json(inputs["automatic_segmentation"])
        if "automatic_segmentation" in inputs
        else None
    )
    technique_rules = _read_json(inputs["technique_rules"]) if "technique_rules" in inputs else None
    picture_urls: dict[str, str] = {}
    if args.technique_rule_pictures:
        for picture in sorted(_resolve(args.technique_rule_pictures).glob("*.png")):
            picture_urls[picture.stem] = _relative_url(picture, output.parent)
            inputs[f"technique_rule_picture_{picture.stem}"] = picture
    videos = {
        args.video_a_label: _relative_url(inputs["video_a"], output.parent),
        args.video_b_label: _relative_url(inputs["video_b"], output.parent),
    }
    if len(videos) != 2:
        raise SystemExit("Video labels must be unique.")
    for label, path in extra_videos:
        if label in videos:
            raise SystemExit(f"Video label is repeated: {label}")
        videos[label] = _relative_url(path, output.parent)
    input_records = {label: {"path": str(path), "sha256": _sha256(path)} for label, path in inputs.items()}
    rendered = build_review_html(
        spec,
        timeline,
        evidence,
        readiness,
        videos,
        wholebody_diagnostics,
        accuracy_decisions,
        decision_evidence_events,
        categorical_diagnostics,
        presentation_diagnostics,
        technical_conformance,
        args.run_history_url,
        automatic_segmentation,
        technical_accuracy_diagnostics_report=technical_accuracy_diagnostics,
        analysis_run_id=args.analysis_run_id or str(output),
        review_input_hashes={label: record["sha256"] for label, record in input_records.items()},
        fixation_quality_urls={"Bitiş anlarını işaretle": args.end_moment_url, "Kanıt kaybı ve değerlendirme": args.fixation_quality_url,
                               "Bağımsız işaretleme": args.independent_fixation_url},
        technique_rules_report=technique_rules,
        technique_rule_picture_urls=picture_urls,
        image_hold_report=_read_json(inputs["image_hold"]) if "image_hold" in inputs else None,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        stream.write(rendered)
    manifest_payload = {
        "schema_version": 1,
        "artifact_type": "poomsae_synchronized_review",
        "output": {"path": str(output), "sha256": _sha256(output)},
        "inputs": input_records,
        "scoring_status": evidence.get("scoring_status"),
        "accuracy_score": evidence.get("accuracy_score"),
        "wholebody_review_candidate_count": (
            None
            if wholebody_diagnostics is None
            else wholebody_diagnostics.get("summary", {}).get("review_candidate_count")
        ),
        "technical_accuracy_temporary_candidate_count": (
            None
            if technical_accuracy_diagnostics is None
            else technical_accuracy_diagnostics.get("summary", {}).get(
                "temporary_candidate_count"
            )
        ),
        "technique_rule_candidate_group_count": (
            None if technique_rules is None else technique_rules["summary"]["candidate_group_count"]
        ),
        "technique_rule_deviation_group_count": (
            None if technique_rules is None else technique_rules["summary"]["deviation_group_count"]
        ),
        "source_bound_decision_count": (
            None
            if decision_evidence_events is None or technique_rules is not None
            else decision_evidence_events.get("summary", {}).get("event_count")
        ),
        "categorical_mismatch_candidate_count": (
            None
            if categorical_diagnostics is None
            else categorical_diagnostics.get("summary", {}).get("mismatch_candidate_count")
        ),
        "technical_conformance_review_required_count": (
            None
            if technical_conformance is None
            else technical_conformance.get("summary", {}).get("review_required_count")
        ),
        "presentation_total_score": (
            None if presentation_diagnostics is None else presentation_diagnostics.get("total_score")
        ),
        "automatic_segmentation_phase_anchor_mae_frames": (
            None
            if automatic_segmentation is None
            else automatic_segmentation.get("summary", {}).get("phase_anchor_mae_frames")
        ),
        "run_history_url": args.run_history_url,
    }
    with manifest.open("x", encoding="utf-8", newline="") as stream:
        json.dump(manifest_payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(output)
    print(manifest)


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"JSON root must be an object: {path}")
    return payload


def _relative_url(path: Path, parent: Path) -> str:
    return Path(os.path.relpath(path, parent)).as_posix()


def _parse_extra_video(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not label.strip() or not raw_path.strip():
        raise SystemExit("--video-extra must use LABEL=PATH format.")
    return label.strip(), _resolve(raw_path.strip())


def _resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


_sha256 = sha256_file


if __name__ == "__main__":
    main()

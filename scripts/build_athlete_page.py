"""Write the plain result page for the athlete from a finished run.

The page holds pictures of the athlete: it stays below outputs/ and goes neither to git nor to
the internet. UZMANA GÖSTERİLMEZ: not before the expert's independent review is finished.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.poomsae_scoring import load_movement_timeline, load_poomsae_spec  # noqa: E402
from src.poomsae_scoring.athlete_page import build_athlete_page, load_athlete_text  # noqa: E402
from src.poomsae_scoring.contracts import load_yaml_mapping  # noqa: E402
from src.poomsae_scoring.technique_rules import load_technique_rules  # noqa: E402

RULES = ROOT / "config" / "scoring" / "technique_rules"


def _resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sporcu için sade sonuç sayfası. Uzman değerlendirmesi bitmeden uzmana gösterilmez.")
    parser.add_argument("--run", required=True, help="tamamlanmış koşunun klasörü")
    parser.add_argument("--output", help="varsayılan: koşunun review/sporcu_sonuc.html dosyası")
    parser.add_argument("--picture-camera", help="resimler bu kameradan alınsın (yazılmazsa olayı en iyi gören kamera seçilir)")
    args = parser.parse_args()

    run = _resolve(args.run)
    output = _resolve(args.output) if args.output else run / "review" / "sporcu_sonuc.html"
    if output.exists():
        raise SystemExit(f"Dosya zaten var, üzerine yazılmadı: {output}")
    config = run / "config"
    # The run's own copies: the page speaks about the rules this run was made with.
    spec = load_poomsae_spec(config / "poomsae_spec.yaml")
    timeline = load_movement_timeline(config / "movement_timeline.yaml", spec)
    catalogue = load_technique_rules(config / "technique_rule_catalogue.yaml")
    text = load_athlete_text(
        RULES / "taegeuk_1_athlete_text.yaml", catalogue, load_yaml_mapping(RULES / "taegeuk_1_referee_text.yaml", label="referee text"))
    stances = run / "json" / "corrected_stances.json"  # a run made before the examples existed has none
    profile = load_yaml_mapping(config / "workflow_profile.yaml", label="workflow profile")
    page = build_athlete_page(
        json.loads((run / "json" / "technique_rules_report.json").read_text(encoding="utf-8")), timeline, spec, text,
        cameras=[(video["camera_id"], _resolve(video["path"])) for video in profile["videos"]],
        keypoints_2d=_resolve(timeline["source_binding"]["pose_file"]).parent.parent / "csv" / "vitpose_keypoints_2d_flat.csv",
        picture_camera=args.picture_camera,
        corrected_stances=json.loads(stances.read_text(encoding="utf-8")) if stances.is_file() else None,
        corrected_stance_pictures=run / "review" / "corrected_stances",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

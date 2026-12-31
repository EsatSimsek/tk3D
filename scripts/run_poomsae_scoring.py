from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from src.poomsae_scoring import application as _application

WorkflowError = _application.WorkflowError
run_workflow = _application.run_workflow
run_poomsae_analysis = _application.run_poomsae_analysis
_display = _application._display
_read_json = _application._read_json

__all__ = ["WorkflowError", "main", "run_workflow"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Poomsae analysis and list review candidates from the technique-rule catalogue (no score). "
            "By default it analyzes the profile's verified 3D pose; --process-video first "
            "re-runs ViTPose/RGBD on the exact bound session. This is not official scoring."
        )
    )
    parser.add_argument(
        "--profile",
        default="poomsae1_trimmed",
        help="Profile id under config/scoring/profiles or an explicit YAML path (default: poomsae1_trimmed).",
    )
    parser.add_argument(
        "--process-video",
        action="store_true",
        help="Run full stride-1 ViTPose/RGBD processing before the source-bound analysis.",
    )
    parser.add_argument("--run-id", help="Optional unique output run id.")
    parser.add_argument(
        "--calibration",
        help="With --process-video: explicit calibration JSON for the 3D stage (default: the session calibration).",
    )
    parser.add_argument(
        "--profile-performance",
        action="store_true",
        help="Write a separate performance_report.json without changing scoring artifacts.",
    )
    args = parser.parse_args()
    try:
        result = run_poomsae_analysis(
            profile_value=args.profile,
            process_video=args.process_video,
            requested_run_id=args.run_id,
            profile_performance=args.profile_performance,
            calibration=args.calibration,
        )
    except (WorkflowError, OSError, ValueError, yaml.YAMLError, json.JSONDecodeError) as exc:
        parser.exit(1, f"TK3D Poomsae analysis workflow failed: {exc}\n")
    _print_summary(result.summary, result.summary_path)
    return 0


def _print_summary(summary: dict[str, Any], summary_path: Path) -> None:
    results = summary["results"]
    coverage = summary["coverage"]
    print("\n=== TK3D POOMSAE ANALİZ SONUCU ===")
    print(f"Durum: {summary['status']}")
    print(
        f"Kayıtta bulunan hareketler: {coverage['selected_scope_label']} "
        f"({coverage['observed_movement_count']} hareket)"
    )
    print(
        "Tam Poomsae kapsam bilgisi: "
        f"{coverage['observed_movement_count']}/{coverage['expected_movement_count']} "
        "(bu çalışma aşamasında hedef değil)"
    )
    catalogue = results["technique_rule_catalogue"]
    print(
        f"Kural kataloğu {catalogue['version']}: {results['technique_rule_count']} kural, "
        f"{results['technique_rule_deciding_count']} tanesi hata adayı gösterebilir"
    )
    print("Hata adayı olayı (uzman incelemesi, puan yok): "
          f"{results['technique_rule_candidate_group_count'] + results['form_candidate_count']}")
    for item in results["form_findings"]:
        moment = f"{item['start_time_sec']:.1f}–{item['end_time_sec']:.1f} sn".replace(".", ",")
        print(f"  {'hata adayı' if item['state'] == 'candidate' else 'gözle bakın'}: {item['title']} ({moment})")
    print(f"Sapma olayı (hata sayılmadı, puan yok): {results['technique_rule_deviation_group_count']}")
    print(
        f"Sınırda: {results['technique_rule_boundary_count']} · "
        f"uygun: {results['technique_rule_conforms_count']} · "
        f"yalnız ölçüm: {results['technique_rule_measured_only_count']} · "
        f"ölçülemedi: {results['technique_rule_not_measurable_count']}"
    )
    print("Puan veya kesinti üretilmez.")
    phase_mae = results["automatic_segmentation_phase_anchor_mae_frames"]
    comparison = "" if phase_mae is None else f" · taslakla faz farkı {phase_mae} kare (doğruluk kanıtı değil)"
    print(
        "Otomatik hareket/faz önerisi: "
        f"{results['automatic_segmentation_selected_count']}/"
        f"{results['automatic_segmentation_expected_count']}{comparison}"
    )
    if coverage.get("recording_start") == "recording_starts_later":
        print(f"Kayıt formun ortasından başlıyor: ilk hareket {coverage['observed_movement_ids'][0]}. "
              "Hazır duruşu ve yön kuralları ölçülmez.")
    elif coverage.get("recording_start") == "unclear":
        print("Kaydın hangi hareketle başladığı belirsiz; hareket adlarını videoda kontrol edin.")
    if coverage.get("not_found_movement_ids"):
        print(
            "Kayıtta bulunamayan hareket (yapılmamış olabilir, videoda kontrol edin; puan yok): "
            + ", ".join(coverage["not_found_movement_ids"])
        )
    if coverage.get("end_moment_not_seen_ids"):
        print(
            "Bitiş anı görülemeyen hareket (noktalar kayıp; kuralları ölçülmez): "
            + ", ".join(coverage["end_moment_not_seen_ids"])
        )
    if coverage.get("end_moment_not_clear_ids"):
        print(
            "Bittiği an belli olmayan hareket (eller görünüyor ama durmuyor; kuralları ölçülmez): "
            + ", ".join(coverage["end_moment_not_clear_ids"])
        )
    if coverage.get("end_moment_uncertain_ids"):
        print(
            "Bitiş anı belirsiz hareket (eller tam durmadan yavaşlıyor; bitiş karesini videoda kontrol edin): "
            + ", ".join(coverage["end_moment_uncertain_ids"])
        )
    if coverage.get("unclear_movement_ids"):
        print(
            "Yapılıp yapılmadığından emin olunamayan hareket (videoda kontrol edin): "
            + ", ".join(coverage["unclear_movement_ids"])
        )
    if coverage.get("unclear_boundary_ids"):
        print(
            "Yeri şüpheli hareket (komşu hareketle karışmış olabilir, videoda kontrol edin): "
            + ", ".join(coverage["unclear_boundary_ids"])
        )
    print(
        "WholeBody ölçüm kapsamı: "
        f"{results['wholebody_measurable_metric_count']}/{results['wholebody_thresholded_metric_count']}"
    )
    print(
        "Sabitleme incelemesi (tüm hareket adayları): "
        f"{results.get('automatic_fixation_observed_count', 0)} gözlenen kararlı aralık · "
        f"{results.get('automatic_fixation_unresolved_count', 0)} çözümlenmemiş aday. "
        "Elle etiketler dedektörün doğrusu kabul edilmez."
    )
    holds = results.get("image_hold_by_movement")
    if holds:
        groups = {label: [movement for movement, status in holds.items() if status == key]
                  for key, label in (("held", "durdu"), ("not_held", "durmadı"))}
        groups["emin değil"] = [movement for movement, status in holds.items() if status not in {"held", "not_held"}]
        print("Bitişten sonra durma (videodan, puan yok): "
              + " · ".join(f"{label}: {', '.join(found)}" for label, found in groups.items() if found))
    print(
        "Presentation ölçülebilir proxy: "
        f"{results['presentation_measurable_proxy_count']}/"
        f"{results['presentation_requested_proxy_count']} (puan iddiası kapalı)"
    )
    print(f"Rule scoring ready: {str(results['rule_scoring_ready']).lower()}")
    print(f"Çıktı klasörü: {summary['run']['root']}")
    print(f"Ana özet: {summary_path}")
    print(f"İnceleme ekranı: {summary['outputs']['review_html']}")
    print(f"Koşu geçmişi: {summary['outputs']['run_history_html']}")
    if summary["athlete_page"]["status"] == "written":
        print(f"Sporcu için sade sayfa (uzmana gösterilmez): {summary['outputs']['athlete_page']}")
    else:
        print(f"Sporcu sayfası ÜRETİLEMEDİ (analiz sonucu geçerli): {summary['athlete_page']['reason']}")


if __name__ == "__main__":
    raise SystemExit(main())

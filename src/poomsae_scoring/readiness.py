from __future__ import annotations

from pathlib import Path
from typing import Any

from src.artifact_io import sha256_file
from src.poomsae_scoring.timeline_review import timeline_review_status

from src.poomsae_scoring.contracts import (
    validate_movement_timeline,
    validate_poomsae_spec,
    validate_rule_pack,
)


# Why ``timeline_review_status`` does not count the timeline as reviewed; the code itself stays in ``timeline_review``.
_REVIEW_REASONS = {
    "invalid_timeline": "çizelge okunamadı",
    "missing_review_record": "inceleme kaydı yok",
    "missing_timeline_segments": "çizelgede hareket yok",
    "invalid_review_record": "inceleme kaydı geçersiz",
    "review_timeline_digest_mismatch": "çizelge, incelendikten sonra değişmiş",
    "missing_source_pose_digest": "3B dosyanın özeti yazılmamış",
    "timeline_label_source_not_reviewed": "etiketlerin kaynağı incelenmiş sayılmıyor",
    "timeline_segment_not_confirmed": "onaylanmamış hareket var",
    "missing_phase_anchors": "faz anı eksik",
    "movement_not_in_review_scope": "bütün hareketler incelenmemiş",
    "movement_boundaries_not_reviewed": "hareket sınırları incelenmemiş",
}


def assess_accuracy_readiness(
    rule_pack: dict[str, Any],
    poomsae_spec: dict[str, Any],
    movement_timeline: dict[str, Any],
    *,
    workspace_root: str | Path,
    wholebody_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Explain whether an immutable pose artifact may enter Accuracy scoring."""
    pack = validate_rule_pack(rule_pack)
    spec = validate_poomsae_spec(poomsae_spec)
    timeline = validate_movement_timeline(movement_timeline, spec)
    root = Path(workspace_root).resolve()
    blockers: list[dict[str, str]] = []

    def block(code: str, message: str) -> None:
        blockers.append({"code": code, "message": message})

    if pack["status"] != "active":
        block("rule_pack_not_active", "Kural paketi etkin değil.")
    if spec["rule_pack_id"] != pack["rule_pack_id"]:
        block("rule_pack_mismatch", "Poomsae tanımı başka bir kural paketine bağlı.")
    if spec["status"] != "active":
        block("poomsae_spec_not_active", "Poomsae tanımı taslak; onaylanmadan kesinti uygulanamaz.")
    if spec["sequence_status"] != "active":
        block("movement_sequence_not_active", "Kaynaktan yazılan hareket sırası henüz onaylı değil.")
    if spec["blocked_reasons"]:
        block("poomsae_spec_has_source_gaps", "Poomsae tanımında çözülmemiş kaynak ya da tolerans boşluğu var.")
    if timeline["status"] != "complete":
        block("movement_timeline_not_complete", "Hareket çizelgesi tamamlanmış sayılmıyor.")
    if timeline["coverage"]["recording_scope"] == "partial_sequence":
        block(
            "partial_source_recording",
            "Kayıt poomsae'nin yalnız bir bölümünü içeriyor.",
        )
    elif len(timeline["segments"]) != len(spec["movements"]):
        block("movement_count_mismatch", "Hareket çizelgesinde poomsae'nin bütün hareketleri yok.")
    if any(segment["label_status"] != "confirmed" for segment in timeline["segments"]):
        block("unconfirmed_timeline_labels", "Hareketlerin yeri insan tarafından onaylanmadı.")
    review = timeline_review_status(timeline)
    if review["status"] != "verified":
        block("timeline_human_review_unverified", "Hareket çizelgesi videoda bir insan tarafından denetlenip onaylanmadı: " + _REVIEW_REASONS.get(review["reason"], review["reason"]) + ".")
    if any(not segment["anchors"] for segment in timeline["segments"]):
        block("missing_phase_anchors", "Her harekette en az bir faz anı olmalı.")

    pose_binding = _verify_pose_binding(timeline["source_binding"], root)
    if pose_binding["status"] != "verified":
        block(pose_binding["status"], pose_binding["message"])

    diagnostic_binding = _verify_wholebody_diagnostics(
        wholebody_diagnostics,
        timeline,
        expected_pose_sha256=timeline["source_binding"]["pose_file_sha256"],
    )
    if diagnostic_binding["status"] != "verified":
        block(diagnostic_binding["status"], diagnostic_binding["message"])

    ready = not blockers
    return {
        "schema_version": 1,
        "status": "ready" if ready else "blocked",
        "rule_scoring_ready": ready,
        "judge_calibrated_ready": False,
        "official_scoring_ready": False,
        "timeline_review": review,
        "readiness_scope": "source_bound_rule_scoring_with_wholebody_evidence",
        "component_states": {
            "rule_pack": "ready" if pack["status"] == "active" else "blocked",
            "poomsae_spec": "ready" if spec["status"] == "active" else "blocked",
            "movement_timeline": "ready" if timeline["status"] == "complete" and review["status"] == "verified" else "blocked",
            "pose_binding": pose_binding["status"],
            "wholebody_diagnostics": diagnostic_binding["status"],
        },
        "rule_pack": {"rule_pack_id": pack["rule_pack_id"], "version": pack["version"]},
        "poomsae_spec": {
            "poomsae_id": spec["poomsae_id"],
            "version": spec["version"],
            "status": spec["status"],
            "sequence_status": spec["sequence_status"],
        },
        "movement_timeline": {
            "timeline_id": timeline["timeline_id"],
            "status": timeline["status"],
            "movement_count": len(timeline["segments"]),
            "expected_movement_count": len(spec["movements"]),
            "recording_scope": timeline["coverage"]["recording_scope"],
            "missing_movement_ids": list(timeline["coverage"]["missing_movement_ids"]),
            "source_end_reason": timeline["coverage"]["source_end_reason"],
        },
        "pose_binding": pose_binding,
        "wholebody_diagnostic_binding": diagnostic_binding,
        "blockers": blockers,
        "interpretation": (
            "Hazır, yalnız kaynak, biçim, sıra ve 3B dosya denetimlerinin geçtiği anlamına gelir. "
            "Hakemle ayarlanmış ya da resmî puanlama anlamına gelmez."
        ),
    }


def _verify_wholebody_diagnostics(
    report: dict[str, Any] | None,
    timeline: dict[str, Any],
    *,
    expected_pose_sha256: str | None,
) -> dict[str, Any]:
    if report is None:
        return {
            "status": "wholebody_diagnostics_not_provided",
            "message": "Vücut ölçümleri raporu verilmedi.",
        }
    if not isinstance(report, dict):
        return {"status": "wholebody_diagnostics_invalid", "message": "Vücut ölçümleri raporu okunamadı."}
    if report.get("movement_timeline_id") != timeline["timeline_id"]:
        return {
            "status": "wholebody_timeline_mismatch",
            "message": "Vücut ölçümleri başka bir hareket çizelgesine ait.",
        }
    contract = report.get("keypoint_contract", {})
    if contract.get("keypoint_count") != 133 or set(contract.get("groups_used", [])) != {
        "body17",
        "feet",
        "face",
        "left_hand",
        "right_hand",
    }:
        return {
            "status": "wholebody_contract_mismatch",
            "message": "Vücut ölçümlerinde gereken 133 noktanın kullanıldığı görülmüyor.",
        }
    report_pose_sha256 = report.get("bindings", {}).get("pose", {}).get("sha256")
    if expected_pose_sha256 is None or report_pose_sha256 != expected_pose_sha256:
        return {
            "status": "wholebody_pose_binding_mismatch",
            "message": "Vücut ölçümleri, çizelgenin kullandığı 3B dosyaya ait değil.",
        }
    if report.get("numeric_score_enabled") is not False or report.get("accuracy_score") is not None:
        return {
            "status": "wholebody_fail_closed_contract_broken",
            "message": "Vücut ölçümleri raporunda beklenmeyen bir puan var.",
        }
    coverage = report.get("coverage", {})
    if coverage.get("coverage_gate_passed") is not True:
        return {
            "status": "wholebody_metric_coverage_below_minimum",
            "message": "Vücut ölçümlerinin yeterli bölümü yapılamadı; kalite sınırının altında.",
            "measurement_coverage_ratio": coverage.get("measurement_coverage_ratio"),
            "minimum_required_ratio": coverage.get("minimum_required_ratio"),
        }
    return {
        "status": "verified",
        "message": "Vücut ölçümleri çizelgeyle, 3B dosyayla ve kalite sınırıyla uyumlu.",
        "measurement_coverage_ratio": coverage.get("measurement_coverage_ratio"),
        "minimum_required_ratio": coverage.get("minimum_required_ratio"),
    }


def _verify_pose_binding(source_binding: dict[str, Any], root: Path) -> dict[str, Any]:
    relative_or_absolute = Path(source_binding["pose_file"])
    pose_path = relative_or_absolute if relative_or_absolute.is_absolute() else root / relative_or_absolute
    pose_path = pose_path.resolve()
    try:
        pose_path.relative_to(root)
    except ValueError:
        return {
            "status": "pose_file_outside_workspace",
            "message": "Bağlı 3B dosya proje klasörünün dışında.",
            "pose_file": str(pose_path),
            "expected_sha256": source_binding["pose_file_sha256"],
            "actual_sha256": None,
        }
    if not pose_path.is_file():
        return {
            "status": "pose_file_missing",
            "message": "Bağlı 3B dosya bulunamadı.",
            "pose_file": str(pose_path),
            "expected_sha256": source_binding["pose_file_sha256"],
            "actual_sha256": None,
        }
    expected_sha256 = source_binding["pose_file_sha256"]
    actual_sha256 = sha256_file(pose_path)
    if expected_sha256 is None or actual_sha256 != expected_sha256.lower():
        return {
            "status": "pose_sha256_mismatch",
            "message": "Bağlı 3B dosya, çizelgenin yazıldığı dosya değil (özet uyuşmuyor).",
            "pose_file": str(pose_path),
            "expected_sha256": expected_sha256,
            "actual_sha256": actual_sha256,
        }
    return {
        "status": "verified",
        "message": "Bağlı 3B dosya yerinde ve özeti uyuşuyor.",
        "pose_file": str(pose_path),
        "expected_sha256": expected_sha256,
        "actual_sha256": actual_sha256,
    }

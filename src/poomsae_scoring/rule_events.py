"""Readable results of the technique rules: labels, values and video/review events.

Kept free of image code so the review page and the command line can use it.
"""

from __future__ import annotations

from typing import Any

from src.poomsae_scoring.timeline_review import timeline_review_status

RULE_EVENT_KIND = "technique_rule_candidate"
STATE_LABELS = {
    "candidate": "HATA ADAYI",
    "boundary": "SINIRDA",
    "conforms": "UYGUN",
    "measured_only": "YALNIZ ÖLÇÜM",
    "unit_unverified": "AYAK BOYU GEREKLİ",
    "not_measurable": "ÖLÇÜLEMEDİ",
    "not_observable": "ÖLÇÜLMEZ",
    "not_in_recording": "KAYITTA YOK",
}
REASON_LABELS = {
    "advisory_source": "öneri kaynağı; hata kararı veremez",
    "athlete_foot_length_not_measured": "sporcunun ayak boyu cetvelle ölçülmedi",
    "covered_by_other_rules": "başka kurallar ölçüyor",
    "expected_lead_foot_is_not_in_front": "beklenen ayak önde değil",
    "indirect_measurement_only": "yalnız dolaylı ölçülebiliyor",
    "informational_only": "bilgi amaçlı",
    "insufficient_valid_landmarks_or_anchors": "nokta veya faz kanıtı yetersiz",
    "movement_not_in_recording": "kayıtta yok",
    "needs_audio": "ses gerekir",
    "needs_court_boundary": "alan sınırı gerekir",
    "needs_human_review": "insan incelemesi gerekir",
    "not_visible_in_skeleton": "iskelette görünmüyor",
    "open_expert_decision": "uzman kararı bekliyor",
    "recording_is_not_a_complete_performance": "kayıt poomsaenin tamamı değil",
    "skeleton_has_no_surface_or_edge_points": "iskelette yüzey noktası yok",
    "source_has_no_tolerance": "kaynakta tolerans yok",
}
_UNITS = {"deg": "°", "cm": " cm", "percent": "%", "sec": " sn", "cm_per_sec": " cm/sn", "foot_length": " ayak"}


def format_value(value: float | None, uncertainty: float | None, unit: str | None) -> str:
    if value is None:
        return "—"
    number = f"{value:.1f} ± {uncertainty:.1f}" if uncertainty is not None else f"{value:.1f}"
    return (number + _UNITS.get(unit or "", f" {unit}")).replace(".", ",").replace("-", "−")


def reason_label(reason: str | None) -> str:
    return "" if reason is None else REASON_LABELS.get(reason, reason.replace("_", " "))


def build_rule_events(report: dict[str, Any], timeline: dict[str, Any]) -> dict[str, Any]:
    """Video and review events: one per candidate group, so one mistake appears once.

    The group's clearest result (furthest outside its limit, in units of its own
    measurement allowance) is shown; the others are named with it. Nothing carries
    points. A group without a measured frame range has no window and is not drawn.
    """
    if report["movement_timeline_id"] != timeline["timeline_id"]:
        raise ValueError("technique rule report belongs to another movement timeline")
    fps = float(timeline["fps"])
    sections = {section["movement_id"]: section for section in report["sections"]}
    review = timeline_review_status(timeline)
    events = []
    for group in report["candidate_groups"]:
        section = sections[group["movement_id"]]
        members = [item for item in section["results"] if item["rule_id"] in group["rule_ids"]]
        main = max(members, key=_excess)
        others = [item for item in members if item is not main]
        evidence = [item["evidence"] for item in members if item["evidence"]]
        window = None
        if evidence:
            start = min(item["start_frame"] for item in evidence)
            end = max(item["end_frame"] for item in evidence)
            fixation = section.get("fixation_frame")
            anchor = min(max((start + end) // 2 if fixation is None else int(fixation), start), end)
            window = {
                "start_frame": start, "anchor_frame": anchor, "end_frame": end,
                "start_time_sec": start / fps, "anchor_time_sec": anchor / fps, "end_time_sec": end / fps,
                "scope": "rule_measurement_window",
            }
        low, high = main["interval"]
        related = "; ".join(
            f"{item['rule_id']} ({item['measure_label']}: {format_value(item['value'], item['uncertainty'], item['unit'])})"
            for item in others
        )
        events.append({
            "event_id": f"RULE-{group['movement_id']}-{group['error_group']}",
            "event_kind": RULE_EVENT_KIND,
            "movement_id": group["movement_id"],
            "movement_name": section["movement_label"],
            "metric_id": main["measure"],
            "rule_id": main["rule_id"],
            "rule_ids": list(group["rule_ids"]),
            "description": main["correct"],
            "decision_status": "diagnostic_review_candidate",
            "display_status": "review_candidate",
            "display_label": "Hata adayı · puan yok",
            "display_color": "red",
            "application_status": "review_only",
            "deduction_points": None,
            "measurement": {
                "value": main["value"], "unit": main["unit"], "uncertainty": main["uncertainty"],
                "interval": main["interval"], "rule_operator": main["operator"], "rule_limits": main["limits"],
            },
            "user_explanation": {
                "title": f"{main['rule_id']} · {main['measure_label']}",
                "expected": f"Kaynağın istediği: {main['target']}",
                "measured": format_value(main["value"], main["uncertainty"], main["unit"]),
                "interval": (
                    f"Ölçüm aralığı: {format_value(low, None, main['unit'])} ile "
                    f"{format_value(high, None, main['unit'])} arası. Pay mühendislik tahminidir."
                ),
                "comparison": f"Aynı olaya bağlı: {related}" if related else main["error"],
                "result": "Uzman incelemesi gerekir. Puan kesilmez.",
                "correction": main["correct"],
                "source_note": f"Kaynak: {main['source']} · {main['basis_label']}",
            },
            "evidence_window": window,
            "visual_geometry": {
                "kind": "highlight_joints",
                "joint_indices": sorted({index for item in evidence for index in item["landmarks"]}),
                "label": f"{group['movement_id']} {main['rule_id']}",
            },
            "source": {"source_id": main["source"]},
            "reason": None,
            "review": {"status": "pending", "allowed_values": ["confirmed", "rejected", "uncertain"]},
            "timeline_review": review,
        })
    return {
        "schema_version": 1,
        "status": "decision_evidence_events",
        "timeline_id": timeline["timeline_id"],
        "frame_count": timeline["frame_count"],
        "fps": timeline["fps"],
        "timeline_review": review,
        "measurement_space": "tk3d_world_3d",
        "camera_overlay_space": "observed_vitpose_2d_visual_trace_only",
        "camera_overlay_warning": (
            "Kararlar kalibre edilmiş 3B ölçümle verilir. Kamera çizimleri yalnız saklanan 2B noktaların izidir."
        ),
        "rule_layer": report["catalogue"],
        "summary": {"event_count": len(events)},
        "events": events,
    }


def _excess(item: dict[str, Any]) -> float:
    low, high = item["interval"]
    limits = item["limits"]
    if item["operator"] == "max":
        distance = low - limits[0]
    elif item["operator"] == "min":
        distance = limits[0] - high
    else:
        distance = max(limits[0] - high, low - limits[1])
    return distance / item["uncertainty"]

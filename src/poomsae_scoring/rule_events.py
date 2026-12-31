"""Readable results of the technique rules: labels, values and video/review events.

Kept free of image code so the review page and the command line can use it.
"""

from __future__ import annotations

from typing import Any

from src.poomsae_scoring.technique_rule_measures import MEASURED_ALLOWANCES
from src.poomsae_scoring.timeline_review import timeline_review_status

EVENT_KINDS = {
    "candidate": "technique_rule_candidate",
    "deviation": "technique_rule_deviation",
    "boundary": "technique_rule_check",
}
# Sorted with the event id, so the most serious event of a movement is drawn first.
_ID_PREFIXES = {"candidate": "RULE", "deviation": "RULE2", "boundary": "RULE3"}
_PRESENTATION = {
    "candidate": ("Hata adayı · puan yok", "red"),
    "deviation": ("Sapma · hata sayılmadı, puan yok", "amber"),
    "boundary": ("Sınırda · karar yok, puan yok", "blue"),
}
_RESULTS = {
    "candidate": "Uzman incelemesi gerekir. Puan kesilmez.",
    "deviation": "Kaynak bunun hata ya da kesinti olduğunu yazmıyor. Uzman karar verir.",
    "boundary": "Ölçüm payı sınırı aştığı, tekniğin bittiği an belirsiz olduğu ya da vücut dönük durduğu için sistem karar vermedi. Görüntüden kontrol edin.",
}
ALLOWANCE_NOTE = ("Ölçüm payları mühendislik tahminidir; yalnız dirsek, çekilen bilek ve diz–ayak ucu payı "
                  "günlük hareketlerde Vicon'a karşı ölçüldü.")
STATE_LABELS = {
    "candidate": "HATA ADAYI",
    "deviation": "SAPMA",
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
    "allowance_wider_than_the_accepted_range": "ölçüm payı kabul aralığından geniş; “uygun” denemez, yalnız açık hata gösterilir",
    "athlete_foot_length_unknown": "sporcunun ayak boyu girilmedi",
    "covered_by_other_rules": "başka kurallar ölçüyor",
    "expected_lead_foot_is_not_in_front": "beklenen ayak önde değil",
    "foot_turned_inward_has_no_limit": "ayak içe dönük; kaynak yalnız dışa açıklığın üst sınırını veriyor",
    "indirect_measurement_only": "yalnız dolaylı ölçülebiliyor",
    "informational_only": "bilgi amaçlı",
    "insufficient_valid_landmarks_or_anchors": "nokta veya faz kanıtı yetersiz",
    "limit_beyond_body_reach": "hata resminin sınırı, ölçüm payıyla bedenin ulaşamayacağı kadar uzak",
    "local_foot_scale_not_measurable": "kayıttaki ayak ölçeği ölçülemedi",
    "end_moment_not_seen": "tekniğin bitişi görülemedi; noktalar o anda kayıp",
    "body_turned": "vücut gereken yöne göre dönük; sporcunun kendi yönüne göre bu hata görülmüyor, videoda kontrol edin",
    "end_moment_uncertain": "tekniğin bitişi iki ayrı ana düşüyor; hata yalnız birinde görülüyor, videoda kontrol edin",
    "end_moment_not_clear": "tekniğin bittiği an belli değil; eller görünüyor ama durmadı",
    "kick_not_seen": "tekme görülmedi; bacak görünüyor ama ayak adımdakinden fazla kalkmadı",
    "movement_not_in_recording": "kayıtta yok",
    "movement_not_found": "kayıtta bulunamadı; yapılmamış olabilir, videoda kontrol edin",
    "needs_audio": "ses gerekir",
    "needs_court_boundary": "alan sınırı gerekir",
    "needs_human_review": "insan incelemesi gerekir",
    "not_visible_in_skeleton": "iskelette görünmüyor",
    "not_as_bad_as_error_picture": "hata resmi kadar değil; aradaki tolerans kaynakta yok",
    "no_clear_deviation": "açık sapma yok; tolerans kaynakta yok",
    "open_expert_decision": "uzman kararı bekliyor",
    "possible_deviation": "sapma olabilir; görüntüden kontrol edin",
    "possible_error": "hata resmi kadar olabilir; görüntüden kontrol edin",
    "same_picture_as_another_rule": "aynı hata resmini başka bir kural denetliyor",
    "recording_is_not_a_complete_performance": "kayıt poomsaenin tamamı değil",
    "skeleton_has_no_surface_or_edge_points": "iskelette yüzey noktası yok",
    "source_has_no_tolerance": "kaynakta tolerans yok",
    "pulled_wrist_is_behind_the_trunk": "çekilen bilek bir kamerada gövdenin arkasında; yeri okunamadı",
    "two_readings_of_the_pause_differ": "bekleme iki biçimde okunuyor: ilk kımıldamaya kadar kısa, adım ya da dönüşe kadar uzun; videoda kontrol edin",
    "toe_may_be_covered_by_the_other_foot": "ayak ucu bir kamerada diğer ayağın arkasında; ayak yönü okunamadı",
}
_UNITS = {"deg": "°", "cm": " cm", "percent": "%", "sec": " sn", "cm_per_sec": " cm/sn", "foot_length": " ayak boyu"}


def format_value(value: float | None, uncertainty: float | None, unit: str | None) -> str:
    if value is None:
        return "—"
    digits = 2 if unit in {"foot_length", "sec"} else 1  # 0.1 is too coarse next to these limits
    number = f"{value:.{digits}f}" + (f" ± {uncertainty:.{digits}f}" if uncertainty is not None else "")
    return (number + _UNITS.get(unit or "", f" {unit}")).replace(".", ",").replace("-", "−")


def reason_label(reason: str | None) -> str:
    return "" if reason is None else REASON_LABELS.get(reason, reason.replace("_", " "))


def turn_label(turned_deg: float) -> str:
    """How far, and to which of the athlete's sides, the body stands off the movement direction."""
    return f"vücut yaklaşık {abs(turned_deg):.0f}° {'sağa' if turned_deg > 0 else 'sola'} dönük"


def build_rule_events(report: dict[str, Any], timeline: dict[str, Any]) -> dict[str, Any]:
    """Video and review events: one per mistake, plus one per movement for its boundary results.

    A candidate or deviation group shows its clearest result (furthest outside its
    limit, in units of its own measurement allowance) and names the others with it.
    Boundary results decide nothing; they are listed together so a reviewer can look.
    A movement left out, done twice or done without its kick has an event of its own.
    Nothing carries points. An event without a measured frame range is not drawn.
    """
    if report["movement_timeline_id"] != timeline["timeline_id"]:
        raise ValueError("technique rule report belongs to another movement timeline")
    sections = {section["movement_id"]: section for section in report["sections"]}
    # What was left out or done again comes first: it is about the whole movement.
    events = [_form_event(finding, timeline) for finding in report.get("form_findings", [])]
    events += [
        _group_event(state, group, sections[group["movement_id"]], timeline)
        for state, groups in (("candidate", report["candidate_groups"]), ("deviation", report["deviation_groups"]))
        for group in groups
    ]
    marked: dict[str, set[int]] = {}
    for event in events:
        marked.setdefault(event["movement_id"], set()).update(event["visual_geometry"]["joint_indices"])
    for section in report["sections"]:
        members = [item for item in section["results"] if item["state"] == "boundary"]
        for at_kick in (True, False):  # a kick result belongs to the kick, not to the technique's end
            own = [item for item in members if _at_kick(item) is at_kick]
            if own:
                events.append(_check_event(own, section, timeline, marked.get(section["movement_id"], set()), at_kick))
    return {
        "schema_version": 1,
        "status": "decision_evidence_events",
        "timeline_id": timeline["timeline_id"],
        "frame_count": timeline["frame_count"],
        "fps": timeline["fps"],
        "timeline_review": timeline_review_status(timeline),
        "measurement_space": "tk3d_world_3d",
        "camera_overlay_space": "observed_vitpose_2d_visual_trace_only",
        "camera_overlay_warning": (
            "Kararlar kalibre edilmiş 3B ölçümle verilir. Kamera çizimleri yalnız saklanan 2B noktaların izidir."
        ),
        "rule_layer": report["catalogue"],
        "summary": {
            "event_count": len(events),
            **{f"{state}_event_count": sum(event["event_kind"] == kind for event in events)
               for state, kind in EVENT_KINDS.items()},
        },
        "events": events,
    }


def _group_event(
    state: str, group: dict[str, Any], section: dict[str, Any], timeline: dict[str, Any],
) -> dict[str, Any]:
    members = [
        item for item in section["results"] if item["rule_id"] in group["rule_ids"] and item["state"] == state
    ]
    main = max(members, key=_excess)
    low, high = main["interval"]
    related = "; ".join(
        f"{item['rule_id']} ({item['measure_label']}: {format_value(item['value'], item['uncertainty'], item['unit'])})"
        for item in members if item is not main
    )
    return {
        **_base_event(state, f"{_ID_PREFIXES[state]}-{group['movement_id']}-{group['error_group']}", members, section, timeline),
        "metric_id": main["measure"],
        "rule_id": main["rule_id"],
        "description": main["correct"],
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
                f"{format_value(high, None, main['unit'])} arası. "
                + ("Pay, günlük hareketlerde Vicon'a karşı ölçüldü." if main["measure"] in MEASURED_ALLOWANCES
                   else "Pay mühendislik tahminidir.")
            ),
            "comparison": f"Aynı olaya bağlı: {related}" if related else main["error"],
            "result": _RESULTS[state],
            "correction": main["correct"],
            "source_note": f"Kaynak: {main['source']} · {main['basis_label']}",
        },
        "source": {"source_id": main["source"]},
    }


_LEG = {"left": (11, 13, 15), "right": (12, 14, 16)}
_LEFT_OUT = {
    "before_first": "Sporcu hazır duruştan sonraki bir hareketle başladı.",
    "between": "Önceki hareketin bitişi ile sonrakinin başlangıcı arasında görülmedi.",
    "after_last": "Son bulunan hareketten sonra kayıt sürüyor ama bu hareket gelmiyor.",
    "not_in_view": "Eller ya da ayaklar bu arada görünmüyor; hareket yapılmış olabilir.",
    "moved": "Arada bir el, bir teknik kadar yol almış; hareket yapılmış ama görülememiş olabilir.",
    "unclear": "Buradaki hareket komşusunun hazırlığı da olabilir.",
}


def _form_text(finding: dict[str, Any]) -> tuple[str, str, str, str]:
    """Title, what was seen, what is expected, and what else it could be."""
    names, sure = ", ".join(finding["movement_ids"]), finding["state"] == "candidate"
    kind = finding["kind"]
    if kind == "repeated" and "instead_of" in finding:
        other = finding["instead_of"]
        return (f"{names} iki kez yapılmış olabilir", f"{other} yerinde {names} ile aynı bitiş", "Her hareket bir kez yapılır",
                f"Ya {names} tekrarlanıp {other} atlandı ya da {other} yanlış yöne yapıldı; ayak, el ve yükseklik ikisinde aynı.")
    if kind == "repeated":
        return (f"{names} tekrarlanmış görünüyor", "Aynı teknik ikinci kez bitirildi", "Her hareket bir kez yapılır",
                "El yerinden ayrılıp aynı bitişe döndü. Yeniden başlama da olabilir." if names == "M01" else
                "El yerinden ayrılıp aynı bitişe döndü.")
    if kind == "restarted":
        return ("Poomsae'ye yeniden başlanmış görünüyor", f"En az {finding['after_movement']} yapıldıktan sonra yine {names}",
                "Poomsae baştan sona tek seferde yapılır", "İlk deneme ile ikinci deneme aynı kayıtta görünüyor.")
    if kind == "extra":
        like = ", ".join(finding["looks_like"])
        return (f"{names} yanında fazladan hareket olabilir", "Hiçbir hareketin yerine oturmayan bir teknik",
                "18 hareket kitaptaki sırayla yapılır",
                f"En çok {like} hareketine benziyor; sırası değişmiş de olabilir." if like else "Formdaki hiçbir harekete benzemiyor.")
    if kind == "wrong_hand":
        if not sure:
            return (f"{names} öbür elle yapılmış olabilir", "Alt bloğu öbür el bitirdi, yön de farklı", "Bloğu hareketin kendi eli yapar",
                    "Yalnız öndeki ayak bu hareketi gösteriyor; hareket yapılmamış da olabilir.")
        return (f"{names} öbür elle yapılmış görünüyor", "Alt bloğu öbür el bitirdi", "Bloğu hareketin kendi eli yapar",
                "Yön ve öndeki ayak doğru; önde ve aşağıda biten el öbür el.")
    if kind == "left_out":
        return (f"{names} atlanmış görünüyor" if sure else f"{names} yapıldı mı belli değil",
                "Hareket görülmedi" if sure else "Yapıldığı söylenemiyor", "18 hareket kitaptaki sırayla yapılır",
                _LEFT_OUT[finding["where"]])
    rise = round(100 * finding["evidence"]["front_rise"])
    return (f"{names} tekmesi görülmedi" if sure else f"{names} tekmesi belli değil", f"Ayak kalkışı: %{rise} bacak boyu",
            "Hareketin içinde ön tekme vardır",
            "Bacak bütün hareket boyunca görünüyor; kalkış adımdakinden fazla değil." if sure else
            "Alçak bir tekme ya da yeri karışmış bir hareket olabilir.")


def form_finding_rows(report: dict[str, Any], fps: float) -> list[dict[str, Any]]:
    """What was left out, repeated or done wrongly as a whole, one short row each, for the summary and the CSV."""
    return [
        {
            "finding_id": item["finding_id"], "kind": item["kind"], "state": item["state"], "movement_ids": list(item["movement_ids"]),
            "title": _form_text(item)[0], "start_time_sec": round(item["start_frame"] / fps, 3), "end_time_sec": round(item["end_frame"] / fps, 3),
            "start_frame": item["start_frame"], "end_frame": item["end_frame"], "rule_id": item["rule_id"], "source": item["source"],
        }
        for item in report.get("form_findings", [])
    ]


def _form_event(finding: dict[str, Any], timeline: dict[str, Any]) -> dict[str, Any]:
    """A movement left out, done again or done without its kick: about the form, not one measured value."""
    state = finding["state"]
    title, measured, expected, note = _form_text(finding)
    start, end, fps = int(finding["start_frame"]), int(finding["end_frame"]), float(timeline["fps"])
    label, color = _PRESENTATION[state]
    side = finding["evidence"]["side"] if finding["kind"] == "kick_missing" else None
    related = "" if finding["related_rule_id"] is None else f" ({finding['related_rule_id']})"
    return {
        "event_id": f"{_ID_PREFIXES[state]}-{finding['movement_id']}-{finding['finding_id']}",
        "event_kind": EVENT_KINDS[state],
        "movement_id": finding["movement_id"],
        "movement_name": finding["movement_label"],
        "rule_ids": [finding["rule_id"]],
        "decision_status": "diagnostic_review_candidate",
        "display_status": "review_candidate",
        "display_label": label,
        "display_color": color,
        "application_status": "review_only",
        "deduction_points": None,
        "evidence_window": {
            "start_frame": start, "anchor_frame": end, "end_frame": end,
            "start_time_sec": start / fps, "anchor_time_sec": end / fps, "end_time_sec": end / fps,
            "scope": "form_finding_window",
        },
        "visual_geometry": {"joint_indices": list(_LEG.get(side, ())), "label": title},
        "reason": finding["kind"],
        "review": {"status": "pending", "allowed_values": ["confirmed", "rejected", "uncertain"]},
        "timeline_review": timeline_review_status(timeline),
        "metric_id": None,
        "rule_id": finding["rule_id"],
        "description": note,
        "measurement": {"value": len(finding["movement_ids"]), "unit": "movement"},
        "user_explanation": {
            "title": f"{finding['rule_id']}{related} · {title}",
            "measured": measured,
            "expected": f"Kaynağın istediği: {expected}",
            "interval": f"Videoda {start / fps:.1f}–{end / fps:.1f} sn arası.".replace(".", ",", 2),
            "comparison": note,
            "result": _RESULTS["candidate"] if state == "candidate" else "Sistem karar vermedi. Görüntüden kontrol edin.",
            "correction": "Otomatik bulundu; hareket videoda görülmeden hata sayılmaz.",
            "source_note": f"Kaynak: {finding['source']} · {finding['basis_label']}",
        },
        "source": {"source_id": finding["source"]},
    }


def _check_event(
    members: list[dict[str, Any]], section: dict[str, Any], timeline: dict[str, Any], marked: set[int], at_kick: bool,
) -> dict[str, Any]:
    """Boundary results of one movement; joints an error already marks keep its colour."""
    event_id = f"{_ID_PREFIXES['boundary']}-{section['movement_id']}" + ("-kick" if at_kick else "")
    event = _base_event("boundary", event_id, members, section, timeline)
    visual = event["visual_geometry"]
    visual["joint_indices"] = [index for index in visual["joint_indices"] if index not in marked]
    visual["label"] = f"{section['movement_id']} gözle bakın"
    return {
        **event,
        "metric_id": None,
        "rule_id": None,
        "description": _RESULTS["boundary"],
        "measurement": {"value": len(members), "unit": "result"},
        "user_explanation": {
            "title": "Gözle bakın",
            "measured": f"{len(members)} sonuç sınırda",
            "items": [
                f"{item['rule_id']} · {item['measure_label']}: "
                f"{format_value(item['value'], item['uncertainty'], item['unit'])}. İstenen: {item['target']}"
                + (f" ({turn_label(item['evidence']['body_turned_deg'])})" if item["reason"] == "body_turned" else "")
                for item in sorted(members, key=lambda item: item["rule_id"])
            ],
            "result": _RESULTS["boundary"],
        },
        "source": {"source_id": "; ".join(sorted({item["rule_id"] for item in members}))},
    }


def _base_event(
    state: str, event_id: str, members: list[dict[str, Any]], section: dict[str, Any], timeline: dict[str, Any],
) -> dict[str, Any]:
    label, color = _PRESENTATION[state]
    evidence = [item["evidence"] for item in members if item["evidence"]]
    return {
        "event_id": event_id,
        "event_kind": EVENT_KINDS[state],
        "movement_id": section["movement_id"],
        "movement_name": section["movement_label"],
        "rule_ids": [item["rule_id"] for item in members],
        "decision_status": "diagnostic_review_candidate",
        "display_status": "review_candidate",
        "display_label": label,
        "display_color": color,
        "application_status": "review_only",
        "deduction_points": None,
        "evidence_window": _window(
            evidence, None if all(map(_at_kick, members)) else section.get("fixation_frame"), float(timeline["fps"]),
        ),
        "visual_geometry": {
            "joint_indices": sorted({index for item in evidence for index in item["landmarks"]}),
            "label": f"{section['movement_id']} {members[0]['rule_id']}",
        },
        "reason": None,
        "review": {"status": "pending", "allowed_values": ["confirmed", "rejected", "uncertain"]},
        "timeline_review": timeline_review_status(timeline),
    }


def _at_kick(item: dict[str, Any]) -> bool:
    return bool((item["evidence"] or {}).get("at_kick"))


def _window(evidence: list[dict[str, Any]], fixation: int | None, fps: float) -> dict[str, Any] | None:
    if not evidence:
        return None
    start = min(item["start_frame"] for item in evidence)
    end = max(item["end_frame"] for item in evidence)
    anchor = (start + end) // 2
    if fixation is not None:
        # Every event of a movement reaches the technique's end, so the video stops once there.
        # Only kick results (no fixation given) stop at the kick: at the end the leg is down again.
        anchor = int(fixation)
        start, end = min(start, anchor), max(end, anchor)
    return {
        "start_frame": start, "anchor_frame": anchor, "end_frame": end,
        "start_time_sec": start / fps, "anchor_time_sec": anchor / fps, "end_time_sec": end / fps,
        "scope": "rule_measurement_window",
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

from __future__ import annotations

import html
import hashlib
import json
from typing import Any

from src.poomsae_scoring.report_style import REPORT_CSS
from src.poomsae_scoring.rule_events import EVENT_KINDS, STATE_LABELS, format_value, reason_label
from src.poomsae_scoring.timeline_review import timeline_review_status
from src.poomsae_scoring.image_hold import image_hold_section
from src.poomsae_scoring.fixation_review import FIXATION_REVIEW_JS, fixation_review_section

from src.poomsae_scoring.decision_evidence import (
    format_expected_text,
    format_measured_text,
    unit_label,
)
from src.poomsae_scoring.contracts import (
    ScoringContractError,
    validate_movement_timeline,
    validate_poomsae_spec,
)


def build_review_binding(
    timeline: dict[str, Any], reports: dict[str, Any], analysis_run_id: str | None = None,
) -> dict[str, Any]:
    """Content-address labels; source-pose run and analysis run are distinct."""
    def digest(payload: Any) -> str:
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    binding = {
        "schema_version": 2,
        "analysis_run_id": analysis_run_id,
        "timeline_id": timeline["timeline_id"],
        "source_binding": timeline["source_binding"],
        "timeline_sha256": digest(timeline),
        "report_sha256": {name: digest(report) for name, report in reports.items()},
    }
    return {**binding, "review_id": digest(binding)}


def validate_review_export(
    payload: dict[str, Any], binding: dict[str, Any], event_ids: set[str],
) -> dict[str, Any]:
    """Reject legacy or foreign labels; human labels never authorize scoring."""
    if not isinstance(payload, dict) or payload.get("schema_version") != 2 or payload.get("binding") != binding:
        raise ScoringContractError("review export binding mismatch or unsupported schema")
    reviews = payload.get("reviews")
    if not isinstance(reviews, dict) or not set(reviews).issubset(event_ids):
        raise ScoringContractError("review export contains unknown events")
    for item in reviews.values():
        if not isinstance(item, dict) or item.get("decision") not in {"confirmed", "rejected", "uncertain"}:
            raise ScoringContractError("invalid review decision")
        if not all(isinstance(item.get(key), str) and item[key].strip() for key in ("reviewer", "reviewed_at")):
            raise ScoringContractError("review decision requires reviewer and timestamp")
    return payload


def build_review_html(
    poomsae_spec: dict[str, Any],
    movement_timeline: dict[str, Any],
    evidence_report: dict[str, Any],
    readiness_report: dict[str, Any],
    video_sources: dict[str, str],
    wholebody_diagnostics_report: dict[str, Any] | None = None,
    accuracy_decisions_report: dict[str, Any] | None = None,
    decision_evidence_report: dict[str, Any] | None = None,
    categorical_diagnostics_report: dict[str, Any] | None = None,
    presentation_diagnostics_report: dict[str, Any] | None = None,
    technical_conformance_report: dict[str, Any] | None = None,
    run_history_url: str | None = None,
    automatic_segmentation_report: dict[str, Any] | None = None,
    technical_accuracy_diagnostics_report: dict[str, Any] | None = None,
    analysis_run_id: str | None = None,
    review_input_hashes: dict[str, str] | None = None,
    fixation_quality_urls: dict[str, str | None] | None = None,
    technique_rules_report: dict[str, Any] | None = None,
    technique_rule_picture_urls: dict[str, str] | None = None,
    image_hold_report: dict[str, Any] | None = None,
) -> str:
    """Build a self-contained, synchronized two-camera review page.

    With ``technique_rules_report`` the catalogue is the page's only rule layer; the
    older rule reports are refused, so one mistake cannot appear under two rule sets.
    """
    spec = validate_poomsae_spec(poomsae_spec)
    timeline = validate_movement_timeline(movement_timeline, spec)
    if len(video_sources) < 2 or any(not label.strip() or not source.strip() for label, source in video_sources.items()):
        raise ScoringContractError("review report requires at least two labeled video sources")
    if evidence_report.get("timeline", {}).get("timeline_id") != timeline["timeline_id"]:
        raise ScoringContractError("evidence report must reference the same MovementTimeline")
    readiness_timeline = readiness_report.get("movement_timeline", {})
    if readiness_timeline.get("timeline_id") != timeline["timeline_id"]:
        raise ScoringContractError("readiness report must reference the same MovementTimeline")
    if wholebody_diagnostics_report is not None and wholebody_diagnostics_report.get("movement_timeline_id") != timeline["timeline_id"]:
        raise ScoringContractError("WholeBody diagnostics must reference the same MovementTimeline")
    if accuracy_decisions_report is not None and accuracy_decisions_report.get("timeline_id") != timeline["timeline_id"]:
        raise ScoringContractError("Accuracy decisions must reference the same MovementTimeline")
    if decision_evidence_report is not None and decision_evidence_report.get("timeline_id") != timeline["timeline_id"]:
        raise ScoringContractError("decision evidence must reference the same MovementTimeline")
    if categorical_diagnostics_report is not None and categorical_diagnostics_report.get("movement_timeline_id") != timeline["timeline_id"]:
        raise ScoringContractError("categorical diagnostics must reference the same MovementTimeline")
    if presentation_diagnostics_report is not None and presentation_diagnostics_report.get("timeline_id") != timeline["timeline_id"]:
        raise ScoringContractError("Presentation diagnostics must reference the same MovementTimeline")
    if technical_conformance_report is not None and technical_conformance_report.get("movement_timeline_id") != timeline["timeline_id"]:
        raise ScoringContractError("technical conformance must reference the same MovementTimeline")
    if technical_accuracy_diagnostics_report is not None:
        if technical_accuracy_diagnostics_report.get("status") != "technical_accuracy_diagnostics_only":
            raise ScoringContractError("technical accuracy diagnostics status is invalid")
        if technical_accuracy_diagnostics_report.get("movement_timeline_id") != timeline["timeline_id"]:
            raise ScoringContractError("technical accuracy diagnostics must reference the same MovementTimeline")
    if automatic_segmentation_report is not None:
        if automatic_segmentation_report.get("status") != "automatic_segmentation_diagnostic_only":
            raise ScoringContractError("automatic segmentation report status is invalid")
        if timeline["timeline_id"] not in {
            automatic_segmentation_report.get("movement_timeline_id"),
            automatic_segmentation_report.get("output_timeline_id"),
        }:
            raise ScoringContractError("automatic segmentation must reference the same MovementTimeline")
        if "fixation_candidates" in automatic_segmentation_report and not isinstance(automatic_segmentation_report.get("review_binding"), dict):
            raise ScoringContractError("automatic fixation review binding is missing")

    if technique_rules_report is not None:
        if technique_rules_report.get("status") != "technique_rules_review_candidates_only":
            raise ScoringContractError("technique rule report status is invalid")
        if technique_rules_report.get("movement_timeline_id") != timeline["timeline_id"]:
            raise ScoringContractError("technique rules must reference the same MovementTimeline")
        if decision_evidence_report is None:
            raise ScoringContractError("technique rules need their review events")
        if any(report is not None for report in (
            wholebody_diagnostics_report, accuracy_decisions_report, categorical_diagnostics_report,
            technical_conformance_report, technical_accuracy_diagnostics_report,
        )):
            raise ScoringContractError("the technique-rule catalogue cannot be shown with the older rule reports")

    movement_by_id = {movement["movement_id"]: movement for movement in spec["movements"]}
    evidence_by_id = {segment["movement_id"]: segment for segment in evidence_report.get("segments", [])}
    observed = timeline["coverage"]["observed_movement_ids"]
    missing = timeline["coverage"]["missing_movement_ids"]
    observability = evidence_report.get("observability", {})
    anchor_count = int(observability.get("anchor_count", 0))
    observed_ratio = float(observability.get("observed_anchor_ratio", 0.0))

    video_html = "".join(
        f'''<article class="video-card">
          <div class="video-label"><span class="camera-dot"></span>{_escape(label)}</div>
          <video controls preload="auto" playsinline data-video-index="{index}">
            <source src="{_escape(source)}" type="{_video_mime_type(source)}">
            Tarayıcınız bu video biçimini desteklemiyor.
          </video>
          <div class="video-health" data-video-health="{index}" aria-live="polite">Video hazırlanıyor…</div>
        </article>'''
        for index, (label, source) in enumerate(video_sources.items())
    )
    movement_cards = "".join(
        _movement_card(segment, movement_by_id[segment["movement_id"]], evidence_by_id.get(segment["movement_id"]), timeline["fps"],
                       label_source=timeline.get("label_source"),
                       review_status=timeline_review_status(timeline, segment["movement_id"])["status"])
        for segment in timeline["segments"]
    )
    not_found = timeline["coverage"].get("not_found_movement_ids", [])
    missing_cards = "".join(
        f'<span class="missing-chip">{_escape(movement_id)} · {_escape(movement_by_id[movement_id]["display_name"])}'
        f'{" · bulunamadı" if movement_id in not_found else ""}</span>'
        for movement_id in missing
    )
    missing_note = (
        "Bulunamayan hareket yapılmamış olabilir ya da kayıt ondan sonra başlamış olabilir; videoda kontrol edin. "
        if not_found else ""
    ) + (f"Kayıt {observed[-1]} sonrasında devam etmiyor." if missing[len(not_found):] and observed else "")
    fixation_link = '<a href="#fixation-review">Otomatik sabitlemeler</a>' if automatic_segmentation_report and "fixation_candidates" in automatic_segmentation_report else ""
    blockers = readiness_report.get("blockers", [])
    blocker_html = "".join(
        f'<li><code>{_escape(item.get("code", "unknown"))}</code><span>{_escape(item.get("message", ""))}</span></li>'
        for item in blockers
    ) or "<li><span>Aktif engel raporlanmadı.</span></li>"
    sources = "".join(
        f'<a href="{_escape(source["url"])}" target="_blank" rel="noreferrer">{_escape(source["title"])}</a>'
        for source in spec["source_documents"]
    )
    page_data = {
        "fixation_report": automatic_segmentation_report if automatic_segmentation_report and "fixation_candidates" in automatic_segmentation_report else None,
        "fixation_review_binding": automatic_segmentation_report.get("review_binding") if automatic_segmentation_report and "fixation_candidates" in automatic_segmentation_report else None,
        "review_binding": build_review_binding(timeline, {
            "spec": spec, "evidence": evidence_report, "readiness": readiness_report,
            "decisions": accuracy_decisions_report, "events": decision_evidence_report,
            "technical_accuracy": technical_accuracy_diagnostics_report,
            "wholebody": wholebody_diagnostics_report, "categorical": categorical_diagnostics_report,
            "presentation": presentation_diagnostics_report, "conformance": technical_conformance_report,
            "segmentation": automatic_segmentation_report,
            "technique_rules": technique_rules_report,
            "video_sources": video_sources, "input_file_hashes": review_input_hashes,
        }, analysis_run_id),
        "timeline_id": timeline["timeline_id"],
        "fps": timeline["fps"],
        "segments": [
            {
                "movement_id": segment["movement_id"],
                "start": segment["start_frame"] / timeline["fps"],
                "end": segment["end_frame"] / timeline["fps"],
            }
            for segment in timeline["segments"]
        ],
    }
    safe_data = json.dumps(page_data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    source_end_reason = timeline["coverage"]["source_end_reason"] or "Tam performans kaydı"
    wholebody_stat, wholebody_section = _wholebody_diagnostics_html(wholebody_diagnostics_report)
    decision_stat, decision_section = _decision_evidence_html(
        accuracy_decisions_report,
        decision_evidence_report,
    )
    categorical_stat, categorical_section = _categorical_diagnostics_html(
        categorical_diagnostics_report,
        timeline["fps"],
    )
    technical_stat, technical_section = _technical_conformance_html(
        technical_conformance_report,
        timeline["fps"],
    )
    accuracy_diagnostic_stat, accuracy_diagnostic_section = _technical_accuracy_html(
        technical_accuracy_diagnostics_report
    )
    presentation_stat, presentation_section = _presentation_diagnostics_html(
        presentation_diagnostics_report
    )
    automatic_stat, automatic_section = _automatic_segmentation_html(
        automatic_segmentation_report,
        timeline["fps"],
    )
    if technique_rules_report is not None:
        decision_stat, decision_section = _technique_rules_html(
            technique_rules_report, decision_evidence_report or {}, technique_rule_picture_urls or {},
        )
        # Only the layers that ran are listed; "missing" would read as a failure.
        wholebody_stat = categorical_stat = technical_stat = ""
    partial_total = (
        None
        if accuracy_decisions_report is None
        else accuracy_decisions_report.get("observed_scope_provisional_deduction_total")
    )
    decision_notice = (
        "Kaynak-bağlı Accuracy kararı sağlanmadı."
        if accuracy_decisions_report is None
        else (
            f"Gözlenen kapsam için {_number(partial_total, '')} provisional kesinti üretildi; "
            "kayıt kısmi olduğu için tam Accuracy skoru hesaplanmadı."
        )
    )
    if timeline_review_status(timeline)["status"] != "verified":
        decision_notice = (
            "Hareket ve faz zamanlarının bağlı insan incelemesi yok. Ölçümler taslak aralıklara bağlıdır; "
            "kesinti toplamı değerlendirilmedi. Bu durum sıfır hata anlamına gelmez."
        )
    if technique_rules_report is not None:
        decision_notice = (
            "Kurallar yalnız kaynaklı teknik kural kataloğundan gelir. Hata adayları uzman incelemesi içindir; "
            "puan veya kesinti üretilmez. Aday olmaması hatasız anlamına gelmez."
        )
        if timeline_review_status(timeline)["status"] != "verified":
            decision_notice += " Hareket ve faz zamanları insan tarafından onaylanmadı."
    history_link = (
        ""
        if not run_history_url
        else f'<a class="history-link" href="{_escape(run_history_url)}">Koşu geçmişi ve regresyon raporunu aç →</a>'
    )

    return f'''<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Taegeuk 1 Kısa Kayıt İncelemesi</title>
  <style>{REPORT_CSS}</style>
</head>
<body><main>
  <header><div><div class="eyebrow">TK3D · Ölçüm kanıtı</div><h1>Taegeuk 1 Kısa Kayıt İncelemesi</h1>
    <p>{len(video_sources)} kamera, aynı zaman çizelgesi ve hareket/faz ölçümleri tek ekranda.</p></div>
    <div class="pill">Kısmi kayıt · {len(observed)}/{len(spec["movements"])}</div></header>
  <section class="notice"><div>⚠</div><div><strong>Bu çıktı tam veya resmî puan değildir.</strong><p>{_escape(decision_notice)} {_escape(source_end_reason)}</p></div></section>
  <nav class="report-nav" aria-label="Rapor bölümleri"><a href="#cameras">Kamera kaydı</a><a href="#movements">Çizelge etiketleri</a>{fixation_link}<a href="#findings">Bulgular</a><a href="#details">Teknik ayrıntılar</a>{history_link}</nav>
  <section class="stats">
    <div class="stat"><span>Kayıttaki hareket</span><b>{len(observed)} / {len(spec["movements"])}</b></div>
    <div class="stat"><span>Ölçülen faz ankrajı</span><b>{anchor_count}</b></div>
    <div class="stat"><span>Tam gözlenen ankraj</span><b>%{observed_ratio * 100:.1f}</b></div>
    {decision_stat}
  </section>
  <section class="section" id="cameras"><div class="eyebrow">01 / Kayıt</div><h2>Senkron kamera incelemesi</h2><div class="videos" style="--camera-count:{len(video_sources)}">{video_html}</div>
    <div class="toolbar"><button type="button" id="sync-play">▶ {len(video_sources)} kamerayı oynat</button><button type="button" id="sync-pause">Ⅱ Duraklat</button><button type="button" id="sync-zero">↺ Başa dön</button><span id="clock">00:00.000</span><span id="sync-status" aria-live="polite">Videolar hazırlanıyor…</span><p>Bir videoda sarınca diğerleri aynı zamana gelir.</p></div>
  </section>
  <section class="section" id="movements"><div class="eyebrow">02 / Hareketler</div><h2>Zaman çizelgesindeki hareketler</h2>
    <p>Bu kartlardaki zamanlar mevcut etiketlerden gelir; yeni dedektörün sonuçları ayrı gösterilir. {fixation_link}</p>
    <div class="movement-grid">{movement_cards}</div></section>
  <div id="findings"><div class="eyebrow">03 / Karar incelemesi</div>{decision_section}</div>
  <div id="details"><h2>Teknik ayrıntılar</h2>
    <details class="report-detail"><summary>Ölçüm kapsamı ve teşhis özeti<small>Raporlanan tüm göstergeler</small></summary><div class="stats">{wholebody_stat}{categorical_stat}{technical_stat}{accuracy_diagnostic_stat}{presentation_stat}{automatic_stat}</div></details>
    {_detail_section("Hareket ve faz sınırları", automatic_section)}
    {_detail_section("Bitişten sonra durma", image_hold_section(image_hold_report))}
    {_detail_section("WholeBody ölçümleri", wholebody_section)}
    {_detail_section("Hareket ve duruş kimliği", categorical_section)}
    {_detail_section("Hareket bazlı teknik uygunluk", technical_section)}
    {_detail_section("Teknik kural envanteri", accuracy_diagnostic_section)}
    {_detail_section("Presentation göstergeleri", presentation_section)}
  </div>
  <div class="two-col">
    <section class="section"><h2>Kayıtta bulunmayan hareketler</h2><p style="margin-bottom:12px">{_escape(missing_note) or "Eksik hareket yok."}</p><div class="missing-list">{missing_cards}</div></section>
    <section class="section"><h2>Puanlamayı kapalı tutan kapılar</h2><ul>{blocker_html}</ul></section>
  </div>
  <section class="section"><h2>Kaynaklar ve yorum sınırı</h2><p>{_escape(evidence_report.get("interpretation", ""))}</p><div class="sources">{sources}</div></section>
  <footer>Timeline: {_escape(timeline["timeline_id"])} · Pose SHA-256 doğrulaması: {_escape(readiness_report.get("pose_binding", {}).get("status", "unknown"))}</footer>
  <div class="sync-controls">{''.join(f'<a href="{html.escape(url, quote=True)}">{html.escape(label)}</a> ' for label, url in (fixation_quality_urls or {}).items() if url)}</div>
  {fixation_review_section(automatic_segmentation_report)}
</main>
<script id="review-data" type="application/json">{safe_data}</script>
<script>
(() => {{
  const data = JSON.parse(document.getElementById('review-data').textContent);
  const videos = [...document.querySelectorAll('video')];
  const cards = [...document.querySelectorAll('.movement')];
  const reviewKey = `tk3d-review-v2-${{data.review_binding.review_id}}`;
  let reviewSelections = {{}};
  const eventIds = new Set([...document.querySelectorAll('[data-review-event]')].map(button => button.dataset.reviewEvent));
  const validReviews = reviews => reviews && typeof reviews === 'object' && !Array.isArray(reviews) &&
    Object.entries(reviews).every(([id, item]) => eventIds.has(id) && item &&
      ['confirmed','rejected','uncertain'].includes(item.decision) &&
      typeof item.reviewer === 'string' && item.reviewer.trim() &&
      typeof item.reviewed_at === 'string' && item.reviewed_at.trim());
  try {{
    const stored = JSON.parse(localStorage.getItem(reviewKey) || '{{}}');
    if (validReviews(stored)) reviewSelections = stored;
  }} catch (error) {{ /* Storage may be disabled; keep in-memory review available. */ }}
  let syncingSeek = false;
  let seekTimer = null;
  let desiredSeekTime = null;
  let syncingTransport = false;
  let transportTimer = null;
  const reviewVideoObjectUrls = [];
  const holdSeekSync = (delay=8000) => {{
    syncingSeek = true;
    if (seekTimer) clearTimeout(seekTimer);
    seekTimer = setTimeout(() => {{ syncingSeek = false; desiredSeekTime = null; seekTimer = null; }}, delay);
  }};
  const holdTransportSync = () => {{
    syncingTransport = true;
    if (transportTimer) clearTimeout(transportTimer);
    transportTimer = setTimeout(() => {{ syncingTransport = false; transportTimer = null; }}, 150);
  }};
  const syncStatus = document.getElementById('sync-status');
  const healthNodes = [...document.querySelectorAll('[data-video-health]')];
  const setHealth = (index, state, message) => {{
    const node = healthNodes[index]; if (!node) return;
    node.dataset.state = state; node.textContent = message;
    if (healthNodes.every(item => ['ready','playing'].includes(item.dataset.state)))
      syncStatus.textContent = videos.every(video => video.paused) ? 'İncelemeye hazır.' : 'Senkron oynatılıyor.';
  }};
  const boundedTime = (video, time) => Number.isFinite(video.duration) ? Math.min(Math.max(0, time), Math.max(0, video.duration - .001)) : Math.max(0, time);
  const timeAvailable = (video, time) => {{
    if (time <= .03) return true;
    const target = boundedTime(video, time);
    const ranges = video.seekable;
    for (let index=0; index<ranges.length; index += 1) {{
      if (target >= ranges.start(index)-.03 && target <= ranges.end(index)+.03) return true;
    }}
    return false;
  }};
  const seekOne = (video, time, index) => {{
    const apply = () => {{
      if (!timeAvailable(video, time)) {{
        video.preload = 'auto';
        setHealth(index, 'loading', 'Hedef kareler yükleniyor…');
        syncStatus.textContent = 'Kanıt zamanı yükleniyor; hedef korunuyor…';
        return;
      }}
      try {{ video.currentTime = boundedTime(video, time); }} catch (error) {{ setHealth(index, 'error', 'Bu zamana gidilemedi.'); }}
    }};
    if (video.readyState === 0) {{ video.addEventListener('loadedmetadata', apply, {{once:true}}); video.load(); }} else apply();
  }};
  const seekAll = time => {{ desiredSeekTime = time; holdSeekSync(); videos.forEach((video,index) => seekOne(video, time, index)); update(time); }};
  const confirmDesiredSeek = () => {{
    if (!syncingSeek || desiredSeekTime === null) return;
    videos.forEach((video,index) => {{
      if (!video.seeking && Math.abs(video.currentTime-boundedTime(video,desiredSeekTime))>.03) seekOne(video,desiredSeekTime,index);
    }});
    if (videos.every(video => !video.seeking && Math.abs(video.currentTime-boundedTime(video,desiredSeekTime))<=.03)) holdSeekSync(80);
  }};
  const prepareSeekableVideo = async (video, index) => {{
    if (!['http:', 'https:'].includes(location.protocol) || video.dataset.seekPreparation) return;
    const source = video.currentSrc || video.querySelector('source')?.src;
    if (!source) return;
    video.dataset.seekPreparation = 'loading';
    setHealth(index, 'loading', 'Atlama için video hazırlanıyor…');
    try {{
      const response = await fetch(source, {{cache:'force-cache'}});
      if (!response.ok) throw new Error(`HTTP ${{response.status}}`);
      const objectUrl = URL.createObjectURL(await response.blob());
      reviewVideoObjectUrls.push(objectUrl);
      video.dataset.seekPreparation = 'blob';
      video.src = objectUrl;
      video.load();
    }} catch (error) {{
      video.dataset.seekPreparation = 'native';
      setHealth(index, 'loading', 'Sunucu atlama desteği bekleniyor…');
    }}
  }};
  const playAll = async () => {{
    holdTransportSync();
    const results = await Promise.allSettled(videos.map(v => v.play()));
    const failed = results.filter(item => item.status === 'rejected').length;
    syncStatus.textContent = failed ? `${{failed}} kamera oynatılamadı; video durumunu kontrol edin.` : 'Senkron oynatılıyor.';
  }};
  const pauseAll = () => {{ holdTransportSync(); videos.forEach(v => v.pause()); syncStatus.textContent = 'Duraklatıldı.'; }};
  const update = time => {{
    const mins = Math.floor(time / 60); const secs = time - mins * 60;
    document.getElementById('clock').textContent = `${{String(mins).padStart(2,'0')}}:${{secs.toFixed(3).padStart(6,'0')}}`;
    const active = data.segments.find(s => time >= s.start && time <= s.end);
    cards.forEach(c => c.classList.toggle('active', Boolean(active && c.dataset.movement === active.movement_id)));
  }};
  videos.forEach((source,index) => {{
    source.addEventListener('loadedmetadata', () => setHealth(index, 'ready', `Hazır · ${{source.duration.toFixed(2)}} sn`));
    source.addEventListener('canplay', () => setHealth(index, 'ready', `Hazır · ${{source.duration.toFixed(2)}} sn`));
    source.addEventListener('canplaythrough', () => {{ setHealth(index, 'ready', `Tam hazır · ${{source.duration.toFixed(2)}} sn`); confirmDesiredSeek(); }});
    source.addEventListener('progress', confirmDesiredSeek);
    source.addEventListener('playing', () => setHealth(index, 'playing', 'Oynatılıyor'));
    source.addEventListener('waiting', () => setHealth(index, 'loading', 'Kareler yükleniyor…'));
    source.addEventListener('stalled', () => setHealth(index, 'loading', 'Video yüklemesi bekliyor…'));
    source.addEventListener('error', () => {{
      const code = source.error ? source.error.code : 'bilinmiyor';
      setHealth(index, 'error', `Video açılamadı · hata ${{code}}`);
      syncStatus.textContent = 'En az bir kamera videosu açılamadı.';
    }});
    source.addEventListener('seeking', () => {{ if (!syncingSeek) {{ desiredSeekTime = source.currentTime; holdSeekSync(); videos.filter(v=>v!==source).forEach(v=>seekOne(v,desiredSeekTime,videos.indexOf(v))); update(desiredSeekTime); }} }});
    source.addEventListener('seeked', confirmDesiredSeek);
    source.addEventListener('play', () => {{ if (!syncingTransport) {{ holdTransportSync(); Promise.allSettled(videos.filter(v=>v!==source).map(v=>v.play())); }} }});
    source.addEventListener('pause', () => {{ if (!syncingTransport) {{ holdTransportSync(); videos.filter(v=>v!==source).forEach(v=>v.pause()); }} }});
    source.addEventListener('timeupdate', () => {{ if (source === videos[0]) {{ if (syncingSeek) confirmDesiredSeek(); else if (!source.seeking) videos.slice(1).forEach((v,index) => {{ if (Math.abs(v.currentTime-source.currentTime)>.12) {{ desiredSeekTime = source.currentTime; holdSeekSync(); seekOne(v,desiredSeekTime,index+1); }} }}); update(syncingSeek && desiredSeekTime !== null ? desiredSeekTime : source.currentTime); }} }});
  }});
  document.getElementById('sync-play').onclick = playAll;
  document.getElementById('sync-pause').onclick = pauseAll;
  document.getElementById('sync-zero').onclick = () => {{ pauseAll(); seekAll(0); }};
  document.querySelectorAll('[data-seek]').forEach(node => node.addEventListener('click', event => {{
    event.stopPropagation(); pauseAll(); seekAll(Number(node.dataset.seek));
    document.getElementById('cameras').scrollIntoView({{block:'start'}});
  }}));
  const revealHashTarget = () => {{
    const target = document.getElementById(location.hash.slice(1));
    if (!target) return;
    let ancestor = target.parentElement;
    while (ancestor) {{ if (ancestor.tagName === 'DETAILS') ancestor.open = true; ancestor = ancestor.parentElement; }}
    target.scrollIntoView({{block:'start'}});
  }};
  addEventListener('hashchange', revealHashTarget);
  if (location.hash) revealHashTarget();
  cards.forEach(card => card.addEventListener('click', () => seekAll(Number(card.dataset.start))));
  document.querySelectorAll('[data-review-event]').forEach(button => {{
    const eventId = button.dataset.reviewEvent;
    if (reviewSelections[eventId]?.decision === button.dataset.reviewValue) button.classList.add('selected');
    button.addEventListener('click', event => {{
      event.stopPropagation();
      const reviewer = document.getElementById('reviewer-name').value.trim();
      if (!reviewer) {{ updateReviewStatus('Önce inceleyen adını/kodunu girin.'); return; }}
      reviewSelections[eventId] = {{decision:button.dataset.reviewValue, reviewer, reviewed_at:new Date().toISOString()}};
      // Compare dataset values instead of interpolating the id into a CSS selector, so
      // quotes or backslashes in an event id cannot break or widen the query.
      document.querySelectorAll('[data-review-event]').forEach(item => {{ if (item.dataset.reviewEvent === eventId) item.classList.toggle('selected', item === button); }});
      persistReviews();
    }});
  }});
  const reviewStatus = document.getElementById('review-status');
  const updateReviewStatus = message => {{
    if (!reviewStatus) return;
    const count = Object.keys(reviewSelections).length;
    reviewStatus.textContent = `${{message || 'Kayıtlı inceleme'}} · ${{count}} karar`;
  }};
  const exportButton = document.getElementById('export-review');
  const persistReviews = () => {{
    try {{ localStorage.setItem(reviewKey, JSON.stringify(reviewSelections)); updateReviewStatus('İnceleme kaydedildi.'); }}
    catch (error) {{ updateReviewStatus('Tarayıcı kaydı kullanılamıyor; kaybetmemek için JSON indirin.'); }}
  }};
  if (exportButton) exportButton.onclick = () => {{
    const payload = {{schema_version:2, binding:data.review_binding, created_at:new Date().toISOString(), reviews:reviewSelections}};
    const link = document.createElement('a'); link.href = URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)], {{type:'application/json'}}));
    link.download = `tk3d-review-${{data.review_binding.review_id}}.json`; document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000); updateReviewStatus('JSON indirildi');
  }};
  const importReview = document.getElementById('import-review');
  if (importReview) importReview.onchange = async () => {{
    try {{
      if (!importReview.files.length) return;
      const payload = JSON.parse(await importReview.files[0].text());
      const canonical = value => JSON.stringify(value, (key, item) => item && typeof item === 'object' && !Array.isArray(item)
        ? Object.fromEntries(Object.entries(item).sort(([a],[b]) => a.localeCompare(b))) : item);
      if (payload.schema_version !== 2 || canonical(payload.binding) !== canonical(data.review_binding) || !validReviews(payload.reviews))
        throw new Error('Bu dosya aynı run, kanıt ve kural sürümüne ait değil veya etiketler geçersiz.');
      reviewSelections = payload.reviews;
      document.querySelectorAll('[data-review-event]').forEach(button => button.classList.toggle('selected', reviewSelections[button.dataset.reviewEvent]?.decision === button.dataset.reviewValue));
      persistReviews();
    }} catch (error) {{ updateReviewStatus(`İçe aktarılamadı: ${{error.message}}`); }}
    finally {{ importReview.value = ''; }}
  }};
  const clearReview = document.getElementById('clear-review');
  if (clearReview) clearReview.onclick = () => {{
    Object.keys(reviewSelections).forEach(key => delete reviewSelections[key]);
    try {{ localStorage.removeItem(reviewKey); }} catch (error) {{ /* In-memory clearing remains available. */ }}
    document.querySelectorAll('[data-review-event].selected').forEach(item => item.classList.remove('selected'));
    updateReviewStatus('İncelemeler temizlendi');
  }};
  const metricFilter = document.getElementById('metric-filter');
  const technicalFilter = document.getElementById('technical-rule-filter');
  const technicalState = document.getElementById('technical-rule-state');
  const filterTechnical = () => {{
    const query = technicalFilter.value.trim().toLocaleLowerCase('tr');
    let visible = 0;
    document.querySelectorAll('[data-technical-movement]').forEach(group => {{
      let count = 0;
      group.querySelectorAll('[data-technical-rule]').forEach(row => {{
        const matches = (!query || row.textContent.toLocaleLowerCase('tr').includes(query)) &&
          (!technicalState.value || row.dataset.technicalState === technicalState.value);
        row.hidden = !matches; if (matches) {{ count++; visible++; }}
      }});
      group.hidden = count === 0;
      if ((query || technicalState.value) && count) group.open = true;
    }});
    document.getElementById('technical-rule-filter-status').textContent = `${{visible}} kural-hareket satırı`;
  }};
  if (technicalFilter) {{ technicalFilter.addEventListener('input', filterTechnical); technicalState.addEventListener('change', filterTechnical); }}
  if (metricFilter) metricFilter.addEventListener('input', () => {{
    const query = metricFilter.value.trim().toLocaleLowerCase('tr');
    const section = document.getElementById('wholebody-diagnostics');
    let visible = 0;
    section.querySelectorAll('.wb-movement-block').forEach(block => {{
      let blockMatches = 0;
      block.querySelectorAll('.wb-m').forEach(cell => {{
        const searchable = (cell.dataset.metricSearch || cell.textContent).toLocaleLowerCase('tr');
        const matches = !query || searchable.includes(query);
        cell.hidden = !matches; if (matches) {{ blockMatches += 1; visible += 1; }}
      }});
      block.hidden = Boolean(query) && blockMatches === 0;
      if (query && blockMatches > 0) block.classList.add('open');
    }});
    document.getElementById('metric-filter-status').textContent = query ? `${{visible}} eşleşen ölçüm` : 'Tüm ölçümler gösteriliyor';
  }});
  videos.forEach((video,index) => {{
    if (video.readyState >= 1) setHealth(index, 'ready', `Hazır · ${{video.duration.toFixed(2)}} sn`); else video.load();
    prepareSeekableVideo(video, index);
  }});
  window.addEventListener('beforeunload', () => reviewVideoObjectUrls.forEach(url => URL.revokeObjectURL(url)));
  updateReviewStatus();
  update(0);
  {FIXATION_REVIEW_JS}
}})();
</script></body></html>
'''


def _movement_card(
    segment: dict[str, Any],
    movement: dict[str, Any],
    evidence: dict[str, Any] | None,
    fps: float,
    *, label_source: str | None = None, review_status: str = "unverified",
) -> str:
    evidence = evidence or {}
    start_sec = segment["start_frame"] / fps
    end_sec = segment["end_frame"] / fps
    source_label = "Elle işaret" if label_source == "manual" else "Çizelge etiketi"
    review_label = "İnceleme kaydı bağlı" if review_status == "verified" else "İnceleme onayı yok"
    anchors = "".join(
        f'<button type="button" class="anchor" data-seek="{frame / fps:.6f}" title="{source_label}; {review_label}; yeni otomatik öneri değildir">{source_label} · {_escape(phase)} · {frame / fps:.2f}s</button>'
        for phase, frame in segment["anchors"].items()
    )
    valid_ratio = evidence.get("body17_valid_ratio")
    reprojection = evidence.get("median_reprojection_error_px")
    cameras = evidence.get("median_used_cameras")
    return f'''<article class="movement" data-movement="{_escape(segment["movement_id"])}" data-start="{start_sec:.6f}">
      <div class="movement-top"><span class="movement-id">{_escape(segment["movement_id"])}</span><span>{start_sec:.2f}–{end_sec:.2f}s</span></div>
      <div class="movement-name">{_escape(movement["display_name"])}</div>
      <p>{source_label} · {review_label}</p>
      <div class="metrics"><span>Etikette beyan edilen güven <b>%{segment["confidence"] * 100:.0f}</b> (doğruluk oranı değil)</span><span>BODY-17 <b>{_percent(valid_ratio)}</b></span>
        <span>Reprojection <b>{_number(reprojection, " px")}</b></span><span>Kamera <b>{_number(cameras, "")}</b></span></div>
      <div class="anchors">{anchors}</div>
    </article>'''


def _wholebody_diagnostics_html(report: dict[str, Any] | None) -> tuple[str, str]:
    if report is None:
        return '<div class="stat"><span>WholeBody-133</span><b>Yok</b></div>', ""
    summary = report.get("summary", {})
    coverage = report.get("coverage", {})
    candidates = report.get("candidate_events", [])
    movements = report.get("movements", [])

    # --- Existing candidate list (kept for quick-filter) ---
    candidate_items = "".join(
        f'''<li class="candidate-row"><code>{_escape(item.get("movement_id"))} · {_escape(item.get("family"))}</code>
          <span>{_escape(item.get("metric_id"))} → {_escape(item.get("criterion_id", "eşlenmemiş"))}: {_number(item.get("value"), "")} · eşik farkı {_number(item.get("threshold_margin"), "")} · yalnız inceleme adayı</span>
          <button type="button" data-seek="{float(item.get("measurement_evidence", {}).get("anchor_time_sec", 0.0)):.6f}">Videoda aç</button></li>'''
        for item in candidates
    ) or "<li><span>WholeBody inceleme adayı bulunmadı.</span></li>"

    # --- NEW: per-movement all-metrics blocks ---
    movement_blocks = "".join(_wholebody_movement_block(movement) for movement in movements)

    coverage_ratio = float(coverage.get("measurement_coverage_ratio", 0.0))
    candidate_count = int(summary.get("review_candidate_count", 0))
    within_count = int(summary.get("within_screening_range_count", 0))
    metric_count = int(summary.get("metric_count", 0))
    measurement_table = _wholebody_measurement_table(report)
    stat = (
        '<div class="stat"><span>WholeBody-133 ölçüm</span>'
        f'<b>{metric_count} · {candidate_count} aday · %{coverage_ratio * 100:.0f}</b></div>'
    )
    section = f'''<section class="section" id="wholebody-diagnostics"><h2>WholeBody-133 hata inceleme adayları ve tüm ölçümler</h2>
      <div class="notice"><div>🔎</div><div><strong>Skor yok; her aday videoda doğrulanmalı.</strong>
      <p>Dirsek, bilek, omuz-kalça rotasyonu, baş yönü, hikite, yumruk, eşzaman, fixation, ağırlık aktarımı, trajectory
      ve daha fazlası ölçülür. Yeşil = eşik içi, kırmızı = aday, gri = ölçülemedi, mavi = yalnız tanılı.</p></div></div>
      <p style="margin-bottom:12px">{int(coverage.get("measurable_metric_count", 0))}/{int(coverage.get("thresholded_metric_count", 0))} ölçülebilir ·
      {within_count} eşik içi · {candidate_count} aday ·
      kapsama kapısı: {"geçti" if coverage.get("coverage_gate_passed") else "başarısız"} · Accuracy: hesaplanmadı.
      Hareket başlığına tıkla → metrikleri aç/kapa.</p>
      <div class="toolbar" style="margin-bottom:12px"><input id="metric-filter" type="search" placeholder="Metrik ara…" aria-label="Metrik ara"><span id="metric-filter-status" aria-live="polite">Tüm ölçümler gösteriliyor</span></div>
      {movement_blocks}
      <h2 style="margin-top:18px">Eşik aşan inceleme adayları</h2>
      <ul>{candidate_items}</ul>
      <h2 style="margin-top:20px">El, yumruk ve baş/yüz ölçüm matrisi</h2>
      <p>Yumruk kapalılığı 21 noktalı el geometrisinden hesaplanır. Baş/yüz yönü 68 yüz noktası ve omuz hattını kullanır; göz küresi takibi değildir.</p>
      {measurement_table}</section>'''
    return stat, section


def _wholebody_movement_block(movement: dict[str, Any]) -> str:
    """Render a collapsible block for one movement showing ALL its metrics."""
    metrics = movement.get("metrics", [])
    if not metrics:
        return ""
    candidate_count = sum(1 for m in metrics if m.get("screening_status") == "review_candidate")
    not_measurable_count = sum(1 for m in metrics if m.get("screening_status") == "not_measurable")
    pass_count = sum(1 for m in metrics if m.get("screening_status") == "within_screening_range")
    if candidate_count > 0:
        badge_class = "wb-badge-warn"
        badge_text = f"{candidate_count} aday"
    elif not_measurable_count > 0:
        badge_class = "wb-badge-warn"
        badge_text = f"{not_measurable_count} ölçülemedi"
    else:
        badge_class = "wb-badge-ok"
        badge_text = f"{pass_count} geçti"
    metric_cells = "".join(_wholebody_metric_cell(m) for m in metrics)
    anchor_time = 0.0
    evidence = metrics[0].get("measurement_evidence") if metrics else None
    if evidence:
        anchor_time = float(evidence.get("anchor_time_sec", 0.0))
    movement_id = _escape(movement.get("movement_id", ""))
    display_name = _escape(movement.get("display_name", ""))
    return f'''<article class="wb-movement-block" onclick="this.classList.toggle('open')">
      <div class="wb-movement-hdr">
        <div><span class="wb-mid">{movement_id}</span><span class="wb-mname">{display_name}</span></div>
        <div style="display:flex;gap:6px;align-items:center">
          <span class="wb-badge {badge_class}">{badge_text}</span>
          <button type="button" class="anchor" data-seek="{anchor_time:.6f}" onclick="event.stopPropagation()" style="font-size:11px;padding:4px 8px">Videoda aç</button>
        </div>
      </div>
      <div class="wb-collapse wb-metrics-grid">{metric_cells}</div>
    </article>'''


_CRITERION_LABELS: dict[str, str] = {
    "balance.torso_vertical": "Gövde dikliği",
    "stance.foot_direction": "Arka ayak yönü",
    "rotation.shoulder_hip": "Omuz-kalça rotasyonu",
    "gaze.direction": "Baş/bakış yönü",
    "technique.side": "Doğru taraf dominansı",
    "technique.hikite.position": "Hikite (geri çekiş)",
    "technique.hand.wrist_alignment": "Bilek-önkol hizası",
    "technique.hand.fist": "Yumruk kapanışı",
    "timing.hand_foot.simultaneity": "El-ayak eşzamanlılığı",
    "technique.fixation.stability": "Fixation kararlılığı",
    "stance.weight_transfer": "Ağırlık aktarımı",
    "technique.trajectory": "Hareket yolu verimliliği",
    "presentation.kinematics": "Tepe hızı",
    "stance.ap_seogi.span": "Ap seogi açıklığı",
    "stance.ap_seogi.front_knee": "Ap seogi ön diz",
    "stance.ap_gubi.span": "Apkubi açıklığı",
    "stance.ap_gubi.front_knee": "Apkubi ön diz",
    "technique.momtong_jireugi.height": "Yumruk bilek yüksekliği",
    "technique.momtong_jireugi.elbow": "Yumruk dirsek açısı",
    "technique.arae_makki.height": "Arae makki bilek yüksekliği",
    "technique.arae_makki.elbow": "Arae makki dirsek açısı",
    "technique.ap_chagi.knee_extension": "Ap chagi diz açılımı",
    "technique.ap_chagi.height": "Ap chagi yüksekliği",
    "technique.ap_chagi.rechamber": "Ap chagi geri çekme",
    "technique.ap_chagi.support_foot_pivot": "Destek ayak pivotu",
    "timing.kick_landing_punch.sequence": "Tekme-yumruk sırası",
}


def _wholebody_metric_cell(metric: dict[str, Any]) -> str:
    """Render a single metric cell inside the per-movement grid."""
    status = metric.get("screening_status", "")
    value = metric.get("value")
    unit = metric.get("unit", "")
    criterion_id = metric.get("criterion_id", "")
    screening_rule = metric.get("screening_rule")
    evidence = metric.get("measurement_evidence") or {}

    if status == "within_screening_range":
        css_class = "wb-ok"
        dot = "&#10003;"
    elif status == "review_candidate":
        css_class = "wb-cand"
        dot = "&#9888;"
    elif status == "not_measurable":
        css_class = "wb-nm"
        dot = "&mdash;"
    else:
        css_class = "wb-diag"
        dot = "&#8505;"

    label = _CRITERION_LABELS.get(criterion_id, criterion_id)
    operator = None if screening_rule is None else screening_rule.get("operator")
    # Same formatting path as the evidence events: booleans become Evet/Hayır,
    # abs_max/min/boolean expectations are written out instead of "—".
    value_text = "—" if value is None else format_measured_text(value, unit or None, operator=operator)
    if screening_rule is None:
        range_text = "yalnız tanılı"
    else:
        raw_limits = screening_rule.get("value")
        limits = raw_limits if isinstance(raw_limits, list) else [] if raw_limits is None else [raw_limits]
        range_text = format_expected_text(
            operator, limits, unit or None, expected_boolean=screening_rule.get("expected_boolean"),
        ).replace("Olması gereken: ", "eşik: ")

    sample_count = metric.get("sample_count")
    uncertainty = metric.get("uncertainty_95")
    scope = evidence.get("scope", "kanıt penceresi yok")
    detail_parts = [range_text, f"pencere: {scope}"]
    if sample_count is not None:
        detail_parts.append(f"örnek: {int(sample_count)}")
    if uncertainty is not None:
        detail_parts.append(f"%95 ±{float(uncertainty):.2f}")
    detail_text = " · ".join(part for part in detail_parts if part)
    seek = float(evidence.get("anchor_time_sec", 0.0))

    search_text = f"{label} {metric.get('metric_id', '')} {criterion_id}"
    return f'''<div class="wb-m {css_class}" data-metric-search="{_escape(search_text)}">
      <span class="wb-dot">{dot}</span>
      <span class="wb-m-name">{_escape(label)}</span>
      <span class="wb-m-val">{_escape(value_text)}</span>
      <span class="wb-m-range">{_escape(detail_text)} · <button type="button" class="anchor" data-seek="{seek:.6f}" style="padding:2px 6px">kanıta git</button></span>
    </div>'''


def _categorical_diagnostics_html(
    report: dict[str, Any] | None,
    fps: float,
) -> tuple[str, str]:
    if report is None:
        return '<div class="stat"><span>Hareket/duruş teşhisi</span><b>Yok</b></div>', ""
    if report.get("status") != "categorical_diagnostics_only":
        raise ScoringContractError("categorical diagnostics report status is invalid")
    summary = report.get("summary", {})
    checks = report.get("checks", [])
    if not isinstance(checks, list):
        raise ScoringContractError("categorical diagnostics checks must be a list")
    rows = "".join(_categorical_check_row(item, fps) for item in checks)
    mismatch_count = int(summary.get("mismatch_candidate_count", 0))
    stat = (
        '<div class="stat"><span>Yanlış hareket/duruş</span>'
        f'<b>{mismatch_count} aday · puan yok</b></div>'
    )
    section = f'''<section class="section"><h2>Yanlış hareket ve yanlış duruş teşhisi</h2>
      <div class="notice"><div>🧭</div><div><strong>Bu satırlar otomatik WT kesintisi değildir.</strong>
      <p>{_escape(report.get("interpretation", ""))}</p></div></div>
      <p style="margin-bottom:12px">{int(summary.get("check_count", 0))} kontrol · {mismatch_count} uyuşmazlık adayı ·
      {int(summary.get("consistent_count", 0))} beklenen profile uyumlu · {int(summary.get("ambiguous_count", 0))} belirsiz ·
      {int(summary.get("not_measurable_count", 0))} ölçülemedi · {int(summary.get("unsupported_count", 0))} desteklenmiyor.</p>
      <ul>{rows}</ul></section>'''
    return stat, section


def _categorical_check_row(check: dict[str, Any], fps: float) -> str:
    status = check.get("status", "unknown")
    status_labels = {
        "consistent": ("Beklenenle uyumlu", "diag-consistent"),
        "mismatch_candidate": ("Uyuşmazlık adayı", "diag-mismatch"),
        "ambiguous": ("Belirsiz", "diag-ambiguous"),
        "not_measurable": ("Ölçülemedi", ""),
        "unsupported": ("Desteklenmiyor", ""),
    }
    label, css_class = status_labels.get(status, (status, ""))
    evidence = check.get("evidence") or []
    details = "; ".join(
        f"{item.get('metric_id')}={_number(item.get('value'), '')} "
        f"(beklenen {_range_text(item.get('expected_range'))}, alternatif {_range_text(item.get('alternate_range'))})"
        for item in evidence
    ) or check.get("reason", "kanıt yok")
    seek = float(check.get("anchor_frame", 0)) / fps
    return f'''<li class="diag-row"><code>{_escape(check.get("movement_id"))} · {_escape(check.get("event_kind"))}</code>
      <span class="{css_class}">{_escape(label)}</span>
      <span>beklenen: {_escape(check.get("expected_label"))} · alternatif: {_escape(check.get("alternate_label"))}<br>{_escape(details)}</span>
      <button type="button" data-seek="{seek:.6f}">Kanıta git</button></li>'''


def _technical_conformance_html(
    report: dict[str, Any] | None,
    fps: float,
) -> tuple[str, str]:
    if report is None:
        return '<div class="stat"><span>Teknik uygunluk</span><b>Yok</b></div>', ""
    if report.get("status") != "technical_conformance_diagnostic_only":
        raise ScoringContractError("technical conformance report status is invalid")
    movements = report.get("movements")
    if not isinstance(movements, list):
        raise ScoringContractError("technical conformance movements must be a list")
    summary = report.get("summary", {})
    review_count = int(summary.get("review_required_count", 0))
    movement_count = int(summary.get("movement_count", 0))
    cards = "".join(_technical_movement_card(item, fps) for item in movements)
    stat = (
        '<div class="stat"><span>Teknik uygunluk</span>'
        f'<b>{review_count}/{movement_count} inceleme · puan yok</b></div>'
    )
    section = f'''<section class="section"><h2>M01–M06 hareket bazlı teknik uygunluk</h2>
      <div class="notice"><div>🧩</div><div><strong>Kimlik, teknik geometri ve kanıt kalitesi birlikte gösterilir.</strong>
      <p>{_escape(report.get("interpretation", ""))}</p></div></div>
      <p style="margin-bottom:12px">{movement_count} hareket · {int(summary.get("mismatch_candidate_count", 0))} hareket/duruş uyuşmazlığı ·
      {int(summary.get("review_candidate_count", 0))} teknik inceleme adayı · {int(summary.get("ambiguous_count", 0))} belirsiz ·
      {int(summary.get("consistent_within_measured_scope_count", 0))} ölçülen kapsamda uyumlu ·
      {int(summary.get("measurable_criterion_count", 0))}/{int(summary.get("expected_criterion_count", 0))} ölçüt ölçülebilir.</p>
      {cards}</section>'''
    return stat, section


def _technical_movement_card(movement: dict[str, Any], fps: float) -> str:
    status = movement.get("conformance_status", "unknown")
    status_labels = {
        "mismatch_candidate": ("Hareket/duruş uyuşmazlığı adayı", "wb-badge-warn"),
        "review_candidate": ("Teknik inceleme adayı", "wb-badge-warn"),
        "ambiguous": ("Belirsiz", "wb-badge-warn"),
        "consistent_within_measured_scope": ("Ölçülen kapsamda uyumlu", "wb-badge-ok"),
        "not_measurable": ("Ölçülemedi", "wb-badge-warn"),
    }
    status_label, badge_class = status_labels.get(status, (status, "wb-badge-warn"))
    coverage = movement.get("criterion_coverage") or {}
    confidence = float(movement.get("fused_evidence_confidence", 0.0))
    aspects = "".join(
        f'<span class="wb-badge {_technical_badge_class(item.get("status"))}">'
        f'{_escape(_technical_aspect_label(item.get("aspect_id")))}: '
        f'{_escape(_technical_status_label(item.get("status")))}</span>'
        for item in movement.get("aspects", [])
    )
    identities = "".join(
        f'''<li><code>{_escape(item.get("event_kind"))}</code><span>{_escape(_technical_status_label(item.get("status")))} ·
        beklenen {_escape(item.get("expected_label"))} · alternatif {_escape(item.get("alternate_label"))} ·
        birleşik güven %{float(item.get("fused_confidence", 0.0)) * 100:.0f}</span></li>'''
        for item in movement.get("identity_checks", [])
    ) or "<li><span>Hareket/duruş kimlik kontrolü yok.</span></li>"
    criteria = "".join(_technical_criterion_row(item) for item in movement.get("criteria", []))
    anchor_frame = int(movement.get("anchor_frame", 0))
    temporary = movement.get("temporary_technical_accuracy", {})
    temporary_text = "" if not temporary else (
        f'<p>Yeni geçici kurallar: {int(temporary.get("evaluated_count", 0))} değerlendirildi · '
        f'{int(temporary.get("candidate_count", 0))} puansız aday · '
        '<a href="#technical-accuracy-diagnostics" onclick="event.stopPropagation()">Kural ayrıntılarına git</a>. '
        'Yukarıdaki güven eski ölçüt katmanına aittir; geçici kurallara hakem güveni atanmamıştır.</p>'
    )
    return f'''<article class="wb-movement-block" onclick="this.classList.toggle('open')">
      <div class="wb-movement-hdr">
        <div><span class="wb-mid">{_escape(movement.get("movement_id"))}</span><span class="wb-mname">{_escape(movement.get("display_name"))}</span></div>
        <div style="display:flex;gap:6px;align-items:center"><span class="wb-badge {badge_class}">{_escape(status_label)}</span>
        <button type="button" class="anchor" data-seek="{anchor_frame / fps:.6f}" onclick="event.stopPropagation()">Kanıta git</button></div>
      </div>
      <p>Birleşik kanıt güveni %{confidence * 100:.0f} · ölçülebilir {int(coverage.get("measurable_count", 0))}/{int(coverage.get("expected_count", 0))} ·
      eşikle değerlendirilebilir {int(coverage.get("threshold_evaluable_count", 0))} · {_escape(_technical_reason_label(movement.get("reason")))}</p>
      {temporary_text}<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:10px">{aspects}</div>
      <div class="wb-collapse" style="margin-top:12px"><h3>Hareket ve duruş kimliği</h3><ul>{identities}</ul>
      <h3>Beklenen teknik ölçütler</h3><div class="wb-metrics-grid">{criteria}</div></div>
    </article>'''


def _technical_criterion_row(criterion: dict[str, Any]) -> str:
    status = criterion.get("status")
    confidence = criterion.get("evidence_confidence")
    confidence_text = "—" if confidence is None else f"%{float(confidence) * 100:.0f}"
    metrics = criterion.get("metrics") or []
    metric_text = "; ".join(
        f"{_escape(item.get('metric_id'))}={_number(item.get('value'), '')} {_escape(item.get('unit') or '')}"
        for item in metrics
    ) or "kanıt yok"
    return f'''<div class="wb-m {_technical_cell_class(status)}">
      <span class="wb-dot">{_technical_status_icon(status)}</span>
      <span class="wb-m-name">{_escape(_CRITERION_LABELS.get(criterion.get("criterion_id"), criterion.get("criterion_id")))}</span>
      <span class="wb-m-val">{_escape(_technical_status_label(status))}</span>
      <span class="wb-m-range">kanıt güveni {confidence_text} · {metric_text}</span>
    </div>'''


def _technical_status_label(status: Any) -> str:
    return {
        "consistent": "beklenenle uyumlu",
        "mismatch_candidate": "uyuşmazlık adayı",
        "review_candidate": "inceleme adayı",
        "ambiguous": "belirsiz",
        "boundary_uncertain": "sınır belirsiz",
        "within_screening_range": "eşik içinde",
        "consistent_within_measured_scope": "ölçülen kapsamda uyumlu",
        "measured_diagnostic_only": "ölçüldü, eşik yok",
        "not_measurable": "ölçülemedi",
        "unsupported": "desteklenmiyor",
    }.get(str(status), str(status))


def _technical_aspect_label(aspect_id: Any) -> str:
    return {
        "posture_and_stance": "Duruş ve postür",
        "technique_execution": "Teknik uygulama",
        "timing_and_control": "Zamanlama ve kontrol",
    }.get(str(aspect_id), str(aspect_id))


def _technical_reason_label(reason: Any) -> str:
    return {
        "inferred_technique_or_stance_identity_mismatch": "Hareket veya duruş kimliği uyuşmazlığı inceleme gerektiriyor.",
        "one_or_more_measured_criteria_outside_screening_range": "En az bir teknik ölçüt tarama aralığının dışında.",
        "identity_or_numeric_boundary_is_ambiguous": "Kimlik kanıtı veya sayısal sınır belirsiz.",
        "no_thresholded_criterion_was_evaluable": "Eşikle değerlendirilebilir teknik ölçüt yok.",
        "no_conflict_found_in_evaluable_screening_criteria": "Ölçülebilen tarama ölçütlerinde çelişki bulunmadı.",
        "movement_timeline_label_is_not_confirmed": "Hareket zaman çizelgesi etiketi doğrulanmış değil.",
        "timeline_human_review_unverified": "Hareket ve faz zamanları için bağlı insan incelemesi yok.",
    }.get(str(reason), str(reason))


def _technical_badge_class(status: Any) -> str:
    return "wb-badge-ok" if status in {"within_screening_range", "consistent"} else "wb-badge-warn"


def _technical_cell_class(status: Any) -> str:
    if status == "within_screening_range":
        return "wb-ok"
    if status == "review_candidate":
        return "wb-cand"
    if status in {"boundary_uncertain", "not_measurable"}:
        return "wb-nm"
    return "wb-diag"


def _technical_status_icon(status: Any) -> str:
    if status == "within_screening_range":
        return "&#10003;"
    if status == "review_candidate":
        return "&#9888;"
    if status == "boundary_uncertain":
        return "?"
    if status == "not_measurable":
        return "&mdash;"
    return "&#8505;"


def _technical_accuracy_html(report: dict[str, Any] | None) -> tuple[str, str]:
    if report is None:
        return "", ""
    summary = report.get("summary", {})
    candidates = int(summary.get("temporary_candidate_count", 0))
    rule_count = int(summary.get("rule_count", 0))
    stat = (
        '<div class="stat"><span>Teknik doğruluk envanteri</span>'
        f'<b>{rule_count}</b><small>{candidates} puansız aday</small></div>'
    )
    movement_rows: list[str] = []
    for movement in report.get("movements", []):
        item = movement.get("summary", {})
        movement_rows.append(
            "<tr>"
            f'<td>{_escape(movement.get("movement_id"))}</td>'
            f'<td>{_escape(movement.get("movement_label"))}</td>'
            f'<td>{int(item.get("applicable_rule_count", 0))}</td>'
            f'<td>{int(item.get("measured_rule_count", 0))}</td>'
            f'<td>{int(item.get("in_range_rule_count", 0))}</td>'
            f'<td>{int(item.get("temporary_candidate_count", 0))}</td>'
            f'<td>{int(item.get("blocked_count", 0))}</td>'
            f'<td>{int(item.get("unmeasurable_count", 0))}</td>'
            "</tr>"
        )
    table = "".join(movement_rows)
    details = "".join(_technical_rule_details(movement) for movement in report.get("movements", []))
    section = f'''<section class="section" id="technical-accuracy-diagnostics">
      <h2>Kapsamlı teknik doğruluk teşhisleri · puan yok</h2>
      <p>Geçici mühendislik eşikleri yalnız inceleme adayı üretir. Baş yönelimi gerçek göz bakışı değildir; M07–M18 mevcut videoda ölçülmüş sayılmaz.</p>
      <div class="metric-table-wrap"><table class="metric-table"><thead><tr>
        <th>Hareket</th><th>Kontrat</th><th>Uygulanır</th><th>Ölçüldü</th><th>Aralıkta</th><th>Puansız aday</th><th>Bloke</th><th>Ölçülemez</th>
      </tr></thead><tbody>{table}</tbody></table></div>
      <h3>Her kuralın ölçümü ve kararı</h3>
      <p>Aralıkta = yalnız geçici mühendislik eşiği içinde. Destek ölçümleri bağımsız hata üretmez; nedenleri son sütundadır. Tekrar eden ölçümlerin ana kontrolü belirtilir.</p>
      <div class="toolbar"><input id="technical-rule-filter" aria-label="Teknik kural ara" placeholder="Kural, hareket veya gerekçe ara">
      <select id="technical-rule-state" aria-label="Teknik kural durumu"><option value="">Tüm durumlar</option><option value="out_of_range">Puansız aday</option><option value="within_screening_range">Aralıkta</option><option value="boundary_uncertain">Sınır belirsiz</option><option value="measurement_only">Yalnız ölçüm</option><option value="unmeasurable">Ölçülemedi</option><option value="blocked_missing_reference">Referans eksik</option><option value="not_observable_with_current_pipeline">Gözlenemez</option><option value="not_applicable">Uygulanmaz</option></select>
      <span id="technical-rule-filter-status" aria-live="polite">Hareketi açarak tüm kuralları inceleyin</span></div>
      {details}
    </section>'''
    return stat, section


def _technical_rule_details(movement: dict[str, Any]) -> str:
    labels = {"out_of_range": "Puansız hata adayı", "within_screening_range": "Geçici aralıkta",
              "boundary_uncertain": "Sınır belirsiz", "measurement_only": "Yalnız ölçüm",
              "unmeasurable": "Ölçülemedi", "blocked_missing_reference": "Referans eksik",
              "not_observable_with_current_pipeline": "Gözlenemez", "not_applicable": "Uygulanmaz"}
    reasons = {"movement_not_present_in_timeline": "Bu hareket mevcut kayıtta yok.",
               "insufficient_valid_samples": "Yeterli geçerli örnek yok.",
               "required_landmark_group_quality_below_minimum": "Gerekli eklem kanıtı kalite sınırının altında.",
               "required_landmark_quality_below_minimum": "Okunan karelerde gerekli eklemlerden en az biri kalite sınırının altında.",
               "insufficient_valid_landmark_evidence": "Ölçüm için yeterli/geçerli eklem geometrisi yok.",
               "missing_athlete_local_direction_binding": "Oturuma bağlı sporcu yön referansı yok.",
               "no_contextual_screening_target": "Bu teknik için sayısal hedef henüz tanımlı değil.",
               "measurement_not_observable": "Mevcut pose hattından ölçülemez."}
    def value_text(value):
        if value is None:
            return "—"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return f"{value:.4g}"
        return str(value)

    rows = []
    for rule in movement.get("rules", []):
        evaluation = rule.get("evaluation")
        state = evaluation if evaluation in labels else rule.get("state")
        threshold = rule.get("threshold")
        expectation = value_text(rule.get("expected_boolean"))
        if threshold:
            expectation = f'{threshold["operator"]} {threshold["value"]} ± {threshold["uncertainty_band"]}'
        reason = rule.get("skip_or_block_reason") or rule.get("screening_exclusion_reason") or ""
        reason = reasons.get(reason, reason)
        context = rule.get("threshold_context") or ""
        cells = (rule.get("metric_id"), rule.get("rule_family"), value_text(rule.get("value")),
                 rule.get("unit"), expectation, context, labels.get(state, state), reason)
        rows.append(f'<tr data-technical-rule="{_escape(rule.get("rule_id"))}" data-technical-state="{_escape(state)}">' +
                    "".join(f'<td>{_escape(cell)}</td>' for cell in cells) + '</tr>')
    movement_id = _escape(movement.get("movement_id"))
    return f'''<details data-technical-movement="{movement_id}"><summary>{movement_id} · {_escape(movement.get("movement_label"))} · {len(rows)} kural</summary>
      <div class="metric-table-wrap"><table class="metric-table"><thead><tr><th>Kural</th><th>Aile</th><th>Ölçüm</th><th>Birim</th><th>Geçici beklenti</th><th>Teknik/duruş bağlamı</th><th>Karar</th><th>Neden / ana kontrol</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></details>'''


def _presentation_diagnostics_html(report: dict[str, Any] | None) -> tuple[str, str]:
    if report is None:
        return '<div class="stat"><span>Presentation proxy</span><b>Yok</b></div>', ""
    if report.get("status") != "presentation_diagnostic_only":
        raise ScoringContractError("Presentation diagnostics report status is invalid")
    components = report.get("components", {})
    requested = sum(int(item.get("requested_metric_count", 0)) for item in components.values())
    measurable = sum(int(item.get("measurable_metric_count", 0)) for item in components.values())
    cards = "".join(
        _presentation_component_card(component_id, component)
        for component_id, component in components.items()
    )
    stat = (
        '<div class="stat"><span>Presentation proxy</span>'
        f'<b>{measurable}/{requested} · skor yok</b></div>'
    )
    section = f'''<section class="section"><h2>Presentation kinematik göstergeleri</h2>
      <div class="notice"><div>⚡</div><div><strong>Hakem kalibrasyonu yok; toplam puan null.</strong>
      <p>{_escape(report.get("interpretation", ""))}</p></div></div>
      <div class="proxy-grid">{cards}</div></section>'''
    return stat, section


def _automatic_segmentation_html(
    report: dict[str, Any] | None,
    fps: float,
) -> tuple[str, str]:
    if report is None:
        return '<div class="stat"><span>Otomatik segment/faz</span><b>Yok</b></div>', ""
    summary = report.get("summary", {})
    comparison = report.get("reference_comparison", {})
    movement_rows = comparison.get("movements", [])
    if not isinstance(movement_rows, list):
        raise ScoringContractError("automatic segmentation comparison movements must be a list")
    proposals = {
        segment.get("movement_id"): segment
        for segment in report.get("segments", [])
        if isinstance(segment, dict)
    }
    rows = "".join(
        _automatic_segmentation_row(item, proposals.get(item.get("movement_id")), fps)
        for item in movement_rows
    ) or '<tr><td colspan="7">Karşılaştırılabilir otomatik segment bulunmadı.</td></tr>'
    selected = int(summary.get("selected_movement_count", 0))
    expected = int(summary.get("expected_movement_count", 0))
    if not movement_rows:
        return _unlabelled_segmentation_section(report, selected, expected, fps)
    anchor_mae = summary.get("phase_anchor_mae_frames")
    stat = (
        '<div class="stat"><span>Otomatik segment/faz</span>'
        f'<b>{selected}/{expected} · {_number(anchor_mae, " kare")}</b></div>'
    )
    section = f'''<section class="section" id="automatic-segmentation"><h2>Otomatik hareket ve faz sınırı karşılaştırması</h2>
      <div class="notice"><div>⏱</div><div><strong>Girdi zaman çizelgesi değiştirilmedi; farklar bağımsız doğruluk kanıtı değildir.</strong>
      <p>{_escape(report.get("interpretation", ""))}</p></div></div>
      <p style="margin-bottom:12px">{int(summary.get("detected_candidate_count", 0))} hareket kümesi bulundu; {selected}/{expected} hareket seçildi ·
      başlangıç ortalama mutlak farkı {_number(summary.get("start_boundary_mae_frames"), " kare")} · bitiş farkı {_number(summary.get("end_boundary_mae_frames"), " kare")} ·
      faz ankrajı farkı {_number(anchor_mae, " kare")} ({_number(comparison.get("summary", {}).get("phase_anchor_mae_sec"), " sn")}) ·
      en büyük faz farkı {_number(summary.get("phase_anchor_max_error_frames"), " kare")}.</p>
      <div class="metric-table-wrap"><table class="metric-table"><thead><tr><th>Hareket</th><th>Oto başlangıç</th><th>Referans başlangıç</th>
      <th>Başlangıç farkı</th><th>Oto fixation</th><th>Fixation farkı</th><th>Kanıt</th></tr></thead><tbody>{rows}</tbody></table></div>
    </section>'''
    return stat, section


def _unlabelled_segmentation_section(
    report: dict[str, Any], selected: int, expected: int, fps: float,
) -> tuple[str, str]:
    """A recording without hand labels has nothing to compare; show what was found."""
    rows = []
    presence = report.get("movement_presence", {})
    for movement_id, row in presence.items():
        if row.get("status") == "not_found":
            rows.append((movement_id, f'''<tr><td><code>{_escape(movement_id)}</code></td>
      <td colspan="4">Bulunamadı: yapılmamış olabilir ya da kayıt ondan sonra başlamış olabilir. Videoda kontrol edin.</td></tr>'''))
    for segment in report.get("segments", []):
        fixation = segment.get("anchors", {}).get("fixation")
        seek = float(segment["end_frame"] if fixation is None else fixation) / fps
        unclear = presence.get(segment["movement_id"], {}).get("status") == "unclear"
        label = _escape(segment["movement_id"]) + (" · yapılıp yapılmadığı belirsiz" if unclear else "") + (
            " · bitiş anı görülemedi" if (segment.get("end_moment") or {}).get("status") == "not_seen" else "")
        rows.append((segment["movement_id"],
            f'''<tr><td><code>{label}</code></td><td>{int(segment["start_frame"])}</td>
      <td>{int(segment["end_frame"])}</td><td>{"—" if fixation is None else int(fixation)}</td>
      <td><button type="button" data-seek="{seek:.6f}">Videoda göster</button></td></tr>'''
        ))
    # Movement ids sort in form order (M01 ... M18).
    body = "".join(row_html for _key, row_html in sorted(rows)) or '<tr><td colspan="5">Otomatik hareket bulunamadı.</td></tr>'
    stat = f'<div class="stat"><span>Otomatik bulunan hareket</span><b>{selected}/{expected}</b></div>'
    section = f'''<section class="section" id="automatic-segmentation"><h2>Otomatik bulunan hareketler</h2>
      <div class="notice"><div>⏱</div><div><strong>Bu kayıtta elle işaretlenmiş zaman çizelgesi yok; sınırlar otomatiktir.</strong>
      <p>{int(report.get("summary", {}).get("detected_candidate_count", 0))} hareket kümesi bulundu; {selected}/{expected} hareket seçildi.
      Hareketlerin kimliği sıraya göre verilir. Videoda kontrol edin.</p></div></div>
      <div class="metric-table-wrap"><table class="metric-table"><thead><tr><th>Hareket</th><th>Başlangıç karesi</th>
      <th>Bitiş karesi</th><th>Teknik bitişi</th><th>Video</th></tr></thead><tbody>{body}</tbody></table></div>
    </section>'''
    return stat, section


def _automatic_segmentation_row(
    comparison: dict[str, Any],
    proposal: dict[str, Any] | None,
    fps: float,
) -> str:
    movement_id = comparison.get("movement_id")
    if proposal is None or comparison.get("status") != "compared":
        return f'<tr><td><code>{_escape(movement_id)}</code></td><td colspan="6">Algılanmadı</td></tr>'
    start = comparison.get("start", {})
    fixation = comparison.get("phases", {}).get("fixation", {})
    fixation_frame = proposal.get("anchors", {}).get("fixation")
    seek = 0.0 if fixation_frame is None else float(fixation_frame) / fps
    fixation_delta = fixation.get("delta_frames")
    fixation_text = "—" if fixation_delta is None else f"{int(fixation_delta):+d} kare"
    fixation_frame_text = "—" if fixation_frame is None else str(int(fixation_frame))
    return f'''<tr><td><code>{_escape(movement_id)}</code></td>
      <td>{int(start.get("proposed_frame", 0))}</td><td>{int(start.get("reference_frame", 0))}</td>
      <td>{int(start.get("delta_frames", 0)):+d} kare</td>
      <td>{fixation_frame_text}</td><td>{fixation_text}</td>
      <td><button type="button" data-seek="{seek:.6f}">Oto fixation</button></td></tr>'''


def _presentation_component_card(component_id: str, component: dict[str, Any]) -> str:
    metric_rows = "".join(
        f'''<li><code>{_escape(metric_id)}</code><span>medyan {_number(metric.get("median"), "")} {_escape(metric.get("unit") or "")} ·
        IQR {_number(metric.get("interquartile_range"), "")} · n={int(metric.get("sample_count", 0))}</span></li>'''
        for metric_id, metric in component.get("metrics", {}).items()
    ) or "<li>Ölçüm yok.</li>"
    return f'''<article class="proxy-card"><h3>{_escape(component_id)}</h3><ul>{metric_rows}</ul></article>'''


def _range_text(value: Any) -> str:
    if not isinstance(value, list) or len(value) != 2:
        return "—"
    return f"{_number(value[0], '')}–{_number(value[1], '')}"
def _wholebody_measurement_table(report: dict[str, Any]) -> str:
    selected = {
        "fist_closure_ratio": "Yumruk kapalılığı",
        "wrist_forearm_alignment_deg": "Bilek–ön kol hizası",
        "head_torso_yaw_mismatch_deg": "Baş/yüz–gövde yön farkı",
        "executing_wrist_height_torso_ratio": "Teknik el yüksekliği",
        "executing_elbow_deg": "Uygulayan dirsek açısı",
        "reaction_hand_hip_distance_ratio": "Hikite–kalça mesafesi",
    }
    status_labels = {
        "within_screening_range": ("Tarama içinde", "ok"),
        "review_candidate": ("İnceleme adayı — puan yok", "review"),
        "not_measurable": ("Ölçülemedi", "missing"),
        "measured_diagnostic_only": ("Ölçüldü — eşik yok", "ok"),
    }
    rows: list[str] = []
    for movement in report.get("movements", []):
        movement_id = _escape(movement.get("movement_id"))
        for metric in movement.get("metrics", []):
            metric_id = metric.get("metric_id")
            if metric_id not in selected:
                continue
            status = str(metric.get("screening_status"))
            status_text, status_class = status_labels.get(status, (status, "missing"))
            if status == "not_measurable":
                evidence = metric.get("measurement_evidence") or {}
                sample_counts = evidence.get("required_joint_sample_counts") or {}
                missing = evidence.get("missing_required_joints") or []
                window_size = int(evidence.get("end_frame", 0)) - int(evidence.get("start_frame", 0)) + 1
                if missing:
                    details = ", ".join(
                        f"{label} {int(sample_counts.get(label, 0))}/{window_size}" for label in missing
                    )
                    status_text = f"Ölçülemedi · {details}"
            value = _number(metric.get("value"), f" {metric.get('unit', '')}".rstrip())
            rows.append(
                f"<tr><td><code>{movement_id}</code></td><td>{_escape(selected[metric_id])}</td>"
                f"<td>{_escape(value)}</td><td class=\"{status_class}\">{_escape(status_text)}</td></tr>"
            )
    body = "".join(rows) or '<tr><td colspan="4">Seçili WholeBody ölçümü bulunmadı.</td></tr>'
    return (
        '<div class="metric-table-wrap"><table class="metric-table"><thead><tr>'
        '<th>Hareket</th><th>Ölçüm</th><th>3B değer</th><th>Durum</th>'
        f"</tr></thead><tbody>{body}</tbody></table></div>"
    )


_REVIEW_TOOLBAR = (
    '<div class="toolbar" style="margin-bottom:10px"><label>İnceleyen adı/kodu '
    '<input id="reviewer-name" maxlength="120" autocomplete="off"></label>'
    '<button type="button" id="export-review">İnceleme kararlarını JSON indir</button>'
    '<label>İnceleme JSON yükle <input id="import-review" type="file" accept=".json,application/json"></label>'
    '<button type="button" id="clear-review">Kayıtlı incelemeleri temizle</button>'
    '<span id="review-status" aria-live="polite">Kayıtlı inceleme · 0 karar</span></div>'
)
_RULE_STATE_CLASSES = {
    "candidate": "wb-badge-bad", "deviation": "wb-badge-warn", "boundary": "wb-badge-warn", "conforms": "wb-badge-ok",
}


def _technique_rules_html(
    report: dict[str, Any], evidence: dict[str, Any], picture_urls: dict[str, str],
) -> tuple[str, str]:
    """Candidates first (one row per mistake), then every result of each movement."""
    summary, counts = report["summary"], report["summary"]["state_counts"]
    events = evidence.get("events", [])
    stat = (
        '<div class="stat"><span>Hata adayı olayı</span>'
        f'<b>{int(summary["candidate_group_count"])}</b><small>{int(summary["deviation_group_count"])} sapma · '
        f'{int(counts.get("boundary", 0))} sınırda · {int(counts.get("conforms", 0))} uygun</small></div>'
    )
    lists = {
        state: "".join(_rule_event_row(event) for event in events if event["event_kind"] == kind)
        for state, kind in EVENT_KINDS.items()
    }
    candidates = lists["candidate"] or "<li><span>Hata adayı bulunmadı. Bu, hatasız anlamına gelmez.</span></li>"
    extra = "".join(
        f'<h3 style="margin-top:20px">{title}</h3><p>{note}</p><ul class="decision-list">{lists[state]}</ul>'
        for state, title, note in (
            ("deviation", "Sapmalar", "Eğitim kaynağının doğru tarifinden açık ayrılık. Kaynak kesinti yazmıyor."),
            ("boundary", "Gözle bakılacaklar", "Ölçüm payı sınırı aştığı için sistem karar vermedi."),
        ) if lists[state]
    )
    shown = [section for section in report["sections"] if section["present"]]
    absent = [section["movement_id"] for section in report["sections"] if not section["present"]]
    blocks = "".join(_rule_section_block(section, picture_urls.get(section["movement_id"])) for section in shown)
    absent_text = f"<p>Kayıtta olmadığı için değerlendirilmeyenler: {_escape(', '.join(absent))}.</p>" if absent else ""
    sources = "".join(
        f"<li><code>{_escape(key)}</code> {_escape(source['title'])} ({_escape(source['date'])})</li>"
        for key, source in report["sources"].items()
    )
    section = f'''<section class="section"><h2>Teknik kural sonuçları</h2>
      <div class="notice"><div>🎯</div><div><strong>Ölçüm 3B, kamera çizimi yalnız görsel izdir.</strong>
      <p>{_escape(evidence.get("camera_overlay_warning", ""))} Ölçüm payları mühendislik tahminidir.</p></div></div>
      <p style="margin-bottom:12px">Katalog {_escape(report["catalogue"]["version"])} · {int(summary["rule_count"])} kural,
      {int(summary["deciding_rule_count"])} tanesi hata adayı, {int(summary["deviation_rule_count"])} tanesi yalnız
      sapma gösterebilir. Bu kayıtta {int(counts.get("deviation", 0))} sapma var;
      {int(counts.get("boundary", 0))} sonuç sınırda, {int(counts.get("conforms", 0))} uygun,
      {int(counts.get("measured_only", 0))} yalnız ölçüm, {int(counts.get("not_measurable", 0))} ölçülemedi.</p>
      {_REVIEW_TOOLBAR}
      <h3>Hata adayları</h3><ul class="decision-list">{candidates}</ul>{extra}
      <h3 style="margin-top:20px">Bütün sonuçlar</h3>{blocks}{absent_text}
      <details class="report-detail"><summary>Kaynak kodları<small>Tablolardaki harfler</small></summary>
      <ul style="padding:0 22px 18px 40px">{sources}</ul></details></section>'''
    return stat, section


def _rule_event_row(event: dict[str, Any]) -> str:
    explanation, window = event["user_explanation"], event.get("evidence_window")
    event_id = _escape(event["event_id"])
    seek = "" if window is None else (
        f'<button type="button" data-seek="{float(window["anchor_time_sec"]):.6f}">Videoda aç</button>'
    )
    if explanation.get("items"):
        body = "<br>".join(_escape(text) for text in (explanation["measured"], *explanation["items"]))
    else:
        body = f'''{_escape(explanation["measured"])} ·
      {_escape(explanation["expected"])}<br>{_escape(explanation["interval"])}<br>{_escape(explanation["comparison"])}
      <small class="decision-correction" style="display:block;margin-top:4px">{_escape(explanation["correction"])}</small>
      <small class="decision-meta">{_escape(explanation["source_note"])}</small>'''
    return f'''<li class="decision-row {_escape(event["display_color"])}">
      <code>{_escape(event["movement_id"])} · {_escape(event["display_label"])}</code>
      <span><b class="decision-title">{_escape(explanation["title"])}</b>{body}</span>
      <div>{seek}<div class="review-actions" style="margin-top:6px">
        <button type="button" data-review-event="{event_id}" data-review-value="confirmed">Doğru</button>
        <button type="button" data-review-event="{event_id}" data-review-value="rejected">Yanlış</button>
        <button type="button" data-review-event="{event_id}" data-review-value="uncertain">Belirsiz</button>
      </div></div></li>'''


def _rule_section_block(section: dict[str, Any], picture_url: str | None) -> str:
    order = list(STATE_LABELS)
    results = sorted(section["results"], key=lambda item: (order.index(item["state"]), item["rule_id"]))
    counts = {state: sum(item["state"] == state for item in results) for state in order}
    headline = " · ".join(
        f"{counts[state]} {label}"
        for state, label in (
            ("candidate", "hata adayı"), ("deviation", "sapma"), ("boundary", "sınırda"), ("conforms", "uygun"),
        )
        if counts[state]
    ) or "yalnız ölçüm"
    picture = "" if picture_url is None else (
        f'<a href="{_escape(picture_url)}" target="_blank" rel="noreferrer"><img src="{_escape(picture_url)}" '
        f'loading="lazy" style="max-width:100%;border-radius:6px" '
        f'alt="{_escape(section["movement_id"])} teknik bitiş karesi ve ölçümler"></a>'
    )
    rows = "".join(
        f'''<tr><td style="white-space:nowrap"><code>{_escape(item["rule_id"])}</code></td>
        <td><span class="wb-badge {_RULE_STATE_CLASSES.get(item["state"], "")}">{STATE_LABELS[item["state"]]}</span>
          <small style="display:block">{_escape(reason_label(item["reason"]))}</small></td>
        <td>{_escape(item["correct"])}</td><td>{_escape(item["measure_label"] or "—")}</td>
        <td style="white-space:nowrap">{_escape(format_value(item["value"], item["uncertainty"], item["unit"]))}</td>
        <td>{_escape(item["target"] or "—")}</td>
        <td>{_escape(item["source"])}<small style="display:block">{_escape(item["basis_label"])}</small></td></tr>'''
        for item in results
    )
    name = section["movement_label"]
    if section["movement_id"].startswith("M"):
        name = f"{section['movement_id']} · {name}"
    return f'''<details class="report-detail" data-rule-section="{_escape(section["movement_id"])}">
      <summary>{_escape(name)}<small>{_escape(headline)}</small></summary>
      <div style="padding:0 22px 22px">{picture}<div class="table-wrap"><table><thead><tr><th>Kural</th><th>Sonuç</th>
      <th>Kaynağın tanımı</th><th>Ölçüm</th><th>Değer</th><th>İstenen</th><th>Kaynak</th></tr></thead>
      <tbody>{rows}</tbody></table></div></div></details>'''


def _detail_section(title: str, section: str) -> str:
    if not section:
        return ""
    return (
        f'<details class="report-detail"><summary>{_escape(title)}'
        f'<small>Ayrıntıları aç</small></summary>{section}</details>'
    )


def _decision_evidence_html(
    decisions: dict[str, Any] | None,
    evidence: dict[str, Any] | None,
) -> tuple[str, str]:
    if decisions is None or evidence is None:
        return '<div class="stat"><span>Accuracy</span><b>Hesaplanmadı</b></div>', ""
    events = evidence.get("events", [])
    if not isinstance(events, list):
        raise ScoringContractError("decision evidence events must be a list")
    summary = evidence.get("summary", {})
    partial_total = decisions.get("observed_scope_provisional_deduction_total")
    groups: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        groups.setdefault(event.get("movement_id") or "Performans", []).append(event)
    rows = "".join(
        f'<details class="report-detail"><summary>{_escape(movement_id)}'
        f' · {len(group)} bulgu<small>Kararları incele</small></summary><ul class="decision-list">'
        + "".join(_decision_event_row(event) for event in group) + "</ul></details>"
        for movement_id, group in groups.items()
    )
    if not rows:
        rows = "<p>Görselleştirilebilir kaynak-bağlı karar bulunmadı.</p>"
    stat = (
        '<div class="stat"><span>Kaynak-bağlı kesinti adayı</span>'
        f'<b>{int(summary.get("confirmed_deduction_candidate_count", 0))} · -{_number(partial_total, "")}</b></div>'
    )
    if partial_total is None:
        stat = '<div class="stat"><span>Kesinti değerlendirmesi</span><b>Değerlendirilmedi</b></div>'
    section = f'''<section class="section"><h2>Kaynak-bağlı hata kanıtları</h2>
      <div class="notice"><div>🎯</div><div><strong>Ölçüm 3B, kamera çizimi yalnız görsel izdir.</strong>
      <p>{_escape(evidence.get("camera_overlay_warning", ""))} Kırmızı kesinti adayı, sarı sınır-belirsiz,
      gri ölçülemedi, yeşil kaynak aralığı içinde anlamına gelir.</p></div></div>
      <p style="margin-bottom:12px">{len(events)} bulgu · {int(summary.get("confirmed_deduction_candidate_count", 0))} kesinti adayı ·
      {int(summary.get("timeline_unverified_count", 0))} faz onayı bekleyen bulgu ·
      {int(summary.get("boundary_uncertain_count", 0))} sınır-belirsiz · {int(summary.get("not_measurable_count", 0))} ölçülemedi.
      Kararı videoda inceleyip kendi kontrolünü kaydedebilirsin.</p>
      {_REVIEW_TOOLBAR}
      <div>{rows}</div></section>'''
    return stat, section


def _decision_event_row(event: dict[str, Any]) -> str:
    measurement = event.get("measurement") or {}
    window = event.get("evidence_window") or {}
    explanation = event.get("user_explanation") or {}
    # One formatting path: the event already carries its measured/expected texts.
    value = explanation.get("measured")
    if not value:
        value = "—" if not measurement else format_measured_text(
            measurement.get("value"), measurement.get("unit"), operator=measurement.get("rule_operator")
        )
    interval = measurement.get("interval_95")
    interval_text = "—" if not interval else f"{_number(interval[0], '')}–{_number(interval[1], '')} {unit_label(measurement.get('unit'))}"
    limit_text = explanation.get("expected") or "—"
    for prefix in ("Olması gereken: ", "Olmasi gereken: "):
        limit_text = limit_text.removeprefix(prefix)
    deduction = event.get("deduction_points")
    deduction_text = "kesinti yok" if deduction is None else f"-{_number(deduction, '')}"
    event_id = _escape(event.get("event_id"))
    seek = float(window.get("anchor_time_sec", 0.0))
    source = event.get("source") or {}
    source_id = source.get("source_id") or source.get("source_ref") or "kaynak belirtilmedi"
    title = explanation.get("title") or event.get("description") or event.get("metric_id")
    description = event.get("description")
    description_html = "" if not description or description == title else f"{_escape(description)}<br>"
    notes = [explanation.get("phase_approval_note")]
    visual = event.get("visual_geometry") or {}
    if visual.get("visual_status"):
        notes.append(f"Kamera çizimi: {visual['visual_status']}.")
    notes.extend(f"Uyarı: {item}" for item in event.get("presentation_warnings") or [])
    notes_html = "".join(f'<small class="decision-note" style="display:block;margin-top:4px;color:var(--amber)">{_escape(note)}</small>' for note in notes if note)
    correction = explanation.get("correction")
    correction_html = "" if not correction else f'<small class="decision-correction" style="display:block;margin-top:4px">{_escape(correction)}</small>'
    return f'''<li class="decision-row {_escape(event.get("display_color", "gray"))}">
      <code>{_escape(event.get("movement_id") or "PERF")} · {_escape(event.get("display_label"))}</code>
      <span><b class="decision-title">{_escape(title)}</b>3B {_escape(value)} · beklenen: {_escape(limit_text)} ·
      %95 {_escape(interval_text)} · <b>{_escape(deduction_text)}</b><br>
      {description_html}{correction_html}{notes_html}<small class="decision-meta">{_escape(event.get("metric_id") or event.get("event_kind"))} · kaynak: {_escape(source_id)}</small></span>
      <div><button type="button" data-seek="{seek:.6f}">Videoda aç</button>
      <div class="review-actions" style="margin-top:6px">
        <button type="button" data-review-event="{event_id}" data-review-value="confirmed">Doğru</button>
        <button type="button" data-review-event="{event_id}" data-review-value="rejected">Yanlış</button>
        <button type="button" data-review-event="{event_id}" data-review-value="uncertain">Belirsiz</button>
      </div></div></li>'''


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _video_mime_type(source: str) -> str:
    path = source.partition("?")[0].lower()
    if path.endswith(".mp4"):
        return "video/mp4"
    if path.endswith(".webm"):
        return "video/webm"
    return "video/x-msvideo"


def _percent(value: Any) -> str:
    return "—" if value is None else f"%{float(value) * 100:.1f}"


def _number(value: Any, suffix: str) -> str:
    return "—" if value is None else f"{float(value):.2f}{suffix}"

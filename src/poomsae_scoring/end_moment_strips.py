"""Frame strips for labelling the end moment of each technique, and their comparison.

Scrubbing a video to one frame is slow and browsers do not seek frame-exactly. A strip
shows every frame of a short window around the finishing hand in both cameras, and the
reviewer clicks the first frame where the fist (or blocking forearm) has reached its
final place. The window is placed from the final strike (``execution``), not from the
automatic end moment, and the page never shows the automatic end moment, so a label can
be made without seeing it. A label is a human reading of the video, not authenticated
ground truth; the comparison is descriptive and never changes the automatic anchors.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
import html
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.frame_windows import frames_at_rate

from .contracts import ScoringContractError
from .fixation_validation import recording_binding
from .report_style import REPORT_CSS

PROTOCOL = "end-moment-strip-v1"
STATUSES = ("marked", "uncertain", "not_visible")
# The final strike peaks before the end: the window starts just before it and is long
# enough for the slowest end seen so far (18 frames from strike to end). Frames of a
# 60 fps recording; at another rate the strip lasts as long.
BEFORE_STRIKE = 4
WINDOW_FRAMES = 30
WRIST_JOINTS = {"left": 9, "right": 10}
ELBOW_JOINTS = {"left": 7, "right": 8}
CROP_PIXELS = 280
THUMB_PIXELS = 130


def strip_windows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """One window per automatically found movement, placed from its final strike."""
    count = int(report["frame_count"])
    fps = float(report["fps"])
    before, length = frames_at_rate(BEFORE_STRIKE, fps), frames_at_rate(WINDOW_FRAMES, fps)
    windows = []
    for segment in report["segments"]:
        anchors = segment.get("anchors", {})
        evidence = segment.get("phase_evidence", {})
        strike_phase = next((name for name in ("punch_execution", "execution") if anchors.get(name) is not None), None)
        side = (evidence.get(strike_phase) or {}).get("side") if strike_phase else None
        if side not in WRIST_JOINTS:
            last = (segment.get("technique_completion") or {}).get("last_hand") or ""
            side = last.removesuffix("_hand") if last.removesuffix("_hand") in WRIST_JOINTS else None
        if strike_phase is not None:
            first = int(anchors[strike_phase]) - before
            placed_from = strike_phase
        elif anchors.get("fixation") is not None:
            # No strike was found: the window can only be placed around the automatic end.
            first = int(anchors["fixation"]) - length // 2
            placed_from = "automatic_end_moment"
        else:
            continue
        first = max(0, min(first, count - length))
        windows.append({
            "movement_id": segment["movement_id"], "side": side, "placed_from": placed_from,
            "start_frame": first, "end_frame": min(count - 1, first + length - 1),
        })
    return windows


def strip_binding(report: dict[str, Any], windows: list[dict[str, Any]]) -> dict[str, Any]:
    recording = recording_binding(report)
    return {
        "protocol": PROTOCOL, "recording_id": recording["recording_id"], "frame_count": recording["frame_count"],
        "fps": recording["fps"], "video_sha256": recording["video_sha256"],
        "windows": [{key: window[key] for key in ("movement_id", "start_frame", "end_frame")} for window in windows],
    }


def wrist_track(keypoints_csv: Path, cameras: Iterable[str], frame_count: int) -> dict[str, np.ndarray]:
    """2D wrist and elbow positions per camera: [frame, joint(7..10), xy], NaN where unseen."""
    import pandas as pd

    table = pd.read_csv(keypoints_csv, usecols=["frame_idx", "camera_id", "joint_idx", "x", "y", "score"])
    table = table[table.joint_idx.isin([7, 8, 9, 10]) & (table.score >= 0.3)]
    tracks = {}
    for camera in cameras:
        rows = table[table.camera_id == camera]
        track = np.full((frame_count, 4, 2), np.nan)
        inside = rows.frame_idx.values < frame_count
        track[rows.frame_idx.values[inside], rows.joint_idx.values[inside] - 7] = rows[["x", "y"]].values[inside]
        tracks[camera] = track
    return tracks


def extract_strips(
    videos: Mapping[str, Path], tracks: Mapping[str, np.ndarray], windows: list[dict[str, Any]], output: Path,
) -> dict[str, dict[str, list[str]]]:
    """Write one crop per frame, camera and window; returns relative paths by movement and camera."""
    import cv2

    paths: dict[str, dict[str, list[str]]] = {window["movement_id"]: {} for window in windows}
    last = max((window["end_frame"] for window in windows), default=-1)
    for camera, video in videos.items():
        boxes = {window["movement_id"]: _crop_box(tracks[camera], window) for window in windows}
        capture = cv2.VideoCapture(str(video))
        try:
            # Read from the first frame on: seeking is not frame-exact in every container.
            for frame in range(last + 1):
                ok, image = capture.read()
                if not ok:
                    raise ScoringContractError(f"video {camera} ends before frame {frame}")
                for window in windows:
                    if not window["start_frame"] <= frame <= window["end_frame"]:
                        continue
                    movement, crop = window["movement_id"], image
                    if boxes[movement] is not None:  # otherwise the hand was not seen: whole frame
                        x, y, half = boxes[movement]
                        padded = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
                        crop = padded[y:y + 2 * half, x:x + 2 * half]
                    scale = CROP_PIXELS / max(crop.shape[:2])
                    thumb = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    name = f"{movement}/{camera}_{frame:06d}.jpg"
                    target = output / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(target), thumb, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                        raise ScoringContractError(f"could not write {target}")
                    paths[movement].setdefault(camera, []).append(name)
        finally:
            capture.release()
    return paths


def _crop_box(track: np.ndarray, window: dict[str, Any]) -> tuple[int, int, int] | None:
    """A fixed square (centre x, y, half size) that holds the hand through the window."""
    if window["side"] is None:
        return None
    part = track[window["start_frame"]:window["end_frame"] + 1]
    wrist, elbow = part[:, WRIST_JOINTS[window["side"]] - 7], part[:, ELBOW_JOINTS[window["side"]] - 7]
    seen = wrist[np.all(np.isfinite(wrist), axis=1)]
    if not len(seen):
        return None
    # 5-95 % of the positions: a single mislocated wrist must not widen the crop.
    low, high = np.percentile(seen, 5, axis=0), np.percentile(seen, 95, axis=0)
    reach = np.linalg.norm(wrist - elbow, axis=1)
    forearm = float(np.median(reach[np.isfinite(reach)])) if np.any(np.isfinite(reach)) else 0.0
    half = int(max(90.0, float(np.max(high - low)) / 2 + 0.6 * forearm))
    x, y = (low + high) / 2
    return max(0, int(x)), max(0, int(y)), half


def annotation_template(binding: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1, "kind": "end_moment_strip_annotation", "binding": deepcopy(binding),
        "reviewer": "", "annotation_round": "tur-1", "reviewed_at": "", "blinded_to_predictions": True,
        "movements": [],
    }


def validate_annotation(annotation: dict[str, Any], binding: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(annotation, dict) or set(annotation) != set(annotation_template(binding)):
        raise ScoringContractError("end-moment annotation fields are invalid")
    if annotation["schema_version"] != 1 or annotation["kind"] != "end_moment_strip_annotation":
        raise ScoringContractError("end-moment annotation kind or version is unsupported")
    # A label is a frame of the recording. A later detector version may place the strips a
    # few frames elsewhere; that must not void the human labels, so only the recording has
    # to match and every label is checked against the strip it was made on.
    own = annotation["binding"]
    if not isinstance(own, dict) or set(own) != set(binding) or any(own[key] != binding[key] for key in binding if key != "windows"):
        raise ScoringContractError("end-moment annotation belongs to another recording")
    for window in own["windows"] if isinstance(own["windows"], list) else [None]:
        if (not isinstance(window, dict) or set(window) != {"movement_id", "start_frame", "end_frame"}
                or not all(isinstance(window[key], int) and not isinstance(window[key], bool) for key in ("start_frame", "end_frame"))
                or not 0 <= window["start_frame"] <= window["end_frame"] < binding["frame_count"]):
            raise ScoringContractError("end-moment annotation strips are invalid")
    for key in ("reviewer", "annotation_round", "reviewed_at"):
        if not isinstance(annotation[key], str) or not annotation[key].strip():
            raise ScoringContractError(f"end-moment annotation requires {key}")
    if not isinstance(annotation["blinded_to_predictions"], bool):
        raise ScoringContractError("blinded_to_predictions must be boolean")
    windows = {window["movement_id"]: window for window in own["windows"]}
    seen = set()
    if not isinstance(annotation["movements"], list):
        raise ScoringContractError("end-moment annotation movements must be a list")
    for row in annotation["movements"]:
        if not isinstance(row, dict) or set(row) != {"movement_id", "status", "start_frame", "end_frame", "note"}:
            raise ScoringContractError("end-moment label fields are invalid")
        window = windows.get(row["movement_id"])
        if window is None or row["movement_id"] in seen:
            raise ScoringContractError("end-moment label names an unknown or repeated movement")
        seen.add(row["movement_id"])
        if row["status"] not in STATUSES or not isinstance(row["note"], str):
            raise ScoringContractError("end-moment label status or note is invalid")
        frames = (row["start_frame"], row["end_frame"])
        if row["status"] == "not_visible":
            if frames != (None, None):
                raise ScoringContractError("a not-visible label has no frames")
            continue
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in frames):
            raise ScoringContractError("end-moment label frames must be integers")
        if not window["start_frame"] <= frames[0] <= frames[1] <= window["end_frame"]:
            raise ScoringContractError("end-moment label lies outside its strip")
        if row["status"] == "marked" and frames[0] != frames[1]:
            raise ScoringContractError("a marked end moment is one frame; use uncertain for a range")
    return annotation


def compare_annotations(
    report: dict[str, Any], binding: dict[str, Any], annotations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Automatic end moment against each labelling round; never alters the anchors."""
    for annotation in annotations:
        validate_annotation(annotation, binding)
    pairs = {(a["reviewer"].strip().casefold(), a["annotation_round"].strip().casefold()) for a in annotations}
    if len(pairs) != len(annotations):
        raise ScoringContractError("reviewer and annotation round must form a unique pair")
    automatic = {segment["movement_id"]: (segment.get("anchors") or {}).get("fixation") for segment in report["segments"]}
    rounds = []
    for annotation in annotations:
        rows, errors = [], []
        for label in annotation["movements"]:
            auto = automatic.get(label["movement_id"])
            row = {"movement_id": label["movement_id"], "status": label["status"], "automatic_frame": auto,
                   "label_frames": None if label["start_frame"] is None else [label["start_frame"], label["end_frame"]]}
            if label["status"] != "not_visible" and auto is not None:
                # Inside an uncertain range is no disagreement; outside, the distance to it.
                low, high = label["start_frame"], label["end_frame"]
                signed = auto - high if auto > high else auto - low if auto < low else 0
                row["signed_error_frames"] = int(signed)
                errors.append(signed)
            rows.append(row)
        values = np.asarray(errors, dtype=float)
        rounds.append({
            "reviewer": annotation["reviewer"], "annotation_round": annotation["annotation_round"],
            "blinded_to_predictions": annotation["blinded_to_predictions"], "movements": rows,
            "summary": {
                "compared": int(values.size),
                "mean_signed_frames": None if not values.size else round(float(values.mean()), 3),
                "mae_frames": None if not values.size else round(float(np.abs(values).mean()), 3),
                "max_abs_frames": None if not values.size else int(np.abs(values).max()),
                "within_2_frames": None if not values.size else int((np.abs(values) <= 2).sum()),
            },
        })
    agreement = []
    for index, first in enumerate(annotations):
        for second in annotations[index + 1:]:
            by_id = {row["movement_id"]: row for row in second["movements"]}
            gaps = []
            for row in first["movements"]:
                other = by_id.get(row["movement_id"])
                if other is None or "not_visible" in (row["status"], other["status"]):
                    continue
                gap = max(0, max(row["start_frame"], other["start_frame"]) - min(row["end_frame"], other["end_frame"]))
                gaps.append(gap)
            same = first["reviewer"].strip().casefold() == second["reviewer"].strip().casefold()
            agreement.append({
                "rounds": [[first["reviewer"], first["annotation_round"]], [second["reviewer"], second["annotation_round"]]],
                "kind": "intra_rater_repeatability" if same else "inter_rater_agreement",
                "compared": len(gaps), "mean_gap_frames": None if not gaps else round(float(np.mean(gaps)), 3),
                "max_gap_frames": None if not gaps else int(max(gaps)),
            })
    return {
        "schema_version": 1, "status": "end_moment_label_comparison", "binding": binding,
        "rounds": rounds, "agreement": agreement, "accuracy_claim_allowed": False,
        "interpretation": (
            "Signed error is automatic minus label: positive means the automatic end moment is later. "
            "Labels are human readings of the video, not authenticated ground truth; one recording does "
            "not establish accuracy, and the comparison never changes the automatic anchors."
        ),
    }


def build_strip_html(binding: dict[str, Any], windows: list[dict[str, Any]], images: dict[str, dict[str, list[str]]]) -> str:
    """Labelling page. It holds no automatic end moment, only frames and their numbers."""
    cards = []
    for window in windows:
        movement = window["movement_id"]
        rows = []
        for camera, files in images[movement].items():
            cells = "".join(
                f'<button type="button" class="cell" data-movement="{html.escape(movement)}" data-frame="{frame}">'
                f'<img loading="lazy" src="strips/{html.escape(name)}" alt="{html.escape(camera)} kare {frame}"><span>{frame}</span></button>'
                for frame, name in zip(range(window["start_frame"], window["end_frame"] + 1), files, strict=True)
            )
            rows.append(f'<div class="strip" title="{html.escape(camera)}">{cells}</div>')
        large = "".join(f'<figure><img data-large="{html.escape(movement)}" data-camera="{html.escape(camera)}" alt="{html.escape(camera)}">'
                        f'<figcaption>{html.escape(camera)}</figcaption></figure>' for camera in images[movement])
        side = {"left": "sol el", "right": "sağ el"}.get(window["side"], "el bilinmiyor")
        cards.append(f'''<section class="section movement" data-movement-card="{html.escape(movement)}">
  <h2>{html.escape(movement)} <small>{side} · {window["start_frame"]}–{window["end_frame"]}. kare</small></h2>
  <div class="large">{large}<p><b data-viewed="{html.escape(movement)}"></b><br>
  <button type="button" data-step="-1" data-movement="{html.escape(movement)}">◀ önceki</button>
  <button type="button" data-step="1" data-movement="{html.escape(movement)}">sonraki ▶</button>
  <button type="button" data-play="{html.escape(movement)}">Yavaş oynat</button>
  <button type="button" data-pick="{html.escape(movement)}"><b>Bitiş bu kare</b></button></p></div>
  <div class="strips">{''.join(rows)}</div>
  <div class="sync-controls"><button type="button" data-status="uncertain" data-movement="{html.escape(movement)}">Seçimi belirsiz aralık yap</button>
  <button type="button" data-status="not_visible" data-movement="{html.escape(movement)}">Görünmüyor</button>
  <button type="button" data-status="clear" data-movement="{html.escape(movement)}">Temizle</button>
  <label>Not <input type="text" data-note="{html.escape(movement)}" maxlength="500"></label></div>
  <p class="choice" data-choice="{html.escape(movement)}" role="status">Seçilmedi.</p></section>''')
    data = json.dumps({"binding": binding}, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    return f'''<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TK3D — Bitiş anı işaretleme</title><style>{REPORT_CSS}
.strips{{overflow-x:auto;padding-bottom:4px}} .strip{{display:flex;gap:2px;width:max-content;margin-bottom:2px}}
.large{{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-bottom:8px}} .large figure{{margin:0}} .large img{{width:min(340px,44vw);height:auto;background:#111}} .cell{{border:3px solid transparent;padding:0;background:#111;position:relative;flex:0 0 auto;cursor:pointer}}
.cell img{{display:block;width:{THUMB_PIXELS}px;height:auto}} .cell span{{position:absolute;left:3px;top:2px;color:#ff0;font:600 13px monospace;text-shadow:0 0 3px #000}}
.cell.picked{{border-color:#16a34a}} .cell.range{{border-color:#f59e0b}} .cell.viewed{{outline:3px solid #2563eb;outline-offset:-3px}} .fields{{display:flex;gap:1rem;flex-wrap:wrap}}</style></head><body><main>
<header><h1>Bitiş anı işaretleme</h1>
<p>Her hareket için iki kameranın kareleri yan yana. <b>Tekniğin bittiği ilk kareyi</b> tıklayın: yumruk ya da bloklayan ön kol son yerine varmış,
artık ilerlemiyor ve bulanık değil. Alt alta duran iki kare aynı andır. Emin olmak için üstteki büyük görüntüde
◀ ▶ düğmeleriyle (ya da klavyede sağ/sol okla) kare kare ilerleyin. Emin değilseniz ilk olası kareyi tıklayın, son olası kareyi
<b>Shift</b> ile tıklayın; aralık belirsiz olarak kaydedilir. Sayfa otomatik sonucu göstermez.</p></header>
<section class="section"><div class="fields"><label>İnceleyen kodu <input id="reviewer" autocomplete="off"></label>
<label>İşaretleme turu <input id="round" value="tur-1" autocomplete="off"></label></div>
<label><input id="blinded" type="checkbox" checked> İşaretlerken otomatik sonucu veya önceki işaretlerimi görmedim.</label>
<p>Aynı kişi kaydı başka bir gün yeniden işaretleyebilir (tur-2): bu, işaretlemenin kendi tutarlılığını ölçer. Bu beyan kimlik doğrulaması değildir.</p>
<div class="sync-controls"><button id="export" type="button">İşaretleri JSON indir</button><label>JSON yükle <input id="import" type="file" accept="application/json,.json"></label></div>
<p id="status" role="status">Henüz işaret yok.</p></section>
{''.join(cards)}
</main><script id="strip-data" type="application/json">{data}</script><script>{STRIP_JS}</script></body></html>'''


STRIP_JS = r"""(() => {
  const binding = JSON.parse(document.getElementById('strip-data').textContent).binding;
  const $ = id => document.getElementById(id), one = (name, id) => document.querySelector(`[data-${name}="${CSS.escape(id)}"]`);
  const labels = {}, viewed = {}, timers = {};
  let current = binding.windows.length ? binding.windows[0].movement_id : null;
  const who = () => [$('reviewer').value.trim(), $('round').value.trim()];
  const storageKey = ([reviewer, round]) => `tk3d-end-moment:${binding.recording_id}:${binding.windows.map(w => w.movement_id + w.start_frame).join()}:${reviewer}:${round}`;
  let owner = who();
  const save = () => { try { localStorage.setItem(storageKey(owner), JSON.stringify(Object.values(labels))); } catch (error) { /* export still works */ } };
  const show = id => {
    const label = labels[id];
    document.querySelectorAll(`.cell[data-movement="${CSS.escape(id)}"]`).forEach(cell => {
      const frame = Number(cell.dataset.frame), inside = !!label && label.start_frame !== null && frame >= label.start_frame && frame <= label.end_frame;
      cell.classList.toggle('picked', inside && label.status === 'marked');
      cell.classList.toggle('range', inside && label.status === 'uncertain');
      cell.classList.toggle('viewed', frame === viewed[id]);
    });
    one('choice', id).textContent = !label ? 'Seçilmedi.' : label.status === 'not_visible' ? 'Görünmüyor.' : label.status === 'uncertain'
      ? `Belirsiz: ${label.start_frame}–${label.end_frame}. kare.` : `Bitiş: ${label.start_frame}. kare.`;
    const done = binding.windows.filter(w => labels[w.movement_id]).length;
    $('status').textContent = `${done}/${binding.windows.length} hareket işaretlendi.` + ($('reviewer').value.trim() ? '' : ' İndirmek için inceleyen kodunu yazın.');
  };
  const view = (id, frame) => {
    const span = binding.windows.find(w => w.movement_id === id);
    viewed[id] = Math.max(span.start_frame, Math.min(span.end_frame, frame)); current = id;
    const cells = document.querySelectorAll(`.cell[data-movement="${CSS.escape(id)}"][data-frame="${viewed[id]}"] img`);
    document.querySelectorAll(`[data-large="${CSS.escape(id)}"]`).forEach((image, index) => { image.src = cells[index].getAttribute('src'); });
    one('viewed', id).textContent = `${viewed[id]}. kare`; show(id);
  };
  const stop = id => { clearInterval(timers[id]); delete timers[id]; one('play', id).textContent = 'Yavaş oynat'; };
  const mark = (id, frame, extend) => {
    const label = labels[id], note = one('note', id).value;
    if (extend && label && label.start_frame !== null) labels[id] = {movement_id: id, status: 'uncertain', start_frame: Math.min(label.start_frame, frame), end_frame: Math.max(label.start_frame, frame), note};
    else labels[id] = {movement_id: id, status: 'marked', start_frame: frame, end_frame: frame, note};
    save(); view(id, frame);
  };
  document.querySelectorAll('.cell').forEach(cell => cell.addEventListener('click', event => { stop(cell.dataset.movement); mark(cell.dataset.movement, Number(cell.dataset.frame), event.shiftKey); }));
  document.querySelectorAll('[data-pick]').forEach(button => button.onclick = event => { stop(button.dataset.pick); mark(button.dataset.pick, viewed[button.dataset.pick], event.shiftKey); });
  document.querySelectorAll('[data-step]').forEach(button => button.onclick = () => { stop(button.dataset.movement); view(button.dataset.movement, viewed[button.dataset.movement] + Number(button.dataset.step)); });
  document.querySelectorAll('[data-play]').forEach(button => button.onclick = () => {
    const id = button.dataset.play, span = binding.windows.find(w => w.movement_id === id);
    if (timers[id]) { stop(id); return; }
    button.textContent = 'Durdur';
    timers[id] = setInterval(() => view(id, viewed[id] >= span.end_frame ? span.start_frame : viewed[id] + 1), 160);
  });
  document.addEventListener('keydown', event => {
    if (event.target.matches('input') || !current || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault(); stop(current); view(current, viewed[current] + (event.key === 'ArrowRight' ? 1 : -1));
  });
  document.querySelectorAll('[data-status]').forEach(button => button.onclick = () => {
    const id = button.dataset.movement, label = labels[id], note = one('note', id).value; current = id;
    if (button.dataset.status === 'clear') delete labels[id];
    else if (button.dataset.status === 'not_visible') labels[id] = {movement_id: id, status: 'not_visible', start_frame: null, end_frame: null, note};
    else if (label && label.start_frame !== null) labels[id] = {...label, status: 'uncertain', note};
    save(); show(id);
  });
  document.querySelectorAll('[data-note]').forEach(input => input.oninput = () => { if (labels[input.dataset.note]) { labels[input.dataset.note].note = input.value; save(); } });
  const load = rows => {
    Object.keys(labels).forEach(id => delete labels[id]);
    rows.forEach(row => { if (binding.windows.some(w => w.movement_id === row.movement_id)) labels[row.movement_id] = row; });
    binding.windows.forEach(w => { one('note', w.movement_id).value = labels[w.movement_id] ? labels[w.movement_id].note : ''; show(w.movement_id); });
  };
  const changeOwner = () => {
    const anonymous = !owner[0], previous = owner; owner = who();
    if (storageKey(owner) === storageKey(previous)) return;
    let saved = null; try { saved = JSON.parse(localStorage.getItem(storageKey(owner))); } catch (error) { saved = null; }
    // Labels made before a code was typed belong to whoever types it. Another reviewer or
    // round starts from its own saved labels, or empty: it must not see the previous ones.
    if (anonymous && Object.keys(labels).length) { try { localStorage.removeItem(storageKey(previous)); } catch (error) { /* ignore */ } save(); load(Object.values(labels)); }
    else load(saved || []);
  };
  $('reviewer').onchange = changeOwner; $('round').onchange = changeOwner;
  $('export').onclick = () => {
    changeOwner(); const [reviewer, round] = who();
    if (!reviewer || !round) { $('status').textContent = 'İnceleyen kodu ve tur gerekli.'; $('reviewer').focus(); return; }
    const payload = {schema_version: 1, kind: 'end_moment_strip_annotation', binding, reviewer, annotation_round: round,
      reviewed_at: new Date().toISOString(), blinded_to_predictions: $('blinded').checked,
      movements: binding.windows.filter(w => labels[w.movement_id]).map(w => labels[w.movement_id])};
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type: 'application/json'}));
    link.download = `bitis_anlari_${reviewer}_${round}.json`.replace(/[\\/:*?"<>|]/g, '_'); link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  $('import').onchange = async event => {
    const file = event.target.files[0]; if (!file) return;
    try {
      const payload = JSON.parse(await file.text());
      if (payload.kind !== 'end_moment_strip_annotation' || payload.binding.recording_id !== binding.recording_id) throw new Error('binding');
      $('reviewer').value = payload.reviewer; $('round').value = payload.annotation_round; owner = who();
      $('blinded').checked = !!payload.blinded_to_predictions; const inside = payload.movements.filter(row => row.start_frame === null || binding.windows.some(w => w.movement_id === row.movement_id && w.start_frame <= row.start_frame && row.end_frame <= w.end_frame));
      load(inside); save();
      if (inside.length < payload.movements.length) $('status').textContent += ` ${payload.movements.length - inside.length} işaret bu şeritlerin dışında kaldığı için yüklenmedi; ilk dosyanızı saklayın.`;
    } catch (error) { $('status').textContent = 'Dosya okunamadı ya da başka bir kayda ait.'; }
    event.target.value = '';
  };
  binding.windows.forEach(w => view(w.movement_id, w.start_frame));
  current = binding.windows.length ? binding.windows[0].movement_id : null;
})();"""

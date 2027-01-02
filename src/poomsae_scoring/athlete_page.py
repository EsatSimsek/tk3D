"""One plain page for the athlete: what to look at, movement by movement, without a project term.

Every point the system checks ends in exactly one of four answers: an error to look at, not
clear, no plain error seen, not measured. What was not measured is never shown as done well.
The page gives no points and no training advice; what is right comes from the rule's source.
It holds pictures of the athlete and stays with the run. It is not shown to an expert whose
independent review is still open.
"""

from __future__ import annotations

import base64
import re
from html import escape
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.poomsae_scoring.contracts import ScoringContractError, load_yaml_mapping
from src.poomsae_scoring.error_video import _load_observed_2d
from src.poomsae_scoring.rule_events import turn_label
from src.poomsae_scoring.rule_review import _read_frames
from src.poomsae_scoring.sequence_findings import FINDING_RULES

ANSWERS = ("error", "unclear", "clear", "unmeasured")
_ANSWER_OF_STATE = {"candidate": "error", "deviation": "error", "boundary": "unclear", "conforms": "clear", "measured_only": "clear"}
_SIDES_OF_OPERATOR = {"min": {"low"}, "max": {"high"}, "range": {"low", "high"}}
_DIRECTIONS = {"initial_left": "Başlangıca göre sola", "initial_right": "Başlangıca göre sağa", "initial_forward": "İleri", "initial_backward": "Geriye"}
_STANCES = {"ap_seogi": "ap-seogi (yürüyüş duruşu)", "ap_gubi": "ap-gubi (uzun duruş)"}
_TECHNIQUES = {"arae_makki": "arae-makki (alt blok)", "momtong_jireugi": "momtong jireugi (orta yumruk)", "ap_chagi": "ap-chagi (ön tekme)",
               "momtong_an_makki": "momtong an-makki (içe orta blok)", "eolgul_makki": "eolgul-makki (yüz bloğu)"}
_SIDES = {"left": "sol", "right": "sağ"}
_FEET = ((15, 17, 18, 19), (16, 20, 21, 22))
_REGIONS = {"lower": (tuple(range(11, 23)), 4 / 3), "upper": (tuple(range(13)), 1.0), "whole": (tuple(range(23)), 3 / 4)}
_LONG_SEC = 0.5  # a longer window is given as a span, a shorter one as its middle


def load_athlete_text(path: str | Path, catalogue: dict[str, Any], referee: dict[str, Any]) -> dict[str, Any]:
    """The page's wording; a rule that can flag something and has no plain words stops it."""
    text = load_yaml_mapping(Path(path), label="athlete text")
    if set(text) != {"schema_version", "rules", "findings", "reasons", "sources"} or text["schema_version"] != 1:
        raise ScoringContractError("athlete text has unknown or missing parts")
    limited = {rule["id"]: rule for rule in catalogue["rules"] if rule["check"]["limits"]}
    if set(text["rules"]) != set(limited):
        raise ScoringContractError(f"athlete text and rules with a limit differ: {sorted(set(text['rules']) ^ set(limited))}")
    for rule_id, words in text["rules"].items():
        if {"low", "high"} & set(words) != _SIDES_OF_OPERATOR[limited[rule_id]["check"]["operator"]] or words["picture"] not in _REGIONS:
            raise ScoringContractError(f"athlete text of {rule_id} does not fit its limit")
        words.setdefault("correct", referee["rules"][rule_id]["correct"])
        words["source"] = text["sources"][limited[rule_id]["basis"]]
    if set(text["findings"]) != set(FINDING_RULES):
        raise ScoringContractError(f"athlete text and findings differ: {sorted(set(text['findings']) ^ set(FINDING_RULES))}")
    return text


def answers_of(section: dict[str, Any], text: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Every result with a limit under exactly one answer."""
    result: dict[str, list[dict[str, Any]]] = {name: [] for name in ANSWERS}
    for row in section["results"]:
        if row["rule_id"] in text["rules"] and row["state"] != "not_in_recording":
            result[_ANSWER_OF_STATE.get(row["state"], "unmeasured")].append(row)
    return result


# --- wording ---------------------------------------------------------------------------


def _number(value: float, unit: str | None) -> str:
    form = {"deg": "{:.0f}°", "cm": "{:.0f} cm", "sec": "{:.1f} saniye", "foot_length": "{:.1f} ayak boyu"}.get(unit or "", "{:.0f}")
    return form.format(abs(value)).replace(".", ",")


def clock(frame: float, fps: float) -> str:
    seconds = round(frame / fps, 1)
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}".replace(".", ",")


def _name(movement_id: str) -> str:
    return {"READY": "Hazır duruş", "PERFORMANCE": "Bütün poomsae"}.get(movement_id) or f"{int(movement_id[1:])}. hareket"


def _names(movement_ids: list[str]) -> str:
    names = [_name(item) for item in movement_ids]
    if len(names) == 1:
        return names[0]
    return ", ".join(name.removesuffix(" hareket") for name in names[:-1]) + " ve " + names[-1]


def _description(movement: dict[str, Any]) -> str:
    lead, stance = movement["stance"].split("_", 1)
    techniques = [f"{_TECHNIQUES[item['technique_id']]}, {_SIDES[item['side']]} {'ayak' if item['technique_id'] == 'ap_chagi' else 'el'}"
                  for item in movement["techniques"] if item["technique_id"] in _TECHNIQUES]
    return f"{_DIRECTIONS[movement['direction']]}, {_SIDES[lead]} ayak önde {_STANCES[stance]}; {' ve '.join(techniques)}"


def _unique(items: Any) -> list[Any]:
    return list(dict.fromkeys(items))


def _seen(row: dict[str, Any], movement: dict[str, Any] | None, text: dict[str, Any]) -> str:
    if row["rule_id"] == "G-03" and movement is not None:
        lead = movement["stance"].split("_", 1)[0]
        other = "left" if lead == "right" else "right"
        return f"{_SIDES[lead].capitalize()} ayak önde olmalıydı; {_SIDES[other]} ayak önde."
    words = text["rules"][row["rule_id"]]
    low = row["operator"] == "min" or (row["operator"] == "range" and row["value"] < row["limits"][0])
    return words["low" if low else "high"].replace("{}", _number(row["value"], row["unit"]))


def _outside(row: dict[str, Any]) -> float:
    """How far outside its limit, in units of the row's own allowance."""
    low, high = row["interval"]
    beyond = {"min": row["limits"][0] - high, "max": low - row["limits"][0]}.get(row["operator"])
    if beyond is None:
        beyond = max(row["limits"][0] - high, low - row["limits"][1])
    return beyond / max(row["uncertainty"], 1e-9)


# --- pictures ---------------------------------------------------------------------------


def choose_camera(
    observed: dict[tuple[str, int, int], tuple[float, float, float]], cameras: list[str], frames: list[int], joints: list[int],
) -> str:
    """The camera that saw the measured points best; the first one on a tie."""
    def seen(camera: str) -> float:
        return float(np.mean([observed.get((camera, frame, joint), (0.0, 0.0, 0.0))[2] for frame in frames for joint in joints] or [0.0]))

    return max(cameras, key=lambda camera: (round(seen(camera), 3), -cameras.index(camera)))


def _cut(image: np.ndarray, points: dict[int, np.ndarray], region: str) -> bytes | None:
    joints, aspect = _REGIONS[region]
    shown = np.asarray([points[joint] for joint in joints if joint in points])
    if len(shown) < 3:
        return None
    rows, columns = image.shape[:2]
    low, high = shown.min(axis=0), shown.max(axis=0)
    size = (high - low) * 1.3
    height = min(max(size[1], size[0] / aspect, 40.0), rows, columns / aspect)
    half = np.asarray([height * aspect, height]) / 2.0
    # Inside the camera's picture: nothing is added around the athlete.
    centre = np.clip((low + high) / 2.0, half, np.asarray([columns, rows]) - half)
    left, top = (centre - half).astype(int)
    part = image[top:top + int(height), left:left + int(height * aspect)]
    out = 420 if region == "lower" else 520
    scale = out / part.shape[0]
    picture = cv2.resize(part, (int(out * aspect), out), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if region == "lower":
        for foot in _FEET:
            marks = np.asarray([(points[joint] - (left, top)) * scale for joint in foot if joint in points])
            if len(marks) >= 2:
                middle = marks.mean(axis=0)
                radius = int(np.linalg.norm(marks - middle, axis=1).max() + 14)
                for colour, width in (((255, 255, 255), 6), ((30, 90, 220), 3)):
                    cv2.circle(picture, tuple(map(int, middle)), radius, colour, width, cv2.LINE_AA)
    return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()


def _pictures(
    wanted: dict[int, tuple[list[int], list[int], str]], cameras: list[tuple[str, Path]], keypoints_2d: Path, chosen: str | None,
) -> dict[int, list[tuple[int, bytes]]]:
    """Per card the frames and JPEG pictures, all from the camera that saw its points best."""
    names = [name for name, _path in cameras]
    if chosen is not None and chosen not in names:
        raise ScoringContractError(f"bu kayıtta {chosen} adlı kamera yok; olanlar: {', '.join(names)}")
    frames = {frame for item, _joints, _region in wanted.values() for frame in item}
    joints = {joint for _frames, item, _region in wanted.values() for joint in item} | set(range(23))
    observed = _load_observed_2d(keypoints_2d, camera_ids=set(names), active_frames=frames, joint_indices=joints)
    camera_of = {key: chosen or choose_camera(observed, names, item, landmarks) for key, (item, landmarks, _region) in wanted.items()}
    images = {name: _read_frames(path, {frame for key, (item, _j, _r) in wanted.items() if camera_of[key] == name for frame in item})
              for name, path in cameras if name in camera_of.values()}
    result: dict[int, list[tuple[int, bytes]]] = {}
    for key, (item, _landmarks, region) in wanted.items():
        for frame in item:
            points = {joint: np.asarray(observed[camera_of[key], frame, joint][:2]) for joint in range(23) if (camera_of[key], frame, joint) in observed}
            picture = _cut(images[camera_of[key]][frame], points, region)
            if picture is not None:
                result.setdefault(key, []).append((frame, picture))
    return result


# --- the page ---------------------------------------------------------------------------


def _groups(report: dict[str, Any], order: list[str]) -> list[dict[str, Any]]:
    """One entry per mistake of a movement, its clearest result first, in the order of the form."""
    sections = {section["movement_id"]: section for section in report["sections"]}
    found = []
    for state, groups in (("candidate", report["candidate_groups"]), ("deviation", report["deviation_groups"])):
        for group in groups:
            rows = [row for row in sections[group["movement_id"]]["results"] if row["rule_id"] in group["rule_ids"] and row["state"] == state]
            found.append({"movement_id": group["movement_id"], "state": state, "rows": sorted(rows, key=_outside, reverse=True)})
    return sorted(found, key=lambda item: order.index(item["movement_id"]))


def build_athlete_page(
    report: dict[str, Any], timeline: dict[str, Any], spec: dict[str, Any], text: dict[str, Any], *,
    cameras: list[tuple[str, Path]] | None = None, keypoints_2d: Path | None = None, picture_camera: str | None = None,
    corrected_stances: dict[str, Any] | None = None, corrected_stance_pictures: Path | None = None,
) -> str:
    """The page as one self-contained HTML text. Without ``cameras`` it has no pictures.

    ``corrected_stances`` holds the computed examples of the run; only a drawn one is shown.
    """
    if report["movement_timeline_id"] != timeline["timeline_id"]:
        raise ScoringContractError("the rule results belong to another movement timeline")
    fps = float(timeline["fps"])
    movements = {movement["movement_id"]: movement for movement in spec["movements"]}
    order = ["READY", *movements, "PERFORMANCE"]
    sections = {section["movement_id"]: section for section in report["sections"]}
    findings = report.get("form_findings", [])
    errors = _groups(report, order)
    sure = [item for item in findings if item["state"] == "candidate"]
    checked = {name: answers_of(sections[name], text) for name in order}

    wanted: dict[int, tuple[list[int], list[int], str]] = {}
    if cameras and keypoints_2d is not None:
        for key, item in enumerate(errors):
            row = item["rows"][0]
            evidence = row["evidence"]
            if item["movement_id"] == "PERFORMANCE" or not evidence:
                continue
            frames = [(evidence["start_frame"] + evidence["end_frame"]) // 2]
            if row["rule_id"] == "SQ-03":  # a step shows only against the stance before it
                before = order[order.index(item["movement_id"]) - 1]
                frames = [sections[name]["fixation_frame"] for name in (before, item["movement_id"])]
            if all(frame is not None for frame in frames):
                wanted[key] = ([int(frame) for frame in frames], list(evidence["landmarks"]), text["rules"][row["rule_id"]]["picture"])
    pictures = _pictures(wanted, cameras, keypoints_2d, picture_camera) if wanted and cameras and keypoints_2d is not None else {}

    performed = [name for name in movements if sections[name]["present"]]
    left_out = {name for item in findings if item["kind"] == "left_out" for name in item["movement_ids"]}
    absent = [name for name in movements if not sections[name]["present"] and name not in left_out]
    flagged = {item["movement_id"] for item in errors} - {"READY", "PERFORMANCE"} | {name for item in sure for name in item["movement_ids"]}
    if flagged:
        short = f"{len(performed)} harekete bakıldı. {_names(sorted(flagged))}te hata gibi görünen bir şey var. Videodan kontrol et."
    elif errors:
        short = f"{len(performed)} harekete bakıldı. Hata gibi görünen bir şey var, aşağıda. Videodan kontrol et."
    else:
        short = f"{len(performed)} harekete bakıldı, açık bir hata görülmedi. Belli olmayan ve ölçülemeyen noktalar aşağıda."
    # A movement in doubt has a card; without a word here the page read as if nothing had been seen.
    doubted = {name: item["kind"] for item in findings if item["state"] != "candidate" for name in item["movement_ids"]}
    if doubted:
        short += f" {_names([name for name in order if name in doubted])} için belli olmayan bir şey var, aşağıda."
    numbers = [int(name[1:]) for name in absent]
    in_a_row = len(numbers) > 2 and numbers[-1] - numbers[0] == len(numbers) - 1
    missing = f"{numbers[0]}–{numbers[-1]}. hareketler" if in_a_row else _names(absent) if absent else ""
    gone = f"<p>{missing} bu kayıtta yok. Onlar için bir şey söylenemez.</p>" if absent else ""

    rows, points = [], []
    for name in order:
        answers = checked[name]
        if (name not in performed and name != "READY" and name != "PERFORMANCE") or not any(answers.values()):
            continue
        count = {key: len(_unique(text["rules"][row["rule_id"]]["looks_at"] for row in answers[key])) for key in ANSWERS}
        own_errors = sum(item["movement_id"] == name for item in errors) + sum(name in item["movement_ids"] for item in sure)
        lines = {"error": f"{own_errors} bakılacak hata" if own_errors else "",
                 "unclear": f"{count['unclear']} nokta belli değil, videoya bak" if count["unclear"] else "",
                 "clear": f"{count['clear']} noktada açık hata görülmedi" if count["clear"] else "",
                 "unmeasured": f"{count['unmeasured']} nokta ölçülemedi" if count["unmeasured"] else ""}
        if not (own_errors or count["unclear"] or count["clear"]):
            lines["unmeasured"] = "Ölçülemedi: bu hareket için bir şey söylenemez"
        shown = [(key, line) for key, line in lines.items() if line]
        if name in doubted:
            shown.insert(bool(own_errors), ("unclear", "Yapıldığı belli değil, videoya bak" if doubted[name] == "left_out" else "Belli olmayan bir şey görüldü, videoya bak"))
        rest = "".join(f"<li>{line}</li>" for _key, line in shown[1:])
        about = _description(movements[name]) if name in movements else ""
        rows.append(f"<li class=row><div><h3>{_name(name)}</h3><p class=about>{escape(about)}</p></div>"
                    f"<div><p class='main {shown[0][0]}'>{shown[0][1]}</p><ul class=rest>{rest}</ul></div></li>")
        points.append(_points(name, answers, sections[name], text, fps))
    examples = _example_blocks(corrected_stances, corrected_stance_pictures)
    cards = [_finding_card(item, text, fps) for item in findings] + _error_cards(errors, movements, text, fps, pictures, examples)
    marked = any("*" in item for item in points)
    files = ", ".join(_unique(Path(path).name for _camera, path in cameras or []))
    times = (f"<p>Süreler, sonuçların çıkarıldığı videonundur{f' ({escape(files)})' if files else ''}. Kesilmeden önceki asıl kayıtta ve "
             "duraklatmalı inceleme videosunda farklıdır.</p>")
    return _PAGE.format(
        style=_STYLE, short=escape(short), gone=gone, rows="".join(rows), points=("" if cards else times) + "".join(points),
        star="<p class=small>* Bu nokta güvenilir ölçülemiyor; hata olsa da kaçmış olabilir.</p>" if marked else "",
        cards=("<section><h2>Bakılacak yerler</h2><p>Her birini videoda verilen anda kendin kontrol et.</p>" + times + "".join(cards) + "</section>") if cards else "",
        face="Yüzünün görünebileceği resimler içerir; arkada başka biri de görünebilir. Paylaşırken buna dikkat et." if pictures or examples else "")


def _example_blocks(stances: dict[str, Any] | None, folder: Path | None) -> dict[tuple[str, str], str]:
    """The computed example of a stance, under the card of its error. Why one is missing is said in the review report."""
    blocks = {}
    for entry in (stances or {}).get("examples", []):
        if entry["status"] != "drawn" or folder is None:
            continue
        figures = "".join(
            f"<figure><img alt='{escape(picture['title'])}: ölçülen ve hesaplanmış duruş' "
            f"src='data:image/{'jpeg' if picture['file'].endswith('.jpg') else 'png'};base64,{base64.b64encode((folder / picture['file']).read_bytes()).decode()}'></figure>"
            for picture in entry["pictures"])
        first, *rest = entry["sentences"]
        blocks[entry["movement_id"], entry["rule_id"]] = (
            f"<section class=example><h4>{_name(entry['movement_id'])}: duruş ne kadar uzun olmalıydı?</h4><p class=key>{escape(entry['label'])}</p>"
            f"<p><b>{escape(first)}</b> {escape(rest[0])}</p><div class=views>{figures}</div>"
            + "".join(f"<p class=small>{escape(sentence)}</p>" for sentence in rest[1:]) + "</section>")
    return blocks


def _points(name: str, answers: dict[str, list[dict[str, Any]]], section: dict[str, Any], text: dict[str, Any], fps: float) -> str:
    def what(rows: list[dict[str, Any]], star: bool = False) -> str:
        return ", ".join(_unique(text["rules"][row["rule_id"]]["looks_at"] + ("*" if star and text["rules"][row["rule_id"]].get("weak") else "") for row in rows))

    parts = []
    # The leg is down again when the technique ends: what was read during the kick is looked at there.
    for at_kick, moment in ((True, "kick_frame"), (False, "fixation_frame")):
        rows = [row for row in answers["unclear"] if bool((row.get("evidence") or {}).get("at_kick")) == at_kick]
        if rows:
            frame = section.get(moment)
            parts.append(("unclear", "Belli değil" + ("" if frame is None else f", videoda {clock(frame, fps)} anına bak"), what(rows)))
    if any(row["reason"] == "body_turned" for row in answers["unclear"]):
        parts.append(("unclear", "Vücudun yönü", f"{turn_label(section['body_turned_deg'])}; bu yüzden duruş ya da kol hatası mı, yön hatası mı belli değil"))
    if answers["unmeasured"]:
        reasons: dict[str, list[dict[str, Any]]] = {}
        for row in answers["unmeasured"]:
            reasons.setdefault(text["reasons"].get(row["reason"], text["reasons"]["other"]), []).append(row)
        parts.append(("unmeasured", "Ölçülemedi", "; ".join(f"{what(rows)} ({reason})" for reason, rows in reasons.items())))
    if answers["clear"]:
        parts.append(("clear", "Açık hata görülmedi", what(answers["clear"], star=True)))
    if not parts:
        return ""
    return f"<section class=points><h3>{_name(name)}</h3><dl>" + "".join(
        f"<dt class={key}>{escape(title)}</dt><dd>{escape(words)}</dd>" for key, title, words in parts) + "</dl></section>"


def _finding_card(item: dict[str, Any], text: dict[str, Any], fps: float) -> str:
    words, sure = text["findings"][item["kind"]], item["state"] == "candidate"
    names = _names(item["movement_ids"])
    seen = words["instead" if "instead_of" in item else "sure" if sure else "unsure"].replace("{names}", names)
    seen = seen.replace("{other}", _name(item.get("instead_of") or item["movement_ids"][0]))
    return (f"<article class=card><h3>{escape(names)}{'' if sure else ': belli değil'}</h3><dl><dt>Ne görüldü</dt><dd>{escape(seen)}</dd>"
            f"<dt>Doğrusu</dt><dd>{escape(words['correct'])}</dd><dt>Videoda</dt><dd>{clock(item['start_frame'], fps)} – {clock(item['end_frame'], fps)} arası</dd></dl></article>")


def _error_cards(
    errors: list[dict[str, Any]], movements: dict[str, dict[str, Any]], text: dict[str, Any], fps: float, pictures: dict[int, list[tuple[int, bytes]]],
    examples: dict[tuple[str, str], str],
) -> list[str]:
    """The same mistake in several movements is said once, with every place it was seen.

    What was seen in the same movements at the same moments is on one card: a page with three
    cards for one arm at one instant reads like three mistakes to look for.
    """
    same: dict[tuple, list[tuple[int, dict[str, Any], str]]] = {}
    for key, item in enumerate(errors):
        seen = " ".join(_unique(_seen(row, movements.get(item["movement_id"]), text) for row in item["rows"]))
        alike = (item["state"], text["rules"][item["rows"][0]["rule_id"]]["looks_at"], re.sub(r"\d[\d,]*", "", seen))
        same.setdefault(alike, []).append((key, item, seen))
    together: dict[tuple, list[tuple[str, str, str]]] = {}  # per place: part of the body, words, pictures
    shown_examples: dict[tuple, list[str]] = {}
    for (state, _looks_at, _seen_text), members in same.items():
        first = members[0][1]["rows"][0]
        words, several = text["rules"][first["rule_id"]], len(members) > 1
        names = [_name(item["movement_id"]) for _key, item, _words in members]
        if len({seen for _key, _item, seen in members}) == 1:
            seen_html = escape(members[0][2])
        else:
            seen_html = "<br>".join(f"{name}: {escape(seen)}" for name, (_key, _item, seen) in zip(names, members, strict=True))
        moments = []
        for name, (_key, item, _words) in zip(names, members, strict=True):
            evidence = item["rows"][0]["evidence"]
            if not evidence:
                continue
            start, end = evidence["start_frame"], evidence["end_frame"]
            moment = f"{clock(start, fps)} – {clock(end, fps)} arası" if end - start > _LONG_SEC * fps else clock((start + end) / 2.0, fps)
            moments.append(f"{name}: {moment}" if several else moment)
        figures = []
        for name, (key, _item, _words) in zip(names, members, strict=True):
            shown = pictures.get(key, [])
            for position, (frame, picture) in enumerate(shown):
                label = (("Önceki hareketin sonu, ", "Bu hareketin sonu, ")[position] if len(shown) == 2 else f"{name}, ") + clock(frame, fps)
                figures.append(f"<figure><img alt='{escape(name)}, {label}' src='data:image/jpeg;base64,{base64.b64encode(picture).decode()}'>"
                               f"<figcaption>{label}</figcaption></figure>")
        widest = max((item["rows"][0] for _key, item, _words in members), key=lambda row: row["uncertainty"])
        allowance = (f"<dt>Yanılma payı</dt><dd>Ölçüm yaklaşık {_number(widest['uncertainty'], widest['unit'])} yanılabilir; buna rağmen sınırın dışında.</dd>"
                     if widest["unit"] in {"deg", "cm", "sec", "foot_length"} else "")
        when = f"<dt>Videoda</dt><dd>{'<br>'.join(moments)}</dd>" if moments else ""
        differs = "<p class=small>Kaynak bunu açıkça hata diye yazmıyor; doğru biçimden belirgin bir fark.</p>" if state == "deviation" else ""
        place = (_names([item["movement_id"] for _key, item, _words in members]), when)
        shown_examples.setdefault(place, []).extend(
            examples[key] for _key, item, _words in members for row in item["rows"] if (key := (item["movement_id"], row["rule_id"])) in examples)
        together.setdefault(place, []).append((words["part"], (
            f"<dt>Ne görüldü</dt><dd>{seen_html}</dd><dt>Doğrusu</dt><dd>{escape(words['correct'])} <small>Kaynak: {escape(words['source'])}.</small></dd>",
            allowance, differs), figures))
    cards = []
    for (names, when), items in together.items():
        figures = "".join(_unique(figure for _part, _words, own in items for figure in own))
        parts = _unique(part for part, _words, _own in items)
        if len(items) == 1:
            (seen, allowance, differs), = (words for _part, words, _own in items)
            body, after = f"<dl>{seen}{when}{allowance}</dl>", differs
        else:
            body, after = f"<div class=several><p>Aynı anda {len(items)} şey görüldü; tek bir hatanın sonucu olabilirler.</p><dl>{when}</dl>" + "".join(
                f"<h4>{escape(part[:1].upper() + part[1:])}</h4><dl>{seen}{allowance}</dl>{differs}" for part, (seen, allowance, differs), _own in items) + "</div>", ""
        cards.append(
            f"<article class=card><h3>{escape(names)}: {escape(', '.join(parts))}</h3>"
            + "<div class=body>" + (f"<div class=figures>{figures}</div>" if figures else "") + f"{body}</div>{after}{''.join(shown_examples[names, when])}</article>")
    return cards


_STYLE = """*{box-sizing:border-box}body{margin:0;background:#fff;color:#1c2529;font:17px/1.5 system-ui,'Segoe UI',Arial,sans-serif}main{max-width:760px;margin:auto;padding:20px 18px 40px}
h1{font-size:27px;line-height:1.2;margin:6px 0 12px;text-wrap:balance}h2{font-size:21px;margin:34px 0 8px}h3{font-size:17px;margin:0}p{margin:6px 0}ul,ol{list-style:none;padding:0;margin:0}dl{margin:0}dd{margin:0}
.first{background:#fff4d6;border:1px solid #d9b659;padding:10px 12px;border-radius:6px}.short{font-size:20px;font-weight:600;line-height:1.4}dt{font-size:14px;font-weight:650;color:#4d5b61;margin-top:9px}
small{color:#4d5b61;font-size:14px;display:block}.small,.about,.rest,figcaption{font-size:15px;color:#4d5b61}.key{font-size:15px;margin:6px 0 14px}.key li{margin:5px 0}
.error{color:#a5281b}.unclear{color:#7d5600}.clear{color:#1f6240}.unmeasured{color:#46525a}.main{font-weight:700;margin:0}
.row{border-top:1px solid #c9d2d5;padding:12px 0;display:grid;gap:4px}.about{margin:2px 0}.card{border:1px solid #c9d2d5;border-radius:8px;padding:14px;margin:14px 0}
.figures{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}figure{margin:0;flex:0 1 calc(50% - 4px);min-width:0}figure:only-child{flex-basis:320px}.body dl,.several{flex:1}h4{font-size:16px;margin:14px 0 0;padding-top:10px;border-top:1px solid #e1e7e9}img{width:100%;height:auto;display:block;border-radius:5px}figcaption{margin-top:3px}
.example .key{margin:2px 0 6px;color:#a04000;font-weight:600}.views{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}.views figure{flex:1 1 200px;width:auto;max-width:330px}
summary{cursor:pointer;font-size:21px;font-weight:700;margin:34px 0 8px;padding:6px 0}summary:focus-visible{outline:3px solid #346e91;outline-offset:3px}.points{border-top:1px solid #e1e7e9;padding:12px 0;font-size:16px}
footer{border-top:1px solid #c9d2d5;margin-top:30px;padding-top:10px;font-size:15px;color:#4d5b61}
@media(min-width:620px){.row{grid-template-columns:1.25fr 1fr;gap:20px}figure,figure:only-child{flex:0 0 auto;width:230px}.body{display:flex;gap:18px}.figures{flex:0 0 230px;align-content:flex-start}}
@media print{@page{size:A4;margin:14mm}body{font-size:11pt}main{max-width:none;padding:0}h1{font-size:19pt}h2,summary{font-size:14pt;margin:16pt 0 4pt;break-after:avoid}h3,dt{break-after:avoid}.card,.row,.first{break-inside:avoid}
.row{grid-template-columns:1.25fr 1fr;padding:6pt 0}figure,figure:only-child{flex:0 0 auto;width:50mm}.body{display:flex;gap:14px}.figures{flex:0 0 50mm;align-content:flex-start}.points{padding:5pt 0;font-size:10pt}.points dt{margin-top:4pt}small,dt,figcaption,.rest,.key,.about,.small,footer{font-size:9.5pt}
details::details-content{content-visibility:visible;block-size:auto}summary{list-style:none}*{print-color-adjust:exact}}"""

_PAGE = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex">
<title>Taegeuk 1 sonuç sayfası</title><style>{style}</style></head><body><main>
<header><h1>Taegeuk 1: videonda neler görüldü</h1><p class=first><b>Ön sonuç.</b> Bunu bir bilgisayar programı ölçtü, hiçbir uzman onaylamadı; yanılabilir.</p></header>
<section><h2>Kısaca</h2><p class=short>{short}</p>{gone}</section>
<section><h2>Hareket hareket</h2><ul class=key><li><b class=error>Bakılacak hata:</b> ölçüm sınırın açıkça dışında.</li>
<li><b class=unclear>Belli değil:</b> sınıra çok yakın, hareketin bittiği an belirsiz ya da vücut dönük; program karar veremedi.</li>
<li><b class=clear>Açık hata görülmedi:</b> büyük bir hata yok. Doğru yapıldığını göstermez; küçük hatalar görülmeyebilir.</li>
<li><b class=unmeasured>Ölçülemedi:</b> bakılamadı. İyi ya da kötü demek değildir.</li></ul><ol>{rows}</ol></section>
{cards}
<details id=points><summary>Hangi noktalara bakıldı</summary>{points}{star}
<p class=small>Hiç bakılmayanlar: kihap, nefes, ağırlığın ayaklara dağılımı, alan çizgisi. Kaynakların sınır vermediği ölçüler de bu sayfada yok.</p></details>
<footer><p>Bu sayfa puan vermez. {face}</p><p>Uzman değerlendirmesi bitmeden bu sayfa uzmana gösterilmez.</p></footer>
</main><script>(function(){{var d=document.getElementById('points'),open;addEventListener('beforeprint',function(){{open=d.open;d.open=true}});addEventListener('afterprint',function(){{d.open=open}})}})()</script></body></html>
"""

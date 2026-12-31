"""The athlete's page: every answer in its own place, plain words, and pictures made for the test only."""

from __future__ import annotations

import csv
import re
from copy import deepcopy
from html import unescape
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from src.poomsae_scoring import ScoringContractError, application
from src.poomsae_scoring.athlete_page import ANSWERS, answers_of, build_athlete_page, choose_camera, clock, load_athlete_text
from src.poomsae_scoring.sequence_findings import FINDING_RULES
from src.poomsae_scoring.technique_rules import load_technique_rules
from tests.ideal_athlete import ROOT, Ideal
from tests.test_rule_error_coverage import ERRORS

RULES = ROOT / "config" / "scoring" / "technique_rules"
CATALOGUE = load_technique_rules(RULES / "taegeuk_1_technique_rules_v1.yaml")
REFEREE = yaml.safe_load((RULES / "taegeuk_1_referee_text.yaml").read_text(encoding="utf-8"))
TEXT_PATH = RULES / "taegeuk_1_athlete_text.yaml"
TEXT = load_athlete_text(TEXT_PATH, CATALOGUE, REFEREE)
UNPLAIN = re.compile(r"\b[A-Z]{1,2}-\d\d\b|\bM\d\d\b|\bK-\d\d\b|fixation|reproj|BODY|landmark|segment|ankraj|kusursuz|başarı|%|http", re.IGNORECASE)


@pytest.fixture(scope="module")
def ideal() -> Ideal:
    return Ideal()


@pytest.fixture(scope="module")
def result(ideal: Ideal) -> tuple[dict[str, Any], dict[str, Any]]:
    """Short steps in M02 and M04, a short front stance in M05, and M03 without a clear end."""
    points = ideal.points.copy()
    for rule_id in ("AS-01", "AG-01"):
        ERRORS[rule_id][1](ideal, points)
    ideal.move_foot(points, ideal.whole("M04"), ideal.lead("M04"), forward=-1.3 * ideal.foot)
    timeline = deepcopy(ideal.timeline)
    timeline["segments"][2].update(end_moment="not_clear", label_status="ambiguous")
    kept, ideal.timeline = ideal.timeline, timeline
    try:
        return ideal.report(CATALOGUE, points), timeline
    finally:
        ideal.timeline = kept


def _words(page: str) -> str:
    body = re.sub(r"<style>.*?</style>|<script>.*?</script>|src='[^']*'", "", page, flags=re.S)
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", body)).split())


def _finding(kind: str, state: str, names: list[str]) -> dict[str, Any]:
    return {"kind": kind, "state": state, "movement_ids": names, "start_frame": 60, "end_frame": 150}


def test_every_limit_has_plain_words_and_a_missing_one_stops(tmp_path: Path) -> None:
    raw = yaml.safe_load(TEXT_PATH.read_text(encoding="utf-8"))
    spoken = [value for words in TEXT["rules"].values() for value in words.values() if isinstance(value, str)]
    spoken += [value for part in ("reasons", "sources") for value in TEXT[part].values()]
    spoken += [value for words in TEXT["findings"].values() for value in words.values()]
    assert not [value for value in spoken if UNPLAIN.search(value)]
    for change, match in (
        (lambda data: data["rules"].pop("AS-01"), "AS-01"),
        (lambda data: data["rules"]["AG-01"].pop("low"), "AG-01 does not fit"),
        (lambda data: data["findings"].pop("wrong_hand"), "wrong_hand"),
    ):
        data = deepcopy(raw)
        change(data)
        path = tmp_path / "text.yaml"
        path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        with pytest.raises(ScoringContractError, match=match):
            load_athlete_text(path, CATALOGUE, REFEREE)


def test_each_point_gets_one_answer_and_unmeasured_is_never_clear(result) -> None:
    report, _timeline = result
    for section in report["sections"]:
        answers = answers_of(section, TEXT)
        listed = [row["rule_id"] for name in ANSWERS for row in answers[name]]
        assert sorted(listed) == sorted(
            row["rule_id"] for row in section["results"] if row["limits"] and row["state"] != "not_in_recording")
        assert all(row["value"] is not None for row in answers["clear"])
        assert all(row["state"] not in {"conforms", "measured_only"} for row in answers["unmeasured"])


def test_the_page_speaks_plainly(ideal: Ideal, result) -> None:
    report, timeline = result
    page = build_athlete_page(report, timeline, ideal.spec, TEXT)
    words = _words(page)
    assert not UNPLAIN.search(words), UNPLAIN.search(words)
    assert "http" not in page and "src=" not in page
    assert "hiçbir uzman onaylamadı" in words and "puan vermez" in words and "uzmana gösterilmez" in words
    assert "2. ve 4. hareket: ayaklar" in words  # one card for the same mistake
    assert "5. hareket: ayaklar" in words and "Arkadaki topuktan öndeki ayağın ucuna kadar 4 ile 4,5 ayak boyu" in words
    # M03 has no clear end: nothing about it reads as done well.
    third = words[words.index("3. hareket Başlangıca göre sağa"):words.index("4. hareket Başlangıca göre sağa")]
    assert "nokta ölçülemedi" in third or "bir şey söylenemez" in third
    assert "hareketin bittiği an belli olmadığı için" in words
    assert "<details id=points>" in page and "beforeprint" in page  # closed on the screen, open on paper


def test_a_movement_nothing_was_measured_of_says_so(ideal: Ideal, result) -> None:
    report, timeline = deepcopy(result[0]), result[1]
    for row in next(section for section in report["sections"] if section["movement_id"] == "M09")["results"]:
        row.update(state="not_measurable", reason="end_moment_not_seen", value=None)
    words = _words(build_athlete_page(report, timeline, ideal.spec, TEXT))
    ninth = words[words.index("9. hareket Başlangıca"):words.index("10. hareket Başlangıca")]
    assert ninth.endswith("Ölçülemedi: bu hareket için bir şey söylenemez ") or "Ölçülemedi: bu hareket için bir şey söylenemez" in ninth
    assert "görülmedi" not in ninth


@pytest.mark.parametrize("kind", sorted(FINDING_RULES))
def test_what_was_left_out_or_done_wrongly_is_said_in_plain_words(ideal: Ideal, result, kind: str) -> None:
    report, timeline = deepcopy(result[0]), result[1]
    said = {}
    for state in ("candidate", "boundary"):
        report["form_findings"] = [_finding(kind, state, ["M11"])]
        said[state] = _words(build_athlete_page(report, timeline, ideal.spec, TEXT))
        assert not UNPLAIN.search(said[state])
        assert "0:01,0 – 0:02,5 arası" in said[state]
    assert "11. hareket: belli değil" in said["boundary"] and "11. hareket: belli değil" not in said["candidate"]
    assert "2., 4., 5. ve 11. harekette hata" in said["candidate"] and "2., 4. ve 5. harekette hata" in said["boundary"]


def test_a_movement_in_doubt_is_said_in_its_row_and_in_short(ideal: Ideal, result) -> None:
    """The card alone was there, while the page above it counted 18 movements and saw no clear mistake."""
    report, timeline = deepcopy(result[0]), result[1]
    report["form_findings"] = [_finding("left_out", "boundary", ["M08"]), _finding("wrong_hand", "boundary", ["M12"])]
    page = build_athlete_page(report, timeline, ideal.spec, TEXT)
    assert "8. ve 12. hareket için belli olmayan bir şey var" in _words(page)
    row = {number: re.search(rf"<li class=row><div><h3>{number}\. hareket</h3>.*?</ul></div></li>", page, re.S)[0] for number in (7, 8, 12)}
    assert "Yapıldığı belli değil" in row[8] and "Belli olmayan bir şey görüldü" in row[12] and "Yapıldığı" not in row[7] + row[12]


def test_the_page_says_which_video_its_times_are_of(ideal: Ideal, result) -> None:
    """A phone's own recording starts earlier than the cut the results come from."""
    report, timeline = deepcopy(result[0]), result[1]
    cameras = [(name, Path("videos") / f"{name}.mp4") for name in ("p1", "p2")]
    said = [_words(build_athlete_page(report, timeline, ideal.spec, TEXT, cameras=cameras))]
    report.update(candidate_groups=[], deviation_groups=[], form_findings=[])  # no card: the times below need it too
    said.append(_words(build_athlete_page(report, timeline, ideal.spec, TEXT, cameras=cameras)))
    assert all(words.count("(p1.mp4, p2.mp4)") == 1 and "Kesilmeden önceki" in words for words in said)


def test_a_movement_that_looks_like_the_one_before_is_said_both_ways(ideal: Ideal, result) -> None:
    report, timeline = deepcopy(result[0]), result[1]
    report["form_findings"] = [{**_finding("repeated", "boundary", ["M08"]), "instead_of": "M09"}]
    words = _words(build_athlete_page(report, timeline, ideal.spec, TEXT))
    assert "Ya 8. hareket iki kez yapıldı, 9. hareket atlandı ya da 9. hareket yanlış yöne yapıldı." in words and not UNPLAIN.search(words)


def test_what_was_seen_at_one_moment_is_on_one_card(ideal: Ideal, result) -> None:
    report, timeline = deepcopy(result[0]), result[1]
    once = build_athlete_page(report, timeline, ideal.spec, TEXT)
    before = _words(once)
    section = next(item for item in report["sections"] if item["movement_id"] == "M05")
    short, arm = (next(row for row in section["results"] if row["rule_id"] == name) for name in ("AG-01", "AM-05"))
    arm.update(state="candidate", evidence={**arm["evidence"], "start_frame": short["evidence"]["start_frame"], "end_frame": short["evidence"]["end_frame"]})
    report["candidate_groups"].append({"movement_id": "M05", "error_group": "arm_test", "rule_ids": ["AM-05"]})
    page = build_athlete_page(report, timeline, ideal.spec, TEXT)
    words = _words(page)
    assert page.count("<article class=card>") == once.count("<article class=card>")  # one more mistake, no new card
    assert "5. hareket: ayaklar, blok yapan kol" in words and "Aynı anda 2 şey görüldü" in words and "2 bakılacak hata" in words
    assert words.count("Ne görüldü") == before.count("Ne görüldü") + 1 and words.count("Videoda") == before.count("Videoda")
    arm["evidence"]["start_frame"] -= 60
    arm["evidence"]["end_frame"] -= 60
    assert "5. hareket: ayaklar, blok" not in _words(build_athlete_page(report, timeline, ideal.spec, TEXT))


def test_a_partial_recording_says_nothing_about_the_rest(ideal: Ideal, result) -> None:
    report, timeline = deepcopy(result[0]), result[1]
    for section in report["sections"][7:19]:
        section["present"] = False
        for row in section["results"]:
            row.update(state="not_in_recording", value=None)
    words = _words(build_athlete_page(report, timeline, ideal.spec, TEXT))
    assert "6 harekete bakıldı." in words and "7–18. hareketler bu kayıtta yok" in words and "12. hareket" not in words


def test_the_clock_counts_minutes_and_seconds() -> None:
    assert [clock(frame, 60.0) for frame in (0, 216, 3597, 3600, 4503)] == ["0:00,0", "0:03,6", "1:00,0", "1:00,0", "1:15,0"]


def _upright_phones(tmp_path: Path, frames: int, seen: dict[str, float]) -> tuple[list[tuple[str, Path]], Path]:
    """Two drawn upright recordings; ``seen`` is how well each camera saw every point."""
    cameras, table = [], tmp_path / "points.csv"
    body = {0: (270, 200), **{joint: (240 + 30 * (joint % 2), 330 + 25 * joint) for joint in range(1, 15)},
            15: (230, 800), 17: (200, 830), 18: (215, 835), 19: (245, 825), 16: (330, 800), 20: (300, 830), 21: (315, 835), 22: (345, 825)}
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_idx", "camera_id", "person_id", "joint_idx", "x", "y", "score", "valid"])
        for name, score in seen.items():
            path = tmp_path / f"{name}.avi"
            video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 60.0, (540, 960))
            image = np.full((960, 540, 3), 200 if name == "p1" else 90, dtype=np.uint8)
            for _frame in range(frames):
                video.write(image)
            video.release()
            cameras.append((name, path))
            for frame in range(0, frames):
                writer.writerows([frame, name, 1, joint, x, y, score, True] for joint, (x, y) in body.items())
    return cameras, table


def test_pictures_come_from_the_camera_that_saw_the_points(ideal: Ideal, result, tmp_path: Path) -> None:
    report, timeline = result
    first = next(item for item in report["candidate_groups"] if item["movement_id"] == "M05")
    report = {**report, "candidate_groups": [first], "deviation_groups": []}
    frames = next(item for item in timeline["segments"] if item["movement_id"] == "M05")["end_frame"] + 1
    cameras, table = _upright_phones(tmp_path, frames, {"p1": 0.5, "p2": 0.9})

    def shade(**changes: Any) -> float:
        page = build_athlete_page(report, timeline, ideal.spec, TEXT, cameras=cameras, keypoints_2d=table, **changes)
        import base64

        pictures = re.findall(r"data:image/jpeg;base64,([^']+)'", page)
        assert len(pictures) == 1 and "Yüzünün görünebileceği" in page
        image = cv2.imdecode(np.frombuffer(base64.b64decode(pictures[0]), np.uint8), cv2.IMREAD_COLOR)
        assert image.shape[1] / image.shape[0] == pytest.approx(4 / 3, abs=0.01)
        return float(np.median(image))

    assert shade() == pytest.approx(90, abs=4)  # p2 saw the feet better
    assert shade(picture_camera="p1") == pytest.approx(200, abs=4)
    with pytest.raises(ScoringContractError, match="p9 adlı kamera yok; olanlar: p1, p2"):
        shade(picture_camera="p9")
    observed = {("a", 5, 9): (1.0, 1.0, 0.8), ("b", 5, 9): (1.0, 1.0, 0.9), ("a", 5, 10): (1.0, 1.0, 0.8)}
    assert choose_camera(observed, ["a", "b"], [5], [9, 10]) == "a"  # b lost one of the two points


def test_a_page_that_cannot_be_written_does_not_fail_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def fails(*_args: Any) -> None:
        raise application.WorkflowError("stage failed with exit code 1.")

    assert application._write_athlete_page(fails, tmp_path) == {"status": "failed", "reason": "stage failed with exit code 1."}
    assert "SPORCU SAYFASI ÜRETİLEMEDİ" in capsys.readouterr().out
    assert application._write_athlete_page(lambda *_args: None, tmp_path) == {"status": "written", "reason": None}

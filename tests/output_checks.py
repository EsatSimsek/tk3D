"""What the files of a finished run say, compared with the rule report they were made from.

``test_the_whole_workflow_runs_from_the_points_to_the_page`` makes such a run anyway; these checks only read it.
They look at values, states and movements, never at sentences, so the wording of a page is free to change.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from html import unescape
from pathlib import Path
from typing import Any

import pytest
import yaml

# Written out here on purpose: a label that says something else than its state has to be seen.
STATE_WORDS = {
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


def check_run_outputs(run: Path) -> None:
    report = json.loads((run / "json" / "technique_rules_report.json").read_text(encoding="utf-8"))
    check_csv(report, run / "csv" / "technique_rules.csv")
    check_review_page(report, (run / "review" / "poomsae_scoring_review.html").read_text(encoding="utf-8"))
    check_summary(report, json.loads((run / "json" / "poomsae_scoring_summary.json").read_text(encoding="utf-8")))
    check_durations(run)


def check_csv(report: dict[str, Any], path: Path) -> None:
    """Every result is in the table once, with its own state, value, allowance and limits."""
    results = {(section["movement_id"], row["rule_id"]): row for section in report["sections"] for row in section["results"]}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = [row for row in csv.DictReader(stream) if (row["movement_id"], row["rule_id"]) in results]
    assert len(table) == len(results)
    for line in table:
        name = line["movement_id"], line["rule_id"]
        result = results.pop(name)  # a second row of the same result would stop here
        assert line["state"] == result["state"], name
        for key in ("value", "uncertainty"):
            assert (float(line[key]) if line[key] else None) == result[key], (name, key)
        limits = re.fullmatch(r"(-?[\d.e+]+)(?:-(-?[\d.e+]+))?", line["limits"])
        written = [] if limits is None else [float(item) for item in limits.groups() if item is not None]
        assert written == pytest.approx(result["limits"] or [], rel=1e-5), (name, "limits")


def numbers_in(text: str) -> list[tuple[float, float]]:
    """Every number of a Turkish text, each with half of its last digit."""
    found = re.findall(r"-?\d+(?:,\d+)?", text.replace("−", "-"))
    return [(float(item.replace(",", ".")), 0.5 * 10.0 ** -len(item.partition(",")[2])) for item in found]


def check_review_page(report: dict[str, Any], page: str) -> None:
    """Every result of a movement in the recording stands in that movement's table with its own state and value."""
    blocks = {name: body for name, body in re.findall(r'data-rule-section="(\w+)">(.*?)</table>', page, re.S)}
    present = {section["movement_id"]: section["results"] for section in report["sections"] if section["present"]}
    assert set(blocks) == set(present)
    for movement_id, results in present.items():
        rows = {}
        for line in re.findall(r"<tr>(.*?)</tr>", blocks[movement_id], re.S):
            cells = [unescape(cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", line, re.S)]
            if cells:  # rule, state, what is right, measure, value, target, source
                rows[re.sub(r"<[^>]+>", "", cells[0])] = re.search(r"<span[^>]*>(.*?)</span>", cells[1])[1], cells[4]
        assert set(rows) == {row["rule_id"] for row in results}, movement_id
        for row in results:
            word, shown = rows[row["rule_id"]]
            assert word == STATE_WORDS[row["state"]], (movement_id, row["rule_id"])
            wanted = [row[key] for key in ("value", "uncertainty") if row[key] is not None]
            written = numbers_in(shown)
            assert len(written) == len(wanted) and all(
                abs(number - value) <= half + 1e-9 for (number, half), value in zip(written, wanted, strict=True)
            ), (movement_id, row["rule_id"], shown, wanted)


def check_summary(report: dict[str, Any], summary: dict[str, Any]) -> None:
    """The counts of the summary are those of the results."""
    rows = [(section["movement_id"], row) for section in report["sections"] for row in section["results"]]
    counts = summary["results"]
    for state in ("boundary", "conforms", "measured_only", "not_measurable"):
        assert counts[f"technique_rule_{state}_count"] == sum(row["state"] == state for _name, row in rows), state
    for state in ("candidate", "deviation"):
        groups = {(name, row["error_group"]) for name, row in rows if row["state"] == state}
        assert counts[f"technique_rule_{state}_group_count"] == len(groups), state


def check_durations(run: Path) -> None:
    timeline = yaml.safe_load((run / "config" / "movement_timeline.yaml").read_text(encoding="utf-8"))
    seconds = [(item["end_frame"] - item["start_frame"] + 1) / timeline["fps"] for item in timeline["segments"]]
    report = json.loads((run / "json" / "presentation_diagnostics_report.json").read_text(encoding="utf-8"))
    shown = report["components"]["rhythm_and_tempo"]["metrics"]["movement_duration_sec"]
    assert [shown[key] for key in ("min", "median", "max")] == pytest.approx([min(seconds), statistics.median(seconds), max(seconds)])

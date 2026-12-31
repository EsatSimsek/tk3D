"""Splits the tests among several GitHub jobs and proves afterwards that every test ran exactly once.

As a pytest plugin it keeps the tests of one part and writes down what it found and what it ran:

    python -m pytest -p scripts.ci_test_parts --ci-part 1 --ci-parts 4 --ci-record outputs/ci/part-1.json

As a program it compares the records of all parts and fails when a test is missing, ran twice or did not pass:

    python scripts/ci_test_parts.py --parts 4 outputs/ci

Every part finds all tests itself and divides them by the same rule. Only the standard library is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Seconds a test file takes, measured on 31 December 2026; they only balance the parts. A file that is not
# listed counts as OTHER_TEST_SEC for each of its tests. A wrong or old number makes a part longer, nothing else.
FILE_SEC = {
    "test_rule_error_coverage.py": 1047, "test_technique_rules.py": 330, "test_phone_chain.py": 115, "test_four_phone_chain.py": 104,
    "test_scoring_chain.py": 93, "test_align_cameras.py": 82, "test_start_time_offsets.py": 76, "test_movement_phases.py": 63,
    "test_frame_windows.py": 56, "test_covered_wrist.py": 32, "test_covered_toe.py": 32, "test_sequence_findings.py": 27,
    "test_athlete_page.py": 17,
}  # fmt: skip
OTHER_TEST_SEC = 0.1
# Their tests share nothing that is slow to make, so they may be divided one by one; other files stay whole.
DIVIDED_FILES = {"test_rule_error_coverage.py", "test_technique_rules.py", "test_scoring_chain.py"}


def parts_of(tests: list[str], count: int) -> list[list[str]]:
    """``count`` lists that hold every test exactly once, about equally long. The same input gives the same lists."""
    if count < 1:
        raise ValueError("at least one part is needed")
    if len(set(tests)) != len(tests):
        raise ValueError("two tests have the same name")
    per_file = Counter(_file(test) for test in tests)
    groups: dict[str, list[str]] = {}
    for test in tests:
        groups.setdefault(test if _file(test) in DIVIDED_FILES else _file(test), []).append(test)

    def seconds(group: list[str]) -> float:
        name = _file(group[0])
        return len(group) * (FILE_SEC[name] / per_file[name] if name in FILE_SEC else OTHER_TEST_SEC)

    parts: list[list[str]] = [[] for _ in range(count)]
    filled = [0.0] * count
    for name, group in sorted(groups.items(), key=lambda item: (-seconds(item[1]), item[0])):
        shortest = filled.index(min(filled))
        parts[shortest] += group
        filled[shortest] += seconds(group)
    return parts


def _file(test: str) -> str:
    return test.split("::", 1)[0].rsplit("/", 1)[-1]


# As a pytest plugin


def pytest_addoption(parser) -> None:
    group = parser.getgroup("ci parts")
    group.addoption("--ci-part", type=int, help="Which part to run, from 1")
    group.addoption("--ci-parts", type=int, help="Into how many parts the tests are divided")
    group.addoption("--ci-record", type=Path, help="JSON file for the found and the finished tests")


def pytest_configure(config) -> None:
    part, count, record = (config.getoption(name) for name in ("--ci-part", "--ci-parts", "--ci-record"))
    if None in (part, count, record) or not 1 <= part <= count:
        import pytest

        raise pytest.UsageError("--ci-part, --ci-parts and --ci-record belong together, with 1 <= part <= parts")
    config.pluginmanager.register(_Part(part, count, record), "one-part-of-the-tests")


class _Part:
    def __init__(self, part: int, count: int, record: Path) -> None:
        self.part, self.count, self.record = part, count, record
        self.found: list[str] = []
        self.results: dict[str, str] = {}
        self.finished: Counter[str] = Counter()
        self.seconds: Counter[str] = Counter()

    def pytest_collection_modifyitems(self, config, items) -> None:
        self.found = sorted(item.nodeid for item in items)
        mine = set(parts_of(self.found, self.count)[self.part - 1])
        others = [item for item in items if item.nodeid not in mine]
        items[:] = [item for item in items if item.nodeid in mine]
        config.hook.pytest_deselected(items=others)

    def pytest_runtest_logreport(self, report) -> None:
        self.seconds[_file(report.nodeid)] += report.duration
        if report.when == "teardown":
            self.finished[report.nodeid] += 1
        if report.outcome != "passed" or report.nodeid not in self.results:
            self.results[report.nodeid] = report.outcome

    def pytest_sessionfinish(self, exitstatus) -> None:
        self.record.parent.mkdir(parents=True, exist_ok=True)
        self.record.write_text(json.dumps({
            "part": self.part, "parts": self.count, "exit_status": int(exitstatus), "found": self.found,
            "results": self.results, "times_finished": dict(self.finished),
            "seconds_per_file": {name: round(seconds, 1) for name, seconds in self.seconds.most_common()},
        }, ensure_ascii=False, indent=1), encoding="utf-8")  # fmt: skip


# As a program


def problems(records: list[dict], count: int) -> list[str]:
    """Everything that speaks against "all tests ran exactly once and none failed"; empty when nothing does."""
    found = []
    numbers = sorted(record["part"] for record in records)
    if numbers != list(range(1, count + 1)):
        found.append(f"records of the parts {numbers} instead of 1 to {count}")
    if any(record["parts"] != count for record in records):
        found.append("a part was made for another number of parts")
    found += [f"part {record['part']} ended with status {record['exit_status']}" for record in records if record["exit_status"] != 0]
    tests = {tuple(record["found"]) for record in records}
    if len(tests) != 1 or not all(tests):
        return [*found, "the parts did not find the same tests, or none"]
    wanted = Counter(next(iter(tests)))
    ran = Counter()
    for record in records:
        ran.update(record["times_finished"])
    for kind, difference in (("did not run", wanted - ran), ("ran more often than once", ran - wanted)):
        if difference:
            found.append(f"{sum(difference.values())} test(s) {kind}, for example {sorted(difference)[:3]}")
    failed = sorted(test for record in records for test, result in record["results"].items() if result not in ("passed", "skipped"))
    if failed:
        found.append(f"{len(failed)} test(s) failed, for example {failed[:3]}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Check that the parts together ran every test exactly once.")
    parser.add_argument("folder", type=Path, help="Folder with the records of all parts")
    parser.add_argument("--parts", type=int, required=True)
    args = parser.parse_args()
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.folder.rglob("part-*.json"))]
    results = Counter(result for record in records for result in record["results"].values())
    # As notices the numbers can be read on the page of the run and without signing in, unlike the log.
    for record in records:
        slowest = ", ".join(f"{name} {seconds:.0f} s" for name, seconds in list(record["seconds_per_file"].items())[:4])
        print(f"::notice title=part {record['part']}::{len(record['results'])} tests, {sum(record['seconds_per_file'].values()):.0f} s ({slowest})")
    print(f"::notice title=all parts::found {len(records[0]['found']) if records else 0}, ran {sum(results.values())}: {dict(results)}")
    wrong = problems(records, args.parts)
    for problem in wrong:
        print(f"::error title=test parts::{problem}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())

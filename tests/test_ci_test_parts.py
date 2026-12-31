"""The division of the tests on GitHub: nothing is lost, and a loss would be seen."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

from scripts import ci_already_tested, ci_test_parts

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8"))
JOBS = WORKFLOW["jobs"]


def _some_tests() -> list[str]:
    return [f"tests/test_{name}.py::test_{number}" for name in ("a", "b", "c", "d") for number in range(5)] + [
        f"tests/test_rule_error_coverage.py::test_rule[{number}]" for number in range(30)
    ]


@pytest.mark.parametrize("count", [1, 2, 4, 7])
def test_the_parts_hold_every_test_once_and_do_not_tear_files_apart(count) -> None:
    tests = _some_tests()
    parts = ci_test_parts.parts_of(tests, count)
    assert len(parts) == count and Counter(sum(parts, [])) == Counter(tests)
    assert parts == ci_test_parts.parts_of(tests, count), "every job must come to the same division"
    for name in "abcd":
        assert sum(any(f"test_{name}.py" in test for test in part) for part in parts) == 1
    if count == 4:
        assert all(any("rule_error" in test for test in part) for part in parts), "the slow file is shared out"
    with pytest.raises(ValueError, match="same name"):
        ci_test_parts.parts_of([*tests, tests[0]], count)


def _records(count: int = 3) -> list[dict]:
    tests = sorted(_some_tests())
    return [{"part": number + 1, "parts": count, "exit_status": 0, "found": tests, "seconds_per_file": {},
             "results": dict.fromkeys(part, "passed"), "times_finished": dict.fromkeys(part, 1)}
            for number, part in enumerate(ci_test_parts.parts_of(tests, count))]  # fmt: skip


def test_complete_records_have_no_problem() -> None:
    records = _records()
    records[0]["results"][next(iter(records[0]["results"]))] = "skipped"  # a test may skip itself, but it is there
    assert ci_test_parts.problems(records, 3) == []


def _without_one(records: list[dict]) -> None:
    records[1]["times_finished"].popitem()


def _one_twice(records: list[dict]) -> None:
    records[0]["times_finished"][next(iter(records[1]["times_finished"]))] = 1


def _found_less(records: list[dict]) -> None:
    records[2]["found"] = records[2]["found"][:-1]


def _found_nothing(records: list[dict]) -> None:
    for record in records:
        record |= {"found": [], "results": {}, "times_finished": {}}


def _failed(records: list[dict]) -> None:
    records[0]["results"][next(iter(records[0]["results"]))] = "failed"


@pytest.mark.parametrize(
    ("harm", "told"),
    [
        (lambda records: records.pop(), "records of the parts .1, 2. instead of 1 to 3"),
        (lambda records: records.append(records[0]), "records of the parts .1, 1, 2, 3."),
        (lambda records: records.clear(), "records of the parts .. instead"),
        (lambda records: records[1].update(parts=4), "another number of parts"),
        (lambda records: records[1].update(exit_status=1), "part 2 ended with status 1"),
        (_without_one, "1 test.s. did not run"),
        (_one_twice, "1 test.s. ran more often than once"),
        (_found_less, "did not find the same tests"),
        (_found_nothing, "did not find the same tests, or none"),
        (_failed, "1 test.s. failed"),
    ],
)
def test_every_kind_of_loss_is_a_problem(harm, told) -> None:
    records = _records()
    harm(records)
    assert any(re.search(told, problem) for problem in ci_test_parts.problems(records, 3))


def test_real_pytest_runs_of_all_parts_are_accepted_and_one_less_is_refused(tmp_path) -> None:
    (tmp_path / "checks").mkdir()
    for name in ("one", "two", "three"):
        (tmp_path / "checks" / f"test_{name}.py").write_text(
            "import pytest\n@pytest.mark.parametrize('sign', ['ü [x] y', 'a/b::c', ''])\ndef test_sign(sign): pass\n"
            "def test_not_here(): pytest.skip('no data')\n", encoding="utf-8")  # fmt: skip
    environment, checks, folder = {**os.environ, "PYTHONUTF8": "1"}, str(tmp_path / "checks"), tmp_path / "records"

    def run(*command: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, *command], cwd=ROOT, env=environment, capture_output=True, text=True, encoding="utf-8")

    for part in ("1", "2"):
        done = run("-m", "pytest", "-q", "-c", "pyproject.toml", "-p", "no:cacheprovider", "-p", "scripts.ci_test_parts", "--ci-part", part, "--ci-parts", "2",
                   "--ci-record", str(folder / f"part-{part}.json"), checks)  # fmt: skip
        assert done.returncode == 0, done.stdout + done.stderr
        assert "deselected" in done.stdout
    check = (str(ROOT / "scripts" / "ci_test_parts.py"), "--parts", "2", str(folder))
    complete = run(*check)
    assert complete.returncode == 0 and "found 12, ran 12: {'passed': 9, 'skipped': 3}" in complete.stdout, complete.stdout
    (folder / "part-2.json").unlink()
    assert run(*check).returncode == 1
    assert run("-m", "pytest", "-c", "pyproject.toml", "-p", "scripts.ci_test_parts", checks).returncode == 4, "no part named is an error, not all or nothing"


# The workflow file


def _commands(job: str) -> str:
    return "\n".join(step.get("run", "") for step in JOBS[job]["steps"])


def test_the_workflow_starts_and_checks_the_same_number_of_parts() -> None:
    count = int(WORKFLOW["env"]["TEST_PARTS"])
    assert JOBS["parts"]["strategy"] == {"fail-fast": False, "matrix": {"part": list(range(1, count + 1))}}
    assert "--ci-parts $env:TEST_PARTS" in _commands("parts") and '--parts "$TEST_PARTS"' in _commands("pytest")


def test_no_check_was_lost_when_the_job_was_divided() -> None:
    checks = _commands("checks")
    for command in (
        "pip install -e . --no-deps --no-build-isolation", "import src.pose2d_estimator, src.person_tracking, src.vitpose_plus_runtime",
        "validate_model_config(", "validate_main_3d_artifact(", "tk3d-check --help", "tk3d-multiview --help", "tk3d-poomsae --help",
        "tk3d-check --output-root", "ruff check src scripts tests", "pip check", "git diff --check",
    ):  # fmt: skip
        assert command in checks, command
    for job in ("checks", "parts"):
        assert {"uses": "./.github/actions/setup"} in JOBS[job]["steps"]


STOP_AT_THE_FIRST_FAILURE = "$PSNativeCommandUseErrorActionPreference = $true"
SETUP = yaml.safe_load((ROOT / ".github" / "actions" / "setup" / "action.yml").read_text(encoding="utf-8"))["runs"]["steps"]


def test_a_command_in_the_middle_of_a_step_cannot_fail_unseen() -> None:
    steps = [step for step in [*JOBS["checks"]["steps"], *JOBS["parts"]["steps"], *SETUP] if len(step.get("run", "").splitlines()) > 1]
    assert len(steps) == 4
    for step in steps:
        if step["name"] == "Run tests":  # it writes the failures down first and then ends with the status of pytest
            assert step["run"].splitlines()[1] == "$testExitCode = $LASTEXITCODE" and step["run"].splitlines()[-1] == "exit $testExitCode"
        else:
            assert step["run"].splitlines()[0] == STOP_AT_THE_FIRST_FAILURE, step["name"]


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="needs PowerShell 7")
@pytest.mark.parametrize(("status", "seen"), [(0, ["first", "last"]), (3, ["first"])])
def test_powershell_ends_the_step_at_the_command_that_fails(tmp_path, status, seen) -> None:
    script = tmp_path / "step.ps1"
    command = f"& '{sys.executable}' -c \"print('{{}}'); raise SystemExit({{}})\""
    # The first and the last line are what GitHub itself puts around the commands of a step.
    script.write_text("\n".join(["$ErrorActionPreference = 'stop'", STOP_AT_THE_FIRST_FAILURE, command.format("first", status), command.format("last", 0),
                                 "if ((Test-Path -LiteralPath variable:\\LASTEXITCODE)) { exit $LASTEXITCODE }"]), encoding="utf-8")  # fmt: skip
    done = subprocess.run(["pwsh", "-NoProfile", "-command", f". '{script}'"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert (done.returncode == 0) == (status == 0) and done.stdout.split() == seen, done.stdout + done.stderr


def test_only_a_clear_no_spares_the_tests_and_one_job_answers_for_all() -> None:
    # In YAML 1.1 the key "on" is read as True.
    assert set(WORKFLOW[True]) == {"push", "pull_request"} and not any(WORKFLOW[True].values())
    for job in ("checks", "parts"):
        assert JOBS[job]["if"] == "${{ !cancelled() && needs.plan.outputs.run != 'false' }}"
    assert JOBS["pytest"]["needs"] == ["plan", "checks", "parts"] and JOBS["pytest"]["if"] == "${{ always() }}"
    first = JOBS["pytest"]["steps"][0]
    assert "if" not in first and '[ "$CHECKS" = "$wanted" ] && [ "$PARTS" = "$wanted" ]' in first["run"]


def test_the_workflow_may_only_read() -> None:
    allowed = [WORKFLOW["permissions"], *(job["permissions"] for job in JOBS.values() if "permissions" in job)]
    assert all(right == "read" for permissions in allowed for right in permissions.values())


# Sparing main the second run

COMMIT = "a" * 40
MAIN = {"GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/main", "GITHUB_SHA": COMMIT, "GITHUB_RUN_ID": "7", "GH_TOKEN": "t",
        "GITHUB_API_URL": "https://api.github.com", "GITHUB_REPOSITORY": "o/r"}  # fmt: skip
PASSED = {"id": 5, "head_sha": COMMIT, "event": "push", "status": "completed", "conclusion": "success", "html_url": "https://run/5"}


@pytest.mark.parametrize(
    ("answer", "env", "run"),
    [
        ([PASSED], {}, "false"),
        ([], {}, "true"),
        ([PASSED | {"id": 7}], {}, "true"),
        ([PASSED | {"conclusion": "failure"}], {}, "true"),
        ([PASSED | {"conclusion": "cancelled"}], {}, "true"),
        ([PASSED | {"status": "in_progress", "conclusion": None}], {}, "true"),
        ([PASSED | {"head_sha": "b" * 40}], {}, "true"),
        ([PASSED | {"event": "pull_request"}], {}, "true"),
        ([PASSED], {"GITHUB_REF": "refs/heads/work"}, "true"),
        ([PASSED], {"GITHUB_REF": "refs/tags/main"}, "true"),
        ([PASSED], {"GITHUB_EVENT_NAME": "pull_request"}, "true"),
        (OSError("no network"), {}, "true"),
        (None, {}, "true"),
    ],
)
def test_tests_are_spared_only_on_main_after_a_successful_run_of_the_same_commit(tmp_path, monkeypatch, answer, env, run) -> None:
    def urlopen(request, timeout):
        assert f"head_sha={COMMIT}" in request.full_url and "workflows/tests.yml/runs" in request.full_url
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(json.dumps({"message": "Not Found"} if answer is None else {"workflow_runs": answer}).encode())

    monkeypatch.setattr(ci_already_tested.urllib.request, "urlopen", urlopen)
    output = tmp_path / "output"
    for name, value in (MAIN | env | {"GITHUB_OUTPUT": str(output)}).items():
        monkeypatch.setenv(name, value)
    assert ci_already_tested.main() == 0
    assert output.read_text(encoding="utf-8") == f"run={run}\n"

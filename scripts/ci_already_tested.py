"""Tells the GitHub workflow whether this very commit has already passed all tests.

Work is pushed to a branch, tested there, and then ``main`` is moved to the same commit. Testing it again
would run the same files on the same machines. Only a push to ``main`` may be spared, and only when a finished
push run of this workflow on the same commit was successful. Whatever goes wrong here, the tests run.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections.abc import Mapping
from pathlib import Path

WORKFLOW = "tests.yml"


def earlier_success(env: Mapping[str, str]) -> str | None:
    """Address of the run that tested this commit, or None when there is none or this is no push to main."""
    if env["GITHUB_EVENT_NAME"] != "push" or env["GITHUB_REF"] != "refs/heads/main":
        return None
    commit = env["GITHUB_SHA"]
    request = urllib.request.Request(
        f"{env['GITHUB_API_URL']}/repos/{env['GITHUB_REPOSITORY']}/actions/workflows/{WORKFLOW}/runs"
        f"?head_sha={commit}&event=push&status=success&per_page=100",
        headers={"Authorization": f"Bearer {env['GH_TOKEN']}", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(request, timeout=30) as answer:
        runs = json.load(answer)["workflow_runs"]
    for run in runs:
        # A pull request tests a merge, not the commit; so the answer is checked and not only asked for.
        if (run["head_sha"], run["event"], run["status"], run["conclusion"]) == (commit, "push", "completed", "success") and str(
            run["id"]
        ) != env["GITHUB_RUN_ID"]:
            return str(run["html_url"])
    return None


def main() -> int:
    try:
        found = earlier_success(os.environ)
    except Exception as exc:  # no answer is no proof
        print(f"::warning::Could not ask for earlier runs, so all tests run: {type(exc).__name__}: {exc}")
        found = None
    print(f"This commit passed all tests in {found}" if found else "All tests run.")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"run={'false' if found else 'true'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

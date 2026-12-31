"""Everybody installs the same versions, and the files that name packages do not contradict each other."""

from __future__ import annotations

import os
import re
import tomllib
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
EXTRAS = PROJECT["project"]["optional-dependencies"]
TOOLS = {"pip", "setuptools", "wheel"}


def _lines(name: str) -> list[Requirement]:
    lines = (line.split("#")[0].strip() for line in (ROOT / name).read_text(encoding="utf-8").splitlines())
    return [Requirement(line) for line in lines if line and not line.startswith("-")]


def _pins(python: str | None = None) -> dict[str, Version]:
    environment = {"python_version": python} if python else None
    lines = [line for line in _lines("constraints.txt") if line.marker is None or line.marker.evaluate(environment)]
    pins = {canonicalize_name(line.name): Version(re.fullmatch(r"==([^*,]+)", str(line.specifier))[1]) for line in lines}
    assert len(pins) == len(lines), "a package has two versions"
    return pins


@pytest.mark.parametrize("python", ["3.11", "3.12"])
def test_the_pinned_versions_are_ones_the_project_accepts(python) -> None:
    pins = _pins(python)
    for line in [*PROJECT["project"]["dependencies"], *EXTRAS["dev"], *EXTRAS["docs"], *EXTRAS["pose"], *PROJECT["build-system"]["requires"]]:
        wanted = Requirement(line)
        assert pins[canonicalize_name(wanted.name)] in wanted.specifier, line
    assert pins["ruff"] in SpecifierSet(PROJECT["tool"]["ruff"]["required-version"])


def test_the_requirement_files_name_the_packages_of_the_project_and_leave_the_versions_to_the_pins() -> None:
    for name, groups in (
        ("requirements.txt", [PROJECT["project"]["dependencies"], EXTRAS["dev"], EXTRAS["docs"]]),
        ("requirements-pose.txt", [EXTRAS["pose"]]),
    ):
        lines = _lines(name)
        assert sorted(canonicalize_name(line.name) for line in lines) == sorted(canonicalize_name(Requirement(line).name) for group in groups for line in group)
        for line in lines:
            if line.specifier:  # only a build of PyTorch is named, with the number of the pin
                build = Version(str(line.specifier).removeprefix("=="))
                assert build.local and Version(build.public) == _pins()[canonicalize_name(line.name)], str(line)
    assert "-c constraints.txt" in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "-r requirements.txt" in (ROOT / "requirements-pose.txt").read_text(encoding="utf-8").splitlines()


def test_every_package_that_is_needed_here_is_pinned() -> None:
    pins, seen = _pins(), {}
    direct = [*_lines("requirements.txt"), *_lines("requirements-pose.txt")]
    open_ = [(line.name, frozenset(line.extras)) for line in direct]
    absent = set()
    while open_:
        name, extras = open_.pop()
        key = canonicalize_name(name)
        if key in seen and extras <= seen[key]:
            continue
        seen[key] = seen.get(key, frozenset()) | extras
        try:
            package = distribution(name)
        except PackageNotFoundError:  # GitHub has no packages for the graphics card
            absent.add(key)
            continue
        assert key in pins, f"{name} {package.version} is needed, but constraints.txt does not name it"
        if os.environ.get("GITHUB_ACTIONS"):  # a fresh installation; an older one at home may differ until it is renewed
            assert Version(Version(package.version).public) == pins[key], f"{name} {package.version} is installed instead of {pins[key]}"
        for line in map(Requirement, package.requires or []):
            if line.marker is None or any(line.marker.evaluate({"extra": extra}) for extra in ("", *seen[key])):
                open_.append((line.name, frozenset(line.extras)))
    assert absent <= {canonicalize_name(line.name) for line in _lines("requirements-pose.txt")}
    if not absent:
        assert set(pins) - set(seen) <= TOOLS, "constraints.txt names packages that nothing needs"

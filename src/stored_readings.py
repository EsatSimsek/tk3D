"""Slow readings of videos, kept so that a second attempt does not repeat them.

A stored reading is used again only when everything it was made from is the same: the content of the
video, the settings, the source files that do the reading, the installed packages and the computer. Any
difference gives another key, and the video is read again. A file that is damaged or was left half
written fails its checksum and counts as not there.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from .artifact_io import sha256_file

ROOT = Path(__file__).resolve().parents[1]
_DIGEST_BYTES = 32

Arrays = dict[str, np.ndarray]

# Names a reading imports that cannot change its numbers, and why.
WITHOUT_EFFECT = {
    "src.refusals": frozenset({"Refusal", "UnreadableVideo"}),  # end a reading, never alter it
    "src.progress": frozenset({"ProgressBar"}),  # prints
    "src.performance": frozenset({"profile_stage", "synchronized_cuda_wall_stage", "cuda_event_stage"}),  # clocks
    "src.model_runtime": frozenset({"ModelRuntimeError", "require_model_source"}),  # end a reading, never alter it
    "src.config_validation": frozenset({"validate_model_config"}),  # refuses settings; the settings are in the key
}


class StoredReadings:
    """The readings of one session. With ``reuse=False`` nothing stored is used, but new readings are still kept."""

    def __init__(self, directory: Path, reuse: bool = True) -> None:
        self.directory = directory
        self.reuse = reuse
        self.report: list[dict[str, Any]] = []

    def get(
        self, kind: str, video: Path, settings: Mapping[str, Any], sources: Iterable[Path], read: Callable[[], Arrays]
    ) -> Arrays:
        """The stored arrays of this reading, or those of ``read()``, which are then stored."""
        sources = list(sources)
        made_from = {
            "kind": kind,
            "video_sha256": content_sha256(video),
            "settings": dict(settings),
            "sources": _digests(sources),
            "packages": _packages(),
            "computer": [platform.node(), platform.platform(), sys.version],
        }
        key = json.dumps(made_from, sort_keys=True, allow_nan=False)
        path = self.directory / f"{kind}-{hashlib.sha256(key.encode()).hexdigest()}.reading"
        arrays = _load(path, key) if self.reuse else None
        entry = {"kind": kind, "video": video.name, "reused": arrays is not None, "file": path.name}
        if arrays is None:
            state = _file_state(video)
            arrays = read()
            # A video still being copied, or code edited meanwhile: the result does not belong to this key.
            if _file_state(video) == state and _digests(sources) == made_from["sources"]:
                try:
                    _save(path, key, arrays)
                except OSError as exc:  # a full disk must not stop the work itself
                    print(f"NOT: {video.name} okuması saklanamadı ({exc}); yeniden denemede baştan okunur.", flush=True)
        self.report.append(entry)
        return arrays


def content_sha256(path: Path) -> str:
    """Of a large file; computed once per program run while its size and time of change stay the same."""
    return _content_sha256(path, _file_state(path))


@lru_cache(maxsize=64)
def _content_sha256(path: Path, _state: tuple[int, int]) -> str:
    return sha256_file(path)


def source_files(*modules: str) -> list[Path]:
    """The files of these modules (``src.board_reading``) and of every project module they import.

    Only an import of nothing but names in ``WITHOUT_EFFECT`` is left out. A new import, or another name
    from the same file, is part of the reading without anybody having to think of it.
    """
    found: set[Path] = set()
    waiting = [_module_file(module) for module in modules]
    if None in waiting:
        raise ValueError(f"Not modules of this project: {', '.join(modules)}")
    while waiting:
        path = waiting.pop()
        if path is None or path in found:
            continue
        found.add(path)
        package = ".".join(path.relative_to(ROOT).parts[:-1])
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                waiting += [_module_file(alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = ".".join(part for part in (package if node.level else "", node.module or "") if part)
                if {alias.name for alias in node.names} <= WITHOUT_EFFECT.get(base, frozenset()):
                    continue
                waiting += [_module_file(base), *(_module_file(f"{base}.{alias.name}") for alias in node.names)]
    return sorted(found)


def _module_file(module: str) -> Path | None:
    path = ROOT / (module.replace(".", "/") + ".py")
    return path if path.is_file() else None


def _digests(sources: Iterable[Path]) -> dict[str, str]:
    return {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in sources}


@lru_cache(maxsize=1)
def _packages() -> str:
    names = sorted({f"{package.metadata['Name']}=={package.version}" for package in metadata.distributions()})
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def _file_state(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _save(path: Path, key: str, arrays: Arrays) -> None:
    """Checksum and content reach their name in one step, so a stopped program leaves nothing usable behind."""
    content = io.BytesIO()
    np.savez_compressed(content, key=np.array(key), **arrays)
    payload = content.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(hashlib.sha256(payload).digest() + payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load(path: Path, key: str) -> Arrays | None:
    try:
        content = path.read_bytes()
    except OSError:
        return None
    digest, payload = content[:_DIGEST_BYTES], content[_DIGEST_BYTES:]
    if hashlib.sha256(payload).digest() != digest:
        return None
    with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
        if str(stored["key"]) != key:
            return None
        return {name: stored[name] for name in stored.files if name != "key"}

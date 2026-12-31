from __future__ import annotations

import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from iai_mcp import _flock as fcntl

RETENTION_MANIFEST_FILENAME = "retention_manifest.json"
RETENTION_LOCK_FILENAME = ".retention.lock"

COMMAND_OUTPUT_RETENTION_MAX_RUNS = 200


def _manifest_path(store_root: Path) -> Path:
    return store_root / RETENTION_MANIFEST_FILENAME


def _retention_lock_path(store_root: Path) -> Path:
    return store_root.parent / f".{store_root.name}{RETENTION_LOCK_FILENAME}"


@contextmanager
def _retention_lock(store_root: Path):
    lock_path = _retention_lock_path(store_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def load_retention_manifest(store_root: Path) -> "list[dict]":
    try:
        data = json.loads(_manifest_path(store_root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _write_manifest(store_root: Path, entries: "list[dict]") -> None:
    _manifest_path(store_root).write_text(json.dumps(entries), encoding="utf-8")


def _run_started_at(run_dir: Path) -> "int | None":
    try:
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    started_at = meta.get("started_at")
    return started_at if isinstance(started_at, int) else None


def _rebuild_store(store_root: Path, retained_entries: "list[dict]") -> None:
    from iai_mcp.tools import index_paths

    retained_paths: "list[str]" = []
    for entry in retained_entries:
        for key in ("stdout_path", "stderr_path"):
            path = entry.get(key)
            if path and Path(path).exists():
                retained_paths.append(path)

    shutil.rmtree(store_root, ignore_errors=True)
    store_root.mkdir(parents=True, exist_ok=True)
    if retained_paths:
        index_paths(retained_paths, store_root=store_root)


def index_command_output(
    run_dir: Path,
    *,
    store_root: "Path | None" = None,
    retention_max_runs: int = COMMAND_OUTPUT_RETENTION_MAX_RUNS,
) -> dict:
    from iai_mcp.tools import (
        COMMAND_OUTPUT_STORE_DIRNAME,
        default_command_output_store_root,
        index_paths,
        is_command_output_store_root,
    )
    from iai_mcp.tools import secret_gate

    root = store_root or default_command_output_store_root()
    if not is_command_output_store_root(root):
        raise ValueError(
            f"index_command_output requires a command-output-shaped store_root "
            f"(directory named {COMMAND_OUTPUT_STORE_DIRNAME!r}), got {root!r}"
        )

    candidates = []
    for name in ("stdout.log", "stderr.log"):
        candidate = run_dir / name
        if candidate.exists():
            candidates.append(str(candidate))

    with _retention_lock(root):
        passing, refused = secret_gate.gate_paths_for_command_output(candidates)
        indexed = index_paths(passing, store_root=root)

        if indexed == 0:
            return {"indexed": indexed, "refused": refused}

        entries = load_retention_manifest(root)
        entries.append(
            {
                "run_id": run_dir.name,
                "started_at": _run_started_at(run_dir),
                "stdout_path": str(run_dir / "stdout.log"),
                "stderr_path": str(run_dir / "stderr.log"),
            }
        )

        if len(entries) > retention_max_runs:
            entries.sort(key=lambda e: e["started_at"] if e["started_at"] is not None else -1, reverse=True)
            entries = entries[:retention_max_runs]
            _rebuild_store(root, entries)

        _write_manifest(root, entries)

    return {"indexed": indexed, "refused": refused}

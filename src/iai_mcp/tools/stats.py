"""Imports only the standard library and the tools/ session glue at call time -- must never pull in a brain module."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

_SAVINGS_LOG_MAX_LINES = 10000


def _lane_stats(root: "Path | None", suffix: str) -> dict:
    if root is None or not root.is_dir():
        return {"segment_count": 0, "total_bytes": 0, "latest_modified": None}

    segment_files = [p for p in root.glob(f"*{suffix}") if p.is_file()]
    if not segment_files:
        return {"segment_count": 0, "total_bytes": 0, "latest_modified": None}

    sizes = [p.stat().st_size for p in segment_files]
    latest_mtime = max(p.stat().st_mtime for p in segment_files)
    latest_modified = datetime.fromtimestamp(latest_mtime, tz=timezone.utc).isoformat()
    return {
        "segment_count": len(segment_files),
        "total_bytes": sum(sizes),
        "latest_modified": latest_modified,
    }


def _session_stats(sessions_root: "Path | None") -> dict:
    if sessions_root is None or not sessions_root.is_dir():
        return {"session_count": 0, "total_events": 0, "events_by_category": {}}

    from iai_mcp.tools.session import query_events

    session_ids = sorted(p.stem for p in sessions_root.glob("*.jsonl") if p.is_file())
    total_events = 0
    events_by_category: dict[str, int] = {}
    for session_id in session_ids:
        events = query_events(session_id, store_root=sessions_root)
        total_events += len(events)
        for event in events:
            category = event.get("category", "unknown")
            events_by_category[category] = events_by_category.get(category, 0) + 1

    return {
        "session_count": len(session_ids),
        "total_events": total_events,
        "events_by_category": events_by_category,
    }


def _executor_stats(artifacts_root: "Path | None") -> dict:
    if artifacts_root is None or not artifacts_root.is_dir():
        return {"run_count": 0}
    run_count = sum(1 for p in artifacts_root.iterdir() if p.is_dir())
    return {"run_count": run_count}


def _trim_savings_log(savings_log: Path, retained_lines: "list[str]") -> None:
    try:
        tmp = savings_log.with_name(f"{savings_log.name}.trim-{os.getpid()}.tmp")
        tmp.write_text("\n".join(retained_lines) + "\n", encoding="utf-8")
        os.replace(tmp, savings_log)
    except OSError:
        pass


def _redirect_savings(savings_log: "Path | None") -> dict:
    if savings_log is None or not savings_log.is_file():
        return {"redirect_count": 0}
    try:
        text = savings_log.read_text(encoding="utf-8")
    except OSError:
        return {"redirect_count": 0}

    valid_lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            json.loads(line)
        except (ValueError, TypeError):
            continue
        valid_lines.append(line)

    if len(valid_lines) > _SAVINGS_LOG_MAX_LINES:
        valid_lines = valid_lines[-_SAVINGS_LOG_MAX_LINES:]
        _trim_savings_log(savings_log, valid_lines)

    return {"redirect_count": len(valid_lines)}


def _bytes_captured(artifacts_root: "Path | None") -> dict:
    metas = _iter_run_metas(artifacts_root)
    total = 0
    for meta in metas:
        try:
            total += int(meta.get("stdout_offset", 0) or 0) + int(meta.get("stderr_offset", 0) or 0)
        except (TypeError, ValueError):
            continue
    return {"bytes_captured": total}


def gather_stats(
    *,
    store_root: "Path | None" = None,
    symbol_store_root: "Path | None" = None,
    xref_store_root: "Path | None" = None,
    session_store_root: "Path | None" = None,
    artifacts_root: "Path | None" = None,
    savings_log: "Path | None" = None,
) -> dict:
    from iai_mcp.tools import (
        default_store_root,
        default_symbol_store_root,
        default_xref_store_root,
    )
    from iai_mcp.tools.session import default_session_store_root

    whole_file_root = store_root or default_store_root()
    symbol_root = symbol_store_root or default_symbol_store_root()
    xref_root = xref_store_root or default_xref_store_root()
    sessions_root = session_store_root or default_session_store_root()
    artifacts = artifacts_root or (default_session_store_root().parent / "artifacts")
    savings_root = savings_log or (default_session_store_root().parent / "tools-savings.jsonl")

    executor_stats = _executor_stats(artifacts)
    executor_stats.update(_redirect_savings(savings_root))
    executor_stats.update(_bytes_captured(artifacts))

    return {
        "code_index": {
            "whole_file": _lane_stats(whole_file_root, ".lcidx"),
            "symbol": _lane_stats(symbol_root, ".lsidx"),
            "xref": _lane_stats(xref_root, ".lxidx"),
        },
        "sessions": _session_stats(sessions_root),
        "executor": executor_stats,
    }


def _iter_run_metas(artifacts_root: "Path | None") -> list[dict]:
    if artifacts_root is None or not artifacts_root.is_dir():
        return []

    metas: list[dict] = []
    for run_dir in artifacts_root.iterdir():
        if not run_dir.is_dir():
            continue
        try:
            meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict):
            metas.append(meta)
    return metas


def gather_command_insight(*, artifacts_root: "Path | None" = None) -> dict:
    from iai_mcp.tools.session import default_session_store_root

    root = artifacts_root or (default_session_store_root().parent / "artifacts")
    metas = _iter_run_metas(root)

    failing_runs: list[dict] = []
    for meta in metas:
        exit_code = meta.get("exit_code")
        if exit_code is None or exit_code == 0:
            continue
        failing_runs.append(
            {
                "run_id": meta.get("run_id"),
                "cmd": meta.get("cmd"),
                "args": meta.get("args", []),
                "exit_code": exit_code,
                "started_at": meta.get("started_at"),
            }
        )

    most_recent_failure = None
    if failing_runs:
        most_recent_failure = max(failing_runs, key=lambda r: r["started_at"] or 0)

    return {"failing_runs": failing_runs, "most_recent_failure": most_recent_failure}

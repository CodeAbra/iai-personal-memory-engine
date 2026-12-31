from __future__ import annotations

import json
import os
from pathlib import Path

_ENV_ROOT = "IAI_TOOLS_ROOT"
_DEFAULT_ROOT_NAME = ".iai-tools"


def default_session_store_root() -> Path:
    override = os.environ.get(_ENV_ROOT, "")
    root = Path(override) if override else Path.home() / _DEFAULT_ROOT_NAME
    return root / "sessions"


def capture_event(hook_payload: dict, *, store_root: "Path | None" = None) -> None:
    import iai_mcp_tools_core as _native

    root = (store_root or default_session_store_root()).parent
    _native.session_capture(str(root), json.dumps(hook_payload))


def query_events(
    session_id: str,
    *,
    substring: "str | None" = None,
    category: "str | None" = None,
    since: "str | None" = None,
    until: "str | None" = None,
    store_root: "Path | None" = None,
) -> list[dict]:
    import iai_mcp_tools_core as _native

    root = (store_root or default_session_store_root()).parent
    lines = _native.session_query(str(root), session_id, substring, category, since, until)
    return [json.loads(line) for line in lines]


def query_events_multi(
    session_ids: "list[str]",
    *,
    substring: "str | None" = None,
    category: "str | None" = None,
    since: "str | None" = None,
    until: "str | None" = None,
    store_root: "Path | None" = None,
) -> list[dict]:
    events: list[dict] = []
    for session_id in session_ids:
        events.extend(
            query_events(
                session_id,
                substring=substring,
                category=category,
                since=since,
                until=until,
                store_root=store_root,
            )
        )
    return events


def build_snapshot(session_id: str, *, store_root: "Path | None" = None) -> str:
    import iai_mcp_tools_core as _native

    root = (store_root or default_session_store_root()).parent
    return _native.session_snapshot(str(root), session_id)


def build_snapshot_from_events(events: list[dict]) -> str:
    import iai_mcp_tools_core as _native

    return _native.session_snapshot_from_events(json.dumps(events))

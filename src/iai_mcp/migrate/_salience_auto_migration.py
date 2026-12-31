from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from iai_mcp.store import MemoryStore

logger = logging.getLogger(__name__)


_DONE_MARKER_KEY = "salience_auto_migration_done"
_NATIVE_KEY = "salience_auto_migration_native"
_ATTEMPTS_KEY = "salience_auto_migration_attempts"
_LAST_ERROR_KEY = "salience_auto_migration_last_error"

_SNAPSHOT_GLOB = "hippo-pre-salience-backfill-*"

MAX_ATTEMPTS = 5


def _marker_present(db: Any, key: str) -> bool:
    with db._conn_lock:
        row = db._conn.execute(
            "SELECT value FROM _hippo_meta WHERE key = ?",
            (key,),
        ).fetchone()
    return row is not None


def _read_attempts(db: Any) -> int:
    with db._conn_lock:
        row = db._conn.execute(
            "SELECT value FROM _hippo_meta WHERE key = ?",
            (_ATTEMPTS_KEY,),
        ).fetchone()
    if row is None:
        return 0
    value = row["value"] if hasattr(row, "keys") else row[0]
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _write_meta(db: Any, key: str, value: str) -> None:
    with db._conn_lock:
        db._conn.execute(
            "INSERT OR REPLACE INTO _hippo_meta (key, value) VALUES (?, ?)",
            (key, value),
        )
        db._conn.commit()


def _clear_meta(db: Any, key: str) -> None:
    with db._conn_lock:
        db._conn.execute("DELETE FROM _hippo_meta WHERE key = ?", (key,))
        db._conn.commit()


def resolve_migration_state(
    *, done: bool, native: bool, attempts: int, max_attempts: int,
) -> str:
    if done:
        return "done"
    if native:
        return "native"
    if attempts >= max_attempts:
        return "gave_up"
    return "pending"


def _combined_backfill_errors(summary: dict) -> list:
    entity_errors = (summary.get("entity_backfill") or {}).get("errors") or []
    return list(summary.get("errors") or []) + list(entity_errors)


def _list_snapshot_dirs(root: Path) -> set[str]:
    return {p.name for p in root.glob(_SNAPSHOT_GLOB) if p.is_dir()}


def _cleanup_new_snapshot_dirs(root: Path, before: set[str] | None) -> None:
    if before is None:
        return
    try:
        after = _list_snapshot_dirs(root)
    except OSError:
        return
    for name in after - before:
        shutil.rmtree(root / name, ignore_errors=True)


def stamp_native_if_fresh(store: "MemoryStore") -> None:
    from iai_mcp.hippo import HippoDB

    db = store.db
    if not isinstance(db, HippoDB):
        return

    if _marker_present(db, _DONE_MARKER_KEY) or _marker_present(db, _NATIVE_KEY):
        return

    with db._conn_lock:
        row = db._conn.execute(
            "SELECT 1 FROM records LIMIT 1",
        ).fetchone()
    if row is not None:
        return

    _write_meta(db, _NATIVE_KEY, "1")


def mark_migration_done(store: "MemoryStore") -> None:
    from iai_mcp.hippo import HippoDB

    db = store.db
    if not isinstance(db, HippoDB):
        return
    _write_meta(db, _DONE_MARKER_KEY, "1")


def run_salience_auto_migration(store: "MemoryStore") -> dict:
    from iai_mcp.hippo import HippoDB
    from iai_mcp.migrate._salience_backfill import backfill_salience

    db = store.db
    if not isinstance(db, HippoDB):
        return {"status": "skipped", "note": "non-hippo backend"}

    attempts = _read_attempts(db)
    state = resolve_migration_state(
        done=_marker_present(db, _DONE_MARKER_KEY),
        native=_marker_present(db, _NATIVE_KEY),
        attempts=attempts,
        max_attempts=MAX_ATTEMPTS,
    )
    if state == "done":
        return {"status": "already_migrated"}
    if state == "native":
        return {"status": "not_needed"}
    if state == "gave_up":
        return {"status": "gave_up", "attempts": attempts}

    _write_meta(db, _ATTEMPTS_KEY, str(attempts + 1))

    root = Path(store.root)
    try:
        before = _list_snapshot_dirs(root)
    except OSError:
        before = None

    try:
        summary = backfill_salience(store, apply=True, store_path=store.root)
    except Exception as exc:  # noqa: BLE001
        _write_meta(db, _LAST_ERROR_KEY, f"{type(exc).__name__}: {exc}")
        _cleanup_new_snapshot_dirs(root, before)
        return {"status": "failed", "error": str(exc)}

    errors = _combined_backfill_errors(summary)
    if errors:
        _write_meta(
            db,
            _LAST_ERROR_KEY,
            f"{len(errors)} record(s) failed during backfill: {errors[0]}",
        )
        return {
            "status": "failed",
            "error": f"{len(errors)} record(s) failed during backfill",
            **summary,
        }

    mark_migration_done(store)
    _clear_meta(db, _ATTEMPTS_KEY)
    _clear_meta(db, _LAST_ERROR_KEY)
    return {"status": "migrated", **summary}

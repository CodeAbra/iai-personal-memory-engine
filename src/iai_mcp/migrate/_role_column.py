from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from iai_mcp.store import MemoryStore

log = logging.getLogger(__name__)


def _derive_role_from_tags_json(tags_json: str | None) -> str | None:
    if not tags_json:
        return None
    try:
        tags = json.loads(tags_json)
    except Exception:  # noqa: BLE001
        return None
    for t in (tags or []):
        if isinstance(t, str) and t.startswith("role:"):
            return t[len("role:"):]
    return None


_BACKFILL_MARKER_KEY = "role_backfill_done"


def _backfill_marker_set(db) -> bool:
    with db._conn_lock:
        row = db._conn.execute(
            "SELECT value FROM _hippo_meta WHERE key = ?",
            (_BACKFILL_MARKER_KEY,),
        ).fetchone()
    return row is not None


def migrate_role_column(
    store: "MemoryStore",
    dry_run: bool = False,
) -> dict:
    from iai_mcp.hippo import HippoDB
    from iai_mcp.events import write_event

    db = store.db
    if not isinstance(db, HippoDB):
        return {
            "dry_run": dry_run,
            "updated": 0,
            "skipped": 0,
            "duration_ms": 0.0,
            "note": "non-hippo backend; skipped",
        }

    if not dry_run and _backfill_marker_set(db):
        return {
            "dry_run": False,
            "updated": 0,
            "skipped": 0,
            "duration_ms": 0.0,
            "note": "already migrated",
        }

    t0 = time.time()

    with db._conn_lock:
        pragma_rows = db._conn.execute("PRAGMA table_info(records)").fetchall()
        existing_cols = {
            (r["name"] if hasattr(r, "keys") else r[1]) for r in pragma_rows
        }
        if "role" not in existing_cols:
            try:
                db._conn.execute("ALTER TABLE records ADD COLUMN role TEXT")
            except Exception as exc:  # noqa: BLE001
                if "duplicate column name" not in str(exc).lower():
                    log.warning("unexpected error adding role column: %s", exc)

    with db._conn_lock:
        pending = db._conn.execute(
            "SELECT id, tags_json FROM records WHERE role IS NULL AND tags_json IS NOT NULL"
        ).fetchall()

    updated = 0
    skipped = 0

    for row in pending:
        row_id = row["id"] if hasattr(row, "keys") else row[0]
        tags_json_str = row["tags_json"] if hasattr(row, "keys") else row[1]
        role_val = _derive_role_from_tags_json(tags_json_str)

        if role_val is None:
            continue

        if dry_run:
            updated += 1
            continue

        with db._conn_lock:
            db._conn.execute(
                "UPDATE records SET role = ? WHERE id = ?",
                (role_val, row_id),
            )

        updated += 1

    if not dry_run:
        with db._conn_lock:
            db._conn.execute(
                "INSERT OR REPLACE INTO _hippo_meta (key, value) VALUES (?, ?)",
                (_BACKFILL_MARKER_KEY, "1"),
            )
            db._conn.commit()

    with db._conn_lock:
        already_set_count = db._conn.execute(
            "SELECT COUNT(*) FROM records WHERE role IS NOT NULL"
        ).fetchone()
    skipped = (already_set_count[0] if already_set_count else 0)

    duration_ms = (time.time() - t0) * 1000.0

    if not dry_run and updated > 0:
        try:
            write_event(
                store,
                kind="migration_role_column_backfill",
                data={
                    "updated": updated,
                    "skipped": skipped,
                    "duration_ms": duration_ms,
                },
                severity="info",
            )
        except Exception:  # noqa: BLE001
            pass

    return {
        "dry_run": dry_run,
        "updated": updated,
        "skipped": skipped,
        "duration_ms": duration_ms,
    }

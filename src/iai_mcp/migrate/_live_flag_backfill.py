from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from iai_mcp.store import MemoryStore

log = logging.getLogger(__name__)


_BACKFILL_MARKER_KEY = "live_flag_backfill_done"

_RECONCILE_MARKER_KEY = "live_flag_reconcile_done"


def _backfill_marker_set(db) -> bool:
    with db._conn_lock:
        row = db._conn.execute(
            "SELECT value FROM _hippo_meta WHERE key = ?",
            (_BACKFILL_MARKER_KEY,),
        ).fetchone()
    return row is not None


def migrate_live_flag_backfill(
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
            "duration_ms": 0.0,
            "note": "non-hippo backend; skipped",
        }

    if not dry_run and _backfill_marker_set(db):
        return {
            "dry_run": False,
            "updated": 0,
            "duration_ms": 0.0,
            "note": "already migrated",
        }

    t0 = time.time()

    with db._conn_lock:
        pragma_rows = db._conn.execute("PRAGMA table_info(records)").fetchall()
        existing_cols = {
            (r["name"] if hasattr(r, "keys") else r[1]) for r in pragma_rows
        }
        if "live" not in existing_cols:
            try:
                db._conn.execute("ALTER TABLE records ADD COLUMN live INTEGER")
            except Exception as exc:  # noqa: BLE001
                if "duplicate column name" not in str(exc).lower():
                    log.warning("unexpected error adding live column: %s", exc)

    with db._conn_lock:
        pending = db._conn.execute(
            "SELECT id, tombstoned_at FROM records WHERE live IS NULL"
        ).fetchall()

    updated = 0

    for row in pending:
        row_id = row["id"] if hasattr(row, "keys") else row[0]
        tombstoned_at = row["tombstoned_at"] if hasattr(row, "keys") else row[1]
        live_val = 0 if tombstoned_at else 1

        if dry_run:
            updated += 1
            continue

        with db._conn_lock:
            db._conn.execute(
                "UPDATE records SET live = ? WHERE id = ?",
                (live_val, row_id),
            )

        updated += 1

    if not dry_run:
        # The stamp below must remain the last statement — a crash before it leaves the
        # stamp unset, so the next open re-runs the (idempotent) backfill against the
        # remaining live IS NULL rows.
        with db._conn_lock:
            db._conn.execute(
                "INSERT OR REPLACE INTO _hippo_meta (key, value) VALUES (?, ?)",
                (_BACKFILL_MARKER_KEY, "1"),
            )
            db._conn.commit()

    duration_ms = (time.time() - t0) * 1000.0

    if not dry_run and updated > 0:
        try:
            write_event(
                store,
                kind="migration_live_flag_backfill",
                data={
                    "updated": updated,
                    "duration_ms": duration_ms,
                },
                severity="info",
            )
        except Exception:  # noqa: BLE001
            pass

    return {
        "dry_run": dry_run,
        "updated": updated,
        "duration_ms": duration_ms,
    }


def reconcile_live_flag_drift(
    store: "MemoryStore",
    dry_run: bool = False,
) -> dict:
    from iai_mcp.hippo import HippoDB
    from iai_mcp.hippo._db import _txn
    from iai_mcp.events import write_event

    db = store.db
    if not isinstance(db, HippoDB):
        return {
            "dry_run": dry_run,
            "updated": 0,
            "duration_ms": 0.0,
            "note": "non-hippo backend; skipped",
        }

    if not dry_run:
        with db._conn_lock:
            row = db._conn.execute(
                "SELECT value FROM _hippo_meta WHERE key = ?",
                (_RECONCILE_MARKER_KEY,),
            ).fetchone()
        if row is not None:
            return {
                "dry_run": False,
                "updated": 0,
                "duration_ms": 0.0,
                "note": "already reconciled",
            }

    t0 = time.time()

    with db._conn_lock:
        drifted_tombstoned = db._conn.execute(
            "SELECT COUNT(*) FROM records "
            "WHERE tombstoned_at IS NOT NULL AND live = 1"
        ).fetchone()
        drifted_live = db._conn.execute(
            "SELECT COUNT(*) FROM records "
            "WHERE tombstoned_at IS NULL AND live = 0"
        ).fetchone()
    updated = int(drifted_tombstoned[0]) + int(drifted_live[0])

    if not dry_run:
        with db._conn_lock, _txn(db._conn):
            db._conn.execute(
                "UPDATE records SET live = 0 "
                "WHERE tombstoned_at IS NOT NULL AND live = 1"
            )
            db._conn.execute(
                "UPDATE records SET live = 1 "
                "WHERE tombstoned_at IS NULL AND live = 0"
            )
            db._conn.execute(
                "INSERT OR REPLACE INTO _hippo_meta (key, value) VALUES (?, ?)",
                (_RECONCILE_MARKER_KEY, "1"),
            )

    duration_ms = (time.time() - t0) * 1000.0

    if not dry_run and updated > 0:
        try:
            write_event(
                store,
                kind="migration_live_flag_reconcile",
                data={
                    "updated": updated,
                    "duration_ms": duration_ms,
                },
                severity="info",
            )
        except Exception:  # noqa: BLE001
            pass

    return {
        "dry_run": dry_run,
        "updated": updated,
        "duration_ms": duration_ms,
    }

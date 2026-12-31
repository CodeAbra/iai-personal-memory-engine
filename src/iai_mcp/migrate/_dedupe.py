from __future__ import annotations

import logging
from datetime import datetime, timezone
from uuid import UUID

from iai_mcp.events import write_event
from iai_mcp.store import MemoryStore

log = logging.getLogger(__name__)


def migrate_dedupe_episodic_captures(
    store: "MemoryStore",
    *,
    dry_run: bool = False,
) -> dict:
    from iai_mcp.hippo import HippoDB

    db = store.db
    if not isinstance(db, HippoDB):
        return {"groups": 0, "tombstoned": 0, "dry_run": dry_run}

    with db._conn_lock:
        rows = db._conn.execute(
            "SELECT id FROM records"
            " WHERE tier = 'episodic' AND tombstoned_at IS NULL"
        ).fetchall()
    record_ids = [row[0] for row in rows]

    groups: dict[str, list[str]] = {}
    for rid_str in record_ids:
        try:
            rec = store.get(UUID(rid_str))
        except (ValueError, TypeError):
            continue
        if rec is None:
            continue
        idem_tag = next(
            (t for t in (rec.tags or []) if t.startswith("idem:")), None
        )
        if idem_tag is None:
            continue
        groups.setdefault(idem_tag, []).append(rid_str)

    dup_groups = {tag: ids for tag, ids in groups.items() if len(ids) > 1}

    to_tombstone: list[str] = []
    for ids in dup_groups.values():
        ids_sorted = sorted(ids)
        to_tombstone.extend(ids_sorted[1:])

    if not dry_run and to_tombstone:
        now = datetime.now(timezone.utc).isoformat()
        with db._conn_lock:
            db._conn.executemany(
                "UPDATE records SET tombstoned_at = ?, live = 0 WHERE id = ?",
                [(now, rid) for rid in to_tombstone],
            )
        # Best-effort guarded: a store without the cache (or a broken cache) must never
        # fail the migration.
        try:
            _inv = getattr(store, "_invalidate_corpus_count", None)
            if _inv is not None:
                _inv("active")
        except Exception:  # noqa: BLE001
            pass
        try:
            _inv_x = getattr(store, "invalidate_exact_index", None)
            if callable(_inv_x):
                _inv_x()
        except Exception:  # noqa: BLE001
            pass
        # Best-effort: a missing buffer or absent id is a no-op and must never fail the
        # migration.
        buf = getattr(store, "_recency_buffer", None)
        if buf is not None:
            for rid in to_tombstone:
                try:
                    buf.evict(str(rid))
                except Exception as exc:  # noqa: BLE001
                    log.debug("recency buffer evict failed for %s: %s", rid, exc)
        try:
            write_event(
                store,
                "migration_dedupe_episodic_captures",
                {"groups": len(dup_groups), "tombstoned": len(to_tombstone)},
            )
        except (OSError, ValueError, RuntimeError) as exc:
            log.error(
                "migration_dedupe_episodic_captures event write failed: %s", exc
            )

    return {
        "groups": len(dup_groups),
        "tombstoned": len(to_tombstone),
        "dry_run": dry_run,
    }

from __future__ import annotations

import logging
from typing import Any, Callable
from uuid import UUID

from iai_mcp.lilli.cycle.sleep_pipeline import SleepStep

logger = logging.getLogger(__name__)


_ORPHAN_SWEEP_EDGE_BATCH_SIZE = 2048
_ORPHAN_SWEEP_DELETE_CHUNK_SIZE = 200
_RESTORE_CHUNK_SIZE = 400


def step_hippo_cleanup_noop(
    self, interrupt_check: Callable[[], bool] | None,
) -> tuple[bool, dict[str, Any]]:
    if self._check_interrupt(
        SleepStep.HIPPO_CLEANUP, 0, interrupt_check,
    ):
        return False, {}
    return True, {"action": "hippo_cleanup_noop"}


def step_hippo_cleanup(
    self, interrupt_check: Callable[[], bool] | None,
) -> tuple[bool, dict[str, Any]]:
    if self._check_interrupt(
        SleepStep.HIPPO_CLEANUP, 0, interrupt_check,
    ):
        return False, {}

    try:
        restored = _restore_hidden_rows(self._store)
    except Exception as exc:  # noqa: BLE001
        logger.warning("hidden row restore failed: %s", exc, exc_info=True)
        payload = {"action": "orphan_edge_sweep", "error": str(exc)[:200]}
    else:
        try:
            payload = _sweep_orphan_edges(self._store)
        except Exception as exc:  # noqa: BLE001
            logger.warning("orphan_edge_sweep failed: %s", exc, exc_info=True)
            payload = {"action": "orphan_edge_sweep", "error": str(exc)[:200]}
            try:
                _quarantine_on_page_overflow(self._store, exc)
            except Exception:  # noqa: BLE001
                logger.debug("overflow quarantine failed", exc_info=True)
        payload["records_restored"] = restored
    try:
        payload["record_tags_repaired"] = _repair_record_tags_index(self._store)
    except Exception as exc:  # noqa: BLE001
        logger.warning("record_tags repair failed: %s", exc, exc_info=True)
        payload["record_tags_repair_error"] = str(exc)[:200]
    try:
        payload["mistier_coverage_pruned"] = _prune_mistier_consolidated_edges(
            self._store,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("mistier coverage prune failed: %s", exc, exc_info=True)
    return True, payload


def _user_asked_to_forget(rec: Any) -> bool:
    asked = False
    for entry in rec.provenance or []:
        if not isinstance(entry, dict):
            continue
        cue = entry.get("cue")
        if cue == "user-forget-hint":
            asked = True
        elif cue == "user-rescue":
            asked = False
    return asked


def _decode_hidden(store: Any, window: list[UUID]) -> dict[UUID, Any]:
    try:
        return store.get_batch(window)
    except Exception:  # noqa: BLE001
        records = {}
        for rid in window:
            try:
                records.update(store.get_batch([rid]))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "hidden row %s cannot be read: %s", rid, type(exc).__name__,
                )
        return records


def _idem_tag_of(tags_json: str | None) -> str | None:
    from iai_mcp.hippo._table import _tags_from_json

    return next(
        (t for t in _tags_from_json(tags_json) if t.startswith("idem:")), None,
    )


def _restore_hidden_rows(store: Any) -> int:
    from iai_mcp.store import RECORDS_TABLE, _uuid_literal

    with store.db._conn_lock:
        hidden = store.db._conn.execute(
            f"SELECT id, tags_json, tombstoned_at FROM {RECORDS_TABLE} "
            f"WHERE tombstoned_at IS NOT NULL",
        ).fetchall()
        if not any(str(r["tombstoned_at"])[10:11] == " " for r in hidden):
            return 0
        live = store.db._conn.execute(
            f"SELECT tags_json FROM {RECORDS_TABLE} WHERE tombstoned_at IS NULL",
        ).fetchall()

    taken = {_idem_tag_of(r["tags_json"]) for r in live} - {None}
    ordered = sorted(hidden, key=lambda r: str(r["id"]))
    ordered.sort(
        key=lambda r: str(r["tombstoned_at"]).replace("T", " "), reverse=True,
    )
    tbl = store.db.open_table(RECORDS_TABLE)
    restored = 0
    try:
        for start in range(0, len(ordered), _RESTORE_CHUNK_SIZE):
            window = [
                (
                    store._maybe_uuid(row["id"]),
                    _idem_tag_of(row["tags_json"]),
                    str(row["tombstoned_at"])[10:11] == " ",
                )
                for row in ordered[start:start + _RESTORE_CHUNK_SIZE]
            ]
            records = _decode_hidden(store, [
                rid for rid, tag, by_sleep in window if by_sleep and tag not in taken
            ])
            keep = []
            for rid, tag, by_sleep in window:
                if tag in taken:
                    continue
                if by_sleep:
                    rec = records.get(rid)
                    asked = rec is not None and _user_asked_to_forget(rec)
                    if not asked:
                        # A copy that stays hidden here must not claim
                        # the turn.
                        if rec is None or len(rec.embedding or []) != store.embed_dim:
                            continue
                        keep.append(rid)
                if tag is not None:
                    taken.add(tag)
            if not keep:
                continue
            in_list = ", ".join(f"'{_uuid_literal(rid)}'" for rid in keep)
            tbl.update(
                where=f"id IN ({in_list})",
                values={"tombstoned_at": None, "live": 1},
            )
            restored += len(keep)
    finally:
        if restored:
            _announce_restored(store, restored)
    return restored


def _announce_restored(store: Any, count: int) -> None:
    store._invalidate_corpus_count("active")
    store.invalidate_exact_index()
    store.db._rebuild_index_from_sqlite()
    try:
        from iai_mcp.events import write_event

        write_event(
            store, "hidden_records_restored", {"count": count}, severity="info",
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("hidden_records_restored event write failed: %s", exc)


def _prune_mistier_consolidated_edges(store: Any) -> int:
    from iai_mcp.store import EDGES_TABLE, RECORDS_TABLE

    with store.db._conn_lock:
        sem_rows = store.db._conn.execute(
            f"SELECT id FROM {RECORDS_TABLE} WHERE tier = 'semantic'",
        ).fetchall()
        semantic = {str(r["id"]) for r in sem_rows}
        rows = store.db._conn.execute(
            f"SELECT src, dst FROM {EDGES_TABLE} "
            f"WHERE edge_type = 'consolidated_from'",
        ).fetchall()
    doomed = [
        (str(r["src"]), str(r["dst"]))
        for r in rows
        if str(r["src"]) not in semantic and str(r["dst"]) not in semantic
    ]
    if not doomed:
        return 0
    tbl = store.db.open_table(EDGES_TABLE)
    pruned = 0
    for start in range(0, len(doomed), _ORPHAN_SWEEP_DELETE_CHUNK_SIZE):
        chunk = doomed[start:start + _ORPHAN_SWEEP_DELETE_CHUNK_SIZE]
        for src, dst in chunk:
            tbl.delete(
                where=(
                    f"src = '{src}' AND dst = '{dst}' "
                    f"AND edge_type = 'consolidated_from'"
                ),
            )
            pruned += 1
    return pruned


def _repair_record_tags_index(store: Any) -> int:
    import json as _json

    from iai_mcp.hippo._table import _upsert_record_tags
    from iai_mcp.store import RECORDS_TABLE

    with store.db._conn_lock:
        indexed_rows = store.db._conn.execute(
            "SELECT record_id FROM record_tags",
        ).fetchall()
        indexed = {str(r["record_id"]) for r in indexed_rows}
        rows = store.db._conn.execute(
            f"SELECT id, tags_json FROM {RECORDS_TABLE} "
            f"WHERE tags_json IS NOT NULL",
        ).fetchall()
        repaired = 0
        for row in rows:
            rid = str(row["id"])
            if rid in indexed:
                continue
            tags_json = row["tags_json"]
            if not tags_json:
                continue
            try:
                if not _json.loads(tags_json):
                    continue
            except (TypeError, ValueError):
                continue
            _upsert_record_tags(store.db._conn, rid, tags_json)
            repaired += 1
    return repaired


_OVERFLOW_MARKER = "interior page overflow"
_QUARANTINE_KEEP = 1


def _quarantine_on_page_overflow(store: Any, exc: Exception) -> None:
    import shutil
    import time as _time
    from pathlib import Path

    if _OVERFLOW_MARKER not in str(exc):
        return
    root = Path(getattr(store, "root", Path.home() / ".iai-mcp"))
    hippo_dir = root / "hippo"
    if not hippo_dir.exists():
        return
    quarantine_root = root / "quarantine-btree-overflow"
    quarantine_root.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in quarantine_root.iterdir() if p.is_dir())
    for old in existing[: max(0, len(existing) - (_QUARANTINE_KEEP - 1))]:
        shutil.rmtree(old, ignore_errors=True)
    dest = quarantine_root / _time.strftime("%Y%m%dT%H%M%SZ", _time.gmtime())
    dest.mkdir(parents=True, exist_ok=True)
    with store.db._conn_lock:
        for name in ("brain.sqlite3", "brain.sqlite3-wal", "brain.sqlite3-shm"):
            src = hippo_dir / name
            if src.exists():
                shutil.copy2(src, dest / name)
    (dest / "error.txt").write_text(str(exc)[:2000], encoding="utf-8")
    logger.warning(
        "btree-overflow forensics captured at %s — attach this image to a "
        "bug report about the engine delete path",
        dest,
    )


def _read_live_ids(store: Any) -> set[str]:
    from iai_mcp.store import RECORDS_TABLE

    live_ids: set[str] = set()
    with store.db._conn_lock:
        rows = store.db._conn.execute(
            f"SELECT id FROM {RECORDS_TABLE} WHERE tombstoned_at IS NULL",
        ).fetchall()
    for row in rows:
        live_ids.add(str(row["id"]))
    return live_ids


def _sweep_orphan_edges(store: Any) -> dict[str, Any]:
    from iai_mcp.store import EDGES_TABLE, _uuid_literal

    edges_scanned = 0
    skipped_unparseable = 0
    scanned_pairs: list[tuple[str, str]] = []

    edges_q = (
        store.db.open_table(EDGES_TABLE)
        .search()
        .select(["src", "dst"])
    )
    for batch in edges_q.to_batches(batch_size=_ORPHAN_SWEEP_EDGE_BATCH_SIZE):
        for e in batch.to_pylist():
            edges_scanned += 1
            src = e.get("src")
            dst = e.get("dst")
            try:
                src_lit = _uuid_literal(src)
                dst_lit = _uuid_literal(dst)
            except (ValueError, TypeError):
                skipped_unparseable += 1
                continue
            scanned_pairs.append((src_lit, dst_lit))

    live_ids = _read_live_ids(store)
    dead_ids: set[str] = set()
    for src_lit, dst_lit in scanned_pairs:
        if src_lit not in live_ids:
            dead_ids.add(src_lit)
        if dst_lit not in live_ids:
            dead_ids.add(dst_lit)

    orphan_edges_deleted = 0
    if dead_ids:
        live_ids_recheck = _read_live_ids(store)
        dead_ids -= live_ids_recheck

    if dead_ids:
        tbl = store.db.open_table(EDGES_TABLE)
        ordered = sorted(dead_ids)
        for column in ("src", "dst"):
            for chunk_start in range(0, len(ordered), _ORPHAN_SWEEP_DELETE_CHUNK_SIZE):
                chunk = ordered[chunk_start:chunk_start + _ORPHAN_SWEEP_DELETE_CHUNK_SIZE]
                in_list = ", ".join(f"'{d}'" for d in chunk)
                where = f"{column} IN ({in_list})"
                with store.db._conn_lock:
                    matched = store.db._conn.execute(
                        f"SELECT COUNT(*) FROM {EDGES_TABLE} WHERE {where}",
                    ).fetchone()
                matched_n = int(matched[0]) if matched is not None else 0
                if matched_n == 0:
                    continue
                tbl.delete(where=where)
                orphan_edges_deleted += matched_n

    payload: dict[str, Any] = {
        "action": "orphan_edge_sweep",
        "edges_scanned": edges_scanned,
        "orphan_edges_deleted": orphan_edges_deleted,
        "skipped_unparseable": skipped_unparseable,
    }

    if orphan_edges_deleted > 0:
        try:
            from iai_mcp.events import write_event

            write_event(store, "orphan_edge_sweep", payload, severity="info")
        except Exception as exc:  # noqa: BLE001
            logger.debug("orphan_edge_sweep event write failed: %s", exc)

    return payload

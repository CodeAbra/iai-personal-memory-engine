from __future__ import annotations

import logging
import os
import tempfile
import time
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from typing import Any, Iterator

from iai_mcp._spawn import spawn_context

logger = logging.getLogger(__name__)

HIPPO_COMPACT_INTERVAL_SEC: float = float(
    os.environ.get("IAI_MCP_HIPPO_COMPACT_INTERVAL_SEC", "3600.0"),
)

_HIPPO_TABLES_TO_COMPACT: tuple[str, ...] = ("records", "edges", "events")

_MAINTENANCE_SCAN_CACHE_KIB: int = 256


@contextmanager
def _bounded_scan_cache(db: Any) -> Iterator[None]:
    conn = getattr(db, "_conn", None) if db is not None else None
    pager = getattr(conn, "_pager", None) if conn is not None else None
    if conn is None or pager is None:
        yield
        return
    prior = getattr(pager, "_max_cached_pages", None)
    try:
        conn.execute(f"PRAGMA cache_size=-{_MAINTENANCE_SCAN_CACHE_KIB}")
        yield
    finally:
        try:
            pager.set_max_cached_pages(prior)
        except Exception:
            pass


def _measure_table_size_bytes(store: Any, table_name: str) -> int:
    try:
        db = getattr(store, "db", None)
        if db is None:
            return 0
        conn = getattr(db, "_conn", None)
        if conn is None:
            return 0
        try:
            row = conn.execute(
                "SELECT SUM(pgsize) FROM dbstat WHERE name = ?", (table_name,)
            ).fetchone()
            if row is not None and row[0] is not None:
                return int(row[0])
        except Exception:
            pass
        _COUNT_SQL: dict[str, str] = {
            "records": "SELECT COUNT(*) FROM records",
            "edges":   "SELECT COUNT(*) FROM edges",
            "events":  "SELECT COUNT(*) FROM events",
        }
        count_sql = _COUNT_SQL.get(table_name)
        if count_sql is not None:
            try:
                count_row = conn.execute(count_sql).fetchone()
                if count_row is not None:
                    return int(count_row[0]) * 256
            except Exception:
                pass
        return 0
    except (OSError, TypeError, AttributeError):
        return 0


_HNSW_WORKER_TIMEOUT_S: float = float(
    os.environ.get("IAI_MCP_HNSW_WORKER_TIMEOUT_S", "300.0")
)

_HNSW_WORKER_TIMEOUT_PER_1K_S: float = float(
    os.environ.get("IAI_MCP_HNSW_WORKER_TIMEOUT_PER_1K_S", "10.0")
)


def _worker_entry_hnsw(conn) -> None:  # noqa: ANN001
    from iai_mcp.hnsw_rebuild_worker import _worker_entry
    _worker_entry(conn)


def _rebuild_hnsw_in_child(db: Any) -> int:
    from iai_mcp.hippo import (
        HNSW_INITIAL_CAPACITY,
        HNSW_EF_CONSTRUCTION,
        HNSW_M,
        HNSW_EF,
        RECALL_INDEX_EF,
    )

    hippo_dir = getattr(db, "_hippo_dir", None)
    if hippo_dir is None:
        raise RuntimeError("db has no _hippo_dir; cannot locate SQLite file")
    db_path = str(hippo_dir / "brain.sqlite3")

    try:
        with db._conn_lock:
            count_row = db._conn.execute(
                "SELECT COUNT(*) FROM records"
                " WHERE tombstoned_at IS NULL"
                " AND COALESCE(embedding_pending, 0) = 0"
            ).fetchone()
        n_active = int(count_row[0]) if count_row else 0
    except Exception:  # noqa: BLE001
        n_active = 0

    cap = max(HNSW_INITIAL_CAPACITY, n_active * 2)
    timeout_s = min(
        _HNSW_WORKER_TIMEOUT_S + _HNSW_WORKER_TIMEOUT_PER_1K_S * (n_active / 1000.0),
        3600.0,
    )

    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=str(hippo_dir), suffix=".hnsw.child.tmp"
    )
    os.close(tmp_fd)
    rebuild_lock = getattr(db, "_rebuild_lock", None)
    if rebuild_lock is not None:
        rebuild_lock.acquire()
    journal_opened = False
    try:
        if hasattr(db, "_ann_journal"):
            with db._hnsw_lock:
                db._ann_journal = []
            journal_opened = True
        ctx = spawn_context()
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        process = ctx.Process(
            target=_worker_entry_hnsw,
            args=(child_conn,),
            daemon=True,
        )
        process.start()
        child_conn.close()

        parent_conn.send(("params", {
            "db_path": db_path,
            "tmp_path": tmp_path,
            "embed_dim": db._embed_dim,
            "hnsw_m": HNSW_M,
            "ef_construction": HNSW_EF_CONSTRUCTION,
            "ef": max(HNSW_EF, RECALL_INDEX_EF),
            "capacity": cap,
        }))

        deadline = time.monotonic() + timeout_s
        result_kind: str | None = None
        result_payload: Any = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                process.terminate()
                process.join(timeout=2.0)
                raise RuntimeError(
                    f"hnsw child worker timed out after {timeout_s:.0f}s"
                )
            if parent_conn.poll(min(remaining, 1.0)):
                result_kind, result_payload = parent_conn.recv()
                break

        parent_conn.close()
        process.join(timeout=5.0)

        if result_kind == "error":
            raise RuntimeError(f"hnsw child worker error: {result_payload}")
        if result_kind != "done":
            raise RuntimeError(f"hnsw child worker unexpected envelope: {result_kind!r}")

        if process.exitcode != 0:
            raise RuntimeError(f"hnsw child worker exited with code {process.exitcode}")

        rebuilt_count: int = int((result_payload or {}).get("rebuilt_count", 0))

        from iai_mcp.hippo import _vecindex
        new_index = _vecindex.Index(space="cosine", dim=db._embed_dim)
        new_index.load_index(tmp_path, max_elements=cap, allow_replace_deleted=True)
        new_index.set_ef(max(HNSW_EF, RECALL_INDEX_EF))
        new_index.set_num_threads(1)
        new_label_map = db._load_label_map_from_sqlite()

        with db._hnsw_lock:
            journal = db._ann_journal if journal_opened else None
            if journal_opened:
                db._ann_journal = None
            if journal:
                db._apply_ann_journal(new_index, journal, new_label_map)
            standby = getattr(db, "_hnsw_standby", None)
            if standby is None:
                db._hnsw = new_index
            else:
                db._hnsw, db._hnsw_standby = new_index, db._hnsw
            db._label_map = new_label_map

        hnsw_path = str(getattr(db, "_hnsw_path", None) or tmp_path)
        renamed = False
        try:
            os.replace(tmp_path, hnsw_path)
            renamed = True
        except OSError as exc:
            logger.warning("hnsw_rebuild_atomic_rename_failed: %s", exc)

        if not renamed:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        return rebuilt_count

    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    finally:
        if journal_opened:
            with db._hnsw_lock:
                db._ann_journal = None
        if rebuild_lock is not None:
            rebuild_lock.release()


def optimize_hippo_storage(
    store: Any,
    *,
    retention: timedelta | None = None,
    max_versions: int | None = None,
    delete_unverified: bool = False,
) -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}
    db = getattr(store, "db", None)

    overall_t0 = time.monotonic()

    with _bounded_scan_cache(db):
        per_table_before: dict[str, tuple[int, int]] = {}
        for table_name in _HIPPO_TABLES_TO_COMPACT:
            try:
                if db is None:
                    raise RuntimeError("store has no .db attribute")
                tbl = db.open_table(table_name)
                rows = int(tbl.count_rows())
                size = _measure_table_size_bytes(store, table_name)
                per_table_before[table_name] = (rows, size)
            except Exception:
                per_table_before[table_name] = (0, 0)

        _intent_lock_path = None
        if db is not None:
            hippo_dir = getattr(db, "_hippo_dir", None)
            if hippo_dir is not None:
                from iai_mcp.lock_protocol import (  # noqa: PLC0415
                    clear_consolidation_intent,
                    set_consolidation_intent,
                )
                _intent_lock_path = hippo_dir / ".lock"
                set_consolidation_intent(_intent_lock_path)

        db_compaction_error: str | None = None
        vacuum_elapsed: float = 0.0
        vacuum_skipped_foreground = False
        try:
            try:
                from iai_mcp.concurrency import foreground_recent  # noqa: PLC0415
                vacuum_skipped_foreground = foreground_recent(window_s=0.0)
            except ImportError:
                vacuum_skipped_foreground = False

            conn = db._conn
            conn_lock = getattr(db, "_conn_lock", None)
            _lock_ctx = conn_lock if conn_lock is not None else nullcontext()
            with _lock_ctx:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                if not vacuum_skipped_foreground:
                    if conn.in_transaction:
                        logger.warning(
                            "hippo_compact_implicit_commit: VACUUM requires no open transaction; "
                            "committing outer transaction before VACUUM."
                        )
                        conn.execute("COMMIT")
                    vac_t0 = time.monotonic()
                    conn.execute("VACUUM")
                    vacuum_elapsed = round(time.monotonic() - vac_t0, 3)
                else:
                    logger.info(
                        "hippo_compact: VACUUM deferred — foreground client "
                        "recently active; next cycle retries."
                    )
        except Exception as exc:
            db_compaction_error = f"{type(exc).__name__}: {exc}"[:500]
            logger.warning("hippo_compact_failed: %s", db_compaction_error)
        finally:
            if _intent_lock_path is not None:
                clear_consolidation_intent(_intent_lock_path)

        hnsw_error: str | None = None
        hnsw_elapsed: float = 0.0
        try:
            if db is not None:
                hnsw_t0 = time.monotonic()
                _rebuild_hnsw_in_child(db)
                hnsw_elapsed = round(time.monotonic() - hnsw_t0, 3)
        except Exception as exc:
            hnsw_error = f"{type(exc).__name__}: {exc}"[:500]
            logger.warning("hippo_hnsw_rebuild_failed: %s", hnsw_error)

        for table_name in _HIPPO_TABLES_TO_COMPACT:
            rows_before, size_before = per_table_before.get(table_name, (0, 0))
            per_table: dict[str, Any] = {
                "rows_before": rows_before,
                "rows_after": rows_before,
                "size_bytes_before": size_before,
                "size_bytes_after": 0,
                "vacuum_elapsed_sec": vacuum_elapsed,
                "hnswlib_rebuild_elapsed_sec": hnsw_elapsed,
                "elapsed_sec": round(time.monotonic() - overall_t0, 3),
            }
            try:
                if db is None:
                    raise RuntimeError("store has no .db attribute")
                tbl = db.open_table(table_name)
                per_table["rows_after"] = int(tbl.count_rows())
                per_table["size_bytes_after"] = _measure_table_size_bytes(
                    store, table_name,
                )
            except Exception as exc:
                per_table["error"] = (
                    f"post_compact_measurement_failed: "
                    f"{type(exc).__name__}: {exc}"
                )[:500]
            if db_compaction_error and "error" not in per_table:
                per_table["error"] = f"db_compact_failed: {db_compaction_error}"
            if hnsw_error and "error" not in per_table:
                per_table["error"] = f"hnsw_rebuild_failed: {hnsw_error}"
            report[table_name] = per_table

    return report


def optimize_lance_storage(store: Any, **kwargs: Any) -> "dict[str, dict[str, Any]]":
    import warnings
    warnings.warn(
        "optimize_lance_storage is deprecated; use optimize_hippo_storage",
        DeprecationWarning,
        stacklevel=2,
    )
    return optimize_hippo_storage(store, **kwargs)


def symmetrize_self_loops(
    store: Any, *, dry_run: bool = True,
) -> dict[str, Any]:
    from uuid import UUID

    db = store.db
    records_tbl = db.open_table("records")
    edges_tbl = db.open_table("edges")

    records_df = records_tbl.to_pandas()
    edges_df = edges_tbl.to_pandas()

    records_ids = set(records_df["id"].astype(str))
    if len(edges_df) > 0:
        self_loops_df = edges_df[
            (edges_df["edge_type"] == "hebbian")
            & (edges_df["src"] == edges_df["dst"])
        ]
        self_loop_ids = set(self_loops_df["src"].astype(str))
    else:
        self_loop_ids = set()

    missing = sorted(records_ids - self_loop_ids)
    result: dict[str, Any] = {
        "records_total": len(records_ids),
        "self_loops_present": len(self_loop_ids & records_ids),
        "self_loops_pending": len(missing),
        "self_loops_inserted": 0,
        "dry_run": bool(dry_run),
    }

    if dry_run or not missing:
        return result

    pairs = [(UUID(rid), UUID(rid)) for rid in missing]
    store.boost_edges(pairs, delta=0.1, edge_type="hebbian")
    result["self_loops_inserted"] = len(missing)
    return result


def optimize_lance_storage(store: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
    import warnings

    warnings.warn(
        "optimize_lance_storage is deprecated; use optimize_hippo_storage instead",
        DeprecationWarning,
        stacklevel=2,
    )
    return optimize_hippo_storage(store, **kwargs)

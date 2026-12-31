from __future__ import annotations

import logging
import os
from iai_mcp import _sqlite_stdlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


_ALL_TABLES: tuple[str, ...] = (
    "records",
    "edges",
    "events",
    "budget_ledger",
    "ratelimit_ledger",
    "_hippo_meta",
)

_EVENTS_TS_COLUMN = "ts"


def normalize_prune_cutoff(value: str) -> str:
    """A parse failure must never be silently treated as "keep everything" or "keep nothing"."""
    from iai_mcp.store._store import _normalize_ts_for_compare

    try:
        canonical = _normalize_ts_for_compare(value)
    except ValueError as exc:
        raise ValueError(
            "--prune-telemetry-before must be an ISO-8601 UTC datetime "
            "string (e.g. '2026-05-01T09:00:00+00:00') or the stored form "
            f"(e.g. '2026-05-01 09:00:00.000000+00:00'); got {value!r}"
        ) from exc
    return canonical.replace("T", " ")


@dataclass
class MigrateReport:
    rows_copied: dict[str, int] = field(default_factory=dict)
    max_vec_label: int = 0
    elapsed_sec: float = 0.0
    peak_rss_mb: float = 0.0
    prewarm_done: bool = False
    prewarm_elapsed_sec: float = 0.0
    cache_deleted: bool = False
    cache_invalidation_reason: str = "no_cache"
    col_index_persisted: bool = False
    col_index_persist_error: str = ""


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:  # noqa: BLE001
        return 0.0


def _dst_db_path(dst_root: str | Path) -> Path:
    return Path(dst_root) / "hippo" / "brain.sqlite3"


_log = logging.getLogger(__name__)


def _invalidate_stale_runtime_graph_cache(
    dst_root: str | Path,
    migrated_active_count: int,
) -> tuple[bool, str]:
    from iai_mcp.runtime_graph_cache import _cache_path, _load_and_decrypt_cache
    from iai_mcp.retrieve import _within_drift_tolerance

    class _CacheProbeStore:
        def __init__(self, root: Path) -> None:
            self.root = root
            self.user_id = "default"
            self._crypto_key = None

    try:
        cache_path = _cache_path(_CacheProbeStore(Path(dst_root)))
        if not cache_path.exists():
            return False, "no_cache"

        probe = _CacheProbeStore(Path(dst_root))
        data = _load_and_decrypt_cache(probe)
        if data is None:
            cache_path.unlink(missing_ok=True)
            return True, "unreadable"

        payload_record_count_raw = data.get("payload_record_count")
        if not isinstance(payload_record_count_raw, int):
            cache_path.unlink(missing_ok=True)
            return True, "unreadable"

        cached_count = int(payload_record_count_raw)
        if not _within_drift_tolerance(cached_count, int(migrated_active_count)):
            cache_path.unlink(missing_ok=True)
            return True, "drift"

        return False, "within_tolerance"
    except Exception:  # noqa: BLE001
        _log.warning(
            "runtime graph cache invalidation check failed; leaving cache "
            "file untouched (first daemon boot will re-check drift lazily)",
            exc_info=True,
        )
        return False, "check_failed"


def _persist_col_index(dst: "object", report: MigrateReport) -> None:
    conn = getattr(dst, "_conn", None)
    persist = getattr(conn, "persist_col_indexes", None)
    if not callable(persist):
        return

    from contextlib import nullcontext

    lock = getattr(dst, "_conn_lock", None)
    lock_ctx = lock if lock is not None else nullcontext()
    try:
        with lock_ctx:
            persist()
        report.col_index_persisted = True
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "records.colindex persist failed at migrate finalize; first "
            "daemon boot will pay a one-time cold rebuild (migrated data is "
            "intact): %s",
            exc,
            exc_info=True,
        )
        report.col_index_persist_error = str(exc)[:200]


def _prewarm_graph_cache(
    dst_root: str | Path,
    report: MigrateReport,
    current_peak_rss: float,
    *,
    src_root: str | Path | None = None,
) -> float:
    import time as _time

    from iai_mcp.migrate._to_lilli_verify import _plant_keys_for_recall, _unplant_keys

    dst_root = Path(dst_root)
    planted: list[Path] = []
    if src_root is not None:
        try:
            from iai_mcp.crypto import CryptoKey

            source_key = CryptoKey(store_root=Path(src_root)).get_or_create()
            planted = _plant_keys_for_recall(source_key, [dst_root])
        except Exception:  # noqa: BLE001
            planted = []

    try:
        from iai_mcp.store import MemoryStore
        from iai_mcp.retrieve import build_runtime_graph
        from iai_mcp import runtime_graph_cache

        t_pw0 = _time.monotonic()
        store = MemoryStore(dst_root)
        try:
            active = store.active_records_count()
            if active == 0:
                _log.warning(
                    "runtime graph cache pre-warm skipped: migrated store has "
                    "no active records"
                )
                return current_peak_rss
            build_runtime_graph(store)
            cache_persisted = runtime_graph_cache._cache_path(store).exists()
        finally:
            try:
                store.db.close()
            except Exception:  # noqa: BLE001
                pass

        if not cache_persisted:
            _log.warning(
                "runtime graph cache pre-warm ran but did not persist a "
                "cache file; first daemon boot will perform a cold rebuild"
            )
            return current_peak_rss

        elapsed = _time.monotonic() - t_pw0
        report.prewarm_done = True
        report.prewarm_elapsed_sec = elapsed
        sampled = _rss_mb()
        if sampled > current_peak_rss:
            current_peak_rss = sampled

    except Exception:  # noqa: BLE001
        _log.warning(
            "runtime graph cache pre-warm failed; first daemon boot will "
            "perform a cold rebuild (migrated data is intact)",
            exc_info=True,
        )
    finally:
        _unplant_keys(planted)

    return current_peak_rss


def migrate_sqlite_to_lilli(
    src_db: str | Path,
    dst_root: str | Path,
    *,
    batch: int = 500,
    prune_telemetry_before: Optional[str] = None,
) -> MigrateReport:
    if prune_telemetry_before is not None:
        prune_telemetry_before = normalize_prune_cutoff(prune_telemetry_before)

    src_db = Path(src_db).resolve()
    dst_db = _dst_db_path(dst_root).resolve()

    if src_db == dst_db:
        raise ValueError("source and destination resolve to the same store")

    from iai_mcp.hippo._db import _resolve_effective_driver  # noqa: PLC0415

    if _resolve_effective_driver(str(src_db)) == "lilli":
        raise ValueError(
            f"{src_db} is already a native lilli store -- nothing to migrate. "
            "Use 'iai-mcp migrate-to-lilli --swap' if you meant to cut over "
            "the live store instead."
        )

    if dst_db.exists():
        raise ValueError(
            f"destination store already exists at {dst_db}: "
            "migrate_sqlite_to_lilli requires a FRESH destination root"
        )

    t0 = time.monotonic()
    report = MigrateReport()
    peak_rss = _rss_mb()

    src = _sqlite_stdlib.connect(f"file:{src_db}?mode=ro", uri=True)
    src.row_factory = _sqlite_stdlib.Row

    saved_store = os.environ.get("IAI_MCP_STORE")
    saved_driver = os.environ.get("LILLI_STORAGE_DRIVER")
    os.environ["IAI_MCP_STORE"] = str(dst_root)
    os.environ["LILLI_STORAGE_DRIVER"] = "lilli"

    try:
        from iai_mcp.hippo import HippoDB

        dst = HippoDB(dst_root)
        try:
            for table in _ALL_TABLES:
                cols = [
                    r["name"]
                    for r in src.execute(f"PRAGMA table_info({table})").fetchall()
                ]
                if not cols:
                    continue
                cl = ", ".join(cols)
                ph = ", ".join("?" for _ in cols)
                verb = "INSERT OR REPLACE" if table == "_hippo_meta" else "INSERT"
                ins = f"{verb} INTO {table} ({cl}) VALUES ({ph})"

                if (
                    table == "events"
                    and prune_telemetry_before is not None
                    and _EVENTS_TS_COLUMN in cols
                ):
                    cur = src.execute(
                        f"SELECT {cl} FROM {table} "
                        f"WHERE {_EVENTS_TS_COLUMN} >= ?",
                        (prune_telemetry_before,),
                    )
                else:
                    cur = src.execute(f"SELECT {cl} FROM {table}")

                copied = 0
                max_vec = 0
                with dst._conn_lock:
                    while True:
                        rows = cur.fetchmany(batch)
                        if not rows:
                            break
                        dst._conn.executemany(
                            ins, [tuple(r[c] for c in cols) for r in rows]
                        )
                        dst._conn.commit()
                        copied += len(rows)
                        if table == "records" and "vec_label" in cols:
                            for r in rows:
                                if r["vec_label"] is not None:
                                    max_vec = max(max_vec, int(r["vec_label"]))
                        sampled = _rss_mb()
                        if sampled > peak_rss:
                            peak_rss = sampled

                report.rows_copied[table] = copied

                if table == "records" and max_vec > 0:
                    report.max_vec_label = max_vec
                    set_hwm = getattr(dst._conn, "set_vec_label_hwm", None)
                    if callable(set_hwm):
                        set_hwm("records", max_vec)

            dst._rebuild_index_from_sqlite()
            sampled = _rss_mb()
            if sampled > peak_rss:
                peak_rss = sampled

            with dst._conn_lock:
                _active_row = dst._conn.execute(
                    "SELECT COUNT(*) FROM records"
                    " WHERE tombstoned_at IS NULL"
                    " AND COALESCE(embedding_pending, 0) = 0"
                ).fetchone()
            migrated_active_count = int(_active_row[0]) if _active_row else 0
            (
                report.cache_deleted,
                report.cache_invalidation_reason,
            ) = _invalidate_stale_runtime_graph_cache(
                dst_root, migrated_active_count
            )

            peak_rss = _prewarm_graph_cache(
                dst_root, report, peak_rss, src_root=src_db.parent.parent
            )

            _persist_col_index(dst, report)
        finally:
            dst.close()
    finally:
        src.close()
        if saved_store is None:
            os.environ.pop("IAI_MCP_STORE", None)
        else:
            os.environ["IAI_MCP_STORE"] = saved_store
        if saved_driver is None:
            os.environ.pop("LILLI_STORAGE_DRIVER", None)
        else:
            os.environ["LILLI_STORAGE_DRIVER"] = saved_driver

    report.elapsed_sec = time.monotonic() - t0
    report.peak_rss_mb = peak_rss
    return report

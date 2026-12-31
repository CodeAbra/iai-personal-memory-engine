from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from typing import Any, Callable

from iai_mcp.lifecycle_event_log import _LIVENESS_SPEC_VERSION
from iai_mcp.lilli.cycle.sleep_pipeline import SleepStep

logger = logging.getLogger(__name__)


def _persist_col_indexes(self, result: dict[str, Any]) -> None:
    db = getattr(self._store, "db", None)
    if db is None or getattr(db, "_storage_driver", "stdlib") != "lilli":
        return
    conn = getattr(db, "_conn", None)
    if conn is None or not hasattr(conn, "persist_col_indexes"):
        return

    lock = getattr(db, "_conn_lock", None)
    lock_ctx = lock if lock is not None else nullcontext()
    t0 = time.monotonic()
    try:
        with lock_ctx:
            conn.persist_col_indexes()
        result["colindex_persist_elapsed_sec"] = round(time.monotonic() - t0, 3)
    except Exception as exc:  # noqa: BLE001
        logger.warning("colindex_persist_failed: %s", exc, exc_info=True)
        result["colindex_persist_error"] = str(exc)[:200]


def _recycle_ro_pool(self, result: dict[str, Any]) -> None:
    db = getattr(self._store, "db", None)
    if db is None or getattr(db, "_storage_driver", "stdlib") != "lilli":
        return
    pool = getattr(db, "_ro_pool", None)
    if pool is None:
        return
    t0 = time.monotonic()
    try:
        pool.recycle()
        result["ro_pool_recycle_elapsed_sec"] = round(time.monotonic() - t0, 3)
    except Exception as exc:  # noqa: BLE001
        logger.warning("ro_pool_recycle_failed: %s", exc, exc_info=True)
        result["ro_pool_recycle_error"] = str(exc)[:200]


def _prewarm_recall_read_model(
    self,
    result: dict[str, Any],
    interrupt_check: Callable[[], bool] | None,
) -> None:
    def _foreground_waiting() -> bool:
        return bool(interrupt_check and interrupt_check())

    t0 = time.monotonic()
    try:
        if _foreground_waiting():
            result["structural_prewarm_skipped"] = "foreground"
        else:
            from iai_mcp import runtime_graph_cache

            runtime_graph_cache.load_recall_structural(self._store)
            result["structural_prewarm_elapsed_sec"] = round(time.monotonic() - t0, 3)
    except Exception as exc:  # noqa: BLE001
        logger.warning("structural_prewarm_failed: %s", exc, exc_info=True)
        result["structural_prewarm_error"] = str(exc)[:200]
    t1 = time.monotonic()
    try:
        if _foreground_waiting():
            result["bundle_prewarm_skipped"] = "foreground"
        else:
            from iai_mcp import retrieve

            self._store._warm_graph_bundle = None
            retrieve.build_runtime_graph(self._store)
            result["bundle_prewarm_elapsed_sec"] = round(time.monotonic() - t1, 3)
    except Exception as exc:  # noqa: BLE001
        logger.warning("bundle_prewarm_failed: %s", exc, exc_info=True)
        result["bundle_prewarm_error"] = str(exc)[:200]
    t2 = time.monotonic()
    try:
        exact = getattr(self._store, "_exact_index", None)
        if exact is not None and not exact.is_warm:
            if _foreground_waiting():
                result["exact_prewarm_skipped"] = "foreground"
            else:
                self._store._build_exact_index_sync()
                result["exact_prewarm_elapsed_sec"] = round(time.monotonic() - t2, 3)
    except Exception as exc:  # noqa: BLE001
        logger.warning("exact_prewarm_failed: %s", exc, exc_info=True)
        result["exact_prewarm_error"] = str(exc)[:200]


def step_recall_index_rebuild(
    self, interrupt_check: Callable[[], bool] | None,
) -> tuple[bool, dict[str, Any]]:
    if self._check_interrupt(SleepStep.RECALL_INDEX_REBUILD, 0, interrupt_check):
        return False, {}

    try:
        from iai_mcp import runtime_graph_cache

        result = runtime_graph_cache._rebuild_and_save_rgc(self._store)
        _persist_col_indexes(self, result)
        _recycle_ro_pool(self, result)
        _prewarm_recall_read_model(self, result, interrupt_check)
        try:
            self._store.lexical_search("nightly lexical warm-up", k=1)
            result["lexical_index_warm"] = True
        except Exception as lex_exc:  # noqa: BLE001
            logger.debug("lexical warm-up failed: %s", lex_exc)

        try:
            self._event_log.append({
                "event": "promise_liveness",
                "promise": "warm_bm25_nightly",
                "liveness_candidates": 1,
                "liveness_processed": 1 if result.get("lexical_index_warm") else 0,
                "liveness_spec_version": _LIVENESS_SPEC_VERSION,
            })
        except (OSError, ValueError) as exc:
            logger.debug("best-effort promise_liveness event failed: %s", exc)

        return True, result

    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "recall_index_rebuild step failed: %s", exc, exc_info=True,
        )
        return True, {"error": str(exc)[:200], "rebuilt": False}

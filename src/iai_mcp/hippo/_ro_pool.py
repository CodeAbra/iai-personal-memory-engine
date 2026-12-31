from __future__ import annotations

import logging
import os
import queue
import threading
import time as _time
from typing import Any

from iai_mcp import errors

_log = logging.getLogger(__name__)


def _slow_ro_execute_log_ms() -> float:
    try:
        return float(os.environ.get("IAI_MCP_SLOW_RO_EXECUTE_LOG_MS", "400"))
    except ValueError:
        return 400.0

RO_POOL_SIZE_DEFAULT = 8

_RO_SNAPSHOT_FENCE_MARKER = "read-only snapshot invalidated"

try:
    from iai_mcp_native.engine import SnapshotFenceError as _SnapshotFenceError
except Exception:  # noqa: BLE001
    _SnapshotFenceError = ()


def _is_snapshot_fence(exc: BaseException) -> bool:
    if _SnapshotFenceError and isinstance(exc, _SnapshotFenceError):
        return True
    return _RO_SNAPSHOT_FENCE_MARKER in str(exc)

_MAX_FENCE_REOPEN_ATTEMPTS = 8


def _pool_size() -> int:
    raw = os.environ.get("IAI_MCP_RO_POOL_SIZE")
    if raw is None:
        return RO_POOL_SIZE_DEFAULT
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return RO_POOL_SIZE_DEFAULT
    return val if val > 0 else RO_POOL_SIZE_DEFAULT


def _pool_off() -> bool:
    return os.environ.get("IAI_MCP_RO_POOL_OFF", "").strip() in ("1", "true", "TRUE", "yes")


#: Default per-slot page-cache bound, in KiB (negative-KiB `PRAGMA cache_size`
#: semantics). 16 MiB per slot bounds the pool's total page-cache ceiling at
#: RO_POOL_SIZE * 16 MiB = 128 MiB rather than leaving eight unbounded caches
#: resident for the daemon's life. Measured on a 12k-record / 48 MB store: a
#: full-store scan retains +368 MB unbounded vs +6 MB at this bound, with
#: identical row counts. Override with IAI_MCP_RO_POOL_CACHE_KIB; 0 restores
#: the previous unbounded behaviour.
RO_POOL_CACHE_KIB_DEFAULT = 16384


def _slot_cache_kib() -> int:
    """Per-slot page-cache bound in KiB; <=0 means unbounded."""
    raw = os.environ.get("IAI_MCP_RO_POOL_CACHE_KIB")
    if raw is None:
        return RO_POOL_CACHE_KIB_DEFAULT
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return RO_POOL_CACHE_KIB_DEFAULT
    return val


def _bound_slot_page_cache(conn: Any) -> None:
    """Bound a freshly opened read-only slot's engine page cache.

    ``HippoDB.__init__`` issues ``PRAGMA cache_size=-65536`` on its writer
    connection, but this pool does not go through it: ``get_lilli_raw_conn``
    opens a dedicated lock-free handle, so every slot was constructed with the
    pager's ``_max_cached_pages`` unset (None = unbounded). LilliBrain's Pager
    holds a dict of whole pages as ``bytearray``, and because that retention is
    engine-side rather than a Python cycle, ``gc.collect()`` cannot reclaim it
    (measured: 0.0 MiB reclaimed across 108 relief records). The engine's own
    ``PRAGMA cache_size`` handler calls ``Pager.set_max_cached_pages`` with
    LRU eviction, so this uses the sanctioned mechanism rather than a new one.

    Best-effort: a bound failure must never prevent the slot from opening.
    """
    kib = _slot_cache_kib()
    if kib <= 0:
        return
    try:
        conn.execute(f"PRAGMA cache_size=-{kib}")
    except Exception:  # noqa: BLE001 -- bound is advisory, never fatal
        _log.debug("RoConnPool: page-cache bound failed for slot")


class _Slot:
    __slots__ = ("conn", "generation")

    def __init__(self, conn: Any, generation: int) -> None:
        self.conn = conn
        self.generation = generation


class RoConnPool:
    def __init__(self, path: str, size: int | None = None) -> None:
        self._path = path
        self._size = size if size is not None and size > 0 else _pool_size()
        self._queue: "queue.Queue[_Slot]" = queue.Queue(maxsize=self._size)
        self._filled = 0
        self._fill_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._generation = 0
        self._closed = False
        self.fence_reopen_count = 0
        self.slot_refresh_count = 0
        self.slot_reopen_count = 0
        self.writer_fallback_count = 0

    @staticmethod
    def _fence_backoff(attempts: int) -> None:
        import time as _time

        _time.sleep(min(0.05, 0.005 * attempts))

    def _open_slot(self) -> Any:
        from iai_mcp.lillibrain.connection import get_lilli_raw_conn

        conn = get_lilli_raw_conn(self._path, read_only=True, ro_pool_size=self._size)
        if conn is None:
            raise RuntimeError(
                f"RoConnPool: no lilli engine connection available for {self._path!r}"
            )
        _bound_slot_page_cache(conn)
        return conn

    def _close_slot_conn(self, conn: Any) -> None:
        close = getattr(conn, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass

    def _current_generation(self) -> int:
        with self._gen_lock:
            return self._generation

    def _ensure_filled(self) -> None:
        """Called from every ``borrow()`` while ``_filled < _size``, independent of whether the queue is currently empty -- growth must not stall once the pool has produced its first released slot."""
        with self._fill_lock:
            if self._filled >= self._size:
                return
            gen = self._current_generation()
            slot = _Slot(self._open_slot(), gen)
            self._queue.put_nowait(slot)
            self._filled += 1

    class _FenceRetryingConn:
        __slots__ = ("_pool", "_borrowed")

        def __init__(self, pool: "RoConnPool", borrowed: "RoConnPool._Borrowed") -> None:
            self._pool = pool
            self._borrowed = borrowed

        def execute(self, sql: str, params=()):
            attempts = 0
            while True:
                try:
                    _conn = self._borrowed._slot.conn
                    _t0 = _time.perf_counter()
                    _cells0: "int | None" = None
                    try:
                        _cells0 = int(_conn.cells_visited_count())
                    except Exception:  # noqa: BLE001
                        pass
                    result = _conn.execute(sql, params)
                    _ms = (_time.perf_counter() - _t0) * 1000.0
                    if _ms >= _slow_ro_execute_log_ms():
                        _idx = "n/a"
                        try:
                            _cells = (
                                int(_conn.cells_visited_count()) - _cells0
                                if _cells0 is not None
                                else -1
                            )
                            _idx = (
                                f"id_ready={_conn.id_index_ready('records')} "
                                f"col_ready={_conn.col_index_ready('records')} "
                                f"cells={_cells}"
                            )
                        except Exception:  # noqa: BLE001
                            pass
                        _log.warning(
                            "slow RO execute: %.0fms pid=%d thread=%s %s sql=%s",
                            _ms, os.getpid(), threading.current_thread().name,
                            _idx, sql[:120],
                        )
                    return result
                except errors.OperationalError as exc:
                    if not _is_snapshot_fence(exc):
                        raise
                    attempts += 1
                    if attempts > _MAX_FENCE_REOPEN_ATTEMPTS:
                        raise
                    _log.debug(
                        "RoConnPool: fence hit on caller's own query (attempt "
                        "%d/%d), reopening slot: %s",
                        attempts,
                        _MAX_FENCE_REOPEN_ATTEMPTS,
                        exc,
                    )
                    self._pool.fence_reopen_count += 1
                    self._pool._fence_backoff(attempts)
                    self._pool._refresh_or_reopen_slot(
                        self._borrowed._slot, self._pool._current_generation()
                    )

        def __getattr__(self, name: str):
            return getattr(self._borrowed._slot.conn, name)

    class _Borrowed:
        def __init__(self, pool: "RoConnPool", slot: _Slot) -> None:
            self._pool = pool
            self._slot = slot

        def __enter__(self) -> Any:
            return RoConnPool._FenceRetryingConn(self._pool, self)

        def __exit__(self, exc_type, exc, tb) -> bool:
            self._pool._release(self._slot)
            return False

    def borrow(self) -> "RoConnPool._Borrowed":
        if self._filled < self._size:
            self._ensure_filled()
        slot = self._queue.get()
        try:
            return self._borrow_prepared(slot)
        except BaseException:
            self._close_slot_conn(slot.conn)
            with self._fill_lock:
                self._filled = max(0, self._filled - 1)
            raise

    def _borrow_prepared(self, slot: "_Slot") -> "RoConnPool._Borrowed":
        current_gen = self._current_generation()
        if slot.generation < current_gen:
            self._refresh_or_reopen_slot(slot, current_gen)

        attempts = 0
        while True:
            try:
                slot.conn.execute("SELECT 1 FROM records LIMIT 1")
                break
            except errors.OperationalError as exc:
                if _RO_SNAPSHOT_FENCE_MARKER not in str(exc):
                    raise
                attempts += 1
                if attempts > _MAX_FENCE_REOPEN_ATTEMPTS:
                    _log.debug(
                        "RoConnPool.borrow: fence retry exhausted after "
                        "%d attempts, raising for writer-path fallback: %s",
                        attempts - 1,
                        exc,
                    )
                    raise
                _log.debug(
                    "RoConnPool.borrow: read-only snapshot fence hit "
                    "(attempt %d/%d), reopening slot: %s",
                    attempts,
                    _MAX_FENCE_REOPEN_ATTEMPTS,
                    exc,
                )
                self.fence_reopen_count += 1
                self._fence_backoff(attempts)
                self._refresh_or_reopen_slot(slot, self._current_generation())

        return RoConnPool._Borrowed(self, slot)

    def _refresh_or_reopen_slot(self, slot: "_Slot", target_gen: int) -> None:
        refreshed = False
        _refresh = getattr(slot.conn, "refresh", None)
        if callable(_refresh):
            try:
                _refresh()
                refreshed = True
            except Exception as exc:  # noqa: BLE001
                _log.debug(
                    "RoConnPool: slot refresh failed, reopening instead: %s", exc
                )
        if refreshed:
            self.slot_refresh_count += 1
        else:
            self.slot_reopen_count += 1
            self._close_slot_conn(slot.conn)
            slot.conn = self._open_slot()
        slot.generation = target_gen

    def _release(self, slot: _Slot) -> None:
        if self._closed:
            self._close_slot_conn(slot.conn)
            return
        try:
            self._queue.put_nowait(slot)
        except queue.Full:  # pragma: no cover
            self._close_slot_conn(slot.conn)
            with self._fill_lock:
                self._filled = max(0, self._filled - 1)

    def mark_stale(self) -> None:
        with self._gen_lock:
            self._generation += 1

    def recycle(self) -> None:
        try:
            self.mark_stale()
            gen = self._current_generation()
            drained: list[_Slot] = []
            while True:
                try:
                    drained.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            for slot in drained:
                try:
                    self._close_slot_conn(slot.conn)
                    slot.conn = self._open_slot()
                    slot.generation = gen
                except Exception as exc:  # noqa: BLE001
                    _log.debug("RoConnPool.recycle: slot reopen failed: %s", exc)
                    with self._fill_lock:
                        self._filled = max(0, self._filled - 1)
                    continue
                try:
                    self._queue.put_nowait(slot)
                except queue.Full:  # pragma: no cover
                    self._close_slot_conn(slot.conn)
        except Exception as exc:  # noqa: BLE001
            _log.debug("RoConnPool.recycle failed: %s", exc)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while True:
            try:
                slot = self._queue.get_nowait()
            except queue.Empty:
                break
            self._close_slot_conn(slot.conn)
        self._filled = 0

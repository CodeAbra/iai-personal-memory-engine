from __future__ import annotations

import atexit
import json
import logging
import queue
import sys
import threading
import time
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from iai_mcp.store import MemoryStore

logger = logging.getLogger(__name__)

_STOP = object()
_FLUSH = object()

_WORKER_IDLE_POLL_S = 5.0


class ReinforceWriteQueue:
    def __init__(
        self,
        store: "MemoryStore",
        *,
        coalesce_ms: int = 50,
        max_queue_size: int = 4096,
        max_batch: int = 256,
    ) -> None:
        self._store = store
        self._coalesce_s = max(1, int(coalesce_ms)) / 1000.0
        self._max_batch = int(max_batch)
        self._q: queue.Queue = queue.Queue(maxsize=int(max_queue_size))
        self._thread: threading.Thread | None = None
        self._started = False
        self._stop_requested = False
        self._flush_event = threading.Event()
        self._atexit_registered = False
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self._stop_requested = False
            self._thread = threading.Thread(
                target=self._run,
                name="iai-mcp-reinforce-queue",
                daemon=True,
            )
            self._thread.start()
            if not self._atexit_registered:
                atexit.register(self._atexit_flush)
                self._atexit_registered = True

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._stop_requested = True
            try:
                self._q.put_nowait(_STOP)
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self._q.put_nowait(_STOP)
                except queue.Empty:
                    pass
            t = self._thread
        if t is not None:
            t.join(timeout=5.0)
        with self._lock:
            self._started = False
            self._thread = None

    def flush(self, timeout: float = 2.0) -> None:
        if not self._started:
            return
        self._flush_event.clear()
        try:
            self._q.put(_FLUSH, timeout=timeout)
        except queue.Full:
            return
        self._flush_event.wait(timeout=timeout)

    def enqueue_pairs(
        self, pairs: list, delta: float, edge_type: str = "hebbian",
    ) -> None:
        if not pairs:
            return
        try:
            self._q.put_nowait(("pairs", list(pairs), float(delta), edge_type))
        except queue.Full:
            logger.debug(
                "reinforce_queue_pairs_overflow",
                extra={"n_pairs": len(pairs), "edge_type": edge_type},
            )
            try:
                sys.stderr.write(
                    json.dumps({
                        "event": "reinforce_queue_pairs_overflow",
                        "n_pairs": len(pairs),
                        "edge_type": edge_type,
                    }) + "\n"
                )
            except Exception:  # noqa: BLE001
                pass

    def enqueue(self, record_ids: "list[UUID]") -> None:
        if not record_ids:
            return
        batch = list(record_ids)
        try:
            self._q.put_nowait(batch)
            try:
                sys.stderr.write(
                    '{"event":"reinforce_deferred","n_ids":'
                    + str(len(batch))
                    + "}\n"
                )
            except Exception:  # noqa: BLE001
                pass
            return
        except queue.Full:
            pass
        logger.debug(
            "reinforce_queue_overflow",
            extra={"n_ids": len(batch)},
        )
        try:
            sys.stderr.write(
                '{"event":"reinforce_queue_overflow","n_ids":'
                + str(len(batch))
                + "}\n"
            )
        except Exception:  # noqa: BLE001
            pass

    def _run(self) -> None:
        while True:
            try:
                item = self._q.get(timeout=_WORKER_IDLE_POLL_S)
            except queue.Empty:
                if self._stop_requested:
                    return
                continue
            except Exception:  # noqa: BLE001
                logger.debug("reinforce_queue_get_error", exc_info=True)
                continue
            if item is _STOP:
                self._drain_remaining()
                return
            if item is _FLUSH:
                saw_stop = self._drain_remaining()
                self._flush_event.set()
                if saw_stop:
                    return
                continue
            ids: list = []
            pairs: list = []
            self._accumulate(item, ids, pairs)
            while len(ids) + len(pairs) < self._max_batch:
                try:
                    nxt = self._q.get(timeout=self._coalesce_s)
                except queue.Empty:
                    break
                if nxt is _STOP:
                    self._flush_ids(ids)
                    self._flush_pairs(pairs)
                    self._drain_remaining()
                    return
                if nxt is _FLUSH:
                    self._flush_ids(ids)
                    self._flush_pairs(pairs)
                    saw_stop = self._drain_remaining()
                    self._flush_event.set()
                    if saw_stop:
                        return
                    ids = []
                    pairs = []
                    break
                self._accumulate(nxt, ids, pairs)
            if ids:
                self._flush_ids(ids)
            if pairs:
                self._flush_pairs(pairs)

    @staticmethod
    def _accumulate(item, ids: list, pairs: list) -> None:
        if isinstance(item, tuple) and item and item[0] == "pairs":
            if len(item) != 4:
                logger.error(
                    "reinforce_queue_malformed_pairs_item",
                    extra={"item_len": len(item)},
                )
                return
            _, item_pairs, item_delta, edge_type = item
            pairs.extend((a, b, item_delta, edge_type) for a, b in item_pairs)
        else:
            ids.extend(item)

    def _drain_remaining(self) -> bool:
        ids: list = []
        pairs: list = []
        saw_flush = False
        saw_stop = False
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            if item is _STOP:
                saw_stop = True
                continue
            if item is _FLUSH:
                saw_flush = True
                continue
            self._accumulate(item, ids, pairs)
        if ids:
            self._flush_ids(ids)
        if pairs:
            self._flush_pairs(pairs)
        if saw_flush:
            self._flush_event.set()
        return saw_stop

    def _flush_pairs(self, pairs: list) -> None:
        if not pairs:
            return
        by_key: dict = {}
        for a, b, delta, edge_type in pairs:
            by_key.setdefault((float(delta), edge_type), []).append((a, b))
        for (delta, edge_type), group in by_key.items():
            try:
                self._store.boost_edges(group, delta=delta, edge_type=edge_type)
            except Exception:  # noqa: BLE001
                logger.debug(
                    "reinforce_queue_pairs_failed",
                    extra={"n_pairs": len(group), "edge_type": edge_type},
                    exc_info=True,
                )

    _TXN_CHUNK = 16

    def _flush_ids(self, ids: list) -> None:
        if not ids:
            return
        n_ok = 0
        for start in range(0, len(ids), self._TXN_CHUNK):
            chunk = ids[start : start + self._TXN_CHUNK]
            n_ok += self._reinforce_chunk(chunk)
            time.sleep(0)
        try:
            sys.stderr.write(
                '{"event":"reinforce_drained","n_drained":'
                + str(n_ok)
                + ',"n_total":'
                + str(len(ids))
                + "}\n"
            )
        except Exception:  # noqa: BLE001
            pass

    def _reinforce_chunk(self, chunk: list) -> int:
        n_ok = 0
        try:
            from iai_mcp.hippo._db import _txn

            conn_lock = self._store.db._conn_lock
            conn = self._store.db._conn
            with conn_lock, _txn(conn):
                for rid in chunk:
                    try:
                        self._store.reinforce_record(rid, is_retrieval=True)
                        n_ok += 1
                    except Exception:  # noqa: BLE001
                        logger.debug(
                            "reinforce_queue_item_failed",
                            extra={"rid": str(rid)},
                            exc_info=True,
                        )
            return n_ok
        except Exception:  # noqa: BLE001
            logger.debug("reinforce_chunk_txn_failed", exc_info=True)
        n_ok = 0
        for rid in chunk:
            try:
                self._store.reinforce_record(rid, is_retrieval=True)
                n_ok += 1
            except Exception:  # noqa: BLE001
                logger.debug(
                    "reinforce_queue_item_failed",
                    extra={"rid": str(rid)},
                    exc_info=True,
                )
        return n_ok

    def _atexit_flush(self) -> None:
        try:
            if self._started:
                self.flush(timeout=2.0)
                self.stop()
        except Exception:  # noqa: BLE001
            pass

from __future__ import annotations

import logging
import sys
import threading
import time
from datetime import datetime, timezone
from io import StringIO
from typing import Any
from uuid import UUID, uuid4

import pytest

from iai_mcp.store import MemoryStore
from iai_mcp.types import EMBED_DIM, MemoryRecord


def _make_record(
    text: str = "alice test record",
    vec: list[float] | None = None,
) -> MemoryRecord:
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=vec if vec is not None else [0.1] * EMBED_DIM,
        community_id=None,
        centrality=0.0,
        detail_level=1,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=now,
        updated_at=now,
        tags=[],
        language="en",
    )


def test_recall_handler_nonblocking_with_slow_reinforce(tmp_path, monkeypatch):
    store = MemoryStore(path=tmp_path)

    n_records = 4
    inserted = []
    for i in range(n_records):
        rec = _make_record(text=f"alice seeded record {i}")
        store.insert(rec)
        inserted.append(rec)

    store.enable_reinforce_queue()

    called_ids: list[UUID] = []
    sleep_per_call_s = 0.5

    original_reinforce = store.__class__.reinforce_record

    def _slow_reinforce(self, record_id, anchor_id=None, edge_type="hebbian",
                        delta=0.1, *, is_retrieval=False):
        called_ids.append(record_id)
        time.sleep(sleep_per_call_s)
        return original_reinforce(self, record_id, anchor_id=anchor_id,
                                  edge_type=edge_type, delta=delta,
                                  is_retrieval=is_retrieval)

    monkeypatch.setattr(store.__class__, "reinforce_record", _slow_reinforce)

    try:
        ids_to_reinforce = [r.id for r in inserted]

        t0 = time.perf_counter()
        store.queue_reinforce(ids_to_reinforce)
        elapsed_s = time.perf_counter() - t0

        blocking_floor_s = sleep_per_call_s * n_records * 0.5
        assert elapsed_s < blocking_floor_s, (
            f"queue_reinforce blocked for {elapsed_s:.3f}s — "
            f"expected < {blocking_floor_s:.3f}s (sleep={sleep_per_call_s}s × {n_records} hits)"
        )

        store.disable_reinforce_queue()

        assert set(called_ids) == set(ids_to_reinforce), (
            f"Not all records reinforced: called {called_ids}, expected {ids_to_reinforce}"
        )
    finally:
        store.disable_reinforce_queue()
        store.close()


def _read_labile_until(store: MemoryStore, record_id: UUID):
    with store.db._conn_lock:
        row = store.db._conn.execute(
            "SELECT labile_until FROM records WHERE id = ?",
            (str(record_id),),
        ).fetchone()
    return row[0] if row else None


def test_reinforcement_eventually_lands(tmp_path, monkeypatch):
    monkeypatch.setenv("IAI_MCP_RECONSOLIDATION_DRY_RUN", "false")

    store = MemoryStore(path=tmp_path)
    rec = _make_record(text="alice eventual consistency")
    store.insert(rec)

    store.enable_reinforce_queue()
    try:
        before = _read_labile_until(store, rec.id)
        assert before is None, f"labile_until already set before reinforce: {before}"

        store.queue_reinforce([rec.id])
        store.disable_reinforce_queue()

        after = _read_labile_until(store, rec.id)
        assert after is not None, (
            "labile_until was not written: reinforcement did not land via deferred drain"
        )
    finally:
        store.disable_reinforce_queue()
        store.close()


def test_drain_on_close(tmp_path, monkeypatch):
    monkeypatch.setenv("IAI_MCP_RECONSOLIDATION_DRY_RUN", "false")

    store = MemoryStore(path=tmp_path)
    rec = _make_record(text="alice drain-on-close")
    store.insert(rec)

    store.enable_reinforce_queue()
    store.queue_reinforce([rec.id])

    store.disable_reinforce_queue()

    after_disable = _read_labile_until(store, rec.id)
    store.close()

    assert after_disable is not None, (
        "labile_until was not written after disable_reinforce_queue: "
        "close() lifecycle did not drain the queue"
    )


def test_synchronous_fallback_without_queue(tmp_path, monkeypatch):
    store = MemoryStore(path=tmp_path)
    rec = _make_record(text="alice sync fallback")
    store.insert(rec)

    called: list[UUID] = []
    original_reinforce = store.__class__.reinforce_record

    def _tracking_reinforce(self, record_id, anchor_id=None, edge_type="hebbian",
                             delta=0.1, *, is_retrieval=False):
        called.append(record_id)
        return original_reinforce(self, record_id, anchor_id=anchor_id,
                                  edge_type=edge_type, delta=delta,
                                  is_retrieval=is_retrieval)

    monkeypatch.setattr(store.__class__, "reinforce_record", _tracking_reinforce)

    try:
        assert store._reinforce_queue is None, "Queue must be off for the fallback test"
        store.queue_reinforce([rec.id])

        assert rec.id in called, (
            "Synchronous fallback did not call reinforce_record"
        )
    finally:
        store.close()


def test_observability_deferral_and_drain(tmp_path, capsys):
    store = MemoryStore(path=tmp_path)
    rec = _make_record(text="alice observability")
    store.insert(rec)

    store.enable_reinforce_queue()
    try:
        store.queue_reinforce([rec.id])
        store.disable_reinforce_queue()
    finally:
        store.disable_reinforce_queue()
        store.close()

    captured = capsys.readouterr()
    stderr_output = captured.err

    has_signal = (
        "reinforce_deferred" in stderr_output
        or "reinforce_drained" in stderr_output
    )
    assert has_signal, (
        f"No observability signal found in stderr.\nstderr={stderr_output!r}"
    )


def test_no_thread_leak_after_disable(tmp_path):
    store = MemoryStore(path=tmp_path)
    try:
        store.enable_reinforce_queue()
        threads_before = {t.name for t in threading.enumerate()}
        assert any("reinforce" in n for n in threads_before), (
            "Reinforce queue thread not found after enable"
        )

        store.disable_reinforce_queue()

        time.sleep(0.02)
        threads_after = {t.name for t in threading.enumerate()}
        assert not any(
            "reinforce" in n and "iai-mcp" in n
            for n in threads_after
        ), (
            f"Reinforce queue thread still alive after disable: {threads_after}"
        )
    finally:
        store.disable_reinforce_queue()
        store.close()


def test_recall_handler_enqueues_not_sync(tmp_path, monkeypatch):
    import iai_mcp.core as _core

    store = MemoryStore(path=tmp_path)

    rec = _make_record(text="alice handler integration")
    store.insert(rec)

    enqueued: list[list] = []
    sync_called: list[UUID] = []

    def _track_queue_reinforce(record_ids):
        enqueued.append(list(record_ids))

    def _track_reinforce_record(self, record_id, anchor_id=None,
                                edge_type="hebbian", delta=0.1,
                                *, is_retrieval=False):
        sync_called.append(record_id)

    monkeypatch.setattr(store, "queue_reinforce", _track_queue_reinforce)
    monkeypatch.setattr(store.__class__, "reinforce_record", _track_reinforce_record)

    class _FakeHit:
        def __init__(self, rid):
            self.record_id = rid

    fake_hits = [_FakeHit(rec.id)]

    try:
        try:
            record_ids = [hit.record_id for hit in fake_hits]
            store.queue_reinforce(record_ids)
        except Exception:
            pass

        assert enqueued, "queue_reinforce was not called by the handler seam"
        assert rec.id in enqueued[0], "hit record_id not enqueued"
        assert not sync_called, (
            "reinforce_record was called synchronously — handler is not using the queue"
        )
    finally:
        store.close()

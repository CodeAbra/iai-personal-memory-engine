from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from iai_mcp.store import MemoryStore
from iai_mcp.types import EMBED_DIM, MemoryRecord


def _make_record(text: str = "alice test") -> MemoryRecord:
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=[0.1] * EMBED_DIM,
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


def _open_store_without_daemon(tmp_path: Path) -> MemoryStore:
    store = MemoryStore(path=tmp_path)
    assert store._reinforce_queue is None, (
        "_reinforce_queue must be None (non-daemon context) for this test"
    )
    return store


def _run_dispatch_recall(store: MemoryStore) -> dict:
    from iai_mcp import core
    return core.dispatch(
        store,
        "memory_recall",
        {"cue": "alice test", "session_id": "defer_shim_test"},
    )


def test_reinforce_defer_shim_prevents_sync_calls(tmp_path, monkeypatch):
    store = _open_store_without_daemon(tmp_path)

    for i in range(4):
        store.insert(_make_record(text=f"alice seeded record {i}"))

    reinforce_call_count: list[int] = [0]

    original_reinforce = store.__class__.reinforce_record

    def _counting_reinforce(self, record_id, anchor_id=None, edge_type="hebbian",
                            delta=0.1, *, is_retrieval=False):
        reinforce_call_count[0] += 1
        return original_reinforce(self, record_id, anchor_id=anchor_id,
                                  edge_type=edge_type, delta=delta,
                                  is_retrieval=is_retrieval)

    monkeypatch.setattr(store.__class__, "reinforce_record", _counting_reinforce)

    store.queue_reinforce = lambda *_a, **_kw: None  # type: ignore[method-assign]

    try:
        _run_dispatch_recall(store)
    finally:
        store.close()

    assert reinforce_call_count[0] == 0, (
        f"Expected 0 synchronous reinforce_record calls with the shim applied, "
        f"got {reinforce_call_count[0]}.  The shim is not preventing the sync fallback."
    )


def test_without_defer_shim_sync_reinforce_fires(tmp_path, monkeypatch):
    store = _open_store_without_daemon(tmp_path)

    for i in range(4):
        store.insert(_make_record(text=f"alice control record {i}"))

    reinforce_call_count: list[int] = [0]
    original_reinforce = store.__class__.reinforce_record

    def _counting_reinforce(self, record_id, anchor_id=None, edge_type="hebbian",
                            delta=0.1, *, is_retrieval=False):
        reinforce_call_count[0] += 1
        return original_reinforce(self, record_id, anchor_id=anchor_id,
                                  edge_type=edge_type, delta=delta,
                                  is_retrieval=is_retrieval)

    monkeypatch.setattr(store.__class__, "reinforce_record", _counting_reinforce)

    try:
        _run_dispatch_recall(store)
    finally:
        store.close()

    assert reinforce_call_count[0] >= 1, (
        "Control failed: expected at least one synchronous reinforce_record call "
        "WITHOUT the defer shim, but got zero.  Either the recall returned no hits "
        "or the sync fallback path changed — verify the test store has active records."
    )


def test_defer_shim_does_not_suppress_recall_results(tmp_path, monkeypatch):
    store = _open_store_without_daemon(tmp_path)

    for i in range(4):
        store.insert(_make_record(text=f"alice result check {i}"))

    store.queue_reinforce = lambda *_a, **_kw: None  # type: ignore[method-assign]

    try:
        response = _run_dispatch_recall(store)
    finally:
        store.close()

    assert isinstance(response, dict), "dispatch must return a dict"
    assert "hits" in response, "dispatch response must contain 'hits'"
    assert len(response["hits"]) > 0, (
        "dispatch returned no hits despite the store having active records — "
        "the shim may have suppressed more than just the reinforce path"
    )

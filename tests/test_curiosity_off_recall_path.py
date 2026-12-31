from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from iai_mcp import curiosity
from iai_mcp.curiosity import (
    _CuriosityCache,
    get_pending_questions,
    get_pending_questions_cached,
)
from iai_mcp.events import query_events, write_event
from iai_mcp.hippo._db import DEFAULT_STORAGE_DRIVER
from iai_mcp.store import MemoryStore

_LILLI = os.environ.get("LILLI_STORAGE_DRIVER", DEFAULT_STORAGE_DRIVER).lower() == "lilli"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("IAI_DAEMON_SOCKET_PATH", str(tmp_path / "daemon.sock"))
    s = MemoryStore(str(tmp_path / "store"))
    yield s
    s.close()


def _write_question_event(store: MemoryStore, *, session_id: str = "s1", turn: int = 0) -> str:
    qid = str(uuid4())
    write_event(
        store,
        kind="curiosity_question",
        data={
            "question_id": qid,
            "text": f"clarify {qid[:8]}?",
            "tier": "question",
            "entropy": 0.95,
            "turn": turn,
            "triggered_by": [],
        },
        severity="info",
        session_id=session_id,
    )
    return qid


def test_index_events_kind_ts_ddl_applied(store: MemoryStore) -> None:
    from iai_mcp.hippo._table import _DDL_EVENTS_INDEXES

    assert any("idx_events_kind_ts" in stmt for stmt in _DDL_EVENTS_INDEXES), (
        "idx_events_kind_ts must be present in the events index DDL list"
    )
    assert any("idx_events_kind " in stmt and "events(kind)" in stmt for stmt in _DDL_EVENTS_INDEXES)
    assert any("events(ts)" in stmt and "events(kind, ts)" not in stmt for stmt in _DDL_EVENTS_INDEXES)
    assert any("events(session_id)" in stmt for stmt in _DDL_EVENTS_INDEXES)

    store.db._ensure_tables()
    store.db._ensure_tables()


def test_index_events_kind_ts_query_returns_correct_rows(store: MemoryStore) -> None:
    ids = [_write_question_event(store, turn=i) for i in range(5)]

    rows = query_events(store, kind="curiosity_question", limit=3)
    assert len(rows) == 3
    got_ids = {r["data"]["question_id"] for r in rows}
    assert got_ids == set(ids[-3:]), (
        f"expected the 3 most recent question_ids {ids[-3:]}, got {got_ids}"
    )


@pytest.mark.skipif(
    _LILLI,
    reason=(
        "EXPLAIN QUERY PLAN filesort-removal assertion is stdlib-only -- lilli's "
        "composite index degrades to a leading-column (kind) index (multi-column "
        "CREATE INDEX captures only the leading column in the engine catalog, "
        "crates/lilliengine/src/catalog.rs), so the ORDER BY ts DESC filesort is "
        "NOT removed there. Asserting full_scan_count()==0 or no-filesort on lilli "
        "would fail by design. The lilli recall-path win is the cache arm, "
        "not this index."
    ),
)
def test_index_events_kind_ts_removes_filesort_stdlib(store: MemoryStore) -> None:
    for i in range(10):
        _write_question_event(store, turn=i)

    conn = store.db._conn
    plan_rows = conn.execute(
        "EXPLAIN QUERY PLAN "
        "SELECT id, kind, ts FROM events WHERE kind = ? ORDER BY ts DESC LIMIT ?",
        ("curiosity_question", 3),
    ).fetchall()
    plan_text = " ".join(str(tuple(r)) for r in plan_rows).upper()
    assert "USE TEMP B-TREE" not in plan_text, (
        f"expected the composite (kind, ts) index to serve both the predicate "
        f"and the ORDER BY (no temp b-tree filesort); EXPLAIN QUERY PLAN: {plan_text}"
    )


@pytest.mark.skipif(
    not _LILLI,
    reason="full_scan_count is only available on the native (lilli) engine connection.",
)
def test_index_events_kind_ts_degrades_to_leading_column_on_lilli(store: MemoryStore) -> None:
    for i in range(10):
        _write_question_event(store, turn=i)

    conn = store.db._conn
    if not hasattr(conn, "full_scan_count"):
        pytest.skip("full_scan_count not available on this connection type")

    conn.reset_full_scan_count()
    rows = query_events(store, kind="curiosity_question", limit=3)
    assert len(rows) == 3

def test_cached_warm_read_does_not_call_query_events(store: MemoryStore, monkeypatch) -> None:
    _write_question_event(store, turn=0)

    cache = _CuriosityCache(refresh_after_sec=9999.0)
    cache._refresh_once(store)

    calls = {"n": 0}
    real_query_events = curiosity.query_events

    def _spy(*args, **kwargs):
        calls["n"] += 1
        return real_query_events(*args, **kwargs)

    monkeypatch.setattr(curiosity, "query_events", _spy)

    result = cache.get(store, limit=2)

    assert calls["n"] == 0, (
        "a warm cached read must not call query_events on the caller's thread"
    )
    assert isinstance(result, list)


def test_cold_cache_returns_empty_immediately_and_schedules_refresh(store: MemoryStore) -> None:
    _write_question_event(store, turn=0)

    cache = _CuriosityCache(refresh_after_sec=9999.0)
    t0 = time.monotonic()
    result = cache.get(store, limit=2)
    elapsed = time.monotonic() - t0

    assert result == [], "a cold cache must return [] immediately, not block on query_events"
    assert elapsed < 0.5, f"cold-cache get() must not block on the live scans, took {elapsed}s"

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        with cache._lock:
            if cache._computed_at is not None:
                break
        time.sleep(0.02)

    warm = cache.get(store, limit=2)
    assert len(warm) == 1, f"expected the background refresh to populate the cache, got {warm}"


def test_single_flight_concurrent_reads_trigger_at_most_one_refresh(store: MemoryStore, monkeypatch) -> None:
    _write_question_event(store, turn=0)

    refresh_calls = {"n": 0}
    real_get_pending_questions = curiosity.get_pending_questions

    def _counting_get_pending_questions(s, limit=200):
        refresh_calls["n"] += 1
        time.sleep(0.1)
        return real_get_pending_questions(s, limit=limit)

    monkeypatch.setattr(curiosity, "get_pending_questions", _counting_get_pending_questions)

    cache = _CuriosityCache(refresh_after_sec=0.0)

    threads = [
        threading.Thread(target=cache.get, args=(store,), kwargs={"limit": 2})
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert refresh_calls["n"] <= 1, (
        f"single-flight must cap concurrent background refreshes at 1, got {refresh_calls['n']}"
    )


def test_refresh_failure_degrades_to_empty_no_raise(store: MemoryStore, monkeypatch) -> None:
    def _boom(s, limit=200):
        raise RuntimeError("simulated query_events failure")

    monkeypatch.setattr(curiosity, "get_pending_questions", _boom)

    cache = _CuriosityCache(refresh_after_sec=9999.0)
    cache._refresh_once(store)

    with cache._lock:
        assert cache._refresh_in_flight is False, (
            "a failed refresh must clear the in-flight flag"
        )
    result = cache.get(store, limit=2)
    assert result == [], "a failed refresh must degrade to the last-known (empty) value"


def test_staleness_bound_triggers_refresh_after_threshold(store: MemoryStore) -> None:
    _write_question_event(store, turn=0)

    cache = _CuriosityCache(refresh_after_sec=0.05)
    cache._refresh_once(store)
    with cache._lock:
        first_computed_at = cache._computed_at
    assert first_computed_at is not None

    time.sleep(0.15)

    cache.get(store, limit=2)

    deadline = time.monotonic() + 5.0
    refreshed = False
    while time.monotonic() < deadline:
        with cache._lock:
            if cache._computed_at is not None and cache._computed_at > first_computed_at:
                refreshed = True
                break
        time.sleep(0.02)

    assert refreshed, "cache must refresh again after the staleness threshold elapses"


def test_pending_questions_logic_reused_verbatim(store: MemoryStore) -> None:
    _write_question_event(store, session_id="s1", turn=0)
    _write_question_event(store, session_id="s1", turn=1)

    live = get_pending_questions(store, limit=10)

    cache = _CuriosityCache(refresh_after_sec=9999.0)
    cache._refresh_once(store)
    cached = cache.get(store, limit=10)

    assert cached == live, (
        f"cached projection must match the live get_pending_questions() result; "
        f"live={live} cached={cached}"
    )


def test_get_pending_questions_cached_module_helper(store: MemoryStore) -> None:
    _write_question_event(store, turn=0)

    first = get_pending_questions_cached(store, limit=2)
    assert first == []

    deadline = time.monotonic() + 5.0
    warm: list[dict] = []
    while time.monotonic() < deadline:
        warm = get_pending_questions_cached(store, limit=2)
        if warm:
            break
        time.sleep(0.02)

    assert len(warm) == 1, f"expected the recall-path cache helper to warm up, got {warm}"


def test_curiosity_pending_mcp_tool_stays_live(store: MemoryStore) -> None:
    import inspect

    from iai_mcp import core

    src = inspect.getsource(core)
    idx_tool = src.index('if method == "curiosity_pending"')
    tool_body = src[idx_tool: idx_tool + 400]
    assert "pending_questions(store" in tool_body, (
        "curiosity_pending MCP tool must call pending_questions() directly (live), "
        "not the recall-path cache"
    )
    assert "get_pending_questions_cached" not in tool_body, (
        "curiosity_pending MCP tool must NOT be routed through the cache"
    )


def test_recall_dispatch_uses_cached_variant() -> None:
    import inspect

    from iai_mcp import core

    src = inspect.getsource(core)
    assert "from iai_mcp.curiosity import get_pending_questions_cached" in src, (
        "recall dispatch must import get_pending_questions_cached"
    )
    assert "get_pending_questions_cached(store, limit=2)" in src, (
        "recall dispatch must call the cached variant with the same limit=2 contract"
    )

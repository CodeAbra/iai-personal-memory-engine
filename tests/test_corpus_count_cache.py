from __future__ import annotations

import dataclasses
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from iai_mcp import runtime_graph_cache
from iai_mcp.store import (
    MemoryStore,
    flush_edge_buffer,
    flush_record_buffer,
    _edge_buffer,
    _record_buffer,
)
from iai_mcp.types import EMBED_DIM, MemoryRecord


def _has_count_cache(store: MemoryStore) -> bool:
    return hasattr(store, "_corpus_count_cache") or hasattr(store, "_corpus_counts")


def _force_empty_count_cache(store: MemoryStore) -> None:
    cache = getattr(store, "_corpus_count_cache", None)
    if cache is not None:
        cache.clear()
        return
    counts = getattr(store, "_corpus_counts", None)
    if counts is not None:
        if hasattr(counts, "clear"):
            counts.clear()
        elif isinstance(counts, dict):
            counts.clear()


@pytest.fixture(autouse=True)
def _crypto_passphrase(monkeypatch):
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test-passphrase-not-secret")
    yield


@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch):
    import keyring as _keyring

    fake: dict = {}
    monkeypatch.setattr(_keyring, "get_password", lambda s, u: fake.get((s, u)))
    monkeypatch.setattr(_keyring, "set_password", lambda s, u, p: fake.__setitem__((s, u), p))
    monkeypatch.setattr(_keyring, "delete_password", lambda s, u: fake.pop((s, u), None))
    yield fake


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(path=tmp_path / "store")


def _random_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.random(EMBED_DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _make_rec(seed: int) -> MemoryRecord:
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=f"surface text record {seed}",
        aaak_index="",
        embedding=_random_vec(seed),
        community_id=None,
        centrality=0.0,
        detail_level=2,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=now,
        updated_at=now,
        tags=["capture"],
        language="en",
    )


def _seed_corpus(store: MemoryStore, n_active: int = 5, seed_base: int = 0) -> list[UUID]:
    recs = [_make_rec(seed_base + i) for i in range(n_active)]
    for r in recs:
        store.insert(r)
    flush_record_buffer(store)
    return [r.id for r in recs]


def _insert_pending(store: MemoryStore, surface: str = "pending text") -> str:
    pid = str(uuid4())
    store.db.insert_pending_row(
        record_id=pid,
        tier="episodic",
        literal_surface=surface,
        tags_json=json.dumps(["capture"]),
        provenance_json=json.dumps([]),
        created_at=datetime.now(timezone.utc).isoformat(),
        updated_at=datetime.now(timezone.utc).isoformat(),
    )
    return pid


def _add_edge(store: MemoryStore, id_a: UUID, id_b: UUID) -> None:
    store.boost_edges([(id_a, id_b)], delta=1.0, edge_type="hebbian")


class _CountSpy:
    def __init__(self, store: MemoryStore) -> None:
        self._store = store
        self.calls_active = 0
        self.calls_pending = 0
        self.calls_edges = 0
        self._orig_active = store.active_records_count
        self._orig_pending = store.pending_records_count
        self._orig_edges = store.edges_count
        store.active_records_count = self._spy_active  # type: ignore[method-assign]
        store.pending_records_count = self._spy_pending  # type: ignore[method-assign]
        store.edges_count = self._spy_edges  # type: ignore[method-assign]

    def _spy_active(self) -> int:
        self.calls_active += 1
        return self._orig_active()

    def _spy_pending(self) -> int:
        self.calls_pending += 1
        return self._orig_pending()

    def _spy_edges(self) -> int:
        self.calls_edges += 1
        return self._orig_edges()

    def reset(self) -> None:
        self.calls_active = 0
        self.calls_pending = 0
        self.calls_edges = 0

    def restore(self) -> None:
        self._store.active_records_count = self._orig_active  # type: ignore[method-assign]
        self._store.pending_records_count = self._orig_pending  # type: ignore[method-assign]
        self._store.edges_count = self._orig_edges  # type: ignore[method-assign]


def _append_record_without_flush(store: MemoryStore, monkeypatch, seed: int) -> MemoryRecord:
    monkeypatch.setenv("IAI_MCP_TEST_NO_AUTOFLUSH", "1")
    monkeypatch.setenv("IAI_MCP_RECORD_BUFFER_MAX", "100000")
    rec = _make_rec(seed)
    store.insert(rec)
    assert id(store) in _record_buffer and len(_record_buffer[id(store)]) > 0, (
        "record must be in the buffer (not auto-flushed) with high max-size"
    )
    return rec


def _append_edge_without_flush(
    store: MemoryStore, monkeypatch, id_a: UUID, id_b: UUID
) -> None:
    monkeypatch.setenv("IAI_MCP_EDGE_BUFFER_MAX", "100000")
    now = datetime.now(timezone.utc)
    row = {
        "src": str(id_a),
        "dst": str(id_b),
        "edge_type": "hebbian",
        "weight": 1.0,
        "updated_at": now,
    }
    _edge_buffer.setdefault(id(store), []).append(row)
    assert id(store) in _edge_buffer and len(_edge_buffer[id(store)]) > 0, (
        "edge must be in the buffer (not auto-flushed) with high max-size"
    )


def test_cache_key_matches_live(store):
    _seed_corpus(store, n_active=6)
    _insert_pending(store)

    key_warm = runtime_graph_cache._cache_key(store)

    _force_empty_count_cache(store)
    key_live = runtime_graph_cache._cache_key(store)

    assert key_warm == key_live, (
        f"cached-count key {key_warm} must be bit-identical to live-count "
        f"key {key_live} for the same corpus state"
    )


def test_burst_computes_count_once(store):
    _seed_corpus(store, n_active=4)
    _insert_pending(store)

    spy = _CountSpy(store)
    try:
        spy.reset()
        _ = runtime_graph_cache._cache_key(store)
        _ = runtime_graph_cache._cache_key(store)
    finally:
        spy.restore()

    assert spy.calls_active <= 1, (
        f"active COUNT reached the engine {spy.calls_active} times in a "
        "read-only 2-call burst; expected at most 1 (cache miss + refill)"
    )
    assert spy.calls_pending <= 1, (
        f"pending COUNT reached the engine {spy.calls_pending} times in a "
        "read-only 2-call burst; expected at most 1"
    )
    assert spy.calls_edges <= 1, (
        f"edges COUNT reached the engine {spy.calls_edges} times in a "
        "read-only 2-call burst; expected at most 1"
    )


def test_cold_cache_matches(store):
    _seed_corpus(store, n_active=3)

    key_1 = runtime_graph_cache._cache_key(store)
    _force_empty_count_cache(store)
    key_2 = runtime_graph_cache._cache_key(store)

    assert key_1 == key_2, (
        "cold-cache _cache_key must match warm-cache key for the same corpus state"
    )


def test_cached_count_never_raises_and_degrades_to_filtered_count(store):
    ids = _seed_corpus(store, n_active=4)
    _insert_pending(store)

    with store.db._conn_lock:
        now = datetime.now(timezone.utc).isoformat()
        store.db._conn.execute(
            "UPDATE records SET tombstoned_at = ? WHERE id = ?",
            (now, str(ids[0])),
        )
        store.db._conn.commit()

    _force_empty_count_cache(store)
    live_active = store.active_records_count()
    live_pending = store.pending_records_count()
    live_edges = store.edges_count()

    with store.db._conn_lock:
        row = store.db._conn.execute("SELECT COUNT(*) FROM records").fetchone()
    unfiltered_total = int(row[0]) if row else 0
    assert unfiltered_total > live_active, (
        "corpus must have tombstoned or pending rows so filtered != unfiltered"
    )

    cache = store._corpus_count_cache

    original_get = cache.get

    def _raising_get(*args, **kwargs):
        raise KeyError("injected-cache-failure")

    cache.get = _raising_get
    try:
        active = store.active_records_count()
        pending = store.pending_records_count()
        edges = store.edges_count()
    finally:
        cache.get = original_get

    assert active == live_active, (
        f"cache-exception fallback must return FILTERED active count "
        f"{live_active}, not unfiltered {unfiltered_total}; got {active}"
    )
    assert pending == live_pending, (
        f"cache-exception fallback must return FILTERED pending count {live_pending}; got {pending}"
    )
    assert edges == live_edges, (
        f"cache-exception fallback must return live edge count {live_edges}; got {edges}"
    )


def test_concurrent_read_invalidate(store):
    _seed_corpus(store, n_active=3)

    errors: list[Exception] = []
    N_READERS = 4
    N_WRITER_ROUNDS = 10
    stop_event = threading.Event()
    results: list[int] = []

    def reader() -> None:
        while not stop_event.is_set():
            try:
                val = store.active_records_count()
                results.append(val)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    writer_ids: list[UUID] = []

    def writer() -> None:
        for i in range(N_WRITER_ROUNDS):
            rec = _make_rec(1000 + i)
            store.insert(rec)
            flush_record_buffer(store)
            writer_ids.append(rec.id)

    threads = [threading.Thread(target=reader, daemon=True) for _ in range(N_READERS)]
    for t in threads:
        t.start()

    w = threading.Thread(target=writer)
    w.start()
    w.join(timeout=15)
    stop_event.set()
    for t in threads:
        t.join(timeout=5)

    assert not errors, f"reader threads raised: {errors}"

    live_active = store.active_records_count()
    _force_empty_count_cache(store)
    cached_active = store.active_records_count()
    assert cached_active == live_active, (
        f"after writer settled, cached count {cached_active} must equal "
        f"live count {live_active}"
    )


def test_buffered_record_append_recall_flush_window(store, monkeypatch):
    _seed_corpus(store, n_active=3, seed_base=0)
    live_active_before = store.active_records_count()

    _append_record_without_flush(store, monkeypatch, seed=99)

    _force_empty_count_cache(store)
    live_during_buffer = store.active_records_count()
    assert live_during_buffer == live_active_before, (
        "buffered (unflushed) row must NOT appear in the live SQL count"
    )

    flush_record_buffer(store)

    live_after_flush = store.active_records_count()
    assert live_after_flush == live_active_before + 1, (
        f"post-flush live active count must be {live_active_before + 1}, got {live_after_flush}"
    )

    _force_empty_count_cache(store)
    cached_after_flush = store.active_records_count()
    assert cached_after_flush == live_after_flush, (
        f"cached active count after flush must equal live count {live_after_flush}; "
        f"got {cached_after_flush} — this fails if flush does not invalidate the cache"
    )


def test_buffered_edge_append_recall_flush_window(store, monkeypatch):
    ids = _seed_corpus(store, n_active=2, seed_base=50)
    live_edges_before = store.edges_count()

    _append_edge_without_flush(store, monkeypatch, ids[0], ids[1])

    _force_empty_count_cache(store)
    live_during_buffer = store.edges_count()
    assert live_during_buffer == live_edges_before, (
        "buffered (unflushed) edge must NOT appear in the live SQL count"
    )

    flush_edge_buffer(store)

    live_after_flush = store.edges_count()
    assert live_after_flush == live_edges_before + 1, (
        f"post-flush live edges count must be {live_edges_before + 1}, got {live_after_flush}"
    )

    _force_empty_count_cache(store)
    cached_after_flush = store.edges_count()
    assert cached_after_flush == live_after_flush, (
        f"cached edges count after flush must equal live count {live_after_flush}; "
        f"got {cached_after_flush} — fails if flush does not invalidate the edges cache"
    )


def test_write_path_sync_insert_active_tracks(store):
    _seed_corpus(store, n_active=2)
    before = store.active_records_count()

    rec = _make_rec(seed=200)
    store.insert(rec)
    flush_record_buffer(store)

    after_live = store.active_records_count()
    assert after_live == before + 1, (
        f"insert+flush must raise active count from {before} to {before + 1}"
    )

    _force_empty_count_cache(store)
    after_cached = store.active_records_count()
    assert after_cached == after_live, (
        f"cached active count {after_cached} must equal live {after_live} after insert"
    )


def test_write_path_pending_capture_pending_tracks_active_unchanged(store):
    _seed_corpus(store, n_active=3)
    before_active = store.active_records_count()
    before_pending = store.pending_records_count()

    _insert_pending(store)

    live_active = store.active_records_count()
    live_pending = store.pending_records_count()

    assert live_active == before_active, (
        "pending insert must NOT change the active count"
    )
    assert live_pending == before_pending + 1, (
        f"pending insert must raise pending count from {before_pending} to {before_pending + 1}"
    )

    _force_empty_count_cache(store)
    cached_active = store.active_records_count()
    cached_pending = store.pending_records_count()
    assert cached_active == live_active
    assert cached_pending == live_pending


def test_write_path_tombstone_active_tracks(store):
    ids = _seed_corpus(store, n_active=4)
    before = store.active_records_count()
    assert before == 4

    with store.db._conn_lock:
        now = datetime.now(timezone.utc).isoformat()
        store.db._conn.execute(
            "UPDATE records SET tombstoned_at = ? WHERE id = ?",
            (now, str(ids[0])),
        )
        store.db._conn.commit()

    _force_empty_count_cache(store)
    live_after = store.active_records_count()
    assert live_after == before - 1, (
        f"tombstone must reduce active count from {before} to {before - 1}"
    )

    _force_empty_count_cache(store)
    cached_after = store.active_records_count()
    assert cached_after == live_after, (
        f"cached active count {cached_after} must equal live {live_after} after tombstone"
    )


def test_write_path_untombstone_active_tracks(store):
    ids = _seed_corpus(store, n_active=3)
    with store.db._conn_lock:
        now = datetime.now(timezone.utc).isoformat()
        store.db._conn.execute(
            "UPDATE records SET tombstoned_at = ? WHERE id = ?",
            (now, str(ids[0])),
        )
        store.db._conn.commit()

    _force_empty_count_cache(store)
    before = store.active_records_count()

    with store.db._conn_lock:
        store.db._conn.execute(
            "UPDATE records SET tombstoned_at = NULL WHERE id = ?",
            (str(ids[0]),),
        )
        store.db._conn.commit()

    _force_empty_count_cache(store)
    live_after = store.active_records_count()
    assert live_after == before + 1, (
        f"un-tombstone must raise active count from {before} to {before + 1}"
    )

    _force_empty_count_cache(store)
    cached_after = store.active_records_count()
    assert cached_after == live_after


def test_write_path_edge_insert_new_edge_tracks(store):
    ids = _seed_corpus(store, n_active=3)
    before = store.edges_count()

    store.boost_edges([(ids[0], ids[1])], delta=1.0, edge_type="hebbian")

    live_after = store.edges_count()
    assert live_after > before, (
        f"new edge insert must increase edges count from {before}"
    )

    _force_empty_count_cache(store)
    cached_after = store.edges_count()
    assert cached_after == live_after, (
        f"cached edges count {cached_after} must equal live {live_after} after insert"
    )


def test_write_path_edge_weight_update_does_not_invalidate(store):
    ids = _seed_corpus(store, n_active=3)

    store.boost_edges([(ids[0], ids[1])], delta=1.0, edge_type="hebbian")
    edges_after_insert = store.edges_count()

    store.boost_edges([(ids[0], ids[1])], delta=0.5, edge_type="hebbian")
    edges_after_update = store.edges_count()

    assert edges_after_update == edges_after_insert, (
        "weight-only edge UPDATE must NOT change the edges count"
    )

    _force_empty_count_cache(store)
    cached_after_update = store.edges_count()
    assert cached_after_update == edges_after_update


def test_write_path_contradicts_edge_tracks(store):
    ids = _seed_corpus(store, n_active=2)
    before = store.edges_count()

    store.add_contradicts_edge(ids[0], ids[1])

    live_after = store.edges_count()
    assert live_after > before, (
        "contradicts edge insert must increase edges count"
    )

    _force_empty_count_cache(store)
    cached_after = store.edges_count()
    assert cached_after == live_after


def test_write_path_delete_active_tracks(store):
    ids = _seed_corpus(store, n_active=4)
    before = store.active_records_count()

    store.delete(ids[0])

    live_after = store.active_records_count()
    assert live_after == before - 1, (
        f"delete must reduce active count from {before} to {before - 1}"
    )

    _force_empty_count_cache(store)
    cached_after = store.active_records_count()
    assert cached_after == live_after


def test_non_count_changing_update_record_no_spurious_invalidate(store):
    ids = _seed_corpus(store, n_active=3)

    before_active = store.active_records_count()
    before_pending = store.pending_records_count()
    before_edges = store.edges_count()

    rec = store.get(ids[0])
    assert rec is not None
    rec = dataclasses.replace(rec, stability=0.42)
    store.update_record(rec)

    assert store.active_records_count() == before_active, (
        "update_record must not change the active count"
    )
    assert store.pending_records_count() == before_pending
    assert store.edges_count() == before_edges


def test_non_count_changing_append_provenance_no_spurious_invalidate(store):
    ids = _seed_corpus(store, n_active=2)

    before_active = store.active_records_count()
    before_pending = store.pending_records_count()
    before_edges = store.edges_count()

    store.append_provenance(ids[0], {"session_id": "test-session"})

    assert store.active_records_count() == before_active
    assert store.pending_records_count() == before_pending
    assert store.edges_count() == before_edges


def test_invalidation_during_open_memo_reflected_on_next_scope(store):
    _seed_corpus(store, n_active=3)

    if not _has_count_cache(store):
        with store.count_memo():
            before_in_memo = store.active_records_count()

        rec = _make_rec(seed=777)
        store.insert(rec)
        flush_record_buffer(store)

        after_memo = store.active_records_count()
        assert after_memo == before_in_memo + 1, (
            "write after count_memo scope must be visible in the next read"
        )
        return

    with store.count_memo():
        count_inside_before_write = store.active_records_count()

        rec = _make_rec(seed=888)
        store.insert(rec)
        flush_record_buffer(store)

        count_inside_after_write = store.active_records_count()

    with store.count_memo():
        count_next_scope = store.active_records_count()

    assert count_next_scope == count_inside_before_write + 1, (
        f"the next memo scope must reflect the write that happened during the "
        f"previous open scope; expected {count_inside_before_write + 1}, "
        f"got {count_next_scope}"
    )


def test_all_records_not_called_on_warm_recall_path(store):
    _seed_corpus(store, n_active=5)

    called = []
    orig = store.all_records

    def _spy_all_records():
        called.append(True)
        return orig()

    store.all_records = _spy_all_records  # type: ignore[method-assign]
    try:
        _ = runtime_graph_cache._cache_key(store)
        runtime_graph_cache.load_recall_structural(store)
    finally:
        store.all_records = orig  # type: ignore[method-assign]

    assert not called, (
        "all_records() must NOT be called on the warm standard recall path "
        "(structural recall uses ANN, not a full table scan)"
    )


def test_put_if_gen_refuses_store_after_invalidate():
    from iai_mcp.store._corpus_count_cache import CorpusCountCache

    cache = CorpusCountCache()
    gen = cache.generation()
    cache.invalidate("active")
    cache.put_if_gen("active", 41, gen)
    assert cache.get("active") is None, (
        "a value computed before an invalidate must not repopulate the cache"
    )
    cache.put_if_gen("active", 42, cache.generation())
    assert cache.get("active") == 42


def test_put_if_gen_installs_when_generation_unchanged():
    from iai_mcp.store._corpus_count_cache import CorpusCountCache

    cache = CorpusCountCache()
    gen = cache.generation()
    cache.put_if_gen("edges", 7, gen)
    assert cache.get("edges") == 7


def test_count_recompute_loses_to_concurrent_invalidate(store):
    _seed_corpus(store, n_active=4)

    cache = store._corpus_count_cache
    cache.clear()

    real_generation = cache.generation
    fired: list[bool] = []

    def _generation_then_invalidate():
        gen = real_generation()
        if not fired:
            fired.append(True)
            cache.invalidate("active")
        return gen

    cache.generation = _generation_then_invalidate  # type: ignore[assignment]
    try:
        value = store.active_records_count()
    finally:
        cache.generation = real_generation  # type: ignore[assignment]

    assert fired, "the patched active COUNT recompute must have snapshotted gen"
    assert value == 4
    assert cache.get("active") is None, (
        "a count computed before a mid-recompute invalidate must not be cached; "
        "the generation CAS must refuse the stale put"
    )


def test_concurrent_writer_invalidate_never_caches_stale(store):
    _seed_corpus(store, n_active=6)

    cache = store._corpus_count_cache
    stop = threading.Event()
    errors: list[BaseException] = []

    def _writer():
        try:
            while not stop.is_set():
                cache.invalidate("active")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def _reader():
        try:
            for _ in range(200):
                store.active_records_count()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    w = threading.Thread(target=_writer)
    r = threading.Thread(target=_reader)
    w.start()
    r.start()
    r.join()
    stop.set()
    w.join()

    assert not errors, f"no thread may raise: {errors}"
    cache.invalidate("active")
    assert store.active_records_count() == 6
    assert cache.get("active") == 6


def test_count_memo_cross_thread_isolation(store):
    _seed_corpus(store, n_active=2)

    barrier = threading.Barrier(2)
    a_closed = threading.Event()
    errors: list[BaseException] = []
    b_observation: list[tuple] = []

    def run_a() -> None:
        try:
            with store.count_memo():
                store.active_records_count()
                barrier.wait(timeout=5)
            a_closed.set()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            a_closed.set()

    def run_b() -> None:
        try:
            with store.count_memo():
                store.active_records_count()
                b_memo = getattr(store._count_memo_local, "memo", None)
                barrier.wait(timeout=5)
                a_closed.wait(timeout=5)
                b_observation.append(
                    (b_memo is not None, getattr(store._count_memo_local, "memo", None) is b_memo)
                )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    ta = threading.Thread(target=run_a)
    tb = threading.Thread(target=run_b)
    ta.start()
    tb.start()
    ta.join(timeout=10)
    tb.join(timeout=10)

    assert not errors, f"a thread raised: {errors!r}"
    assert b_observation == [(True, True)], (
        "thread B's per-thread memo slot must be a non-None dict that stays the "
        "same object after thread A's own scope has fully closed"
    )


def test_count_memo_nested_reuse_same_thread(store):
    _seed_corpus(store, n_active=3)
    _force_empty_count_cache(store)

    spy = _CountSpy(store)
    try:
        spy.reset()
        with store.count_memo():
            outer_memo = getattr(store._count_memo_local, "memo", None)
            assert outer_memo is not None, (
                "entering count_memo() must populate the per-thread memo slot"
            )

            runtime_graph_cache._cache_key(store)

            with store.count_memo():
                inner_memo = getattr(store._count_memo_local, "memo", None)
                assert inner_memo is outer_memo, (
                    "a nested count_memo() scope must reuse the outer per-thread memo dict"
                )
                runtime_graph_cache._cache_key(store)

            after_inner_memo = getattr(store._count_memo_local, "memo", None)
            assert after_inner_memo is outer_memo, (
                "exiting a nested count_memo() scope must not clear the outer per-thread memo"
            )
            runtime_graph_cache._cache_key(store)

        assert getattr(store._count_memo_local, "memo", None) is None, (
            "exiting the outermost count_memo() scope must clear the per-thread memo"
        )
    finally:
        spy.restore()

    assert spy.calls_active == 1, (
        f"the active COUNT must reach the engine exactly once across the whole "
        f"nested scope, got {spy.calls_active}"
    )
    assert spy.calls_edges == 1, (
        f"the edges COUNT must reach the engine exactly once across the whole "
        f"nested scope, got {spy.calls_edges}"
    )


def test_count_memo_pooled_thread_reuse(store):
    _seed_corpus(store, n_active=2)

    def op_one() -> None:
        with store.count_memo():
            store.active_records_count()

    def op_two() -> dict | None:
        with store.count_memo():
            memo = getattr(store._count_memo_local, "memo", None)
            return None if memo is None else dict(memo)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(op_one).result(timeout=10)
        second_op_memo = pool.submit(op_two).result(timeout=10)

    assert second_op_memo == {}, (
        f"a fresh count_memo() scope on a reused worker thread must start "
        f"empty; got {second_op_memo}"
    )

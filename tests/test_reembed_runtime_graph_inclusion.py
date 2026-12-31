from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from iai_mcp import retrieve, runtime_graph_cache
from iai_mcp.store import MemoryStore, flush_record_buffer
from iai_mcp.types import EMBED_DIM, MemoryRecord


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


@pytest.fixture(autouse=True)
def _tight_drift(monkeypatch):
    monkeypatch.setenv("IAI_MCP_RGC_DRIFT_ABS", "3")
    monkeypatch.setenv("IAI_MCP_RGC_DRIFT_FRAC", "0.0")
    yield


class _DeterministicEmbedder:
    def embed(self, text: str) -> list[float]:
        seed = abs(hash(text)) % (2**32)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(EMBED_DIM).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        return v.tolist()


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(path=tmp_path / "store")


def _make_rec(seed: int, store: MemoryStore) -> MemoryRecord:
    rng = np.random.default_rng(seed)
    vec = rng.random(store.embed_dim).astype(np.float32)
    vec = (vec / np.linalg.norm(vec)).tolist()
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(), tier="episodic",
        literal_surface=f"surface number {seed} carrying real text",
        aaak_index="", embedding=vec, community_id=None, centrality=0.0,
        detail_level=2, pinned=False, stability=0.0, difficulty=0.0,
        last_reviewed=None, never_decay=False, never_merge=False,
        provenance=[], created_at=now, updated_at=now, tags=[f"tag{seed % 3}"],
        language="en",
    )


def _seed_connected(store: MemoryStore, n: int, seed_base: int = 0) -> list:
    recs = [_make_rec(seed_base + i, store) for i in range(n)]
    for rec in recs:
        store.insert(rec)
    flush_record_buffer(store)
    ids = [rec.id for rec in recs]
    pairs = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
    store.boost_edges(pairs, delta=1.0, edge_type="hebbian")
    return recs


def _insert_pending(store: MemoryStore, surface: str) -> str:
    pid = str(uuid4())
    store.db.insert_pending_row(
        record_id=pid, tier="episodic",
        literal_surface=surface,
        tags_json=json.dumps(["tag0"]), provenance_json=json.dumps([]),
        created_at=datetime.now(timezone.utc).isoformat(),
        updated_at=datetime.now(timezone.utc).isoformat(),
    )
    return pid


def _warm_a_graph(store: MemoryStore) -> int:
    runtime_graph_cache.invalidate(store)
    graph, _assign, _rc = retrieve.build_runtime_graph(store)
    assert not retrieve._runtime_graph_rebuild_needed(store), (
        "freshly-built centrality-bearing cache must be warm"
    )
    return graph.node_count()


def test_reembedded_row_included_in_warm_graph_via_wake_sequence(store):
    recs = _seed_connected(store, n=16, seed_base=200)
    n0 = _warm_a_graph(store)
    assert n0 == 16
    count0 = store.active_records_count()

    pid = _insert_pending(store, "pending surface carrying real text")
    assert store.active_records_count() == count0, "pending row must not count active"

    result = store.db.pending_embeddings_wake_sequence(embedder=_DeterministicEmbedder())
    assert result.get("action") == "wake_sequence", result
    assert result.get("reembed_count") == 1, result

    count_after = store.active_records_count()
    assert count_after == count0 + 1, "re-embed must increment active count by 1"
    assert retrieve._within_drift_tolerance(count0, count_after), (
        "the +1 reembed delta must still be within drift tolerance; otherwise "
        "this test would pass for the wrong reason (an over-tolerance rebuild)"
    )

    graph2, _assign2, _rc2 = retrieve.build_runtime_graph(store)
    assert graph2.node_count() == count_after
    assert graph2.has_node(UUID(pid)), (
        "re-embedded row must be a node in the rebuilt warm graph after the "
        "wake-sequence invalidation"
    )


def test_direct_pending_to_ready_bypass_leaves_row_absent(store):
    recs = _seed_connected(store, n=16, seed_base=400)
    n0 = _warm_a_graph(store)
    assert n0 == 16
    count0 = store.active_records_count()

    pid = _insert_pending(store, "pending surface carrying real text")
    assert store.active_records_count() == count0

    with store.db._conn_lock:
        rng = np.random.default_rng(999)
        v = rng.random(store.embed_dim).astype(np.float32)
        v = v / np.linalg.norm(v)
        store.db._conn.execute(
            "UPDATE records SET embedding = ?, embedding_pending = 0 WHERE id = ?",
            (v.astype(np.float32).tobytes(), pid),
        )
        store.db._conn.commit()

    _force_empty_count_cache_reembed_ext(store)
    count_after = store.active_records_count()
    assert count_after == count0 + 1
    assert retrieve._within_drift_tolerance(count0, count_after)
    assert not retrieve._runtime_graph_rebuild_needed(store), (
        "within-drift bypass must reuse the warm cache (no rebuild)"
    )

    graph2, _assign2, _rc2 = retrieve.build_runtime_graph(store)
    assert not graph2.has_node(UUID(pid)), (
        "without the data-operation invalidation the warm-reuse path excludes "
        "the row"
    )


def test_ordinary_capture_within_drift_does_not_force_rebuild(store):
    recs = _seed_connected(store, n=16, seed_base=600)
    _warm_a_graph(store)
    count0 = store.active_records_count()

    rec = _make_rec(700, store)
    store.insert(rec)
    flush_record_buffer(store)

    count_after = store.active_records_count()
    assert count_after == count0 + 1, "ordinary capture increments active count"
    assert retrieve._within_drift_tolerance(count0, count_after)
    assert not retrieve._runtime_graph_rebuild_needed(store), (
        "an ordinary within-drift capture must not force a runtime-graph rebuild"
    )


def _force_empty_count_cache_reembed_ext(store) -> None:
    cache = getattr(store, "_corpus_count_cache", None)
    if cache is not None and hasattr(cache, "clear"):
        cache.clear()
        return
    counts = getattr(store, "_corpus_counts", None)
    if counts is not None and hasattr(counts, "clear"):
        counts.clear()


def test_reembed_flip_changes_both_counts_and_cache_key(store):
    recs = _seed_connected(store, n=8, seed_base=300)
    pid = _insert_pending(store, "both-count gate pending surface")

    retrieve.build_runtime_graph(store)
    assert runtime_graph_cache._cache_path(store).exists()

    active_before = store.active_records_count()
    pending_before = store.pending_records_count()

    _force_empty_count_cache_reembed_ext(store)

    result = store.db.pending_embeddings_wake_sequence(embedder=_DeterministicEmbedder())
    assert result.get("action") == "wake_sequence", result
    assert result.get("reembed_count", 0) == 1, (
        "exactly one pending row must have been re-embedded"
    )

    active_after = store.active_records_count()
    pending_after = store.pending_records_count()

    assert active_after == active_before + 1, (
        f"reembed must increase active count from {active_before} to "
        f"{active_before + 1}; got {active_after}"
    )

    assert pending_after == pending_before - 1, (
        f"reembed must decrease pending count from {pending_before} to "
        f"{pending_before - 1}; got {pending_after} — "
        "a cache that does not invalidate the pending count on reembed "
        "will hold the stale higher value and fail here"
    )

    assert not runtime_graph_cache._cache_path(store).exists(), (
        "the wake sequence must unlink the warm-graph cache after a reembed "
        "flip; a surviving cache file lets the next build serve a graph that "
        "omits the newly-embedded row"
    )

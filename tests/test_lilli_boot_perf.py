from __future__ import annotations

import json
import os
import random
import resource
import struct
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from conftest import (
    freeze_recall_clock,
    shed_only_node_payload_cap,
)
from iai_mcp.hippo._db import DEFAULT_STORAGE_DRIVER


_LILLI = os.environ.get("LILLI_STORAGE_DRIVER", DEFAULT_STORAGE_DRIVER).lower() == "lilli"

pytestmark = pytest.mark.skipif(
    not _LILLI,
    reason="boot-perf regressions run only under LILLI_STORAGE_DRIVER=lilli",
)


_N_RECORDS = 30_000
_N_EDGES = 45_000

_EMBED_DIM = 384
_EMBED_BYTES = _EMBED_DIM * 4

_STORE_READ_BUDGET_S = 6.0

_FILTERED_COUNT_BUDGET_S = 1.5

_WARM_BUILD_BUDGET_S = 12.0


@pytest.fixture(scope="module")
def lilli_boot_store(tmp_path_factory):
    store_root = tmp_path_factory.mktemp("lilli-boot-perf") / ".iai-mcp"
    store_root.mkdir(parents=True, exist_ok=True)

    _saved: dict[str, str | None] = {}
    _set_vars = {
        "HOME": str(store_root.parent),
        "IAI_MCP_STORE": str(store_root),
        "IAI_DAEMON_SOCKET_PATH": str(store_root / "no-such.sock"),
        "IAI_MCP_CRYPTO_PASSPHRASE": "test-boot-perf-passphrase-lilli",
        "LILLI_STORAGE_DRIVER": "lilli",
        "LILLI_FSYNC_MODE": "fast",
    }
    for k, v in _set_vars.items():
        _saved[k] = os.environ.get(k)
        os.environ[k] = v

    try:
        from iai_mcp.store import MemoryStore

        store = MemoryStore(path=store_root)
        db = store.db

        _populate_records(db, _N_RECORDS)
        _populate_edges(db, _N_EDGES)

        yield store

        store.close()
    finally:
        for k, prior in _saved.items():
            if prior is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prior


def _make_embedding_blob(seed_byte: int) -> bytes:
    val = float(seed_byte % 128)
    return struct.pack(f"<{_EMBED_DIM}f", *([val] * _EMBED_DIM))


def _populate_records(db, n: int) -> None:
    from iai_mcp.hippo import _txn

    rows = []
    now_iso = datetime.now(timezone.utc).isoformat()
    for i in range(1, n + 1):
        rid = str(uuid.UUID(int=i))
        embedding = _make_embedding_blob(i % 256)
        tombstoned_at = None if i % 3 != 0 else "2024-01-01 00:00:00"
        rows.append((
            rid,
            "episodic",
            None,
            embedding,
            tombstoned_at,
            0,
            now_iso,
            now_iso,
        ))

    sql = (
        "INSERT INTO records "
        "(id, tier, literal_surface, embedding, tombstoned_at, "
        " embedding_pending, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
    )

    with db._conn_lock:
        with _txn(db._conn):
            db._conn.executemany(sql, rows)


def _populate_edges(db, n: int) -> None:
    from iai_mcp.hippo import _txn

    rows = []
    for i in range(n):
        src_idx = (i % _N_RECORDS) + 1
        dst_idx = ((i * 7 + 3) % _N_RECORDS) + 1
        src = str(uuid.UUID(int=src_idx))
        dst = str(uuid.UUID(int=dst_idx))
        edge_type = "hebbian" if i % 2 == 0 else "contradicts"
        weight = round(0.5 + (i % 10) * 0.05, 3)
        rows.append((src, dst, edge_type, weight))

    sql = (
        "INSERT OR IGNORE INTO edges (src, dst, edge_type, weight) "
        "VALUES (?, ?, ?, ?)"
    )

    with db._conn_lock:
        with _txn(db._conn):
            db._conn.executemany(sql, rows)


def _get_lilli_conn(db):
    conn = getattr(db, "_conn", None)
    if conn is None:
        return None
    if not hasattr(conn, "full_scan_count"):
        return None
    return conn


def test_count_no_payload_copy(lilli_boot_store) -> None:
    store = lilli_boot_store
    db = store.db
    lconn = _get_lilli_conn(db)

    count = store.active_records_count()
    assert count > 0, "active_records_count() must return a positive number"
    assert count < _N_RECORDS, "active_records_count() must be less than total rows"

    if lconn is None:
        pytest.skip("full_scan_count not available on this connection type")

    lconn.reset_full_scan_count()
    store.active_records_count()
    scans = lconn.full_scan_count()

    assert scans == 0, (
        f"bare COUNT(*) triggered {scans} full scan(s) — expected 0. "
        f"A key-only walk reads page headers without copying row payload bytes. "
        f"Current implementation calls full_scan() which materialises every "
        f"1536-byte embedding blob ({_N_RECORDS} rows × {_EMBED_BYTES} bytes) "
        f"before returning the count. Fix: use a key-only B-tree header walk."
    )


def test_projected_count_skips_embedding(lilli_boot_store) -> None:
    store = lilli_boot_store
    db = store.db
    lconn = _get_lilli_conn(db)

    if lconn is None:
        pytest.skip("full_scan_count not available on this connection type")

    lconn.reset_full_scan_count()
    with db._conn_lock:
        row = db._conn.execute(
            "SELECT COUNT(*) FROM records"
            " WHERE tombstoned_at IS NULL"
            " AND COALESCE(embedding_pending, 0) = 0"
        ).fetchone()
    scans = lconn.full_scan_count()

    count = int(row[0]) if row else 0
    assert count > 0, "filtered COUNT must return a positive number"

    assert scans == 0, (
        f"filtered COUNT(*) triggered {scans} full scan(s) — expected 0. "
        f"The WHERE clause references only tombstoned_at and embedding_pending; "
        f"the engine should decode only those two columns to evaluate the predicate, "
        f"skipping the 1536-byte embedding BLOB. Fix: column-selective decode that "
        f"does not materialise columns absent from the WHERE clause and SELECT list."
    )


def test_boot_graph_build_within_budget(lilli_boot_store) -> None:
    store = lilli_boot_store
    db = store.db
    lconn = _get_lilli_conn(db)

    if lconn is not None:
        lconn.reset_full_scan_count()
    t0 = time.monotonic()
    _count = store.active_records_count()
    stage1_elapsed = time.monotonic() - t0
    if lconn is not None:
        count_scans = lconn.full_scan_count()
    else:
        count_scans = None

    stream_cols = [
        "id",
        "embedding",
        "community_id",
        "embedding_pending",
        "literal_surface",
        "tier",
        "centrality",
        "pinned",
        "tags_json",
        "language",
    ]
    t1 = time.monotonic()
    n_streamed = sum(1 for _ in store.iter_record_columns(stream_cols, batch_size=1024))
    stage2_elapsed = time.monotonic() - t1

    t2 = time.monotonic()
    edges_df = store.db.open_table("edges").to_pandas()
    stage3_elapsed = time.monotonic() - t2

    total_elapsed = stage1_elapsed + stage2_elapsed + stage3_elapsed

    assert n_streamed > 0, "iter_record_columns must yield at least one row"
    assert len(edges_df) > 0, "edges table must contain rows"

    if count_scans is not None:
        assert count_scans == 0, (
            f"active_records_count() triggered {count_scans} full scan(s) during "
            f"the boot graph-build COUNT stage — expected 0. "
            f"Stage breakdown: COUNT={stage1_elapsed:.3f}s, "
            f"stream={stage2_elapsed:.3f}s, edges={stage3_elapsed:.3f}s. "
            f"Fix: route the filtered COUNT through a column-selective scan that "
            f"does not materialise the 1536-byte embedding payload."
        )

    assert total_elapsed < _STORE_READ_BUDGET_S, (
        f"store-read stages took {total_elapsed:.3f}s — exceeds the "
        f"{_STORE_READ_BUDGET_S}s budget. "
        f"Stage breakdown: COUNT={stage1_elapsed:.3f}s, "
        f"stream={stage2_elapsed:.3f}s, edges={stage3_elapsed:.3f}s. "
        f"Stdlib baseline: ~3.8 s total at {_N_RECORDS} records."
    )


def test_filtered_count_sub_second(lilli_boot_store) -> None:
    store = lilli_boot_store

    store.active_records_count()

    t0 = time.monotonic()
    count = store.active_records_count()
    elapsed = time.monotonic() - t0

    assert count > 0, "filtered COUNT must return a positive number"
    assert elapsed < _FILTERED_COUNT_BUDGET_S, (
        f"filtered active_records_count took {elapsed:.3f}s — exceeds the "
        f"{_FILTERED_COUNT_BUDGET_S}s budget. The drift gate issues this COUNT "
        f"on every boot; a scan-resistant read keeps it O(corpus) with no cache "
        f"thrash so it stays sub-second."
    )


def test_warm_build_runtime_graph_is_cache_hit(lilli_boot_store) -> None:
    from iai_mcp.retrieve import build_runtime_graph, _runtime_graph_rebuild_needed

    store = lilli_boot_store

    build_runtime_graph(store)

    assert _runtime_graph_rebuild_needed(store) is False, (
        "a freshly-prewarmed cache must be recognised as fresh — the saved "
        "payload_record_count must equal active_records_count (both excluding "
        "tombstoned records) so the drift gate accepts the cache"
    )

    t0 = time.monotonic()
    graph, _assignment, _rich_club = build_runtime_graph(store)
    elapsed = time.monotonic() - t0

    assert sum(1 for _ in graph.iter_nodes()) > 0, "warm build must produce a non-empty graph"
    assert elapsed < _WARM_BUILD_BUDGET_S, (
        f"warm build_runtime_graph took {elapsed:.3f}s — exceeds the "
        f"{_WARM_BUILD_BUDGET_S}s budget. A prewarmed cache must HIT (cheap "
        f"reconstruction), not run a cold full rebuild (~60-80 s). Check the "
        f"cache-freshness drift gate: the graph stream must exclude tombstoned "
        f"records so payload_record_count matches active_records_count."
    )


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_int_list(name: str, default: str) -> list[int]:
    raw = os.environ.get(name, default)
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


_DIM1_RECORD_COUNT = _env_int("IAI_MCP_BOOT_PERF_DIM1_RECORDS", 40)
_DIM1_EDGE_COUNTS = _env_int_list("IAI_MCP_BOOT_PERF_DIM1_EDGE_COUNTS", "60,600")

_DIM2_RECORD_COUNT = _env_int("IAI_MCP_BOOT_PERF_DIM2_RECORDS", 40)
_DIM2_EDGE_COUNT = _env_int("IAI_MCP_BOOT_PERF_DIM2_EDGES", 200)
_DIM2_CALLER_COUNTS = _env_int_list("IAI_MCP_BOOT_PERF_DIM2_CALLERS", "1,4")


def _set_lilli_env(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setenv("IAI_MCP_STORE", str(root))
    monkeypatch.setenv("IAI_DAEMON_SOCKET_PATH", str(root / "no-such.sock"))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("LILLI_FSYNC_MODE", "fast")
    monkeypatch.setenv("IAI_MCP_RO_POOL_OFF", "1")


def _populate_edges_for(db, n_edges: int, n_records: int) -> None:
    from iai_mcp.hippo import _txn

    available = n_records * (n_records - 1) * 2
    if n_edges > available:
        raise ValueError(
            f"requested {n_edges} distinct edges exceeds the available "
            f"non-self-loop triple space {available} at n_records={n_records}"
        )

    rng = random.Random(1337)
    edge_types = ("hebbian", "contradicts")
    seen: set[tuple[int, int, str]] = set()
    rows = []
    while len(rows) < n_edges:
        src_idx = rng.randint(1, n_records)
        dst_idx = rng.randint(1, n_records)
        if src_idx == dst_idx:
            continue
        edge_type = edge_types[rng.randint(0, 1)]
        triple = (src_idx, dst_idx, edge_type)
        if triple in seen:
            continue
        seen.add(triple)
        src = str(uuid.UUID(int=src_idx))
        dst = str(uuid.UUID(int=dst_idx))
        weight = round(0.5 + (len(rows) % 10) * 0.05, 3)
        rows.append((src, dst, edge_type, weight))

    sql = (
        "INSERT OR IGNORE INTO edges (src, dst, edge_type, weight) "
        "VALUES (?, ?, ?, ?)"
    )
    with db._conn_lock:
        with _txn(db._conn):
            db._conn.executemany(sql, rows)


def _build_dim_shed_state_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_records: int, n_edges: int,
):
    from iai_mcp import runtime_graph_cache
    from iai_mcp.retrieve import build_runtime_graph
    from iai_mcp.store import MemoryStore

    store_root = tmp_path / ".iai-mcp"
    store_root.mkdir(parents=True, exist_ok=True)
    _set_lilli_env(monkeypatch, store_root)
    monkeypatch.setattr(
        runtime_graph_cache, "MAX_CACHE_BYTES", shed_only_node_payload_cap(n_records),
    )

    store = MemoryStore(path=store_root)
    _populate_records(store.db, n_records)
    _populate_edges_for(store.db, n_edges, n_records)

    build_runtime_graph(store)
    store._warm_graph_bundle = None
    return store


@pytest.mark.parametrize("edge_count", _DIM1_EDGE_COUNTS)
def test_dim1_active_records_count_cells_shed_payload(tmp_path, monkeypatch, edge_count) -> None:
    from iai_mcp.retrieve import _runtime_graph_rebuild_needed

    lock_free_store = _build_dim_shed_state_store(
        tmp_path / "lockfree", monkeypatch, _DIM1_RECORD_COUNT, edge_count,
    )
    assert _runtime_graph_rebuild_needed(lock_free_store) is False, (
        "shed-state store must land on the lock-free no-rebuild branch"
    )
    lock_free_store.close()

    cold_root = tmp_path / "cold" / ".iai-mcp"
    cold_root.mkdir(parents=True, exist_ok=True)
    _set_lilli_env(monkeypatch, cold_root)

    from iai_mcp.store import MemoryStore

    store = MemoryStore(path=cold_root)
    _populate_records(store.db, _DIM1_RECORD_COUNT)
    _populate_edges_for(store.db, edge_count, _DIM1_RECORD_COUNT)

    lconn = _get_lilli_conn(store.db)
    if lconn is None:
        pytest.skip("full_scan_count/cells_visited_count not available on this connection type")

    store._corpus_count_cache.invalidate("active")
    lconn.reset_full_scan_count()
    lconn.reset_cells_visited_count()
    count = store.active_records_count()
    full_scans = lconn.full_scan_count()
    cells_visited = lconn.cells_visited_count()
    store.close()

    assert count > 0, "active_records_count() must return a positive number"
    assert count < _DIM1_RECORD_COUNT, "the fixture tombstones a third of rows"
    assert full_scans is not None
    assert cells_visited > 0, (
        f"cells_visited_count was {cells_visited} at edge_count={edge_count} "
        f"records={_DIM1_RECORD_COUNT} -- expected > 0 on a cold connection"
    )


@pytest.mark.parametrize("caller_count", _DIM2_CALLER_COUNTS)
def test_dim2_concurrent_build_runtime_graph_peak_rss_shed_payload(
    tmp_path, monkeypatch, caller_count,
) -> None:
    from iai_mcp.retrieve import _runtime_graph_rebuild_needed, build_runtime_graph

    store = _build_dim_shed_state_store(
        tmp_path, monkeypatch, _DIM2_RECORD_COUNT, _DIM2_EDGE_COUNT,
    )
    assert _runtime_graph_rebuild_needed(store) is False, (
        "shed-state store must land on the lock-free no-rebuild branch"
    )

    barrier = threading.Barrier(caller_count)
    results: list = [None] * caller_count
    errors: list = []

    def _call(i: int) -> None:
        try:
            barrier.wait(timeout=30)
            results[i] = build_runtime_graph(store)
        except Exception as exc:  # noqa: BLE001
            errors.append((i, exc))

    threads = [threading.Thread(target=_call, args=(i,)) for i in range(caller_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    store.close()

    assert not errors, f"concurrent build_runtime_graph callers raised: {errors}"
    assert all(r is not None for r in results), "every concurrent caller must return a bundle"

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert peak_rss > 0, f"peak RSS reading unavailable at caller_count={caller_count}"


@pytest.mark.parametrize("caller_count", [1, 4])
def test_dim2_materialization_count_deterministic_regression_fence(
    tmp_path, monkeypatch, caller_count,
) -> None:
    from iai_mcp import retrieve
    from iai_mcp.retrieve import _runtime_graph_rebuild_needed, build_runtime_graph

    n_records = 40
    n_edges = 2000

    store = _build_dim_shed_state_store(tmp_path, monkeypatch, n_records, n_edges)

    with store.db._conn_lock:
        row = store.db._conn.execute("SELECT COUNT(*) FROM edges").fetchone()
    assert int(row[0]) == n_edges, (
        "fixture edges table must hold the exact requested distinct count"
    )

    assert _runtime_graph_rebuild_needed(store) is False, (
        "shed-state store must land on the lock-free no-rebuild branch"
    )

    materialize_count = {"n": 0}
    count_lock = threading.Lock()
    real_impl = retrieve._build_runtime_graph_impl

    def _counting_impl(store_arg):
        with count_lock:
            materialize_count["n"] += 1
        return real_impl(store_arg)

    monkeypatch.setattr(retrieve, "_build_runtime_graph_impl", _counting_impl)

    barrier = threading.Barrier(caller_count)
    results: list = [None] * caller_count
    errors: list = []

    def _call(i: int) -> None:
        try:
            barrier.wait(timeout=30)
            results[i] = build_runtime_graph(store)
        except Exception as exc:  # noqa: BLE001
            errors.append((i, exc))

    threads = [threading.Thread(target=_call, args=(i,)) for i in range(caller_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    store.close()

    assert all(not t.is_alive() for t in threads), "a build worker hung"
    assert not errors, f"concurrent build_runtime_graph callers raised: {errors}"
    assert all(r is not None for r in results), "every concurrent caller must return a bundle"

    assert materialize_count["n"] == 1, (
        f"expected exactly one expensive materialize under {caller_count} "
        f"concurrent callers, got {materialize_count['n']}"
    )


def test_populate_edges_for_emits_genuinely_distinct_edges(tmp_path, monkeypatch) -> None:
    n_records = 40
    n_edges = 2000
    store_root = tmp_path / ".iai-mcp"
    store_root.mkdir(parents=True, exist_ok=True)
    _set_lilli_env(monkeypatch, store_root)

    from iai_mcp.store import MemoryStore

    store = MemoryStore(path=store_root)
    _populate_records(store.db, n_records)
    _populate_edges_for(store.db, n_edges, n_records)

    db = store.db
    with db._conn_lock:
        row = db._conn.execute("SELECT COUNT(*) FROM edges").fetchone()
    store.close()

    count = int(row[0]) if row else 0
    assert count == n_edges, (
        f"expected {n_edges} distinct edges, got {count} -- the "
        "generator under-populated the edges table"
    )


_RANKING_GOLDEN_PATH = Path(__file__).resolve().parent / "data" / "ranking_parity_golden.json"


class _GoldenFakeEmbedder:
    def __init__(self, vec: list[float]) -> None:
        self._vec = vec

    def embed(self, text: str) -> list[float]:
        return list(self._vec)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vec) for _ in texts]


def _canonical_ranked_hits(hits) -> list[dict]:
    return [
        {"record_id": str(h.record_id), "score": round(float(h.score), 6)}
        for h in hits
    ]


def test_ranking_golden_shed_payload_reproducible(shed_state_store, monkeypatch) -> None:
    from iai_mcp import runtime_graph_cache
    from iai_mcp.pipeline import recall_for_benchmark
    from iai_mcp.retrieve import _runtime_graph_rebuild_needed, build_runtime_graph
    from iai_mcp.types import EMBED_DIM

    store, records = shed_state_store
    assert _runtime_graph_rebuild_needed(store) is False, (
        "shed_state_store fixture must land on the lock-free no-rebuild branch"
    )
    cached = runtime_graph_cache.try_load(store)
    assert cached is not None, "shed_state_store fixture must have a saved cache"
    _assignment, _rich_club, node_payload, _max_degree, _extra = cached
    assert len(node_payload) == 0, "shed_state_store fixture must have shed node_payload"

    freeze_recall_clock(monkeypatch)

    graph, assignment, rich_club = build_runtime_graph(store)

    cue_vec = [0.0] * EMBED_DIM
    cue_vec[0] = 1.0
    embedder = _GoldenFakeEmbedder(cue_vec)

    def _recall():
        resp = recall_for_benchmark(
            store=store, graph=graph, assignment=assignment, rich_club=rich_club,
            embedder=embedder, cue="shed state fixture cue",
            session_id="ranking-golden", k_hits=len(records),
        )
        return _canonical_ranked_hits(resp.hits)

    computed = _recall()
    assert computed == _recall(), (
        "re-running recall_for_benchmark on the same shed-path graph must be "
        "byte-identical (deterministic re-run check)"
    )

    if not _RANKING_GOLDEN_PATH.exists():
        _RANKING_GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        _RANKING_GOLDEN_PATH.write_text(
            json.dumps(computed, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        return

    golden = json.loads(_RANKING_GOLDEN_PATH.read_text(encoding="utf-8"))
    assert computed == golden, (
        "ranked recall output on the shed-state fixture diverged from the "
        "committed golden"
    )


def test_active_records_count_scan_resistant_on_shed_state(shed_state_store) -> None:
    store, _records = shed_state_store
    db = store.db
    lconn = _get_lilli_conn(db)

    if lconn is None:
        pytest.skip("full_scan_count not available on this connection type")

    lconn.reset_full_scan_count()
    count = store.active_records_count()
    scans = lconn.full_scan_count()

    assert count > 0, "active_records_count() must return a positive number"
    assert scans == 0, (
        f"filtered active_records_count() triggered {scans} full scan(s) on "
        f"the shed-state fixture -- expected 0. A key-only page walk must "
        f"serve this COUNT without materialising row payloads."
    )

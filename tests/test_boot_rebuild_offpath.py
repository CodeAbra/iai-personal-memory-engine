from __future__ import annotations

import ast
from pathlib import Path

import pytest


def _daemon_source() -> str:
    import iai_mcp.daemon as _daemon

    return Path(_daemon.__file__).read_text(encoding="utf-8")


def test_boot_preload_dispatches_build_off_the_loop() -> None:
    tree = ast.parse(_daemon_source())

    has_to_thread = False
    inline_on_loop_build_calls: list[int] = []

    def _walk(node: ast.AST, *, in_async: bool) -> None:
        for child in ast.iter_child_nodes(node):
            child_in_async = in_async
            if isinstance(child, ast.AsyncFunctionDef):
                child_in_async = True
            elif isinstance(child, ast.FunctionDef):
                child_in_async = False

            if isinstance(child, ast.Call):
                func = child.func
                if isinstance(func, ast.Attribute) and func.attr == "to_thread":
                    nonlocal has_to_thread
                    has_to_thread = True
                elif in_async and _names_build_runtime_graph(func):
                    inline_on_loop_build_calls.append(child.lineno)

            _walk(child, in_async=child_in_async)

    _walk(tree, in_async=False)

    assert has_to_thread, (
        "expected the daemon to dispatch heavy work via asyncio.to_thread (the "
        "off-loop mechanism); found no to_thread dispatch at all -- the "
        "off-loop worker-thread path may have been removed"
    )
    assert not inline_on_loop_build_calls, (
        f"found inline (on-loop) build_runtime_graph call(s) directly inside "
        f"async function(s) at daemon/__init__.py line(s) "
        f"{inline_on_loop_build_calls} -- the boot rebuild must always run off "
        f"the loop (via asyncio.to_thread, directly or through a sync wrapper) "
        f"so it cannot starve the event loop"
    )


def _names_build_runtime_graph(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == "build_runtime_graph"
    if isinstance(node, ast.Name):
        return node.id == "build_runtime_graph"
    return False


def test_boot_rebuild_has_incremental_delta_path() -> None:
    from iai_mcp import retrieve
    from iai_mcp import runtime_graph_cache

    candidates = [
        (retrieve, "build_runtime_graph_incremental"),
        (retrieve, "update_runtime_graph_delta"),
        (retrieve, "_build_runtime_graph_incremental"),
        (runtime_graph_cache, "apply_delta"),
        (runtime_graph_cache, "update_incremental"),
    ]
    found = [
        f"{mod.__name__}.{name}"
        for mod, name in candidates
        if callable(getattr(mod, name, None))
    ]
    assert found, (
        "no incremental / delta-only runtime-graph rebuild path exists "
        "(searched: "
        + ", ".join(f"{mod.__name__}.{name}" for mod, name in candidates)
        + "). Without it, every cache miss pays a full whole-corpus pass, which "
        "-- even off-loop -- holds a worker thread + the shared read path for "
        "the full build and can starve a concurrent foreground recall."
    )


@pytest.fixture(autouse=True)
def _crypto_passphrase(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test-passphrase-not-secret")
    yield


@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch: pytest.MonkeyPatch):
    import keyring as _keyring

    fake: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(_keyring, "get_password", lambda s, u: fake.get((s, u)))
    monkeypatch.setattr(
        _keyring, "set_password", lambda s, u, p: fake.__setitem__((s, u), p)
    )
    monkeypatch.setattr(
        _keyring, "delete_password", lambda s, u: fake.pop((s, u), None)
    )
    yield fake


def _make_graph_fixture_rec(seed: int, store):
    import numpy as np
    from datetime import datetime, timezone
    from uuid import uuid4
    from iai_mcp.types import MemoryRecord

    rng = np.random.default_rng(seed)
    vec = rng.random(store.embed_dim).astype(np.float32)
    vec = (vec / np.linalg.norm(vec)).tolist()
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=f"delta-equivalence fixture surface {seed}",
        aaak_index="",
        embedding=vec,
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
        tags=[f"tag{seed % 3}"],
        language="en",
    )


def _emb_of(payload: dict):
    emb = payload.get("embedding")
    return [] if emb is None else emb


def _graph_node_snapshot(graph) -> dict[str, tuple]:
    out: dict[str, tuple] = {}
    for label, payload in graph._node_payload.items():
        out[label] = (
            tuple(round(float(x), 6) for x in _emb_of(payload)),
            payload.get("surface", ""),
            payload.get("tier", "episodic"),
            bool(payload.get("pinned", False)),
            tuple(sorted(payload.get("tags") or [])),
            payload.get("language", "en"),
        )
    return out


def _graph_edge_snapshot(graph) -> set[tuple]:
    out: set[tuple] = set()
    for u_label, neighbors in graph._adj.items():
        for v_label, attrs in neighbors.items():
            if u_label <= v_label and attrs:
                out.add(
                    (u_label, v_label, str(attrs.get("edge_type")), float(attrs.get("weight", 1.0)))
                )
    return out


def test_incremental_delta_equals_full_rebuild_after_small_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iai_mcp import retrieve, runtime_graph_cache
    from iai_mcp.store import MemoryStore, flush_edge_buffer, flush_record_buffer

    store = MemoryStore(path=tmp_path / "store")
    store.root = tmp_path

    base_recs = [_make_graph_fixture_rec(seed, store) for seed in range(10)]
    for rec in base_recs:
        store.insert(rec)
    flush_record_buffer(store)
    base_ids = [r.id for r in base_recs]
    store.boost_edges(
        [(base_ids[i], base_ids[i + 1]) for i in range(len(base_ids) - 1)],
        delta=1.0,
        edge_type="hebbian",
    )
    store.boost_edges(
        [(base_ids[0], base_ids[i]) for i in (2, 3, 4)],
        delta=1.0,
        edge_type="hebbian",
    )
    flush_edge_buffer(store)

    retrieve.build_runtime_graph(store)
    cached = runtime_graph_cache.try_load(store)
    assert cached is not None
    assert cached[2], "the cache must carry a non-empty node_payload for this fixture size"

    new_recs = [_make_graph_fixture_rec(1000 + i, store) for i in range(2)]
    for rec in new_recs:
        store.insert(rec)
    flush_record_buffer(store)
    store.boost_edges(
        [(base_ids[0], new_recs[0].id)], delta=1.0, edge_type="hebbian",
    )
    flush_edge_buffer(store)

    assert runtime_graph_cache.try_load(store) is not None, (
        "fixture drift crossed a cache-key staleness window — the incremental "
        "call would delegate and this test would compare the wrong machinery"
    )

    incr_graph, incr_assignment, _incr_rc = retrieve.build_runtime_graph_incremental(store)

    runtime_graph_cache.invalidate(store)
    full_graph, full_assignment, _full_rc = retrieve.build_runtime_graph(store)

    assert incr_graph.node_count() == full_graph.node_count() == 12
    incr_nodes = _graph_node_snapshot(incr_graph)
    full_nodes = _graph_node_snapshot(full_graph)
    incr_nodes_no_centrality = {k: v for k, v in incr_nodes.items()}
    full_nodes_no_centrality = {k: v for k, v in full_nodes.items()}
    assert incr_nodes_no_centrality == full_nodes_no_centrality, (
        "incremental delta rebuild's node payload diverges from a full "
        "rebuild over the same corpus state"
    )
    assert _graph_edge_snapshot(incr_graph) == _graph_edge_snapshot(full_graph), (
        "incremental delta rebuild's edge set diverges from a full rebuild "
        "over the same corpus state"
    )
    assert incr_assignment is not None
    assert full_assignment is not None


def test_incremental_delta_falls_back_to_full_rebuild_without_cache(
    tmp_path: Path,
) -> None:
    from iai_mcp import retrieve
    from iai_mcp.store import MemoryStore, flush_record_buffer

    store = MemoryStore(path=tmp_path / "store")
    store.root = tmp_path
    for seed in range(5):
        store.insert(_make_graph_fixture_rec(seed, store))
    flush_record_buffer(store)

    graph, assignment, _rc = retrieve.build_runtime_graph_incremental(store)
    assert graph.node_count() == 5
    assert assignment is not None


def test_graph_stream_yields_at_bounded_chunk_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iai_mcp import retrieve
    from iai_mcp.store import MemoryStore, flush_record_buffer

    monkeypatch.setenv("IAI_MCP_RGC_STREAM_CHUNK_ROWS", "4")

    store = MemoryStore(path=tmp_path / "store")
    store.root = tmp_path
    for seed in range(37):
        store.insert(_make_graph_fixture_rec(seed, store))
    flush_record_buffer(store)

    yield_calls = {"n": 0}
    real_yield = retrieve._yield_to_event_loop

    def _counting_yield():
        yield_calls["n"] += 1
        real_yield()

    monkeypatch.setattr(retrieve, "_yield_to_event_loop", _counting_yield)

    graph, _assignment, _rc = retrieve.build_runtime_graph(store)

    assert graph.node_count() == 37
    assert yield_calls["n"] >= 8, (
        f"expected the chunked stream to yield repeatedly (>= 8 times for 37 "
        f"rows at chunk size 4), got {yield_calls['n']} -- the yield may have "
        f"collapsed to a single post-hoc call instead of real interleaving"
    )

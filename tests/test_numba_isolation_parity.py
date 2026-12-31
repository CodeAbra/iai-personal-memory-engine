from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from iai_mcp.community import detect_communities
from iai_mcp.graph import MemoryGraph
from iai_mcp.store import MemoryStore

_DIM = 384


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


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    s = MemoryStore(path=tmp_path / "lancedb")
    s.root = tmp_path
    return s


def _partition(node_to_community: dict) -> frozenset:
    groups: dict = {}
    for node_id, community_id in node_to_community.items():
        groups.setdefault(community_id, set()).add(str(node_id))
    return frozenset(frozenset(members) for members in groups.values())


def _seed_planted_partition(
    store: MemoryStore,
    n_total: int,
    K: int,
    n_intra_per_block: int,
    n_inter: int,
    seed: int,
) -> list[UUID]:
    rng = np.random.default_rng(seed)
    db = store.db
    ids: list[UUID] = []
    now_iso = datetime.now(timezone.utc).isoformat()
    block_size = n_total // K
    with db._conn_lock:
        cur = db._conn.cursor()
        rows = []
        for _ in range(n_total):
            rid = uuid4()
            ids.append(rid)
            emb = rng.standard_normal(_DIM).astype(np.float32).tobytes()
            rows.append((str(rid), "episodic", "", "", emb, now_iso))
        cur.executemany(
            "INSERT INTO records (id, tier, literal_surface, aaak_index,"
            " embedding, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        seen: set[tuple[str, str]] = set()
        e_rows: list = []
        for b in range(K):
            added = 0
            while added < n_intra_per_block:
                i = b * block_size + int(rng.integers(0, block_size))
                j = b * block_size + int(rng.integers(0, block_size))
                if i == j:
                    continue
                pair = (str(ids[i]), str(ids[j]))
                if pair in seen or (pair[1], pair[0]) in seen:
                    continue
                seen.add(pair)
                e_rows.append((pair[0], pair[1], "hebbian", 1.0, now_iso))
                added += 1
        added = 0
        while added < n_inter:
            i = int(rng.integers(0, n_total))
            j = int(rng.integers(0, n_total))
            if i == j:
                continue
            pair = (str(ids[i]), str(ids[j]))
            if pair in seen or (pair[1], pair[0]) in seen:
                continue
            seen.add(pair)
            e_rows.append((pair[0], pair[1], "hebbian", 1.0, now_iso))
            added += 1
        cur.executemany(
            "INSERT INTO edges (src, dst, edge_type, weight, updated_at)"
            " VALUES (?, ?, ?, ?, ?)",
            e_rows,
        )
    return ids


def _build_graph_from_store(store: MemoryStore) -> MemoryGraph:
    g = MemoryGraph()
    for rec in store.all_records():
        g.add_node(rec.id, None, list(rec.embedding))
    edges_df = store.db.open_table("edges").to_pandas()
    if not edges_df.empty:
        for row in edges_df.itertuples():
            g.add_edge(
                UUID(str(row.src)),
                UUID(str(row.dst)),
                weight=float(getattr(row, "weight", 1.0) or 1.0),
            )
    return g


def test_child_partition_matches_in_process_seeded(store: MemoryStore) -> None:
    from iai_mcp.runtime_graph_cache import compute_assignment_in_child

    _seed_planted_partition(
        store, n_total=800, K=4, n_intra_per_block=5000, n_inter=200, seed=11,
    )
    graph = _build_graph_from_store(store)

    ref = detect_communities(graph, prior=None, prior_mode="seeded")
    assert ref.backend != "flat", (
        f"fixture regressed to flat backend ({ref.backend!r}); "
        f"parity guard is vacuous unless mosaic actually runs"
    )
    assert len(set(ref.node_to_community.values())) > 1, (
        "fixture must yield multiple communities to exercise the partition"
    )

    child = compute_assignment_in_child(graph, prior_mode="seeded")

    assert _partition(child.node_to_community) == _partition(ref.node_to_community)
    assert len(child.community_centroids) == len(ref.community_centroids)


def test_child_partition_matches_in_process_cold(store: MemoryStore) -> None:
    from iai_mcp.runtime_graph_cache import compute_assignment_in_child

    _seed_planted_partition(
        store, n_total=800, K=4, n_intra_per_block=5000, n_inter=200, seed=23,
    )
    graph = _build_graph_from_store(store)

    ref = detect_communities(graph, prior=None, prior_mode="cold")
    assert ref.backend != "flat", (
        f"fixture regressed to flat backend ({ref.backend!r}); "
        f"cold-mode parity guard is vacuous unless mosaic actually runs"
    )

    child = compute_assignment_in_child(graph, prior_mode="cold")

    assert _partition(child.node_to_community) == _partition(ref.node_to_community)


def test_topology_consumed_community_count_matches(store: MemoryStore) -> None:
    from iai_mcp.runtime_graph_cache import compute_assignment_in_child

    _seed_planted_partition(
        store, n_total=800, K=4, n_intra_per_block=5000, n_inter=200, seed=31,
    )
    graph = _build_graph_from_store(store)

    ref = detect_communities(graph, prior=None, prior_mode="seeded")
    child = compute_assignment_in_child(graph, prior_mode="seeded")

    assert int(len(child.community_centroids)) == int(len(ref.community_centroids))


def test_crisis_relabel_partition_matches(store: MemoryStore) -> None:
    from iai_mcp.runtime_graph_cache import compute_assignment_in_child

    _seed_planted_partition(
        store, n_total=800, K=4, n_intra_per_block=5000, n_inter=200, seed=37,
    )
    graph = _build_graph_from_store(store)

    ref = detect_communities(graph, prior=None, prior_mode="cold")
    child = compute_assignment_in_child(graph, prior_mode="cold")

    assert _partition(child.node_to_community) == _partition(ref.node_to_community)


def test_synchronous_topology_snapshot_stays_in_process(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import iai_mcp.runtime_graph_cache as rgc
    import iai_mcp.sigma as sigma

    spawned = {"n": 0}
    real = rgc.compute_assignment_in_child

    def _counting(graph, **kw):
        spawned["n"] += 1
        return real(graph, **kw)

    monkeypatch.setattr(rgc, "compute_assignment_in_child", _counting)

    _seed_planted_partition(
        store, n_total=300, K=4, n_intra_per_block=1500, n_inter=100, seed=53,
    )
    graph = _build_graph_from_store(store)

    snap = sigma.compute_topology_snapshot(graph)

    assert spawned["n"] == 0, (
        "synchronous topology snapshot spawned a child; the interactive path "
        "must compute community detection in-process"
    )
    assert snap["community_count"] >= 1


def test_background_topology_routes_to_child(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import iai_mcp.runtime_graph_cache as rgc
    import iai_mcp.sigma as sigma

    spawned = {"n": 0}
    real = rgc.compute_assignment_in_child

    def _counting(graph, **kw):
        spawned["n"] += 1
        return real(graph, **kw)

    monkeypatch.setattr(rgc, "compute_assignment_in_child", _counting)

    _seed_planted_partition(
        store, n_total=300, K=4, n_intra_per_block=1500, n_inter=100, seed=59,
    )

    snap = sigma.compute_and_emit(store)

    assert spawned["n"] == 1, (
        "background topology pass did not route community detection to the child"
    )
    assert snap["community_count"] >= 1


def _count_vm_allocate_regions(pid: int) -> int:
    out = subprocess.run(
        ["/usr/bin/vmmap", "-resident", str(pid)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return sum(
        1 for line in out.stdout.splitlines() if line.startswith("VM_ALLOCATE")
    )


@pytest.mark.skipif(
    platform.system() != "Darwin",
    reason="parent-region isolation is measured via macOS vmmap",
)
def test_parent_region_count_flat_across_repeated_child_calls(
    store: MemoryStore,
) -> None:
    import os

    from iai_mcp.runtime_graph_cache import compute_assignment_in_child

    _seed_planted_partition(
        store, n_total=300, K=4, n_intra_per_block=1500, n_inter=100, seed=41,
    )
    graph = _build_graph_from_store(store)

    compute_assignment_in_child(graph, prior_mode="seeded")

    before = _count_vm_allocate_regions(os.getpid())
    for _ in range(10):
        compute_assignment_in_child(graph, prior_mode="seeded")
    after = _count_vm_allocate_regions(os.getpid())

    delta = after - before
    assert delta < 50, (
        f"parent VM_ALLOCATE region count grew by {delta} across 10 child "
        f"calls (before={before}, after={after}); numba JIT is leaking into "
        f"the parent instead of the child"
    )


def test_child_modularity_matches_in_process(store: MemoryStore) -> None:
    from iai_mcp.runtime_graph_cache import compute_assignment_in_child

    _seed_planted_partition(
        store, n_total=800, K=4, n_intra_per_block=5000, n_inter=200, seed=71,
    )
    graph = _build_graph_from_store(store)

    ref = detect_communities(graph, prior=None, prior_mode="cold")
    assert ref.backend != "flat", (
        f"fixture regressed to flat backend ({ref.backend!r}); "
        f"modularity parity guard is vacuous unless mosaic actually runs"
    )
    assert ref.modularity > 0.0, (
        f"in-process modularity is {ref.modularity}; planted-partition fixture "
        f"must yield a positive CPM modularity to exercise the parity guard"
    )

    child = compute_assignment_in_child(graph, prior_mode="cold")

    assert abs(child.modularity - ref.modularity) < 1e-6, (
        f"child modularity {child.modularity} differs from in-process "
        f"{ref.modularity} by more than 1e-6; the spawn path is not streaming "
        f"the real modularity"
    )
    assert child.modularity != 0.0, (
        "child modularity is 0.0 — the spawn path is still returning the "
        "hard-coded sentinel instead of the real CPM value"
    )


def test_sigma_compute_and_emit_degrades_on_child_crash(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import iai_mcp.runtime_graph_cache as rgc
    import iai_mcp.sigma as sigma

    _seed_planted_partition(
        store, n_total=300, K=4, n_intra_per_block=1500, n_inter=100, seed=83,
    )

    def _crash(*_args, **_kwargs):
        raise EOFError("simulated pipe-EOF child crash")

    monkeypatch.setattr(rgc, "compute_assignment_in_child", _crash)

    snap = sigma.compute_and_emit(store)

    assert snap is not None, "compute_and_emit returned None on child crash"
    assert "community_count" in snap, (
        f"degraded snapshot missing community_count: {snap!r}"
    )
    assert snap.get("community_count", 0) >= 0


def test_child_with_centrality_matches_in_process(store: MemoryStore) -> None:
    from iai_mcp.centrality_approx import centrality_for_runtime
    from iai_mcp.runtime_graph_cache import compute_assignment_in_child

    _seed_planted_partition(
        store, n_total=300, K=4, n_intra_per_block=1500, n_inter=100, seed=97,
    )
    graph = _build_graph_from_store(store)

    ref_centrality = centrality_for_runtime(graph)
    assert ref_centrality, "fixture produced an empty centrality map"

    _child_assignment, child_centrality = compute_assignment_in_child(
        graph, prior_mode="seeded", with_centrality=True
    )

    assert set(child_centrality.keys()) == set(ref_centrality.keys()), (
        "child centrality map covers a different node set than in-process"
    )
    mismatches = []
    for node_id, ref_val in ref_centrality.items():
        child_val = child_centrality.get(node_id, float("nan"))
        if abs(child_val - ref_val) > 1e-9:
            mismatches.append((node_id, ref_val, child_val))
    assert not mismatches, (
        f"child centrality diverges from in-process for {len(mismatches)} nodes; "
        f"first 3: {mismatches[:3]}"
    )

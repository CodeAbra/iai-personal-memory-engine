from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from iai_mcp import retrieve, runtime_graph_cache
from iai_mcp.graph import MemoryGraph
from iai_mcp.store import MemoryStore
from iai_mcp.types import MemoryRecord

_EMPTY_EMB = np.zeros(0, dtype=np.float32)


def _emb_bytes(emb: "np.ndarray | None") -> bytes:
    return (_EMPTY_EMB if emb is None else np.asarray(emb, dtype=np.float32)).tobytes()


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


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    s = MemoryStore(path=tmp_path / "store")
    s.root = tmp_path
    return s


def _make_rec(seed: int, store: MemoryStore) -> MemoryRecord:
    rng = np.random.default_rng(seed)
    vec = rng.random(store.embed_dim).astype(np.float32)
    vec = (vec / np.linalg.norm(vec)).tolist()
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=f"surface number {seed} carrying real text",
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


def _flush_store(store: MemoryStore) -> None:
    from iai_mcp.store._buffers import flush_edge_buffer, flush_record_buffer

    flush_record_buffer(store)
    flush_edge_buffer(store)


def _seed_store(store: MemoryStore, n: int, seed_base: int = 0) -> list[UUID]:
    ids: list[UUID] = []
    for i in range(n):
        rec = _make_rec(seed_base + i, store)
        store.insert(rec)
        ids.append(rec.id)
    _flush_store(store)
    return ids


def _seed_store_connected(
    store: MemoryStore, n: int, seed_base: int = 0
) -> list[UUID]:
    ids = _seed_store(store, n, seed_base=seed_base)
    backbone = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
    store.boost_edges(backbone, delta=1.0, edge_type="hebbian")
    rng = np.random.default_rng(seed_base)
    chords: list[tuple[UUID, UUID]] = []
    for _ in range(max(1, n // 10)):
        a, b = int(rng.integers(0, n)), int(rng.integers(0, n))
        if a != b:
            chords.append((ids[a], ids[b]))
    if chords:
        store.boost_edges(chords, delta=1.0, edge_type="hebbian")
    _flush_store(store)
    return ids


def _connected_graph(n: int, seed: int) -> MemoryGraph:
    rng = np.random.default_rng(seed)
    ids = [uuid4() for _ in range(n)]
    g = MemoryGraph()
    for i, uid in enumerate(ids):
        vec = rng.random(8).astype(np.float32).tolist()
        g.add_node(uid, community_id=None, embedding=vec)
    for i in range(n - 1):
        g.add_edge(ids[i], ids[i + 1], weight=1.0, edge_type="hebbian")
    n_chords = max(1, n // 10)
    for _ in range(n_chords):
        a, b = int(rng.integers(0, n)), int(rng.integers(0, n))
        if a != b:
            g.add_edge(ids[a], ids[b], weight=1.0, edge_type="hebbian")
    return g


def test_child_centrality_matches_in_parent_exactly():
    g = _connected_graph(n=600, seed=4242)

    in_parent = g.centrality()
    child_map = runtime_graph_cache.compute_centrality_in_child(g)

    assert set(child_map) == set(in_parent), (
        "child centrality covers a different node set than the in-parent map"
    )
    assert in_parent, "in-parent centrality unexpectedly empty"
    assert any(v > 0.0 for v in in_parent.values()), (
        "test topology produced all-zero betweenness — no real variation"
    )
    for node_uuid, ref_val in in_parent.items():
        got = child_map[node_uuid]
        assert abs(got - ref_val) <= 1e-6, (
            f"centrality mismatch for {node_uuid}: "
            f"child={got} in_parent={ref_val}"
        )


def test_detection_child_returns_communities_and_centrality_together():
    g = _connected_graph(n=500, seed=909)

    in_parent_centrality = g.centrality()

    assignment, centrality_map = runtime_graph_cache.compute_assignment_in_child(
        g, prior_mode="seeded", with_centrality=True
    )

    assert set(assignment.node_to_community) == set(g.iter_nodes())
    assert set(centrality_map) == set(in_parent_centrality)
    for node_uuid, ref_val in in_parent_centrality.items():
        assert abs(centrality_map[node_uuid] - ref_val) <= 1e-6


def test_build_runtime_graph_writes_child_centrality(store: MemoryStore):
    _seed_store(store, n=120, seed_base=700)

    graph, _assignment, _rc = retrieve.build_runtime_graph(store)

    ref = graph.centrality()
    assert set(ref) == set(graph.iter_nodes())
    for nid in graph.iter_nodes():
        payload = graph._node_payload.get(str(nid), {})
        assert "centrality" in payload, (
            f"node {nid} missing centrality after child build"
        )
        stored = float(payload.get("centrality") or 0.0)
        assert abs(stored - ref[nid]) <= 1e-6, (
            f"node {nid} payload centrality {stored} != reference {ref[nid]}"
        )


def _in_process_detect_factory():
    import iai_mcp.community as _cm

    def _in_process_detect(store, graph, *, with_centrality=False):
        assignment = _cm.detect_communities(graph, prior=None, prior_mode="seeded")
        if with_centrality:
            return assignment, None
        return assignment

    return _in_process_detect


def _install_in_parent_spy(monkeypatch: pytest.MonkeyPatch) -> dict:
    state = {"in_parent_called": False}
    real_centrality = MemoryGraph.centrality

    def _spy(self):
        state["in_parent_called"] = True
        raise AssertionError(
            "in-parent exact betweenness_centrality was called on the warm "
            "fallback path — the bounded degrade must never recompute centrality "
            "in the long-lived parent"
        )

    monkeypatch.setattr(MemoryGraph, "centrality", _spy)
    state["_real"] = real_centrality
    return state


def test_centrality_child_failure_serves_neutral_no_in_parent(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    _seed_store(store, n=80, seed_base=800)

    def _boom(graph, **kw):
        raise runtime_graph_cache.WorkerCrashedError("simulated centrality crash")

    monkeypatch.setattr(
        retrieve, "_detect_communities_isolated", _in_process_detect_factory()
    )
    monkeypatch.setattr(
        runtime_graph_cache, "compute_centrality_in_child", _boom
    )
    spy = _install_in_parent_spy(monkeypatch)

    graph, assignment, _rc = retrieve.build_runtime_graph(store)

    assert spy["in_parent_called"] is False, (
        "the warm fallback recomputed exact betweenness in-parent"
    )
    nodes = list(graph.iter_nodes())
    assert nodes, "build returned an empty graph"
    assert assignment is not None, "build returned no community assignment"
    for nid in nodes:
        payload = graph._node_payload.get(str(nid), {})
        assert "centrality" in payload, (
            "neutral degrade did not populate centrality on every node"
        )
        assert float(payload.get("centrality") or 0.0) == 0.0, (
            "neutral degrade must serve zero centrality when no cache exists"
        )

    from iai_mcp.pipeline import _pick_seeds

    candidate_indices = np.arange(len(nodes))
    rng = np.random.default_rng(13)
    shared_cos = rng.random(len(nodes)).astype(np.float32)
    centrality_arr = np.zeros(len(nodes), dtype=np.float32)
    seeds = _pick_seeds(candidate_indices, shared_cos, centrality_arr, n=3)
    assert seeds.size > 0, "neutral-centrality seed selection returned no seeds"
    assert int(seeds[0]) == int(np.argmax(shared_cos)), (
        "neutral-centrality seeds did not rank by cosine"
    )


def test_centrality_child_failure_serves_last_good_cache(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    _seed_store_connected(store, n=80, seed_base=820)

    graph0, _a0, _r0 = retrieve.build_runtime_graph(store)
    good_centrality = {
        str(nid): float(graph0._node_payload.get(str(nid), {}).get("centrality") or 0.0)
        for nid in graph0.iter_nodes()
    }
    assert any(v != 0.0 for v in good_centrality.values()), (
        "seeded corpus produced an all-zero centrality — degenerate fixture"
    )

    last_good = runtime_graph_cache.load_last_good_centrality(store)
    assert last_good, "cache did not retain a last-good centrality map"

    def _boom(graph, **kw):
        raise runtime_graph_cache.WorkerTimeoutError("simulated centrality timeout")

    real_try_load = runtime_graph_cache.try_load

    def _try_load_shed(store):
        loaded = real_try_load(store)
        if loaded is None:
            return None
        assignment, rich_club, _node_payload, max_degree, node_degrees = loaded
        return assignment, rich_club, None, max_degree, node_degrees

    monkeypatch.setattr(
        runtime_graph_cache, "try_load_cache_results", lambda store: None
    )
    monkeypatch.setattr(runtime_graph_cache, "try_load", _try_load_shed)
    monkeypatch.setattr(
        retrieve, "_detect_communities_isolated", _in_process_detect_factory()
    )
    monkeypatch.setattr(
        runtime_graph_cache, "compute_centrality_in_child", _boom
    )
    spy = _install_in_parent_spy(monkeypatch)

    graph1, _a1, _r1 = retrieve.build_runtime_graph(store)

    assert spy["in_parent_called"] is False, (
        "the warm fallback recomputed exact betweenness in-parent"
    )
    served_nonzero = False
    served_any = False
    for nid in graph1.iter_nodes():
        if nid not in last_good:
            continue
        stored = float(graph1._node_payload.get(str(nid), {}).get("centrality") or 0.0)
        assert abs(stored - last_good[nid]) <= 1e-6, (
            f"degrade did not serve the last-good cached centrality for {nid}"
        )
        served_any = True
        if last_good[nid] != 0.0:
            served_nonzero = True
    assert served_any, "no last-good centrality value was served on the degrade path"
    assert served_nonzero, (
        "degrade served only zero values — the real cached centrality was not used"
    )


def test_centrality_only_worker_skips_community_detection():
    import multiprocessing as mp
    import threading

    from iai_mcp import runtime_graph_cache_worker

    g = _connected_graph(n=200, seed=55)
    in_parent = g.centrality()

    parent_conn, child_conn = mp.Pipe(duplex=True)
    messages: list = []

    def _run():
        runtime_graph_cache_worker._community_only_worker_entry(child_conn)

    def _drain():
        while True:
            try:
                if not parent_conn.poll(1.0):
                    if not th.is_alive():
                        while parent_conn.poll(0.1):
                            messages.append(parent_conn.recv())
                        return
                    continue
                msg = parent_conn.recv()
                messages.append(msg)
                if msg[0] == "done":
                    return
            except (EOFError, OSError):
                return

    th = threading.Thread(target=_run, daemon=True)
    drain_th = threading.Thread(target=_drain, daemon=True)
    th.start()
    drain_th.start()

    parent_conn.send(("config", {"centrality_only": True}))
    node_chunk = [
        (str(uid), _emb_bytes(g.get_embedding(uid)))
        for uid in g.iter_nodes()
    ]
    parent_conn.send(("nodes", node_chunk))
    parent_conn.send(("nodes_end", None))
    edge_chunk = [
        (str(s), str(d), float(w)) for s, d, w in g.iter_edges_with_weight()
    ]
    parent_conn.send(("edges", edge_chunk))
    parent_conn.send(("edges_end", None))

    th.join(timeout=120.0)
    drain_th.join(timeout=10.0)
    parent_conn.close()

    kinds = {m[0] for m in messages}
    assert "centrality" in kinds, "centrality_only stream missing centrality"
    assert "community_table" not in kinds, "centrality_only must skip community detection"
    assert "assign" not in kinds, "centrality_only must skip the assign stream"

    child_map: dict[UUID, float] = {}
    for kind, payload in messages:
        if kind == "centrality":
            for node_bytes, value in payload:
                child_map[UUID(bytes=node_bytes)] = float(value)
    assert set(child_map) == set(in_parent)
    for node_uuid, ref_val in in_parent.items():
        assert abs(child_map[node_uuid] - ref_val) <= 1e-6


_RSS_ARM_WORKER = textwrap.dedent(
    """
    import json, resource, sys
    from datetime import datetime, timezone
    from uuid import uuid4

    import numpy as np

    from iai_mcp import retrieve, runtime_graph_cache
    import iai_mcp.community as _cm
    from iai_mcp.store import MemoryStore
    from iai_mcp.store._buffers import flush_edge_buffer, flush_record_buffer
    from iai_mcp.types import MemoryRecord

    seed_base = int(sys.argv[1])
    in_parent = sys.argv[2] == "in_parent"
    root = sys.argv[3]
    n_records = int(sys.argv[4])

    s = MemoryStore(path=root + "/store")
    import pathlib
    s.root = pathlib.Path(root) / "root"
    s.root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    for i in range(n_records):
        rng = np.random.default_rng(seed_base + i)
        vec = rng.random(s.embed_dim).astype(np.float32)
        vec = (vec / np.linalg.norm(vec)).tolist()
        s.insert(MemoryRecord(
            id=uuid4(), tier="episodic",
            literal_surface=f"surface number {seed_base + i} carrying real text",
            aaak_index="", embedding=vec, community_id=None, centrality=0.0,
            detail_level=2, pinned=False, stability=0.0, difficulty=0.0,
            last_reviewed=None, never_decay=False, never_merge=False,
            provenance=[], created_at=now, updated_at=now,
            tags=[f"tag{(seed_base + i) % 3}"], language="en",
        ))
    flush_record_buffer(s)
    flush_edge_buffer(s)

    if in_parent:
        def _local_detect(store, graph, *, with_centrality=False):
            assignment = _cm.detect_communities(graph, prior=None, prior_mode="seeded")
            if with_centrality:
                return assignment, None
            return assignment
        retrieve._detect_communities_isolated = _local_detect
        runtime_graph_cache.compute_centrality_in_child = (
            lambda graph, **kw: graph.centrality()
        )

    retrieve.build_runtime_graph(s)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"peak_rss_raw": peak}))
    """
)


def _ru_maxrss_mb(raw: int) -> float:
    if platform.system() == "Darwin":
        return raw / (1024 * 1024)
    return raw / 1024


def _run_rss_arm(seed_base: int, in_parent: bool, root: Path, n_records: int) -> float:
    env = os.environ.copy()
    env["LILLI_STORAGE_DRIVER"] = "lilli"
    env["IAI_MCP_CRYPTO_PASSPHRASE"] = "test-passphrase-not-secret"
    proc = subprocess.run(
        [
            sys.executable, "-c", _RSS_ARM_WORKER,
            str(seed_base),
            "in_parent" if in_parent else "isolated",
            str(root),
            str(n_records),
        ],
        capture_output=True, text=True, env=env, timeout=600,
    )
    assert proc.returncode == 0, (
        f"RSS arm subprocess failed (rc={proc.returncode}):\n{proc.stderr}"
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    return _ru_maxrss_mb(int(payload["peak_rss_raw"]))


@pytest.mark.skipif(
    platform.system() != "Darwin",
    reason="settled-RSS isolation proof calibrated on this host's allocator",
)
def test_parent_rss_lower_with_centrality_child(store: MemoryStore):
    n_records = 3000

    in_parent_peak = _run_rss_arm(
        seed_base=20_000, in_parent=True, root=store.root / "in_parent", n_records=n_records
    )
    isolated_peak = _run_rss_arm(
        seed_base=60_000, in_parent=False, root=store.root / "isolated", n_records=n_records
    )

    print(
        f"\n[centrality-rss] in_parent_peak={in_parent_peak:.1f}MB "
        f"isolated_peak={isolated_peak:.1f}MB"
    )
    assert isolated_peak < in_parent_peak, (
        f"centrality child isolation did not lower the parent footprint: "
        f"in_parent_peak={in_parent_peak:.1f}MB "
        f"isolated_peak={isolated_peak:.1f}MB"
    )


def test_centrality_child_never_opens_store_or_holds_lock(
    monkeypatch: pytest.MonkeyPatch,
):
    from iai_mcp.hippo._db import HippoDB
    from iai_mcp.store import MemoryStore as _MemoryStore

    g = _connected_graph(n=400, seed=31337)
    in_parent = g.centrality()
    assert any(v > 0.0 for v in in_parent.values()), (
        "test topology produced all-zero betweenness — parity check is vacuous"
    )

    fired = {"store_init": False, "exclusive_lock": False}

    real_store_init = _MemoryStore.__init__
    real_lock = HippoDB._acquire_exclusive_lock

    def _spy_store_init(self, *args, **kwargs):
        fired["store_init"] = True
        return real_store_init(self, *args, **kwargs)

    def _spy_exclusive_lock(self, *args, **kwargs):
        fired["exclusive_lock"] = True
        return real_lock(self, *args, **kwargs)

    monkeypatch.setattr(_MemoryStore, "__init__", _spy_store_init)
    monkeypatch.setattr(HippoDB, "_acquire_exclusive_lock", _spy_exclusive_lock)

    centrality_map = runtime_graph_cache.compute_centrality_in_child(g)
    assignment, det_centrality = runtime_graph_cache.compute_assignment_in_child(
        g, prior_mode="seeded", with_centrality=True
    )

    assert not fired["store_init"], (
        "the centrality child path constructed a MemoryStore in-parent — the AES "
        "fence is breached; only Pipe-streamed graph data may drive the child."
    )
    assert not fired["exclusive_lock"], (
        "the centrality child path acquired the store exclusive lock in-parent — a "
        "second store open on the same dir would trip HippoLockHeldError and zero "
        "centrality on a real corpus."
    )

    assert set(centrality_map) == set(in_parent)
    for node_uuid, ref_val in in_parent.items():
        assert abs(centrality_map[node_uuid] - ref_val) <= 1e-6
        assert abs(det_centrality[node_uuid] - ref_val) <= 1e-6


def test_centrality_only_worker_accepts_topology_only_nodes_stream():
    import multiprocessing as mp
    import threading

    from iai_mcp import runtime_graph_cache_worker

    g = _connected_graph(n=150, seed=7171)
    in_parent = g.centrality()
    assert any(v > 0.0 for v in in_parent.values()), (
        "test topology produced all-zero betweenness — parity check is vacuous"
    )

    parent_conn, child_conn = mp.Pipe(duplex=True)
    messages: list = []

    def _run():
        runtime_graph_cache_worker._community_only_worker_entry(child_conn)

    def _drain():
        while True:
            try:
                if not parent_conn.poll(1.0):
                    if not th.is_alive():
                        while parent_conn.poll(0.1):
                            messages.append(parent_conn.recv())
                        return
                    continue
                msg = parent_conn.recv()
                messages.append(msg)
                if msg[0] in ("done", "error"):
                    return
            except (EOFError, OSError):
                return

    th = threading.Thread(target=_run, daemon=True)
    drain_th = threading.Thread(target=_drain, daemon=True)
    th.start()
    drain_th.start()

    parent_conn.send(("config", {"centrality_only": True}))

    node_ids = [str(uid) for uid in sorted(g.iter_nodes(), key=lambda u: u.bytes)]
    parent_conn.send(("nodes_topology", node_ids))
    parent_conn.send(("nodes_end", None))

    edge_chunk = [
        (str(s), str(d), float(w)) for s, d, w in g.iter_edges_with_weight()
    ]
    parent_conn.send(("edges", edge_chunk))
    parent_conn.send(("edges_end", None))

    th.join(timeout=60.0)
    drain_th.join(timeout=10.0)
    parent_conn.close()

    kinds = {m[0] for m in messages}
    assert "centrality" in kinds, (
        f"topology-only stream did not produce centrality; got kinds={kinds!r}"
    )
    assert "community_table" not in kinds, (
        "centrality_only must skip community detection"
    )

    child_map: dict[UUID, float] = {}
    for kind, payload in messages:
        if kind == "centrality":
            for node_bytes, value in payload:
                child_map[UUID(bytes=node_bytes)] = float(value)

    assert set(child_map) == set(in_parent), (
        "topology-only centrality covers a different node set than the in-parent map"
    )
    for node_uuid, ref_val in in_parent.items():
        got = child_map[node_uuid]
        assert abs(got - ref_val) <= 1e-6, (
            f"centrality mismatch for {node_uuid}: "
            f"topology-only child={got} in_parent={ref_val}"
        )


def test_compute_centrality_in_child_propagates_child_error_reason():
    import multiprocessing as mp
    import threading

    from iai_mcp import runtime_graph_cache, runtime_graph_cache_worker

    g = _connected_graph(n=50, seed=8888)

    parent_conn, child_conn = mp.Pipe(duplex=True)

    def _crasher(conn):
        try:
            import sys
            from iai_mcp import runtime_graph_cache_worker as _w

            _ = conn.recv()
            conn.send(("error", {
                "reason": "deliberate-test-crash",
                "detail": "the worker was instructed to fail for this test",
                "traceback": "no traceback — synthetic crash",
            }))
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    ctx = mp.get_context("spawn")
    parent_conn2, child_conn2 = ctx.Pipe(duplex=True)

    from iai_mcp.runtime_graph_cache import WorkerCrashedError, _drain_community_only_result
    import time

    receiver, sender = mp.Pipe(duplex=False)

    def _send_error():
        sender.send(("error", {
            "reason": "deliberate-test-crash",
            "detail": "synthetic crash for WorkerCrashedError propagation test",
            "traceback": "no real traceback",
        }))
        sender.close()

    t = threading.Thread(target=_send_error, daemon=True)
    t.start()
    t.join(timeout=5.0)

    try:
        _drain_community_only_result(receiver, timeout=5.0)
        raise AssertionError(
            "expected an exception when the child reported an error, but got none"
        )
    except (RuntimeError, WorkerCrashedError) as exc:
        msg = str(exc)
        assert "deliberate-test-crash" in msg, (
            f"child-reported reason not surfaced in exception; got: {msg!r}"
        )
    finally:
        receiver.close()

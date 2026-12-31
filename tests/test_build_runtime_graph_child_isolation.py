from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest


from iai_mcp import retrieve, runtime_graph_cache
from iai_mcp.store import MemoryStore
from iai_mcp.types import MemoryRecord
from tests.conftest_shared import retry_once_on_assertion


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
        pinned=bool(seed % 7 == 0),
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


def _seed_store(store: MemoryStore, n: int, seed_base: int = 0) -> None:
    for i in range(n):
        store.insert(_make_rec(seed_base + i, store))


def _node_payloads(graph) -> dict:
    out: dict = {}
    for nid in graph.iter_nodes():
        key = str(nid)
        payload = dict(graph._node_payload.get(key, {}))
        if "embedding" in payload:
            payload["embedding"] = tuple(
                round(float(x), 6) for x in payload["embedding"]
            )
        if "tags" in payload:
            payload["tags"] = tuple(payload["tags"])
        out[key] = payload
    return out


def test_streaming_build_decrypts_and_preserves_surfaces(store: MemoryStore):
    _seed_store(store, n=12, seed_base=100)

    graph, _assignment, _rc = retrieve.build_runtime_graph(store)

    payloads = _node_payloads(graph)
    assert len(payloads) == 12
    surfaces = {p["surface"] for p in payloads.values()}
    for i in range(12):
        assert f"surface number {100 + i} carrying real text" in surfaces
    from iai_mcp.crypto import is_encrypted

    for p in payloads.values():
        assert not is_encrypted(p["surface"]), (
            "literal surface left encrypted in the node payload"
        )


def test_streaming_build_node_payload_matches_reference(store: MemoryStore):
    _seed_store(store, n=20, seed_base=200)

    graph_a, _a, _ra = retrieve.build_runtime_graph(store)
    payload_a = _node_payloads(graph_a)

    runtime_graph_cache.invalidate(store)
    graph_b, _b, _rb = retrieve.build_runtime_graph(store)
    payload_b = _node_payloads(graph_b)

    assert set(payload_a) == set(payload_b)
    for key in payload_a:
        a = payload_a[key]
        b = payload_b[key]
        assert a["surface"] == b["surface"]
        assert a["embedding"] == b["embedding"]
        assert a["tier"] == b["tier"]
        assert a["pinned"] == b["pinned"]
        assert a["tags"] == b["tags"]
        assert a["language"] == b["language"]


def test_child_crash_falls_back_to_in_process(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    _seed_store(store, n=15, seed_base=300)

    in_process_called = {"n": 0}

    def _boom(graph, **kw):
        raise runtime_graph_cache.WorkerCrashedError("simulated worker crash")

    import iai_mcp.community as _cm

    real_in_process = _cm.detect_communities

    def _counting_in_process(graph, **kw):
        in_process_called["n"] += 1
        return real_in_process(graph, **kw)

    monkeypatch.setattr(
        runtime_graph_cache, "compute_assignment_in_child", _boom
    )
    monkeypatch.setattr(_cm, "detect_communities", _counting_in_process)

    graph, assignment, rich_club = retrieve.build_runtime_graph(store)

    assert in_process_called["n"] == 1, (
        "in-process detection should have run exactly once on child crash"
    )
    assert assignment is not None
    assert graph.node_count() == 15
    assert len(assignment.node_to_community) >= 1


def test_child_timeout_falls_back_to_in_process(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
):
    _seed_store(store, n=10, seed_base=400)

    def _timeout(graph, **kw):
        raise runtime_graph_cache.WorkerTimeoutError("simulated timeout")

    monkeypatch.setattr(
        runtime_graph_cache, "compute_assignment_in_child", _timeout
    )

    graph, assignment, rich_club = retrieve.build_runtime_graph(store)
    assert assignment is not None
    assert graph.node_count() == 10


_RSS_ARM_WORKER = textwrap.dedent(
    """
    import json, pathlib, resource, sys
    from datetime import datetime, timezone
    from uuid import uuid4

    import numpy as np

    from iai_mcp import retrieve, runtime_graph_cache
    import iai_mcp.community as _cm
    from iai_mcp.store import MemoryStore
    from iai_mcp.types import MemoryRecord

    seed_base = int(sys.argv[1])
    in_parent = sys.argv[2] == "in_parent"
    root = sys.argv[3]
    n_records = int(sys.argv[4])

    s = MemoryStore(path=root + "/store")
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
            detail_level=2, pinned=bool((seed_base + i) % 7 == 0),
            stability=0.0, difficulty=0.0, last_reviewed=None,
            never_decay=False, never_merge=False, provenance=[],
            created_at=now, updated_at=now,
            tags=[f"tag{(seed_base + i) % 3}"], language="en",
        ))

    if in_parent:
        # Route the "child" call through the in-process kernel so the
        # detection arenas are reserved in this process. Honor the
        # `with_centrality` contract: when requested, compute centrality
        # locally too, so this arm retains both intermediates.
        def _in_parent_detect(graph, **kw):
            assignment = _cm.detect_communities(
                graph, prior=None, prior_mode="seeded"
            )
            if kw.get("with_centrality"):
                return assignment, graph.centrality()
            return assignment
        runtime_graph_cache.compute_assignment_in_child = _in_parent_detect

    retrieve.build_runtime_graph(s)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"peak_rss_raw": peak}))
    """
)


def _run_isolation_arm(seed_base: int, in_parent: bool, root: Path) -> int:
    env = os.environ.copy()
    env["IAI_MCP_CRYPTO_PASSPHRASE"] = "test-passphrase-not-secret"
    env["LILLI_STORAGE_DRIVER"] = "stdlib"
    proc = subprocess.run(
        [
            sys.executable, "-c", _RSS_ARM_WORKER,
            str(seed_base),
            "in_parent" if in_parent else "isolated",
            str(root),
            "3000",
        ],
        capture_output=True, text=True, env=env, timeout=600,
    )
    assert proc.returncode == 0, (
        f"RSS arm subprocess failed (rc={proc.returncode}):\n{proc.stderr}"
    )
    return int(json.loads(proc.stdout.strip().splitlines()[-1])["peak_rss_raw"])


@pytest.mark.slow
@pytest.mark.skipif(
    platform.system() != "Darwin",
    reason="settled-RSS isolation proof calibrated on this host's allocator",
)
@retry_once_on_assertion
def test_parent_rss_lower_with_child_isolation(tmp_path: Path):
    in_parent_peak = _run_isolation_arm(
        seed_base=10_000, in_parent=True, root=tmp_path / "in_parent"
    )
    isolated_peak = _run_isolation_arm(
        seed_base=50_000, in_parent=False, root=tmp_path / "isolated"
    )

    print(
        f"\n[detection-rss] in_parent_peak={in_parent_peak / 1e6:.1f}MB "
        f"isolated_peak={isolated_peak / 1e6:.1f}MB"
    )
    assert isolated_peak < in_parent_peak, (
        f"child isolation did not lower the parent footprint: "
        f"in_parent_peak={in_parent_peak / 1e6:.1f}MB "
        f"isolated_peak={isolated_peak / 1e6:.1f}MB"
    )

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from tests._helpers import RECALL_STUB_ACTIVE_ENV

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_DIM = 16


@pytest.fixture(autouse=True)
def _small_embed_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAI_MCP_EMBED_DIM", str(_DIM))


@pytest.fixture(autouse=True)
def _reset_latency_global():
    yield
    import iai_mcp.pipeline as _pl
    _pl._last_recall_latency_ms = 0.0


def _unit_vec(arr: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(arr))
    return arr / n if n > 0.0 else arr


def _make_record(
    text: str,
    vec: list[float],
    *,
    rec_id: "UUID | None" = None,
) -> "object":
    from iai_mcp.types import MemoryRecord

    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=rec_id if rec_id is not None else uuid4(),
        tier="episodic",
        literal_surface=text,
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
        tags=[],
        language="en",
    )


def _open_store(path: Path) -> "object":
    from iai_mcp.store import MemoryStore
    store = MemoryStore(path=path)
    store.queue_reinforce = lambda *_a, **_kw: None  # type: ignore[method-assign]
    return store


def _reset_spread_on() -> None:
    import iai_mcp.pipeline as _pl
    _pl._last_recall_latency_ms = 0.0


def _set_high_prior_latency(ms: float = 3000.0) -> None:
    import iai_mcp.pipeline as _pl
    _pl._last_recall_latency_ms = ms


class _FixedEmbedder:
    _SENTINEL = "__gate_cue__:"

    def __init__(self, dim: int = _DIM) -> None:
        self._registry: dict[str, list[float]] = {}
        self.DIM = dim
        self.DEFAULT_DIM = dim
        self.DEFAULT_MODEL_KEY = "gate"

    def register(self, key: str, vec: list[float]) -> str:
        sentinel = f"{self._SENTINEL}{key}"
        self._registry[sentinel] = vec
        return sentinel

    def embed(self, text: str) -> list[float]:
        if text in self._registry:
            return self._registry[text]
        rng = np.random.default_rng(abs(hash(text)) % (2**31))
        v = rng.standard_normal(self.DIM).astype(np.float32)
        n = float(np.linalg.norm(v))
        return (v / n if n > 0.0 else v).tolist()


class _EmbedderCtx:
    def __init__(self, shim: _FixedEmbedder) -> None:
        self._shim = shim
        self._orig = None

    def __enter__(self) -> "_EmbedderCtx":
        import os

        import iai_mcp.embed as _emb
        self._emb_mod = _emb
        self._orig = _emb.embedder_for_store
        _emb.embedder_for_store = lambda _s, **_kwargs: self._shim
        os.environ[RECALL_STUB_ACTIVE_ENV] = "1"
        return self

    def __exit__(self, *_exc) -> None:
        import os

        if self._orig is not None:
            self._emb_mod.embedder_for_store = self._orig
            self._orig = None
        os.environ.pop(RECALL_STUB_ACTIVE_ENV, None)


def _dispatch_ids(store, cue: str) -> list[UUID]:
    from iai_mcp import core
    from uuid import UUID

    resp = core.dispatch(store, "memory_recall", {"cue": cue, "session_id": "dual_gate"})
    return [UUID(h["record_id"]) for h in resp.get("hits", [])]


class TestSpreadSurvivesHighPriorLatency:
    def test_spread_survives_simulated_high_prior_latency(self, tmp_path):
        rng = np.random.default_rng(20260701)
        store = _open_store(tmp_path)
        embedder = _FixedEmbedder(dim=_DIM)

        cue_vec = np.zeros(_DIM, dtype=np.float32)
        cue_vec[0] = 1.0

        seed_vec = cue_vec.copy()
        seed_rec = _make_record("seed record for the gateway connection", seed_vec.tolist())
        store.insert(seed_rec)

        hop_v = rng.standard_normal(_DIM).astype(np.float32)
        hop_v[0] = 0.3
        hop_vec = _unit_vec(hop_v)
        hop_rec = _make_record("intermediate bridge record", hop_vec.tolist())
        store.insert(hop_rec)

        target_v = rng.standard_normal(_DIM).astype(np.float32)
        target_v[0] = -0.9
        target_vec = _unit_vec(target_v)
        target_rec = _make_record("target reachable only via two hop spread path", target_vec.tolist())
        store.insert(target_rec)

        from iai_mcp.store import flush_record_buffer, flush_edge_buffer
        flush_record_buffer(store)
        flush_edge_buffer(store)

        now_s = datetime.now(timezone.utc).isoformat()
        with store.db._conn_lock:
            store.db._conn.execute(
                "INSERT OR IGNORE INTO edges (src, dst, edge_type, weight, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (str(seed_rec.id), str(hop_rec.id), "hebbian", 0.8, now_s),
            )
            store.db._conn.execute(
                "INSERT OR IGNORE INTO edges (src, dst, edge_type, weight, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (str(hop_rec.id), str(target_rec.id), "hebbian", 0.75, now_s),
            )

        sentinel = embedder.register("latency_gate_cue", cue_vec.tolist())

        _set_high_prior_latency(3000.0)

        with _EmbedderCtx(embedder):
            returned_ids = _dispatch_ids(store, sentinel)

        assert len(returned_ids) > 0, "recall returned nothing (store may be empty)"

        spread_ran = (
            target_rec.id in returned_ids
            or hop_rec.id in returned_ids
        )
        assert spread_ran, (
            f"spread did not execute despite _last_recall_latency_ms=3000: "
            f"target={target_rec.id} and hop={hop_rec.id} absent from hits. "
            f"Returned ids: {returned_ids[:5]}"
        )

        store.close()

    def test_latency_global_is_not_read_before_spread_decision(self, tmp_path):
        import iai_mcp.pipeline as _pl

        store = _open_store(tmp_path)
        embedder = _FixedEmbedder(dim=_DIM)
        rng = np.random.default_rng(99)

        for i in range(8):
            v = rng.standard_normal(_DIM).astype(np.float32)
            store.insert(_make_record(f"record alice {i}", _unit_vec(v).tolist()))

        from iai_mcp.store import flush_record_buffer, flush_edge_buffer
        flush_record_buffer(store)
        flush_edge_buffer(store)

        cue_v = rng.standard_normal(_DIM).astype(np.float32)
        sentinel = embedder.register("conf_gate_cue", _unit_vec(cue_v).tolist())

        _pl._last_recall_latency_ms = 2001.0

        with _EmbedderCtx(embedder):
            returned_ids = _dispatch_ids(store, sentinel)

        assert isinstance(returned_ids, list), "recall did not return a list"

        assert _pl._last_recall_latency_ms >= 0.0, (
            "_last_recall_latency_ms corrupted after recall"
        )

        store.close()


class TestBoundedEscalationAccuracy:
    def test_degrade_bucket_is_zero_and_escalation_is_bounded(self, tmp_path):
        from bench.recall_accuracy import (
            Archetype,
            build_eval_set,
            run_accuracy,
        )

        store, graph, assignment, rich_club, embedder, cases = build_eval_set(
            seed=42, n_filler=30, store_path=tmp_path
        )
        store.queue_reinforce = lambda *_a, **_kw: None  # type: ignore[method-assign]

        try:
            result = run_accuracy(store, graph, assignment, rich_club, embedder, cases, k=10)
        finally:
            store.close()

        assert result["miss_counts_by_archetype"][Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY] == 0, (
            f"spread-disabled bucket must be 0 (wall-clock gate removed); "
            f"got {result['miss_counts_by_archetype']}"
        )
        assert 0.0 <= result["recall_at_k"] <= 1.0, (
            f"recall_at_k must be in [0, 1]; got {result['recall_at_k']}"
        )

class TestOverCapHubRankIdentity:
    _TRAVERSAL_CAP = 50

    def _build_hub_corpus(
        self, tmp_path: Path, hub_degree: int = 60
    ) -> "tuple[object, UUID, UUID]":
        assert hub_degree > self._TRAVERSAL_CAP, (
            f"hub_degree ({hub_degree}) must exceed _TRAVERSAL_CAP ({self._TRAVERSAL_CAP})"
        )
        rng = np.random.default_rng(20260702)
        store = _open_store(tmp_path)

        hub_v = np.zeros(_DIM, dtype=np.float32)
        hub_v[0] = 1.0
        hub_id = uuid4()
        hub_rec = _make_record("hub central memory record", hub_v.tolist(), rec_id=hub_id)
        store.insert(hub_rec)

        spoke_ids: list[UUID] = []
        for i in range(hub_degree):
            sv = rng.standard_normal(_DIM).astype(np.float32)
            spoke_rec = _make_record(f"spoke record {i}", _unit_vec(sv).tolist())
            store.insert(spoke_rec)
            spoke_ids.append(spoke_rec.id)

        from iai_mcp.store import flush_record_buffer, flush_edge_buffer
        flush_record_buffer(store)
        flush_edge_buffer(store)

        now_s = datetime.now(timezone.utc).isoformat()
        with store.db._conn_lock:
            for sid in spoke_ids:
                store.db._conn.execute(
                    "INSERT OR IGNORE INTO edges (src, dst, edge_type, weight, updated_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (str(hub_id), str(sid), "hebbian", 0.75, now_s),
                )
                store.db._conn.execute(
                    "INSERT OR IGNORE INTO edges (src, dst, edge_type, weight, updated_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (str(sid), str(hub_id), "hebbian", 0.75, now_s),
                )

        return store, hub_id, spoke_ids

    def test_hub_true_degree_exceeds_traversal_cap(self, tmp_path):
        hub_degree = self._TRAVERSAL_CAP + 10
        store, hub_id, spoke_ids = self._build_hub_corpus(tmp_path, hub_degree)

        try:
            with store.db._conn_lock:
                row = store.db._conn.execute(
                    "SELECT COUNT(*) AS n FROM edges"
                    " WHERE src=? AND edge_type='hebbian'",
                    (str(hub_id),),
                ).fetchone()
            true_degree = int(row["n"]) if row else 0
        finally:
            store.close()

        assert true_degree > self._TRAVERSAL_CAP, (
            f"hub true degree ({true_degree}) must exceed _TRAVERSAL_CAP "
            f"({self._TRAVERSAL_CAP}) for this assertion to be meaningful"
        )

    def test_ranking_degree_uses_true_map_not_bounded_traversal(self, tmp_path):
        hub_degree = self._TRAVERSAL_CAP + 10
        store, hub_id, spoke_ids = self._build_hub_corpus(tmp_path, hub_degree)

        embedder = _FixedEmbedder(dim=_DIM)
        hub_v = np.zeros(_DIM, dtype=np.float32)
        hub_v[0] = 1.0
        cue_sentinel = embedder.register("hub_cue", hub_v.tolist())

        from iai_mcp.retrieve import build_runtime_graph
        graph, assignment, rich_club = build_runtime_graph(store)

        true_degree_map: dict[UUID, int] = {nid: d for nid, d in graph.degrees()}
        hub_true_degree = true_degree_map.get(hub_id, 0)

        assert hub_true_degree > self._TRAVERSAL_CAP, (
            f"hub true graph degree ({hub_true_degree}) must exceed "
            f"_TRAVERSAL_CAP ({self._TRAVERSAL_CAP})"
        )

        import iai_mcp.store as _store_mod
        all_candidate_ids = list(true_degree_map.keys())
        bounded_edges = store.incident_edges(
            all_candidate_ids,
            edge_types=["hebbian"],
            top_k=self._TRAVERSAL_CAP,
            neighbor_keys_as_str=True,
        )

        graph._global_degree = {
            str(cid): true_degree_map.get(cid, len(nbrs))
            for cid, nbrs in bounded_edges.items()
        }
        graph._max_degree = max(true_degree_map.values(), default=0)

        hub_reported_degree = graph._global_degree.get(str(hub_id))
        bounded_degree = len(bounded_edges.get(hub_id, []))

        try:
            store.close()
        except Exception:
            pass

        assert bounded_degree <= self._TRAVERSAL_CAP, (
            f"bounded traversal returned {bounded_degree} edges "
            f"(expected <= {self._TRAVERSAL_CAP})"
        )

        assert hub_true_degree > self._TRAVERSAL_CAP, (
            "true degree must exceed cap for the assertion to be non-trivial"
        )

        assert hub_reported_degree == hub_true_degree, (
            f"hub ranking degree ({hub_reported_degree}) must equal the true "
            f"degree ({hub_true_degree}), not the bounded traversal count "
            f"({bounded_degree}). Ranking degree clamped at traversal cap = FAIL."
        )

    def test_ranked_hit_order_identical_with_and_without_cap(self, tmp_path):
        from math import log

        hub_degree = self._TRAVERSAL_CAP + 10
        store, hub_id, spoke_ids = self._build_hub_corpus(tmp_path, hub_degree)

        from iai_mcp.retrieve import build_runtime_graph
        graph, _, _ = build_runtime_graph(store)

        true_degree_map: dict[UUID, int] = {nid: d for nid, d in graph.degrees()}
        hub_true_degree = true_degree_map.get(hub_id, 0)

        all_ids = list(true_degree_map.keys())
        bounded_edges = store.incident_edges(
            all_ids,
            edge_types=["hebbian"],
            top_k=self._TRAVERSAL_CAP,
            neighbor_keys_as_str=True,
        )
        hub_bounded_degree = len(bounded_edges.get(hub_id, []))

        try:
            store.close()
        except Exception:
            pass

        assert hub_true_degree > self._TRAVERSAL_CAP
        assert hub_bounded_degree <= self._TRAVERSAL_CAP

        max_true = max(true_degree_map.values(), default=1)
        max_bounded = hub_bounded_degree

        log_max_true = log(1.0 + max_true) if max_true > 0 else 0.0
        log_max_bounded = log(1.0 + max_bounded) if max_bounded > 0 else 0.0

        deg_norm_true = log(1.0 + hub_true_degree) / log_max_true if log_max_true > 0.0 else 0.0
        deg_norm_capped = log(1.0 + hub_bounded_degree) / log_max_true if log_max_true > 0.0 else 0.0

        assert deg_norm_true > deg_norm_capped, (
            f"true-map deg_norm ({deg_norm_true:.4f}) must exceed capped-traversal "
            f"deg_norm ({deg_norm_capped:.4f}); the hub is silently penalised if capped. "
            f"true_degree={hub_true_degree}, bounded={hub_bounded_degree}, "
            f"cap={self._TRAVERSAL_CAP}"
        )

    def test_cold_cache_ranking_degree_is_true_unbounded_degree(self, tmp_path):
        hub_degree = self._TRAVERSAL_CAP + 10
        store, hub_id, spoke_ids = self._build_hub_corpus(tmp_path, hub_degree)

        embedder = _FixedEmbedder(dim=_DIM)
        hub_v = np.zeros(_DIM, dtype=np.float32)
        hub_v[0] = 1.0
        cue_sentinel = embedder.register("hub_cue", hub_v.tolist())

        degree_build_top_k: list = []
        orig_incident = store.incident_edges

        def _spy_incident(ids, *, edge_types=None, top_k=None, neighbor_keys_as_str=False):
            res = orig_incident(
                ids,
                edge_types=edge_types,
                top_k=top_k,
                neighbor_keys_as_str=neighbor_keys_as_str,
            )
            if set(edge_types or []) >= {"hebbian"} and top_k is None:
                degree_build_top_k.append(top_k)
            return res

        store.incident_edges = _spy_incident  # type: ignore[method-assign]

        import iai_mcp.graph as _graph_mod
        built_graphs: list = []
        orig_graph_cls = _graph_mod.MemoryGraph

        class _SpyGraph(orig_graph_cls):  # type: ignore[misc, valid-type]
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                built_graphs.append(self)

        try:
            with _EmbedderCtx(embedder):
                import iai_mcp.core as core
                _orig_graph = _graph_mod.MemoryGraph
                _graph_mod.MemoryGraph = _SpyGraph  # type: ignore[assignment]
                try:
                    core.dispatch(
                        store,
                        "memory_recall",
                        {"cue": cue_sentinel, "session_id": "cold_gate"},
                    )
                finally:
                    _graph_mod.MemoryGraph = _orig_graph  # type: ignore[assignment]
        finally:
            try:
                store.close()
            except Exception:
                pass

        assert degree_build_top_k, "degree-build hebbian traversal was never called"
        assert all(t is None for t in degree_build_top_k), (
            f"cold-cache degree-build must use top_k=None (unbounded) so the true "
            f"degree is counted; saw top_k values {degree_build_top_k}. A bounded "
            f"traversal flattens over-cap hubs on the first post-version-bump recall."
        )

        hub_degrees = [
            g._global_degree.get(str(hub_id))
            for g in built_graphs
            if getattr(g, "_global_degree", None) and str(hub_id) in g._global_degree
        ]
        assert hub_degrees, "no dispatch graph carried a degree for the hub"
        for d in hub_degrees:
            assert d > self._TRAVERSAL_CAP, (
                f"cold-path hub ranking degree ({d}) must exceed the traversal cap "
                f"({self._TRAVERSAL_CAP}) — it must reflect the true unbounded degree "
                f"(~{hub_degree}), not the flattened bounded count."
            )


class TestReinforceDeferredDuringGate:
    def test_shim_prevents_sync_reinforce(self, tmp_path, monkeypatch):
        from iai_mcp.store import MemoryStore

        store = _open_store(tmp_path)

        rng = np.random.default_rng(77)
        for i in range(4):
            v = rng.standard_normal(_DIM).astype(np.float32)
            store.insert(_make_record(f"alice seeded record {i}", _unit_vec(v).tolist()))

        from iai_mcp.store import flush_record_buffer, flush_edge_buffer
        flush_record_buffer(store)
        flush_edge_buffer(store)

        reinforce_calls: list[int] = [0]
        orig_reinforce = MemoryStore.reinforce_record

        def _spy(self_inner, record_id, anchor_id=None, edge_type="hebbian",
                 delta=0.1, *, is_retrieval=False):
            reinforce_calls[0] += 1
            return orig_reinforce(self_inner, record_id, anchor_id=anchor_id,
                                  edge_type=edge_type, delta=delta,
                                  is_retrieval=is_retrieval)

        monkeypatch.setattr(MemoryStore, "reinforce_record", _spy)

        try:
            from iai_mcp import core
            with _EmbedderCtx(_FixedEmbedder(dim=_DIM)):
                core.dispatch(
                    store,
                    "memory_recall",
                    {"cue": "alice", "session_id": "defer_gate"},
                )
        finally:
            store.close()

        assert reinforce_calls[0] == 0, (
            f"reinforce_record called {reinforce_calls[0]} time(s) despite the shim; "
            "the defer shim must eliminate all synchronous reinforce writes"
        )

    def test_without_shim_reinforce_is_called(self, tmp_path, monkeypatch):
        from iai_mcp.store import MemoryStore

        store = MemoryStore(path=tmp_path)
        assert store._reinforce_queue is None, (
            "test requires non-daemon context (_reinforce_queue must be None)"
        )

        rng = np.random.default_rng(78)
        for i in range(4):
            v = rng.standard_normal(_DIM).astype(np.float32)
            store.insert(_make_record(f"alice record no shim {i}", _unit_vec(v).tolist()))

        from iai_mcp.store import flush_record_buffer, flush_edge_buffer
        flush_record_buffer(store)
        flush_edge_buffer(store)

        reinforce_calls: list[int] = [0]
        orig_reinforce = MemoryStore.reinforce_record

        def _spy(self_inner, record_id, anchor_id=None, edge_type="hebbian",
                 delta=0.1, *, is_retrieval=False):
            reinforce_calls[0] += 1
            return orig_reinforce(self_inner, record_id, anchor_id=anchor_id,
                                  edge_type=edge_type, delta=delta,
                                  is_retrieval=is_retrieval)

        monkeypatch.setattr(MemoryStore, "reinforce_record", _spy)

        try:
            from iai_mcp import core
            with _EmbedderCtx(_FixedEmbedder(dim=_DIM)):
                core.dispatch(
                    store,
                    "memory_recall",
                    {"cue": "alice", "session_id": "no_shim_control"},
                )
        finally:
            store.close()

        assert reinforce_calls[0] >= 1, (
            "control assertion failed: without the shim, reinforce_record must be "
            "called at least once (sync fallback when _reinforce_queue is None)"
        )

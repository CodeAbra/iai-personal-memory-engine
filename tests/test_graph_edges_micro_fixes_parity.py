from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import pytest

from iai_mcp.store import MemoryStore, flush_record_buffer
from iai_mcp.types import MemoryRecord
from tests._helpers import stub_embedder_for_store

_DIM = 16
_FIXED_CREATED_AT = datetime(2026, 1, 1, tzinfo=timezone.utc)
_HEBB_TRAVERSAL_CAP = 50


@pytest.fixture(autouse=True)
def _small_embed_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAI_MCP_EMBED_DIM", str(_DIM))


@pytest.fixture(autouse=True)
def _crypto_passphrase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test-passphrase-not-secret")


@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch: pytest.MonkeyPatch):
    import keyring as _keyring

    fake: dict = {}
    monkeypatch.setattr(_keyring, "get_password", lambda s, u: fake.get((s, u)))
    monkeypatch.setattr(_keyring, "set_password", lambda s, u, p: fake.__setitem__((s, u), p))
    monkeypatch.setattr(_keyring, "delete_password", lambda s, u: fake.pop((s, u), None))
    yield fake


def _select_driver(driver: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if driver == "lilli":
        try:
            import iai_mcp_native  # noqa: F401
        except ImportError:
            pytest.skip("iai_mcp_native not built — lilli driver unavailable in this env")
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    else:
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")


def _assert_driver_matches(store: MemoryStore, driver: str) -> None:
    has_lilli_binding = hasattr(store.db._conn, "col_index_ready")
    if driver == "lilli":
        assert has_lilli_binding, (
            "driver='lilli' requested but store.db._conn has no "
            "col_index_ready binding — the lilli engine was not selected"
        )
    else:
        assert not has_lilli_binding, (
            "driver='stdlib' requested but store.db._conn exposes "
            "col_index_ready — the lilli engine was selected instead"
        )


@pytest.fixture
def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _make(driver: str, suffix: str = "") -> MemoryStore:
        _select_driver(driver, monkeypatch)
        store = MemoryStore(path=tmp_path / f"store-{driver}{suffix}")
        _assert_driver_matches(store, driver)
        return store
    return _make


class _StubEmbedder:
    def __init__(self, vec: list[float]) -> None:
        self._vec = vec

    def embed(self, _text: str) -> list[float]:
        return list(self._vec)


def _seeded_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.random(_DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _unit_vector_with_cosine(cue_vec: list[float], target_cos: float, seed: int) -> list[float]:
    cue = np.asarray(cue_vec, dtype=np.float32)
    cue = cue / float(np.linalg.norm(cue))
    rng = np.random.default_rng(seed)
    probe = rng.standard_normal(_DIM).astype(np.float32)
    probe = probe - float(np.dot(cue, probe)) * cue
    probe_norm = float(np.linalg.norm(probe))
    if probe_norm > 0:
        probe = probe / probe_norm
    alpha = float(target_cos)
    beta = float(max(0.0, 1.0 - alpha * alpha)) ** 0.5
    v = alpha * cue + beta * probe
    n = float(np.linalg.norm(v))
    if n > 0:
        v = v / n
    return v.astype(np.float32).tolist()


def _stub_embedder_for_store(monkeypatch: pytest.MonkeyPatch, vec: list[float]) -> None:
    stub_embedder_for_store(monkeypatch, _StubEmbedder(vec))


def _make_rec(
    rid: UUID, seed: int, surface: str, *,
    embedding: list[float] | None = None,
    created_at: datetime | None = None,
) -> MemoryRecord:
    ts = created_at or _FIXED_CREATED_AT
    return MemoryRecord(
        id=rid,
        tier="episodic",
        literal_surface=surface,
        aaak_index="",
        embedding=embedding if embedding is not None else _seeded_vec(seed),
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
        created_at=ts,
        updated_at=ts,
        tags=["capture"],
        language="en",
    )


def _incident_edges_warm_reference(store, ids: list, top_k: "int | None" = 5) -> dict:
    memo = getattr(store, "_warm_graph_bundle", None)
    graph = memo[0][0] if memo is not None else None
    adj = getattr(graph, "_adj", None) if graph is not None else None
    if not adj:
        return store.incident_edges(ids, top_k=top_k)
    result: dict = {}
    for rid in ids:
        nbrs = adj.get(str(rid))
        if not nbrs:
            result[rid] = []
            continue
        items = list(nbrs.items())
        rows = []
        for nbr_label, attrs in items:
            try:
                nbr = UUID(nbr_label)
            except (ValueError, AttributeError):
                continue
            rows.append((
                nbr,
                str(attrs.get("edge_type", "hebbian")),
                float(attrs.get("weight", 1.0)),
            ))
        rows.sort(key=lambda t: (-t[2], str(t[0]), t[1]))
        result[rid] = rows[:top_k] if top_k is not None else rows
    return result


def _canonical_label(n: int) -> str:
    return str(UUID(int=n))


def _fake_store_with_adj(adj: dict):
    graph_obj = SimpleNamespace(_adj=adj)
    bundle = (graph_obj, None, None)
    return SimpleNamespace(_warm_graph_bundle=(bundle, None, None, None, None))


def test_incident_edges_warm_hub_binding_cap_byte_identical():
    from iai_mcp.core import _incident_edges_warm

    hub_id = UUID(int=1)
    nbrs = {
        _canonical_label(i): {
            "edge_type": "hebbian" if i % 2 == 0 else "contradicts",
            "weight": float(i) * 0.1,
        }
        for i in range(2, 10)
    }
    store = _fake_store_with_adj({str(hub_id): nbrs})

    ref = _incident_edges_warm_reference(store, [hub_id], top_k=5)
    new = _incident_edges_warm(store, [hub_id], top_k=5)

    assert new == ref
    assert len(new[hub_id]) == 5, "cap must be binding on this fixture"


def test_incident_edges_warm_weight_ties_tiebreak_byte_identical():
    from iai_mcp.core import _incident_edges_warm

    hub_id = UUID(int=1)
    nbrs = {
        _canonical_label(i): {"edge_type": "hebbian", "weight": 1.0}
        for i in range(2, 8)
    }
    store = _fake_store_with_adj({str(hub_id): nbrs})

    ref = _incident_edges_warm_reference(store, [hub_id], top_k=None)
    new = _incident_edges_warm(store, [hub_id], top_k=None)

    assert new == ref


def test_incident_edges_warm_non_canonical_length_label_dropped_control():
    from iai_mcp.core import _incident_edges_warm

    hub_id = UUID(int=1)
    canonical_lbl = _canonical_label(2)
    malformed_lbl = "a" * 32
    nbrs = {
        canonical_lbl: {"edge_type": "hebbian", "weight": 1.0},
        malformed_lbl: {"edge_type": "hebbian", "weight": 2.0},
    }
    store = _fake_store_with_adj({str(hub_id): nbrs})

    ref = _incident_edges_warm_reference(store, [hub_id], top_k=None)
    new = _incident_edges_warm(store, [hub_id], top_k=None)

    ref_ids = {t[0] for t in ref[hub_id]}
    new_ids = {t[0] for t in new[hub_id]}
    assert UUID(malformed_lbl) in ref_ids, "reference (old) behavior must include the malformed label"
    assert UUID(malformed_lbl) not in new_ids, "new behavior must drop the malformed label"

    canonical_uuid = UUID(canonical_lbl)
    ref_canon = [t for t in ref[hub_id] if t[0] == canonical_uuid]
    new_canon = [t for t in new[hub_id] if t[0] == canonical_uuid]
    assert ref_canon == new_canon, "the canonical sibling entry must be byte-identical"


def test_incident_edges_warm_uppercase_hex_label_documented_unreachable_divergence():
    from iai_mcp.core import _incident_edges_warm

    hub_id = UUID(int=1)
    upper_lbl = "FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF"
    lower_lbl = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    nbrs = {
        upper_lbl: {"edge_type": "hebbian", "weight": 1.0},
        lower_lbl: {"edge_type": "hebbian", "weight": 1.0},
    }
    store = _fake_store_with_adj({str(hub_id): nbrs})

    ref = _incident_edges_warm_reference(store, [hub_id], top_k=None)
    new = _incident_edges_warm(store, [hub_id], top_k=None)

    lower_str = str(UUID(lower_lbl))
    upper_str = str(UUID(upper_lbl))
    ref_order = [str(t[0]) for t in ref[hub_id]]
    new_order = [str(t[0]) for t in new[hub_id]]
    assert ref_order == [lower_str, upper_str]
    assert new_order == [upper_str, lower_str]
    assert ref_order != new_order, (
        "this divergence is expected for a hypothetical uppercase label; "
        "it never occurs in production because _adj keys are always "
        "str(UUID_obj) (always lowercase canonical) by construction"
    )


def test_incident_edges_warm_top_k_none_returns_all_entries():
    from iai_mcp.core import _incident_edges_warm

    hub_id = UUID(int=1)
    nbrs = {
        _canonical_label(i): {"edge_type": "hebbian", "weight": float(i)}
        for i in range(2, 6)
    }
    store = _fake_store_with_adj({str(hub_id): nbrs})

    ref = _incident_edges_warm_reference(store, [hub_id], top_k=None)
    new = _incident_edges_warm(store, [hub_id], top_k=None)

    assert new == ref
    assert len(new[hub_id]) == 4


def _build_layer1_fixture(
    store: MemoryStore, cue_vec: list[float], *,
    hub_degree: int = 60, with_contradicts: bool = True, noise_count: int = 0,
):
    hub_id = uuid4()
    store.insert(_make_rec(hub_id, seed=0, surface="hub schema record", embedding=cue_vec))

    hebb_pairs = []
    for i in range(hub_degree):
        nid = uuid4()
        emb = _unit_vector_with_cosine(cue_vec, 0.05, seed=1000 + i) if with_contradicts else None
        store.insert(_make_rec(nid, seed=1000 + i, surface=f"hebbian filler {i}", embedding=emb))
        hebb_pairs.append((hub_id, nid))
    if hebb_pairs:
        store.boost_edges(hebb_pairs, edge_type="hebbian", delta=1.0)

    for i in range(noise_count):
        nid = uuid4()
        emb = _unit_vector_with_cosine(cue_vec, 0.05, seed=4000 + i)
        store.insert(_make_rec(nid, seed=4000 + i, surface=f"noise filler {i}", embedding=emb))

    contr_ids: list[UUID] = []
    contr_created_at: dict[UUID, datetime] = {}
    if with_contradicts:
        contr_pairs = []
        for i in range(2):
            cid = uuid4()
            ts = datetime(2020, 6, 15 + i, 12, 0, 0, tzinfo=timezone.utc)
            emb = _unit_vector_with_cosine(cue_vec, -0.9, seed=2000 + i)
            store.insert(_make_rec(
                cid, seed=2000 + i,
                surface=f"contradicts target {i} distinct surface text",
                embedding=emb, created_at=ts,
            ))
            contr_ids.append(cid)
            contr_created_at[cid] = ts
            contr_pairs.append((hub_id, cid))
        store.boost_edges(contr_pairs, edge_type="contradicts", delta=0.01)

    flush_record_buffer(store)
    return hub_id, contr_ids, contr_created_at


def _dispatch_recall(store: MemoryStore, cue_vec: list[float], session_id: str) -> dict:
    from iai_mcp import core as _core
    import iai_mcp.pipeline as _pipeline_mod

    store._build_exact_index_sync()
    _pipeline_mod._last_recall_latency_ms = 0.0
    return _core.dispatch(store, "memory_recall", {
        "cue": "layer1 micro fix probe",
        "session_id": session_id,
        "budget_tokens": 2000,
        "cue_embedding": cue_vec,
    })


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_paired_edge_fetch_split_is_single_pass(driver, _store, monkeypatch):
    store = _store(driver)
    cue_vec = _seeded_vec(1)
    hub_id, contr_ids, _ = _build_layer1_fixture(
        store, cue_vec, hub_degree=60, with_contradicts=True, noise_count=200,
    )
    _stub_embedder_for_store(monkeypatch, cue_vec)

    orig_incident_edges = store.incident_edges
    items_calls: list[int] = []

    def _spy_incident_edges(*args, **kwargs):
        result = orig_incident_edges(*args, **kwargs)
        if kwargs.get("edge_types") == ["hebbian", "contradicts"]:
            class _CountingDict(dict):
                def items(self_inner):
                    items_calls.append(1)
                    return dict.items(self_inner)
            return _CountingDict(result)
        return result

    monkeypatch.setattr(store, "incident_edges", _spy_incident_edges)

    import iai_mcp.pipeline as _pl
    captured: dict = {}
    orig_rfr = _pl.recall_for_response

    def _spy_rfr(*args, **kwargs):
        g = kwargs.get("graph")
        captured["global_degree"] = dict(getattr(g, "_global_degree", {}) or {})
        captured["tv_maps"] = kwargs.get("tv_maps")
        return orig_rfr(*args, **kwargs)

    monkeypatch.setattr(_pl, "recall_for_response", _spy_rfr)

    _dispatch_recall(store, cue_vec, "layer1-single-pass")

    assert items_calls, "the paired-edges fetch (edge_types=['hebbian','contradicts']) was never observed"
    assert len(items_calls) == 1, (
        f"expected exactly ONE .items() pass over the fetched paired edges "
        f"(single-pass bucketed split), got {len(items_calls)} passes"
    )

    assert captured.get("global_degree", {}).get(str(hub_id)) == 60, (
        f"single-pass hebbian bucket must still drive degree 60 for the hub, "
        f"got {captured.get('global_degree')}"
    )

    tv_maps = captured.get("tv_maps")
    assert tv_maps is not None, "tv_maps must reach recall_for_response"
    tv_outgoing, _tv_ts = tv_maps
    hub_outgoing = set(tv_outgoing.get(str(hub_id), []))
    assert hub_outgoing == {str(c) for c in contr_ids}, (
        f"single-pass contradicts bucket must carry exactly the known "
        f"contradicts destinations {contr_ids}; got {hub_outgoing}"
    )


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_contradicts_get_batch_uses_rank_decode_with_field_integrity(driver, _store, monkeypatch):
    monkeypatch.delenv("IAI_MCP_LAZY_DECODE_OFF", raising=False)
    store = _store(driver)
    cue_vec = _seeded_vec(2)
    _hub_id, contr_ids, contr_created_at = _build_layer1_fixture(
        store, cue_vec, hub_degree=60, with_contradicts=True, noise_count=200,
    )
    _stub_embedder_for_store(monkeypatch, cue_vec)

    orig_get_batch = store.get_batch
    calls: list[tuple[set, str, dict]] = []

    def _spy_get_batch(ids, **kwargs):
        result = orig_get_batch(ids, **kwargs)
        calls.append((set(ids), kwargs.get("decode", "full"), result))
        return result

    monkeypatch.setattr(store, "get_batch", _spy_get_batch)

    _dispatch_recall(store, cue_vec, "layer1-rank-decode")

    matching = [c for c in calls if set(contr_ids) <= c[0]]
    assert matching, (
        f"expected a get_batch call covering the contradicts-destination ids "
        f"{contr_ids}; observed calls={[(ids, dec) for ids, dec, _ in calls]}"
    )
    ids_set, decode_used, result = matching[0]
    assert decode_used == "rank", (
        f"contradicts-destination get_batch must use decode='rank', got {decode_used!r}"
    )

    for cid in contr_ids:
        assert cid in result, f"{cid} missing from rank-decode get_batch result"
        rec = result[cid]
        assert rec.id == cid
        assert rec.created_at == contr_created_at[cid], (
            f"decode='rank' must preserve created_at exactly: "
            f"expected {contr_created_at[cid]}, got {rec.created_at}"
        )


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_cold_path_degree_is_unbounded_true_count(driver, _store, monkeypatch):
    store = _store(driver)
    cue_vec = _seeded_vec(3)
    hub_id, _, _ = _build_layer1_fixture(store, cue_vec, hub_degree=60, with_contradicts=False)
    _stub_embedder_for_store(monkeypatch, cue_vec)

    import iai_mcp.pipeline as _pl
    captured: dict = {}
    orig_rfr = _pl.recall_for_response

    def _spy_rfr(*args, **kwargs):
        g = kwargs.get("graph")
        captured["global_degree"] = dict(getattr(g, "_global_degree", {}) or {})
        captured["max_degree"] = getattr(g, "_max_degree", None)
        return orig_rfr(*args, **kwargs)

    monkeypatch.setattr(_pl, "recall_for_response", _spy_rfr)

    _dispatch_recall(store, cue_vec, "layer1-cold-degree")

    assert str(hub_id) in captured.get("global_degree", {}), captured
    assert captured["global_degree"][str(hub_id)] == 60, (
        f"cold-path degree must be the TRUE unbounded hebbian count (60), "
        f"not the traversal cap ({_HEBB_TRAVERSAL_CAP}); "
        f"got {captured['global_degree'][str(hub_id)]}"
    )


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_warm_path_degree_uses_cached_true_count_despite_traversal_cap(driver, _store, monkeypatch):
    store = _store(driver)
    cue_vec = _seeded_vec(4)
    hub_id, _, _ = _build_layer1_fixture(store, cue_vec, hub_degree=60, with_contradicts=False)

    from iai_mcp import runtime_graph_cache as _rgc
    from iai_mcp.retrieve import build_runtime_graph

    graph0, assignment, rc = build_runtime_graph(store)
    max_degree = max((d for _, d in graph0.degrees()), default=0)
    node_degrees = {nid: d for nid, d in graph0.degrees()}
    assert node_degrees.get(hub_id) == 60, (
        f"fixture sanity: pre-cache graph degree for the hub must be 60, "
        f"got {node_degrees.get(hub_id)}"
    )
    _rgc.save(store, assignment, rc, max_degree=max_degree, node_degrees=node_degrees)

    _stub_embedder_for_store(monkeypatch, cue_vec)

    import iai_mcp.pipeline as _pl
    captured: dict = {}
    orig_rfr = _pl.recall_for_response

    def _spy_rfr(*args, **kwargs):
        g = kwargs.get("graph")
        captured["global_degree"] = dict(getattr(g, "_global_degree", {}) or {})
        return orig_rfr(*args, **kwargs)

    monkeypatch.setattr(_pl, "recall_for_response", _spy_rfr)

    _dispatch_recall(store, cue_vec, "layer1-warm-degree")

    assert str(hub_id) in captured.get("global_degree", {}), captured
    assert captured["global_degree"][str(hub_id)] == 60, (
        "warm-path degree must be the cached TRUE degree (60), not the "
        f"traversal-cap-bounded value; got {captured['global_degree'][str(hub_id)]}"
    )

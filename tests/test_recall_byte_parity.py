from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pytest

from iai_mcp import graph as graph_mod
from iai_mcp import pipeline as pipeline_mod
from iai_mcp import retrieve
from iai_mcp.pipeline import merge_authority_hits, recall_for_response
from iai_mcp.store import MemoryStore, flush_edge_buffer, flush_record_buffer
from iai_mcp.types import MemoryHit

from tests.rss_rca.corpus import build_corpus, make_record
from tests.rss_rca.phys_footprint_harness import _build_synthetic_edges, _read_record_ids

_ANTI_HIT_RECORD_INDEX = 105
_ANTI_HIT_CONTRADICTING_INDEX = 106

_N_RECORDS = 400
_EDGE_FACTOR = 1.3
_SEED = 20260917

_GOLDEN_ROOT = Path(__file__).parent / "fixtures" / "recall_byte_parity"
_GOLDEN_REGEN_ENV = "IAI_MCP_RECALL_BYTE_PARITY_REGEN"

_ADVERSARIAL_CUE = "adversarial spine cue: a distinctive lexical anchor phrase"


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


class _DeterministicEmbedder:
    def __init__(self, dim: int) -> None:
        self.DIM = dim

    def _vec_for(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "big")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.DIM).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed(self, text: str) -> list[float]:
        return self._vec_for(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._vec_for(t) for t in texts]


_CUES: dict[str, str] = {
    "exact_substring": "alice daily routine note 5",
    "paraphrase_only": "distant unrelated topic about shipping manifests and forecasts",
    "multi_community": "alice daily routine note 250",
    "anti_hit_expected": (
        f"alice daily routine note {_ANTI_HIT_RECORD_INDEX}: "
        f"she logged a habit and a plan"
    ),
}


def _seed_store(tmp_path) -> MemoryStore:
    store = MemoryStore(path=tmp_path / "store")
    build_corpus(
        store, n=_N_RECORDS, seed=_SEED, dim=store.embed_dim,
        varied_tags=True, with_hv_payload=False,
    )
    flush_record_buffer(store)
    ids = _read_record_ids(store)
    store.boost_edges(
        [(ids[_ANTI_HIT_RECORD_INDEX], ids[_ANTI_HIT_CONTRADICTING_INDEX])],
        delta=0.1, edge_type="contradicts",
    )
    _build_synthetic_edges(store, _N_RECORDS, _EDGE_FACTOR, _SEED)
    flush_edge_buffer(store)
    return store


_FIXED_CREATED_AT = datetime(2026, 1, 1, tzinfo=timezone.utc)
_FROZEN_RANK_NOW = int(_FIXED_CREATED_AT.timestamp())
_EXTRA_RECORD_INDEX: dict[str, int] = {"tie_a": 9001, "tie_b": 9002, "lexical_winner": 9003}


def _deterministic_uuid(namespace: int, index: int) -> UUID:
    return UUID(int=(namespace << 32) | index)


def _stabilize_record(rec: Any, index: int, *, namespace: int) -> None:
    rec.id = _deterministic_uuid(namespace, index)
    rec.created_at = _FIXED_CREATED_AT
    rec.updated_at = _FIXED_CREATED_AT


def _make_adversarial_extras(dim: int) -> dict[str, Any]:
    tie_rng = np.random.default_rng(_SEED + 71)
    tie_vec = tie_rng.standard_normal(dim).astype(np.float32)
    tie_vec = (tie_vec / np.linalg.norm(tie_vec)).tolist()
    tie_surface = "alice daily routine note 9001: a tied scoring pair"

    extras_rng = np.random.default_rng(_SEED + 72)
    tie_a = make_record(9001, extras_rng, dim, varied_tags=True, with_hv_payload=False)
    tie_a.embedding = list(tie_vec)
    tie_a.literal_surface = tie_surface
    tie_a.tags = ["bench"]

    tie_b = make_record(9002, extras_rng, dim, varied_tags=True, with_hv_payload=False)
    tie_b.embedding = list(tie_vec)
    tie_b.literal_surface = tie_surface
    tie_b.tags = ["bench"]

    cue_vec = _DeterministicEmbedder(dim=dim).embed(_ADVERSARIAL_CUE)
    lexical_winner = make_record(
        9003, extras_rng, dim, varied_tags=True, with_hv_payload=False,
    )
    lexical_winner.literal_surface = _ADVERSARIAL_CUE
    lexical_winner.embedding = (-np.asarray(cue_vec, dtype=np.float32)).tolist()
    lexical_winner.tags = ["bench", "preference", "fact"]

    for name, rec in (("tie_a", tie_a), ("tie_b", tie_b), ("lexical_winner", lexical_winner)):
        _stabilize_record(rec, _EXTRA_RECORD_INDEX[name], namespace=2)

    return {"tie_a": tie_a, "tie_b": tie_b, "lexical_winner": lexical_winner}


def _seed_adversarial_store(tmp_path) -> tuple[MemoryStore, dict[str, UUID]]:
    store = MemoryStore(path=tmp_path / "adversarial-store")
    dim = store.embed_dim
    corpus_rng = np.random.default_rng(_SEED)
    for i in range(_N_RECORDS):
        rec = make_record(i, corpus_rng, dim, varied_tags=True, with_hv_payload=False)
        _stabilize_record(rec, i, namespace=1)
        store.insert(rec)

    extras = _make_adversarial_extras(dim)
    for rec in extras.values():
        store.insert(rec)
    flush_record_buffer(store)

    ids = _read_record_ids(store)
    store.boost_edges(
        [(ids[_ANTI_HIT_RECORD_INDEX], ids[_ANTI_HIT_CONTRADICTING_INDEX])],
        delta=0.1, edge_type="contradicts",
    )
    _build_synthetic_edges(store, len(ids), _EDGE_FACTOR, _SEED)
    flush_edge_buffer(store)

    named_ids = {name: rec.id for name, rec in extras.items()}
    return store, named_ids


def _raw_bits(arr: "np.ndarray") -> dict[str, Any]:
    contiguous = np.ascontiguousarray(arr)
    return {
        "__raw_bits__": True,
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "data_hex": contiguous.tobytes().hex(),
    }


def _decode_raw_bits(bits: dict[str, Any]) -> "np.ndarray":
    flat = np.frombuffer(bytes.fromhex(bits["data_hex"]), dtype=bits["dtype"])
    return flat.reshape(bits["shape"])


def _canonicalize(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return _raw_bits(obj)
    if isinstance(obj, UUID):
        return str(obj)
    if isinstance(obj, dict):
        return {
            str(k): _canonicalize(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(str(v) for v in obj)
    if isinstance(obj, (bytes, bytearray)):
        return obj.hex()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _canonicalize(dataclasses.asdict(obj))
    return obj


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(_canonicalize(obj), sort_keys=True, default=str).encode("utf-8")


def _community_canonical_labels(assignment: "CommunityAssignment") -> dict[UUID, str]:
    members_by_community: dict[UUID, list[str]] = {}
    for member_id, community_id in assignment.node_to_community.items():
        members_by_community.setdefault(community_id, []).append(str(member_id))
    labels: dict[UUID, str] = {}
    for community_id, members in members_by_community.items():
        digest = hashlib.sha256(",".join(sorted(members)).encode("utf-8")).hexdigest()[:16]
        labels[community_id] = f"community:{digest}"
    return labels


def _relabel_communities(obj: Any, labels: dict[UUID, str]) -> Any:
    if isinstance(obj, UUID):
        return labels.get(obj, obj)
    if isinstance(obj, dict):
        return {
            _relabel_communities(k, labels): _relabel_communities(v, labels)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_relabel_communities(v, labels) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _relabel_communities(dataclasses.asdict(obj), labels)
    return obj


def _canonical_response_bytes(response: Any) -> bytes:
    return _canonical_json_bytes(dataclasses.asdict(response))


def _bundle_sha256(bundle: dict[str, Any], assignment: "CommunityAssignment") -> str:
    labels = _community_canonical_labels(assignment)
    hashable = {
        k: v for k, v in bundle.items()
        if k not in ("response_bytes", "rust_scorer_calls")
    }
    relabeled = _relabel_communities(hashable, labels)
    return hashlib.sha256(_canonical_json_bytes(relabeled)).hexdigest()


def _golden_path(driver: str, fixture_name: str, cue_label: str) -> Path:
    return _GOLDEN_ROOT / driver / f"{fixture_name}__{cue_label}.json"


def _assert_golden(
    driver: str,
    fixture_name: str,
    cue_label: str,
    bundle: dict[str, Any],
    assignment: "CommunityAssignment",
) -> None:
    if os.environ.get("CI") == "true":
        return
    digest = _bundle_sha256(bundle, assignment)
    path = _golden_path(driver, fixture_name, cue_label)
    if os.environ.get(_GOLDEN_REGEN_ENV) == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"sha256": digest}, indent=2, sort_keys=True) + "\n")
        return
    assert path.exists(), (
        f"missing golden bundle at {path}; regenerate with "
        f"{_GOLDEN_REGEN_ENV}=1 only after confirming the drift is intentional"
    )
    committed = json.loads(path.read_text())["sha256"]
    assert digest == committed, (
        f"byte-parity drift: fixture={fixture_name!r} cue={cue_label!r} "
        f"driver={driver!r} live_sha256={digest} committed_sha256={committed}"
    )


def _serialize_graph_feed(graph: "graph_mod.MemoryGraph") -> bytes:
    nodes = []
    for node_id in graph.iter_nodes():
        payload = graph.get_payload(node_id)
        embedding = payload.get("embedding")
        community_id = graph._attrs.get(node_id, {}).get("community_id")
        nodes.append((node_id, community_id, embedding, payload))
    edges = list(graph.iter_edges_with_weight_and_type())
    return pickle.dumps({"nodes": nodes, "edges": edges})


def _reload_graph_from_feed(blob: bytes) -> "graph_mod.MemoryGraph":
    data = pickle.loads(blob)
    fresh = graph_mod.MemoryGraph()
    fresh.clear_and_rebuild(data["nodes"], data["edges"])
    return fresh


def _build_authority_hits(store: MemoryStore, cue_vec: list[float]) -> list[MemoryHit]:
    pairs = store.exact_top_k(cue_vec, k=10)
    if not pairs:
        return []
    ids = [rid for rid, _score in pairs]
    recs = store.get_batch(ids)
    hits: list[MemoryHit] = []
    for rid, score in pairs:
        rec = recs.get(rid)
        if rec is None:
            continue
        hits.append(MemoryHit(
            record_id=rid,
            score=float(score),
            reason="exact-cosine",
            literal_surface=rec.literal_surface or "",
            adjacent_suggestions=[],
            session_id=(rec.provenance or [{}])[0].get("session_id"),
            captured_at=rec.created_at.isoformat() if rec.created_at else None,
            community_id=getattr(rec, "community_id", None),
            epistemic_status=rec.epistemic_status,
            salience_level=rec.salience_level,
        ))
    return hits


def _capture_recall(
    *,
    store: MemoryStore,
    graph,
    assignment,
    rich_club: list[UUID],
    embedder: _DeterministicEmbedder,
    cue: str,
    budget_tokens: int = 1500,
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    orig_pool = pipeline_mod._collect_graph_pool
    orig_seeds = pipeline_mod._pick_seeds
    orig_gate = pipeline_mod._community_gate_max_node_scored
    orig_normalize = pipeline_mod._normalize_pool
    orig_flags = pipeline_mod._t11_t12_flags
    orig_two_hop = graph_mod.MemoryGraph.two_hop_neighborhood_with_provenance

    def _spy_pool(*a, **kw):
        result = orig_pool(*a, **kw)
        captured["pool_ids"] = list(result[0])
        return result

    def _spy_seeds(*a, **kw):
        result = orig_seeds(*a, **kw)
        captured["seed_indices"] = [int(i) for i in result]
        return result

    def _spy_gate(*a, **kw):
        result = orig_gate(*a, **kw)
        captured["community_order"] = list(result[0])
        captured["community_scores"] = dict(result[1])
        return result

    def _spy_normalize(*a, **kw):
        result = orig_normalize(*a, **kw)
        captured["normalized_pool"] = np.array(result, dtype=np.float32, copy=True)
        return result

    def _spy_flags(*a, **kw):
        result = orig_flags(*a, **kw)
        captured["t11_flags"] = np.array(result[0], dtype=bool, copy=True)
        captured["t12_flags"] = np.array(result[1], dtype=bool, copy=True)
        return result

    def _spy_two_hop(self, seeds, top_k=5):
        result = orig_two_hop(self, seeds, top_k=top_k)
        captured["provenance"] = dict(result)
        return result

    def _spy_rank_now() -> int:
        captured["rank_now_calls"] = captured.get("rank_now_calls", 0) + 1
        return _FROZEN_RANK_NOW

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline_mod, "_collect_graph_pool", _spy_pool)
        mp.setattr(pipeline_mod, "_pick_seeds", _spy_seeds)
        mp.setattr(pipeline_mod, "_community_gate_max_node_scored", _spy_gate)
        mp.setattr(pipeline_mod, "_normalize_pool", _spy_normalize)
        mp.setattr(pipeline_mod, "_t11_t12_flags", _spy_flags)
        mp.setattr(
            graph_mod.MemoryGraph, "two_hop_neighborhood_with_provenance", _spy_two_hop,
        )
        mp.setattr(pipeline_mod, "_age_penalty", lambda created_at: 0.0)
        mp.setattr(pipeline_mod, "_rank_now", _spy_rank_now)

        response = recall_for_response(
            store=store, graph=graph, assignment=assignment, rich_club=rich_club,
            embedder=embedder, cue=cue, session_id="recall-byte-parity-gate",
            budget_tokens=budget_tokens,
            use_rust_scorer=True,
        )

        cue_vec_list = embedder.embed(cue)
        cue_vec = pipeline_mod._sanitize_vec(np.asarray(cue_vec_list, dtype=np.float32))
        cue_norm = float(np.linalg.norm(cue_vec))
        if cue_norm > 0.0:
            cue_vec = cue_vec / cue_norm

        normalized_pool = captured.get("normalized_pool")
        if normalized_pool is not None and normalized_pool.size:
            recomputed_cosine = np.matmul(normalized_pool, cue_vec).astype(np.float32)
        else:
            recomputed_cosine = np.empty(0, dtype=np.float32)

        authority_hits = _build_authority_hits(store, cue_vec_list)
        merged_hits, merged_budget = merge_authority_hits(
            list(response.hits), authority_hits, budget_tokens,
        )
        response.hits = merged_hits
        response.budget_used = merged_budget

    pool_ids = captured.get("pool_ids", [])
    seed_ids = [pool_ids[i] for i in captured.get("seed_indices", [])]
    t11_flags = captured.get("t11_flags", np.zeros(0, dtype=bool))
    t12_flags = captured.get("t12_flags", np.zeros(0, dtype=bool))
    empty_pool = np.zeros((0, 0), dtype=np.float32)

    return {
        "community_order": captured.get("community_order", []),
        "community_scores": captured.get("community_scores", {}),
        "seed_ids": seed_ids,
        "provenance": captured.get("provenance", {}),
        "hits": list(response.hits),
        "anti_hits": list(response.anti_hits),
        "response_bytes": _canonical_response_bytes(response),
        "normalized_pool_bits": _raw_bits(captured.get("normalized_pool", empty_pool)),
        "cosine_bits": _raw_bits(recomputed_cosine),
        "t11_flags_bits": _raw_bits(t11_flags),
        "t12_flags_bits": _raw_bits(t12_flags),
        "merged_scores_reasons": [
            (str(h.record_id), h.score, h.reason) for h in merged_hits
        ],
        "rust_scorer_calls": captured.get("rank_now_calls", 0),
    }


_COMPARABLE_BUNDLE_KEYS: tuple[str, ...] = (
    "community_order",
    "community_scores",
    "seed_ids",
    "provenance",
    "hits",
    "anti_hits",
    "response_bytes",
    "normalized_pool_bits",
    "cosine_bits",
    "t11_flags_bits",
    "t12_flags_bits",
    "merged_scores_reasons",
)


@pytest.fixture(params=["stdlib", "lilli"])
def storage_driver(request, monkeypatch: pytest.MonkeyPatch) -> str:
    if request.param == "lilli":
        try:
            import iai_mcp_native  # noqa: F401
        except ImportError:
            pytest.skip("iai_mcp_native not built -- lilli driver unavailable")
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    else:
        monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)
    return request.param


def test_capture_points_deterministic_and_non_vacuous(
    tmp_path, monkeypatch, storage_driver,
):
    store = _seed_store(tmp_path)
    graph, assignment, rich_club = retrieve.build_runtime_graph(store)
    embedder = _DeterministicEmbedder(dim=store.embed_dim)

    for label, cue in _CUES.items():
        run1 = _capture_recall(
            store=store, graph=graph, assignment=assignment,
            rich_club=rich_club, embedder=embedder, cue=cue,
        )
        run2 = _capture_recall(
            store=store, graph=graph, assignment=assignment,
            rich_club=rich_club, embedder=embedder, cue=cue,
        )

        assert run1["community_scores"] == run2["community_scores"], (
            f"[{label}] community_scores drifted across identical runs"
        )
        assert run1["community_order"] == run2["community_order"], (
            f"[{label}] community_order drifted across identical runs"
        )
        assert run1["seed_ids"] == run2["seed_ids"], (
            f"[{label}] seed_ids drifted across identical runs"
        )
        assert run1["provenance"] == run2["provenance"], (
            f"[{label}] provenance drifted across identical runs"
        )
        assert run1["hits"] == run2["hits"], (
            f"[{label}] hits drifted across identical runs"
        )
        assert run1["anti_hits"] == run2["anti_hits"], (
            f"[{label}] anti_hits drifted across identical runs"
        )
        assert run1["response_bytes"] == run2["response_bytes"], (
            f"[{label}] final response bytes drifted across identical runs"
        )

        if label == "multi_community":
            assert run1["community_scores"], "community_scores must be non-empty"
            assert len(set(run1["community_order"])) >= 1
            assert run1["seed_ids"], "seed_ids must be non-empty"
            assert run1["provenance"], "provenance map must be non-empty"
            assert run1["hits"], "hits must be non-empty"

        if label == "anti_hit_expected":
            assert run1["anti_hits"], (
                "the wired contradicts-edge record did not surface an "
                "anti-hit for its own exact-surface cue"
            )


def _any_artifact_differs(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return any(a[key] != b[key] for key in _COMPARABLE_BUNDLE_KEYS)


def _perturb_one_char(text: str) -> str:
    for i, ch in enumerate(text):
        if ch.isalpha():
            flipped = "z" if ch.lower() != "z" else "a"
            if ch.isupper():
                flipped = flipped.upper()
            return text[:i] + flipped + text[i + 1:]
    return text + "x"


def test_negative_control_sensitivity_not_vacuous(tmp_path, monkeypatch, storage_driver):
    store = _seed_store(tmp_path)
    graph, assignment, rich_club = retrieve.build_runtime_graph(store)
    embedder = _DeterministicEmbedder(dim=store.embed_dim)
    base_cue = _CUES["multi_community"]

    control_a = _capture_recall(
        store=store, graph=graph, assignment=assignment,
        rich_club=rich_club, embedder=embedder, cue=base_cue,
    )
    control_b = _capture_recall(
        store=store, graph=graph, assignment=assignment,
        rich_club=rich_club, embedder=embedder, cue=base_cue,
    )
    assert control_a["response_bytes"] == control_b["response_bytes"], (
        "control run must match itself before any perturbation"
    )

    perturbed_cue = _perturb_one_char(base_cue)
    assert perturbed_cue != base_cue
    cue_perturbed = _capture_recall(
        store=store, graph=graph, assignment=assignment,
        rich_club=rich_club, embedder=embedder, cue=perturbed_cue,
    )
    assert _any_artifact_differs(control_a, cue_perturbed), (
        "flipping one cue character produced IDENTICAL captures -- "
        "the byte-parity gate would be vacuous"
    )

    assert control_a["seed_ids"], "control run must have at least one seed to perturb"
    target_id = control_a["seed_ids"][0]
    original_embedding = graph.get_embedding(target_id).copy()
    nudged = -original_embedding
    graph.set_node_payload(target_id, {"embedding": nudged.tolist()})
    try:
        emb_perturbed = _capture_recall(
            store=store, graph=graph, assignment=assignment,
            rich_club=rich_club, embedder=embedder, cue=base_cue,
        )
    finally:
        graph.set_node_payload(target_id, {"embedding": original_embedding.tolist()})

    assert _any_artifact_differs(control_a, emb_perturbed), (
        "nudging one record's embedding produced IDENTICAL captures -- "
        "the byte-parity gate would be vacuous"
    )

    control_c = _capture_recall(
        store=store, graph=graph, assignment=assignment,
        rich_club=rich_club, embedder=embedder, cue=base_cue,
    )
    assert control_a["response_bytes"] == control_c["response_bytes"], (
        "control run drifted after the embedding perturbation was reverted"
    )


def test_spine_deep_intermediates_and_authority_inclusion_are_captured(
    tmp_path, storage_driver,
):
    store, adversarial_ids = _seed_adversarial_store(tmp_path)
    graph, assignment, rich_club = retrieve.build_runtime_graph(store)
    embedder = _DeterministicEmbedder(dim=store.embed_dim)

    bundle = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_ADVERSARIAL_CUE, budget_tokens=1500,
    )

    assert bundle["normalized_pool_bits"]["shape"][0] > 0, "candidate pool must be non-empty"
    assert bundle["normalized_pool_bits"]["dtype"] == "float32"
    assert bundle["cosine_bits"]["shape"][0] == bundle["normalized_pool_bits"]["shape"][0]
    assert bundle["t11_flags_bits"]["dtype"] == "bool"
    assert bundle["t12_flags_bits"]["dtype"] == "bool"
    assert bundle["merged_scores_reasons"], "authority-merged candidate list must be non-empty"
    assert bundle["rust_scorer_calls"] >= 1, (
        "the Rust scorer path did not engage -- frozen _rank_now never called"
    )

    tie_a_id, tie_b_id = adversarial_ids["tie_a"], adversarial_ids["tie_b"]
    tie_a_emb = graph.get_embedding(tie_a_id)
    tie_b_emb = graph.get_embedding(tie_b_id)
    assert tie_a_emb is not None and tie_b_emb is not None
    assert np.array_equal(tie_a_emb, tie_b_emb), (
        "the hand-built tie pair must carry byte-identical embeddings"
    )

    small_budget_bundle = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_ADVERSARIAL_CUE, budget_tokens=20,
    )
    assert len(small_budget_bundle["hits"]) < len(bundle["hits"]), (
        "a much smaller token budget must truncate the packed hit list -- "
        "the budget boundary fixture condition would otherwise be vacuous"
    )


def test_existing_vs_snapshot_differential_is_byte_identical(tmp_path, storage_driver):
    store, _adversarial_ids = _seed_adversarial_store(tmp_path)
    graph, assignment, rich_club = retrieve.build_runtime_graph(store)
    embedder = _DeterministicEmbedder(dim=store.embed_dim)

    live_bundle = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_ADVERSARIAL_CUE, budget_tokens=1500,
    )

    feed_bytes = _serialize_graph_feed(graph)
    reloaded_graph = _reload_graph_from_feed(feed_bytes)

    reloaded_bundle = _capture_recall(
        store=store, graph=reloaded_graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_ADVERSARIAL_CUE, budget_tokens=1500,
    )

    for key in _COMPARABLE_BUNDLE_KEYS:
        assert live_bundle[key] == reloaded_bundle[key], (
            f"snapshot/alternate-fed reader diverged from the live reader "
            f"on bundle field {key!r}"
        )


def test_golden_bundle_matches_committed_per_driver(tmp_path, storage_driver):
    store, _adversarial_ids = _seed_adversarial_store(tmp_path)
    graph, assignment, rich_club = retrieve.build_runtime_graph(store)
    embedder = _DeterministicEmbedder(dim=store.embed_dim)

    bundle = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_ADVERSARIAL_CUE, budget_tokens=1500,
    )

    assert bundle["rust_scorer_calls"] >= 1, (
        "the Rust scorer path did not engage -- frozen _rank_now never called"
    )
    _assert_golden(storage_driver, "adversarial_base", "adversarial_cue", bundle, assignment)


_DRIFT_TOKEN = "drift_scan_anchor_token"
_PENDING_TOKEN = "pending_second_source_token"
_HOOK_CUE = "resident_hook_candidate"
_CENTRALITY_CUE = "boundary seed selection probe phrase for centrality"
_AUTHORITY_PUBLISH_CUE = "authority merge publish race boundary probe cue"


def _toggle_hook_insert(store: MemoryStore, record: Any) -> None:
    saved_hook = store._graph_sync_hook
    store.register_graph_sync_hook(None)
    try:
        store.insert(record)
        flush_record_buffer(store)
    finally:
        store.register_graph_sync_hook(saved_hook)


def _reset_rank_index(store: MemoryStore) -> None:
    from iai_mcp.store._rank_index import _HANDLE_ATTR

    if hasattr(store, _HANDLE_ATTR):
        delattr(store, _HANDLE_ATTR)


def _score_for(bundle: dict[str, Any], record_id: UUID) -> "float | None":
    target = str(record_id)
    for rid, score, _reason in bundle["merged_scores_reasons"]:
        if rid == target:
            return score
    return None


def test_trap_drift_under_cache_hit_lag(tmp_path, monkeypatch, storage_driver):
    monkeypatch.delenv("IAI_MCP_LEX_FUSION_OFF", raising=False)
    monkeypatch.setenv("IAI_MCP_LEX_MIN_IDF", "0.0")

    store, _adversarial_ids = _seed_adversarial_store(tmp_path)
    dim = store.embed_dim
    embedder = _DeterministicEmbedder(dim=dim)

    probe_rng = np.random.default_rng(_SEED + 91)
    probe = make_record(9101, probe_rng, dim, varied_tags=True, with_hv_payload=False)
    probe.embedding = list(embedder.embed(_DRIFT_TOKEN))
    probe.literal_surface = f"{_DRIFT_TOKEN} carried by the reachable probe record"
    probe.tags = ["bench"]
    _stabilize_record(probe, 0, namespace=3)
    store.insert(probe)
    flush_record_buffer(store)
    assert probe.id == _deterministic_uuid(3, 0), (
        "pattern separation must never rewrite the probe's stabilized id"
    )

    graph, assignment, rich_club = retrieve.build_runtime_graph(store)

    drift_rng = np.random.default_rng(_SEED + 92)
    drift = make_record(9102, drift_rng, dim, varied_tags=True, with_hv_payload=False)
    drift.literal_surface = f"{_DRIFT_TOKEN} also present on the drift-only record"
    drift.tags = ["bench"]
    _stabilize_record(drift, 0, namespace=4)
    _toggle_hook_insert(store, drift)
    assert drift.id == _deterministic_uuid(4, 0), (
        "pattern separation must never rewrite the drift record's stabilized id"
    )
    assert str(drift.id) not in graph._node_payload, (
        "the drift record must never reach the graph payload -- it is a "
        "store-only row by construction"
    )

    assert pipeline_mod._cue_identifier_grade(_DRIFT_TOKEN) is True

    bundle_with_drift = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_DRIFT_TOKEN, budget_tokens=1500,
    )
    assert bundle_with_drift["rust_scorer_calls"] >= 1

    score_with_drift = _score_for(bundle_with_drift, probe.id)
    assert score_with_drift is not None, "the reachable probe record must surface as a hit"

    _assert_golden(
        storage_driver, "trap_drift_active_scan", "drift_token",
        bundle_with_drift, assignment,
    )

    store.delete(drift.id)
    _reset_rank_index(store)
    bundle_without_drift = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_DRIFT_TOKEN, budget_tokens=1500,
    )
    score_without_drift = _score_for(bundle_without_drift, probe.id)
    assert score_without_drift is not None
    assert score_with_drift != score_without_drift, (
        "deleting the drift record must change the reachable probe's "
        "partial_score -- otherwise the BM25 active-scan drift source is "
        "vacuous"
    )
    assert _any_artifact_differs(bundle_with_drift, bundle_without_drift), (
        "deleting the drift record must change at least one captured "
        "artifact -- otherwise the trap is vacuous"
    )


def test_trap_pending_second_source_membership(tmp_path, monkeypatch, storage_driver):
    monkeypatch.delenv("IAI_MCP_LEX_FUSION_OFF", raising=False)
    monkeypatch.setenv("IAI_MCP_LEX_MIN_IDF", "0.0")

    store, _adversarial_ids = _seed_adversarial_store(tmp_path)
    dim = store.embed_dim
    embedder = _DeterministicEmbedder(dim=dim)

    probe_rng = np.random.default_rng(_SEED + 93)
    probe = make_record(9103, probe_rng, dim, varied_tags=True, with_hv_payload=False)
    probe.embedding = list(embedder.embed(_PENDING_TOKEN))
    probe.literal_surface = f"{_PENDING_TOKEN} carried by the reachable probe record"
    probe.tags = ["bench"]
    _stabilize_record(probe, 0, namespace=3)
    store.insert(probe)
    flush_record_buffer(store)
    assert probe.id == _deterministic_uuid(3, 0), (
        "pattern separation must never rewrite the probe's stabilized id"
    )

    graph, assignment, rich_club = retrieve.build_runtime_graph(store)

    pending_id = _deterministic_uuid(5, 0)
    fixed_ts = _FIXED_CREATED_AT.isoformat()
    store.insert_pending(
        record_id=str(pending_id),
        tier="episodic",
        literal_surface=f"{_PENDING_TOKEN} also present on the pending-only record",
        tags_json=json.dumps(["bench"]),
        provenance_json="[]",
        created_at=fixed_ts,
        updated_at=fixed_ts,
    )
    assert str(pending_id) not in graph._node_payload, (
        "a pending record must never reach the graph payload"
    )

    assert pipeline_mod._cue_identifier_grade(_PENDING_TOKEN) is True

    bundle_with_pending = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_PENDING_TOKEN, budget_tokens=1500,
    )
    assert bundle_with_pending["rust_scorer_calls"] >= 1

    score_with_pending = _score_for(bundle_with_pending, probe.id)
    assert score_with_pending is not None, "the reachable probe record must surface as a hit"
    assert str(pending_id) not in [
        rid for rid, _s, _r in bundle_with_pending["merged_scores_reasons"]
    ], "the pending record itself must never surface as a hit"

    _assert_golden(
        storage_driver, "trap_pending_second_source", "pending_token",
        bundle_with_pending, assignment,
    )

    store.delete(pending_id)
    _reset_rank_index(store)
    bundle_without_pending = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_PENDING_TOKEN, budget_tokens=1500,
    )
    score_without_pending = _score_for(bundle_without_pending, probe.id)
    assert score_without_pending is not None
    assert score_with_pending != score_without_pending, (
        "deleting the pending record must change the reachable probe's "
        "partial_score -- otherwise the pending second-source membership "
        "path is vacuous"
    )
    assert _any_artifact_differs(bundle_with_pending, bundle_without_pending), (
        "deleting the pending record must change at least one captured "
        "artifact -- otherwise the trap is vacuous"
    )


def test_trap_hook_mutation_no_rebuild_and_deterministic(
    tmp_path, monkeypatch, storage_driver,
):
    monkeypatch.delenv("IAI_MCP_LEX_FUSION_OFF", raising=False)
    monkeypatch.setenv("IAI_MCP_LEX_MIN_IDF", "0.0")

    store, _adversarial_ids = _seed_adversarial_store(tmp_path)
    dim = store.embed_dim
    embedder = _DeterministicEmbedder(dim=dim)
    graph, assignment, rich_club = retrieve.build_runtime_graph(store)

    from iai_mcp.store._rank_index import rank_index_for

    handle = rank_index_for(store)
    assert handle._index is None, "the resident rank index must not be built yet"

    bundle_pre_1 = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_HOOK_CUE, budget_tokens=1500,
    )
    assert bundle_pre_1["rust_scorer_calls"] >= 1
    index_after_first_build = handle._index
    assert index_after_first_build is not None

    bundle_pre_2 = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_HOOK_CUE, budget_tokens=1500,
    )
    for key in _COMPARABLE_BUNDLE_KEYS:
        assert bundle_pre_1[key] == bundle_pre_2[key], (
            f"repeat capture at an unchanged state diverged on {key!r} "
            "before any hook op"
        )
    assert handle._index is index_after_first_build, (
        "a repeat capture at unchanged state must never trigger a rebuild"
    )

    hook = retrieve._make_graph_sync_hook(graph, store)
    new_rng = np.random.default_rng(_SEED + 94)
    new_record = make_record(9104, new_rng, dim, varied_tags=True, with_hv_payload=False)
    new_record.embedding = list(embedder.embed(_HOOK_CUE))
    new_record.literal_surface = f"{_HOOK_CUE} fed in-process after the first build"
    new_record.tags = ["bench"]
    _stabilize_record(new_record, 0, namespace=6)
    overlay_len_before = handle.overlay_len()
    hook("insert", new_record)
    assert str(new_record.id) in graph._node_payload, (
        "the hook-fed insert must land in the graph payload"
    )
    assert handle._index is index_after_first_build, (
        "a hook-fed insert on the already-bound graph must never trigger a "
        "Python-side rebuild"
    )
    assert handle.overlay_len() == overlay_len_before, (
        "feed() alone must not yet be visible in overlay_len() -- it "
        "becomes visible only once .snapshot() drains it (iii)"
    )

    bundle_undrained = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_HOOK_CUE, budget_tokens=1500,
    )
    assert str(new_record.id) not in [
        rid for rid, _s, _r in bundle_undrained["merged_scores_reasons"]
    ], (
        "the hook-fed record must NOT yet surface as a scored hit before "
        "the drain -- .score() reads only the committed Rust structures, "
        "never the undrained feed() queue"
    )
    assert handle._index is index_after_first_build, (
        "an undrained recall must still never trigger a rebuild"
    )

    handle.snapshot()
    assert handle._index is index_after_first_build, (
        "draining via .snapshot() must never trigger a Python-side rebuild "
        "either -- it only drains the Rust engine's own delta overlay"
    )
    assert handle.overlay_len() > overlay_len_before, (
        "the hook-fed insert must actually reach the resident rank index's "
        "overlay once drained -- proving _make_graph_sync_hook's own "
        "rank-index-feed except-Exception clause did not silently swallow "
        "the write"
    )

    bundle_post_1 = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_HOOK_CUE, budget_tokens=1500,
    )
    assert handle._index is index_after_first_build, (
        "a recall after the drain must still never trigger a rebuild"
    )
    assert str(new_record.id) in [
        rid for rid, _s, _r in bundle_post_1["merged_scores_reasons"]
    ], (
        "the hook-fed record must surface as a scored hit once drained -- "
        "otherwise the feed()-then-snapshot() path is vacuous"
    )

    bundle_post_2 = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_HOOK_CUE, budget_tokens=1500,
    )
    for key in _COMPARABLE_BUNDLE_KEYS:
        assert bundle_post_1[key] == bundle_post_2[key], (
            f"repeat capture at an unchanged post-drain state diverged on "
            f"{key!r}"
        )

    _assert_golden(
        storage_driver, "trap_hook_mutation", "hook_cue", bundle_post_1, assignment,
    )

    mutate_target = new_record
    mutate_target.embedding = list(-np.asarray(mutate_target.embedding, dtype=np.float32))
    hook("update", mutate_target)
    handle.snapshot()
    assert handle._index is index_after_first_build, (
        "an update hook op (plus its drain) must also never trigger a rebuild"
    )
    bundle_mutated = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_HOOK_CUE, budget_tokens=1500,
    )
    assert _any_artifact_differs(bundle_post_1, bundle_mutated), (
        "mutating a reachable pool member's embedding via the hook must "
        "change at least one captured artifact -- otherwise the hook-feed "
        "path is vacuous"
    )


def _find_seed_boundary_node(graph, store, embedder, cue: str) -> UUID:
    cue_vec_list = embedder.embed(cue)
    cue_vec = pipeline_mod._sanitize_vec(np.asarray(cue_vec_list, dtype=np.float32))
    norm = float(np.linalg.norm(cue_vec))
    if norm > 0.0:
        cue_vec = cue_vec / norm

    pool_ids, pool_embs = pipeline_mod._collect_graph_pool(graph, None, store)
    pool_embs = pipeline_mod._normalize_pool(graph, pool_ids, pool_embs)
    shared_cos = np.matmul(pool_embs, cue_vec).astype(np.float32)
    cosine_top_indices = np.argsort(-shared_cos, kind="stable")

    centrality_arr = np.zeros(len(pool_ids), dtype=np.float32)
    for i, rid in enumerate(pool_ids):
        centrality_arr[i] = float(graph.get_centrality(rid))

    seeds_before = pipeline_mod._pick_seeds(cosine_top_indices, shared_cos, centrality_arr, n=3)
    boundary_idx = int(cosine_top_indices[3])
    assert boundary_idx not in [int(i) for i in seeds_before], (
        "the rank-4-by-cosine candidate is already a seed under the "
        "corpus's natural centrality distribution -- pick a different "
        "boundary construction"
    )
    return pool_ids[boundary_idx]


def test_trap_centrality_source_is_graph_payload(tmp_path, monkeypatch, storage_driver):
    store, _adversarial_ids = _seed_adversarial_store(tmp_path)
    dim = store.embed_dim
    embedder = _DeterministicEmbedder(dim=dim)
    graph, assignment, rich_club = retrieve.build_runtime_graph(store)

    target_id = _find_seed_boundary_node(graph, store, embedder, _CENTRALITY_CUE)
    original_centrality = float(graph.get_centrality(target_id))

    baseline = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_CENTRALITY_CUE, budget_tokens=1500,
    )
    assert str(target_id) not in [str(s) for s in baseline["seed_ids"]], (
        "the boundary node must not be a seed in the unmutated baseline"
    )

    graph.set_node_centrality(target_id, 1.0)
    positive = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_CENTRALITY_CUE, budget_tokens=1500,
    )
    assert str(target_id) in [str(s) for s in positive["seed_ids"]], (
        "boosting the boundary node's GRAPH PAYLOAD centrality must pull "
        "it into the seed set -- otherwise the seed-centrality source trap "
        "is vacuous"
    )
    assert _any_artifact_differs(baseline, positive), (
        "the graph-payload centrality mutation must change at least one "
        "captured artifact"
    )
    _assert_golden(
        storage_driver, "trap_centrality_source", "centrality_cue", positive, assignment,
    )

    graph.set_node_centrality(target_id, original_centrality)
    assert float(graph.get_centrality(target_id)) == pytest.approx(original_centrality)

    with store.db._conn_lock:
        store.db._conn.execute(
            "UPDATE records SET centrality = ? WHERE id = ?",
            (999.0, str(target_id)),
        )
    assert float(graph.get_centrality(target_id)) == pytest.approx(original_centrality), (
        "a store-column-only write must never reach the graph payload"
    )
    _reset_rank_index(store)
    negative = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_CENTRALITY_CUE, budget_tokens=1500,
    )
    for key in _COMPARABLE_BUNDLE_KEYS:
        assert baseline[key] == negative[key], (
            f"a store-column-only centrality write, even after a cold "
            f"rank-index rebuild that loads it into Inner.centrality, "
            f"changed captured field {key!r} -- fused_score must not read "
            f"the store centrality column"
        )


def _insert_without_graph_or_exact_feed(store: MemoryStore, record: Any) -> None:
    saved_hook = store._graph_sync_hook
    saved_feed = store._feed_exact_index
    store.register_graph_sync_hook(None)
    store._feed_exact_index = lambda *_a, **_kw: None
    try:
        store.insert(record)
        flush_record_buffer(store)
    finally:
        store.register_graph_sync_hook(saved_hook)
        store._feed_exact_index = saved_feed


def test_trap_authority_merge_publish_boundary(tmp_path, monkeypatch, storage_driver):
    store, _adversarial_ids = _seed_adversarial_store(tmp_path)
    dim = store.embed_dim
    embedder = _DeterministicEmbedder(dim=dim)
    graph, assignment, rich_club = retrieve.build_runtime_graph(store)

    _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_AUTHORITY_PUBLISH_CUE, budget_tokens=1500,
    )
    assert store._exact_index.is_warm is True, (
        "the resident exact matrix must warm from the baseline capture"
    )

    injected_rng = np.random.default_rng(_SEED + 95)
    injected = make_record(9105, injected_rng, dim, varied_tags=True, with_hv_payload=False)
    injected_vec = embedder.embed(_AUTHORITY_PUBLISH_CUE)
    injected.embedding = list(injected_vec)
    injected.literal_surface = (
        f"{_AUTHORITY_PUBLISH_CUE} carried by the injected authority record"
    )
    injected.tags = ["bench"]
    _stabilize_record(injected, 0, namespace=8)
    injected_id = injected.id

    _insert_without_graph_or_exact_feed(store, injected)
    assert str(injected_id) not in graph._node_payload, (
        "the injected record must never reach the graph payload"
    )
    assert store.get_batch([injected_id]).get(injected_id) is not None, (
        "the injected record must be hydratable from the store"
    )

    baseline_no_wrapper = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_AUTHORITY_PUBLISH_CUE, budget_tokens=1500,
    )
    assert str(injected_id) not in [
        rid for rid, _s, _r in baseline_no_wrapper["merged_scores_reasons"]
    ], (
        "the injected record must be absent from the baseline authority "
        "merge -- otherwise the negative arm leaked it into the warm matrix"
    )
    assert store._exact_index.is_warm is True, (
        "the exact matrix must still be warm before installing the wrapper"
    )

    orig_exact_top_k = MemoryStore.exact_top_k
    fired = {"count": 0}
    fed_vec_holder: dict[str, list[float]] = {"vec": injected_vec}

    def wrapper(self, vec, k=10, *, build_if_cold=True):
        fired["count"] += 1
        assert self._exact_index.is_warm is True, (
            "the exact matrix must still be warm when the wrapper fires -- "
            "a cold index here would let build_if_cold rebuild vacuously"
        )
        self._feed_exact_index(str(injected_id), fed_vec_holder["vec"])
        return orig_exact_top_k(self, vec, k=k, build_if_cold=False)

    monkeypatch.setattr(MemoryStore, "exact_top_k", wrapper)

    wrapper_bundle_1 = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_AUTHORITY_PUBLISH_CUE, budget_tokens=1500,
    )
    assert str(injected_id) in [
        rid for rid, _s, _r in wrapper_bundle_1["merged_scores_reasons"]
    ], (
        "the mid-merge publish must reach the authority merge -- otherwise "
        "the boundary wrapper is not firing where expected"
    )

    wrapper_bundle_2 = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_AUTHORITY_PUBLISH_CUE, budget_tokens=1500,
    )
    for key in _COMPARABLE_BUNDLE_KEYS:
        assert wrapper_bundle_1[key] == wrapper_bundle_2[key], (
            f"two captures with the mid-merge publish installed diverged on "
            f"{key!r} -- the authority-merge boundary is not read-consistent"
        )
    assert fired["count"] == 2, (
        "the wrapper must fire exactly once per capture -- a count other "
        "than 2 after two captures means the publish landed somewhere "
        "other than the intended boundary"
    )

    _assert_golden(
        storage_driver, "trap_authority_merge_publish", "authority_publish_cue",
        wrapper_bundle_1, assignment,
    )

    fed_vec_holder["vec"] = (-np.asarray(injected_vec, dtype=np.float32)).tolist()
    negated_bundle = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_AUTHORITY_PUBLISH_CUE, budget_tokens=1500,
    )
    assert _any_artifact_differs(wrapper_bundle_1, negated_bundle), (
        "feeding a negated vector at the boundary produced IDENTICAL "
        "captures -- the injection channel is not used"
    )


_REPLAY_EDGE_FACTOR = 1.3
_REPLAY_CUE = "alice daily routine note 250"


def _seed_replay_corpus(store: MemoryStore, n: int, seed: int) -> None:
    dim = store.embed_dim
    rng = np.random.default_rng(seed)
    for i in range(n):
        rec = make_record(i, rng, dim, varied_tags=True, with_hv_payload=False)
        _stabilize_record(rec, i, namespace=7)
        store.insert(rec)
    flush_record_buffer(store)
    _build_synthetic_edges(store, n, _REPLAY_EDGE_FACTOR, seed)
    flush_edge_buffer(store)


@pytest.mark.parametrize(
    "n_records",
    [
        3000,
        pytest.param(8000, marks=pytest.mark.slow),
        pytest.param(15000, marks=pytest.mark.slow),
    ],
)
def test_corpus_replay_byte_parity(n_records, tmp_path, storage_driver):
    store = MemoryStore(path=tmp_path / "replay-store")
    _seed_replay_corpus(store, n_records, seed=_SEED + n_records)

    graph, assignment, rich_club = retrieve.build_runtime_graph(store)
    embedder = _DeterministicEmbedder(dim=store.embed_dim)

    bundle = _capture_recall(
        store=store, graph=graph, assignment=assignment, rich_club=rich_club,
        embedder=embedder, cue=_REPLAY_CUE, budget_tokens=1500,
    )
    assert bundle["rust_scorer_calls"] >= 1
    assert bundle["hits"], "the replay corpus cue must surface at least one hit"

    if n_records == 3000:
        _assert_golden(
            storage_driver, "corpus_replay", f"n{n_records}", bundle, assignment,
        )
    else:
        feed_bytes = _serialize_graph_feed(graph)
        reloaded_graph = _reload_graph_from_feed(feed_bytes)
        reloaded_bundle = _capture_recall(
            store=store, graph=reloaded_graph, assignment=assignment,
            rich_club=rich_club, embedder=embedder, cue=_REPLAY_CUE,
            budget_tokens=1500,
        )
        for key in _COMPARABLE_BUNDLE_KEYS:
            assert bundle[key] == reloaded_bundle[key], (
                f"replay at n={n_records}: snapshot/alternate-fed reader "
                f"diverged from the live reader on bundle field {key!r}"
            )

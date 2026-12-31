from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import numpy as np

_SRC_PATH = str(Path(__file__).resolve().parent.parent / "src")
_ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)
if _ROOT_PATH not in sys.path:
    sys.path.insert(0, _ROOT_PATH)

if TYPE_CHECKING:
    from iai_mcp.store import MemoryStore
    from iai_mcp.graph import MemoryGraph
    from iai_mcp.community import CommunityAssignment
    from iai_mcp.embed import Embedder


_ACTIVE_CORPUS_SQL = (
    "SELECT id, embedding FROM records"
    " WHERE tombstoned_at IS NULL"
    " AND COALESCE(embedding_pending, 0) = 0"
)


def oracle_top_k(store: "MemoryStore", cue_embedding: np.ndarray, k: int) -> list[UUID]:
    db = store.db

    with db._conn_lock:
        rows = db._conn.execute(_ACTIVE_CORPUS_SQL).fetchall()

    if not rows:
        return []

    ids: list[UUID] = []
    vec_list: list[np.ndarray] = []
    for row in rows:
        ids.append(UUID(row["id"]))
        v = np.frombuffer(row["embedding"], dtype=np.float32).copy()
        norm = float(np.linalg.norm(v))
        if norm > 0.0:
            v = v / norm
        vec_list.append(v)

    vecs = np.stack(vec_list)

    cue = cue_embedding.astype(np.float32)
    cue_norm = float(np.linalg.norm(cue))
    if cue_norm > 0.0:
        cue = cue / cue_norm

    sims = vecs @ cue
    effective_k = min(k, len(ids))
    top_indices = np.argsort(-sims)[:effective_k]
    return [ids[i] for i in top_indices]


SEMANTIC_HIT_EPS = 0.98


def semantic_equivalence_class(
    target_id: UUID,
    id_to_vec: "dict[UUID, np.ndarray]",
) -> "set[UUID]":
    target_vec = id_to_vec.get(target_id)
    if target_vec is None:
        return {target_id}
    target_bytes = target_vec.astype(np.float32).tobytes()
    cls: set[UUID] = set()
    for rid, v in id_to_vec.items():
        if v.astype(np.float32).tobytes() == target_bytes:
            cls.add(rid)
    cls.add(target_id)
    return cls


def is_semantic_hit(
    returned_ids: list[UUID],
    target_id: UUID,
    target_vec: "np.ndarray",
    id_to_vec: "dict[UUID, np.ndarray]",
    target_class: "set[UUID]",
    k: int,
    eps: float = SEMANTIC_HIT_EPS,
) -> bool:
    for rid in returned_ids[:k]:
        if rid == target_id or rid in target_class:
            return True
        v = id_to_vec.get(rid)
        if v is not None and float(np.dot(v, target_vec)) >= eps:
            return True
    return False


def class_cosine_rank(
    oracle_ids: list[UUID],
    target_class: "set[UUID]",
    not_found_rank: int,
) -> int:
    for rank, rid in enumerate(oracle_ids):
        if rid in target_class:
            return rank
    return not_found_rank


def recall_at_k(
    returned_ids: list[UUID],
    oracle_ids: list[UUID],
    k: int,
) -> float:
    denom = min(k, len(oracle_ids))
    if denom == 0:
        return 1.0
    returned_set = set(returned_ids[:k])
    oracle_set = set(oracle_ids[:k])
    return len(returned_set & oracle_set) / denom


def is_false_negative(
    returned_ids: list[UUID],
    oracle_ids: list[UUID],
    k: int,
) -> bool:
    if not oracle_ids:
        return False
    return oracle_ids[0] not in returned_ids[:k]


def mean_recall_at_k(
    pairs: list[tuple[list[UUID], list[UUID]]],
    k: int,
) -> float:
    if not pairs:
        return 1.0
    scores = [recall_at_k(ret, oracle, k) for ret, oracle in pairs]
    return float(np.mean(scores))


def false_negative_rate(
    pairs: list[tuple[list[UUID], list[UUID]]],
    k: int,
) -> float:
    if not pairs:
        return 0.0
    fn_count = sum(is_false_negative(ret, oracle, k) for ret, oracle in pairs)
    return fn_count / len(pairs)


class Archetype(str, Enum):
    COSINE_RANK_BEYOND_CUTOFF = "COSINE_RANK_BEYOND_CUTOFF"
    SPREAD_DISABLED_BY_PRIOR_LATENCY = "SPREAD_DISABLED_BY_PRIOR_LATENCY"
    EDGE_LESS_ISLAND = "EDGE_LESS_ISLAND"


@dataclass
class EvalCase:
    cue_text: str
    target_id: UUID
    archetype: Archetype


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0.0 else v


def _make_eval_record(
    vec: list[float],
    text: str,
    rng: np.random.Generator,
) -> "object":
    from iai_mcp.types import MemoryRecord

    raw = rng.integers(0, 2**32, size=4, dtype=np.uint64).tobytes()[:16]
    rec_id = UUID(bytes=raw)

    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=rec_id,
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=list(vec),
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


def _insert_raw(store: "MemoryStore", rec: "object") -> None:
    store.insert(rec)


def _flush(store: "MemoryStore") -> None:
    from iai_mcp.store import flush_record_buffer, flush_edge_buffer

    flush_record_buffer(store)
    flush_edge_buffer(store)


def _seed_beyond_edge(
    store: "MemoryStore",
    graph: "MemoryGraph",
    beyond_id: UUID,
    island_id: UUID,
    spread_id: UUID,
) -> None:
    from datetime import datetime, timezone

    db = store.db
    exclude = {str(beyond_id), str(island_id), str(spread_id)}

    with db._conn_lock:
        row = db._conn.execute(
            "SELECT embedding FROM records WHERE id=?", (str(beyond_id),)
        ).fetchone()
        if row is None:
            raise RuntimeError(
                f"beyond target row absent from store: {beyond_id}"
            )
        beyond_vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
        bn = float(np.linalg.norm(beyond_vec))
        if bn > 0.0:
            beyond_vec = beyond_vec / bn

        rows = db._conn.execute(
            "SELECT id, embedding FROM records"
            " WHERE tombstoned_at IS NULL AND COALESCE(embedding_pending, 0) = 0"
        ).fetchall()

    best_id: "str | None" = None
    best_cos = -1.0
    for r in rows:
        if r["id"] in exclude:
            continue
        v = np.frombuffer(r["embedding"], dtype=np.float32).copy()
        vn = float(np.linalg.norm(v))
        if vn > 0.0:
            v = v / vn
        cos = float(np.dot(beyond_vec, v))
        if cos > best_cos:
            best_cos = cos
            best_id = r["id"]

    if best_id is None:
        raise RuntimeError(
            "no non-archetype neighbour available to seed the beyond edge"
        )

    now_str = datetime.now(timezone.utc).isoformat()
    with db._conn_lock:
        db._conn.execute(
            "INSERT OR IGNORE INTO edges (src, dst, edge_type, weight, updated_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (str(beyond_id), best_id, "hebbian", best_cos, now_str),
        )


def build_eval_set(
    seed: int = 0,
    n_filler: int = 220,
    store_path: "Path | str | None" = None,
) -> "tuple[MemoryStore, MemoryGraph, CommunityAssignment, list[UUID], Embedder, list[EvalCase]]":
    from iai_mcp.pipeline import K_CANDIDATES
    from iai_mcp.retrieve import build_runtime_graph
    from iai_mcp.store import MemoryStore

    rng = np.random.default_rng(seed)

    import os as _os
    dim = int(_os.environ.get("IAI_MCP_EMBED_DIM", "384"))

    from bench.neural_map import _BenchEmbedder
    embedder = _BenchEmbedder(base_seed=seed, dim=dim)

    _tmpdir = None
    if store_path is None:
        _tmpdir = tempfile.TemporaryDirectory(prefix="iai-eval-")
        store_path = Path(_tmpdir.name)
    store = MemoryStore(path=Path(store_path))

    cue_text_beyond = "how does the gateway authenticate connections for alice"
    target_text_beyond = "session credential refresh cycle in the token store"

    cue_vec_beyond = np.array(embedder.embed(cue_text_beyond), dtype=np.float32)
    cue_norm = float(np.linalg.norm(cue_vec_beyond))
    if cue_norm > 0.0:
        cue_vec_beyond = cue_vec_beyond / cue_norm

    raw_target = _unit_vec(rng, dim)
    proj = float(np.dot(raw_target, cue_vec_beyond))
    target_vec_beyond = raw_target - proj * cue_vec_beyond
    tn = float(np.linalg.norm(target_vec_beyond))
    if tn > 0.0:
        target_vec_beyond = target_vec_beyond / tn
    beyond_rec = _make_eval_record(target_vec_beyond.tolist(), target_text_beyond, rng)
    beyond_target_id = beyond_rec.id
    _insert_raw(store, beyond_rec)

    for i in range(n_filler):
        alpha = 0.3 + 0.69 * float(rng.random())
        perp = _unit_vec(rng, dim)
        perp = perp - float(np.dot(perp, cue_vec_beyond)) * cue_vec_beyond
        pn = float(np.linalg.norm(perp))
        if pn > 0.0:
            perp = perp / pn
        beta = (1.0 - alpha ** 2) ** 0.5
        filler_vec = alpha * cue_vec_beyond + beta * perp
        fn_ = float(np.linalg.norm(filler_vec))
        if fn_ > 0.0:
            filler_vec = filler_vec / fn_
        filler_rec = _make_eval_record(
            filler_vec.tolist(),
            f"filler record for the index position {i}",
            rng,
        )
        _insert_raw(store, filler_rec)

    cue_text_island = cue_text_beyond
    target_text_island = "isolated quantum protocol negotiation record"

    raw_island = _unit_vec(rng, dim)
    raw_island = raw_island - float(np.dot(raw_island, cue_vec_beyond)) * cue_vec_beyond
    iln = float(np.linalg.norm(raw_island))
    if iln > 0.0:
        raw_island = raw_island / iln
    island_vec = raw_island

    island_rec = _make_eval_record(island_vec.tolist(), target_text_island, rng)
    island_target_id = island_rec.id
    _insert_raw(store, island_rec)

    cue_text_spread = cue_text_beyond
    target_text_spread = "degrade probe latency threshold boundary record"

    raw_spread = _unit_vec(rng, dim)
    raw_spread = raw_spread - float(np.dot(raw_spread, cue_vec_beyond)) * cue_vec_beyond
    srn = float(np.linalg.norm(raw_spread))
    if srn > 0.0:
        raw_spread = raw_spread / srn
    spread_target_vec = raw_spread

    spread_rec = _make_eval_record(spread_target_vec.tolist(), target_text_spread, rng)
    spread_target_id = spread_rec.id
    _insert_raw(store, spread_rec)

    _flush(store)
    graph, assignment, rich_club = build_runtime_graph(store)

    _seed_beyond_edge(store, graph, beyond_target_id, island_target_id, spread_target_id)
    from iai_mcp import runtime_graph_cache as _rgc
    _rgc.invalidate(store)
    graph, assignment, rich_club = build_runtime_graph(store)

    cue_emb_beyond = np.array(embedder.embed(cue_text_beyond), dtype=np.float32)
    oracle_beyond = oracle_top_k(store, cue_emb_beyond, k=K_CANDIDATES + 50)
    top_k_set = set(oracle_beyond[:K_CANDIDATES])

    if beyond_target_id in top_k_set:
        _extra = 0
        while beyond_target_id in top_k_set and _extra < 100:
            alpha = float(rng.uniform(0.5, 0.99))
            perp = _unit_vec(rng, dim)
            perp = perp - float(np.dot(perp, cue_vec_beyond)) * cue_vec_beyond
            pn = float(np.linalg.norm(perp))
            if pn > 0.0:
                perp = perp / pn
            beta = (1.0 - alpha ** 2) ** 0.5
            fv = alpha * cue_vec_beyond + beta * perp
            fn = float(np.linalg.norm(fv))
            if fn > 0.0:
                fv = fv / fn
            _insert_raw(store, _make_eval_record(fv.tolist(), f"extra filler {_extra}", rng))
            _extra += 1
        _flush(store)
        _rgc.invalidate(store)
        graph, assignment, rich_club = build_runtime_graph(store)
        oracle_beyond = oracle_top_k(store, cue_emb_beyond, k=K_CANDIDATES + 50)
        top_k_set = set(oracle_beyond[:K_CANDIDATES])

    island_neighbours = graph._adj.get(str(island_target_id), {})
    non_self = {n for n in island_neighbours if n != str(island_target_id)}

    cases: list[EvalCase] = [
        EvalCase(
            cue_text=cue_text_beyond,
            target_id=beyond_target_id,
            archetype=Archetype.COSINE_RANK_BEYOND_CUTOFF,
        ),
        EvalCase(
            cue_text=cue_text_island,
            target_id=island_target_id,
            archetype=Archetype.EDGE_LESS_ISLAND,
        ),
        EvalCase(
            cue_text=cue_text_spread,
            target_id=spread_target_id,
            archetype=Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY,
        ),
    ]

    return store, graph, assignment, rich_club, embedder, cases


def run_accuracy(
    store: "MemoryStore",
    graph: "MemoryGraph",
    assignment: "CommunityAssignment",
    rich_club: "list[UUID]",
    embedder: "Embedder",
    cases: "list[EvalCase]",
    k: int = 10,
) -> dict:
    import iai_mcp.pipeline as _pl
    from iai_mcp.pipeline import K_CANDIDATES

    recall_scores: list[float] = []
    fn_flags: list[bool] = []
    miss_counts: dict[str, int] = {
        Archetype.COSINE_RANK_BEYOND_CUTOFF: 0,
        Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY: 0,
        Archetype.EDGE_LESS_ISLAND: 0,
    }
    multi_label_overlap_count = 0
    unattributed = 0

    oracle_k = max(k, K_CANDIDATES + 50)

    for case in cases:
        is_spread_probe = (case.archetype == Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY)

        cue_emb = np.array(embedder.embed(case.cue_text), dtype=np.float32)

        oracle_ids = oracle_top_k(store, cue_emb, k=oracle_k)

        degrade_was_active = False
        if is_spread_probe:
            _prev_latency = _pl._last_recall_latency_ms
            _pl._last_recall_latency_ms = 2001.0

        try:
            resp = _pl.recall_for_response(
                store=store,
                graph=graph,
                assignment=assignment,
                rich_club=rich_club,
                embedder=embedder,
                cue=case.cue_text,
                session_id="accuracy_probe",
                budget_tokens=1500,
            )
        finally:
            if is_spread_probe:
                _pl._last_recall_latency_ms = _prev_latency

        returned_ids = [h.record_id for h in resp.hits]

        target_missed = case.target_id not in set(returned_ids[:k])
        case_recall = 0.0 if target_missed else 1.0

        recall_scores.append(case_recall)
        fn_flags.append(target_missed)

        if not target_missed:
            continue

        pred_degrade = degrade_was_active
        pred_island = _is_island(graph, case.target_id)
        pred_beyond = _oracle_rank_exceeds_cutoff(
            oracle_ids, case.target_id, K_CANDIDATES
        )

        n_predicates_matched = sum([pred_degrade, pred_island, pred_beyond])
        if n_predicates_matched > 1:
            multi_label_overlap_count += 1

        if pred_degrade:
            miss_counts[Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY] += 1
        elif pred_island:
            miss_counts[Archetype.EDGE_LESS_ISLAND] += 1
        elif pred_beyond:
            miss_counts[Archetype.COSINE_RANK_BEYOND_CUTOFF] += 1
        else:
            unattributed += 1

    _pl._last_recall_latency_ms = 0.0

    mean_recall = float(np.mean(recall_scores)) if recall_scores else 1.0
    fn_rate = sum(fn_flags) / len(fn_flags) if fn_flags else 0.0

    return {
        "recall_at_k": mean_recall,
        "false_negative_rate": fn_rate,
        "n_cues": len(cases),
        "miss_counts_by_archetype": dict(miss_counts),
        "multi_label_overlap_count": multi_label_overlap_count,
        "unattributed": unattributed,
    }


def _is_island(graph: "MemoryGraph", target_id: UUID) -> bool:
    neighbours = graph._adj.get(str(target_id), {})
    non_self = {n for n in neighbours if n != str(target_id)}
    return len(non_self) == 0


def _oracle_rank_exceeds_cutoff(
    oracle_ids: list[UUID],
    target_id: UUID,
    cutoff: int,
) -> bool:
    if len(oracle_ids) <= cutoff:
        return target_id not in set(oracle_ids)
    return target_id not in set(oracle_ids[:cutoff])


_INJECTION_SENTINEL_PREFIX = "__baseline_cue_vec__:"


class _VectorInjectionEmbedder:
    def __init__(self, wrapped: "Embedder") -> None:
        self._wrapped = wrapped
        self._registry: dict[str, list[float]] = {}
        self.DIM = getattr(wrapped, "DIM", getattr(wrapped, "DEFAULT_DIM", 384))
        self.DEFAULT_DIM = self.DIM
        self.DEFAULT_MODEL_KEY = getattr(wrapped, "DEFAULT_MODEL_KEY", "bench")

    def register(self, key: str, vec: list[float]) -> str:
        sentinel = f"{_INJECTION_SENTINEL_PREFIX}{key}"
        self._registry[sentinel] = vec
        return sentinel

    def embed(self, text: str) -> list[float]:
        if text in self._registry:
            return self._registry[text]
        if self._wrapped is None:
            raise RuntimeError(
                "synthetic-dim baseline attempted a real text embed; every "
                "cue must go through the sentinel registry"
            )
        return self._wrapped.embed(text)


class _inject_embedder_into_dispatch:
    _RECALL_STUB_ACTIVE_ENV = "IAI_MCP_TEST_RECALL_STUB_ACTIVE"

    def __init__(self, shim: "_VectorInjectionEmbedder") -> None:
        self._shim = shim
        self._orig = None

    def __enter__(self) -> "_inject_embedder_into_dispatch":
        import os

        import iai_mcp.embed as _emb
        self._emb_mod = _emb
        self._orig = _emb.embedder_for_store
        _emb.embedder_for_store = lambda _store, **_kwargs: self._shim
        os.environ[self._RECALL_STUB_ACTIVE_ENV] = "1"
        return self

    def __exit__(self, *_exc) -> None:
        import os

        if self._orig is not None:
            self._emb_mod.embedder_for_store = self._orig
            self._orig = None
        os.environ.pop(self._RECALL_STUB_ACTIVE_ENV, None)


def _dispatch_recall_ids(
    store: "MemoryStore",
    sentinel_cue: str,
    session_id: str,
) -> list[UUID]:
    from iai_mcp import core

    response = core.dispatch(
        store,
        "memory_recall",
        {"cue": sentinel_cue, "session_id": session_id},
    )
    return [UUID(h["record_id"]) for h in response.get("hits", [])]


def _perturb_vec(
    vec: np.ndarray,
    rng: "np.random.Generator",
    noise_fraction: float = 0.15,
) -> np.ndarray:
    dim = len(vec)
    noise = np.zeros(dim, dtype=np.float32)
    for _ in range(8):
        cand = rng.standard_normal(dim).astype(np.float32)
        cand = cand - float(np.dot(cand, vec)) * vec
        nn = float(np.linalg.norm(cand))
        if nn > 0.0:
            noise = cand / nn
            break
    else:
        if dim > 1:
            basis = np.zeros(dim, dtype=np.float32)
            axis = int(np.argmin(np.abs(vec)))
            basis[axis] = 1.0
            basis = basis - float(np.dot(basis, vec)) * vec
            bn = float(np.linalg.norm(basis))
            if bn > 0.0:
                noise = basis / bn

    perturbed = vec + noise_fraction * noise
    pn = float(np.linalg.norm(perturbed))
    result = (perturbed / pn).astype(np.float32) if pn > 0.0 else vec.astype(np.float32)
    if float(np.linalg.norm(noise)) > 0.0:
        assert float(np.dot(result, vec)) < 0.999, "perturbed cue collapsed onto source"
    return result


def _scan_active_corpus(
    store: "MemoryStore",
) -> "tuple[dict[UUID, np.ndarray], dict[UUID, int]]":
    db = store.db
    with db._conn_lock:
        rows = db._conn.execute(_ACTIVE_CORPUS_SQL).fetchall()

    id_to_vec: dict[UUID, np.ndarray] = {}
    bytes_count: dict[bytes, int] = {}
    id_bytes: dict[UUID, bytes] = {}
    for row in rows:
        uid = UUID(row["id"])
        v = np.frombuffer(row["embedding"], dtype=np.float32).copy()
        vn = float(np.linalg.norm(v))
        if vn > 0.0:
            v = v / vn
        id_to_vec[uid] = v
        b = v.astype(np.float32).tobytes()
        id_bytes[uid] = b
        bytes_count[b] = bytes_count.get(b, 0) + 1

    class_size = {uid: bytes_count[b] for uid, b in id_bytes.items()}
    return id_to_vec, class_size


def _sample_active_record_embeddings(
    store: "MemoryStore",
    n_samples: int,
    rng: "np.random.Generator",
    id_to_vec: "dict[UUID, np.ndarray] | None" = None,
    class_size: "dict[UUID, int] | None" = None,
    max_class_size: int = 1,
) -> "tuple[list[tuple[UUID, np.ndarray]], int]":
    if id_to_vec is None or class_size is None:
        id_to_vec, class_size = _scan_active_corpus(store)

    if not id_to_vec:
        return [], 0

    all_ids = list(id_to_vec.keys())
    unique_ids = [uid for uid in all_ids if class_size.get(uid, 1) <= max_class_size]
    duplicate_ids = [uid for uid in all_ids if class_size.get(uid, 1) > max_class_size]
    excluded_count = len(duplicate_ids)

    uniq_perm = list(range(len(unique_ids)))
    rng.shuffle(uniq_perm)
    ordered = [unique_ids[i] for i in uniq_perm]

    if len(ordered) < n_samples and duplicate_ids:
        dup_perm = list(range(len(duplicate_ids)))
        rng.shuffle(dup_perm)
        ordered.extend(duplicate_ids[i] for i in dup_perm)

    selected = ordered[: min(n_samples, len(ordered))]
    samples = [(uid, id_to_vec[uid]) for uid in selected]
    return samples, excluded_count


def _count_active_records(store: "MemoryStore") -> int:
    db = store.db
    with db._conn_lock:
        row = db._conn.execute(
            "SELECT COUNT(*) AS n FROM records"
            " WHERE tombstoned_at IS NULL"
            " AND COALESCE(embedding_pending, 0) = 0"
        ).fetchone()
    return int(row["n"]) if row else 0


def run_baseline(
    store_path: "Path | str",
    k: int = 10,
    n_samples: int = 300,
    seed: int = 42,
    out: "Path | str | None" = None,
) -> dict:
    from iai_mcp.embed import embedder_for_store
    from iai_mcp.hippo import AccessMode
    from iai_mcp.pipeline import K_CANDIDATES
    import iai_mcp.pipeline as _pl
    from iai_mcp.retrieve import build_runtime_graph
    from iai_mcp.store import MemoryStore

    store_path = Path(store_path)
    if not store_path.exists():
        raise FileNotFoundError(f"store_path does not exist: {store_path}")

    store = MemoryStore(
        path=store_path,
        access_mode=AccessMode.SHARED,
    )

    store.queue_reinforce = lambda *_a, **_kw: None  # type: ignore[method-assign]

    rng = np.random.default_rng(seed)

    corpus_size = _count_active_records(store)
    if corpus_size == 0:
        store.close()
        raise RuntimeError("Store has no active records — nothing to measure.")

    graph, assignment, rich_club = build_runtime_graph(store)

    try:
        real_embedder = embedder_for_store(store)
    except ValueError:
        real_embedder = None
    embedder = _VectorInjectionEmbedder(real_embedder)

    id_to_vec, class_size = _scan_active_corpus(store)

    samples, excluded_duplicate_targets = _sample_active_record_embeddings(
        store, n_samples, rng, id_to_vec=id_to_vec, class_size=class_size
    )
    if not samples:
        store.close()
        raise RuntimeError("No active records could be sampled.")

    oracle_depth = max(k, K_CANDIDATES + 100)

    recall_scores: list[float] = []
    exact_recall_scores: list[float] = []
    fn_flags: list[bool] = []
    cosine_ranks: list[int] = []
    not_found_count = 0
    latency_ms_list: list[float] = []
    degrade_fire_count = 0
    island_count = 0
    miss_counts: dict[str, int] = {
        Archetype.COSINE_RANK_BEYOND_CUTOFF: 0,
        Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY: 0,
        Archetype.EDGE_LESS_ISLAND: 0,
    }
    multi_label_overlap_count = 0
    unattributed = 0

    _NOT_FOUND_RANK = oracle_depth

    with _inject_embedder_into_dispatch(embedder):
        _pl._last_recall_latency_ms = 0.0
        _warm_id, _warm_vec = samples[0]
        _warm_cue = _perturb_vec(_warm_vec, rng, noise_fraction=0.15)
        _warm_sentinel = embedder.register(
            f"__warmup__{_warm_id}", _warm_cue.tolist()
        )
        _dispatch_recall_ids(store, _warm_sentinel, session_id="baseline_warmup")

        for target_id, target_vec in samples:
            _pl._last_recall_latency_ms = 0.0

            pred_degrade = False

            cue_vec = _perturb_vec(target_vec, rng, noise_fraction=0.15)

            sentinel = embedder.register(str(target_id), cue_vec.tolist())

            oracle_ids = oracle_top_k(store, cue_vec, k=oracle_depth)

            target_class = semantic_equivalence_class(target_id, id_to_vec)

            target_rank = class_cosine_rank(
                oracle_ids, target_class, _NOT_FOUND_RANK
            )
            if target_rank == _NOT_FOUND_RANK:
                not_found_count += 1
            else:
                cosine_ranks.append(target_rank)

            is_island_target = _is_island(graph, target_id)
            if is_island_target:
                island_count += 1

            t0 = time.perf_counter()
            returned_ids = _dispatch_recall_ids(
                store, sentinel, session_id="baseline_probe"
            )
            call_ms = (time.perf_counter() - t0) * 1000.0
            latency_ms_list.append(call_ms)

            if _pl._last_recall_latency_ms > 2000.0:
                degrade_fire_count += 1

            semantic_hit = is_semantic_hit(
                returned_ids, target_id, target_vec, id_to_vec, target_class, k
            )
            target_missed = not semantic_hit
            recall_scores.append(1.0 if semantic_hit else 0.0)
            exact_hit = target_id in set(returned_ids[:k])
            exact_recall_scores.append(1.0 if exact_hit else 0.0)
            fn_flags.append(target_missed)

            if not target_missed:
                continue

            pred_island = is_island_target
            pred_beyond = (
                target_rank == _NOT_FOUND_RANK or target_rank >= K_CANDIDATES
            )

            n_matched = sum([pred_degrade, pred_island, pred_beyond])
            if n_matched > 1:
                multi_label_overlap_count += 1

            if pred_degrade:
                miss_counts[Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY] += 1
            elif pred_island:
                miss_counts[Archetype.EDGE_LESS_ISLAND] += 1
            elif pred_beyond:
                miss_counts[Archetype.COSINE_RANK_BEYOND_CUTOFF] += 1
            else:
                unattributed += 1

    _pl._last_recall_latency_ms = 0.0

    store.close()

    n = len(recall_scores)
    mean_recall = float(np.mean(recall_scores)) if recall_scores else 1.0
    mean_recall_exact = float(np.mean(exact_recall_scores)) if exact_recall_scores else 1.0
    fn_rate = float(sum(fn_flags) / n) if n else 0.0
    degrade_rate = float(degrade_fire_count / n) if n else 0.0
    island_rate = float(island_count / n) if n else 0.0

    from bench.neural_map import _percentile as _pct
    p50_ms = _pct(latency_ms_list, 0.50)
    p95_ms = _pct(latency_ms_list, 0.95)

    if cosine_ranks:
        rank_pct = {
            "p50": int(_pct(cosine_ranks, 0.50)),
            "p90": int(_pct(cosine_ranks, 0.90)),
            "p95": int(_pct(cosine_ranks, 0.95)),
            "p99": int(_pct(cosine_ranks, 0.99)),
        }
    else:
        rank_pct = {"p50": -1, "p90": -1, "p95": -1, "p99": -1}

    import os as _os
    driver = _os.environ.get("LILLI_STORAGE_DRIVER", "hippo")

    result: dict = {
        "n_cues": n,
        "recall_at_k": round(mean_recall, 6),
        "recall_at_k_exact": round(mean_recall_exact, 6),
        "false_negative_rate": round(fn_rate, 6),
        "k": k,
        "seed": seed,
        "corpus_size": corpus_size,
        "driver": driver,
        "cue_derivation_method": "vector_perturbed_from_stored_embedding",
        "semantic_hit_eps": SEMANTIC_HIT_EPS,
        "excluded_duplicate_targets": excluded_duplicate_targets,
        "miss_counts_by_archetype": {
            Archetype.COSINE_RANK_BEYOND_CUTOFF: miss_counts[Archetype.COSINE_RANK_BEYOND_CUTOFF],
            Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY: miss_counts[Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY],
            Archetype.EDGE_LESS_ISLAND: miss_counts[Archetype.EDGE_LESS_ISLAND],
        },
        "multi_label_overlap_count": multi_label_overlap_count,
        "unattributed": unattributed,
        "cosine_rank_percentiles": rank_pct,
        "cosine_rank_not_found": not_found_count,
        "degrade_fire_rate": round(degrade_rate, 6),
        "island_rate": round(island_rate, 6),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
    }

    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result


def _parse_baseline_args(argv: "list[str] | None" = None) -> "argparse.Namespace":
    parser = argparse.ArgumentParser(
        prog="bench.recall_accuracy",
        description=(
            "Measure current production recall@k on an isolated store copy via "
            "the memory_recall dispatch path. Builds only the derived ANN index; "
            "never mutates the corpus. "
            "Run against an isolated snapshot copy, never the live production store."
        ),
    )
    parser.add_argument(
        "--store-path",
        dest="store_path",
        required=True,
        help="Path to the isolated store copy to measure.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Rank cutoff for recall@k (default: 10).",
    )
    parser.add_argument(
        "--n-samples",
        dest="n_samples",
        type=int,
        default=300,
        help="Number of records to sample as evaluation targets (default: 300).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for deterministic sampling and perturbation (default: 42).",
    )
    parser.add_argument(
        "--out",
        dest="out",
        default=None,
        help="Optional path to write the JSON summary (also printed to stdout).",
    )
    return parser.parse_args(argv)


def _install_baseline_noop_keyring() -> None:
    try:
        import keyring
        from keyring.backend import KeyringBackend

        if getattr(keyring.get_keyring(), "_iai_bench_noop", False):
            return

        class _BenchNoOpKeyring(KeyringBackend):
            priority = 99
            _iai_bench_noop = True
            _kv: dict[tuple[str, str], str] = {}

            def get_password(self, s: str, u: str) -> "str | None":
                return self._kv.get((s, u))

            def set_password(self, s: str, u: str, p: str) -> None:
                self._kv[(s, u)] = p

            def delete_password(self, s: str, u: str) -> None:
                self._kv.pop((s, u), None)

        keyring.set_keyring(_BenchNoOpKeyring())
    except Exception:
        pass


if __name__ == "__main__":
    _install_baseline_noop_keyring()
    _args = _parse_baseline_args()
    os.environ["IAI_MCP_STORE"] = str(_args.store_path)
    _result = run_baseline(
        store_path=_args.store_path,
        k=_args.k,
        n_samples=_args.n_samples,
        seed=_args.seed,
        out=_args.out,
    )
    print(json.dumps(_result, indent=2))

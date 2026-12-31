from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from iai_mcp.graph import MemoryGraph
from iai_mcp.store import MemoryStore, flush_record_buffer
from iai_mcp.store._rank_index import rank_index_for
from iai_mcp.types import MemoryRecord

_DIM = 16
_PENDING_TOKEN = "quirkalphamarker"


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


def _unit_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.random(_DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _make_rec(rid: UUID, surface: str, embedding: list[float]) -> MemoryRecord:
    ts = datetime.now(timezone.utc)
    return MemoryRecord(
        id=rid,
        tier="episodic",
        literal_surface=surface,
        aaak_index="",
        embedding=embedding,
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
        tags=["t"],
        language="en",
    )


def _build_corpus(store: MemoryStore) -> dict[str, UUID]:
    ids = {"normal_1": uuid4(), "normal_2": uuid4(), "normal_3": uuid4()}
    store.insert(_make_rec(ids["normal_1"], "alpha filler record", _unit_vec(1)))
    store.insert(_make_rec(ids["normal_2"], "beta filler record", _unit_vec(2)))
    store.insert(_make_rec(ids["normal_3"], "gamma filler record", _unit_vec(3)))
    flush_record_buffer(store)

    pending_id = uuid4()
    now = datetime.now(timezone.utc).isoformat()
    store.insert_pending(
        record_id=str(pending_id),
        tier="episodic",
        literal_surface=f"a {_PENDING_TOKEN} pending row",
        tags_json="[]",
        provenance_json="[]",
        created_at=now,
        updated_at=now,
    )
    ids["pending"] = pending_id
    return ids


def _build_corpus_wide_graph(store: MemoryStore) -> MemoryGraph:
    graph = MemoryGraph()
    ids: list[UUID] = []
    for row in store.iter_record_columns(
        ["id"],
        batch_size=2048,
        where="tombstoned_at IS NULL AND COALESCE(embedding_pending, 0) = 0",
    ):
        try:
            ids.append(UUID(str(row["id"])))
        except (TypeError, ValueError):
            continue
    if not ids:
        return graph
    batch = store.get_batch(ids)
    for rid, rec in batch.items():
        payload = {
            "embedding": list(rec.embedding or []),
            "surface": rec.literal_surface or "",
            "centrality": float(rec.centrality or 0.0),
            "tier": rec.tier,
            "tags": list(rec.tags or []),
            "aaak_index": rec.aaak_index or "",
            "created_at": rec.created_at.isoformat() if rec.created_at else "",
            "stability": float(rec.stability or 0.0),
        }
        graph.add_node(rid, community_id=None, embedding=payload["embedding"])
        graph.set_node_payload(rid, payload)
    return graph


@pytest.fixture
def _store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(path=tmp_path / "store")


def test_pending_row_in_lexical_out_of_cosine(_store: MemoryStore):
    ids = _build_corpus(_store)
    graph = _build_corpus_wide_graph(_store)
    handle = rank_index_for(_store)

    generation, rust_ids, matrix, _degree, postings = handle.snapshot(
        tokens=[_PENDING_TOKEN]
    )
    assert generation >= 0

    pending_int = ids["pending"].int
    assert pending_int in rust_ids, "the pending row must be resident in the Rust index"

    pending_flags = handle._index.pending()
    assert pending_flags[pending_int] is True, "the fed pending row must carry pending=True"
    for other_id, other_flag in pending_flags.items():
        if other_id != pending_int:
            assert other_flag is False, (
                f"a non-pending resident id {other_id} must not be marked pending"
            )

    slot = rust_ids.index(pending_int)
    assert np.allclose(matrix[slot], 0.0), (
        "a pending row must be resident with a zero vector, matching the "
        "zero embedding blob its own DB row already carries"
    )

    token_postings = postings.get(_PENDING_TOKEN, {})
    assert pending_int in token_postings, (
        "a pending row's surface tokens must participate in postings/BM25 "
        "candidate inclusion, matching today's LexicalIndex"
    )

    assert str(ids["pending"]) not in graph._node_payload


def test_membership_matches_lexical_index(_store: MemoryStore):
    ids = _build_corpus(_store)
    graph = _build_corpus_wide_graph(_store)
    handle = rank_index_for(_store)

    _generation, rust_ids, _matrix, _degree, _postings = handle.snapshot(tokens=[])
    rust_membership = {str(UUID(int=i)) for i in rust_ids}

    _store.lexical_search("irrelevant probe query", k=1)
    idx = getattr(_store, "_lexical_idx", None)
    assert idx is not None, "lexical_search must build the LexicalIndex"
    lexical_membership = set(idx._doc_len.keys())

    assert rust_membership == lexical_membership, (
        "the resident Rust index's lexical membership must match today's "
        "LexicalIndex membership exactly over a corpus-wide build -- the "
        "precondition for a future LexicalIndex retirement to be "
        "membership-exact rather than a behavior change"
    )
    assert str(ids["pending"]) in rust_membership
    assert str(ids["pending"]) in lexical_membership
    for key in ("normal_1", "normal_2", "normal_3"):
        assert str(ids[key]) in rust_membership
        assert str(ids[key]) in lexical_membership

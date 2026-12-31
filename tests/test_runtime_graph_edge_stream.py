from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from iai_mcp import retrieve
from iai_mcp.hippo._table import HippoTable
from iai_mcp.store import MemoryStore
from iai_mcp.store._buffers import flush_edge_buffer, flush_record_buffer
from iai_mcp.types import MemoryRecord


_EMBED_DIM = 32


@pytest.fixture(autouse=True)
def _small_embed_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAI_MCP_EMBED_DIM", str(_EMBED_DIM))


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(path=tmp_path / "store")


def _make_rec(seed: int) -> MemoryRecord:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(_EMBED_DIM).astype(np.float32)
    vec /= np.linalg.norm(vec)
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=f"edge stream fixture record {seed}",
        aaak_index="",
        embedding=vec.tolist(),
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


def _flush(store: MemoryStore) -> None:
    flush_record_buffer(store)
    flush_edge_buffer(store)


def _seed_store_with_edges(store: MemoryStore, n: int = 40) -> list[UUID]:
    ids: list[UUID] = []
    for i in range(n):
        rec = _make_rec(i)
        store.insert(rec)
        ids.append(rec.id)
    _flush(store)

    backbone = [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]
    store.boost_edges(backbone, delta=1.0, edge_type="hebbian")

    rng = np.random.default_rng(99)
    chord_pairs: list[tuple[UUID, UUID]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for i in range(len(backbone)):
        seen_pairs.add(tuple(sorted((str(backbone[i][0]), str(backbone[i][1])))))
    while len(chord_pairs) < 8:
        a, b = int(rng.integers(0, n)), int(rng.integers(0, n))
        if a == b:
            continue
        key = tuple(sorted((str(ids[a]), str(ids[b]))))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        chord_pairs.append((ids[a], ids[b]))
    store.boost_edges(chord_pairs, delta=2.0, edge_type="hebbian")

    for a_idx, b_idx in [(0, 5), (2, 9), (3, 11)]:
        store.add_contradicts_edge(ids[a_idx], ids[b_idx])

    cons_pairs: list[tuple[UUID, UUID]] = [
        (ids[1], ids[20]),
        (ids[4], ids[25]),
        (ids[6], ids[30]),
    ]
    store.boost_edges(cons_pairs, delta=1.5, edge_type="consolidated_from")

    _flush(store)
    return ids


def _norm_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _pandas_reference_edges(store: MemoryStore) -> list[tuple[str, str, str, float]]:
    edges_df = store.db.open_table("edges").to_pandas()
    ref: list[tuple[str, str, str, float]] = []
    for _, row in edges_df.iterrows():
        a, b = _norm_pair(str(row["src"]), str(row["dst"]))
        ref.append((a, b, str(row["edge_type"]), float(row["weight"])))
    return sorted(ref)


def _graph_edges(graph) -> list[tuple[str, str, str, float]]:
    out: list[tuple[str, str, str, float]] = []
    for u_label, neighbors in graph._adj.items():
        for v_label, attrs in neighbors.items():
            if u_label <= v_label and attrs:
                out.append(
                    (u_label, v_label, str(attrs.get("edge_type")), float(attrs.get("weight", 1.0)))
                )
    return sorted(out)


def test_edge_stream_no_pandas_materialization(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_store_with_edges(store)

    called_tables: list[str] = []
    original_to_pandas = HippoTable.to_pandas

    def _spy_to_pandas(self):
        called_tables.append(self._name)
        return original_to_pandas(self)

    monkeypatch.setattr(HippoTable, "to_pandas", _spy_to_pandas)

    retrieve.build_runtime_graph(store)

    assert "edges" not in called_tables, (
        "build_runtime_graph must not call HippoTable.to_pandas for the "
        f"edges table; observed to_pandas calls: {called_tables}"
    )


def test_edge_stream_equivalence(store: MemoryStore) -> None:
    _seed_store_with_edges(store)

    reference = _pandas_reference_edges(store)
    assert reference, "fixture must seed at least one edge"

    graph, _assignment, _rich_club = retrieve.build_runtime_graph(store)

    built = _graph_edges(graph)
    assert built == reference, (
        "build_runtime_graph's edge set diverges from the pandas reference:\n"
        f"reference-only: {sorted(set(reference) - set(built))}\n"
        f"built-only: {sorted(set(built) - set(reference))}"
    )


def test_edge_stream_empty_edges_table(store: MemoryStore) -> None:
    for i in range(5):
        store.insert(_make_rec(i))
    _flush(store)

    graph, _assignment, _rich_club = retrieve.build_runtime_graph(store)

    assert _graph_edges(graph) == []

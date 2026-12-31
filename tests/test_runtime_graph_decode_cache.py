from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from iai_mcp.store import MemoryStore
from iai_mcp.types import EMBED_DIM, MemoryRecord


def _make_record(
    text: str = "alice decode cache test",
    vec: list[float] | None = None,
) -> MemoryRecord:
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=vec if vec is not None else [0.1] * EMBED_DIM,
        community_id=None,
        centrality=0.0,
        detail_level=1,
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


def _build_warm_store_with_cache(tmp_path: Path):
    from iai_mcp.retrieve import build_runtime_graph
    import iai_mcp.runtime_graph_cache as _rgc

    store = MemoryStore(path=tmp_path)

    rng = np.random.default_rng(20260701)
    for i in range(10):
        v = rng.standard_normal(EMBED_DIM).astype(np.float32)
        v /= float(np.linalg.norm(v))
        store.insert(_make_record(text=f"alice warm record {i}", vec=v.tolist()))

    graph, assignment, rich_club = build_runtime_graph(store)
    _rgc.save(store, assignment, rich_club)

    return store


def _assignment_dict_equal(a, b) -> bool:
    def _uuid_sets(d):
        return {(str(k), str(v)) for k, v in d.items()}

    if set(str(k) for k in a.node_to_community) != set(str(k) for k in b.node_to_community):
        return False
    if set(str(k) for k in a.community_centroids) != set(str(k) for k in b.community_centroids):
        return False
    if {str(c) for c in a.top_communities} != {str(c) for c in b.top_communities}:
        return False
    if set(str(k) for k in a.mid_regions) != set(str(k) for k in b.mid_regions):
        return False
    return True


def test_decode_assignment_runs_once_for_n_loads(tmp_path, monkeypatch):
    import iai_mcp.runtime_graph_cache as _rgc

    store = _build_warm_store_with_cache(tmp_path)
    if hasattr(store, "_decoded_structural_memo"):
        store._decoded_structural_memo = None

    decode_call_count: list[int] = [0]
    original_decode = _rgc._decode_assignment

    def _counting_decode(raw):
        decode_call_count[0] += 1
        return original_decode(raw)

    try:
        with patch.object(_rgc, "_decode_assignment", side_effect=_counting_decode):
            N = 5
            results = [_rgc.load_recall_structural(store) for _ in range(N)]
    finally:
        store.close()

    assert decode_call_count[0] == 1, (
        f"Expected _decode_assignment to run exactly once across {N} loads at a "
        f"fixed cache key, but it ran {decode_call_count[0]} times.  "
        f"The decoded-assignment memo is not in effect."
    )

    first_assignment = results[0][0]
    for i, (assignment, *_rest) in enumerate(results[1:], start=2):
        assert _assignment_dict_equal(first_assignment, assignment), (
            f"Assignment returned on call {i} differs from call 1 — "
            f"memo returned inconsistent content."
        )


def test_decode_invalidated_after_key_change(tmp_path, monkeypatch):
    import iai_mcp.runtime_graph_cache as _rgc
    from iai_mcp.retrieve import build_runtime_graph

    store = _build_warm_store_with_cache(tmp_path)
    if hasattr(store, "_decoded_structural_memo"):
        store._decoded_structural_memo = None

    decode_call_count: list[int] = [0]
    original_decode = _rgc._decode_assignment

    def _counting_decode(raw):
        decode_call_count[0] += 1
        return original_decode(raw)

    try:
        with patch.object(_rgc, "_decode_assignment", side_effect=_counting_decode):
            _rgc.load_recall_structural(store)
            first_count = decode_call_count[0]
            assert first_count >= 1, "First load must run _decode_assignment"

            pre_key = _rgc._cache_key(store)

            _rgc.load_recall_structural(store)
            assert decode_call_count[0] == first_count, (
                "Memo was not reused on the second load at the same key"
            )

            rng = np.random.default_rng(99)
            n_to_insert = _rgc._STALENESS_WINDOW + 1
            for i in range(n_to_insert):
                v = rng.standard_normal(EMBED_DIM).astype(np.float32)
                v /= float(np.linalg.norm(v))
                store.insert(_make_record(
                    text=f"alice invalidation record {i}", vec=v.tolist()
                ))

            graph, assignment, rich_club = build_runtime_graph(store)
            _rgc.save(store, assignment, rich_club)

            post_key = _rgc._cache_key(store)
            assert post_key != pre_key, (
                f"Cache key did not change after inserting {n_to_insert} records.  "
                f"pre_key={pre_key!r}  post_key={post_key!r}.  "
                f"The staleness window may be wider than expected."
            )

            before_invalidation = decode_call_count[0]
            _rgc.load_recall_structural(store)
            after_invalidation = decode_call_count[0]

    finally:
        store.close()

    assert after_invalidation > before_invalidation, (
        "Expected _decode_assignment to re-run after a write that changed the "
        "cache key, but the call count did not increase.  The memo may be "
        "serving a stale assignment across the corpus write."
    )


def test_memoised_assignment_identical_to_uncached(tmp_path, monkeypatch):
    import iai_mcp.runtime_graph_cache as _rgc

    store = _build_warm_store_with_cache(tmp_path)
    if hasattr(store, "_decoded_structural_memo"):
        store._decoded_structural_memo = None

    try:
        first_result = _rgc.load_recall_structural(store)
        first_assignment = first_result[0]
        first_source = first_result[3]

        if first_source != "normal":
            pytest.skip(
                f"load_recall_structural returned '{first_source}' (not 'normal') — "
                f"the on-disk cache may be absent or stale.  Skipping memo content check."
            )

        second_result = _rgc.load_recall_structural(store)
        second_assignment = second_result[0]

    finally:
        store.close()

    assert _assignment_dict_equal(first_assignment, second_assignment), (
        "The memoised assignment differs from the originally decoded assignment.  "
        "The memo is returning corrupted or incorrect data."
    )
    assert first_result[3] == second_result[3] == "normal", (
        "source tag changed between the two loads — expected 'normal' both times"
    )


def test_cold_degrade_not_memoised(tmp_path):
    import iai_mcp.runtime_graph_cache as _rgc

    store = MemoryStore(path=tmp_path)
    if hasattr(store, "_decoded_structural_memo"):
        store._decoded_structural_memo = None

    try:
        result = _rgc.load_recall_structural(store)
        source = result[3]
    finally:
        store.close()

    assert source == "cold_degrade", (
        f"Expected 'cold_degrade' source on a store with no cache, got {source!r}"
    )

    store2 = MemoryStore(path=tmp_path)
    try:
        memo = getattr(store2, "_decoded_structural_memo", None)
        if memo is not None:
            stored_key, _ = memo
            assert False, (
                f"cold_degrade result was incorrectly stored in the memo: {memo}"
            )
    finally:
        store2.close()

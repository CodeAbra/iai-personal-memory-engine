from __future__ import annotations

import os
from datetime import datetime, timezone
from uuid import UUID, uuid4

import numpy as np
import pytest

_DIM = 16


@pytest.fixture(autouse=True)
def _small_embed_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAI_MCP_EMBED_DIM", str(_DIM))


from iai_mcp.store import MemoryStore  # noqa: E402
from iai_mcp.types import MemoryRecord  # noqa: E402

from bench.recall_accuracy import (  # noqa: E402
    false_negative_rate,
    is_false_negative,
    mean_recall_at_k,
    oracle_top_k,
    recall_at_k,
)


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(_DIM).astype(np.float32)
    norm = np.linalg.norm(v)
    if norm > 0:
        v = v / norm
    return v


def _make_record(vec: np.ndarray) -> MemoryRecord:
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface="fixture record for alice",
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


def _seed_store(
    tmp_path, n: int, seed: int = 42
) -> tuple[MemoryStore, list[MemoryRecord], np.random.Generator]:
    rng = np.random.default_rng(seed)
    store = MemoryStore(path=tmp_path)
    records: list[MemoryRecord] = []
    for _ in range(n):
        rec = _make_record(_unit_vec(rng))
        store.insert(rec)
        records.append(rec)
    return store, records, rng


class TestOracleTopK:
    def test_top1_is_exact_match(self, tmp_path):
        store, records, rng = _seed_store(tmp_path, 40)
        try:
            first_rec = records[0]
            cue = np.array(first_rec.embedding, dtype=np.float32)

            result = oracle_top_k(store, cue, k=1)
            assert len(result) == 1
            assert result[0] == first_rec.id
        finally:
            store.close()

    def test_deterministic_across_calls(self, tmp_path):
        store, records, rng = _seed_store(tmp_path, 40)
        try:
            cue = _unit_vec(rng)
            result_a = oracle_top_k(store, cue, k=10)
            result_b = oracle_top_k(store, cue, k=10)
            assert result_a == result_b
        finally:
            store.close()

    def test_side_effect_free(self, tmp_path):
        store, records, rng = _seed_store(tmp_path, 40)
        try:
            count_before = store.active_records_count()
            cue = _unit_vec(rng)
            oracle_top_k(store, cue, k=10)
            count_after = store.active_records_count()
            assert count_before == count_after
        finally:
            store.close()

    def test_empty_corpus_returns_empty(self, tmp_path):
        store = MemoryStore(path=tmp_path)
        try:
            cue = _unit_vec(np.random.default_rng(0))
            result = oracle_top_k(store, cue, k=5)
            assert result == []
        finally:
            store.close()

    def test_k_larger_than_n_returns_all(self, tmp_path):
        store, records, rng = _seed_store(tmp_path, 10)
        try:
            cue = _unit_vec(rng)
            result = oracle_top_k(store, cue, k=1000)
            assert len(result) == 10
            inserted_ids = {r.id for r in records}
            assert set(result) == inserted_ids
        finally:
            store.close()

    def test_results_keyed_by_uuid(self, tmp_path):
        store, records, rng = _seed_store(tmp_path, 20)
        try:
            cue = _unit_vec(rng)
            result = oracle_top_k(store, cue, k=5)
            for rid in result:
                assert isinstance(rid, UUID), f"expected UUID, got {type(rid)}"
        finally:
            store.close()

    def test_exact_cosine_rank_order(self, tmp_path):
        n = 40
        seed = 99
        rng = np.random.default_rng(seed)
        store = MemoryStore(path=tmp_path)
        records: list[MemoryRecord] = []
        vecs: list[np.ndarray] = []
        try:
            for _ in range(n):
                v = _unit_vec(rng)
                rec = _make_record(v)
                store.insert(rec)
                records.append(rec)
                vecs.append(v)

            cue = _unit_vec(rng)
            k = 10

            mat = np.stack(vecs)
            sims = mat @ cue
            ref_order = np.argsort(-sims)[:k]
            ref_ids = [records[i].id for i in ref_order]

            oracle_result = oracle_top_k(store, cue, k=k)
            assert oracle_result == ref_ids, (
                "Oracle order does not match independent exact-cosine reference"
            )
        finally:
            store.close()


class TestRecallAtK:
    def test_perfect_match_scores_one(self):
        ids = [uuid4() for _ in range(5)]
        assert recall_at_k(ids, ids, k=5) == pytest.approx(1.0)

    def test_zero_overlap_scores_zero(self):
        oracle = [uuid4() for _ in range(5)]
        returned = [uuid4() for _ in range(5)]
        assert recall_at_k(returned, oracle, k=5) == pytest.approx(0.0)

    def test_partial_overlap(self):
        ids = [uuid4() for _ in range(6)]
        oracle = ids[:4]
        returned = [ids[0], ids[1], uuid4(), uuid4()]
        assert recall_at_k(returned, oracle, k=4) == pytest.approx(0.5)

    def test_empty_oracle_returns_one(self):
        assert recall_at_k([uuid4()], [], k=5) == pytest.approx(1.0)

    def test_k_truncates_returned(self):
        ids = [uuid4() for _ in range(6)]
        oracle = [ids[4]]
        returned = [uuid4(), uuid4(), uuid4(), uuid4(), ids[4], ids[4]]
        assert recall_at_k(returned, oracle, k=5) == pytest.approx(1.0)
        assert recall_at_k(returned, oracle, k=4) == pytest.approx(0.0)


class TestIsFalseNegative:
    def test_top1_present_not_fn(self):
        oracle = [uuid4() for _ in range(3)]
        returned = [oracle[0], uuid4()]
        assert is_false_negative(returned, oracle, k=2) is False

    def test_top1_absent_is_fn(self):
        top1 = uuid4()
        oracle = [top1, uuid4(), uuid4()]
        returned = [oracle[1], oracle[2]]
        assert is_false_negative(returned, oracle, k=2) is True

    def test_empty_oracle_not_fn(self):
        assert is_false_negative([uuid4()], [], k=5) is False

    def test_top1_present_at_boundary(self):
        ids = [uuid4() for _ in range(5)]
        oracle = ids
        returned = [ids[4], ids[3], ids[2], ids[1], ids[0]]
        assert is_false_negative(returned, oracle, k=5) is False


class TestAggregateMetrics:
    def _pairs(self):
        a = [uuid4() for _ in range(3)]
        b = [uuid4() for _ in range(3)]
        miss_oracle = [uuid4() for _ in range(3)]
        miss_returned = [uuid4() for _ in range(3)]
        return [
            (a, a),
            (b, b),
            (miss_returned, miss_oracle),
        ]

    def test_mean_recall_at_k(self):
        pairs = self._pairs()
        val = mean_recall_at_k(pairs, k=3)
        assert val == pytest.approx(2.0 / 3.0, abs=1e-9)

    def test_false_negative_rate(self):
        pairs = self._pairs()
        val = false_negative_rate(pairs, k=3)
        assert val == pytest.approx(1.0 / 3.0, abs=1e-9)

    def test_all_perfect_zero_fn_rate(self):
        ids = [uuid4() for _ in range(5)]
        pairs = [(ids, ids)] * 4
        assert false_negative_rate(pairs, k=5) == pytest.approx(0.0)

    def test_empty_pairs_returns_one_and_zero(self):
        assert mean_recall_at_k([], k=5) == pytest.approx(1.0)
        assert false_negative_rate([], k=5) == pytest.approx(0.0)

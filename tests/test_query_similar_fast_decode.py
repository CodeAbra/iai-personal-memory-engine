from __future__ import annotations

import sys
from dataclasses import fields
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_store import _make

from iai_mcp.store import MemoryStore
from iai_mcp.types import EMBED_DIM

_DRIVER_PARAMS = [
    pytest.param("stdlib", id="stdlib"),
    pytest.param("lilli", id="lilli"),
]


@pytest.fixture(autouse=True)
def _crypto_passphrase(monkeypatch):
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test-passphrase-not-secret")
    yield


@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch):
    import keyring as _keyring

    fake: dict = {}
    monkeypatch.setattr(_keyring, "get_password", lambda s, u: fake.get((s, u)))
    monkeypatch.setattr(_keyring, "set_password", lambda s, u, p: fake.__setitem__((s, u), p))
    monkeypatch.setattr(_keyring, "delete_password", lambda s, u: fake.pop((s, u), None))
    yield fake


def _set_driver(monkeypatch: pytest.MonkeyPatch, driver: str) -> None:
    if driver == "stdlib":
        monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)
    else:
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", driver)


def _unit_vec(seed: int, dim: int = EMBED_DIM) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _nudge(base: list[float], seed: int, strength: float = 0.05) -> list[float]:
    rng = np.random.default_rng(seed)
    b = np.array(base, dtype=np.float32)
    noise = rng.standard_normal(len(base)).astype(np.float32)
    noise -= float(np.dot(noise, b)) * b
    noise_norm = float(np.linalg.norm(noise))
    if noise_norm > 1e-8:
        noise /= noise_norm
    v = (1 - strength) * b + strength * noise
    v /= float(np.linalg.norm(v))
    return v.tolist()


def _record_fields_equal(a, b) -> bool:
    for f in fields(a):
        va = getattr(a, f.name)
        vb = getattr(b, f.name)
        if f.name == "embedding":
            if len(va) != len(vb):
                return False
            if not np.allclose(np.array(va, dtype=np.float32), np.array(vb, dtype=np.float32)):
                return False
            continue
        if va != vb:
            return False
    return True


def _build_corpus(store: MemoryStore, n: int = 24, seed_base: int = 100) -> dict:
    base_vec = _unit_vec(seed_base)
    live_ids: list[UUID] = []
    for i in range(n):
        vec = _nudge(base_vec, seed_base + i + 1, strength=0.02 + 0.01 * i)
        rec = _make(text=f"live record {i}", vec=vec)
        store.insert(rec)
        live_ids.append(rec.id)

    tomb_vec = _nudge(base_vec, seed_base + 999, strength=0.01)
    tomb_rec = _make(text="soon to be tombstoned", vec=tomb_vec)
    store.insert(tomb_rec)

    tier_vec = _nudge(base_vec, seed_base + 500, strength=0.03)
    tier_rec = _make(tier="semantic", text="tier probe", vec=tier_vec)
    store.insert(tier_rec)

    now_iso_tombstone(store, tomb_rec.id)

    return {
        "cue": base_vec,
        "live_ids": live_ids,
        "tombstoned_id": tomb_rec.id,
        "tier_id": tier_rec.id,
        "n_live": n,
    }


def now_iso_tombstone(store: MemoryStore, record_id: UUID) -> None:
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    with store.db._conn_lock:
        store.db._conn.execute(
            "UPDATE records SET tombstoned_at = ? WHERE id = ?",
            (now, str(record_id)),
        )
        store.db._conn.commit()
    store.invalidate_exact_index()


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_fast_decode_byte_identical_to_pandas_path(tmp_path, monkeypatch, driver):
    _set_driver(monkeypatch, driver)
    store = MemoryStore(path=tmp_path / "store")
    try:
        corpus = _build_corpus(store)
        cue = corpus["cue"]

        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
        fast_results = store.query_similar(cue, k=5)

        monkeypatch.setenv("IAI_MCP_ANN_FAST_DECODE_OFF", "1")
        pandas_results = store.query_similar(cue, k=5)
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)

        assert len(fast_results) == len(pandas_results)
        assert len(fast_results) > 0

        for (rec_f, score_f), (rec_p, score_p) in zip(fast_results, pandas_results):
            assert rec_f.id == rec_p.id
            assert score_f == pytest.approx(score_p, abs=1e-9)
            assert _record_fields_equal(rec_f, rec_p), (
                f"record field mismatch for id={rec_f.id}"
            )

        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
        fast_tier = store.query_similar(cue, k=3, tier="semantic")
        monkeypatch.setenv("IAI_MCP_ANN_FAST_DECODE_OFF", "1")
        pandas_tier = store.query_similar(cue, k=3, tier="semantic")
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)

        assert len(fast_tier) == len(pandas_tier)
        for (rec_f, score_f), (rec_p, score_p) in zip(fast_tier, pandas_tier):
            assert rec_f.id == rec_p.id
            assert score_f == pytest.approx(score_p, abs=1e-9)
            assert _record_fields_equal(rec_f, rec_p)
    finally:
        store.close()


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_fast_decode_builds_zero_dataframes(tmp_path, monkeypatch, driver):
    _set_driver(monkeypatch, driver)
    store = MemoryStore(path=tmp_path / "store")
    try:
        corpus = _build_corpus(store, n=10)
        cue = corpus["cue"]

        from iai_mcp.hippo import _table as _table_mod

        call_count = {"n": 0}
        original_ann_to_pandas = _table_mod.HippoQuery._ann_to_pandas

        def _spy(self):
            call_count["n"] += 1
            return original_ann_to_pandas(self)

        monkeypatch.setattr(_table_mod.HippoQuery, "_ann_to_pandas", _spy)
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)

        store.query_similar(cue, k=5)

        assert call_count["n"] == 0, (
            "query_similar invoked the pandas DataFrame materialization path "
            "while the fast decode branch was active"
        )
    finally:
        store.close()


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_fast_decode_kill_switch_restores_pandas_path(tmp_path, monkeypatch, driver):
    _set_driver(monkeypatch, driver)
    store = MemoryStore(path=tmp_path / "store")
    try:
        corpus = _build_corpus(store, n=10)
        cue = corpus["cue"]

        from iai_mcp.hippo import _table as _table_mod

        call_count = {"n": 0}
        original_ann_to_pandas = _table_mod.HippoQuery._ann_to_pandas

        def _spy(self):
            call_count["n"] += 1
            return original_ann_to_pandas(self)

        monkeypatch.setattr(_table_mod.HippoQuery, "_ann_to_pandas", _spy)
        monkeypatch.setenv("IAI_MCP_ANN_FAST_DECODE_OFF", "1")

        results = store.query_similar(cue, k=5)

        assert call_count["n"] == 1, (
            "kill-switch must route query_similar through the pandas "
            "materialization path (_ann_to_pandas) exactly once"
        )
        assert len(results) > 0
    finally:
        store.close()


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_fast_decode_full_aes_decode_and_embedding_shape(tmp_path, monkeypatch, driver):
    _set_driver(monkeypatch, driver)
    store = MemoryStore(path=tmp_path / "store")
    try:
        corpus = _build_corpus(store, n=8)
        cue = corpus["cue"]

        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
        results = store.query_similar(cue, k=5)

        assert len(results) > 0
        for rec, _score in results:
            assert rec.literal_surface, (
                f"record {rec.id} has empty literal_surface — "
                "surface deferral leaked into the fast decode branch"
            )
            assert len(rec.embedding) == EMBED_DIM, (
                f"record {rec.id} embedding has {len(rec.embedding)} elements, "
                f"expected {EMBED_DIM} floats (BLOB decode missing — likely a "
                "raw byte-int list from an undecoded embedding column)"
            )
            assert all(isinstance(x, float) for x in rec.embedding)
    finally:
        store.close()


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_fast_decode_empty_store_returns_empty_list(tmp_path, monkeypatch, driver):
    _set_driver(monkeypatch, driver)
    store = MemoryStore(path=tmp_path / "store")
    try:
        cue = _unit_vec(1)
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
        assert store.query_similar(cue, k=5) == []

        monkeypatch.setenv("IAI_MCP_ANN_FAST_DECODE_OFF", "1")
        assert store.query_similar(cue, k=5) == []
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
    finally:
        store.close()


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_fast_decode_k_larger_than_corpus_returns_all_live_no_error(
    tmp_path, monkeypatch, driver
):
    _set_driver(monkeypatch, driver)
    store = MemoryStore(path=tmp_path / "store")
    try:
        base_vec = _unit_vec(7)
        for i in range(4):
            vec = _nudge(base_vec, 7000 + i, strength=0.05)
            store.insert(_make(text=f"small corpus {i}", vec=vec))

        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
        fast = store.query_similar(base_vec, k=100)

        monkeypatch.setenv("IAI_MCP_ANN_FAST_DECODE_OFF", "1")
        legacy = store.query_similar(base_vec, k=100)
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)

        assert len(fast) == len(legacy)
        assert len(fast) == 4
        for (rec_f, score_f), (rec_p, score_p) in zip(fast, legacy):
            assert rec_f.id == rec_p.id
            assert score_f == pytest.approx(score_p, abs=1e-9)
    finally:
        store.close()


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_fast_decode_all_tombstoned_top_k_underfills_identically(
    tmp_path, monkeypatch, driver
):
    _set_driver(monkeypatch, driver)
    store = MemoryStore(path=tmp_path / "store")
    try:
        base_vec = _unit_vec(55)
        tomb_ids = []
        for i in range(3):
            vec = _nudge(base_vec, 5500 + i, strength=0.01)
            rec = _make(text=f"will be tombstoned {i}", vec=vec)
            store.insert(rec)
            tomb_ids.append(rec.id)

        far_vec = _unit_vec(999)
        store.insert(_make(text="distant filler", vec=far_vec))

        for rid in tomb_ids:
            now_iso_tombstone(store, rid)

        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
        fast = store.query_similar(base_vec, k=3)

        monkeypatch.setenv("IAI_MCP_ANN_FAST_DECODE_OFF", "1")
        legacy = store.query_similar(base_vec, k=3)
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)

        assert len(fast) == len(legacy)
        fast_ids = {r.id for r, _s in fast}
        legacy_ids = {r.id for r, _s in legacy}
        assert fast_ids == legacy_ids
        assert fast_ids.isdisjoint(set(tomb_ids))
    finally:
        store.close()


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_fast_decode_tie_distance_order_matches_pandas_path(tmp_path, monkeypatch, driver):
    _set_driver(monkeypatch, driver)
    store = MemoryStore(path=tmp_path / "store")
    try:
        base_vec = _unit_vec(77)

        tie_ids: list[UUID] = []
        for i in range(12):
            rec = _make(
                text=f"tied record {i}", vec=list(base_vec), never_merge=True
            )
            store.insert(rec)
            tie_ids.append(rec.id)

        for i in range(6):
            vec = _nudge(base_vec, 8800 + i, strength=0.2 + 0.05 * i)
            store.insert(_make(text=f"distinct filler {i}", vec=vec))

        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
        fast_results = store.query_similar(base_vec, k=5)

        monkeypatch.setenv("IAI_MCP_ANN_FAST_DECODE_OFF", "1")
        pandas_results = store.query_similar(base_vec, k=5)
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)

        assert len(fast_results) == 5
        assert len(pandas_results) == 5

        fast_ids = [r.id for r, _s in fast_results]
        pandas_ids = [r.id for r, _s in pandas_results]
        assert fast_ids == pandas_ids, (
            "fast-decode and pandas arms must return the SAME tie-block "
            f"records in the SAME order; got fast={fast_ids} "
            f"pandas={pandas_ids}"
        )
        assert set(fast_ids) <= set(tie_ids)

        from iai_mcp.hippo import _table as _table_mod

        def _raise(self):
            raise RuntimeError("synthetic fast-decode failure")

        monkeypatch.setattr(_table_mod.HippoQuery, "to_row_dicts", _raise)
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
        failsafe_results = store.query_similar(base_vec, k=5)
        failsafe_ids = [r.id for r, _s in failsafe_results]
        assert failsafe_ids == pandas_ids, (
            "fail-safe fallback must match the pandas arm's tie order exactly"
        )
    finally:
        store.close()


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_fast_decode_failure_falls_back_to_pandas_path(tmp_path, monkeypatch, driver):
    _set_driver(monkeypatch, driver)
    store = MemoryStore(path=tmp_path / "store")
    try:
        corpus = _build_corpus(store, n=10)
        cue = corpus["cue"]

        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)
        expected = store.query_similar(cue, k=5)

        from iai_mcp.hippo import _table as _table_mod

        def _raise(self):
            raise RuntimeError("synthetic fast-decode failure")

        monkeypatch.setattr(_table_mod.HippoQuery, "to_row_dicts", _raise)
        monkeypatch.delenv("IAI_MCP_ANN_FAST_DECODE_OFF", raising=False)

        results = store.query_similar(cue, k=5)

        assert len(results) == len(expected)
        assert len(results) > 0
        result_ids = [r.id for r, _s in results]
        expected_ids = [r.id for r, _s in expected]
        assert result_ids == expected_ids
    finally:
        store.close()


def test_to_row_dicts_nan_distance_sorts_last_and_stable(monkeypatch):
    from iai_mcp.hippo._table import HippoQuery

    class _FakeCursor:
        description = [("vec_label",), ("literal_surface",)]

    query = HippoQuery.__new__(HippoQuery)
    fetched = [
        (1, "has-distance-a"),
        (99, "nan-row-1"),
        (2, "has-distance-b"),
        (98, "nan-row-2"),
    ]
    dist_map = {1: 0.5, 2: 0.1}

    monkeypatch_core = (_FakeCursor(), fetched, dist_map)

    def _fake_core(self, substage_timings=None):
        return monkeypatch_core

    query._ann_vector = object()
    query._ann_db = object()
    monkeypatch.setattr(HippoQuery, "_ann_knn_fetch_core", _fake_core)
    rows = query.to_row_dicts()

    surfaces = [r["literal_surface"] for r in rows]
    assert surfaces == [
        "has-distance-b",
        "has-distance-a",
        "nan-row-1",
        "nan-row-2",
    ]


def test_to_row_dicts_non_ann_query_returns_empty_list(tmp_path):
    store = MemoryStore(path=tmp_path / "store")
    try:
        store.insert(_make(text="unrelated record"))
        tbl = store.db.open_table("records")
        q = tbl.search()
        assert q.to_row_dicts() == []
    finally:
        store.close()

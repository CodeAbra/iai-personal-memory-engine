from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from bench.recall_accuracy import Archetype, build_eval_set, run_accuracy
from iai_mcp.pipeline import K_CANDIDATES
from iai_mcp.store import MemoryStore, flush_record_buffer
from iai_mcp.types import MemoryRecord
from tests._helpers import stub_embedder_for_store

_DIM = 16

BASELINE_RECALL_AT_K = 0.0
BASELINE_MISS_COSINE_RANK = 1
BASELINE_MISS_EDGE_LESS = 2
BASELINE_MISS_SPREAD_DISABLED = 0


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


@pytest.fixture(autouse=True)
def _clear_authority_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IAI_MCP_EXACT_AUTHORITY_OFF", raising=False)


@pytest.fixture(autouse=True)
def _reset_latency_global():
    yield
    import iai_mcp.pipeline as _pl
    _pl._last_recall_latency_ms = 0.0


def _select_driver(driver: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if driver == "lilli":
        try:
            import iai_mcp_native  # noqa: F401
        except ImportError:
            pytest.skip("iai_mcp_native not built — lilli driver unavailable in this env")
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    else:
        monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)


class _StubEmbedder:
    def __init__(self, vec: list[float]) -> None:
        self._vec = vec

    def embed(self, _text: str) -> list[float]:
        return list(self._vec)


def _seeded_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.random(_DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _orthogonal_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed + 9000)
    v = rng.random(_DIM).astype(np.float32) - 0.5
    return (v / np.linalg.norm(v)).tolist()


def _make_rec(rid: UUID, surface: str, embedding: list[float]) -> MemoryRecord:
    now = datetime.now(timezone.utc)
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
        created_at=now,
        updated_at=now,
        tags=["capture"],
        language="en",
    )


def _stub_embedder_for_store(monkeypatch: pytest.MonkeyPatch, vec: list[float]) -> None:
    stub_embedder_for_store(monkeypatch, _StubEmbedder(vec))


def _dispatch_traced_recall(store: MemoryStore, cue_vec: list[float], *, session_id: str) -> dict:
    from iai_mcp import core as _core
    import iai_mcp.pipeline as _pm

    store._build_exact_index_sync()
    _pm._last_recall_latency_ms = 0.0
    return _core.dispatch(store, "memory_recall", {
        "cue": "composite recall cue, embedder is stubbed",
        "session_id": session_id,
        "budget_tokens": 2000,
        "cue_embedding": cue_vec,
    })


@pytest.fixture
def _make_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _make(driver: str) -> MemoryStore:
        _select_driver(driver, monkeypatch)
        return MemoryStore(path=tmp_path / f"store-{driver}")
    return _make


def _seed_low_confidence_corpus(store: MemoryStore, cue_vec: list[float]) -> list[UUID]:
    record_ids: list[UUID] = []
    target_id = uuid4()
    target = _make_rec(target_id, "the associative target record", cue_vec)
    store.insert(target)
    record_ids.append(target_id)
    for i in range(4):
        rid = uuid4()
        store.insert(_make_rec(rid, f"unrelated filler {i}", _orthogonal_vec(100 + i)))
        record_ids.append(rid)
    flush_record_buffer(store)
    return record_ids


def _read_module_source(module_path: str) -> str:
    return Path(module_path).read_text(encoding="utf-8")


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_non_regression_holds_on_crafted_eval_set(tmp_path, monkeypatch, driver):
    _select_driver(driver, monkeypatch)

    store, graph, assignment, rich_club, embedder, cases = build_eval_set(
        seed=42, n_filler=220, store_path=tmp_path
    )
    try:
        result = run_accuracy(store, graph, assignment, rich_club, embedder, cases, k=10)

        assert result["recall_at_k"] >= BASELINE_RECALL_AT_K - 0.001, (
            f"recall_at_k regressed vs. baseline: got {result['recall_at_k']}, "
            f"baseline {BASELINE_RECALL_AT_K}"
        )
        miss_counts = result["miss_counts_by_archetype"]
        assert miss_counts.get(Archetype.COSINE_RANK_BEYOND_CUTOFF, 0) <= BASELINE_MISS_COSINE_RANK, (
            f"COSINE_RANK_BEYOND_CUTOFF miss_count regressed: {miss_counts}"
        )
        assert miss_counts.get(Archetype.EDGE_LESS_ISLAND, 0) <= BASELINE_MISS_EDGE_LESS, (
            f"EDGE_LESS_ISLAND miss_count regressed: {miss_counts}"
        )
        assert miss_counts.get(Archetype.SPREAD_DISABLED_BY_PRIOR_LATENCY, 0) == BASELINE_MISS_SPREAD_DISABLED, (
            f"SPREAD_DISABLED_BY_PRIOR_LATENCY must stay at baseline 0: {miss_counts}"
        )
        assert result["unattributed"] == 0, (
            f"unattributed misses found, attribution incomplete: {result['unattributed']}"
        )
    finally:
        store.close()


@pytest.mark.xfail(
    reason=(
        "strict-improvement bar NOT reached on the crafted archetype eval set "
        "by the shipped mechanisms (soft_gate/multi_seed/cleanup_attractor) + the authority merge alone "
        "— the harness's own dense-filler construction (cosine 0.3-0.99 spread, required "
        "to push the target beyond K_CANDIDATES=200) never routes through core.dispatch "
        "(merge_authority_hits is never exercised) and never sets "
        "structural_weight>0 (cleanup-attractor's snap is a no-op by design). "
        "Non-regression holds (see the sibling test above); strict improvement is "
        "deferred to the labelled real-thread eval routed through "
        "core.dispatch that exercises all shipped mechanisms."
    ),
    strict=True,
)
@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_strict_improvement_deferred_to_real_thread_eval(tmp_path, monkeypatch, driver):
    _select_driver(driver, monkeypatch)

    store, graph, assignment, rich_club, embedder, cases = build_eval_set(
        seed=42, n_filler=220, store_path=tmp_path
    )
    try:
        result = run_accuracy(store, graph, assignment, rich_club, embedder, cases, k=10)
        miss_counts = result["miss_counts_by_archetype"]

        strictly_improved = (
            result["recall_at_k"] > BASELINE_RECALL_AT_K
            or miss_counts.get(Archetype.COSINE_RANK_BEYOND_CUTOFF, 0) < BASELINE_MISS_COSINE_RANK
            or miss_counts.get(Archetype.EDGE_LESS_ISLAND, 0) < BASELINE_MISS_EDGE_LESS
        )
        assert strictly_improved, (
            f"strict improvement not reached: recall_at_k={result['recall_at_k']}, "
            f"miss_counts={miss_counts}, baseline_recall_at_k={BASELINE_RECALL_AT_K}"
        )
    finally:
        store.close()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_all_trace_marks_present_on_low_confidence_cue(tmp_path, _make_store, monkeypatch, driver):
    monkeypatch.setenv("IAI_MCP_RECALL_TRACE", "1")
    store = _make_store(driver)
    cue_vec = _seeded_vec(2)
    _seed_low_confidence_corpus(store, cue_vec)
    _stub_embedder_for_store(monkeypatch, cue_vec)

    resp = _dispatch_traced_recall(store, cue_vec, session_id=f"gate-marks-{driver}")

    marks = {name for name, _ms in resp.get("_recall_trace_ms", [])}
    expected_marks = {"soft_gate", "multi_seed", "cleanup_attractor"}
    missing = expected_marks - marks
    assert not missing, (
        f"missing trace marks {sorted(missing)}, got marks={sorted(marks)}"
    )
    assert "working_tier_bias" not in marks, (
        "a working_tier_bias mark was found in the trace — this mark must "
        "never exist (working-tier bias was intentionally dropped from the recall path)"
    )


_VERBATIM_SURFACES: list[str] = [
    "line one\n\n  line two with   extra   spaces\t\ttabbed",
    "Ünïcödé çhârs — em dash, füll-width Ａ, and a ¥ sign",
    "trailing whitespace kept exactly as-is   ",
]


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_literal_surface_byte_identity_after_plugin_recall(tmp_path, _make_store, monkeypatch, driver):
    monkeypatch.setenv("IAI_MCP_RECALL_TRACE", "1")
    store = _make_store(driver)
    cue_vec = _seeded_vec(31)

    record_ids: list[UUID] = []
    for i, surface in enumerate(_VERBATIM_SURFACES):
        rid = uuid4()
        vec = cue_vec if i == 0 else _seeded_vec(31 + i)
        store.insert(_make_rec(rid, surface, vec))
        record_ids.append(rid)
    for i in range(4):
        store.insert(_make_rec(uuid4(), f"unrelated filler {i}", _orthogonal_vec(131 + i)))
    flush_record_buffer(store)

    before = {rid: store.get(rid).literal_surface for rid in record_ids}
    for rid, surface in zip(record_ids, _VERBATIM_SURFACES):
        assert before[rid] == surface, "pre-recall literal_surface already diverges from input"

    _stub_embedder_for_store(monkeypatch, cue_vec)
    resp = _dispatch_traced_recall(store, cue_vec, session_id=f"gate-verbatim-{driver}")
    assert resp.get("hits"), "recall returned no hits — cannot exercise the reinforce path"

    marks = {name for name, _ms in resp.get("_recall_trace_ms", [])}
    assert {"soft_gate", "multi_seed", "cleanup_attractor"} <= marks, (
        f"expected the shipped plug-ins to all fire on this fixture, got marks={sorted(marks)}"
    )

    after = {rid: store.get(rid).literal_surface for rid in record_ids}
    for rid, surface in zip(record_ids, _VERBATIM_SURFACES):
        assert after[rid] == surface, (
            f"literal_surface changed after a reinforcing recall for record {rid}: "
            f"before={before[rid]!r} after={after[rid]!r}"
        )
        assert after[rid] == before[rid], (
            f"literal_surface diverged from its pre-recall value for record {rid}"
        )


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_no_o_corpus_reads_on_recall_path(tmp_path, _make_store, monkeypatch, driver):
    store = _make_store(driver)
    cue_vec = _seeded_vec(41)

    target_id = uuid4()
    store.insert(_make_rec(target_id, "the associative target record", cue_vec))
    for i in range(2):
        store.insert(_make_rec(uuid4(), f"unrelated filler {i}", _orthogonal_vec(41 + i)))
    flush_record_buffer(store)

    _stub_embedder_for_store(monkeypatch, cue_vec)

    def _raise_all_records(*_a, **_k):
        raise AssertionError("store.all_records() called on the recall path")
    monkeypatch.setattr(store, "all_records", _raise_all_records)

    if hasattr(store, "_exact_scan_full_corpus"):
        def _raise_exact_scan(*_a, **_k):
            raise AssertionError("store._exact_scan_full_corpus() called on the recall path")
        monkeypatch.setattr(store, "_exact_scan_full_corpus", _raise_exact_scan)

    _orig_query_similar = store.query_similar

    def _bounded_query_similar(vec, k=10, *args, **kwargs):
        if k > K_CANDIDATES + 100:
            raise AssertionError(f"query_similar called with unbounded k={k} on the recall path")
        return _orig_query_similar(vec, k, *args, **kwargs)
    monkeypatch.setattr(store, "query_similar", _bounded_query_similar)

    _dispatch_traced_recall(store, cue_vec, session_id=f"gate-reads-{driver}")


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_recall_path_stays_working_tier_free(tmp_path, monkeypatch, driver):
    _select_driver(driver, monkeypatch)
    monkeypatch.setenv("IAI_MCP_EMBED_DIM", str(_DIM))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test-passphrase-not-secret")
    monkeypatch.delenv("IAI_MCP_EXACT_AUTHORITY_OFF", raising=False)

    from iai_mcp import working_tier as wt

    def _boom(*args, **kwargs):
        raise AssertionError("working-tier function called during memory_recall dispatch")

    monkeypatch.setattr(wt, "read_task", _boom)
    monkeypatch.setattr(wt, "update_from_record", _boom)
    monkeypatch.setattr(wt, "populate_from_sensory", _boom)

    store = MemoryStore(path=tmp_path / f"tier-store-{driver}")
    try:
        cue_vec = _seeded_vec(51)
        _stub_embedder_for_store(monkeypatch, cue_vec)
        store.insert(_make_rec(uuid4(), "reference content for the recall no-op probe", cue_vec))
        flush_record_buffer(store)

        resp = _dispatch_traced_recall(store, cue_vec, session_id=f"gate-tier-{driver}")
        assert "error" not in resp, f"recall dispatch errored: {resp.get('error')}"
    finally:
        store.close()

    import iai_mcp.pipeline as _pipeline_mod
    import iai_mcp.core as _core_mod

    pipeline_source = _read_module_source(_pipeline_mod.__file__)
    core_source = _read_module_source(_core_mod.__file__.replace("__init__.pyc", "__init__.py"))

    assert "working_tier" not in pipeline_source, (
        "found a 'working_tier' reference in src/iai_mcp/pipeline.py — "
        "the recall path must stay working-tier-import-free"
    )
    assert "working_tier" not in core_source, (
        "found a 'working_tier' reference in src/iai_mcp/core/__init__.py — "
        "the recall path must stay working-tier-import-free"
    )

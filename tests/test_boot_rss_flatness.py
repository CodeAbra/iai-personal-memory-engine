from __future__ import annotations

import multiprocessing
from pathlib import Path

import numpy as np
import pytest

from iai_mcp import retrieve, runtime_graph_cache
from iai_mcp.pipeline import recall_for_response
from iai_mcp.store import MemoryStore, flush_edge_buffer, flush_record_buffer
from tests.rss_rca.corpus import build_corpus
from tests.rss_rca.phys_footprint_harness import (
    _BYTES_PER_MIB,
    _PeakSampler,
    _build_synthetic_edges,
    _run_capped_worker,
    run_boot_sequence_arm,
    sample_aggregate,
)

_MULTI_COPY_DELTA_MB_AT_3K = 274.0
_MULTI_COPY_DELTA_MB_AT_8K = 425.0
_MULTI_COPY_SLOPE_KB_PER_RECORD = (
    (_MULTI_COPY_DELTA_MB_AT_8K - _MULTI_COPY_DELTA_MB_AT_3K) * 1024.0 / (8000 - 3000)
)
_TOLERANCE_FRACTION = 2.0 / 3.0

_EDGE_FACTOR = 1.3


@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch: pytest.MonkeyPatch):
    import keyring as _keyring

    fake: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(_keyring, "get_password", lambda s, u: fake.get((s, u)))
    monkeypatch.setattr(
        _keyring, "set_password", lambda s, u, p: fake.__setitem__((s, u), p)
    )
    monkeypatch.setattr(
        _keyring, "delete_password", lambda s, u: fake.pop((s, u), None)
    )
    yield fake


class _FixedVecEmbedder:
    def __init__(self, vec: list[float]) -> None:
        self.DIM = len(vec)
        self._vec = list(vec)

    def embed(self, text: str) -> list[float]:
        return list(self._vec)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [list(self._vec) for _ in texts]


def _install_child_spawn_guards(monkeypatch: "pytest.MonkeyPatch") -> dict:
    counts = {"detect": 0, "centrality": 0, "rgc_worker_spawn": 0}

    real_detect = retrieve._detect_communities_isolated
    real_centrality_child = runtime_graph_cache.compute_centrality_in_child
    real_get_context = multiprocessing.get_context

    def _counting_detect(store_arg, graph, **kw):
        counts["detect"] += 1
        return real_detect(store_arg, graph, **kw)

    def _counting_centrality_child(graph, **kw):
        counts["centrality"] += 1
        return real_centrality_child(graph, **kw)

    class _CountingCtx:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def Process(self, *args: object, **kwargs: object) -> object:
            counts["rgc_worker_spawn"] += 1
            return self._inner.Process(*args, **kwargs)  # type: ignore[attr-defined]

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

    def _counting_get_context(method: str | None = None) -> object:
        return _CountingCtx(real_get_context(method))

    monkeypatch.setattr(retrieve, "_detect_communities_isolated", _counting_detect)
    monkeypatch.setattr(
        runtime_graph_cache, "compute_centrality_in_child", _counting_centrality_child
    )
    monkeypatch.setattr(multiprocessing, "get_context", _counting_get_context)
    return counts


def _seed_corpus_with_edges(store: MemoryStore, n: int, seed: int) -> int:
    inserted = build_corpus(
        store, n=n, seed=seed, dim=store.embed_dim,
        varied_tags=True, with_hv_payload=False,
    )
    flush_record_buffer(store)
    _build_synthetic_edges(store, n, _EDGE_FACTOR, seed)
    flush_edge_buffer(store)
    return inserted


def _measure_boot_sequence_delta(
    store: MemoryStore, *, guard_counts: dict | None = None,
) -> dict:
    baseline = sample_aggregate("baseline-equivalent")
    sampler = _PeakSampler(interval=0.05)
    sampler.start()
    try:
        rgc_result = run_boot_sequence_arm(store, sampler)
    finally:
        sampler.stop()
    phase_peak = sampler.peak_for_phase("during-boot-sequence")
    assert phase_peak is not None, (
        "the peak sampler recorded no sample during the boot-sequence phase"
        " -- the phase window was too short for the sampler's interval, or"
        " set_phase was never called"
    )
    delta_bytes = phase_peak["total_rss"] - baseline["total_rss"]
    return {
        "rgc_result": rgc_result,
        "baseline_total_rss": baseline["total_rss"],
        "peak_total_rss": phase_peak["total_rss"],
        "delta_bytes": delta_bytes,
    }


def _store_at(root: Path, name: str) -> MemoryStore:
    s = MemoryStore(path=root / name / "store")
    s.root = root / name
    return s


@pytest.mark.slow
def test_boot_sequence_child_spawn_contract(tmp_path: Path):
    store_ = _store_at(tmp_path, "spawn-contract")
    _seed_corpus_with_edges(store_, 20, seed=90001)
    with pytest.MonkeyPatch.context() as m:
        guard = _install_child_spawn_guards(m)
        result = _measure_boot_sequence_delta(store_, guard_counts=guard)
    assert result["rgc_result"].get("rebuilt") is True, (
        f"boot rebuild did not complete: {result['rgc_result']}"
    )
    assert guard["rgc_worker_spawn"] == 1, (
        "_rebuild_and_save_rgc must spawn its DB->child worker exactly"
        f" once, spawned {guard['rgc_worker_spawn']} times"
    )
    assert guard["detect"] == 0 and guard["centrality"] == 0, (
        "the reconstruct after _rebuild_and_save_rgc spawned a second"
        f" detection/centrality child: {guard}"
    )


def _measure_boot_sequence_delta_subprocess(
    n: int, seed: int, out_dir: Path,
) -> dict:
    result = _run_capped_worker(
        n=n, seed=seed, edge_factor=_EDGE_FACTOR, deferred_events=0,
        cap_gib=2.5, sample_interval=0.5, sleep_budget_sec=1.0,
        out_dir=out_dir, boot_sequence_only=True,
    )
    assert result.get("ok"), f"N={n} boot-sequence-only worker failed: {result}"
    assert result.get("graph_err") is None, (
        f"N={n} boot-sequence arm raised: {result['graph_err']}"
    )
    assert result.get("boot_sequence_delta_bytes") is not None, (
        f"N={n} worker result missing boot_sequence_delta_bytes: {result}"
    )
    return result


def _mean_delta_mb(n: int, seed_base: int, out_dir: Path, repeats: int) -> float:
    deltas_mb = []
    for i in range(repeats):
        result = _measure_boot_sequence_delta_subprocess(
            n, seed_base + i, out_dir,
        )
        deltas_mb.append(result["boot_sequence_delta_bytes"] / _BYTES_PER_MIB)
    return sum(deltas_mb) / len(deltas_mb)


@pytest.mark.slow
def test_boot_sequence_delta_flat_across_scale(tmp_path: Path):
    n1, n2 = 1000, 5000
    out_dir = tmp_path / "harness-out"
    out_dir.mkdir()

    delta1_mb = _mean_delta_mb(n1, 91001, out_dir, repeats=2)
    delta2_mb = _mean_delta_mb(n2, 92001, out_dir, repeats=2)

    observed_slope_kb_per_record = (delta2_mb - delta1_mb) * 1024.0 / (n2 - n1)
    tolerance_kb_per_record = _MULTI_COPY_SLOPE_KB_PER_RECORD * _TOLERANCE_FRACTION

    diagnostic = (
        f"N={n1} mean_delta={delta1_mb:.1f} MB; N={n2} mean_delta={delta2_mb:.1f} MB"
        f" (each mean of 2 independent subprocess runs); "
        f"observed_slope={observed_slope_kb_per_record:.2f} KB/record vs"
        f" tolerance={tolerance_kb_per_record:.2f} KB/record"
        f" ({_TOLERANCE_FRACTION:.2f}x the multi-copy slope of"
        f" {_MULTI_COPY_SLOPE_KB_PER_RECORD:.2f} KB/record)."
        f" NOTE: this asserts a slope close to the one-copy mechanism's"
        f" prediction, NOT literal zero-slope flatness."
    )
    assert observed_slope_kb_per_record <= tolerance_kb_per_record, (
        f"boot-sequence delta still scales with corpus size close to the"
        f" multi-copy slope: {diagnostic}"
    )
    print(f"\n[boot-sequence RSS slope proxy] {diagnostic}")


@pytest.mark.slow
def test_first_contact_bounded(tmp_path: Path):
    n = 300
    store_ = _store_at(tmp_path, "first-contact")
    _seed_corpus_with_edges(store_, n, seed=92001)

    boot_delta = _measure_boot_sequence_delta(store_)
    assert boot_delta["rgc_result"].get("rebuilt") is True, (
        f"boot rebuild did not complete: {boot_delta['rgc_result']}"
    )
    assert getattr(store_, "_warm_graph_bundle", None) is not None, (
        "store._warm_graph_bundle must be populated after the boot sequence"
        " completes, before preload_ready would fire in the real daemon"
    )

    baseline = sample_aggregate("post-boot-baseline")
    with pytest.MonkeyPatch.context() as m:
        guard = _install_child_spawn_guards(m)

        graph, assignment, rich_club = retrieve.build_runtime_graph(store_)
        embedder = _FixedVecEmbedder(
            np.random.default_rng(1).normal(size=store_.embed_dim).tolist()
        )
        response = recall_for_response(
            store=store_, graph=graph, assignment=assignment, rich_club=rich_club,
            embedder=embedder, cue="first post-boot recall probe",
            session_id="first-contact", budget_tokens=1500,
        )
        assert response is not None

        after = sample_aggregate("post-first-contact")

    assert guard["rgc_worker_spawn"] == 0, (
        "the first post-boot RPC spawned the DB->child rebuild worker --"
        f" it should have hit the warm bundle instead: {guard}"
    )
    assert guard["detect"] == 0 and guard["centrality"] == 0, (
        f"the first post-boot RPC spawned a detection/centrality child: {guard}"
    )

    first_contact_delta_mb = (after["total_rss"] - baseline["total_rss"]) / _BYTES_PER_MIB
    boot_delta_mb = boot_delta["delta_bytes"] / _BYTES_PER_MIB
    bound_mb = max(15.0, 0.35 * max(boot_delta_mb, 0.0))
    diagnostic = (
        f"first_contact_delta={first_contact_delta_mb:.1f} MB vs bound={bound_mb:.1f} MB"
        f" (boot_delta={boot_delta_mb:.1f} MB)"
    )
    assert first_contact_delta_mb <= bound_mb, (
        f"first post-boot RPC re-materialized a corpus-scale amount of RSS --"
        f" the cost relocated to first contact instead of being bounded: {diagnostic}"
    )
    print(f"\n[first-contact RSS bound] {diagnostic}")

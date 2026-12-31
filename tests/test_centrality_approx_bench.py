from __future__ import annotations

import math
import time
from uuid import uuid4

import numpy as np
import pytest

pytest.importorskip("iai_mcp_native")

from iai_mcp import centrality_approx
from iai_mcp.centrality_approx import (
    METHOD_HARMONIC,
    METHOD_SAMPLED_BETWEENNESS,
    approximate_centrality,
)
from iai_mcp.graph import MemoryGraph


SIZES = [1000, 2500]
SEED_PERCENT = 0.10
JACCARD_MEDIAN_GATE = 0.88

BENCH_K = 256


def _scale_free_community_graph(n: int, seed: int) -> MemoryGraph:
    rng = np.random.default_rng(seed)
    ids = [uuid4() for _ in range(n)]
    g = MemoryGraph()
    for uid in ids:
        g.add_node(uid, community_id=None, embedding=[0.0] * 8)

    n_comms = max(2, int(math.sqrt(n)) // 2)
    comm_size = n // n_comms
    for c in range(n_comms):
        lo = c * comm_size
        hi = n if c == n_comms - 1 else (c + 1) * comm_size
        members = list(range(lo, hi))
        for i in range(len(members) - 1):
            g.add_edge(ids[members[i]], ids[members[i + 1]], weight=1.0)
        n_chords = max(1, (hi - lo) // 3)
        for _ in range(n_chords):
            a = int(rng.integers(lo, hi))
            b = int(rng.integers(lo, hi))
            if a != b:
                g.add_edge(ids[a], ids[b], weight=1.0)

    n_bridges = max(n_comms, n // 50)
    for _ in range(n_bridges):
        a = int(rng.integers(0, n))
        b = int(rng.integers(0, n))
        if a != b:
            g.add_edge(ids[a], ids[b], weight=1.0)
    return g


def _top_k_set(score_map: dict, k: int) -> set:
    ranked = sorted(score_map.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return {nid for nid, _ in ranked[:k]}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def _kendall_tau_on_union(exact: dict, approx: dict, union_nodes: list) -> float:
    n = len(union_nodes)
    if n < 2:
        return 1.0
    ex = np.array([exact[u] for u in union_nodes], dtype=np.float64)
    ap = np.array([approx[u] for u in union_nodes], dtype=np.float64)
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            de = ex[i] - ex[j]
            da = ap[i] - ap[j]
            prod = de * da
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    denom = concordant + discordant
    if denom == 0:
        return 1.0
    return (concordant - discordant) / denom


def _exact_centrality(graph: MemoryGraph) -> dict:
    return graph.centrality()


def _evaluate(method: str, k: int) -> dict:
    jaccards: list[float] = []
    taus: list[float] = []
    exact_times: list[float] = []
    approx_times: list[float] = []
    stability_jaccards: list[float] = []

    for n in SIZES:
        graph = _scale_free_community_graph(n, seed=1234 + n)

        t0 = time.perf_counter()
        exact = _exact_centrality(graph)
        exact_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        approx = approximate_centrality(
            graph, method=method, k=k, normalize=False
        )
        approx_times.append(time.perf_counter() - t1)

        seed_k = max(1, int(round(len(exact) * SEED_PERCENT)))
        exact_top = _top_k_set(exact, seed_k)
        approx_top = _top_k_set(approx, seed_k)
        jaccards.append(_jaccard(exact_top, approx_top))

        union = list(exact_top | approx_top)
        taus.append(_kendall_tau_on_union(exact, approx, union))

        runs = [
            _top_k_set(
                approximate_centrality(graph, method=method, k=k, normalize=False),
                seed_k,
            )
            for _ in range(3)
        ]
        stability_jaccards.append(_jaccard(runs[0], runs[1]))
        stability_jaccards.append(_jaccard(runs[1], runs[2]))

    return {
        "method": method,
        "jaccard_median": float(np.median(jaccards)),
        "jaccard_min": float(np.min(jaccards)),
        "jaccards": jaccards,
        "tau_median": float(np.median(taus)),
        "taus": taus,
        "stability_min": float(np.min(stability_jaccards)),
        "cost_ratio_median": float(
            np.median(
                [a / e if e > 0 else 0.0 for a, e in zip(approx_times, exact_times)]
            )
        ),
        "approx_times": approx_times,
        "exact_times": exact_times,
    }


@pytest.fixture(scope="module")
def bench_results() -> dict:
    sampled = _evaluate(METHOD_SAMPLED_BETWEENNESS, k=BENCH_K)
    harmonic = _evaluate(METHOD_HARMONIC, k=BENCH_K)
    return {
        METHOD_SAMPLED_BETWEENNESS: sampled,
        METHOD_HARMONIC: harmonic,
    }


def _report(label: str, r: dict) -> str:
    return (
        f"[{label}] "
        f"Jaccard@K median={r['jaccard_median']:.3f} "
        f"min={r['jaccard_min']:.3f} per-size={[round(x, 3) for x in r['jaccards']]} | "
        f"Kendall tau median={r['tau_median']:.3f} per-size={[round(x, 3) for x in r['taus']]} | "
        f"stability min={r['stability_min']:.3f} | "
        f"cost ratio (approx/exact) median={r['cost_ratio_median']:.3f} "
        f"approx_s={[round(x, 3) for x in r['approx_times']]} "
        f"exact_s={[round(x, 3) for x in r['exact_times']]}"
    )


def test_report_both_candidates(bench_results: dict, capsys) -> None:
    sampled = bench_results[METHOD_SAMPLED_BETWEENNESS]
    harmonic = bench_results[METHOD_HARMONIC]
    with capsys.disabled():
        print()
        print(_report("sampled_betweenness", sampled))
        print(_report("harmonic", harmonic))


def test_sampled_betweenness_stability_no_flicker(bench_results: dict) -> None:
    r = bench_results[METHOD_SAMPLED_BETWEENNESS]
    assert r["stability_min"] == 1.0, (
        f"sampled_betweenness flickers across runs: {_report('sampled', r)}"
    )


def test_harmonic_stability_no_flicker(bench_results: dict) -> None:
    r = bench_results[METHOD_HARMONIC]
    assert r["stability_min"] == 1.0, (
        f"harmonic flickers across runs: {_report('harmonic', r)}"
    )


def test_winner_passes_fidelity_gate(bench_results: dict) -> None:
    passing = {
        name: r
        for name, r in bench_results.items()
        if r["jaccard_median"] >= JACCARD_MEDIAN_GATE and r["stability_min"] == 1.0
    }
    assert passing, (
        "no candidate cleared the fidelity gate:\n  "
        + "\n  ".join(_report(n, r) for n, r in bench_results.items())
    )
    runtime_default = centrality_approx.runtime_method()
    assert runtime_default in passing, (
        f"runtime default method {runtime_default!r} does not clear the gate; "
        f"passing candidates: {sorted(passing)}"
    )


def test_centrality_for_runtime_exact_below_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iai_mcp.centrality_approx import centrality_for_runtime

    monkeypatch.setenv("IAI_MCP_RGC_CENTRALITY_EXACT_BELOW", "5000")
    graph = _scale_free_community_graph(800, seed=77)
    exact = graph.centrality()
    runtime = centrality_for_runtime(graph)
    assert set(runtime) == set(exact)
    for nid, val in exact.items():
        assert runtime[nid] == val, "below-cutoff dispatch must be exact"


def test_centrality_for_runtime_approx_above_cutoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iai_mcp.centrality_approx import centrality_for_runtime

    monkeypatch.setenv("IAI_MCP_RGC_CENTRALITY_EXACT_BELOW", "100")
    monkeypatch.setenv("IAI_MCP_RGC_CENTRALITY_K", "512")
    monkeypatch.delenv("IAI_MCP_RGC_CENTRALITY_METHOD", raising=False)
    graph = _scale_free_community_graph(2000, seed=88)
    exact = graph.centrality()
    runtime = centrality_for_runtime(graph)
    assert set(runtime) == set(exact)
    seed_k = max(1, int(round(len(exact) * SEED_PERCENT)))
    jac = _jaccard(_top_k_set(exact, seed_k), _top_k_set(runtime, seed_k))
    assert jac >= JACCARD_MEDIAN_GATE, (
        f"above-cutoff dispatch Jaccard@K={jac:.3f} below gate {JACCARD_MEDIAN_GATE}"
    )


def test_centrality_for_runtime_deterministic_no_flicker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iai_mcp.centrality_approx import centrality_for_runtime

    monkeypatch.setenv("IAI_MCP_RGC_CENTRALITY_EXACT_BELOW", "100")
    monkeypatch.setenv("IAI_MCP_RGC_CENTRALITY_K", "512")
    graph = _scale_free_community_graph(2000, seed=99)
    a = centrality_for_runtime(graph)
    b = centrality_for_runtime(graph)
    assert a == b, "approximate dispatch must be deterministic across cycles"


def test_runtime_default_is_lowest_cost_passing(bench_results: dict) -> None:
    passing = {
        name: r
        for name, r in bench_results.items()
        if r["jaccard_median"] >= JACCARD_MEDIAN_GATE and r["stability_min"] == 1.0
    }
    assert passing
    if METHOD_SAMPLED_BETWEENNESS in passing:
        expected = METHOD_SAMPLED_BETWEENNESS
    else:
        expected = min(passing, key=lambda n: passing[n]["cost_ratio_median"])
    assert centrality_approx.runtime_method() == expected, (
        f"runtime default {centrality_approx.runtime_method()!r} is not the "
        f"chosen winner {expected!r}"
    )

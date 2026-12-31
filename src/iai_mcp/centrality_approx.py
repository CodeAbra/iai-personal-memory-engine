from __future__ import annotations

import os
from typing import Any
from uuid import UUID

import numpy as np


METHOD_SAMPLED_BETWEENNESS = "sampled_betweenness"
METHOD_HARMONIC = "harmonic"

DEFAULT_K = 512

DEFAULT_EXACT_BELOW = 4096


try:
    from iai_mcp._numba import njit

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False

    def njit(*args: Any, **kwargs: Any):  # type: ignore[misc]
        def _wrap(fn):
            return fn

        if args and callable(args[0]):
            return args[0]
        return _wrap


@njit(cache=True)
def _sampled_betweenness_kernel(
    indptr: np.ndarray,
    indices: np.ndarray,
    n_nodes: int,
    sources: np.ndarray,
) -> np.ndarray:
    betweenness = np.zeros(n_nodes, dtype=np.float64)

    sigma = np.zeros(n_nodes, dtype=np.float64)
    dist = np.empty(n_nodes, dtype=np.int64)
    delta = np.zeros(n_nodes, dtype=np.float64)
    queue = np.empty(n_nodes, dtype=np.int64)
    stack = np.empty(n_nodes, dtype=np.int64)
    pred_count = np.zeros(n_nodes, dtype=np.int64)
    pred_head = np.empty(n_nodes, dtype=np.int64)
    pred_cap = indices.shape[0] + n_nodes
    pred_flat = np.empty(pred_cap, dtype=np.int64)

    for s_i in range(sources.shape[0]):
        s = sources[s_i]

        for v in range(n_nodes):
            sigma[v] = 0.0
            dist[v] = -1
            delta[v] = 0.0
            pred_count[v] = 0
        sigma[s] = 1.0
        dist[s] = 0

        offset = 0
        for v in range(n_nodes):
            pred_head[v] = offset
            offset += indptr[v + 1] - indptr[v]

        q_head = 0
        q_tail = 0
        s_top = 0
        queue[q_tail] = s
        q_tail += 1

        while q_head < q_tail:
            v = queue[q_head]
            q_head += 1
            stack[s_top] = v
            s_top += 1
            row_start = indptr[v]
            row_end = indptr[v + 1]
            for e in range(row_start, row_end):
                w = indices[e]
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    queue[q_tail] = w
                    q_tail += 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred_flat[pred_head[w] + pred_count[w]] = v
                    pred_count[w] += 1

        for idx in range(s_top - 1, -1, -1):
            w = stack[idx]
            coeff = (1.0 + delta[w]) / sigma[w]
            base = pred_head[w]
            for p_i in range(pred_count[w]):
                v = pred_flat[base + p_i]
                delta[v] += sigma[v] * coeff
            if w != s:
                betweenness[w] += delta[w]

    return betweenness


@njit(cache=True)
def _harmonic_kernel(
    indptr: np.ndarray,
    indices: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    harmonic = np.zeros(n_nodes, dtype=np.float64)
    dist = np.empty(n_nodes, dtype=np.int64)
    queue = np.empty(n_nodes, dtype=np.int64)

    for s in range(n_nodes):
        for v in range(n_nodes):
            dist[v] = -1
        dist[s] = 0
        q_head = 0
        q_tail = 0
        queue[q_tail] = s
        q_tail += 1
        acc = 0.0
        while q_head < q_tail:
            v = queue[q_head]
            q_head += 1
            d_next = dist[v] + 1
            row_start = indptr[v]
            row_end = indptr[v + 1]
            for e in range(row_start, row_end):
                w = indices[e]
                if dist[w] < 0:
                    dist[w] = d_next
                    queue[q_tail] = w
                    q_tail += 1
                    acc += 1.0 / d_next
        harmonic[s] = acc

    return harmonic


def _deterministic_sources(
    indptr: np.ndarray, n_nodes: int, k: int
) -> np.ndarray:
    if k >= n_nodes:
        return np.arange(n_nodes, dtype=np.int64)
    degrees = indptr[1:] - indptr[:-1]
    order = np.argsort(-degrees, kind="stable")
    return order[:k].astype(np.int64)


def _percentile_normalize(values: np.ndarray) -> np.ndarray:
    n = values.shape[0]
    if n == 0:
        return values
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg_rank
        i = j + 1
    return ranks / (n - 1)


def runtime_method() -> str:
    raw = os.environ.get("IAI_MCP_RGC_CENTRALITY_METHOD", "").strip().lower()
    if raw in (METHOD_SAMPLED_BETWEENNESS, METHOD_HARMONIC):
        return raw
    return METHOD_SAMPLED_BETWEENNESS


def runtime_k() -> int:
    raw = os.environ.get("IAI_MCP_RGC_CENTRALITY_K", "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_K


def exact_below() -> int:
    raw = os.environ.get("IAI_MCP_RGC_CENTRALITY_EXACT_BELOW", "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed >= 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_EXACT_BELOW


def approximate_centrality(
    graph: Any,
    method: str = METHOD_SAMPLED_BETWEENNESS,
    *,
    k: int = DEFAULT_K,
    seed: int = 0,
    normalize: bool = True,
) -> dict[UUID, float]:
    indptr, indices, _data = graph.to_csr_arrays()
    n_nodes = len(indptr) - 1
    if n_nodes == 0:
        return {}

    node_ids: list[UUID] = sorted(graph.iter_nodes(), key=str)

    if method == METHOD_HARMONIC:
        scores = _harmonic_kernel(
            np.ascontiguousarray(indptr),
            np.ascontiguousarray(indices),
            n_nodes,
        )
    elif method == METHOD_SAMPLED_BETWEENNESS:
        sources = _deterministic_sources(indptr, n_nodes, max(1, int(k)))
        raw = _sampled_betweenness_kernel(
            np.ascontiguousarray(indptr),
            np.ascontiguousarray(indices),
            n_nodes,
            sources,
        )
        scale = float(n_nodes) / float(sources.shape[0])
        scores = raw * scale
    else:
        raise ValueError(f"unknown centrality method: {method!r}")

    if normalize:
        scores = _percentile_normalize(scores)

    return {
        node_ids[i]: float(scores[i]) for i in range(n_nodes)
    }


def centrality_for_runtime(graph: Any) -> dict[UUID, float]:
    node_count = graph.node_count()
    if node_count == 0:
        return {}

    if node_count <= exact_below():
        return graph.centrality()

    return approximate_centrality(
        graph,
        method=runtime_method(),
        k=runtime_k(),
        normalize=False,
    )

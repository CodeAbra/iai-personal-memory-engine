"""Centrality latency: one full betweenness pass on a random graph.

Each graph has N nodes and 2N edges. The result cache is off, so every sample
is a complete recomputation.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import numpy as np

_SRC_PATH = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)

from iai_mcp import __version__  # noqa: E402
from iai_mcp.graph import MemoryGraph  # noqa: E402

DEFAULT_SIZES = (5000, 10000)
DEFAULT_ITERATIONS = 30
WARMUP = 3
SEED = 42


def random_graph(n_nodes: int) -> MemoryGraph:
    import networkx as nx

    ids = [UUID(int=i) for i in range(n_nodes)]
    graph = MemoryGraph()
    for node_id in ids:
        graph.add_node(node_id, community_id=None, embedding=[0.0] * 384)
    for u, v in nx.gnm_random_graph(n_nodes, n_nodes * 2, seed=SEED).edges():
        graph.add_edge(ids[u], ids[v], weight=1.0)
    return graph


def measure(graph: MemoryGraph, iterations: int) -> tuple[float, float]:
    os.environ["IAI_MCP_CENTRALITY_CACHE"] = "off"
    for _ in range(WARMUP):
        graph.centrality()
    samples: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        graph.centrality()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples), float(np.percentile(samples, 95))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n", type=int, action="append",
        help="number of nodes; repeat for several graphs (default: 5000 and 10000)",
    )
    parser.add_argument(
        "--iterations", type=int, default=DEFAULT_ITERATIONS,
        help=f"passes timed per graph (default: {DEFAULT_ITERATIONS})",
    )
    parser.add_argument("--out", type=Path, default=None, help="output JSON path")
    args = parser.parse_args(argv)

    rows = []
    for n_nodes in args.n or DEFAULT_SIZES:
        p50, p95 = measure(random_graph(n_nodes), args.iterations)
        rows.append({
            "n_nodes": n_nodes,
            "n_edges": n_nodes * 2,
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
        })
    report = {
        "benchmark": "centrality_latency",
        "iai_mcp_version": __version__,
        "platform": platform.platform(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "iterations": args.iterations,
        "results": rows,
    }
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

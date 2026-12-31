"""Embedding latency: one text at a time through the built-in Rust embedder.

Reports the median over the rounds of p50, p95 and p99, and the time from
importing the embedder to the first vector.
"""
from __future__ import annotations

import argparse
import json
import os
import platform as platform_mod
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_SRC_PATH = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)

REPO = Path(__file__).resolve().parent.parent
TEXTS = REPO / "bench" / "embedder_baseline" / "texts.json"
DEFAULT_OUT = REPO / "bench" / "results" / "embedder_latency.json"

DEFAULT_N_WARMUP = 5
DEFAULT_N_SAMPLES = 50
DEFAULT_N_ROUNDS = 3


def daemon_running() -> bool:
    state = Path.home() / ".iai-mcp" / ".daemon-state.json"
    try:
        pid = json.loads(state.read_text()).get("daemon_pid")
        if pid is None:
            return False
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def _percentile(sorted_samples: list[float], p: float) -> float:
    if not sorted_samples:
        raise ValueError("empty samples")
    idx = max(0, min(len(sorted_samples) - 1, int(round(p * len(sorted_samples))) - 1))
    return sorted_samples[idx]


def measure_latency(n_warmup: int, n_samples: int, n_rounds: int) -> dict:
    all_texts = json.loads(TEXTS.read_text())
    texts = [all_texts[i % len(all_texts)] for i in range(n_samples)]

    cold_start = time.perf_counter()
    from iai_mcp import __version__
    from iai_mcp.embed import Embedder

    embedder = Embedder()
    embedder.embed(texts[0])
    cold_ms = (time.perf_counter() - cold_start) * 1000.0

    for text in texts[:n_warmup]:
        embedder.embed(text)

    rounds: list[list[float]] = []
    for _ in range(n_rounds):
        samples: list[float] = []
        for text in texts:
            t0 = time.perf_counter()
            embedder.embed(text)
            samples.append((time.perf_counter() - t0) * 1000.0)
        rounds.append(sorted(samples))

    def across_rounds(p: float) -> float:
        return round(statistics.median(_percentile(r, p) for r in rounds), 2)

    return {
        "benchmark": "embedder_latency",
        "iai_mcp_version": __version__,
        "model": embedder.model_name,
        "platform": platform_mod.platform(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_warmup": n_warmup,
        "n_samples_per_round": n_samples,
        "n_rounds": n_rounds,
        "p50_ms": across_rounds(0.50),
        "p95_ms": across_rounds(0.95),
        "p99_ms": across_rounds(0.99),
        "cold_start_ms": round(cold_ms, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n-warmup", type=int, default=DEFAULT_N_WARMUP,
        help=f"texts embedded before the measurement (default: {DEFAULT_N_WARMUP})",
    )
    parser.add_argument(
        "--n-samples", type=int, default=DEFAULT_N_SAMPLES,
        help=f"texts per round (default: {DEFAULT_N_SAMPLES})",
    )
    parser.add_argument(
        "--n-rounds", type=int, default=DEFAULT_N_ROUNDS,
        help=f"number of rounds (default: {DEFAULT_N_ROUNDS})",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="output JSON path",
    )
    args = parser.parse_args(argv)

    if daemon_running():
        print(
            "The daemon is running and would distort the measurement.\n"
            "Run `iai-mcp daemon stop` and try again.",
            file=sys.stderr,
        )
        return 2

    result = measure_latency(args.n_warmup, args.n_samples, args.n_rounds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import os
from pathlib import Path

from tests.rss_rca import corpus as rss_corpus
from tests.rss_rca.phys_footprint_harness import (
    _build_synthetic_edges,
    _read_record_ids,
)

_SEED = 42
_N = 1500
_TOP_K = 5
_NUM_SEEDS = 6

_MAX_SPREAD_SIZE = _NUM_SEEDS * _TOP_K * (1 + _TOP_K)


def _redirect_env(tmp_path: Path) -> dict[str, str | None]:
    prev = {
        k: os.environ.get(k)
        for k in (
            "HOME", "IAI_MCP_STORE", "IAI_MCP_USER_MODEL_PATH",
            "IAI_MCP_CRYPTO_PASSPHRASE", "PYTHON_KEYRING_BACKEND",
        )
    }
    os.environ["HOME"] = str(tmp_path)
    os.environ["IAI_MCP_STORE"] = str(tmp_path / ".iai-mcp" / "hippo")
    os.environ["IAI_MCP_USER_MODEL_PATH"] = str(
        tmp_path / ".iai-mcp" / "user_model.json"
    )
    if not prev["IAI_MCP_CRYPTO_PASSPHRASE"]:
        os.environ["IAI_MCP_CRYPTO_PASSPHRASE"] = (
            "iai-mcp-recall-sublinear-deterministic-2026"
        )
    os.environ["PYTHON_KEYRING_BACKEND"] = "keyring.backends.fail.Keyring"
    (tmp_path / ".iai-mcp").mkdir(parents=True, exist_ok=True)
    return prev


def _restore_env(prev: dict[str, str | None]) -> None:
    for k, v in prev.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _spread_size_at_scale(tmp_path: Path, n: int) -> tuple[int, int]:
    prev_env = _redirect_env(tmp_path)
    store = None
    try:
        from iai_mcp import retrieve
        from iai_mcp.store import MemoryStore
        from iai_mcp.store._buffers import flush_edge_buffer, flush_record_buffer

        store_path = Path(os.environ["IAI_MCP_STORE"])
        store_path.mkdir(parents=True, exist_ok=True)
        store = MemoryStore(path=store_path)

        rss_corpus.build_corpus(
            store, n=n, seed=_SEED, dim=store.embed_dim,
            varied_tags=True, with_hv_payload=True,
        )
        flush_record_buffer(store)
        _build_synthetic_edges(store, n, edge_factor=1.3, seed=_SEED)
        flush_edge_buffer(store)

        graph, _assignment, _rich_club = retrieve.build_runtime_graph(store)

        all_ids = _read_record_ids(store)
        seeds = all_ids[:_NUM_SEEDS]
        spread = graph.two_hop_neighborhood_with_provenance(seeds, top_k=_TOP_K)
        return len(spread), len(all_ids)
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass
        _restore_env(prev_env)


def test_two_hop_spread_bounded_independent_of_corpus_size(tmp_path: Path) -> None:
    size_n, corpus_n = _spread_size_at_scale(tmp_path / "n", _N)
    size_2n, corpus_2n = _spread_size_at_scale(tmp_path / "twon", 2 * _N)

    assert corpus_n == _N
    assert corpus_2n == 2 * _N
    assert size_n > 0, "the two-hop spread returned nothing at N -- seed topology broken"
    print(
        f"two-hop spread size: N={_N} -> {size_n}, N={2 * _N} -> {size_2n} "
        f"(non-binding closed-form ceiling {_MAX_SPREAD_SIZE})"
    )

    assert size_n <= _MAX_SPREAD_SIZE, (
        f"spread size {size_n} at N={_N} exceeds the closed-form structural "
        f"cap {_MAX_SPREAD_SIZE} derived from seeds({_NUM_SEEDS}) x "
        f"top_k({_TOP_K})"
    )
    assert size_2n <= _MAX_SPREAD_SIZE, (
        f"spread size {size_2n} at N={2 * _N} exceeds the closed-form "
        f"structural cap {_MAX_SPREAD_SIZE} derived from "
        f"seeds({_NUM_SEEDS}) x top_k({_TOP_K})"
    )

    assert size_2n <= size_n * 1.5 + 1, (
        f"two-hop spread grew from {size_n} (N={_N}) to {size_2n} "
        f"(N={2 * _N}) -- candidate set is scaling with corpus size instead "
        f"of staying bounded by the seed/top_k structural cap"
    )

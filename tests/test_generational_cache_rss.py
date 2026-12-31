from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from test_store import _make  # noqa: E402

from tests.rss_rca.phys_footprint_harness import _phys_footprint_bytes  # noqa: E402

import iai_mcp.pipeline as _pipeline_mod  # noqa: E402
from iai_mcp.pipeline import recall_for_response  # noqa: E402
from iai_mcp.retrieve import build_runtime_graph  # noqa: E402
from iai_mcp.store import MemoryStore, flush_edge_buffer, flush_record_buffer  # noqa: E402
from iai_mcp.types import EMBED_DIM  # noqa: E402

N_RECORDS = 50_000
_SEED = 20260825
_PLATEAU_WINDOW = 5
_PLATEAU_TOLERANCE_BYTES = 6 * 1024 * 1024
_MAX_SAMPLES = 40

_RSS_HEADROOM_BUDGET_BYTES = 5 * 1024 * 1024


def _unit_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(EMBED_DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _populate(
    store: MemoryStore, n: int, seed: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IAI_MCP_TEST_NO_AUTOFLUSH", "1")
    rng = np.random.default_rng(seed)
    for i in range(n):
        v = rng.standard_normal(EMBED_DIM).astype(np.float32)
        v /= np.linalg.norm(v)
        store.insert(_make(text=f"rss plateau fixture record {i}", vec=v.tolist()))
    try:
        flush_record_buffer(store)
        flush_edge_buffer(store)
    except Exception:
        pass


def _plateau(sample_fn) -> int:
    samples: list[int] = []
    for _ in range(_MAX_SAMPLES):
        gc.collect()
        samples.append(sample_fn())
        if len(samples) >= _PLATEAU_WINDOW:
            window = samples[-_PLATEAU_WINDOW:]
            if max(window) - min(window) <= _PLATEAU_TOLERANCE_BYTES:
                return window[-1]
    return samples[-1]


@pytest.mark.slow
@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="phys_footprint is macOS-only (proc_pid_rusage)",
)
@pytest.mark.timeout(2400)
def test_records_cache_steady_state_rss_plateau_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(path=str(tmp_path / "store"))
    _populate(store, n=N_RECORDS, seed=_SEED, monkeypatch=monkeypatch)
    graph, assignment, rich_club = build_runtime_graph(store)

    monkeypatch.setattr(_pipeline_mod, "_age_penalty", lambda created_at: 0.0)

    cue_vecs = [_unit_vec(4000 + i) for i in range(5)]

    def _run_once(cue_vec: list[float]) -> None:
        recall_for_response(
            store=store,
            graph=graph,
            assignment=assignment,
            rich_club=rich_club,
            embedder=None,
            cue="rss plateau probe",
            session_id="rss-plateau-test",
            cue_embedding=list(cue_vec),
        )

    monkeypatch.setenv("IAI_MCP_GENERATIONAL_CACHE_OFF", "1")

    def _sample_off() -> int:
        for cv in cue_vecs:
            _run_once(cv)
        v = _phys_footprint_bytes()
        assert v is not None, "phys_footprint unavailable on this host"
        return v

    off_plateau = _plateau(_sample_off)

    monkeypatch.delenv("IAI_MCP_GENERATIONAL_CACHE_OFF", raising=False)

    def _sample_on() -> int:
        for cv in cue_vecs:
            _run_once(cv)
        v = _phys_footprint_bytes()
        assert v is not None, "phys_footprint unavailable on this host"
        return v

    on_plateau = _plateau(_sample_on)

    bound = off_plateau + _RSS_HEADROOM_BUDGET_BYTES
    assert on_plateau <= bound, (
        f"cache-warm steady-state phys_footprint {on_plateau} exceeds the "
        f"bound {bound} (= cache-off baseline {off_plateau} + committed "
        f"headroom {_RSS_HEADROOM_BUDGET_BYTES}) at N={N_RECORDS}"
    )

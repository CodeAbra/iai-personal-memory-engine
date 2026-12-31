from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests.rss_rca import harness

_N_RECORDS = 3000
_CYCLES = 3
_SLEEP_BUDGET_SEC = 60.0
_DEFERRED_EVENTS_PER_CYCLE = 100
_SEED = 42

_LEAK_BUDGET_BYTES = 150 * 1024 * 1024


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_settled_phys_footprint_bounded_across_cycles(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()

    harness.run(
        n=_N_RECORDS,
        cycles=_CYCLES,
        out=out,
        seed=_SEED,
        deferred_events_per_cycle=_DEFERRED_EVENTS_PER_CYCLE,
        sleep_budget_sec=_SLEEP_BUDGET_SEC,
    )

    sidecar = out / "settled-footprint.json"
    assert sidecar.exists(), f"settled-footprint.json missing at {sidecar}"
    rows = json.loads(sidecar.read_text(encoding="utf-8"))
    assert len(rows) == _CYCLES, (
        f"expected {_CYCLES} settled-footprint rows, got {len(rows)}: {rows}"
    )

    bad_cycles = [
        int(r["cycle"]) for r in rows
        if r.get("recall_index_rebuilt") is not True
    ]
    assert not bad_cycles, (
        f"cycle(s) {bad_cycles} did not force-rebuild the runtime-graph cache "
        f"-- the settled-footprint measurement below would exclude the "
        f"pipeline's largest allocator for those cycles. Per-cycle "
        f"completed_steps / recall_index_rebuilt: "
        f"{[(int(r['cycle']), r.get('completed_steps'), r.get('recall_index_rebuilt')) for r in rows]}"
    )

    if sys.platform != "darwin" or any(r.get("settled_phys") is None for r in rows):
        pytest.skip(
            "phys_footprint is macOS-only (proc_pid_rusage); this host cannot "
            "supply the watchdog's charged-memory metric"
        )

    phys_by_cycle = [int(r["settled_phys"]) for r in rows]
    baseline = phys_by_cycle[1]
    final = phys_by_cycle[-1]
    delta = final - baseline
    print(
        f"settled_phys series: {phys_by_cycle} bytes; cycle1->final delta "
        f"{delta} bytes ({delta / (1024 * 1024):.1f} MiB) against budget "
        f"{_LEAK_BUDGET_BYTES} bytes ({_LEAK_BUDGET_BYTES / (1024 * 1024):.0f} MiB)"
    )

    assert delta < _LEAK_BUDGET_BYTES, (
        f"settled phys_footprint grew {delta} bytes ({delta / (1024 * 1024):.1f} "
        f"MiB) from cycle 1 ({baseline} bytes) to the final cycle "
        f"({final} bytes), exceeding the calibrated budget of "
        f"{_LEAK_BUDGET_BYTES} bytes ({_LEAK_BUDGET_BYTES / (1024 * 1024):.0f} "
        f"MiB). Full per-cycle series: {phys_by_cycle}"
    )

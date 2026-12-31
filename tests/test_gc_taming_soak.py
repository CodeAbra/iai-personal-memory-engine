from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from tests.test_rss_regression import (
    _REPO,
    _settled_rss_per_cycle,
    _shipped_mimalloc_env,
)

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the harness diagnostic dump (vmmap) is darwin-only",
)

GC_TAMING_EXCESS_MEAN_DELTA_KIB_MAX = 60 * 1024
GC_TAMING_ON_MEAN_DELTA_KIB_MAX = 150 * 1024

_HARNESS_N = 1200
_HARNESS_CYCLES = 5
_HARNESS_SEED = 1337
_HARNESS_TIMEOUT_SEC = 3600


def _run_harness(out_dir: Path, *, gc_mode: str) -> subprocess.CompletedProcess:
    child_env = dict(os.environ)
    child_env.update(_shipped_mimalloc_env())
    args = [
        sys.executable,
        "-m",
        "tests.rss_rca.harness",
        "--n",
        str(_HARNESS_N),
        "--cycles",
        str(_HARNESS_CYCLES),
        "--out",
        str(out_dir),
        "--seed",
        str(_HARNESS_SEED),
        "--gc-mode",
        gc_mode,
    ]
    return subprocess.run(
        args,
        cwd=str(_REPO),
        env=child_env,
        capture_output=True,
        text=True,
        timeout=_HARNESS_TIMEOUT_SEC,
    )


def _settled_series(out_dir: Path, *, label: str) -> dict[int, int]:
    rca_log = out_dir / "rca-log.jsonl"
    assert rca_log.exists(), f"[{label}] harness did not write {rca_log}"

    settled_rss = _settled_rss_per_cycle(rca_log)
    assert set(settled_rss) == set(range(_HARNESS_CYCLES)), (
        f"[{label}] expected one post-cycle-settled sample per cycle "
        f"{sorted(range(_HARNESS_CYCLES))}, saw {sorted(settled_rss)}"
    )
    return settled_rss


def _mean_warm_delta_bytes(settled_rss: dict[int, int]) -> float:
    deltas = [
        settled_rss[c] - settled_rss[c - 1]
        for c in range(2, _HARNESS_CYCLES)
    ]
    assert deltas, (
        "need at least one warm-to-warm cycle pair (cycles >= 3) to measure "
        "a steady-state delta"
    )
    return sum(deltas) / len(deltas)


def _format_series(settled_rss: dict[int, int]) -> str:
    return ", ".join(
        f"cycle{c}={settled_rss[c] / (1024 * 1024):.1f}MiB"
        for c in sorted(settled_rss)
    )


@pytest.mark.slow
def test_gc_taming_plateau_holds_across_wake_sleep_cycles() -> None:
    off_dir = Path(tempfile.mkdtemp(prefix="iai-gc-taming-off-", dir="/tmp"))
    on_dir = Path(tempfile.mkdtemp(prefix="iai-gc-taming-on-", dir="/tmp"))
    try:
        off_proc = _run_harness(off_dir, gc_mode="off")
        assert off_proc.returncode == 0, (
            f"harness (taming OFF) exit {off_proc.returncode}\n"
            f"stderr (tail):\n{off_proc.stderr[-3000:]}"
        )
        off_settled = _settled_series(off_dir, label="taming-off-baseline")

        on_proc = _run_harness(on_dir, gc_mode="both")
        assert on_proc.returncode == 0, (
            f"harness (taming ON) exit {on_proc.returncode}\n"
            f"stderr (tail):\n{on_proc.stderr[-3000:]}"
        )
        on_settled = _settled_series(on_dir, label="taming-on")

        assert "gc_taming_applied" in (on_dir / "rca-log.jsonl").read_text(
            encoding="utf-8",
        ), (
            "harness (taming ON) never logged gc_taming_applied -- the flag "
            "was not actually exercised"
        )
        assert "gc_taming_applied" not in (off_dir / "rca-log.jsonl").read_text(
            encoding="utf-8",
        ), "harness (taming OFF) unexpectedly applied gc taming"

        off_mean = _mean_warm_delta_bytes(off_settled)
        on_mean = _mean_warm_delta_bytes(on_settled)
        excess = on_mean - off_mean

        evidence = (
            f"off_series=[{_format_series(off_settled)}] "
            f"off_mean_warm_delta={off_mean / (1024 * 1024):+.1f}MiB; "
            f"on_series=[{_format_series(on_settled)}] "
            f"on_mean_warm_delta={on_mean / (1024 * 1024):+.1f}MiB; "
            f"excess(on-off)={excess / (1024 * 1024):+.1f}MiB"
        )
        print(f"gc-taming soak: {evidence}")

        assert excess < GC_TAMING_EXCESS_MEAN_DELTA_KIB_MAX * 1024, (
            f"taming-ON mean warm-cycle RSS growth exceeds the taming-OFF "
            f"baseline by more than the ceiling: {evidence}, "
            f"ceiling={GC_TAMING_EXCESS_MEAN_DELTA_KIB_MAX / 1024:.0f} MiB. "
            "A real frozen-generation leak has returned -- fix the leak, do "
            "not raise the ceiling."
        )
        assert on_mean < GC_TAMING_ON_MEAN_DELTA_KIB_MAX * 1024, (
            f"taming-ON mean warm-cycle RSS growth exceeds its own absolute "
            f"backstop: {evidence}, "
            f"ceiling={GC_TAMING_ON_MEAN_DELTA_KIB_MAX / 1024:.0f} MiB."
        )
    finally:
        shutil.rmtree(off_dir, ignore_errors=True)
        shutil.rmtree(on_dir, ignore_errors=True)

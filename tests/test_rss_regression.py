from __future__ import annotations

import json
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the harness diagnostic dump (vmmap) is darwin-only",
)

_REPO = Path(__file__).resolve().parent.parent
HARNESS = _REPO / "tests" / "rss_rca" / "harness.py"
PACKAGED_PLIST = (
    _REPO / "src" / "iai_mcp" / "_deploy" / "launchd" / "com.iai-mcp.daemon.plist"
)

RSS_PLATEAU_DELTA_KIB_MAX = 100 * 1024

_HARNESS_N = 2000
_HARNESS_CYCLES = 3
_HARNESS_SEED = 42
_HARNESS_TIMEOUT_SEC = 3600


def test_threshold_constant_is_documented() -> None:
    assert isinstance(RSS_PLATEAU_DELTA_KIB_MAX, int)
    assert RSS_PLATEAU_DELTA_KIB_MAX > 0


def _shipped_mimalloc_env() -> dict[str, str]:
    rendered = PACKAGED_PLIST.read_text(encoding="utf-8").replace(
        "{USERNAME}", "fakeuser"
    )
    parsed = plistlib.loads(rendered.encode("utf-8"))
    env = parsed.get("EnvironmentVariables", {})
    mimalloc = {
        key: str(value)
        for key, value in env.items()
        if key.startswith("MIMALLOC_")
    }
    assert mimalloc, (
        "packaged plist carries no MIMALLOC_* EnvironmentVariables; the gate "
        "cannot measure the shipped decommit config without them"
    )
    return mimalloc


def _settled_rss_per_cycle(rca_log: Path) -> dict[int, int]:
    settled_rss: dict[int, int] = {}
    for raw in rca_log.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw.startswith("{"):
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if row.get("kind") != "sample":
            continue
        if row.get("step") != "post-cycle-settled":
            continue
        cycle = row.get("cycle_idx")
        rss = row.get("rss_bytes")
        if not isinstance(cycle, int) or not isinstance(rss, int):
            continue
        if cycle < 0:
            continue
        settled_rss[cycle] = rss
    return settled_rss


@pytest.mark.slow
def test_rss_steady_state_plateau_bounded() -> None:
    out_dir = Path(tempfile.mkdtemp(prefix="iai-rss-regression-", dir="/tmp"))

    child_env = dict(os.environ)
    child_env.update(_shipped_mimalloc_env())

    try:
        proc = subprocess.run(
            [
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
            ],
            cwd=str(_REPO),
            env=child_env,
            capture_output=True,
            text=True,
            timeout=_HARNESS_TIMEOUT_SEC,
        )
        assert proc.returncode == 0, (
            f"harness exit {proc.returncode}\nstderr (tail):\n{proc.stderr[-3000:]}"
        )

        rca_log = out_dir / "rca-log.jsonl"
        assert rca_log.exists(), f"harness did not write {rca_log}"

        settled_rss = _settled_rss_per_cycle(rca_log)
        assert set(settled_rss) == set(range(_HARNESS_CYCLES)), (
            f"expected one post-cycle-settled sample per cycle "
            f"{sorted(range(_HARNESS_CYCLES))}, saw {sorted(settled_rss)}"
        )

        ceiling_bytes = RSS_PLATEAU_DELTA_KIB_MAX * 1024
        worst_delta_bytes = None
        worst_pair = None
        for cycle in range(2, _HARNESS_CYCLES):
            delta = settled_rss[cycle] - settled_rss[cycle - 1]
            if worst_delta_bytes is None or delta > worst_delta_bytes:
                worst_delta_bytes = delta
                worst_pair = (cycle - 1, cycle)

        assert worst_delta_bytes is not None, (
            "need at least one warm-to-warm cycle pair (cycles >= 3) to measure "
            "a steady-state delta"
        )

        per_cycle = ", ".join(
            f"cycle{c}_settled={settled_rss[c] / (1024 * 1024):.1f}MiB"
            for c in sorted(settled_rss)
        )
        prev_c, cur_c = worst_pair
        assert worst_delta_bytes < ceiling_bytes, (
            "steady-state per-cycle settled RSS growth exceeded the ceiling: "
            f"{per_cycle}; worst warm delta cycle{prev_c}->cycle{cur_c}="
            f"{worst_delta_bytes / (1024 * 1024):+.1f} MiB, "
            f"ceiling={ceiling_bytes / (1024 * 1024):.0f} MiB. "
            "A real per-cycle leak has returned — fix the leak, do not raise "
            "the ceiling."
        )
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)

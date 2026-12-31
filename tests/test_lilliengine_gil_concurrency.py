from __future__ import annotations

from tests.conftest_shared import retry_once_on_assertion

import os
import sys
import threading
import time

import pytest

os.environ.setdefault("LILLI_FSYNC_MODE", "fast")


def _native_available() -> bool:
    try:
        from iai_mcp_native import engine  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _native_available(),
    reason="iai_mcp_native.engine submodule not installed (build the native wheel)",
)


_DDL = (
    "CREATE TABLE items ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "key TEXT NOT NULL, "
    "value TEXT NOT NULL)"
)
_INSERT = "INSERT INTO items (key, value) VALUES (?, ?)"
_SELECT_ALL = "SELECT id, key, value FROM items"

_POPULATE_ROWS = 80_000


def _open_engine(path: str):
    from iai_mcp_native import engine

    return engine.Connection.open(path, 384)


def _make_store(path: str, n: int = _POPULATE_ROWS) -> None:
    conn = _open_engine(path)
    conn.execute(_DDL)
    batch = [(f"key_{i}", f"value_{i}") for i in range(n)]
    conn.executemany(_INSERT, batch)
    conn.close()


def _max_gil_gap_during_scan(
    path: str,
    scan_wall_seconds: float = 1.0,
) -> tuple[float, float]:
    counter: list[int] = [0]
    run_flag: list[bool] = [True]
    gaps: list[float] = []

    def counter_thread() -> None:
        last = time.perf_counter()
        while run_flag[0]:
            now = time.perf_counter()
            gap = now - last
            gaps.append(gap)
            counter[0] += 1
            last = now

    ct = threading.Thread(target=counter_thread, daemon=True)
    ct.start()

    time.sleep(0.2)
    baseline_gaps = list(gaps)
    baseline_max = max(baseline_gaps) if baseline_gaps else 0.0
    gaps.clear()

    conn = _open_engine(path)
    deadline = time.perf_counter() + scan_wall_seconds
    while time.perf_counter() < deadline:
        conn.execute(_SELECT_ALL).fetchall()
    conn.close()

    run_flag[0] = False
    ct.join(timeout=2.0)

    scan_max = max(gaps) if gaps else 0.0
    return scan_max, baseline_max


@retry_once_on_assertion
def test_engine_scan_releases_gil(tmp_path):
    path = str(tmp_path / "scan.lilli")
    _make_store(path)

    warmup_conn = _open_engine(path)
    warmup_conn.execute(_SELECT_ALL).fetchall()
    warmup_conn.close()

    scan_max, baseline_max = _max_gil_gap_during_scan(path)

    bound_seconds = 0.060

    assert scan_max < bound_seconds, (
        f"counter thread saw a {scan_max * 1000:.1f} ms GIL gap during the engine "
        f"scan (baseline max gap: {baseline_max * 1000:.2f} ms, switch interval: "
        f"{sys.getswitchinterval() * 1000:.1f} ms). "
        f"Expected < {bound_seconds * 1000:.0f} ms — the GIL appears to be held "
        f"during store I/O, starving other Python threads."
    )

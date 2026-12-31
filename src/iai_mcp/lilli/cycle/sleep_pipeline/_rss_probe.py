from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any


def _own_rss_kib() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss // 1024)
    except Exception:  # noqa: BLE001
        return None


def _humansize_to_kib(token: str) -> int:
    token = token.strip()
    if not token:
        raise ValueError("empty size token")
    suffix = token[-1]
    if suffix == "G":
        return int(float(token[:-1]) * 1024 * 1024)
    if suffix == "M":
        return int(float(token[:-1]) * 1024)
    if suffix == "K":
        return int(float(token[:-1]))
    return int(float(token) // 1024)


def _parse_vmmap_summary(text: str) -> tuple[int | None, int | None]:
    region_count: int | None = None
    vm_allocate_kib: int | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("TOTAL"):
            try:
                region_count = int(line.split()[-1])
            except (IndexError, ValueError):
                pass
        elif line.startswith("VM_ALLOCATE"):
            try:
                vm_allocate_kib = _humansize_to_kib(line.split()[1])
            except (IndexError, ValueError):
                pass
    return region_count, vm_allocate_kib


def _vmmap_summary_counts() -> tuple[int | None, int | None]:
    if sys.platform != "darwin":
        return (None, None)
    try:
        proc = subprocess.run(
            ["/usr/bin/vmmap", "-summary", str(os.getpid())],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError):
        return (None, None)
    if proc.returncode != 0:
        return (None, None)
    return _parse_vmmap_summary(proc.stdout)


def _allocator_stats() -> dict[str, int]:
    out = {
        "numba_nrt_alloc_count": -1,
        "numba_nrt_free_count": -1,
    }
    try:
        import iai_mcp._numba  # noqa: F401
        from numba.core.runtime import nrt

        stats = nrt.rtsys.get_allocation_stats()
        out["numba_nrt_alloc_count"] = int(stats.alloc)
        out["numba_nrt_free_count"] = int(stats.free)
    except Exception:  # noqa: BLE001
        pass
    return out


def capture_step_snapshot(*, include_vmmap: bool = True) -> dict[str, Any]:
    try:
        region_count: int | None = None
        vm_allocate_kib: int | None = None
        if include_vmmap:
            region_count, vm_allocate_kib = _vmmap_summary_counts()
        snap: dict[str, Any] = {
            "rss_kib": _own_rss_kib(),
            "vmmap_region_count": region_count,
            "vm_allocate_kib": vm_allocate_kib,
            "t": time.monotonic(),
        }
        snap.update(_allocator_stats())
        return snap
    except Exception:  # noqa: BLE001
        return {
            "rss_kib": None,
            "vmmap_region_count": None,
            "vm_allocate_kib": None,
            "numba_nrt_alloc_count": -1,
            "numba_nrt_free_count": -1,
            "t": time.monotonic(),
        }

from __future__ import annotations

import tracemalloc
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from iai_mcp.hippo import HippoDB
from iai_mcp.types import EMBED_DIM


_N_RECORDS = 2000

_PEAK_ALLOC_CAP_BYTES_PER_RECORD: int = 1024


def _make_vec(seed: int) -> list[float]:
    rng = np.random.RandomState(seed)  # noqa: NPY002
    v = rng.randn(EMBED_DIM).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-10
    return v.tolist()


def _record_row(seed: int) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "id": str(uuid.UUID(int=seed + 10_000_000)),
        "tier": "episodic",
        "literal_surface": f"rss test record {seed}",
        "embedding": _make_vec(seed),
        "created_at": now,
    }


def _populate_store(tmp_path: Path, n: int) -> HippoDB:
    db = HippoDB(tmp_path)
    tbl = db.open_table("records")
    for i in range(n):
        tbl.add([_record_row(i)])
    return db


class _MinimalStore:
    def __init__(self, db: HippoDB, root: Path) -> None:
        self.db = db
        self.root = root
        self.user_id = "test"


def test_optimize_hippo_completes_without_error(tmp_path: Path) -> None:
    from iai_mcp.maintenance import optimize_hippo_storage

    db = _populate_store(tmp_path, _N_RECORDS)
    try:
        store = _MinimalStore(db, tmp_path)
        report = optimize_hippo_storage(store)
    finally:
        db.close()

    assert isinstance(report, dict), "optimize_hippo_storage must return a dict"
    for table_name, result in report.items():
        assert "error" not in result, (
            f"optimize_hippo_storage reported error on table {table_name!r}: "
            f"{result.get('error')}"
        )


def test_optimize_hippo_rebuild_alloc_bounded_in_caller(tmp_path: Path) -> None:
    from iai_mcp.maintenance import optimize_hippo_storage

    db = _populate_store(tmp_path, _N_RECORDS)
    try:
        store = _MinimalStore(db, tmp_path)

        optimize_hippo_storage(store)

        tracemalloc.start()
        try:
            optimize_hippo_storage(store)
            _current, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    finally:
        db.close()

    cap_bytes = _PEAK_ALLOC_CAP_BYTES_PER_RECORD * _N_RECORDS
    assert peak_bytes <= cap_bytes, (
        f"optimize_hippo_storage allocated {peak_bytes / 1024:.1f} KB peak in "
        f"the calling process for {_N_RECORDS} records "
        f"(cap={cap_bytes / 1024:.1f} KB = {_PEAK_ALLOC_CAP_BYTES_PER_RECORD} B/record).  "
        "The hnswlib index rebuild is running inline instead of in a child worker — "
        "it allocates the full numpy embedding matrix in the daemon process, "
        "causing RSS to spike above the watchdog ceiling on large corpora."
    )

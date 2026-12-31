from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generator

import numpy as np
import pytest

from iai_mcp.migrate import (
    MigrateReport,
    migrate_sqlite_to_lilli,
    verify_store_equality,
)


def _make_record(i: int, vec: list[float], *, created_at: datetime):
    from iai_mcp.types import MemoryRecord

    return MemoryRecord(
        id=uuid.uuid4(),
        tier="episodic",
        literal_surface=f"alice said thing number {i} about memory and graphs",
        aaak_index="",
        embedding=vec,
        community_id=None,
        centrality=0.0,
        detail_level=1,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[{"session_id": "sess", "role": "user"}],
        created_at=created_at,
        updated_at=created_at,
        tags=["role:user"],
        language="en",
    )


def _build_source_store(
    root: Path,
    *,
    monkeypatch: pytest.MonkeyPatch,
    n_records: int,
) -> str:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    monkeypatch.setenv("IAI_MCP_STORE", str(root))

    from iai_mcp.store import MemoryStore, flush_edge_buffer, flush_record_buffer

    store = MemoryStore(root)
    rng = np.random.RandomState(42)
    ids: list = []
    base = datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc)
    for i in range(n_records):
        vec = rng.randn(384).tolist()
        rec = _make_record(i, vec, created_at=base + timedelta(seconds=i))
        ids.append(rec.id)
        store.insert(rec)
    flush_record_buffer(store)

    edge_pairs = [(ids[i], ids[i + 1]) for i in range(min(n_records - 1, 30))]
    if n_records >= 10:
        edge_pairs += [
            (ids[0], ids[5]),
            (ids[3], ids[8]),
            (ids[1], ids[6]),
        ]
    store.boost_edges(edge_pairs)
    flush_edge_buffer(store)

    src_db = str(root / "hippo" / "brain.sqlite3")
    store.db.close()
    return src_db


def _crypto_key(root: Path) -> bytes:
    from iai_mcp.crypto import CryptoKey

    return CryptoKey(store_root=root).get_or_create()


@pytest.fixture
def migrated_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[str, Path, Path, bytes, MigrateReport], None, None]:
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()

    src_db = _build_source_store(
        src_root,
        monkeypatch=monkeypatch,
        n_records=40,
    )
    key = _crypto_key(src_root)

    report = migrate_sqlite_to_lilli(src_db, dst_root, batch=20)
    yield src_db, src_root, dst_root, key, report


def test_prewarm_report_done(migrated_store):
    _src_db, _src_root, _dst_root, _key, report = migrated_store
    assert report.prewarm_done is True, (
        "pre-warm did not complete (prewarm_done is False); "
        "first daemon boot will pay a cold rebuild"
    )
    assert report.prewarm_elapsed_sec > 0.0


def test_cache_file_exists(migrated_store):
    from iai_mcp import runtime_graph_cache

    _src_db, _src_root, dst_root, _key, _report = migrated_store
    cache_path = dst_root / runtime_graph_cache.CACHE_FILENAME
    assert cache_path.exists(), (
        f"cache file missing at {cache_path}; pre-warm did not write the cache"
    )


def test_cache_results_non_empty(migrated_store, monkeypatch: pytest.MonkeyPatch):
    from iai_mcp import runtime_graph_cache
    from iai_mcp.store import MemoryStore

    _src_db, _src_root, dst_root, _key, _report = migrated_store
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))

    store = MemoryStore(dst_root)
    try:
        results = runtime_graph_cache.try_load_cache_results(store)
        assert results is not None, (
            "try_load_cache_results returned None; cache is absent or fails the key gate"
        )
        centrality_map, payload_record_count = results
        assert len(centrality_map) > 0, "cached centrality map is empty"
        assert any(v != 0.0 for v in centrality_map.values()), (
            "all centrality values are zero; pre-warm built a degenerate cache"
        )
        assert payload_record_count > 0, "payload_record_count is 0 in the cache"
    finally:
        store.db.close()


def test_rebuild_not_needed(migrated_store, monkeypatch: pytest.MonkeyPatch):
    from iai_mcp.retrieve import _runtime_graph_rebuild_needed
    from iai_mcp.store import MemoryStore

    _src_db, _src_root, dst_root, _key, _report = migrated_store
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))

    store = MemoryStore(dst_root)
    try:
        rebuild_needed = _runtime_graph_rebuild_needed(store)
        assert rebuild_needed is False, (
            "_runtime_graph_rebuild_needed returned True on a freshly-migrated store; "
            "the first daemon boot will pay a cold rebuild"
        )
    finally:
        store.db.close()


def test_payload_record_count_within_drift(migrated_store, monkeypatch: pytest.MonkeyPatch):
    from iai_mcp import runtime_graph_cache
    from iai_mcp.retrieve import _within_drift_tolerance
    from iai_mcp.store import MemoryStore

    _src_db, _src_root, dst_root, _key, _report = migrated_store
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))

    store = MemoryStore(dst_root)
    try:
        results = runtime_graph_cache.try_load_cache_results(store)
        assert results is not None, "cache absent; cannot check payload_record_count"
        _centrality_map, payload_record_count = results
        active = store.active_records_count()
        assert payload_record_count == active, (
            f"payload_record_count ({payload_record_count}) != active records "
            f"({active}); drift gate would force a rebuild"
        )
        assert _within_drift_tolerance(payload_record_count, active), (
            "payload_record_count is outside drift tolerance; rebuild would fire anyway"
        )
    finally:
        store.db.close()


def test_six_dimension_verify_still_green(
    migrated_store, monkeypatch: pytest.MonkeyPatch
):
    src_db, src_root, dst_root, key, _report = migrated_store
    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)

    rep = verify_store_equality(src_db, dst_root, key, src_root=src_root)
    failures = [
        (dim, info.reason)
        for dim, info in rep.dimensions.items()
        if not info.ok
    ]
    assert not failures, (
        "6-dimension verify failed after pre-warm — pre-warm may have "
        f"mutated migrated data: {failures}"
    )

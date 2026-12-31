from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generator

import numpy as np
import pytest

from iai_mcp.migrate import MigrateReport, migrate_sqlite_to_lilli


def _make_record(i: int, vec: list[float], *, created_at: datetime):
    from iai_mcp.types import MemoryRecord

    return MemoryRecord(
        id=uuid.uuid4(),
        tier="episodic",
        literal_surface=f"alice recalls memory fragment number {i} about topology",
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
) -> tuple[str, list[float]]:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    monkeypatch.setenv("IAI_MCP_STORE", str(root))

    from iai_mcp.store import MemoryStore, flush_record_buffer

    store = MemoryStore(root)
    rng = np.random.RandomState(7)
    base = datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc)
    first_vec: list[float] | None = None
    for i in range(n_records):
        vec = rng.randn(384).tolist()
        if i == 0:
            first_vec = vec
        rec = _make_record(i, vec, created_at=base + timedelta(seconds=i))
        store.insert(rec)
    flush_record_buffer(store)

    src_db = str(root / "hippo" / "brain.sqlite3")
    store.db.close()
    assert first_vec is not None
    return src_db, first_vec


def _write_raw_cache(dst_root: Path, *, payload_record_count) -> None:
    from iai_mcp import runtime_graph_cache
    from iai_mcp.crypto import CryptoKey, encrypt_field

    data = {
        "cache_version": runtime_graph_cache.CACHE_VERSION,
        "key": [],
        "assignment": {"node_to_community": {}, "community_centroids": {}},
        "rich_club": [],
        "node_payload": {},
        "centrality": {"11111111-1111-1111-1111-111111111111": 0.5},
        "payload_record_count": payload_record_count,
        "max_degree": 0,
        "node_degrees": {},
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "generation": 0,
        "rebuild_timestamp": "",
    }
    key = CryptoKey(store_root=dst_root).get_or_create()
    plaintext = json.dumps(data)
    ciphertext = encrypt_field(plaintext, key, runtime_graph_cache._CACHE_AAD)
    cache_path = dst_root / runtime_graph_cache.CACHE_FILENAME
    cache_path.write_text(ciphertext, encoding="utf-8")


def _write_corrupt_cache(dst_root: Path) -> None:
    from iai_mcp import runtime_graph_cache

    cache_path = dst_root / runtime_graph_cache.CACHE_FILENAME
    cache_path.write_text("not a valid cache payload", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _migrate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    n_records: int = 30,
    pre_cache_writer=None,
) -> tuple[Path, Path, MigrateReport, list[float]]:
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()

    src_db, first_vec = _build_source_store(
        src_root, monkeypatch=monkeypatch, n_records=n_records
    )

    if pre_cache_writer is not None:
        dst_root.mkdir(parents=True, exist_ok=True)
        pre_cache_writer(dst_root)

    report = migrate_sqlite_to_lilli(src_db, dst_root, batch=10)
    return dst_root, src_root, report, first_vec


def test_mismatch_cache_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from iai_mcp import runtime_graph_cache

    dst_root, _src_root, report, _first_vec = _migrate(
        tmp_path,
        monkeypatch,
        n_records=30,
        pre_cache_writer=lambda root: _write_raw_cache(root, payload_record_count=38631),
    )

    cache_path = dst_root / runtime_graph_cache.CACHE_FILENAME
    assert report.cache_deleted is True, (
        f"expected the stale (38631 vs ~30) cache to be deleted; "
        f"got cache_deleted={report.cache_deleted}, reason={report.cache_invalidation_reason}"
    )
    assert report.cache_invalidation_reason == "drift"
    if cache_path.exists():
        results = _read_raw_payload_count(dst_root)
        assert results != 38631


def _read_raw_payload_count(dst_root: Path):
    from iai_mcp import runtime_graph_cache
    from iai_mcp.crypto import CryptoKey, decrypt_field

    cache_path = dst_root / runtime_graph_cache.CACHE_FILENAME
    raw = cache_path.read_text(encoding="utf-8")
    key = CryptoKey(store_root=dst_root).get_or_create()
    plaintext = decrypt_field(raw, key, runtime_graph_cache._CACHE_AAD)
    data = json.loads(plaintext)
    return data.get("payload_record_count")


def test_matching_cache_left_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    n_records = 30
    captured_hash: dict[str, str] = {}

    def _pre_cache_writer(root: Path) -> None:
        _write_raw_cache(root, payload_record_count=n_records)
        captured_hash["sha256"] = _sha256(root / "runtime_graph_cache.json")

    dst_root, _src_root, report, _first_vec = _migrate(
        tmp_path,
        monkeypatch,
        n_records=n_records,
        pre_cache_writer=_pre_cache_writer,
    )

    assert report.cache_deleted is False, (
        f"a within-tolerance cache must not be deleted; reason={report.cache_invalidation_reason}"
    )
    assert report.cache_invalidation_reason == "within_tolerance"

def test_matching_cache_untouched_when_prewarm_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from iai_mcp.migrate import _to_lilli as to_lilli_mod

    n_records = 30
    captured_hash: dict[str, str] = {}

    def _pre_cache_writer(root: Path) -> None:
        _write_raw_cache(root, payload_record_count=n_records)
        captured_hash["sha256"] = _sha256(root / "runtime_graph_cache.json")

    monkeypatch.setattr(
        to_lilli_mod,
        "_prewarm_graph_cache",
        lambda dst_root, report, peak_rss, *, src_root=None: peak_rss,
    )

    dst_root, _src_root, report, _first_vec = _migrate(
        tmp_path,
        monkeypatch,
        n_records=n_records,
        pre_cache_writer=_pre_cache_writer,
    )

    assert report.cache_deleted is False
    assert report.cache_invalidation_reason == "within_tolerance"

    cache_path = dst_root / "runtime_graph_cache.json"
    assert cache_path.exists(), "matching cache must survive migrate untouched"
    assert _sha256(cache_path) == captured_hash["sha256"], (
        "byte-identical cache expected pre/post migrate for a within-tolerance fingerprint"
    )


def test_corrupt_cache_deleted_migrate_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dst_root, _src_root, report, _first_vec = _migrate(
        tmp_path,
        monkeypatch,
        n_records=25,
        pre_cache_writer=_write_corrupt_cache,
    )

    assert report.cache_deleted is True
    assert report.cache_invalidation_reason == "unreadable"
    assert report.rows_copied.get("records", 0) == 25


@pytest.mark.parametrize("driver_env", [None, "lilli"])
def test_no_cache_recall_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, driver_env
):
    from iai_mcp import runtime_graph_cache
    from iai_mcp.store import MemoryStore

    dst_root, _src_root, _report, first_vec = _migrate(tmp_path, monkeypatch, n_records=20)

    cache_path = dst_root / runtime_graph_cache.CACHE_FILENAME
    cache_path.unlink(missing_ok=True)
    assert not cache_path.exists()

    if driver_env is None:
        monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)
    else:
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", driver_env)
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))

    store = MemoryStore(dst_root)
    try:
        hits = store.query_similar(first_vec, k=5)
        assert len(hits) > 0, (
            "expected hits > 0 from the ANN-only degrade path with no "
            "runtime_graph_cache present; got zero hits"
        )
    finally:
        store.db.close()


def test_boundary_within_tolerance_minus_one_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from iai_mcp.retrieve import _drift_tolerance, _within_drift_tolerance

    n_records = 30
    tolerance = _drift_tolerance(n_records)
    boundary_cached_count = n_records + tolerance
    assert _within_drift_tolerance(boundary_cached_count, n_records) is True

    def _pre_cache_writer(root: Path) -> None:
        _write_raw_cache(root, payload_record_count=boundary_cached_count)

    _dst_root, _src_root, report, _first_vec = _migrate(
        tmp_path,
        monkeypatch,
        n_records=n_records,
        pre_cache_writer=_pre_cache_writer,
    )

    assert report.cache_deleted is False
    assert report.cache_invalidation_reason == "within_tolerance"


def test_boundary_tolerance_plus_one_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from iai_mcp.retrieve import _drift_tolerance, _within_drift_tolerance

    n_records = 30
    tolerance = _drift_tolerance(n_records)
    boundary_cached_count = n_records + tolerance + 1
    assert _within_drift_tolerance(boundary_cached_count, n_records) is False

    def _pre_cache_writer(root: Path) -> None:
        _write_raw_cache(root, payload_record_count=boundary_cached_count)

    _dst_root, _src_root, report, _first_vec = _migrate(
        tmp_path,
        monkeypatch,
        n_records=n_records,
        pre_cache_writer=_pre_cache_writer,
    )

    assert report.cache_deleted is True
    assert report.cache_invalidation_reason == "drift"

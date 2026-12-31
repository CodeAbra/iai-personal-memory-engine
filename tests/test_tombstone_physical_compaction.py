from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
import pytest

from iai_mcp.store import MemoryStore, RECORDS_TABLE
from iai_mcp.store._buffers import flush_record_buffer
from iai_mcp.types import MemoryRecord

_DIM = 32


@pytest.fixture(autouse=True)
def _small_embed_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IAI_MCP_EMBED_DIM", str(_DIM))


def _unit_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(_DIM).astype(np.float32)
    v /= np.linalg.norm(v)
    return v


def _make_record(vec: np.ndarray, *, created_at: datetime) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface="fixture record for alice",
        aaak_index="",
        embedding=vec.tolist(),
        community_id=None,
        centrality=0.1,
        detail_level=2,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=created_at,
        updated_at=created_at,
        tags=[],
        language="en",
    )


class _PipelineShim:
    def __init__(self, store: MemoryStore, fixed_now: datetime) -> None:
        self._store = store
        self._fixed_now = fixed_now

    def _check_interrupt(self, *_args, **_kwargs) -> bool:
        return False

    def _now(self) -> datetime:
        return self._fixed_now


def _seed_store(
    store: MemoryStore,
    *,
    n_live: int,
    n_long_hidden: int,
    n_fresh_hidden: int,
    now: datetime,
    long_hidden_sec: int,
) -> dict[str, list]:
    rng = np.random.default_rng(7)
    ids: dict[str, list] = {"live": [], "long_hidden": [], "fresh_hidden": []}

    tbl = store.db.open_table(RECORDS_TABLE)

    for kind, count in (
        ("live", n_live),
        ("long_hidden", n_long_hidden),
        ("fresh_hidden", n_fresh_hidden),
    ):
        for _ in range(count):
            rec = _make_record(_unit_vec(rng), created_at=now)
            store.insert(rec)
            ids[kind].append(rec.id)

    flush_record_buffer(store)

    long_ago = now - timedelta(seconds=long_hidden_sec)
    long_ago_str = long_ago.strftime("%Y-%m-%d %H:%M:%S")
    for rid in ids["long_hidden"]:
        tbl.update(where=f"id = '{rid}'", values={"tombstoned_at": long_ago_str})

    now_str = now.strftime("%Y-%m-%d %H:%M:%S")
    for rid in ids["fresh_hidden"]:
        tbl.update(where=f"id = '{rid}'", values={"tombstoned_at": now_str})

    return ids


def _count_hidden(tbl, rid) -> int:
    return tbl.count_rows(filter=f"id = '{rid}' AND tombstoned_at IS NOT NULL")


def _native_available() -> bool:
    try:
        from iai_mcp_native import engine  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(
    not _native_available(),
    reason="iai_mcp_native.engine submodule not installed (build the native wheel)",
)
def test_grace_window_tombstones_bloat_live_scan_surface(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_ERASURE_TOMBSTONE_TTL_SEC", "604800")
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    store = MemoryStore(path=tmp_path)
    try:
        n_live, n_hidden = 200, 200
        _seed_store(
            store,
            n_live=n_live,
            n_long_hidden=0,
            n_fresh_hidden=n_hidden,
            now=now,
            long_hidden_sec=604800,
        )

        tbl = store.db.open_table(RECORDS_TABLE)
        physical_before = tbl.count_rows()
        assert physical_before == n_live + n_hidden

        from iai_mcp.lilli.cycle.sleep_pipeline._optimize import step_compact_hippo

        done, info = step_compact_hippo(_PipelineShim(store, now), None)
        assert done is True

        physical_after = tbl.count_rows()
        assert physical_after == physical_before, (
            "compaction must not delete a hidden row"
        )

        conn = store.db._conn
        if not hasattr(conn, "cells_visited_count"):
            pytest.skip("cells_visited_count() not available on this connection")

        from iai_mcp.hippo._recall import _DIRECT_RECENCY_SQL_LIMITED

        conn.execute(_DIRECT_RECENCY_SQL_LIMITED, (n_live,)).fetchall()
        conn.reset_cells_visited_count()
        conn.execute(_DIRECT_RECENCY_SQL_LIMITED, (n_live,)).fetchall()
        visited = conn.cells_visited_count()

        assert visited == 0, (
            f"expected the recency query (LIMIT={n_live}, exactly the live "
            f"row count) to be fully index-served (0 cells visited) by the "
            f"indexed `live` column; got {visited} cells visited out of "
            f"{physical_after} physical rows -- if this is nonzero, the query "
            f"is falling back to a sequential scan instead of the live index."
        )
    finally:
        store.close()


def test_compaction_never_deletes_hidden_rows(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IAI_MCP_ERASURE_TOMBSTONE_TTL_SEC", "60")
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    store = MemoryStore(path=tmp_path)
    try:
        n_hidden = 250
        _seed_store(
            store,
            n_live=10,
            n_long_hidden=n_hidden,
            n_fresh_hidden=0,
            now=now,
            long_hidden_sec=180,
        )

        tbl = store.db.open_table(RECORDS_TABLE)
        assert tbl.count_rows() == 10 + n_hidden

        from iai_mcp.hippo._table import HippoTable

        delete_calls: list[str] = []
        original_delete = HippoTable.delete

        def _recording_delete(self, where: str) -> None:
            if self._name == RECORDS_TABLE:
                delete_calls.append(where)
            return original_delete(self, where)

        monkeypatch.setattr(HippoTable, "delete", _recording_delete)

        from iai_mcp.lilli.cycle.sleep_pipeline._optimize import step_compact_hippo

        done, info = step_compact_hippo(_PipelineShim(store, now), None)
        assert done is True

        remaining = tbl.count_rows()
        assert remaining == 10 + n_hidden, (
            f"compaction deleted {10 + n_hidden - remaining} hidden rows"
        )
        assert delete_calls == [], f"DELETE on the records table: {delete_calls}"
    finally:
        store.close()


def test_migrate_finalize_is_verbatim_no_compaction(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    monkeypatch.setenv("IAI_MCP_ERASURE_TOMBSTONE_TTL_SEC", "60")
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    src_store = MemoryStore(path=src_root)
    n_live, n_long, n_fresh = 15, 40, 10
    _seed_store(
        src_store,
        n_live=n_live,
        n_long_hidden=n_long,
        n_fresh_hidden=n_fresh,
        now=now,
        long_hidden_sec=3660,
    )
    src_tbl = src_store.db.open_table(RECORDS_TABLE)
    src_physical = src_tbl.count_rows()
    assert src_physical == n_live + n_long + n_fresh
    src_db_path = str(src_root / "hippo" / "brain.sqlite3")
    src_store.db.close()

    from iai_mcp.migrate import migrate_sqlite_to_lilli

    report = migrate_sqlite_to_lilli(src_db_path, dst_root, batch=20)
    assert report.rows_copied.get("records") == src_physical, (
        "verbatim-copy contract: every row (live + hidden, any age) is "
        "copied as-is"
    )

    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))
    from iai_mcp.hippo import HippoDB

    dst = HippoDB(dst_root)
    try:
        with dst._conn_lock:
            dst_physical = int(
                dst._conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            )
    finally:
        dst.close()

    assert dst_physical == src_physical, (
        f"expected a verbatim copy, so dst_physical == src_physical; got "
        f"src_physical={src_physical} ({n_live} live + {n_long} long-hidden + "
        f"{n_fresh} freshly hidden), dst_physical={dst_physical}"
    )


def test_migrate_verify_green_with_aged_tombstones(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    monkeypatch.setenv("IAI_MCP_ERASURE_TOMBSTONE_TTL_SEC", "60")
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    src_store = MemoryStore(path=src_root)
    n_live, n_long, n_fresh = 10, 5, 3
    long_hidden_sec = 3660
    ids = _seed_store(
        src_store,
        n_live=n_live,
        n_long_hidden=n_long,
        n_fresh_hidden=n_fresh,
        now=now,
        long_hidden_sec=long_hidden_sec,
    )

    rng = np.random.default_rng(13)
    pinned_rec = _make_record(_unit_vec(rng), created_at=now)
    src_store.insert(pinned_rec)
    flush_record_buffer(src_store)
    long_ago = now - timedelta(seconds=long_hidden_sec)
    long_ago_str = long_ago.strftime("%Y-%m-%d %H:%M:%S")
    src_tbl = src_store.db.open_table(RECORDS_TABLE)
    src_tbl.update(
        where=f"id = '{pinned_rec.id}'",
        values={"tombstoned_at": long_ago_str, "pinned": True},
    )

    src_physical = src_tbl.count_rows()
    assert src_physical == n_live + n_long + n_fresh + 1

    from iai_mcp.crypto import CryptoKey

    key = CryptoKey(store_root=src_root).get_or_create()
    src_db_path = str(src_root / "hippo" / "brain.sqlite3")
    src_store.db.close()

    from iai_mcp.migrate import migrate_sqlite_to_lilli, verify_store_equality

    migrate_sqlite_to_lilli(src_db_path, dst_root, batch=20)

    verify_report = verify_store_equality(src_db_path, dst_root, key, src_root=src_root)
    assert verify_report.ok is True, {
        name: dim.reason for name, dim in verify_report.dimensions.items()
    }

    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))
    from iai_mcp.hippo import HippoDB

    dst = HippoDB(dst_root)
    try:
        with dst._conn_lock:
            dst_physical = int(
                dst._conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            )
    finally:
        dst.close()
    assert dst_physical == src_physical, (
        "hidden rows (the pinned one included) must be present verbatim "
        "immediately after migrate"
    )

    dst_store = MemoryStore(path=dst_root)
    try:
        from iai_mcp.lilli.cycle.sleep_pipeline._optimize import step_compact_hippo

        done, _info = step_compact_hippo(_PipelineShim(dst_store, now), None)
        assert done is True

        tbl = dst_store.db.open_table(RECORDS_TABLE)
        for rid in ids["long_hidden"]:
            assert _count_hidden(tbl, rid) == 1, (
                f"long-hidden record {rid} must still be present and hidden "
                f"after compaction"
            )
        pinned_row = tbl.count_rows(
            filter=f"id = '{pinned_rec.id}' AND tombstoned_at IS NULL",
        )
        assert pinned_row == 1, "the pinned hidden record must be live again"
    finally:
        dst_store.close()


def test_compaction_keeps_every_row(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IAI_MCP_ERASURE_TOMBSTONE_TTL_SEC", "60")
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    store = MemoryStore(path=tmp_path)
    try:
        ids = _seed_store(
            store,
            n_live=12,
            n_long_hidden=18,
            n_fresh_hidden=9,
            now=now,
            long_hidden_sec=3660,
        )

        from iai_mcp.lilli.cycle.sleep_pipeline._optimize import step_compact_hippo

        done, info = step_compact_hippo(_PipelineShim(store, now), None)
        assert done is True

        tbl = store.db.open_table(RECORDS_TABLE)

        missing = [
            rid for kind in ids.values() for rid in kind
            if tbl.count_rows(filter=f"id = '{rid}'") != 1
        ]
        assert not missing, f"compaction deleted {len(missing)} rows"
        for rid in ids["live"]:
            assert _count_hidden(tbl, rid) == 0, f"live record {rid} was hidden"
        for rid in ids["long_hidden"] + ids["fresh_hidden"]:
            assert _count_hidden(tbl, rid) == 1, (
                f"hidden record {rid} must stay hidden through compaction"
            )
    finally:
        store.close()


def test_compaction_keeps_every_row_on_stdlib(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    monkeypatch.setenv("IAI_MCP_ERASURE_TOMBSTONE_TTL_SEC", "60")
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    store = MemoryStore(path=tmp_path)
    try:
        assert store.db.storage_driver == "stdlib"
        n_live, n_hidden = 8, 12
        ids = _seed_store(
            store,
            n_live=n_live,
            n_long_hidden=n_hidden,
            n_fresh_hidden=0,
            now=now,
            long_hidden_sec=3660,
        )

        from iai_mcp.lilli.cycle.sleep_pipeline._optimize import step_compact_hippo

        done, info = step_compact_hippo(_PipelineShim(store, now), None)
        assert done is True

        tbl = store.db.open_table(RECORDS_TABLE)
        assert tbl.count_rows() == n_live + n_hidden
        for rid in ids["live"]:
            assert tbl.count_rows(filter=f"id = '{rid}'") == 1
        for rid in ids["long_hidden"]:
            assert _count_hidden(tbl, rid) == 1
    finally:
        store.close()

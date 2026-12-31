from __future__ import annotations

import sqlite3
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


def _native_available() -> bool:
    try:
        from iai_mcp_native import engine  # noqa: F401

        return True
    except ImportError:
        return False


_HAVE_CELLS_COUNTER = False
if _native_available():
    try:
        from iai_mcp_native import engine as _probe_engine

        _c = _probe_engine.Connection.open(
            str(Path(tempfile.mkdtemp()) / "probe.db"), 384
        )
        _HAVE_CELLS_COUNTER = hasattr(_c, "cells_visited_count")
    except Exception:  # noqa: BLE001
        _HAVE_CELLS_COUNTER = False


_DDL_RECORDS = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL, "
    "tier TEXT, "
    "created_at TEXT, "
    "tombstoned_at TEXT, "
    "live INTEGER, "
    "embedding_pending INTEGER"
    ")"
)

_INSERT = (
    "INSERT INTO records (id, tier, created_at, tombstoned_at, live, embedding_pending)"
    " VALUES (?, ?, ?, ?, ?, ?)"
)

_LIVE_ROWS_SQL_LIMITED = (
    "SELECT id, tier, created_at,"
    " COALESCE(embedding_pending, 0) AS embedding_pending"
    " FROM records WHERE live = 1"
    " ORDER BY created_at DESC LIMIT ?"
)

_FULL_SCAN_REFERENCE_SQL = (
    "SELECT id, tier, created_at,"
    " COALESCE(embedding_pending, 0) AS embedding_pending"
    " FROM records"
    " WHERE tombstoned_at IS NULL AND id != 'sentinel-never-matches-0000'"
    " ORDER BY created_at DESC LIMIT ?"
)

_LIMIT = 50


def _make_rows(n_live: int = 2400, n_tombstoned: int = 600) -> list[tuple]:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows: list[tuple] = []
    total = n_live + n_tombstoned
    for i in range(total):
        rid = str(uuid.uuid4())
        created_at = (base + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
        tombstoned_at = "2020-01-01 00:00:00" if (i % 5 == 0) else None
        live = 0 if tombstoned_at is not None else 1
        rows.append((rid, "episodic", created_at, tombstoned_at, live, 0))
    return rows


def _engine_conn(tmp_path: Path):
    from iai_mcp_native import engine

    conn = engine.Connection.open(str(tmp_path / "live_rows.db"), 384)
    assert isinstance(conn, engine.Connection), (
        "connection under test is not the Rust engine.Connection -- "
        "refusing to run a false-green proof against a different engine"
    )
    return conn


def _seed_engine(conn, rows: list[tuple]) -> None:
    conn.execute(_DDL_RECORDS)
    conn.execute("CREATE INDEX idx_records_created_at ON records(created_at)")
    conn.execute("CREATE INDEX idx_records_live ON records(live)")
    conn.execute("BEGIN")
    for row in rows:
        conn.execute(_INSERT, list(row))
    conn.execute("COMMIT")


def _seed_sqlite3(rows: list[tuple]) -> sqlite3.Connection:
    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(_DDL_RECORDS)
    sq.execute("CREATE INDEX idx_records_created_at ON records(created_at)")
    sq.execute("CREATE INDEX idx_records_live ON records(live)")
    sq.executemany(_INSERT, rows)
    sq.commit()
    return sq


def _norm(rows) -> list[tuple]:
    return [tuple(r) for r in rows]


@pytest.mark.skipif(
    not _native_available(),
    reason="iai_mcp_native.engine submodule not installed (build the native wheel)",
)
def test_live_rows_filter_byte_identical_to_full_scan_reference(tmp_path: Path) -> None:
    rows = _make_rows()
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)

    under_test = _norm(eng.execute(_LIVE_ROWS_SQL_LIMITED, [_LIMIT]).fetchall())
    reference = _norm(eng.execute(_FULL_SCAN_REFERENCE_SQL, [_LIMIT]).fetchall())

    assert under_test == reference, (
        "the live-rows filter (live = 1, ORDER BY created_at DESC) must return "
        "byte-identical rows to the full-corpus reference over the same "
        "logical predicate expressed against tombstoned_at -- the correctness "
        "bar, independent of which path (sweep or index) resolves the query"
    )
    assert len(under_test) == _LIMIT, (
        "expected exactly LIMIT live rows returned from the seeded corpus"
    )


@pytest.mark.skipif(
    not _native_available(),
    reason="iai_mcp_native.engine submodule not installed (build the native wheel)",
)
def test_live_rows_filter_byte_identical_to_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows()
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    eng_rows = _norm(eng.execute(_LIVE_ROWS_SQL_LIMITED, [_LIMIT]).fetchall())
    sq_rows = _norm(sq.execute(_LIVE_ROWS_SQL_LIMITED, (_LIMIT,)).fetchall())

    assert eng_rows == sq_rows, (
        f"engine and sqlite3 disagree on the live-rows filter result set:\n"
        f"  engine only : {[r for r in eng_rows if r not in sq_rows]}\n"
        f"  sqlite3 only: {[r for r in sq_rows if r not in eng_rows]}"
    )


@pytest.mark.skipif(
    not (_native_available() and _HAVE_CELLS_COUNTER),
    reason="native engine with cells_visited_count() required",
)
def test_cells_visited_counter_discriminates_index_served(tmp_path: Path) -> None:
    rows = _make_rows()
    conn = _engine_conn(tmp_path)
    conn.execute(_DDL_RECORDS)
    conn.execute("CREATE INDEX idx_records_id ON records(id)")
    conn.execute("BEGIN")
    for row in rows:
        conn.execute(_INSERT, list(row))
    conn.execute("COMMIT")

    target_id = rows[len(rows) // 2][0]
    sql = "SELECT id, tier FROM records WHERE id = ? LIMIT 1"
    conn.execute(sql, [target_id]).fetchall()
    conn.reset_cells_visited_count()
    result = conn.execute(sql, [target_id]).fetchall()

    assert len(result) == 1
    visited = conn.cells_visited_count()
    assert visited < len(rows) // 10, (
        f"an id point-lookup must be index-served (near-zero cells visited), "
        f"but visited {visited} of {len(rows)} cells -- the cells-visited "
        f"oracle is not discriminating index-served from a linear sweep"
    )


@pytest.mark.skipif(
    not (_native_available() and _HAVE_CELLS_COUNTER),
    reason="native engine with cells_visited_count() required",
)
def test_live_rows_filter_visits_only_limit_cells_warm(tmp_path: Path) -> None:
    rows = _make_rows()
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    corpus = len(rows)

    conn.execute(_LIVE_ROWS_SQL_LIMITED, [_LIMIT]).fetchall()
    conn.reset_cells_visited_count()

    conn.execute(_LIVE_ROWS_SQL_LIMITED, [_LIMIT]).fetchall()
    visited = conn.cells_visited_count()

    ceiling = _LIMIT * 4
    assert visited <= ceiling, (
        f"the warm live-rows recency query visited {visited} cells out of a "
        f"{corpus}-row corpus (LIMIT={_LIMIT}); an index-served query must "
        f"visit <= {ceiling} (O(LIMIT)). Visiting ~corpus means the live-flag "
        f"equality is still forcing a linear column-selective sweep instead "
        f"of resolving through the indexed candidate-row path."
    )


@pytest.mark.skipif(
    not (_native_available() and _HAVE_CELLS_COUNTER),
    reason="native engine with cells_visited_count() required",
)
def test_live_rows_filter_no_longer_visits_full_corpus(tmp_path: Path) -> None:
    rows = _make_rows()
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    corpus = len(rows)
    conn.execute(_LIVE_ROWS_SQL_LIMITED, [_LIMIT]).fetchall()
    conn.reset_cells_visited_count()
    conn.execute(_LIVE_ROWS_SQL_LIMITED, [_LIMIT]).fetchall()
    visited = conn.cells_visited_count()

    assert visited < corpus, (
        f"expected the live-rows recency query to resolve through the "
        f"indexed candidate-row path (fewer than the {corpus}-row corpus "
        f"visited); it visited {visited}. This means the live-flag equality "
        f"regressed to a linear column-selective sweep."
    )


def test_live_rows_filter_stdlib_noop_arm() -> None:
    rows = _make_rows()
    sq = _seed_sqlite3(rows)

    result = sq.execute(_LIVE_ROWS_SQL_LIMITED, (_LIMIT,)).fetchall()

    n_live = sum(1 for r in rows if r[3] is None)
    assert len(result) == min(n_live, _LIMIT)
    live_ids = {r[0] for r in rows if r[3] is None}
    for row in result:
        assert row["id"] in live_ids, (
            f"row {row['id']!r} returned by the live-rows filter is not in "
            f"the seeded live set"
        )


@pytest.mark.skipif(
    not _native_available(),
    reason="iai_mcp_native.engine submodule not installed (build the native wheel)",
)
def test_fresh_migrate_lands_live_column_populated_before_first_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from iai_mcp.migrate import migrate_sqlite_to_lilli

    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()

    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    from iai_mcp.store import MemoryStore, flush_record_buffer
    from iai_mcp.types import MemoryRecord
    import numpy as np

    src_store = MemoryStore(src_root)
    rng = np.random.RandomState(7)
    base = datetime(2026, 2, 1, tzinfo=timezone.utc)
    n_records = 40
    for i in range(n_records):
        rec = MemoryRecord(
            id=uuid.uuid4(),
            tier="episodic",
            literal_surface=f"pre-live-column capture number {i}",
            aaak_index="",
            embedding=rng.randn(384).tolist(),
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
            created_at=base + timedelta(seconds=i),
            updated_at=base + timedelta(seconds=i),
            tags=["role:user"],
            language="en",
        )
        src_store.insert(rec)
    flush_record_buffer(src_store)

    with src_store.db._conn_lock:
        src_store.db._conn.execute("UPDATE records SET live = NULL")
        src_store.db._conn.execute(
            "DELETE FROM _hippo_meta WHERE key = 'live_flag_backfill_done'"
        )
        src_store.db._conn.commit()
    src_db_path = str(src_root / "hippo" / "brain.sqlite3")
    src_store.db.close()

    report = migrate_sqlite_to_lilli(src_db_path, dst_root, batch=20)
    assert report.rows_copied.get("records") == n_records

    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))
    dst_store = MemoryStore(dst_root)
    try:
        with dst_store.db._conn_lock:
            unset_rows = dst_store.db._conn.execute(
                "SELECT COUNT(*) FROM records WHERE live IS NULL"
            ).fetchone()
            live_rows = dst_store.db._conn.execute(
                "SELECT COUNT(*) FROM records WHERE live = 1"
            ).fetchone()
        assert int(unset_rows[0]) == 0, (
            f"expected zero rows with live IS NULL after the first open of a "
            f"fresh-migrated store; found {unset_rows[0]} -- the boot backfill "
            f"did not populate the live column before the first recall"
        )
        assert int(live_rows[0]) == n_records, (
            f"expected all {n_records} migrated rows to be live (none "
            f"tombstoned); found {live_rows[0]} rows with live = 1"
        )

        conn = dst_store.db._conn
        if hasattr(conn, "cells_visited_count"):
            conn.execute(_LIVE_ROWS_SQL_LIMITED, [_LIMIT]).fetchall()
            conn.reset_cells_visited_count()
            conn.execute(_LIVE_ROWS_SQL_LIMITED, [_LIMIT]).fetchall()
            visited = conn.cells_visited_count()
            assert visited < n_records, (
                f"the first recall on a fresh-migrated store visited "
                f"{visited} cells out of a {n_records}-row corpus -- the "
                f"live column was not populated in time to ride the index"
            )
    finally:
        dst_store.db.close()


@pytest.mark.skipif(
    not _native_available(),
    reason="iai_mcp_native.engine submodule not installed (build the native wheel)",
)
def test_drifted_live_flag_reconciles_and_second_pass_is_noop(
    tmp_path: Path,
) -> None:
    from iai_mcp.migrate._live_flag_backfill import (
        _RECONCILE_MARKER_KEY,
        reconcile_live_flag_drift,
    )
    from iai_mcp.store import MemoryStore, flush_record_buffer
    from iai_mcp.types import MemoryRecord
    import numpy as np

    store = MemoryStore(tmp_path)
    try:
        rng = np.random.RandomState(11)
        base = datetime(2026, 3, 1, tzinfo=timezone.utc)

        drifted_id = uuid.uuid4()
        reverse_id = uuid.uuid4()
        for rid, text in (
            (drifted_id, "quarantined blob still marked live"),
            (reverse_id, "revived row still marked dead"),
        ):
            rec = MemoryRecord(
                id=rid,
                tier="episodic",
                literal_surface=text,
                aaak_index="",
                embedding=rng.randn(384).tolist(),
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
                created_at=base,
                updated_at=base,
                tags=["role:user"],
                language="en",
            )
            store.insert(rec)
        flush_record_buffer(store)

        with store.db._conn_lock:
            store.db._conn.execute(
                "UPDATE records SET tombstoned_at = ?, live = 1 WHERE id = ?",
                (base.isoformat(), str(drifted_id)),
            )
            store.db._conn.execute(
                "UPDATE records SET tombstoned_at = NULL, live = 0 WHERE id = ?",
                (str(reverse_id),),
            )
            store.db._conn.execute(
                "DELETE FROM _hippo_meta WHERE key = ?",
                (_RECONCILE_MARKER_KEY,),
            )
            store.db._conn.commit()

            forward_drift_before = store.db._conn.execute(
                "SELECT COUNT(*) FROM records "
                "WHERE tombstoned_at IS NOT NULL AND live = 1"
            ).fetchone()
        assert int(forward_drift_before[0]) > 0, (
            "expected the simulated forward drift to be present before "
            "reconciliation"
        )

        report = reconcile_live_flag_drift(store)
        assert report["updated"] >= 2
        assert report["dry_run"] is False

        with store.db._conn_lock:
            row_drifted = store.db._conn.execute(
                "SELECT live FROM records WHERE id = ?", (str(drifted_id),)
            ).fetchone()
            row_reverse = store.db._conn.execute(
                "SELECT live FROM records WHERE id = ?", (str(reverse_id),)
            ).fetchone()
            forward_drift_after = store.db._conn.execute(
                "SELECT COUNT(*) FROM records "
                "WHERE tombstoned_at IS NOT NULL AND live = 1"
            ).fetchone()
            reverse_drift_after = store.db._conn.execute(
                "SELECT COUNT(*) FROM records "
                "WHERE tombstoned_at IS NULL AND live = 0"
            ).fetchone()
            stamp = store.db._conn.execute(
                "SELECT value FROM _hippo_meta WHERE key = ?",
                (_RECONCILE_MARKER_KEY,),
            ).fetchone()

        live_drifted = (
            row_drifted["live"] if hasattr(row_drifted, "keys") else row_drifted[0]
        )
        live_reverse = (
            row_reverse["live"] if hasattr(row_reverse, "keys") else row_reverse[0]
        )
        assert int(live_drifted) == 0, (
            "expected the drifted tombstoned row to land live = 0 after "
            "reconciliation"
        )
        assert int(live_reverse) == 1, (
            "expected the reverse-drift row to land live = 1 after "
            "reconciliation"
        )
        assert int(forward_drift_after[0]) == 0, (
            "expected zero rows with tombstoned_at set and live = 1 after "
            "reconciliation"
        )
        assert int(reverse_drift_after[0]) == 0, (
            "expected zero rows with tombstoned_at unset and live = 0 after "
            "reconciliation"
        )
        assert stamp is not None, (
            "expected the reconciliation completion stamp to be written"
        )

        second_report = reconcile_live_flag_drift(store)
        assert second_report["updated"] == 0
        assert second_report.get("note") == "already reconciled"
    finally:
        store.db.close()

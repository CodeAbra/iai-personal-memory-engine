from __future__ import annotations

import contextlib
import os
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from iai_mcp.hippo._db import DEFAULT_STORAGE_DRIVER

if TYPE_CHECKING:
    pass

os.environ.setdefault("LILLI_FSYNC_MODE", "fast")


def _native_available() -> bool:
    try:
        from iai_mcp_native import engine  # noqa: F401
        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _native_available() or os.environ.get("LILLI_STORAGE_DRIVER", DEFAULT_STORAGE_DRIVER).lower() != "lilli",
    reason=(
        "iai_mcp_native.engine submodule not installed or LILLI_STORAGE_DRIVER != lilli — "
        "full_scan_count is only available on the native engine path"
    ),
)


_DDL_RECORDS = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL, "
    "tier TEXT, "
    "centrality REAL DEFAULT 0.0, "
    "tombstoned_at TEXT, "
    "embedding_pending INTEGER NOT NULL DEFAULT 0"
    ")"
)

_INSERT_EXPLICIT = (
    "INSERT INTO records (vec_label, id, tier, centrality, tombstoned_at, embedding_pending)"
    " VALUES (?, ?, ?, ?, ?, ?)"
)


def _scattered_labels(n: int = 200) -> list[int]:
    _GAP_CYCLE = [3, 8, 30, 101, 5, 17, 22, 6, 44, 11]
    labels: list[int] = []
    v = 5000
    for i in range(n):
        labels.append(v)
        v += _GAP_CYCLE[i % len(_GAP_CYCLE)]
    return labels


_LABELS_200 = _scattered_labels(200)


def _seed_pre_upgrade_lilli_store(db_path: str, labels: list[int]) -> None:
    from iai_mcp_native import engine

    conn = engine.Connection.open(db_path, 384)
    conn.execute(_DDL_RECORDS)
    conn.execute("BEGIN")
    for i, lbl in enumerate(labels):
        tier = "episodic" if i % 2 == 0 else "semantic"
        tomb = "2026-01-01 00:00:00.000000" if i % 10 == 0 else None
        conn.execute(
            _INSERT_EXPLICIT,
            [lbl, f"rec-{i:04d}", tier, float(i) * 0.1, tomb, 1],
        )
    conn.execute("COMMIT")
    conn.close()


def _seed_sqlite3_reference(labels: list[int]) -> sqlite3.Connection:
    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(_DDL_RECORDS)
    for i, lbl in enumerate(labels):
        tier = "episodic" if i % 2 == 0 else "semantic"
        tomb = "2026-01-01 00:00:00.000000" if i % 10 == 0 else None
        sq.execute(
            _INSERT_EXPLICIT,
            (lbl, f"rec-{i:04d}", tier, float(i) * 0.1, tomb, 1),
        )
    sq.commit()
    return sq


def _norm(rows) -> list[tuple]:
    return [tuple(r) for r in rows]


def _assert_parity_200(eng_rows: list, sq: sqlite3.Connection, labels: list[int], *, context: str) -> None:
    ph = ", ".join("?" for _ in labels)
    sql_labels_only = f"SELECT vec_label FROM records WHERE vec_label IN ({ph}) ORDER BY vec_label"

    sq_vecs = sorted(row[0] for row in sq.execute(sql_labels_only, labels).fetchall())

    eng_vecs = sorted(int(row[0]) for row in eng_rows)

    assert len(eng_vecs) == 200, (
        f"{context}: expected 200 rows, got {len(eng_vecs)} — "
        "rows were silently dropped (btree-key descent or index miss)"
    )
    assert eng_vecs == sq_vecs, (
        f"{context}: vec_label set mismatch — "
        f"engine returned {len(eng_vecs)} labels, sqlite3 reference {len(sq_vecs)}; "
        f"first 5 engine: {eng_vecs[:5]!r}, first 5 sqlite3: {sq_vecs[:5]!r}"
    )


def test_veclabel_index_on_open_rw_and_ro(tmp_path: Path) -> None:
    from iai_mcp.hippo import HippoDB
    from iai_mcp_native import engine

    labels = _LABELS_200
    sq = _seed_sqlite3_reference(labels)
    ph = ", ".join("?" for _ in labels)
    sql_200 = f"SELECT * FROM records WHERE vec_label IN ({ph}) ORDER BY vec_label"

    store_root = tmp_path / "a1_store"
    hippo_dir = store_root / "hippo"
    hippo_dir.mkdir(parents=True)
    db_path = str(hippo_dir / "brain.sqlite3")

    _seed_pre_upgrade_lilli_store(db_path, labels)

    _check_conn = engine.Connection.open_read_only(db_path, 0)
    try:
        _check_conn.execute(sql_200, labels).fetchall()
        _check_conn.reset_full_scan_count()
        _check_conn.execute(sql_200, labels).fetchall()
        _pre_scan_count = _check_conn.full_scan_count()
    finally:
        with contextlib.suppress(Exception):
            _check_conn.close()
    assert _pre_scan_count >= 1, (
        f"pre-upgrade bare RO open: expected full_scan_count>=1 (no index in meta); "
        f"got {_pre_scan_count} — the pre-upgrade condition is not modelled correctly"
    )

    db_rw = HippoDB(store_root, read_only=False)
    try:
        rw_conn = db_rw._conn

        rw_conn.execute(sql_200, labels).fetchall()
        rw_conn.reset_full_scan_count()

        rw_rows = _norm(rw_conn.execute(sql_200, labels).fetchall())
        rw_scan_count = rw_conn.full_scan_count()
    finally:
        db_rw.close()

    assert rw_scan_count == 0, (
        f"RW: expected full_scan_count==0 after HippoDB RW open "
        f"(idx_records_vec_label persisted via _ensure_tables); "
        f"got {rw_scan_count} — _ensure_tables did not register the index"
    )
    _assert_parity_200(rw_rows, sq, labels, context="RW")

    ro_conn = engine.Connection.open_read_only(db_path, 0)
    try:
        ro_conn.execute(sql_200, labels).fetchall()
        ro_conn.reset_full_scan_count()

        ro_rows = _norm(ro_conn.execute(sql_200, labels).fetchall())
        ro_scan_count = ro_conn.full_scan_count()
    finally:
        with contextlib.suppress(Exception):
            ro_conn.close()

    assert ro_scan_count == 0, (
        f"RO: expected full_scan_count==0 on fresh read-only open "
        f"(index served via meta.replay, _ensure_tables not run); "
        f"got {ro_scan_count} — the persisted DDL was not replayed into the catalog"
    )
    _assert_parity_200(ro_rows, sq, labels, context="RO (production recall shape)")

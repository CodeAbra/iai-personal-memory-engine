from __future__ import annotations

import os
import sqlite3
from pathlib import Path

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


_DB_SEQ = {"n": 0}

DDL = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL, "
    "tier TEXT, "
    "centrality REAL DEFAULT 0.0, "
    "tombstoned_at TEXT, "
    "embedding_pending INTEGER"
    ")"
)

_DDL_VEC_LABEL_INDEX = (
    "CREATE INDEX idx_records_vec_label ON records(vec_label)"
)

_INSERT = (
    "INSERT INTO records (id, tier, centrality, tombstoned_at, embedding_pending)"
    " VALUES (?, ?, ?, ?, ?)"
)


def _engine_conn(tmp_path: Path):
    from iai_mcp_native import engine

    _DB_SEQ["n"] += 1
    conn = engine.Connection.open(str(tmp_path / f"veclabel_{_DB_SEQ['n']}.db"), 384)
    assert isinstance(conn, engine.Connection), (
        "connection under test is not the Rust engine.Connection — "
        "refusing to run a false-green proof against a different engine"
    )
    return conn


def _seed_engine(conn, n: int = 300) -> list[int]:
    conn.execute(DDL)
    conn.execute(_DDL_VEC_LABEL_INDEX)
    conn.execute("BEGIN")
    for i in range(n):
        tier = "episodic" if i % 2 == 0 else "semantic"
        tomb = "2026-01-01 00:00:00.000000" if i % 10 == 0 else None
        conn.execute(_INSERT, [f"rec-{i:04d}", tier, float(i) * 0.1, tomb, i % 2])
    conn.execute("COMMIT")
    return list(range(1, n + 1))


def _seed_sqlite3(n: int = 300) -> tuple[sqlite3.Connection, list[int]]:
    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(DDL)
    for i in range(n):
        tier = "episodic" if i % 2 == 0 else "semantic"
        tomb = "2026-01-01 00:00:00.000000" if i % 10 == 0 else None
        sq.execute(_INSERT, (f"rec-{i:04d}", tier, float(i) * 0.1, tomb, i % 2))
    sq.commit()
    return sq, list(range(1, n + 1))


def _norm(rows) -> list[tuple]:
    return [tuple(r) for r in rows]


def _types(rows) -> list[tuple]:
    return [tuple(type(v) for v in row) for row in rows]


def _assert_parity(eng, sq, sql: str, params=()) -> None:
    eng_rows = _norm(eng.execute(sql, list(params)).fetchall())
    sq_rows = _norm(sq.execute(sql, params).fetchall())
    assert eng_rows == sq_rows, (
        f"value parity mismatch for {sql!r} params={params!r}:\n"
        f"  engine={eng_rows!r}\n  sqlite={sq_rows!r}"
    )
    assert _types(eng_rows) == _types(sq_rows), (
        f"type parity mismatch for {sql!r} params={params!r}:\n"
        f"  engine types={_types(eng_rows)!r}\n  sqlite types={_types(sq_rows)!r}"
    )


def test_veclabel_in_uses_index_path(tmp_path: Path) -> None:
    conn = _engine_conn(tmp_path)
    labels = _seed_engine(conn, 300)

    probe_labels = [labels[9], labels[49], labels[149]]
    conn.execute(
        "SELECT * FROM records WHERE vec_label IN (?, ?, ?)",
        probe_labels,
    ).fetchall()
    conn.reset_full_scan_count()

    conn.execute(
        "SELECT * FROM records WHERE vec_label IN (?, ?, ?)",
        probe_labels,
    ).fetchall()

    assert conn.full_scan_count() == 0, (
        f"expected full_scan_count==0 for warm vec_label IN (index-served via "
        f"idx_records_vec_label); got {conn.full_scan_count()} — "
        "the ColIndex is not routing vec_label IN through the catalog value-based path"
    )


def test_veclabel_in_index_equality_vs_sqlite3(tmp_path: Path) -> None:
    n = 300
    eng = _engine_conn(tmp_path)
    labels = _seed_engine(eng, n)

    sq, _ = _seed_sqlite3(n)

    present = [labels[10], labels[20], labels[30]]
    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE vec_label IN (?, ?, ?) ORDER BY vec_label",
        present,
    )

    mixed = [labels[5], 0, labels[100]]
    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE vec_label IN (?, ?, ?) ORDER BY vec_label",
        mixed,
    )

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE vec_label IN (?) ORDER BY vec_label",
        [labels[0]],
    )

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE vec_label IN (?, ?) ORDER BY vec_label",
        [0, 99999],
    )


def test_veclabel_in_with_and_tail(tmp_path: Path) -> None:
    n = 300
    eng = _engine_conn(tmp_path)
    labels = _seed_engine(eng, n)

    sq, _ = _seed_sqlite3(n)

    probe = [labels[0], labels[1], labels[2]]

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE vec_label IN (?, ?, ?) AND (tombstoned_at IS NULL)"
        " ORDER BY vec_label",
        probe,
    )

    wide = [labels[i] for i in range(0, 30, 3)]
    placeholders = ", ".join("?" for _ in wide)
    _assert_parity(
        eng, sq,
        f"SELECT * FROM records WHERE vec_label IN ({placeholders}) AND (tombstoned_at IS NULL)"
        " ORDER BY vec_label",
        wide,
    )

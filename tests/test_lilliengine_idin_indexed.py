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
    "vec_label INTEGER PRIMARY KEY, "
    "id TEXT NOT NULL, "
    "tier TEXT, "
    "centrality REAL DEFAULT 0.0, "
    "embedding_pending INTEGER, "
    "payload TEXT"
    ")"
)

_INSERT = (
    "INSERT INTO records (vec_label, id, tier, centrality, embedding_pending, payload)"
    " VALUES (?, ?, ?, ?, ?, ?)"
)


def _engine_conn(tmp_path: Path):
    from iai_mcp_native import engine

    _DB_SEQ["n"] += 1
    conn = engine.Connection.open(str(tmp_path / f"idin_{_DB_SEQ['n']}.db"), 384)
    assert isinstance(conn, engine.Connection), (
        "connection under test is not the Rust engine.Connection — "
        "refusing to run a false-green proof against a different engine"
    )
    return conn


def _seed(conn, rows: list[tuple]) -> None:
    conn.execute(DDL, [])
    conn.execute("BEGIN", [])
    for row in rows:
        conn.execute(_INSERT, list(row))
    conn.execute("COMMIT", [])


def _make_rows(n: int = 300) -> list[tuple]:
    return [
        (i, f"rec-{i:04d}", "episodic", float(i) * 0.1, i % 2, f"payload-{i}")
        for i in range(n)
    ]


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


def test_idin_bare_projection_no_full_scan_warm(tmp_path: Path) -> None:
    conn = _engine_conn(tmp_path)
    rows = _make_rows(300)
    _seed(conn, rows)

    conn.execute("SELECT id FROM records WHERE id = ? LIMIT 1", ["rec-0050"])
    conn.reset_full_scan_count()

    result = conn.execute(
        "SELECT id FROM records WHERE id IN (?, ?, ?)",
        ["rec-0010", "rec-0020", "rec-0030"],
    ).fetchall()
    assert conn.full_scan_count() == 0, (
        f"bare projection, present-only, params: expected full_scan_count==0 "
        f"(warm id-index lookup); got {conn.full_scan_count()} — "
        "the id IN path is triggering a ColIndex cold-build scan"
    )
    assert len(result) == 3

    conn.reset_full_scan_count()
    result2 = conn.execute(
        "SELECT id FROM records WHERE id IN (?, ?, ?)",
        ["rec-0005", "rec-MISS", "rec-0015"],
    ).fetchall()
    assert conn.full_scan_count() == 0, (
        f"bare projection, mixed list, params: expected full_scan_count==0; "
        f"got {conn.full_scan_count()}"
    )
    assert len(result2) == 2

    conn.reset_full_scan_count()
    result3 = conn.execute(
        "SELECT id FROM records WHERE id IN ('rec-0007', 'rec-0008', 'rec-NONE')",
        [],
    ).fetchall()
    assert conn.full_scan_count() == 0, (
        f"bare projection, literal IN (no params): expected full_scan_count==0; "
        f"got {conn.full_scan_count()}"
    )
    assert len(result3) == 2


def test_idin_wide_projection_no_full_scan_warm(tmp_path: Path) -> None:
    conn = _engine_conn(tmp_path)
    rows = _make_rows(300)
    _seed(conn, rows)

    conn.execute("SELECT id FROM records WHERE id = ? LIMIT 1", ["rec-0001"])
    conn.reset_full_scan_count()

    result = conn.execute(
        "SELECT id, tier, centrality, embedding_pending, payload"
        " FROM records WHERE id IN (?, ?, ?)",
        ["rec-0100", "rec-0200", "rec-ABSENT"],
    ).fetchall()
    assert conn.full_scan_count() == 0, (
        f"wide projection, mixed list: expected full_scan_count==0; "
        f"got {conn.full_scan_count()}"
    )
    assert len(result) == 2


def test_idin_scan_equality_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(300)

    eng = _engine_conn(tmp_path)
    _seed(eng, rows)

    sq = sqlite3.connect(":memory:")
    sq.execute(DDL)
    for row in rows:
        sq.execute(_INSERT, row)
    sq.commit()

    eng.execute("SELECT id FROM records WHERE id = ? LIMIT 1", ["rec-0001"])

    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE id IN (?, ?) ORDER BY id",
        ("rec-0010", "rec-0020"),
    )

    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE id IN (?, ?, ?) ORDER BY id",
        ("rec-0050", "rec-MISS", "rec-0100"),
    )

    _assert_parity(
        eng, sq,
        "SELECT id, tier, centrality FROM records WHERE id IN (?, ?) ORDER BY id",
        ("rec-0003", "rec-0007"),
    )

    _assert_parity(
        eng, sq,
        "SELECT id, tier FROM records"
        " WHERE id IN ('rec-0042', 'rec-NOWHERE', 'rec-0099') ORDER BY id",
    )


def test_idin_after_non_id_update_commit(tmp_path: Path) -> None:
    rows = _make_rows(300)

    eng = _engine_conn(tmp_path)
    _seed(eng, rows)

    sq = sqlite3.connect(":memory:")
    sq.execute(DDL)
    for row in rows:
        sq.execute(_INSERT, row)
    sq.commit()

    eng.execute("SELECT id FROM records WHERE id = ? LIMIT 1", ["rec-0001"])

    eng.execute("BEGIN", [])
    eng.execute(
        "UPDATE records SET centrality = ? WHERE id = ?",
        [999.9, "rec-0050"],
    )
    eng.execute("COMMIT", [])

    sq.execute("UPDATE records SET centrality = ? WHERE id = ?", (999.9, "rec-0050"))
    sq.commit()

    eng.reset_full_scan_count()
    eng.execute(
        "SELECT id, centrality FROM records WHERE id IN (?, ?)",
        ["rec-0050", "rec-0100"],
    ).fetchall()
    assert eng.full_scan_count() == 0, (
        f"post-commit id IN: expected full_scan_count==0 (id-index still warm); "
        f"got {eng.full_scan_count()}"
    )

    _assert_parity(
        eng, sq,
        "SELECT id, centrality FROM records WHERE id IN (?, ?) ORDER BY id",
        ("rec-0050", "rec-0100"),
    )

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

DDL = """
CREATE TABLE records (
    vec_label INTEGER PRIMARY KEY,
    id TEXT NOT NULL,
    centrality REAL NOT NULL DEFAULT 0.0,
    payload TEXT
)
"""


def _engine_conn(tmp_path: Path):
    from iai_mcp_native import engine

    _DB_SEQ["n"] += 1
    conn = engine.Connection.open(str(tmp_path / f"idindex_{_DB_SEQ['n']}.db"), 384)
    assert isinstance(conn, engine.Connection), (
        "connection under test is not the Rust engine.Connection — "
        "refusing to run a false-green proof against a different engine"
    )
    return conn


def _seed(conn, rows: list[tuple]) -> None:
    conn.execute(DDL, [])
    conn.execute("BEGIN", [])
    for vec_label, id_, centrality, payload in rows:
        conn.execute(
            "INSERT INTO records (vec_label, id, centrality, payload) VALUES (?, ?, ?, ?)",
            [vec_label, id_, centrality, payload],
        )
    conn.execute("COMMIT", [])


def _select_by_id(conn, id_: str):
    cur = conn.execute(
        "SELECT vec_label, id, centrality, payload FROM records WHERE id = ? LIMIT 1",
        [id_],
    )
    rows = cur.fetchall()
    return tuple(rows[0]) if rows else None


def test_id_index_warm_after_commit(tmp_path: Path) -> None:
    conn = _engine_conn(tmp_path)

    rows = [(i, f"rec-{i:04d}", float(i) * 0.1, f"payload-{i}") for i in range(200)]
    _seed(conn, rows)

    conn.execute("BEGIN", [])
    conn.execute(
        "UPDATE records SET centrality = ? WHERE id = ?",
        [99.0, "rec-0050"],
    )
    conn.execute("COMMIT", [])

    conn.reset_full_scan_count()
    conn.execute("BEGIN", [])
    conn.execute(
        "UPDATE records SET centrality = ? WHERE id = ?",
        [42.0, "rec-0099"],
    )
    conn.execute("COMMIT", [])
    assert conn.full_scan_count() == 0, (
        f"expected full_scan_count==0 (warm cache reused across commit); "
        f"got {conn.full_scan_count()} — cache was unconditionally cleared on commit"
    )

    conn.reset_full_scan_count()
    row = _select_by_id(conn, "rec-0099")
    assert row is not None
    assert conn.full_scan_count() == 0, (
        f"SELECT WHERE id+LIMIT 1: expected full_scan_count==0; got {conn.full_scan_count()}"
    )


def test_id_index_cross_commit_correctness(tmp_path: Path) -> None:
    conn = _engine_conn(tmp_path)
    rows = [(i, f"rec-{i:04d}", float(i), None) for i in range(50)]
    _seed(conn, rows)

    target_id = "rec-0025"
    new_centrality = 777.0

    conn.execute("BEGIN", [])
    conn.execute(
        "UPDATE records SET centrality = ? WHERE id = ?",
        [new_centrality, target_id],
    )
    conn.execute("COMMIT", [])

    row = _select_by_id(conn, target_id)
    assert row is not None, f"row for {target_id!r} not found after commit"
    _vec_label, _id, centrality, _payload = row
    assert centrality == new_centrality, (
        f"stale value: expected {new_centrality}, got {centrality} — "
        "warm cache returned the pre-update row"
    )


def test_id_index_cleared_on_rollback(tmp_path: Path) -> None:
    conn = _engine_conn(tmp_path)
    rows = [(i, f"rec-{i:04d}", float(i), None) for i in range(50)]
    _seed(conn, rows)

    target_id = "rec-0010"
    original_centrality = 10.0

    conn.execute("BEGIN", [])
    conn.execute(
        "UPDATE records SET centrality = ? WHERE id = ?",
        [999.0, target_id],
    )
    conn.execute("ROLLBACK", [])

    row = _select_by_id(conn, target_id)
    assert row is not None, f"row for {target_id!r} not found after rollback"
    _vec_label, _id, centrality, _payload = row
    assert centrality == original_centrality, (
        f"stale speculative entry survived rollback: "
        f"expected {original_centrality}, got {centrality}"
    )


def test_id_index_taint_clears_on_error_then_commit(tmp_path: Path) -> None:
    conn = _engine_conn(tmp_path)
    rows = [(i, f"rec-{i:04d}", float(i), None) for i in range(30)]
    _seed(conn, rows)

    target_id = "rec-0005"
    original_centrality = 5.0

    conn.execute("BEGIN", [])
    conn.execute(
        "UPDATE records SET centrality = ? WHERE id = ?",
        [555.0, target_id],
    )
    try:
        conn.execute("INSERT INTO records (vec_label, id, centrality) VALUES (?, ?, ?)", [0, "rec-0000", 0.0])
    except Exception:
        pass
    conn.execute("COMMIT", [])

    row = _select_by_id(conn, target_id)
    assert row is not None, f"row for {target_id!r} not found after tainted commit"
    _vec_label, _id, centrality, _payload = row
    assert centrality == 555.0, (
        f"expected committed value 555.0, got {centrality} — "
        "taint guard may have returned a stale cache entry"
    )

    row2 = _select_by_id(conn, "rec-0000")
    assert row2 is not None, "rec-0000 (vec_label=0) should exist (originally seeded)"
    _vl, _id2, centrality2, _p2 = row2
    assert centrality2 == original_centrality - 5.0 or centrality2 == 0.0, (
        f"unexpected centrality for rec-0000: {centrality2}"
    )


def test_id_index_warm_differential(tmp_path: Path) -> None:
    from iai_mcp_native import engine

    conn = _engine_conn(tmp_path)
    conn.execute(DDL, [])

    ref_path = str(tmp_path / "ref_differential.db")
    ref = sqlite3.connect(ref_path)
    ref.execute(DDL)
    ref.commit()

    n = 80
    seed_rows = [(i, f"id-{i:03d}", float(i) * 2.5, f"p-{i}") for i in range(n)]

    conn.execute("BEGIN", [])
    for vl, id_, c, p in seed_rows:
        conn.execute(
            "INSERT INTO records (vec_label, id, centrality, payload) VALUES (?, ?, ?, ?)",
            [vl, id_, c, p],
        )
    conn.execute("COMMIT", [])

    ref.executemany(
        "INSERT INTO records (vec_label, id, centrality, payload) VALUES (?, ?, ?, ?)",
        seed_rows,
    )
    ref.commit()

    updates = [("id-010", 10.5), ("id-025", 25.5), ("id-050", 50.5), ("id-075", 75.5)]
    for id_, new_c in updates:
        conn.execute("BEGIN", [])
        conn.execute("UPDATE records SET centrality = ? WHERE id = ?", [new_c, id_])
        conn.execute("COMMIT", [])

        ref.execute("UPDATE records SET centrality = ? WHERE id = ?", [new_c, id_])
        ref.commit()

    for id_, _ in updates:
        engine_row = _select_by_id(conn, id_)
        ref_cur = ref.execute(
            "SELECT vec_label, id, centrality, payload FROM records WHERE id = ? LIMIT 1",
            (id_,),
        )
        ref_row = ref_cur.fetchone()

        assert engine_row is not None, f"Rust engine: no row for {id_!r}"
        assert ref_row is not None, f"stdlib sqlite3: no row for {id_!r}"
        assert tuple(engine_row) == tuple(ref_row), (
            f"differential mismatch for {id_!r}: engine={engine_row} ref={ref_row}"
        )

    ref.close()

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

_DDL_RECORDS = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL, "
    "tier TEXT, "
    "centrality REAL DEFAULT 0.0, "
    "tombstoned_at TEXT, "
    "embedding_pending INTEGER"
    ")"
)

_INSERT_EXPLICIT = (
    "INSERT INTO records (vec_label, id, tier, centrality, tombstoned_at, embedding_pending)"
    " VALUES (?, ?, ?, ?, ?, ?)"
)

_INSERT_NATIVE = (
    "INSERT INTO records (id, tier, centrality, tombstoned_at, embedding_pending)"
    " VALUES (?, ?, ?, ?, ?)"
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


def _engine_conn(tmp_path: Path, suffix: str = ""):
    from iai_mcp_native import engine

    _DB_SEQ["n"] += 1
    conn = engine.Connection.open(
        str(tmp_path / f"mig_{_DB_SEQ['n']}{suffix}.db"), 384
    )
    assert isinstance(conn, engine.Connection), (
        "connection under test is not the Rust engine.Connection — "
        "refusing to run a false-green proof against a different engine"
    )
    return conn


def _seed_engine_migrated(conn, labels: list[int]) -> None:
    conn.execute(_DDL_RECORDS)
    conn.execute("BEGIN")
    for i, lbl in enumerate(labels):
        tier = "episodic" if i % 2 == 0 else "semantic"
        tomb = "2026-01-01 00:00:00.000000" if i % 10 == 0 else None
        conn.execute(
            _INSERT_EXPLICIT,
            [lbl, f"rec-{i:04d}", tier, float(i) * 0.1, tomb, i % 2],
        )
    conn.execute("COMMIT")


def _seed_engine_migrated_with_index(conn, labels: list[int]) -> None:
    conn.execute(_DDL_RECORDS)
    conn.execute("CREATE INDEX idx_records_vec_label ON records(vec_label)")
    conn.execute("BEGIN")
    for i, lbl in enumerate(labels):
        tier = "episodic" if i % 2 == 0 else "semantic"
        tomb = "2026-01-01 00:00:00.000000" if i % 10 == 0 else None
        conn.execute(
            _INSERT_EXPLICIT,
            [lbl, f"rec-{i:04d}", tier, float(i) * 0.1, tomb, i % 2],
        )
    conn.execute("COMMIT")


def _seed_sqlite3_migrated(labels: list[int]) -> sqlite3.Connection:
    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(_DDL_RECORDS)
    for i, lbl in enumerate(labels):
        tier = "episodic" if i % 2 == 0 else "semantic"
        tomb = "2026-01-01 00:00:00.000000" if i % 10 == 0 else None
        sq.execute(
            _INSERT_EXPLICIT,
            (lbl, f"rec-{i:04d}", tier, float(i) * 0.1, tomb, i % 2),
        )
    sq.commit()
    return sq


def _seed_engine_native(conn, n: int = 200) -> list[int]:
    conn.execute(_DDL_RECORDS)
    conn.execute("BEGIN")
    for i in range(n):
        tier = "episodic" if i % 2 == 0 else "semantic"
        tomb = "2026-01-01 00:00:00.000000" if i % 10 == 0 else None
        conn.execute(
            _INSERT_NATIVE,
            [f"rec-{i:04d}", tier, float(i) * 0.1, tomb, i % 2],
        )
    conn.execute("COMMIT")
    return list(range(1, n + 1))


def _seed_sqlite3_native(n: int = 200) -> tuple[sqlite3.Connection, list[int]]:
    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(_DDL_RECORDS)
    for i in range(n):
        tier = "episodic" if i % 2 == 0 else "semantic"
        tomb = "2026-01-01 00:00:00.000000" if i % 10 == 0 else None
        sq.execute(
            _INSERT_NATIVE,
            (f"rec-{i:04d}", tier, float(i) * 0.1, tomb, i % 2),
        )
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
        f"  engine rows ({len(eng_rows)}): {eng_rows[:5]!r}{'...' if len(eng_rows) > 5 else ''}\n"
        f"  sqlite rows ({len(sq_rows)}): {sq_rows[:5]!r}{'...' if len(sq_rows) > 5 else ''}"
    )
    assert _types(eng_rows) == _types(sq_rows), (
        f"type parity mismatch for {sql!r} params={params!r}:\n"
        f"  engine types={_types(eng_rows[:3])!r}\n  sqlite types={_types(sq_rows[:3])!r}"
    )


_BTREE_KEYS_200 = list(range(1, 201))
_DIVERGING_PAIRS = [
    (k, lbl)
    for k, lbl in zip(_BTREE_KEYS_200, _LABELS_200)
    if k != lbl
]
assert len(_DIVERGING_PAIRS) == 200, (
    "CORPUS DESIGN ERROR: all 200 rows must have vec_label != btree_key; "
    f"found {200 - len(_DIVERGING_PAIRS)} rows where they agree. "
    "Increase the base offset or check _scattered_labels()."
)


def test_veclabel_in_migrated_shape_200_of_200(tmp_path: Path) -> None:
    labels = _LABELS_200
    eng = _engine_conn(tmp_path, "a1")
    _seed_engine_migrated(eng, labels)
    sq = _seed_sqlite3_migrated(labels)

    ph = ", ".join("?" for _ in labels)
    sql = f"SELECT * FROM records WHERE vec_label IN ({ph}) ORDER BY vec_label"

    eng_rows = _norm(eng.execute(sql, labels).fetchall())
    sq_rows = _norm(sq.execute(sql, labels).fetchall())

    assert len(eng_rows) == 200, (
        f"expected 200 rows from migrated-shape store; got {len(eng_rows)} — "
        "a value below 200 indicates rows were silently dropped (btree-key descent bug)"
    )
    assert eng_rows == sq_rows, (
        f"value parity failed: engine returned {len(eng_rows)} rows, "
        f"sqlite3 returned {len(sq_rows)} rows; first mismatch details above"
    )
    assert _types(eng_rows) == _types(sq_rows), "type parity failed"


def test_veclabel_in_migrated_shape_mixed_present_absent(tmp_path: Path) -> None:
    labels = _LABELS_200
    eng = _engine_conn(tmp_path, "a2")
    _seed_engine_migrated(eng, labels)
    sq = _seed_sqlite3_migrated(labels)

    present_sample = labels[:10]
    absent_sample = [1, 2, 3, 4, 5]
    probe = present_sample + absent_sample

    ph = ", ".join("?" for _ in probe)
    sql = f"SELECT * FROM records WHERE vec_label IN ({ph}) ORDER BY vec_label"

    eng_rows = _norm(eng.execute(sql, probe).fetchall())
    sq_rows = _norm(sq.execute(sql, probe).fetchall())

    assert len(eng_rows) == 10, (
        f"expected 10 present rows; got {len(eng_rows)} — "
        "absent labels should contribute no rows, present labels should all appear"
    )
    assert eng_rows == sq_rows, "value parity failed on mixed present/absent probe"
    assert _types(eng_rows) == _types(sq_rows), "type parity failed"


def test_veclabel_in_migrated_shape_and_tail(tmp_path: Path) -> None:
    labels = _LABELS_200
    eng = _engine_conn(tmp_path, "a3")
    _seed_engine_migrated(eng, labels)
    sq = _seed_sqlite3_migrated(labels)

    probe = labels[:30]
    ph = ", ".join("?" for _ in probe)
    sql = (
        f"SELECT * FROM records WHERE vec_label IN ({ph})"
        " AND (tombstoned_at IS NULL)"
        " ORDER BY vec_label"
    )

    _assert_parity(eng, sq, sql, probe)

    all_sql = f"SELECT * FROM records WHERE vec_label IN ({ph}) ORDER BY vec_label"
    eng_all = _norm(eng.execute(all_sql, probe).fetchall())
    eng_live = _norm(eng.execute(sql, probe).fetchall())
    assert len(eng_all) > len(eng_live), (
        "tombstoned rows should be excluded by the AND-tail; "
        f"all={len(eng_all)} live={len(eng_live)}"
    )


def test_veclabel_in_migrated_shape_forced_scan_control(tmp_path: Path) -> None:
    labels = _LABELS_200[:50]
    eng = _engine_conn(tmp_path, "a4")
    _seed_engine_migrated(eng, _LABELS_200)
    sq = _seed_sqlite3_migrated(_LABELS_200)

    ph = ", ".join("?" for _ in labels)
    sql_a = f"SELECT * FROM records WHERE vec_label IN ({ph}) ORDER BY vec_label"
    sql_c = (
        f"SELECT * FROM records WHERE vec_label IN ({ph}) OR vec_label IN ({ph})"
        " ORDER BY vec_label"
    )

    rows_a = _norm(eng.execute(sql_a, labels).fetchall())
    rows_c = _norm(eng.execute(sql_c, labels + labels).fetchall())

    assert rows_a == rows_c, (
        f"scan-proof shape mismatch: IN path returned {len(rows_a)} rows, "
        f"OR/IN forced-scan returned {len(rows_c)} rows"
    )

    sq_rows_a = _norm(sq.execute(sql_a, labels).fetchall())
    assert rows_a == sq_rows_a, "value parity failed between engine IN and sqlite3"


def test_veclabel_in_native_shape_control(tmp_path: Path) -> None:
    n = 200
    eng = _engine_conn(tmp_path, "a5")
    labels = _seed_engine_native(eng, n)
    sq, _ = _seed_sqlite3_native(n)

    probe = labels[5:15]
    ph = ", ".join("?" for _ in probe)
    sql = f"SELECT * FROM records WHERE vec_label IN ({ph}) ORDER BY vec_label"

    eng_rows = _norm(eng.execute(sql, probe).fetchall())
    sq_rows = _norm(sq.execute(sql, probe).fetchall())

    assert len(eng_rows) == 10, (
        f"native-shape control: expected 10 rows; got {len(eng_rows)}"
    )
    assert eng_rows == sq_rows, "native-shape parity failed"
    assert _types(eng_rows) == _types(sq_rows), "native-shape type parity failed"


def test_veclabel_in_migrated_index_served_with_explicit_seed(tmp_path: Path) -> None:
    labels = _LABELS_200[:30]
    eng = _engine_conn(tmp_path, "b1")
    _seed_engine_migrated_with_index(eng, _LABELS_200)
    sq = _seed_sqlite3_migrated(_LABELS_200)

    ph = ", ".join("?" for _ in labels)
    sql = f"SELECT * FROM records WHERE vec_label IN ({ph}) ORDER BY vec_label"

    eng.execute(sql, labels).fetchall()
    eng.reset_full_scan_count()

    eng.execute(sql, labels).fetchall()

    scan_count = eng.full_scan_count()
    _assert_parity(eng, sq, sql, labels)

    assert scan_count == 0, (
        f"expected full_scan_count==0 on the warm vec_label IN query "
        f"(index-served via idx_records_vec_label on migrated-shape store); "
        f"got {scan_count} — the ColIndex is not covering scattered vec_label values"
    )


def test_veclabel_in_migrated_index_served_when_declared(tmp_path: Path) -> None:
    labels = _LABELS_200[:30]
    eng = _engine_conn(tmp_path, "b2")
    _seed_engine_migrated_with_index(eng, _LABELS_200)
    sq = _seed_sqlite3_migrated(_LABELS_200)

    ph = ", ".join("?" for _ in labels)
    sql = f"SELECT * FROM records WHERE vec_label IN ({ph}) ORDER BY vec_label"

    eng.execute(sql, labels).fetchall()
    eng.reset_full_scan_count()

    eng.execute(sql, labels).fetchall()

    scan_count = eng.full_scan_count()

    _assert_parity(eng, sq, sql, labels)

    assert scan_count == 0, (
        f"expected full_scan_count==0 on the warm vec_label IN query "
        f"(declared idx_records_vec_label → ColIndex fast path); "
        f"got {scan_count} — the ColIndex vehicle is not routing vec_label IN correctly"
    )


def test_veclabel_in_migrated_index_and_tail_parity(tmp_path: Path) -> None:
    labels = _LABELS_200[:40]
    eng = _engine_conn(tmp_path, "b3")
    _seed_engine_migrated_with_index(eng, _LABELS_200)
    sq = _seed_sqlite3_migrated(_LABELS_200)

    ph = ", ".join("?" for _ in labels)
    sql = (
        f"SELECT * FROM records WHERE vec_label IN ({ph})"
        " AND (tombstoned_at IS NULL)"
        " ORDER BY vec_label"
    )

    eng.execute(sql, labels).fetchall()
    eng.reset_full_scan_count()
    eng.execute(sql, labels).fetchall()

    _assert_parity(eng, sq, sql, labels)

    scan_count = eng.full_scan_count()
    assert scan_count == 0, (
        f"expected full_scan_count==0 on the warm AND-tail query "
        f"(declared idx_records_vec_label); got {scan_count}"
    )

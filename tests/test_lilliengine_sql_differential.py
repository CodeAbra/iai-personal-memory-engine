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


def _engine_conn(tmp_path: Path):
    from iai_mcp_native import engine

    _DB_SEQ["n"] += 1
    conn = engine.Connection.open(str(tmp_path / f"engine_{_DB_SEQ['n']}.db"), 384)
    assert isinstance(conn, engine.Connection), (
        "the connection under test is not the Rust engine.Connection — "
        "refusing to run a false-green parity proof against another engine"
    )
    return conn


def _norm(rows) -> list[tuple]:
    return [tuple(r) for r in rows]


def _types(rows) -> list[tuple]:
    return [tuple(type(v) for v in row) for row in rows]


def _seed(conn, ddl: str, insert_sql: str | None, rows: list[tuple]) -> None:
    conn.execute(ddl)
    if insert_sql is not None:
        for params in rows:
            conn.execute(insert_sql, params)
    if isinstance(conn, sqlite3.Connection):
        conn.commit()


def _both(tmp_path: Path, ddl: str, insert_sql: str | None, rows: list[tuple]):
    eng = _engine_conn(tmp_path)
    _seed(eng, ddl, insert_sql, rows)

    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    _seed(sq, ddl, insert_sql, rows)
    return eng, sq


def _assert_parity(eng, sq, sql: str, params=()) -> None:
    eng_rows = _norm(eng.execute(sql, params).fetchall())
    sq_rows = _norm(sq.execute(sql, params).fetchall())
    assert eng_rows == sq_rows, (
        f"value parity mismatch for {sql!r} params={params!r}:\n"
        f"  engine={eng_rows!r}\n  sqlite={sq_rows!r}"
    )
    assert _types(eng_rows) == _types(sq_rows), (
        f"type parity mismatch for {sql!r} params={params!r}:\n"
        f"  engine={_types(eng_rows)!r}\n  sqlite={_types(sq_rows)!r}"
    )


_DDL_RECORDS = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL UNIQUE, "
    "tier TEXT, "
    "created_at TEXT, "
    "tombstoned_at TEXT, "
    "score REAL, "
    "embedding_pending INTEGER)"
)
_RECORDS_INSERT = (
    "INSERT INTO records (id, tier, created_at, tombstoned_at, score, embedding_pending)"
    " VALUES (?, ?, ?, ?, ?, ?)"
)
_RECORDS_ROWS = [
    ("a", "episodic", "2026-01-03T00:00:00", None, 0.9, 1),
    ("b", "episodic", "2026-01-01T00:00:00", None, 0.5, None),
    ("c", "semantic", "2026-01-05T00:00:00", "2026-01-06T00:00:00", 0.1, 0),
    ("d", "episodic", "2026-01-02T00:00:00", None, 0.7, 1),
    ("e", "episodic", "2026-01-01T00:00:00", None, 0.7, 0),
]

_DDL_EDGES = (
    "CREATE TABLE edges ("
    "src TEXT NOT NULL, dst TEXT NOT NULL, edge_type TEXT NOT NULL, "
    "weight REAL NOT NULL DEFAULT 0.0, updated_at TEXT, "
    "PRIMARY KEY (src, dst, edge_type))"
)
_DDL_EVENTS = (
    "CREATE TABLE events ("
    "id TEXT PRIMARY KEY, kind TEXT NOT NULL, ts TEXT NOT NULL, data_json TEXT)"
)


def test_all_storage_ddls_accepted(tmp_path) -> None:
    eng = _engine_conn(tmp_path)
    for ddl in (
        _DDL_RECORDS,
        _DDL_EDGES,
        _DDL_EVENTS,
        "CREATE TABLE budget_ledger (date TEXT, usd_spent REAL, kind TEXT, ts TEXT)",
        "CREATE TABLE ratelimit_ledger (ts TEXT, status_code INTEGER, endpoint TEXT)",
        "CREATE TABLE _hippo_meta (key TEXT PRIMARY KEY, value TEXT)",
    ):
        eng.execute(ddl)


def test_select_projection_and_types(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(eng, sq, "SELECT * FROM records ORDER BY id")
    _assert_parity(eng, sq, "SELECT id, tier, score, embedding_pending FROM records ORDER BY id")
    _assert_parity(
        eng, sq, "SELECT id AS rid, score AS s FROM records ORDER BY id"
    )
    _assert_parity(eng, sq, "SELECT score, embedding_pending FROM records ORDER BY id")


def test_named_and_positional_binds(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(eng, sq, "SELECT id FROM records WHERE tier = ? ORDER BY id", ("episodic",))
    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE tier = :t AND id LIKE :p ORDER BY id",
        {"t": "episodic", "p": "%"},
    )


def test_three_valued_null_logic(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(eng, sq, "SELECT id FROM records WHERE tombstoned_at IS NULL ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM records WHERE tombstoned_at IS NOT NULL ORDER BY id")
    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE COALESCE(embedding_pending, 0) = 1 ORDER BY id",
    )
    _assert_parity(
        eng, sq,
        "SELECT id, COALESCE(embedding_pending, 0) AS p FROM records ORDER BY id",
    )


def test_like_and_in(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(eng, sq, "SELECT id FROM records WHERE id LIKE 'a%' ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM records WHERE tier IN ('episodic') ORDER BY id")


def test_id_in_params_differential(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)

    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE id IN (?, ?) ORDER BY id",
        ("a", "c"),
    )

    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE id IN (?, ?, ?) ORDER BY id",
        ("b", "MISSING", "e"),
    )

    _assert_parity(
        eng, sq,
        "SELECT id, tier, score FROM records WHERE id IN (?, ?) ORDER BY id",
        ("a", "d"),
    )

    _assert_parity(
        eng, sq,
        "SELECT id, tier, score FROM records WHERE id IN (?, ?, ?) ORDER BY id",
        ("c", "ABSENT", "e"),
    )


def test_veclabel_in_params_differential(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE vec_label IN (?, ?) ORDER BY vec_label",
        (1, 3),
    )

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE vec_label IN (?, ?, ?) ORDER BY vec_label",
        (2, 0, 4),
    )

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE vec_label IN (?, ?, ?) AND tombstoned_at IS NULL"
        " ORDER BY vec_label",
        (1, 2, 3),
    )

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE vec_label IN (?, ?) ORDER BY vec_label",
        (1, 1),
    )


def test_datetime_where_and_order(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE datetime(created_at) <= datetime(?)"
        " ORDER BY datetime(created_at) DESC",
        ("2026-01-03T00:00:00",),
    )


def test_datetime_literal_iso_in_where_and_order_is_unchanged(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(
        eng, sq,
        "SELECT id FROM records"
        " WHERE datetime(created_at) <= datetime('2026-01-03T00:00:00') ORDER BY id",
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM records ORDER BY datetime(created_at) ASC, id ASC",
    )


_DDL_TIMES = "CREATE TABLE times (id TEXT, epoch INTEGER, iso TEXT)"
_TIMES_INSERT = "INSERT INTO times (id, epoch, iso) VALUES (?, ?, ?)"
_TIMES_ROWS = [
    ("a", 0, "1970-01-01T00:00:00"),
    ("b", 1_700_000_000, "2023-11-14T22:13:20"),
    ("c", 1_000_000_000, "2001-09-09T01:46:40"),
]


def test_datetime_unixepoch_modifier_matches_sqlite3(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_TIMES, _TIMES_INSERT, _TIMES_ROWS)
    _assert_parity(
        eng, sq,
        "SELECT id FROM times"
        " WHERE datetime(epoch, 'unixepoch') = datetime('2023-11-14T22:13:20')",
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM times"
        " WHERE datetime(epoch, 'unixepoch') = datetime('1970-01-01T00:00:00')",
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM times"
        " WHERE datetime(epoch, 'unixepoch') <= datetime('2010-01-01T00:00:00') ORDER BY id",
    )


def test_datetime_now_modifier_is_non_null_in_where(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_TIMES, _TIMES_INSERT, _TIMES_ROWS)
    _assert_parity(
        eng, sq,
        "SELECT id FROM times"
        " WHERE datetime(iso) <= datetime('now') ORDER BY id",
    )


def test_recall_shaped_order_by_score(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(
        eng, sq,
        "SELECT id, score FROM records WHERE tombstoned_at IS NULL"
        " ORDER BY score DESC, id ASC LIMIT ?",
        (3,),
    )


def test_expr_projection_order_by_limit_returns_sorted_top_n(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(
        eng, sq,
        "SELECT id, COALESCE(embedding_pending, 0) AS p FROM records"
        " ORDER BY created_at ASC LIMIT 3",
    )
    _assert_parity(
        eng, sq,
        "SELECT id, COALESCE(embedding_pending, 0) AS p FROM records"
        " ORDER BY created_at DESC LIMIT 2",
    )
    _assert_parity(
        eng, sq,
        "SELECT COALESCE(tier, 'none') AS t FROM records"
        " ORDER BY score DESC LIMIT 2",
    )
    _assert_parity(
        eng, sq,
        "SELECT id, COALESCE(tier, 'none') AS t FROM records"
        " ORDER BY datetime(created_at) ASC, id DESC LIMIT 2 OFFSET 1",
    )
    _assert_parity(
        eng, sq,
        "SELECT id, COALESCE(embedding_pending, 0) AS p FROM records"
        " ORDER BY score DESC, id ASC",
    )


def test_expr_projection_no_order_by_unchanged(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(
        eng, sq,
        "SELECT id, COALESCE(embedding_pending, 0) AS p FROM records ORDER BY id",
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM records ORDER BY created_at DESC LIMIT 2 OFFSET 1",
    )


def test_aggregates(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(eng, sq, "SELECT COUNT(*) FROM records")
    _assert_parity(eng, sq, "SELECT COUNT(*) FROM records WHERE tombstoned_at IS NULL")
    _assert_parity(eng, sq, "SELECT MIN(score) FROM records")
    _assert_parity(eng, sq, "SELECT MAX(score) FROM records")
    _assert_parity(eng, sq, "SELECT SUM(embedding_pending) FROM records")
    _assert_parity(eng, sq, "SELECT MAX(created_at) FROM records WHERE tombstoned_at IS NULL")


def test_sum_over_real_column_promotes_to_float(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(eng, sq, "SELECT SUM(score) FROM records")
    _assert_parity(
        eng, sq, "SELECT SUM(score) FROM records WHERE tombstoned_at IS NULL"
    )
    _assert_parity(eng, sq, "SELECT SUM(embedding_pending) FROM records")

    upsert = (
        "INSERT INTO edges (src, dst, edge_type, weight, updated_at)"
        " VALUES (?, ?, ?, ?, ?)"
    )
    eng2, sq2 = _both(tmp_path, _DDL_EDGES, None, [])
    for params in [
        ("a", "b", "rel", 1.5, "t1"),
        ("c", "d", "rel", 2.25, "t1"),
        ("e", "f", "rel", 4.0, "t1"),
    ]:
        eng2.execute(upsert, params)
        sq2.execute(upsert, params)
    sq2.commit()
    _assert_parity(eng2, sq2, "SELECT SUM(weight) FROM edges")


def test_real_into_text_renders_with_decimal_point(tmp_path) -> None:
    ddl = "CREATE TABLE tf (id TEXT, label TEXT, val REAL)"
    insert = "INSERT INTO tf (id, label, val) VALUES (?, ?, ?)"
    rows = [
        ("a", 1.0, 1.0),
        ("b", 0.5, 0.5),
        ("c", 100.0, 100.0),
        ("d", 9.0, 9.0),
    ]
    eng, sq = _both(tmp_path, ddl, insert, rows)
    _assert_parity(eng, sq, "SELECT id, label FROM tf ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM tf WHERE val LIKE '1%' ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM tf WHERE label LIKE '1.0' ORDER BY id")


def test_affinity_on_write_matches_sqlite3_storage_class(tmp_path) -> None:
    ddl = "CREATE TABLE ta (id TEXT, i INTEGER, r REAL, x TEXT)"
    insert = "INSERT INTO ta (id, i, r, x) VALUES (?, ?, ?, ?)"
    rows = [
        ("row1", 1.0, 5, "123"),
        ("row2", 42, 2, "abc"),
    ]
    eng, sq = _both(tmp_path, ddl, insert, rows)
    _assert_parity(eng, sq, "SELECT id, i, r, x FROM ta ORDER BY id")


def test_comparison_honors_column_affinity_like_sqlite3(tmp_path) -> None:
    ddl = "CREATE TABLE af (id TEXT, c TEXT, n INTEGER)"
    insert = "INSERT INTO af (id, c, n) VALUES (?, ?, ?)"
    rows = [
        ("a", "05", 5),
        ("b", "5", 5),
        ("c", "50", 50),
    ]
    eng, sq = _both(tmp_path, ddl, insert, rows)
    _assert_parity(eng, sq, "SELECT id FROM af WHERE c = 5 ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM af WHERE 5 = c ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM af WHERE c = '05' ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM af WHERE n = '5' ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM af WHERE n = 50 ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM af WHERE c < 5 ORDER BY id")


def test_group_by_having(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    _assert_parity(eng, sq, "SELECT tier, COUNT(*) AS n FROM records GROUP BY tier ORDER BY tier")
    _assert_parity(
        eng, sq,
        "SELECT tier, COUNT(*) AS n FROM records GROUP BY tier HAVING COUNT(*) > 1 ORDER BY tier",
    )


def test_on_conflict_do_update_and_do_nothing(tmp_path) -> None:
    upsert = (
        "INSERT INTO edges (src, dst, edge_type, weight, updated_at)"
        " VALUES (?, ?, ?, ?, ?)"
        " ON CONFLICT (src, dst, edge_type) DO UPDATE SET"
        " weight = excluded.weight, updated_at = excluded.updated_at"
    )
    eng, sq = _both(tmp_path, _DDL_EDGES, None, [])
    seq = [
        ("a", "b", "rel", 1.0, "t1"),
        ("a", "b", "rel", 9.0, "t2"),
        ("a", "b", "other", 2.0, "t1"),
        ("x", "y", "rel", 3.0, "t1"),
    ]
    for params in seq:
        eng.execute(upsert, params)
        sq.execute(upsert, params)
    sq.commit()
    _assert_parity(
        eng, sq,
        "SELECT src, dst, edge_type, weight, updated_at FROM edges ORDER BY src, edge_type",
    )

    eng2, sq2 = _both(
        tmp_path, "CREATE TABLE tags (a TEXT, b TEXT, PRIMARY KEY (a, b))", None, []
    )
    nothing = "INSERT INTO tags (a, b) VALUES (?, ?) ON CONFLICT (a, b) DO NOTHING"
    for params in [("x", "y"), ("x", "y"), ("x", "z")]:
        eng2.execute(nothing, params)
        sq2.execute(nothing, params)
    sq2.commit()
    _assert_parity(eng2, sq2, "SELECT a, b FROM tags ORDER BY a, b")


def test_do_update_rewriting_conflict_key_matches_sqlite3(tmp_path) -> None:
    ddl = (
        "CREATE TABLE keyed ("
        "k INTEGER PRIMARY KEY, label TEXT)"
    )
    upsert = (
        "INSERT INTO keyed (k, label) VALUES (?, ?)"
        " ON CONFLICT (k) DO UPDATE SET label = excluded.label"
    )
    eng, sq = _both(tmp_path, ddl, None, [])
    for conn in (eng, sq):
        conn.execute(upsert, (1, "first"))
        conn.execute(
            "INSERT INTO keyed (k, label) VALUES (?, ?)"
            " ON CONFLICT (k) DO UPDATE SET k = 2, label = excluded.label",
            (1, "moved"),
        )
        conn.execute(upsert, (1, "fresh_old"))
        conn.execute(upsert, (2, "updated_new"))
    sq.commit()
    _assert_parity(eng, sq, "SELECT k, label FROM keyed ORDER BY k")


def test_do_update_onto_third_row_key_raises_unique(tmp_path) -> None:
    ddl = "CREATE TABLE keyed (k INTEGER PRIMARY KEY, label TEXT)"
    upsert = (
        "INSERT INTO keyed (k, label) VALUES (?, ?)"
        " ON CONFLICT (k) DO UPDATE SET label = excluded.label"
    )
    rewrite = (
        "INSERT INTO keyed (k, label) VALUES (?, ?)"
        " ON CONFLICT (k) DO UPDATE SET k = 3, label = excluded.label"
    )
    eng, sq = _both(tmp_path, ddl, None, [])
    for conn in (eng, sq):
        conn.execute(upsert, (1, "first"))
        conn.execute(upsert, (3, "third"))
    sq.commit()
    for conn in (eng, sq):
        with pytest.raises(Exception) as exc:
            conn.execute(rewrite, (1, "moved"))
        assert "unique" in str(exc.value).lower(), (
            f"a key rewrite onto a third row must raise UNIQUE, got {exc.value!r}"
        )
    sq.rollback()
    _assert_parity(eng, sq, "SELECT k, label FROM keyed ORDER BY k")


def test_executemany_failing_tail_rolls_back_atomically(tmp_path) -> None:
    ddl = (
        "CREATE TABLE batch ("
        "id TEXT NOT NULL UNIQUE, n INTEGER)"
    )
    insert = "INSERT INTO batch (id, n) VALUES (?, ?)"
    seq = [
        ("alpha", 1),
        ("beta", 2),
        (None, 3),
    ]
    eng, sq = _both(tmp_path, ddl, None, [])
    with pytest.raises(Exception):
        eng.executemany(insert, seq)
    with pytest.raises(Exception):
        sq.executemany(insert, seq)
    sq.rollback()

    _assert_parity(eng, sq, "SELECT id, n FROM batch ORDER BY id")
    _assert_parity(eng, sq, "SELECT id FROM batch WHERE id = 'alpha'")
    _assert_parity(eng, sq, "SELECT COUNT(*) FROM batch")


def test_update_and_delete(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DDL_RECORDS, _RECORDS_INSERT, _RECORDS_ROWS)
    for conn in (eng, sq):
        conn.execute("UPDATE records SET tier = ? WHERE tier = ?", ("ep", "episodic"))
        conn.execute("DELETE FROM records WHERE id = ?", ("c",))
    sq.commit()
    _assert_parity(eng, sq, "SELECT id, tier FROM records ORDER BY id")
    _assert_parity(eng, sq, "SELECT COUNT(*) FROM records WHERE tier = 'ep'")


_SET_COL_REF_DDL = (
    "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER, c TEXT, "
    "d INTEGER, ts TEXT)"
)
_SET_COL_REF_INSERT = "INSERT INTO t (id, a, b, c, d, ts) VALUES (?, ?, ?, ?, ?, ?)"
_SET_COL_REF_ROW = [(1, 5, None, "hi", None, "2026-01-01T00:00:00")]


@pytest.mark.parametrize(
    "update_sql, select_sql",
    [
        ("UPDATE t SET b = a WHERE id = 1", "SELECT b FROM t WHERE id = 1"),
        ("UPDATE t SET b = t.a WHERE id = 1", "SELECT b FROM t WHERE id = 1"),
        ("UPDATE t SET b = COALESCE(a, 0) WHERE id = 1", "SELECT b FROM t WHERE id = 1"),
        ("UPDATE t SET b = COALESCE(a, d) WHERE id = 1", "SELECT b FROM t WHERE id = 1"),
        ("UPDATE t SET c = DATETIME(ts) WHERE id = 1", "SELECT c FROM t WHERE id = 1"),
        ("UPDATE t SET b = (a) WHERE id = 1", "SELECT b FROM t WHERE id = 1"),
        ("UPDATE t SET b = 5 WHERE id = 1", "SELECT b FROM t WHERE id = 1"),
    ],
)
def test_update_set_col_ref_class(tmp_path, update_sql, select_sql) -> None:
    eng, sq = _both(tmp_path, _SET_COL_REF_DDL, _SET_COL_REF_INSERT, _SET_COL_REF_ROW)
    for conn in (eng, sq):
        conn.execute(update_sql)
    sq.commit()
    _assert_parity(eng, sq, select_sql)


def test_update_set_col_ref_multi_assignment_swap(tmp_path) -> None:
    rows = [(1, 7, 3, "hi", None, "2026-01-01T00:00:00")]
    eng, sq = _both(tmp_path, _SET_COL_REF_DDL, _SET_COL_REF_INSERT, rows)
    for conn in (eng, sq):
        conn.execute("UPDATE t SET a = b, b = a WHERE id = 1")
    sq.commit()
    _assert_parity(eng, sq, "SELECT a, b FROM t WHERE id = 1")


@pytest.mark.parametrize("rowid_spelling", ["rowid", "ROWID", "RowId"])
def test_update_set_col_ref_rowid_heal_damaged_shape(tmp_path, rowid_spelling) -> None:
    ddl = "CREATE TABLE t (vec_label INTEGER, id TEXT NOT NULL UNIQUE)"
    insert_sql = "INSERT INTO t (vec_label, id) VALUES (?, ?)"
    eng, sq = _both(tmp_path, ddl, insert_sql, [(None, "r1")])
    sq.execute("UPDATE t SET vec_label = rowid WHERE vec_label IS NULL")
    eng.execute(f"UPDATE t SET vec_label = {rowid_spelling} WHERE vec_label IS NULL")
    sq.commit()
    expected = sq.execute("SELECT vec_label FROM t WHERE id = 'r1'").fetchone()[0]
    assert expected is not None
    got = eng.execute("SELECT vec_label FROM t WHERE id = 'r1'").fetchone()[0]
    assert got == expected, (
        f"damaged-shape rowid heal mismatch ({rowid_spelling=}): "
        f"lilli={got!r} stdlib={expected!r}"
    )


def test_update_set_col_ref_rowid_heal_normal_pk_shape(tmp_path) -> None:
    ddl = "CREATE TABLE t (vec_label INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE)"
    eng = _engine_conn(tmp_path)
    eng.execute(ddl)
    eng.execute("INSERT INTO t (id) VALUES (?)", ("r1",))
    eng.execute("UPDATE t SET vec_label = rowid WHERE id = 'r1'")
    got = eng.execute("SELECT vec_label FROM t WHERE id = 'r1'").fetchone()[0]
    assert got == 1, (
        f"a single fresh insert's raw storage key is the 1-based insertion "
        f"ordinal (1); got vec_label={got!r}"
    )


def test_select_rowid_plain_column_shape(tmp_path) -> None:
    ddl = "CREATE TABLE t (vec_label INTEGER, id TEXT NOT NULL UNIQUE)"
    insert_sql = "INSERT INTO t (vec_label, id) VALUES (?, ?)"
    rows = [(None, "r1"), (5, "r2"), (None, "r3")]
    eng, sq = _both(tmp_path, ddl, insert_sql, rows)
    for conn in (eng, sq):
        conn.execute("DELETE FROM t WHERE id = 'r2'")
        conn.execute(insert_sql, (99, "r4"))
    sq.commit()
    _assert_parity(eng, sq, "SELECT rowid FROM t ORDER BY id")

    eng_rowid_r4 = eng.execute("SELECT rowid FROM t WHERE id = 'r4'").fetchone()[0]
    eng_vec_label_r4 = eng.execute("SELECT vec_label FROM t WHERE id = 'r4'").fetchone()[0]
    assert eng_rowid_r4 != eng_vec_label_r4, (
        f"plain-column shape: rowid ({eng_rowid_r4!r}) must be the raw storage key, "
        f"distinct from the vec_label column value ({eng_vec_label_r4!r})"
    )


def test_select_rowid_pk_alias_independence(tmp_path) -> None:
    ddl = "CREATE TABLE t (vec_label INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE)"
    insert_sql = "INSERT INTO t (id) VALUES (?)"
    eng, sq = _both(tmp_path, ddl, insert_sql, [("r1",), ("r2",), ("r3",)])
    for conn in (eng, sq):
        conn.execute("DELETE FROM t WHERE id = 'r3'")
        conn.execute(insert_sql, ("r4",))
    sq.commit()
    _assert_parity(eng, sq, "SELECT rowid FROM t ORDER BY vec_label")

    eng_rowid = _norm(eng.execute("SELECT rowid FROM t ORDER BY vec_label").fetchall())
    eng_vec_label = _norm(eng.execute("SELECT vec_label FROM t ORDER BY vec_label").fetchall())
    assert eng_rowid == eng_vec_label, (
        f"PK-alias shape: rowid must equal the vec_label column value "
        f"(rowid={eng_rowid!r}, vec_label={eng_vec_label!r})"
    )

    sq_rowid_r4 = sq.execute("SELECT rowid FROM t WHERE id = 'r4'").fetchone()[0]
    eng_rowid_r4 = eng.execute("SELECT rowid FROM t WHERE id = 'r4'").fetchone()[0]
    assert eng_rowid_r4 == sq_rowid_r4, (
        f"r4's rowid must match stdlib's AUTOINCREMENT high-water mark "
        f"({sq_rowid_r4!r}), got {eng_rowid_r4!r}"
    )


_DOTTED_WHERE_DDL = "CREATE TABLE t (id TEXT PRIMARY KEY, a INTEGER)"
_DOTTED_WHERE_INSERT = "INSERT INTO t (id, a) VALUES (?, ?)"
_DOTTED_WHERE_ROWS = [("r1", 1), ("r2", 5), ("r3", 9)]


def test_dotted_where_select(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DOTTED_WHERE_DDL, _DOTTED_WHERE_INSERT, _DOTTED_WHERE_ROWS)
    _assert_parity(eng, sq, "SELECT id FROM t WHERE t.a = 5")


def test_dotted_where_delete(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DOTTED_WHERE_DDL, _DOTTED_WHERE_INSERT, _DOTTED_WHERE_ROWS)
    for conn in (eng, sq):
        conn.execute("DELETE FROM t WHERE t.a = 5")
    sq.commit()
    _assert_parity(eng, sq, "SELECT id FROM t ORDER BY id")


def test_dotted_where_permissive_qualifier(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DOTTED_WHERE_DDL, _DOTTED_WHERE_INSERT, _DOTTED_WHERE_ROWS)
    with pytest.raises(Exception):
        sq.execute("SELECT id FROM t WHERE x.a = 5").fetchall()
    eng_rows = _norm(eng.execute("SELECT id FROM t WHERE x.a = 5").fetchall())
    assert eng_rows == [("r2",)], (
        f"lilli must permissively resolve the wrong qualifier's tail 'a' and "
        f"return the matching row, got {eng_rows!r}"
    )


def test_select_list_dotted_values(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DOTTED_WHERE_DDL, _DOTTED_WHERE_INSERT, _DOTTED_WHERE_ROWS)
    _assert_parity(eng, sq, "SELECT t.a FROM t ORDER BY a")


def test_select_list_dotted_output_name(tmp_path) -> None:
    eng, sq = _both(tmp_path, _DOTTED_WHERE_DDL, _DOTTED_WHERE_INSERT, _DOTTED_WHERE_ROWS)
    eng_cursor = eng.execute("SELECT t.a FROM t")
    sq_cursor = sq.execute("SELECT t.a FROM t")
    assert eng_cursor.description[0][0] == sq_cursor.description[0][0], (
        f"output column name mismatch: engine={eng_cursor.description[0][0]!r} "
        f"sqlite={sq_cursor.description[0][0]!r}"
    )


@pytest.mark.parametrize(
    "update_sql, select_sql, pre_update_value",
    [
        ("UPDATE t SET b = COALESCE(rowid, 0) WHERE id = 1", "SELECT b FROM t WHERE id = 1", None),
        ("UPDATE t SET c = DATETIME(rowid) WHERE id = 1", "SELECT c FROM t WHERE id = 1", "hi"),
    ],
)
def test_update_set_wrapped_rowid_fails_loud(
    tmp_path, update_sql, select_sql, pre_update_value
) -> None:
    eng = _engine_conn(tmp_path)
    _seed(eng, _SET_COL_REF_DDL, _SET_COL_REF_INSERT, _SET_COL_REF_ROW)
    with pytest.raises(Exception) as exc:
        eng.execute(update_sql)
    assert "rowid" in str(exc.value).lower(), (
        f"the rejection message {str(exc.value)!r} does not name rowid"
    )
    survived = eng.execute(select_sql).fetchone()[0]
    assert survived == pre_update_value, (
        f"a rejected wrapped-rowid SET must leave the column at its pre-update "
        f"value {pre_update_value!r}, got {survived!r} — the reject must be "
        f"data-independent (pre-`TxnGuard`), never a partial write"
    )


def test_query_only_off_cannot_flip_a_readonly_mount(tmp_path) -> None:
    from iai_mcp_native import engine

    path = str(tmp_path / "ro.db")
    w = engine.Connection.open(path, 384)
    w.execute(_DDL_RECORDS)
    w.execute(_RECORDS_INSERT, _RECORDS_ROWS[0])
    w.close()

    ro = engine.Connection.open_read_only(path, 384)
    ro.execute("PRAGMA query_only=OFF")
    with pytest.raises(Exception) as exc:
        ro.execute(_RECORDS_INSERT, ("z", "episodic", "2026-02-01T00:00:00", None, 0.3, 0))
    assert "readonly" in str(exc.value).lower(), (
        f"a write on a read-only mount must report the read-only error, got {exc.value!r}"
    )
    rows = _norm(ro.execute("SELECT id FROM records ORDER BY id").fetchall())
    assert rows == [("a",)]


def test_commit_or_rollback_with_no_active_transaction_errors_like_sqlite3(tmp_path) -> None:
    for verb in ("COMMIT", "ROLLBACK"):
        eng = _engine_conn(tmp_path)
        eng.execute(_DDL_RECORDS)
        sq = sqlite3.connect(":memory:")
        sq.isolation_level = None
        sq.execute(_DDL_RECORDS)

        with pytest.raises(Exception) as sq_exc:
            sq.execute(verb)
        with pytest.raises(Exception) as eng_exc:
            eng.execute(verb)
        assert "no transaction" in str(eng_exc.value).lower(), (
            f"{verb} with no active transaction must report the no-transaction error, "
            f"got engine={eng_exc.value!r} sqlite={sq_exc.value!r}"
        )


def test_create_table_on_existing_errors_unless_if_not_exists(tmp_path) -> None:
    ddl = "CREATE TABLE dup (id TEXT, n INTEGER)"
    eng = _engine_conn(tmp_path)
    eng.execute(ddl)
    sq = sqlite3.connect(":memory:")
    sq.execute(ddl)
    with pytest.raises(Exception) as sq_exc:
        sq.execute(ddl)
    with pytest.raises(Exception) as eng_exc:
        eng.execute(ddl)
    assert "already exists" in str(eng_exc.value).lower(), (
        f"a repeat CREATE TABLE must report table-already-exists, "
        f"got engine={eng_exc.value!r} sqlite={sq_exc.value!r}"
    )

    eng2 = _engine_conn(tmp_path)
    eng2.execute(ddl)
    eng2.execute("CREATE TABLE IF NOT EXISTS dup (id TEXT, n INTEGER)")
    sq2 = sqlite3.connect(":memory:")
    sq2.execute(ddl)
    sq2.execute("CREATE TABLE IF NOT EXISTS dup (id TEXT, n INTEGER)")


_VERBATIM = [
    ("nul", "a\x00b"),
    ("emoji", "memory \U0001f9e0 recall"),
    ("cjk", "記憶を思い出す"),
    ("rtl", "مرحبا"),
    ("trail_ws", "value with trailing   "),
    ("mixed", "\U0001f300\x00中文  "),
]


def test_verbatim_text_corpus(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, s TEXT)"
    insert = "INSERT INTO t (id, s) VALUES (?, ?)"
    eng, sq = _both(tmp_path, ddl, insert, _VERBATIM)
    _assert_parity(eng, sq, "SELECT id, s FROM t ORDER BY id")
    for rid, raw in _VERBATIM:
        got = eng.execute("SELECT s FROM t WHERE id = ?", (rid,)).fetchone()[0]
        assert got == raw


def test_verbatim_blob_corpus(tmp_path) -> None:
    ddl = "CREATE TABLE b (id TEXT, payload BLOB)"
    insert = "INSERT INTO b (id, payload) VALUES (?, ?)"
    blobs = [
        ("empty", b""),
        ("nul", b"\x00\x00\x00"),
        ("binary", b"\x00\xff\xfe\x80\x7f"),
        ("emoji_bytes", "\U0001f9e0".encode("utf-8")),
        ("trailing", b"abc   "),
    ]
    eng, sq = _both(tmp_path, ddl, insert, blobs)
    _assert_parity(eng, sq, "SELECT id, payload FROM b ORDER BY id")
    for bid, raw in blobs:
        got = eng.execute("SELECT payload FROM b WHERE id = ?", (bid,)).fetchone()[0]
        assert got == raw
        assert isinstance(got, bytes)


@pytest.mark.parametrize(
    "sql, needle",
    [
        ("SELECT DISTINCT id FROM records", "DISTINCT"),
        ("SELECT id FROM records UNION SELECT id FROM records", "UNION"),
    ],
)
def test_unsupported_sql_fails_loud(tmp_path, sql, needle) -> None:
    eng = _engine_conn(tmp_path)
    eng.execute(_DDL_RECORDS)
    with pytest.raises(Exception) as exc:
        eng.execute(sql).fetchall()
    assert needle in str(exc.value), (
        f"the rejection message {str(exc.value)!r} does not name {needle!r}"
    )

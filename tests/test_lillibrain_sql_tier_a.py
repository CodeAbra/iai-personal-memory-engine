from __future__ import annotations

import sqlite3

from iai_mcp import errors
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from iai_mcp.lillibrain.connection import LilliBrainConnection, _open_lilli_db
from iai_mcp.lillibrain.sql.ast_nodes import (
    BinOp,
    ColumnRef,
    FuncCall,
    NamedParam,
    SelectStmt,
)
from iai_mcp.lillibrain.sql.catalog import CatalogError
from iai_mcp.lillibrain.sql.lexer import TT, tokenize
from iai_mcp.lillibrain.sql.parser import ParseError, parse_sql


def _norm(rows) -> list[tuple]:
    return [tuple(r) for r in rows]


def _seed_both(
    tmp_path: Path, ddl: str, insert_sql: str, seed_rows: list[tuple]
) -> tuple[LilliBrainConnection, sqlite3.Connection]:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "engine.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    lilli.execute(ddl)
    for params in seed_rows:
        lilli.execute(insert_sql, params)

    sqlite_conn = sqlite3.connect(":memory:")
    sqlite_conn.row_factory = sqlite3.Row
    sqlite_conn.execute(ddl)
    for params in seed_rows:
        sqlite_conn.execute(insert_sql, params)
    sqlite_conn.commit()

    return lilli, sqlite_conn


def _assert_parity(
    lilli_conn: LilliBrainConnection,
    sqlite_conn: sqlite3.Connection,
    sql: str,
    params: tuple = (),
) -> None:
    lilli_rows = _norm(lilli_conn.execute(sql, params).fetchall())
    sqlite_rows = _norm(sqlite_conn.execute(sql, params).fetchall())
    assert lilli_rows == sqlite_rows, (
        f"parity mismatch for {sql!r} params={params!r}:\n"
        f"  lilli={lilli_rows!r}\n  sqlite={sqlite_rows!r}"
    )


def _assert_parity_named(
    lilli_conn: LilliBrainConnection,
    sqlite_conn: sqlite3.Connection,
    sql: str,
    params_dict: dict,
) -> None:
    lilli_rows = _norm(lilli_conn.execute(sql, params_dict).fetchall())
    sqlite_rows = _norm(sqlite_conn.execute(sql, params_dict).fetchall())
    assert lilli_rows == sqlite_rows, (
        f"named-param parity mismatch for {sql!r} params={params_dict!r}:\n"
        f"  lilli={lilli_rows!r}\n  sqlite={sqlite_rows!r}"
    )


_RECORDS_DDL = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL UNIQUE, "
    "created_at TEXT)"
)
_RECORDS_INSERT = "INSERT INTO records (id, created_at) VALUES (?, ?)"


def test_trailing_tokens_raise() -> None:
    with pytest.raises(ParseError):
        parse_sql("SELECT id FROM records ORDER BY a, b, c")

    with pytest.raises(ParseError):
        parse_sql("SELECT id FROM records LIMIT 5 garbage")


def test_order_by_parsed_not_dropped() -> None:
    stmt = parse_sql("SELECT id FROM records ORDER BY created_at DESC LIMIT 10")
    assert isinstance(stmt, SelectStmt)
    assert stmt.order_by_col == "created_at"
    assert stmt.order_by_desc is True
    assert stmt.limit == 10


def test_order_by_asc_default() -> None:
    stmt = parse_sql("SELECT id FROM records ORDER BY created_at")
    assert isinstance(stmt, SelectStmt)
    assert stmt.order_by_col == "created_at"
    assert stmt.order_by_desc is False
    assert stmt.limit is None


def test_order_by_explicit_asc() -> None:
    stmt = parse_sql("SELECT id FROM records ORDER BY vec_label ASC")
    assert isinstance(stmt, SelectStmt)
    assert stmt.order_by_col == "vec_label"
    assert stmt.order_by_desc is False


def _find_funccall(node) -> "FuncCall | None":
    if isinstance(node, FuncCall):
        return node
    for child_attr in ("left", "right", "operand"):
        child = getattr(node, child_attr, None)
        if child is not None:
            found = _find_funccall(child)
            if found is not None:
                return found
    for list_attr in ("args", "items"):
        children = getattr(node, list_attr, None)
        if children:
            for child in children:
                found = _find_funccall(child)
                if found is not None:
                    return found
    return None


def test_datetime_in_where_parses() -> None:
    stmt = parse_sql(
        "SELECT id FROM records WHERE datetime(created_at) <= datetime(?)"
        " ORDER BY datetime(created_at) DESC LIMIT ?"
    )
    assert isinstance(stmt, SelectStmt)
    fc = _find_funccall(stmt.where)
    assert fc is not None
    assert fc.name == "datetime"
    assert isinstance(fc.args[0], ColumnRef)
    assert fc.args[0].name == "created_at"
    assert stmt.order_by_col == "created_at"
    assert stmt.order_by_desc is True
    assert stmt.order_by_datetime is True
    assert stmt.limit_is_param is True


def test_datetime_tombstone_disjunction_parses() -> None:
    stmt = parse_sql(
        "SELECT id FROM records WHERE"
        " (tombstoned_at IS NULL OR datetime(tombstoned_at) > datetime(?))"
    )
    assert isinstance(stmt, SelectStmt)
    fc = _find_funccall(stmt.where)
    assert fc is not None and fc.name == "datetime"


def test_plain_order_by_not_datetime_flagged() -> None:
    stmt = parse_sql("SELECT id FROM records ORDER BY created_at DESC")
    assert isinstance(stmt, SelectStmt)
    assert stmt.order_by_col == "created_at"
    assert stmt.order_by_datetime is False


def test_datetime_deep_nesting_trips_depth_guard() -> None:
    expr = "created_at"
    for _ in range(60):
        expr = f"datetime({expr})"
    with pytest.raises(ParseError):
        parse_sql(f"SELECT id FROM records WHERE {expr} <= datetime(?)")


def test_datetime_wrong_arity_rejected() -> None:
    with pytest.raises(ParseError):
        parse_sql("SELECT id FROM records WHERE datetime(created_at, updated_at) <= ?")


def test_order_by_matches_sqlite(tmp_path) -> None:
    rows = [
        ("a", "2026-01-03"),
        ("b", "2026-01-01"),
        ("c", "2026-01-05"),
        ("d", "2026-01-02"),
    ]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        _assert_parity(lilli, sq, "SELECT id FROM records ORDER BY created_at ASC")
        _assert_parity(lilli, sq, "SELECT id FROM records ORDER BY created_at DESC")
        _assert_parity(lilli, sq, "SELECT * FROM records ORDER BY created_at DESC")
    finally:
        lilli.close()
        sq.close()


def test_order_by_null_ordering(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, n INTEGER)"
    insert = "INSERT INTO t (id, n) VALUES (?, ?)"
    rows = [
        ("a", 3),
        ("b", None),
        ("c", 1),
        ("d", None),
        ("e", 2),
    ]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(lilli, sq, "SELECT id, n FROM t ORDER BY n ASC")
        _assert_parity(lilli, sq, "SELECT id, n FROM t ORDER BY n DESC")
    finally:
        lilli.close()
        sq.close()


def test_order_by_limit_and_unprojected(tmp_path) -> None:
    rows = [
        ("a", "2026-01-03"),
        ("b", "2026-01-01"),
        ("c", "2026-01-05"),
        ("d", "2026-01-02"),
        ("e", "2026-01-04"),
    ]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records ORDER BY created_at DESC LIMIT 2",
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records ORDER BY created_at ASC LIMIT 3",
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records ORDER BY created_at DESC LIMIT 0",
        )
    finally:
        lilli.close()
        sq.close()


def test_order_by_stable_tiebreak(tmp_path) -> None:
    rows = [
        ("a", "2026-01-01"),
        ("b", "2026-01-01"),
        ("c", "2026-01-02"),
        ("d", "2026-01-01"),
        ("e", "2026-01-02"),
    ]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        _assert_parity(lilli, sq, "SELECT id FROM records ORDER BY created_at ASC")
        _assert_parity(lilli, sq, "SELECT id FROM records ORDER BY created_at DESC")
    finally:
        lilli.close()
        sq.close()


def test_min_max_matches_sqlite(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, n INTEGER, s TEXT)"
    insert = "INSERT INTO t (id, n, s) VALUES (?, ?, ?)"
    rows = [
        ("a", 3, "mango"),
        ("b", None, None),
        ("c", 1, "apple"),
        ("d", 5, "pear"),
        ("e", None, "banana"),
    ]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(lilli, sq, "SELECT MIN(n) FROM t")
        _assert_parity(lilli, sq, "SELECT MAX(n) FROM t")
        _assert_parity(lilli, sq, "SELECT MIN(s) FROM t")
        _assert_parity(lilli, sq, "SELECT MAX(s) FROM t")
        cur = lilli.execute("SELECT MAX(n) FROM t")
        assert cur.description[0][0] == "MAX(n)"
        _assert_parity(lilli, sq, "SELECT MAX(n) FROM t LIMIT 0")
        _assert_parity(lilli, sq, "SELECT MIN(s) FROM t LIMIT 0")
    finally:
        lilli.close()
        sq.close()


def test_min_max_empty_and_all_null(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, n INTEGER)"
    insert = "INSERT INTO t (id, n) VALUES (?, ?)"
    lilli, sq = _seed_both(tmp_path, ddl, insert, [])
    try:
        _assert_parity(lilli, sq, "SELECT MIN(n) FROM t")
        _assert_parity(lilli, sq, "SELECT MAX(n) FROM t")
    finally:
        lilli.close()
        sq.close()
    all_null = [("a", None), ("b", None), ("c", None)]
    lilli, sq = _seed_both(tmp_path, ddl, insert, all_null)
    try:
        _assert_parity(lilli, sq, "SELECT MIN(n) FROM t")
        _assert_parity(lilli, sq, "SELECT MAX(n) FROM t")
    finally:
        lilli.close()
        sq.close()


def test_max_created_at_parity(tmp_path) -> None:
    ddl = (
        "CREATE TABLE records ("
        "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
        "id TEXT NOT NULL UNIQUE, "
        "created_at TEXT NOT NULL, "
        "tombstoned_at TEXT)"
    )
    insert = (
        "INSERT INTO records (id, created_at, tombstoned_at) VALUES (?, ?, ?)"
    )
    rows = [
        ("a", "2026-01-03T00:00:00", None),
        ("b", "2026-01-09T00:00:00", "2026-01-10T00:00:00"),
        ("c", "2026-01-05T00:00:00", None),
        ("d", "2026-01-01T00:00:00", None),
    ]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT MAX(created_at) FROM records WHERE tombstoned_at IS NULL",
        )
        got = lilli.execute(
            "SELECT MAX(created_at) FROM records WHERE tombstoned_at IS NULL"
        ).fetchone()
        assert got[0] == "2026-01-05T00:00:00"
    finally:
        lilli.close()
        sq.close()


def test_rowid_select_matches_sqlite(tmp_path) -> None:
    rows = [
        ("a", "2026-01-03"),
        ("b", "2026-01-01"),
        ("c", "2026-01-05"),
    ]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        _assert_parity(lilli, sq, "SELECT rowid FROM records")
        _assert_parity(lilli, sq, "SELECT rowid, id FROM records")
        _assert_parity(lilli, sq, "SELECT rowid, vec_label FROM records")
    finally:
        lilli.close()
        sq.close()


def test_rowid_keyset_matches_sqlite(tmp_path) -> None:
    rows = [
        ("a", "2026-01-03"),
        ("b", "2026-01-01"),
        ("c", "2026-01-05"),
        ("d", "2026-01-02"),
    ]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        _assert_parity(
            lilli, sq, "SELECT id FROM records ORDER BY rowid DESC LIMIT 2"
        )
        _assert_parity(
            lilli, sq, "SELECT id FROM records ORDER BY rowid ASC LIMIT 3"
        )
        _assert_parity(
            lilli, sq, "SELECT id, rowid FROM records ORDER BY rowid DESC"
        )
    finally:
        lilli.close()
        sq.close()


def test_rowid_after_delete_insert(tmp_path) -> None:
    rows = [
        ("a", "2026-01-03"),
        ("b", "2026-01-01"),
        ("c", "2026-01-05"),
    ]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        for conn in (lilli, sq):
            conn.execute("DELETE FROM records WHERE id = ?", ("c",))
            conn.execute(_RECORDS_INSERT, ("d", "2026-01-02"))
        sq.commit()
        _assert_parity(lilli, sq, "SELECT id, rowid FROM records ORDER BY rowid")
        _assert_parity(
            lilli, sq, "SELECT id, rowid FROM records ORDER BY rowid DESC LIMIT 1"
        )
        got = lilli.execute(
            "SELECT rowid FROM records ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        assert got[0] == 4
    finally:
        lilli.close()
        sq.close()


def test_coalesce_where_matches_sqlite(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, pending INTEGER)"
    insert = "INSERT INTO t (id, pending) VALUES (?, ?)"
    rows = [
        ("a", 1),
        ("b", None),
        ("c", 0),
        ("d", 1),
        ("e", None),
    ]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT id FROM t WHERE COALESCE(pending, 0) = 1",
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM t WHERE COALESCE(pending, 0) = 0",
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM t WHERE COALESCE(pending, 0) = ?",
            (1,),
        )
        _assert_parity(
            lilli, sq,
            "SELECT COUNT(*) FROM t WHERE COALESCE(pending, 0) = 0",
        )
    finally:
        lilli.close()
        sq.close()


def test_coalesce_as_alias(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, pending INTEGER)"
    insert = "INSERT INTO t (id, pending) VALUES (?, ?)"
    rows = [
        ("a", 1),
        ("b", None),
        ("c", 0),
    ]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        sql = (
            "SELECT id, COALESCE(pending, 0) AS pending_flag FROM t"
        )
        _assert_parity(lilli, sq, sql)
        lilli_desc = [d[0] for d in lilli.execute(sql).description]
        sqlite_desc = [d[0] for d in sq.execute(sql).description]
        assert lilli_desc == sqlite_desc == ["id", "pending_flag"]
        _assert_parity(
            lilli, sq,
            "SELECT COALESCE(pending, 0) AS pending_flag FROM t",
        )
    finally:
        lilli.close()
        sq.close()


def test_select_bare_column_alias(tmp_path) -> None:
    rows = [
        ("a", "2026-01-03"),
        ("b", "2026-01-01"),
    ]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        sql = "SELECT id AS record_id, created_at AS made_at FROM records"
        _assert_parity(lilli, sq, sql)
        lilli_desc = [d[0] for d in lilli.execute(sql).description]
        sqlite_desc = [d[0] for d in sq.execute(sql).description]
        assert lilli_desc == sqlite_desc == ["record_id", "made_at"]
        _assert_parity(
            lilli, sq,
            "SELECT id, created_at AS made_at FROM records",
        )
    finally:
        lilli.close()
        sq.close()


_CONSUMER_DDL = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL UNIQUE, "
    "tier TEXT, "
    "created_at TEXT, "
    "tombstoned_at TEXT, "
    "embedding_pending INTEGER)"
)
_CONSUMER_INSERT = (
    "INSERT INTO records (id, tier, created_at, tombstoned_at, embedding_pending)"
    " VALUES (?, ?, ?, ?, ?)"
)
_CONSUMER_ROWS = [
    ("a", "episodic", "2026-01-03T00:00:00", None, 1),
    ("b", "episodic", "2026-01-01T00:00:00", None, None),
    ("c", "semantic", "2026-01-05T00:00:00", "2026-01-06T00:00:00", 0),
    ("d", "episodic", "2026-01-02T00:00:00", None, 1),
    ("e", "episodic", "2026-01-01T00:00:00", None, 0),
]

_CONSUMER_COLS = (
    "id, tier, created_at, tombstoned_at,"
    " COALESCE(embedding_pending, 0) AS embedding_pending"
)


def test_keyset_pending_parity(tmp_path) -> None:
    lilli, sq = _seed_both(
        tmp_path, _CONSUMER_DDL, _CONSUMER_INSERT, _CONSUMER_ROWS
    )
    try:
        sql = (
            f"SELECT {_CONSUMER_COLS} FROM records"
            " WHERE COALESCE(embedding_pending, 0) = 1"
            " ORDER BY rowid DESC LIMIT ?"
        )
        _assert_parity(lilli, sq, sql, (10,))
        _assert_parity(lilli, sq, sql, (1,))
        lilli_first = lilli.execute(sql, (10,)).fetchone()
        sqlite_first = sq.execute(sql, (10,)).fetchone()
        assert lilli_first[0] == sqlite_first[0]
        assert (
            lilli_first["embedding_pending"]
            == sqlite_first["embedding_pending"]
            == 1
        )
        assert lilli_first[0] == "d"
    finally:
        lilli.close()
        sq.close()


def test_recency_parity(tmp_path) -> None:
    lilli, sq = _seed_both(
        tmp_path, _CONSUMER_DDL, _CONSUMER_INSERT, _CONSUMER_ROWS
    )
    try:
        sql = (
            f"SELECT {_CONSUMER_COLS} FROM records"
            " WHERE tombstoned_at IS NULL ORDER BY created_at DESC"
        )
        _assert_parity(lilli, sq, sql)
        _assert_parity(
            lilli, sq,
            sql + " LIMIT ?",
            (3,),
        )
        lilli_desc = [d[0] for d in lilli.execute(sql).description]
        sqlite_desc = [d[0] for d in sq.execute(sql).description]
        assert lilli_desc == sqlite_desc
        assert lilli_desc[-1] == "embedding_pending"
    finally:
        lilli.close()
        sq.close()


def test_reembed_parity(tmp_path) -> None:
    lilli, sq = _seed_both(
        tmp_path, _CONSUMER_DDL, _CONSUMER_INSERT, _CONSUMER_ROWS
    )
    try:
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records"
            " WHERE COALESCE(embedding_pending, 0) = 1 AND tombstoned_at IS NULL"
            " ORDER BY rowid",
        )
    finally:
        lilli.close()
        sq.close()


def test_consumer_forms_after_delete_insert(tmp_path) -> None:
    lilli, sq = _seed_both(
        tmp_path, _CONSUMER_DDL, _CONSUMER_INSERT, _CONSUMER_ROWS
    )
    try:
        for conn in (lilli, sq):
            conn.execute("DELETE FROM records WHERE id = ?", ("a",))
            conn.execute(
                _CONSUMER_INSERT, ("f", "episodic", "2026-01-07T00:00:00", None, 1)
            )
        sq.commit()

        keyset = (
            f"SELECT {_CONSUMER_COLS} FROM records"
            " WHERE COALESCE(embedding_pending, 0) = 1"
            " ORDER BY rowid DESC LIMIT ?"
        )
        _assert_parity(lilli, sq, keyset, (10,))
        assert lilli.execute(keyset, (10,)).fetchone()[0] == "f"

        recency = (
            f"SELECT {_CONSUMER_COLS} FROM records"
            " WHERE tombstoned_at IS NULL ORDER BY created_at DESC"
        )
        _assert_parity(lilli, sq, recency)
    finally:
        lilli.close()
        sq.close()


def test_events_order_by_parity(tmp_path) -> None:
    ddl = "CREATE TABLE events (id TEXT, ts TEXT)"
    insert = "INSERT INTO events (id, ts) VALUES (?, ?)"
    rows = [
        ("e1", "2026-01-03T00:00:00"),
        ("e2", "2026-01-01T00:00:00"),
        ("e3", "2026-01-05T00:00:00"),
        ("e4", "2026-01-02T00:00:00"),
        ("e5", "2026-01-05T00:00:00"),
    ]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(
            lilli, sq, "SELECT id FROM events ORDER BY ts DESC LIMIT ?", (3,)
        )
        _assert_parity(
            lilli, sq, "SELECT id FROM events ORDER BY ts DESC LIMIT ?", (10,)
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM events WHERE ts > ? ORDER BY ts DESC LIMIT ?",
            ("2026-01-01T00:00:00", 10),
        )
    finally:
        lilli.close()
        sq.close()


def test_named_param_tokenizes() -> None:
    toks = tokenize("WHERE tags_json LIKE :pat")
    named = [t for t in toks if t.type == TT.NAMED_PARAM]
    assert len(named) == 1
    assert named[0].value == ":pat"


def test_named_param_underscore_and_digits_tokenize() -> None:
    toks = tokenize("SELECT id FROM records WHERE created_at LIKE :a_b1")
    named = [t for t in toks if t.type == TT.NAMED_PARAM]
    assert len(named) == 1
    assert named[0].value == ":a_b1"


def test_named_param_bare_colon_rejected() -> None:
    with pytest.raises(SyntaxError):
        tokenize(":")


def test_named_param_parses_to_node() -> None:
    stmt = parse_sql(
        "SELECT id FROM records WHERE tags_json LIKE :pat"
    )
    assert isinstance(stmt, SelectStmt)
    assert isinstance(stmt.where, BinOp)
    assert stmt.where.op == "LIKE"
    assert isinstance(stmt.where.right, NamedParam)
    assert stmt.where.right.name == "pat"


def test_named_param_like_parity(tmp_path: Path) -> None:
    lilli, sq = _seed_both(
        tmp_path, _RECORDS_DDL, _RECORDS_INSERT,
        [("a", "2026-01-01T00:00:00x"), ("bb", "2026-01-02T00:00:00y")],
    )
    try:
        _assert_parity_named(
            lilli, sq,
            "SELECT id FROM records WHERE created_at LIKE :pat",
            {"pat": "%x%"},
        )
        _assert_parity_named(
            lilli, sq,
            "SELECT id FROM records WHERE created_at LIKE :pat",
            {"pat": "%zzz%"},
        )
    finally:
        lilli.close()
        sq.close()


def test_named_param_two_keys(tmp_path: Path) -> None:
    lilli, sq = _seed_both(
        tmp_path, _RECORDS_DDL, _RECORDS_INSERT,
        [("a", "2026-01-01T00:00:00x"), ("bb", "2026-01-02T00:00:00y")],
    )
    try:
        _assert_parity_named(
            lilli, sq,
            "SELECT id FROM records WHERE created_at LIKE :pat AND id = :who",
            {"pat": "%x%", "who": "a"},
        )
    finally:
        lilli.close()
        sq.close()


def test_named_param_tuple_rejected(tmp_path: Path) -> None:
    lilli, sq = _seed_both(
        tmp_path, _RECORDS_DDL, _RECORDS_INSERT,
        [("a", "2026-01-01T00:00:00x")],
    )
    try:
        sql = "SELECT id FROM records WHERE created_at LIKE :pat"
        with pytest.raises(Exception):
            lilli.execute(sql, ("%x%",)).fetchall()
    finally:
        lilli.close()
        sq.close()


def test_named_param_mixing_rejected(tmp_path: Path) -> None:
    lilli, sq = _seed_both(
        tmp_path, _RECORDS_DDL, _RECORDS_INSERT,
        [("a", "2026-01-01T00:00:00x")],
    )
    try:
        sql = "SELECT id FROM records WHERE created_at LIKE :pat AND id = ?"
        with pytest.raises(Exception):
            sq.execute(sql, {"pat": "%x%", "1": "a"}).fetchall()
        with pytest.raises(Exception):
            lilli.execute(sql, {"pat": "%x%"}).fetchall()
    finally:
        lilli.close()
        sq.close()


def test_named_param_missing_key_rejected(tmp_path: Path) -> None:
    lilli, sq = _seed_both(
        tmp_path, _RECORDS_DDL, _RECORDS_INSERT,
        [("a", "2026-01-01T00:00:00x")],
    )
    try:
        sql = "SELECT id FROM records WHERE created_at LIKE :missing"
        with pytest.raises(Exception):
            sq.execute(sql, {"pat": "%x%"}).fetchall()
        with pytest.raises(Exception):
            lilli.execute(sql, {"pat": "%x%"}).fetchall()
    finally:
        lilli.close()
        sq.close()


_BLOB_DDL = "CREATE TABLE t (id TEXT, b BLOB)"


def test_blob_literal_tokenizes() -> None:
    toks = tokenize("INSERT INTO t (id, b) VALUES ('a', x'')")
    blobs = [t for t in toks if t.type == TT.BLOB]
    assert len(blobs) == 1
    assert blobs[0].value == "x''"
    assert all(t.value != "x" for t in toks if t.type == TT.IDENT)


def test_blob_literal_hex_tokenizes() -> None:
    toks = tokenize("INSERT INTO t (id, b) VALUES ('a', x'48656c6c6f')")
    blobs = [t for t in toks if t.type == TT.BLOB]
    assert len(blobs) == 1
    assert blobs[0].value == "x'48656c6c6f'"


def test_blob_literal_uppercase_x_tokenizes() -> None:
    toks = tokenize("INSERT INTO t (id, b) VALUES ('a', X'00FF')")
    blobs = [t for t in toks if t.type == TT.BLOB]
    assert len(blobs) == 1
    assert blobs[0].value == "X'00FF'"


def test_blob_literal_empty_parity(tmp_path: Path) -> None:
    insert = "INSERT INTO t (id, b) VALUES ('a', x'')"
    lilli, sq = _seed_both(tmp_path, _BLOB_DDL, insert, [])
    try:
        lilli.execute(insert)
        sq.execute(insert)
        sq.commit()
        _assert_parity(lilli, sq, "SELECT id, b FROM t")
        got = lilli.execute("SELECT b FROM t").fetchone()
        assert got[0] == b""
    finally:
        lilli.close()
        sq.close()


def test_blob_literal_hex_parity(tmp_path: Path) -> None:
    insert = "INSERT INTO t (id, b) VALUES ('a', x'48656c6c6f')"
    lilli, sq = _seed_both(tmp_path, _BLOB_DDL, insert, [])
    try:
        lilli.execute(insert)
        sq.execute(insert)
        sq.commit()
        _assert_parity(lilli, sq, "SELECT id, b FROM t")
        got = lilli.execute("SELECT b FROM t").fetchone()
        assert got[0] == b"Hello"
        assert len(got[0]) == 5
    finally:
        lilli.close()
        sq.close()


def test_blob_literal_binary_parity(tmp_path: Path) -> None:
    insert = "INSERT INTO t (id, b) VALUES ('a', x'00ff')"
    lilli, sq = _seed_both(tmp_path, _BLOB_DDL, insert, [])
    try:
        lilli.execute(insert)
        sq.execute(insert)
        sq.commit()
        _assert_parity(lilli, sq, "SELECT id, b FROM t")
        got = lilli.execute("SELECT b FROM t").fetchone()
        assert got[0] == b"\x00\xff"
    finally:
        lilli.close()
        sq.close()


def test_blob_literal_odd_length_fails_closed(tmp_path: Path) -> None:
    insert = "INSERT INTO t (id, b) VALUES ('a', x'0')"
    lilli, sq = _seed_both(tmp_path, _BLOB_DDL, insert, [])
    try:
        with pytest.raises(Exception):
            lilli.execute(insert)
    finally:
        lilli.close()
        sq.close()


_GROUP_DDL = "CREATE TABLE t (id TEXT, c TEXT, k INTEGER)"
_GROUP_INSERT = "INSERT INTO t (id, c, k) VALUES (?, ?, ?)"
_GROUP_ROWS = [
    ("r1", "x", 1),
    ("r2", "x", 1),
    ("r3", "x", 1),
    ("r4", "y", 2),
    ("r5", "y", 2),
    ("r6", "z", 3),
]


def test_group_by_count_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, _GROUP_ROWS)
    try:
        sql = "SELECT c, COUNT(*) FROM t GROUP BY c"
        _assert_parity(lilli, sq, sql)
        lilli_desc = [d[0] for d in lilli.execute(sql).description]
        sqlite_desc = [d[0] for d in sq.execute(sql).description]
        assert lilli_desc == sqlite_desc == ["c", "COUNT(*)"]
    finally:
        lilli.close()
        sq.close()


def test_group_by_count_alias_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, _GROUP_ROWS)
    try:
        sql = "SELECT c, COUNT(*) AS n FROM t GROUP BY c"
        _assert_parity(lilli, sq, sql)
        lilli_desc = [d[0] for d in lilli.execute(sql).description]
        sqlite_desc = [d[0] for d in sq.execute(sql).description]
        assert lilli_desc == sqlite_desc == ["c", "n"]
    finally:
        lilli.close()
        sq.close()


def test_group_by_count_after_where_parity(tmp_path) -> None:
    rows = _GROUP_ROWS + [("r7", None, 9)]
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT c, COUNT(*) AS n FROM t WHERE c IS NOT NULL GROUP BY c",
        )
    finally:
        lilli.close()
        sq.close()


def test_group_by_having_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, _GROUP_ROWS)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT c, COUNT(*) AS n FROM t GROUP BY c HAVING COUNT(*) >= 3",
        )
        _assert_parity(
            lilli, sq,
            "SELECT c, COUNT(*) AS n FROM t GROUP BY c HAVING COUNT(*) > 1",
        )
        _assert_parity(
            lilli, sq,
            "SELECT c, COUNT(*) AS n FROM t GROUP BY c HAVING COUNT(*) = 1",
        )
    finally:
        lilli.close()
        sq.close()


def test_group_by_null_key_parity(tmp_path) -> None:
    rows = _GROUP_ROWS + [("r7", None, 9), ("r8", None, 9)]
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, rows)
    try:
        _assert_parity(lilli, sq, "SELECT c, COUNT(*) AS n FROM t GROUP BY c")
    finally:
        lilli.close()
        sq.close()


def test_group_by_empty_table_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, [])
    try:
        _assert_parity(lilli, sq, "SELECT c, COUNT(*) AS n FROM t GROUP BY c")
    finally:
        lilli.close()
        sq.close()


def test_group_by_bare_columns_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, _GROUP_ROWS)
    try:
        _assert_parity(lilli, sq, "SELECT id, c FROM t GROUP BY c")
        _assert_parity(
            lilli, sq,
            "SELECT id, c FROM t GROUP BY c HAVING COUNT(*) >= 3",
        )
    finally:
        lilli.close()
        sq.close()


def test_group_by_multikey_order_by_parity(tmp_path) -> None:
    rows = [
        ("r1", "x", 0),
        ("r2", "x", 0),
        ("r3", "w", 0),
        ("r4", "w", 0),
        ("r5", "y", 0),
        ("r6", "z", 0),
        ("r7", "z", 0),
        ("r8", "z", 0),
    ]
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT c, COUNT(*) AS n FROM t GROUP BY c ORDER BY n ASC, c ASC",
        )
    finally:
        lilli.close()
        sq.close()


def test_order_by_multikey_mixed_direction_parity(tmp_path) -> None:
    rows = [
        ("r1", "x", 0),
        ("r2", "x", 0),
        ("r3", "w", 0),
        ("r4", "w", 0),
        ("r5", "y", 0),
        ("r6", "z", 0),
        ("r7", "z", 0),
        ("r8", "z", 0),
    ]
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT c, COUNT(*) AS n FROM t GROUP BY c ORDER BY n DESC, c ASC",
        )
        _assert_parity(
            lilli, sq,
            "SELECT c, COUNT(*) AS n FROM t GROUP BY c ORDER BY n ASC, c DESC",
        )
    finally:
        lilli.close()
        sq.close()


def test_group_by_multikey_order_by_null_element_parity(tmp_path) -> None:
    rows = [
        ("r1", None, 0),
        ("r2", None, 0),
        ("r3", "a", 0),
        ("r4", "a", 0),
        ("r5", "b", 0),
        ("r6", "b", 0),
    ]
    lilli, sq = _seed_both(tmp_path, _GROUP_DDL, _GROUP_INSERT, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT c, COUNT(*) AS n FROM t GROUP BY c ORDER BY n ASC, c ASC",
        )
        _assert_parity(
            lilli, sq,
            "SELECT c, COUNT(*) AS n FROM t GROUP BY c ORDER BY n ASC, c DESC",
        )
    finally:
        lilli.close()
        sq.close()


def test_in_param_list_parity(tmp_path) -> None:
    rows = [
        ("a", "2026-01-01"),
        ("b", "2026-01-02"),
        ("c", "2026-01-03"),
        ("d", "2026-01-04"),
    ]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE created_at IN (?, ?, ?)",
            ("2026-01-01", "2026-01-03", "2026-01-09"),
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE created_at IN (?)",
            ("2026-01-02",),
        )
    finally:
        lilli.close()
        sq.close()


def test_in_literal_list_parity(tmp_path) -> None:
    rows = [
        ("a", "2026-01-01"),
        ("b", "2026-01-02"),
        ("c", "2026-01-03"),
    ]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE created_at IN ('2026-01-01', '2026-01-03')",
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE created_at IN ('zzz', 'yyy')",
        )
    finally:
        lilli.close()
        sq.close()


_CRISIS_DDL = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL UNIQUE, "
    "tier TEXT, "
    "created_at TEXT, "
    "tombstoned_at TEXT, "
    "community_id TEXT)"
)
_CRISIS_INSERT = (
    "INSERT INTO records (id, tier, created_at, tombstoned_at, community_id)"
    " VALUES (?, ?, ?, ?, ?)"
)


def test_crisis_sizing_consumer_parity(tmp_path) -> None:
    rows = [
        ("a", "episodic", "2026-01-01", None, "c1"),
        ("b", "episodic", "2026-01-01", None, "c1"),
        ("c", "episodic", "2026-01-01", None, "c1"),
        ("d", "episodic", "2026-01-01", None, "c2"),
        ("e", "episodic", "2026-01-01", None, "c2"),
        ("f", "episodic", "2026-01-01", None, "c3"),
        ("g", "episodic", "2026-01-01", None, "c4"),
        ("h", "episodic", "2026-01-01", None, "c4"),
        ("i", "episodic", "2026-01-01", None, None),
    ]
    lilli, sq = _seed_both(tmp_path, _CRISIS_DDL, _CRISIS_INSERT, rows)
    try:
        sizing = (
            "SELECT community_id, COUNT(*) AS n FROM records "
            "WHERE community_id IS NOT NULL "
            "GROUP BY community_id ORDER BY n ASC, community_id ASC"
        )
        _assert_parity(lilli, sq, sizing)
        lilli_desc = [d[0] for d in lilli.execute(sizing).description]
        sqlite_desc = [d[0] for d in sq.execute(sizing).description]
        assert lilli_desc == sqlite_desc == ["community_id", "n"]
    finally:
        lilli.close()
        sq.close()


def test_migrate_collapsed_timestamps_consumer_parity(tmp_path) -> None:
    rows = [
        ("a", "episodic", "2026-01-01T00:00:00", None, None),
        ("b", "episodic", "2026-01-01T00:00:00", None, None),
        ("c", "episodic", "2026-01-01T00:00:00", None, None),
        ("d", "episodic", "2026-01-01T00:00:00", None, None),
        ("e", "episodic", "2026-01-02T00:00:00", None, None),
        ("f", "episodic", "2026-01-02T00:00:00", None, None),
        ("g", "episodic", "2026-01-03T00:00:00", None, None),
        ("h", "semantic", "2026-01-01T00:00:00", None, None),
        ("i", "episodic", "2026-01-01T00:00:00", "2026-01-09", None),
    ]
    lilli, sq = _seed_both(tmp_path, _CRISIS_DDL, _CRISIS_INSERT, rows)
    try:
        collapsed = (
            "SELECT id, created_at FROM records"
            " WHERE tier = 'episodic'"
            "   AND tombstoned_at IS NULL"
            " GROUP BY created_at"
            " HAVING COUNT(*) >= 3"
        )
        _assert_parity(lilli, sq, collapsed)
        candidate_created_ats = [
            row[1] for row in sq.execute(collapsed).fetchall()
        ]
        placeholders = ",".join("?" * len(candidate_created_ats))
        followup = (
            "SELECT id FROM records"
            " WHERE tier = 'episodic'"
            "   AND tombstoned_at IS NULL"
            f"   AND created_at IN ({placeholders})"
        )
        _assert_parity(lilli, sq, followup, tuple(candidate_created_ats))
    finally:
        lilli.close()
        sq.close()


def test_bracket_ident_tokenizes() -> None:
    toks = tokenize("ALTER TABLE [records] RENAME TO [dest]")
    idents = [t.value for t in toks if t.type == TT.IDENT]
    assert "records" in idents
    assert "dest" in idents
    assert all("[" not in t.value and "]" not in t.value for t in toks)


def test_alter_rename_parity(tmp_path) -> None:
    rows = [("a1", "2026-01-01"), ("a2", "2026-01-02")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        rename = "ALTER TABLE [records] RENAME TO [records_old]"
        lilli.execute(rename)
        sq.execute(rename)
        sq.commit()
        _assert_parity(
            lilli, sq, "SELECT id, created_at FROM records_old ORDER BY id"
        )
        with pytest.raises(CatalogError):
            lilli.execute("SELECT id FROM records").fetchall()
        with pytest.raises(sqlite3.OperationalError):
            sq.execute("SELECT id FROM records").fetchall()
    finally:
        lilli.close()
        sq.close()


def test_alter_rename_bare_ident_parity(tmp_path) -> None:
    rows = [("b1", "2026-02-01")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        rename = "ALTER TABLE records RENAME TO records_new"
        lilli.execute(rename)
        sq.execute(rename)
        sq.commit()
        _assert_parity(lilli, sq, "SELECT id, created_at FROM records_new")
    finally:
        lilli.close()
        sq.close()


def test_alter_rename_survives_reopen(tmp_path) -> None:
    db_path = tmp_path / "rename_reopen.db"
    pager, catalog, root_map = _open_lilli_db(db_path)
    conn = LilliBrainConnection(pager, catalog, root_map)
    conn.execute(_RECORDS_DDL)
    conn.execute(_RECORDS_INSERT, ("r1", "2026-03-01"))
    conn.execute(_RECORDS_INSERT, ("r2", "2026-03-02"))
    conn.execute("ALTER TABLE [records] RENAME TO [records_old]")
    conn.close()

    pager2, catalog2, root_map2 = _open_lilli_db(db_path)
    conn2 = LilliBrainConnection(pager2, catalog2, root_map2)
    try:
        out = _norm(
            conn2.execute(
                "SELECT id, created_at FROM records_old ORDER BY id"
            ).fetchall()
        )
        assert out == [("r1", "2026-03-01"), ("r2", "2026-03-02")]
        with pytest.raises(CatalogError):
            conn2.execute("SELECT id FROM records").fetchall()
    finally:
        conn2.close()


def test_drop_table_if_exists_parity(tmp_path) -> None:
    rows = [("d1", "2026-04-01")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        drop = "DROP TABLE IF EXISTS records"
        lilli.execute(drop)
        sq.execute(drop)
        sq.commit()
        with pytest.raises(CatalogError):
            lilli.execute("SELECT id FROM records").fetchall()
        with pytest.raises(sqlite3.OperationalError):
            sq.execute("SELECT id FROM records").fetchall()
    finally:
        lilli.close()
        sq.close()


def test_drop_table_absent_noop(tmp_path) -> None:
    rows = [("d2", "2026-04-02")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        lilli.execute("DROP TABLE IF EXISTS does_not_exist")
        sq.execute("DROP TABLE IF EXISTS does_not_exist")
        sq.commit()
        with pytest.raises(CatalogError):
            lilli.execute("DROP TABLE does_not_exist")
        with pytest.raises(sqlite3.OperationalError):
            sq.execute("DROP TABLE does_not_exist")
    finally:
        lilli.close()
        sq.close()


def test_drop_table_survives_reopen(tmp_path) -> None:
    db_path = tmp_path / "drop_reopen.db"
    pager, catalog, root_map = _open_lilli_db(db_path)
    conn = LilliBrainConnection(pager, catalog, root_map)
    conn.execute(_RECORDS_DDL)
    conn.execute(_RECORDS_INSERT, ("x1", "2026-05-01"))
    conn.execute("DROP TABLE IF EXISTS records")
    conn.close()

    pager2, catalog2, root_map2 = _open_lilli_db(db_path)
    conn2 = LilliBrainConnection(pager2, catalog2, root_map2)
    try:
        assert "records" not in root_map2
        with pytest.raises(CatalogError):
            conn2.execute("SELECT id FROM records").fetchall()
    finally:
        conn2.close()


def test_drop_then_create_same_name_lands_in_fresh_root(tmp_path) -> None:
    db_path = tmp_path / "drop_recreate.db"
    pager, catalog, root_map = _open_lilli_db(db_path)
    conn = LilliBrainConnection(pager, catalog, root_map)
    conn.execute(_RECORDS_DDL)
    conn.execute(_RECORDS_INSERT, ("old", "2026-06-01"))
    conn.execute("DROP TABLE IF EXISTS records")
    conn.execute(_RECORDS_DDL)
    conn.execute(_RECORDS_INSERT, ("fresh", "2026-06-02"))
    conn.close()

    pager2, catalog2, root_map2 = _open_lilli_db(db_path)
    conn2 = LilliBrainConnection(pager2, catalog2, root_map2)
    try:
        out = _norm(
            conn2.execute("SELECT id FROM records ORDER BY id").fetchall()
        )
        assert out == [("fresh",)]
    finally:
        conn2.close()


def test_double_equals_tokenizes_to_single_equals() -> None:
    toks = tokenize("WHERE id == 'a'")
    ops = [t for t in toks if t.type == TT.OP]
    assert len(ops) == 1
    assert ops[0].value == "="


def test_operators_unchanged() -> None:
    for src, expected in [
        ("a != b", "!="),
        ("a <> b", "<>"),
        ("a <= b", "<="),
        ("a >= b", ">="),
        ("a < b", "<"),
        ("a > b", ">"),
        ("a = b", "="),
    ]:
        ops = [t for t in tokenize(src) if t.type == TT.OP]
        assert len(ops) == 1, f"{src!r} produced {len(ops)} OP tokens"
        assert ops[0].value == expected, f"{src!r} -> {ops[0].value!r}"


def test_double_equals_operator_parity(tmp_path) -> None:
    rows = [("a", "2026-01-01"), ("b", "2026-01-02")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        _assert_parity(lilli, sq, "SELECT id FROM records WHERE id == 'a'")
        eq2 = _norm(
            lilli.execute("SELECT id FROM records WHERE id == 'a'").fetchall()
        )
        eq1 = _norm(
            lilli.execute("SELECT id FROM records WHERE id = 'a'").fetchall()
        )
        assert eq2 == eq1 == [("a",)]
    finally:
        lilli.close()
        sq.close()


def test_double_equals_compound_parity(tmp_path) -> None:
    ddl = "CREATE TABLE pairs (a TEXT, b TEXT)"
    insert = "INSERT INTO pairs (a, b) VALUES (?, ?)"
    rows = [("x", "y"), ("x", "z"), ("p", "y")]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT a, b FROM pairs WHERE a == 'x' AND b == 'y'",
        )
    finally:
        lilli.close()
        sq.close()


def test_scalar_count_star_as_alias_parity(tmp_path) -> None:
    rows = [("a", "2026-01-01"), ("b", "2026-01-02"), ("c", "2026-01-03")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        sql = "SELECT COUNT(*) AS n FROM records"
        _assert_parity(lilli, sq, sql)
        lilli_desc = [d[0] for d in lilli.execute(sql).description]
        sqlite_desc = [d[0] for d in sq.execute(sql).description]
        assert lilli_desc == sqlite_desc == ["n"]
        where_sql = "SELECT COUNT(*) AS n FROM records WHERE id = 'a'"
        _assert_parity(lilli, sq, where_sql)
        bare = "SELECT COUNT(*) FROM records"
        _assert_parity(lilli, sq, bare)
        lilli_bare = [d[0] for d in lilli.execute(bare).description]
        sqlite_bare = [d[0] for d in sq.execute(bare).description]
        assert lilli_bare == sqlite_bare == ["COUNT(*)"]
    finally:
        lilli.close()
        sq.close()


_REPLACE_DDL = "CREATE TABLE kv (k INTEGER PRIMARY KEY, v TEXT)"
_REPLACE_INSERT = "INSERT INTO kv (k, v) VALUES (?, ?)"


def test_insert_or_replace_overwrites_on_conflict(tmp_path) -> None:
    rows = [(1, "first"), (2, "second")]
    lilli, sq = _seed_both(tmp_path, _REPLACE_DDL, _REPLACE_INSERT, rows)
    try:
        replace_sql = "INSERT OR REPLACE INTO kv (k, v) VALUES (1, 'overwritten')"
        lilli.execute(replace_sql)
        sq.execute(replace_sql)
        sq.commit()
        _assert_parity(lilli, sq, "SELECT k, v FROM kv ORDER BY k")
        result = _norm(
            lilli.execute("SELECT k, v FROM kv WHERE k = 1").fetchall()
        )
        assert result == [(1, "overwritten")]
    finally:
        lilli.close()
        sq.close()


def test_insert_or_replace_inserts_on_miss(tmp_path) -> None:
    rows = [(1, "first"), (2, "second")]
    lilli, sq = _seed_both(tmp_path, _REPLACE_DDL, _REPLACE_INSERT, rows)
    try:
        replace_sql = "INSERT OR REPLACE INTO kv (k, v) VALUES (3, 'third')"
        lilli.execute(replace_sql)
        sq.execute(replace_sql)
        sq.commit()
        _assert_parity(lilli, sq, "SELECT k, v FROM kv ORDER BY k")
        assert len(_norm(lilli.execute("SELECT k FROM kv").fetchall())) == 3
    finally:
        lilli.close()
        sq.close()


def test_insert_or_replace_not_null_parity(tmp_path) -> None:
    ddl = "CREATE TABLE nn (k INTEGER PRIMARY KEY, v TEXT NOT NULL)"
    insert = "INSERT INTO nn (k, v) VALUES (?, ?)"
    rows = [(1, "present")]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        bad_replace = "INSERT OR REPLACE INTO nn (k) VALUES (1)"
        with pytest.raises(sqlite3.IntegrityError):
            sq.execute(bad_replace)
        with pytest.raises(ValueError):
            lilli.execute(bad_replace)
        lilli.execute("INSERT OR REPLACE INTO nn (k, v) VALUES (1, 'next')")
        result = _norm(lilli.execute("SELECT k, v FROM nn ORDER BY k").fetchall())
        assert result == [(1, "next")]
    finally:
        lilli.close()
        sq.close()


def test_cursor_iteration_parity(tmp_path) -> None:
    rows = [("a", "2026-01-01"), ("b", "2026-01-02"), ("c", "2026-01-03")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        sql = "SELECT id, created_at FROM records ORDER BY id"
        lilli_iter = [tuple(row) for row in lilli.execute(sql)]
        sqlite_iter = [tuple(row) for row in sq.execute(sql)]
        assert lilli_iter == sqlite_iter
        cur = lilli.execute(sql)
        _ = [row for row in cur]
        assert cur.fetchall() == []
    finally:
        lilli.close()
        sq.close()


def test_pragma_table_info_iteration_parity(tmp_path) -> None:
    rows = [("a", "2026-01-01")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        pragma = "PRAGMA table_info(records)"
        lilli_cols = {row[1] for row in lilli.execute(pragma)}
        sqlite_cols = {row[1] for row in sq.execute(pragma)}
        assert lilli_cols == sqlite_cols
    finally:
        lilli.close()
        sq.close()


def test_integer_literal_in_select_list_parity(tmp_path) -> None:
    ddl = (
        "CREATE TABLE records ("
        "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
        "id TEXT NOT NULL, "
        "embedding_pending INTEGER)"
    )
    insert = "INSERT INTO records (id, embedding_pending) VALUES (?, ?)"
    seed = [("r1", 1), ("r2", 0), ("r3", 1)]

    pager, catalog, root_map = _open_lilli_db(tmp_path / "engine.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    lilli.execute(ddl)
    for p in seed:
        lilli.execute(insert, p)

    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(ddl)
    for p in seed:
        sq.execute(insert, p)
    sq.commit()

    try:
        q1 = "SELECT 1 FROM records WHERE COALESCE(embedding_pending, 0) = 1 LIMIT 1"
        lilli_rows = _norm(lilli.execute(q1).fetchall())
        sqlite_rows = _norm(sq.execute(q1).fetchall())
        assert lilli_rows == sqlite_rows, (
            f"SELECT 1 LIMIT 1: lilli={lilli_rows!r} sq={sqlite_rows!r}"
        )
        q2 = "SELECT 1 FROM records WHERE COALESCE(embedding_pending, 0) = 1"
        lilli_rows2 = _norm(lilli.execute(q2).fetchall())
        sqlite_rows2 = _norm(sq.execute(q2).fetchall())
        assert lilli_rows2 == sqlite_rows2, (
            f"SELECT 1 (all): lilli={lilli_rows2!r} sq={sqlite_rows2!r}"
        )
        q3 = "SELECT id, 1 FROM records WHERE embedding_pending = 1"
        lilli_rows3 = _norm(lilli.execute(q3).fetchall())
        sqlite_rows3 = _norm(sq.execute(q3).fetchall())
        assert lilli_rows3 == sqlite_rows3, (
            f"SELECT id, 1: lilli={lilli_rows3!r} sq={sqlite_rows3!r}"
        )
    finally:
        lilli.close()
        sq.close()


def test_ctas_creates_and_populates_parity(tmp_path) -> None:
    ddl = (
        "CREATE TABLE records ("
        "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
        "id TEXT NOT NULL, "
        "tier TEXT, "
        "created_at TEXT)"
    )
    insert = "INSERT INTO records (id, tier, created_at) VALUES (?, ?, ?)"
    seed = [
        ("id-1", "episodic", "2026-01-01"),
        ("id-2", "semantic", "2026-01-02"),
        ("id-3", "episodic", "2026-01-03"),
    ]

    pager, catalog, root_map = _open_lilli_db(tmp_path / "engine.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    lilli.execute(ddl)
    for p in seed:
        lilli.execute(insert, p)

    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(ddl)
    for p in seed:
        sq.execute(insert, p)
    sq.commit()

    ctas = "CREATE TABLE records_backup AS SELECT id, tier, created_at FROM records"

    try:
        lilli.execute(ctas)
        sq.execute(ctas)

        lilli_rows = _norm(
            lilli.execute("SELECT id, tier, created_at FROM records_backup ORDER BY id").fetchall()
        )
        sq_rows = _norm(
            sq.execute("SELECT id, tier, created_at FROM records_backup ORDER BY id").fetchall()
        )
        assert lilli_rows == sq_rows, (
            f"CTAS parity: lilli={lilli_rows!r} sq={sq_rows!r}"
        )
    finally:
        lilli.close()
        sq.close()


def test_ctas_blob_column_round_trips(tmp_path) -> None:
    ddl = (
        "CREATE TABLE blobs ("
        "id TEXT NOT NULL, "
        "payload BLOB NOT NULL)"
    )
    blob_a = b"\x00\x01\x02\x03\xff"
    blob_b = b"\xde\xad\xbe\xef"

    pager, catalog, root_map = _open_lilli_db(tmp_path / "blob_engine.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    lilli.execute(ddl)
    lilli.execute("INSERT INTO blobs (id, payload) VALUES (?, ?)", ("a", blob_a))
    lilli.execute("INSERT INTO blobs (id, payload) VALUES (?, ?)", ("b", blob_b))

    ctas = "CREATE TABLE blobs_backup AS SELECT id, payload FROM blobs"
    lilli.execute(ctas)

    rows = lilli.execute("SELECT id, payload FROM blobs_backup ORDER BY id").fetchall()
    try:
        got = {str(r["id"]): bytes(r["payload"]) for r in rows}
    finally:
        lilli.close()

    assert got == {"a": blob_a, "b": blob_b}, (
        f"CTAS BLOB round-trip failed: {got!r}"
    )


def test_explain_does_not_crash(tmp_path) -> None:
    rows = [("a", "2026-01-01"), ("b", "2026-01-02")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        inner = (
            "SELECT id, created_at FROM records"
            " WHERE id = 'a' ORDER BY created_at DESC LIMIT 10"
        )
        explain_qp = f"EXPLAIN QUERY PLAN {inner}"
        explain_bare = f"EXPLAIN {inner}"

        lilli.execute(explain_qp).fetchall()
        lilli.execute(explain_bare).fetchall()
        sq.execute(explain_qp).fetchall()
        sq.execute(explain_bare).fetchall()
    finally:
        lilli.close()
        sq.close()


_NAMED_DML_DDL = "CREATE TABLE t (id TEXT NOT NULL, n INTEGER)"
_NAMED_DML_INSERT_POS = "INSERT INTO t (id, n) VALUES (?, ?)"


def test_named_insert_parity(tmp_path: Path) -> None:
    lilli, sq = _seed_both(tmp_path, _NAMED_DML_DDL, _NAMED_DML_INSERT_POS, [])
    try:
        lilli.execute("INSERT INTO t (id, n) VALUES (:id, :n)", {"id": "x", "n": 5})
        sq.execute("INSERT INTO t (id, n) VALUES (:id, :n)", {"id": "x", "n": 5})
        sq.commit()

        _assert_parity(lilli, sq, "SELECT id, n FROM t WHERE id = 'x'")
        lilli_rows = _norm(lilli.execute("SELECT id, n FROM t WHERE id = 'x'").fetchall())
        assert lilli_rows == [("x", 5)], (
            f"named INSERT stored wrong values: {lilli_rows!r}"
        )
    finally:
        lilli.close()
        sq.close()


def test_named_insert_missing_key_raises(tmp_path: Path) -> None:
    lilli, sq = _seed_both(tmp_path, _NAMED_DML_DDL, _NAMED_DML_INSERT_POS, [])
    try:
        with pytest.raises(Exception):
            lilli.execute("INSERT INTO t (id, n) VALUES (:id, :n)", {"id": "x"})
    finally:
        lilli.close()
        sq.close()


def test_named_update_parity(tmp_path: Path) -> None:
    seed = [("alice", 1), ("bob", 2)]
    lilli, sq = _seed_both(tmp_path, _NAMED_DML_DDL, _NAMED_DML_INSERT_POS, seed)
    try:
        update_sql = "UPDATE t SET n = :newn WHERE id = :wid"
        lilli.execute(update_sql, {"newn": 99, "wid": "alice"})
        sq.execute(update_sql, {"newn": 99, "wid": "alice"})
        sq.commit()

        _assert_parity(lilli, sq, "SELECT id, n FROM t ORDER BY id")
        lilli_rows = _norm(lilli.execute("SELECT id, n FROM t WHERE id = 'alice'").fetchall())
        assert lilli_rows == [("alice", 99)], (
            f"named UPDATE stored wrong value: {lilli_rows!r}"
        )
        bob_rows = _norm(lilli.execute("SELECT id, n FROM t WHERE id = 'bob'").fetchall())
        assert bob_rows == [("bob", 2)]
    finally:
        lilli.close()
        sq.close()


def test_named_delete_parity(tmp_path: Path) -> None:
    seed = [("alice", 1), ("bob", 2)]
    lilli, sq = _seed_both(tmp_path, _NAMED_DML_DDL, _NAMED_DML_INSERT_POS, seed)
    try:
        delete_sql = "DELETE FROM t WHERE id = :wid"
        lilli.execute(delete_sql, {"wid": "alice"})
        sq.execute(delete_sql, {"wid": "alice"})
        sq.commit()

        _assert_parity(lilli, sq, "SELECT id, n FROM t ORDER BY id")
        remaining = _norm(lilli.execute("SELECT id, n FROM t").fetchall())
        assert remaining == [("bob", 2)], (
            f"named DELETE left unexpected rows: {remaining!r}"
        )
    finally:
        lilli.close()
        sq.close()


def test_signed_int_codec_roundtrip() -> None:
    from iai_mcp.lillibrain.record import encode_record, decode_record

    boundary_values = [
        0, 1, -1, 2, -2,
        127, 128, -128, -129,
        255, 256, -256,
        32767, 32768, -32768, -32769,
        65535, 65536, -65536,
        2**31 - 1, 2**31, -(2**31), -(2**31) - 1,
        2**63 - 1, -(2**63),
        -3, -10,
    ]
    for v in boundary_values:
        encoded = encode_record([v])
        decoded, _ = decode_record(encoded, 0)
        assert decoded == [v], (
            f"round-trip failed for {v}: got {decoded[0]!r}"
        )


def test_negative_int_order_by_min_max_parity(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, n INTEGER)"
    insert = "INSERT INTO t (id, n) VALUES (?, ?)"
    rows = [
        ("a", 5),
        ("b", -3),
        ("c", 0),
        ("d", -10),
        ("e", 127),
        ("f", -128),
        ("g", 128),
    ]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(lilli, sq, "SELECT MIN(n) FROM t")
        _assert_parity(lilli, sq, "SELECT MAX(n) FROM t")
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY n ASC")
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY n DESC")
        min_row = lilli.execute("SELECT MIN(n) FROM t").fetchone()
        max_row = lilli.execute("SELECT MAX(n) FROM t").fetchone()
        assert min_row[0] == -128, f"MIN wrong: {min_row[0]!r}"
        assert max_row[0] == 128, f"MAX wrong: {max_row[0]!r}"
    finally:
        lilli.close()
        sq.close()


def test_positive_int_encoding_unaffected(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, n INTEGER)"
    insert = "INSERT INTO t (id, n) VALUES (?, ?)"
    rows = [
        ("a", 0), ("b", 1), ("c", 127), ("d", 128),
        ("e", 255), ("f", 256), ("g", 65535), ("h", 65536),
    ]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(lilli, sq, "SELECT id, n FROM t ORDER BY n ASC")
        _assert_parity(lilli, sq, "SELECT MIN(n) FROM t")
        _assert_parity(lilli, sq, "SELECT MAX(n) FROM t")
        for id_val, expected in [("a", 0), ("b", 1), ("c", 127), ("d", 128),
                                  ("e", 255), ("f", 256)]:
            row = lilli.execute(
                "SELECT n FROM t WHERE id = ?", (id_val,)
            ).fetchone()
            assert row[0] == expected, (
                f"positive value id={id_val!r} round-trips wrong: {row[0]!r} != {expected}"
            )
    finally:
        lilli.close()
        sq.close()


def test_non_grouped_multikey_order_by_parity(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, a INTEGER, b INTEGER)"
    insert = "INSERT INTO t (id, a, b) VALUES (?, ?, ?)"
    rows = [
        ("r1", 0, 9),
        ("r2", 0, 3),
        ("r3", 0, 7),
        ("r4", 0, 5),
    ]
    db1 = tmp_path / "db1"
    db1.mkdir()
    lilli, sq = _seed_both(db1, ddl, insert, rows)
    try:
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY a ASC, b DESC")
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY a ASC, b ASC")
    finally:
        lilli.close()
        sq.close()
    rows2 = [
        ("s1", 1, 5), ("s2", 2, 3), ("s3", 1, 2), ("s4", 2, 7),
    ]
    db2 = tmp_path / "db2"
    db2.mkdir()
    lilli2, sq2 = _seed_both(db2, ddl, insert, rows2)
    try:
        _assert_parity(lilli2, sq2, "SELECT id FROM t ORDER BY a ASC, b DESC")
        _assert_parity(lilli2, sq2, "SELECT id FROM t ORDER BY a DESC, b ASC")
    finally:
        lilli2.close()
        sq2.close()


def test_non_grouped_multikey_order_by_with_null(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, a INTEGER, b INTEGER)"
    insert = "INSERT INTO t (id, a, b) VALUES (?, ?, ?)"
    rows = [
        ("r1", None, 3),
        ("r2", 1, 5),
        ("r3", None, 1),
        ("r4", 1, 2),
    ]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY a ASC, b ASC")
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY a DESC, b DESC")
    finally:
        lilli.close()
        sq.close()


def test_rowid_non_vec_label_table_parity(tmp_path) -> None:
    ddl = "CREATE TABLE ev (k TEXT, v INTEGER)"
    insert = "INSERT INTO ev (k, v) VALUES (?, ?)"
    rows = [("a", 10), ("b", 20), ("c", 30)]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(lilli, sq, "SELECT rowid, k FROM ev ORDER BY rowid")
        _assert_parity(lilli, sq, "SELECT k FROM ev ORDER BY rowid DESC")
        first = lilli.execute("SELECT rowid FROM ev ORDER BY rowid").fetchone()
        assert first[0] == 1, f"rowid on plain table should be 1, got {first[0]!r}"
        last = lilli.execute(
            "SELECT rowid FROM ev ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        assert last[0] == 3, f"last rowid should be 3, got {last[0]!r}"
    finally:
        lilli.close()
        sq.close()


def test_rowid_vec_label_table_unaffected(tmp_path) -> None:
    rows = [("a", "2026-01-01"), ("b", "2026-01-02"), ("c", "2026-01-03")]
    lilli, sq = _seed_both(tmp_path, _RECORDS_DDL, _RECORDS_INSERT, rows)
    try:
        _assert_parity(lilli, sq, "SELECT rowid, id FROM records ORDER BY rowid")
        lilli.execute("DELETE FROM records WHERE id = ?", ("c",))
        sq.execute("DELETE FROM records WHERE id = ?", ("c",))
        lilli.execute(_RECORDS_INSERT, ("d", "2026-01-04"))
        sq.execute(_RECORDS_INSERT, ("d", "2026-01-04"))
        sq.commit()
        _assert_parity(lilli, sq, "SELECT rowid, id FROM records ORDER BY rowid")
        hwm = lilli.execute(
            "SELECT rowid FROM records ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        assert hwm[0] == 4, f"HWM after delete+insert must be 4, got {hwm[0]!r}"
    finally:
        lilli.close()
        sq.close()


def test_limit_offset_parity(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, v INTEGER)"
    insert = "INSERT INTO t (id, v) VALUES (?, ?)"
    rows = [("a", 1), ("b", 2), ("c", 3), ("d", 4), ("e", 5)]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY v ASC LIMIT 2 OFFSET 1")
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY v ASC LIMIT 3 OFFSET 2")
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY v ASC LIMIT 2 OFFSET 10")
        _assert_parity(lilli, sq, "SELECT id FROM t ORDER BY v ASC LIMIT 2 OFFSET 0")
    finally:
        lilli.close()
        sq.close()


def test_limit_offset_param_parity(tmp_path) -> None:
    ddl = "CREATE TABLE t (id TEXT, v INTEGER)"
    insert = "INSERT INTO t (id, v) VALUES (?, ?)"
    rows = [("a", 1), ("b", 2), ("c", 3), ("d", 4), ("e", 5)]
    lilli, sq = _seed_both(tmp_path, ddl, insert, rows)
    try:
        _assert_parity(
            lilli, sq, "SELECT id FROM t ORDER BY v ASC LIMIT ? OFFSET ?", (2, 1)
        )
        _assert_parity(
            lilli, sq, "SELECT id FROM t ORDER BY v ASC LIMIT ? OFFSET ?", (3, 0)
        )
    finally:
        lilli.close()
        sq.close()


def test_rename_tombstones_old_root_no_stale_alias(tmp_path) -> None:
    db_path = tmp_path / "rename_tombstone.db"

    pager, catalog, root_map = _open_lilli_db(db_path)
    conn = LilliBrainConnection(pager, catalog, root_map)
    conn.execute(_RECORDS_DDL)
    conn.execute(_RECORDS_INSERT, ("r1", "2026-01-01"))
    conn.execute(_RECORDS_INSERT, ("r2", "2026-01-02"))
    conn.execute("ALTER TABLE [records] RENAME TO [records_old]")
    conn.close()

    pager2, catalog2, root_map2 = _open_lilli_db(db_path)
    conn2 = LilliBrainConnection(pager2, catalog2, root_map2)
    try:
        out = _norm(
            conn2.execute(
                "SELECT id FROM records_old ORDER BY id"
            ).fetchall()
        )
        assert out == [("r1",), ("r2",)]

        assert "records" not in root_map2, (
            f"stale 'records' alias survived re-open: root_map={root_map2}"
        )
        with pytest.raises(CatalogError):
            conn2.execute("SELECT id FROM records").fetchall()

        conn2.execute(_RECORDS_DDL)
        conn2.execute(_RECORDS_INSERT, ("fresh", "2026-06-01"))
        fresh = _norm(
            conn2.execute("SELECT id FROM records ORDER BY id").fetchall()
        )
        assert fresh == [("fresh",)], (
            f"new 'records' table bricked after RENAME tombstone: {fresh!r}"
        )
    finally:
        conn2.close()


def test_rename_reopen_then_create_same_name(tmp_path) -> None:
    db_path = tmp_path / "reembed_swap.db"

    pager, catalog, root_map = _open_lilli_db(db_path)
    conn = LilliBrainConnection(pager, catalog, root_map)
    conn.execute(_RECORDS_DDL)
    conn.execute(_RECORDS_INSERT, ("old1", "2026-01-01"))
    conn.execute("ALTER TABLE [records] RENAME TO [records_old]")
    conn.close()

    pager2, catalog2, root_map2 = _open_lilli_db(db_path)
    conn2 = LilliBrainConnection(pager2, catalog2, root_map2)
    try:
        assert _norm(
            conn2.execute("SELECT id FROM records_old ORDER BY id").fetchall()
        ) == [("old1",)]

        conn2.execute(_RECORDS_DDL)
        conn2.execute(_RECORDS_INSERT, ("new1", "2026-06-02"))
        rows = _norm(
            conn2.execute("SELECT id FROM records ORDER BY id").fetchall()
        )
        assert rows == [("new1",)], f"INSERT into re-created records bricked: {rows!r}"
    finally:
        conn2.close()


def test_bracket_create_table_registers(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "bracket_create.db")
    conn = LilliBrainConnection(pager, catalog, root_map)
    try:
        conn.execute("CREATE TABLE [staging] (id TEXT, v INTEGER)")
        conn.execute("INSERT INTO staging (id, v) VALUES (?, ?)", ("a", 1))
        rows = _norm(conn.execute("SELECT id, v FROM [staging] ORDER BY id").fetchall())
        assert rows == [("a", 1)], f"bracket-CREATE table not queryable: {rows!r}"
    finally:
        conn.close()


def test_bracket_create_if_not_exists(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "bracket_ine.db")
    conn = LilliBrainConnection(pager, catalog, root_map)
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS [staging] (id TEXT)")
        conn.execute("INSERT INTO staging (id) VALUES (?)", ("x",))
        rows = _norm(conn.execute("SELECT id FROM [staging]").fetchall())
        assert rows == [("x",)]
    finally:
        conn.close()


def test_named_param_tuple_raises_programming_error(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "lr01.db")
    conn = LilliBrainConnection(pager, catalog, root_map)
    try:
        conn.execute("CREATE TABLE t (id TEXT, v INTEGER)")
        with pytest.raises(errors.ProgrammingError):
            conn.execute("SELECT id FROM t WHERE id = :x", ("a",)).fetchall()
    finally:
        conn.close()


def test_missing_named_param_raises_programming_error(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "lr01b.db")
    conn = LilliBrainConnection(pager, catalog, root_map)
    try:
        conn.execute("CREATE TABLE t (id TEXT, v INTEGER)")
        with pytest.raises(errors.ProgrammingError):
            conn.execute("SELECT id FROM t WHERE id = :x", {}).fetchall()
    finally:
        conn.close()


def test_mixed_named_positional_raises_programming_error(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "lr01c.db")
    conn = LilliBrainConnection(pager, catalog, root_map)
    try:
        conn.execute("CREATE TABLE t (id TEXT, v INTEGER)")
        with pytest.raises(errors.ProgrammingError):
            conn.execute(
                "SELECT id FROM t WHERE id = :x AND v = ?", {"x": "a"}
            ).fetchall()
    finally:
        conn.close()


def test_insert_too_few_params_raises_programming_error(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "mr01a.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    sq = sqlite3.connect(":memory:")
    ddl = "CREATE TABLE t (id TEXT, n INTEGER)"
    try:
        lilli.execute(ddl)
        sq.execute(ddl)
        with pytest.raises(sqlite3.ProgrammingError):
            sq.execute("INSERT INTO t (id, n) VALUES (?, ?)", ("bad",))
        with pytest.raises(errors.ProgrammingError):
            lilli.execute("INSERT INTO t (id, n) VALUES (?, ?)", ("bad",))
    finally:
        lilli.close()
        sq.close()


def test_insert_too_many_params_raises_programming_error(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "mr01b.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    sq = sqlite3.connect(":memory:")
    ddl = "CREATE TABLE t (id TEXT, n INTEGER)"
    try:
        lilli.execute(ddl)
        sq.execute(ddl)
        with pytest.raises(sqlite3.ProgrammingError):
            sq.execute("INSERT INTO t (id, n) VALUES (?, ?)", ("a", 1, 999))
        with pytest.raises(errors.ProgrammingError):
            lilli.execute("INSERT INTO t (id, n) VALUES (?, ?)", ("a", 1, 999))
    finally:
        lilli.close()
        sq.close()


def test_insert_correct_arity_succeeds(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "mr01c.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    sq = sqlite3.connect(":memory:")
    ddl = "CREATE TABLE t (id TEXT, n INTEGER)"
    try:
        lilli.execute(ddl)
        sq.execute(ddl)
        lilli.execute("INSERT INTO t (id, n) VALUES (?, ?)", ("ok", 42))
        sq.execute("INSERT INTO t (id, n) VALUES (?, ?)", ("ok", 42))
        lilli_rows = [tuple(r) for r in lilli.execute("SELECT id, n FROM t").fetchall()]
        sq_rows = [tuple(r) for r in sq.execute("SELECT id, n FROM t").fetchall()]
        assert lilli_rows == sq_rows == [("ok", 42)]
    finally:
        lilli.close()
        sq.close()


def test_insert_executemany_too_few_raises_programming_error(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "mr01d.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    sq = sqlite3.connect(":memory:")
    ddl = "CREATE TABLE t (id TEXT, n INTEGER)"
    try:
        lilli.execute(ddl)
        sq.execute(ddl)
        with pytest.raises(sqlite3.ProgrammingError):
            sq.executemany(
                "INSERT INTO t (id, n) VALUES (?, ?)", [("a", 1), ("bad",)]
            )
        with pytest.raises(errors.ProgrammingError):
            lilli.executemany(
                "INSERT INTO t (id, n) VALUES (?, ?)", [("a", 1), ("bad",)]
            )
    finally:
        lilli.close()
        sq.close()


_TEMPORAL_DDL = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL UNIQUE, "
    "created_at TEXT, "
    "tombstoned_at TEXT, "
    "embedding_pending INTEGER)"
)
_TEMPORAL_INSERT = (
    "INSERT INTO records (id, created_at, tombstoned_at, embedding_pending)"
    " VALUES (?, ?, ?, ?)"
)
_TEMPORAL_ROWS = [
    ("t_form", "2026-06-24T10:00:00.123456+00:00", None, 0),
    ("space_form", "2026-06-24 14:00:00.654321+00:00", None, 0),
    ("date_only", "2026-06-23", None, 0),
    ("tombstoned_late", "2026-06-24 09:00:00+00:00", "2026-06-24 20:00:00+00:00", 0),
    ("pending_row", "2026-06-24 11:00:00+00:00", None, 1),
]


def test_datetime_bind_inside_call_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, _TEMPORAL_ROWS)
    try:
        boundary = "2026-06-24 12:00:00+00:00"
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE datetime(created_at) <= datetime(?)"
            " ORDER BY datetime(created_at) DESC LIMIT ?",
            (boundary, 10),
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE datetime(created_at) <= datetime(?)"
            " ORDER BY datetime(created_at) DESC LIMIT ?",
            (boundary, 2),
        )
    finally:
        lilli.close()
        sq.close()


def test_as_of_no_vec_sql_shape_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, _TEMPORAL_ROWS)
    try:
        as_of = "2026-06-24 12:00:00+00:00"
        sql = (
            "SELECT id FROM records"
            " WHERE (tombstoned_at IS NULL OR datetime(tombstoned_at) > datetime(?))"
            "   AND COALESCE(embedding_pending, 0) = 0"
            "   AND datetime(created_at) <= datetime(?)"
            " ORDER BY datetime(created_at) DESC"
            " LIMIT ?"
        )
        _assert_parity(lilli, sq, sql, (as_of, as_of, 50))
        early = "2026-06-24 09:30:00+00:00"
        _assert_parity(lilli, sq, sql, (early, early, 50))
    finally:
        lilli.close()
        sq.close()


def test_datetime_where_mixed_corpus_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, _TEMPORAL_ROWS)
    try:
        for boundary in (
            "2026-06-24 12:00:00+00:00",
            "2026-06-23 00:00:00+00:00",
            "2026-06-24 14:00:00+00:00",
        ):
            for op in ("<=", "<", ">", ">="):
                _assert_parity(
                    lilli, sq,
                    f"SELECT id FROM records WHERE datetime(created_at) {op} datetime(?)",
                    (boundary,),
                )
    finally:
        lilli.close()
        sq.close()


def test_datetime_value_parity_each_input_shape(tmp_path) -> None:
    shape_rows = [
        ("row_t", "2026-06-24T10:00:00.123456+00:00", "2026-06-24 10:00:00"),
        ("row_space", "2026-06-24 14:00:00.654321+00:00", "2026-06-24 14:00:00"),
        ("row_date", "2026-06-23", "2026-06-23 00:00:00"),
    ]
    seed = [(rid, raw, None, 0) for rid, raw, _ in shape_rows]
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, seed)
    try:
        for rid, _raw, normalised in shape_rows:
            _assert_parity(
                lilli, sq,
                "SELECT id FROM records WHERE datetime(created_at) = datetime(?)",
                (normalised,),
            )
            got = lilli.execute(
                "SELECT id FROM records WHERE datetime(created_at) = datetime(?)",
                (normalised,),
            ).fetchall()
            assert [r[0] for r in got] == [rid]
    finally:
        lilli.close()
        sq.close()


def test_datetime_null_propagation_parity(tmp_path) -> None:
    rows = [
        ("has_ts", "2026-06-24 10:00:00+00:00", None, 0),
        ("null_ts", None, None, 0),
    ]
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, rows)
    try:
        boundary = "2026-06-24 12:00:00+00:00"
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE datetime(created_at) <= datetime(?)",
            (boundary,),
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE created_at IS NULL"
            " OR datetime(created_at) <= datetime(?)",
            (boundary,),
        )
    finally:
        lilli.close()
        sq.close()


def test_datetime_order_by_mixed_corpus_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, _TEMPORAL_ROWS)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records ORDER BY datetime(created_at) DESC",
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records ORDER BY datetime(created_at) ASC",
        )
    finally:
        lilli.close()
        sq.close()


def test_direct_temporal_sql_shape_parity(tmp_path) -> None:
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, _TEMPORAL_ROWS)
    try:
        as_of = "2026-06-24 12:00:00+00:00"
        sql = (
            "SELECT id FROM records"
            " WHERE (tombstoned_at IS NULL OR datetime(tombstoned_at) > datetime(?))"
            "   AND datetime(created_at) <= datetime(?)"
            " ORDER BY datetime(created_at) DESC"
            " LIMIT ?"
        )
        _assert_parity(lilli, sq, sql, (as_of, as_of, 10))
    finally:
        lilli.close()
        sq.close()


_UNPARSEABLE_TS = [
    "garbage",
    "",
    "2026-13-99",
    "2026-06-24T25:00:00",
]


def test_datetime_unparseable_arg_is_null_parity(tmp_path) -> None:
    boundary = "2026-06-24 12:00:00+00:00"
    bad_ids = [f"bad_{i}" for i, _ in enumerate(_UNPARSEABLE_TS)]
    rows = [
        (rid, bad, None, 0) for rid, bad in zip(bad_ids, _UNPARSEABLE_TS)
    ]
    rows.append(("good_row", "2026-06-24 10:00:00+00:00", None, 0))
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, rows)
    try:
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE datetime(created_at) IS NULL"
            " ORDER BY id ASC",
        )
        got_null = lilli.execute(
            "SELECT id FROM records WHERE datetime(created_at) IS NULL"
            " ORDER BY id ASC"
        ).fetchall()
        assert [r[0] for r in got_null] == sorted(bad_ids), (
            "engine did not NULL every unparseable row"
        )
        _assert_parity(
            lilli, sq,
            "SELECT id FROM records WHERE datetime(created_at) <= datetime(?)",
            (boundary,),
        )
        got_le = lilli.execute(
            "SELECT id FROM records WHERE datetime(created_at) <= datetime(?)",
            (boundary,),
        ).fetchall()
        assert [r[0] for r in got_le] == ["good_row"], (
            "an unparseable row leaked through the <= boundary"
        )
    finally:
        lilli.close()
        sq.close()


def test_datetime_unparseable_arg_literal_is_null_parity(tmp_path) -> None:
    rows = [("a", "2026-06-24 10:00:00+00:00", None, 0)]
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, rows)
    try:
        for bad in _UNPARSEABLE_TS:
            literal = bad.replace("'", "''")
            _assert_parity(
                lilli, sq,
                "SELECT id FROM records WHERE"
                f" datetime(created_at) <= datetime('{literal}')",
            )
            got = lilli.execute(
                "SELECT id FROM records WHERE"
                f" datetime(created_at) <= datetime('{literal}')"
            ).fetchall()
            assert got == [], f"literal {bad!r}: boundary did not degrade to NULL"
    finally:
        lilli.close()
        sq.close()


def test_no_vec_recall_shape_degrades_on_corrupt_created_at(tmp_path) -> None:
    rows = [
        ("good_early", "2026-06-24 09:00:00+00:00", None, 0),
        ("corrupt", "garbage", None, 0),
        ("good_late", "2026-06-24 11:00:00+00:00", None, 0),
        ("empty_ts", "", None, 0),
    ]
    lilli, sq = _seed_both(tmp_path, _TEMPORAL_DDL, _TEMPORAL_INSERT, rows)
    try:
        as_of = "2026-06-24 12:00:00+00:00"
        sql = (
            "SELECT id FROM records"
            " WHERE (tombstoned_at IS NULL OR datetime(tombstoned_at) > datetime(?))"
            "   AND COALESCE(embedding_pending, 0) = 0"
            "   AND datetime(created_at) <= datetime(?)"
            " ORDER BY datetime(created_at) DESC"
            " LIMIT ?"
        )
        _assert_parity(lilli, sq, sql, (as_of, as_of, 50))
        got = lilli.execute(sql, (as_of, as_of, 50)).fetchall()
        assert [r[0] for r in got] == ["good_late", "good_early"], (
            "no-vec recall did not degrade the corrupt rows like sqlite3"
        )
    finally:
        lilli.close()
        sq.close()


def test_datetime_value_stored_space_form(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "dtshape.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    try:
        lilli.execute("CREATE TABLE t (id TEXT, ts TEXT)")
        dt = datetime(2026, 6, 24, 19, 40, 5, 651369, tzinfo=timezone.utc)
        lilli.execute("INSERT INTO t (id, ts) VALUES (?, ?)", ("a", dt))
        stored = lilli.execute("SELECT ts FROM t").fetchone()[0]
        expected = dt.isoformat(sep=" ")
        assert stored[10] == " ", f"separator at index 10 must be a space, got {stored[10]!r}"
        assert stored == expected, f"stored {stored!r} != isoformat(sep=' ') {expected!r}"
        assert len(stored) == len(expected)
    finally:
        lilli.close()


def test_date_value_stored_without_separator(tmp_path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "dateshape.db")
    lilli = LilliBrainConnection(pager, catalog, root_map)
    try:
        lilli.execute("CREATE TABLE t (id TEXT, d TEXT)")
        d = date(2026, 6, 23)
        lilli.execute("INSERT INTO t (id, d) VALUES (?, ?)", ("a", d))
        stored = lilli.execute("SELECT d FROM t").fetchone()[0]
        assert stored == "2026-06-23"
        assert len(stored) == len(d.isoformat())
    finally:
        lilli.close()

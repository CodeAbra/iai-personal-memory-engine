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

_DDL_EVENTS = (
    "CREATE TABLE events ("
    "id TEXT PRIMARY KEY, "
    "kind TEXT NOT NULL, "
    "severity TEXT, "
    "domain TEXT, "
    "ts TEXT NOT NULL, "
    "data_json TEXT, "
    "session_id TEXT, "
    "source_ids_json TEXT"
    ")"
)

_INDEXES = [
    "CREATE INDEX idx_events_kind    ON events(kind)",
    "CREATE INDEX idx_events_ts      ON events(ts)",
    "CREATE INDEX idx_events_session ON events(session_id)",
]

_INSERT = (
    "INSERT INTO events (id, kind, severity, domain, ts, data_json, session_id, source_ids_json)"
    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)

_SELECT_COLS = (
    "SELECT id, kind, severity, domain, ts, data_json, session_id, source_ids_json"
    " FROM events"
)

_KINDS = ["telemetry", "health", "recall", "curiosity"]
_SEVERITIES = ["info", "warn", "error"]


def _ts(year: int = 2026, month: int = 1, day: int = 1,
        hour: int = 0, minute: int = 0, second: int = 0,
        microsecond: int = 0) -> str:
    return (
        f"{year:04d}-{month:02d}-{day:02d} "
        f"{hour:02d}:{minute:02d}:{second:02d}.{microsecond:06d}"
    )


def _make_rows(n: int = 2000) -> list[tuple]:
    rows: list[tuple] = []
    for i in range(n):
        sec = i % 60
        minute = (i // 60) % 60
        hour = (i // 3600) % 24
        ts = _ts(hour=hour, minute=minute, second=sec)
        kind = _KINDS[i % len(_KINDS)]
        sev = _SEVERITIES[i % len(_SEVERITIES)]
        sess = f"sess-{i % 20}"
        rows.append((
            f"ev-{i:05d}",
            kind,
            sev,
            None,
            ts,
            None,
            sess,
            None,
        ))
    return rows


def _engine_conn(tmp_path: Path):
    from iai_mcp_native import engine

    _DB_SEQ["n"] += 1
    conn = engine.Connection.open(str(tmp_path / f"ordered_{_DB_SEQ['n']}.db"), 384)
    assert isinstance(conn, engine.Connection), (
        "connection under test is not the Rust engine.Connection — "
        "refusing to run a false-green proof against a different engine"
    )
    return conn


def _seed_engine(conn, rows: list[tuple]) -> None:
    conn.execute(_DDL_EVENTS)
    for idx_sql in _INDEXES:
        conn.execute(idx_sql)
    conn.execute("BEGIN")
    for row in rows:
        conn.execute(_INSERT, list(row))
    conn.execute("COMMIT")


def _seed_sqlite3(rows: list[tuple]) -> sqlite3.Connection:
    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(_DDL_EVENTS)
    for idx_sql in _INDEXES:
        sq.execute(idx_sql)
    sq.executemany(_INSERT, rows)
    sq.commit()
    return sq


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


def test_events_bare_topk_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(2000)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    sql = _SELECT_COLS + " ORDER BY ts DESC LIMIT ?"

    _assert_parity(eng, sq, sql, (10,))
    _assert_parity(eng, sq, sql, (50,))
    _assert_parity(eng, sq, sql, (1,))
    _assert_parity(eng, sq, sql, (200,))


def test_events_kind_filtered_topk_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(2000)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    sql = _SELECT_COLS + " WHERE kind = ? ORDER BY ts DESC LIMIT ?"

    for kind in _KINDS:
        _assert_parity(eng, sq, sql, (kind, 10))
        _assert_parity(eng, sq, sql, (kind, 50))
    _assert_parity(eng, sq, sql, ("ABSENT", 10))


def test_events_ts_bounded_topk_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(2000)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    sql = _SELECT_COLS + " WHERE kind = ? AND ts >= ? ORDER BY ts DESC LIMIT ?"

    boundary = _ts(minute=16)
    for kind in _KINDS:
        _assert_parity(eng, sq, sql, (kind, boundary, 20))

    future = _ts(year=2099)
    _assert_parity(eng, sq, sql, ("telemetry", future, 10))

    past = _ts(year=2000)
    _assert_parity(eng, sq, sql, ("health", past, 30))


def test_events_severity_filtered_topk_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(2000)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    sql = _SELECT_COLS + " WHERE kind = ? AND severity = ? ORDER BY ts DESC LIMIT ?"

    for kind in _KINDS:
        for sev in _SEVERITIES:
            _assert_parity(eng, sq, sql, (kind, sev, 10))
    _assert_parity(eng, sq, sql, ("telemetry", "ABSENT", 10))


def test_events_severity_ts_bounded_topk_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(2000)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    sql = (
        _SELECT_COLS
        + " WHERE kind = ? AND severity = ? AND ts >= ? ORDER BY ts DESC LIMIT ?"
    )

    boundary = _ts(minute=8)
    for kind in _KINDS[:2]:
        for sev in _SEVERITIES[:2]:
            _assert_parity(eng, sq, sql, (kind, sev, boundary, 15))

    future = _ts(year=2099)
    _assert_parity(eng, sq, sql, ("recall", "info", future, 10))


def test_events_tie_order_limit_inside_bucket_vs_sqlite3(tmp_path: Path) -> None:
    same_ts = _ts(second=42)
    n = 50
    rows = [
        (
            f"ev-{i:03d}",
            _KINDS[i % len(_KINDS)],
            _SEVERITIES[i % len(_SEVERITIES)],
            None,
            same_ts,
            None,
            f"sess-{i}",
            None,
        )
        for i in range(n)
    ]

    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    sql_tied = _SELECT_COLS + " ORDER BY ts DESC, id ASC LIMIT ?"
    sql_all = _SELECT_COLS + " ORDER BY ts DESC, id ASC"

    for k in (1, 5, 10, 25, n - 1):
        _assert_parity(eng, sq, sql_tied, (k,))

    _assert_parity(eng, sq, sql_all, ())


def test_events_order_by_ts_limit_no_full_scan_warm(tmp_path: Path) -> None:
    rows = _make_rows(2000)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    conn.execute("SELECT * FROM events ORDER BY ts DESC LIMIT ?", [10]).fetchall()
    conn.reset_full_scan_count()

    conn.execute("SELECT * FROM events ORDER BY ts DESC LIMIT ?", [10]).fetchall()

    assert conn.full_scan_count() == 0, (
        f"expected full_scan_count==0 on the second ORDER BY ts DESC LIMIT query "
        f"(warm ordered index should avoid the full-table scan); "
        f"got {conn.full_scan_count()} — "
        "the ordered index for events.ts did not serve it"
    )


def test_events_kind_ordered_no_full_scan_warm(tmp_path: Path) -> None:
    rows = _make_rows(2000)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    conn.execute(
        "SELECT * FROM events WHERE kind = ? ORDER BY ts DESC LIMIT ?",
        ["telemetry", 10],
    ).fetchall()
    conn.reset_full_scan_count()

    conn.execute(
        "SELECT * FROM events WHERE kind = ? ORDER BY ts DESC LIMIT ?",
        ["telemetry", 10],
    ).fetchall()

    assert conn.full_scan_count() == 0, (
        f"expected full_scan_count==0 for warm WHERE kind=? ORDER BY ts DESC LIMIT; "
        f"got {conn.full_scan_count()} — "
        "the kind+ts path did not serve it"
    )


def test_events_severity_ordered_no_full_scan_warm(tmp_path: Path) -> None:
    rows = _make_rows(2000)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    conn.execute(
        "SELECT * FROM events WHERE kind = ? AND severity = ? ORDER BY ts DESC LIMIT ?",
        ["telemetry", "info", 10],
    ).fetchall()
    conn.reset_full_scan_count()

    conn.execute(
        "SELECT * FROM events WHERE kind = ? AND severity = ? ORDER BY ts DESC LIMIT ?",
        ["telemetry", "info", 10],
    ).fetchall()

    assert conn.full_scan_count() == 0, (
        f"expected full_scan_count==0 for warm WHERE kind=? AND severity=? ORDER BY ts DESC LIMIT; "
        f"got {conn.full_scan_count()}"
    )


def test_events_ordered_index_insert_maintained(tmp_path: Path) -> None:
    rows = _make_rows(100)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    sql = "SELECT * FROM events ORDER BY ts DESC LIMIT ?"

    conn.execute(sql, [5]).fetchall()
    conn.reset_full_scan_count()
    initial_top = conn.execute(sql, [5]).fetchall()
    assert conn.full_scan_count() == 0, "warm index must pay 0 scans"

    new_ts = _ts(year=2099)
    conn.execute(
        _INSERT,
        ["ev-NEW", "telemetry", "info", None, new_ts, None, "sess-new", None],
    )

    conn.reset_full_scan_count()
    after_rows = conn.execute(sql, [5]).fetchall()
    assert conn.full_scan_count() == 0, (
        f"insert-maintained index must still pay 0 scans; got {conn.full_scan_count()}"
    )
    first_ts = dict(after_rows[0])["ts"]
    assert first_ts == new_ts, (
        f"expected newly-inserted row with ts={new_ts!r} at position 0; got {first_ts!r}"
    )
    prev_first_ts = dict(initial_top[0])["ts"]
    result_tss = [dict(r)["ts"] for r in after_rows]
    assert prev_first_ts in result_tss, (
        f"previously-first row ts={prev_first_ts!r} missing after insert; got {result_tss}"
    )


def test_events_ordered_index_delete_maintained(tmp_path: Path) -> None:
    rows = _make_rows(100)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    sql = "SELECT * FROM events ORDER BY ts DESC LIMIT ?"

    conn.execute(sql, [5]).fetchall()
    initial_top = conn.execute(sql, [5]).fetchall()
    top_id = dict(initial_top[0])["id"]
    top_ts = dict(initial_top[0])["ts"]

    conn.execute("DELETE FROM events WHERE id = ?", [top_id])

    conn.reset_full_scan_count()
    after_rows = conn.execute(sql, [5]).fetchall()
    assert conn.full_scan_count() == 0, (
        f"delete-maintained index must still pay 0 scans; got {conn.full_scan_count()}"
    )
    result_tss = [dict(r)["ts"] for r in after_rows]
    assert top_ts not in result_tss, (
        f"deleted row with ts={top_ts!r} must not appear in top-K after delete"
    )


def test_events_ordered_index_warm_across_commit(tmp_path: Path) -> None:
    rows = _make_rows(50)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    sql = "SELECT * FROM events ORDER BY ts DESC LIMIT ?"

    conn.execute(sql, [5]).fetchall()
    conn.reset_full_scan_count()
    conn.execute(sql, [5]).fetchall()
    assert conn.full_scan_count() == 0, "pre-commit: warm index must pay 0 scans"

    new_ts = _ts(year=2088)
    conn.execute("BEGIN")
    conn.execute(
        _INSERT,
        ["ev-COMMIT", "health", "info", None, new_ts, None, "sess-commit", None],
    )
    conn.execute("COMMIT")

    conn.reset_full_scan_count()
    result = conn.execute(sql, [5]).fetchall()
    assert conn.full_scan_count() == 0, (
        f"post-commit: warm index cleared by untainted commit; got full_scan_count={conn.full_scan_count()}"
    )
    result_tss = [dict(r)["ts"] for r in result]
    assert new_ts in result_tss, (
        f"committed row ts={new_ts!r} must appear in post-commit top-K; got {result_tss}"
    )


def test_events_ordered_index_rollback_clears(tmp_path: Path) -> None:
    rows = _make_rows(50)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    sql = "SELECT * FROM events ORDER BY ts DESC LIMIT ?"

    conn.execute(sql, [5]).fetchall()
    before_top = [dict(r)["ts"] for r in conn.execute(sql, [5]).fetchall()]

    future_ts = _ts(year=2077)
    conn.execute("BEGIN")
    conn.execute(
        _INSERT,
        ["ev-ROLLBACK", "telemetry", "error", None, future_ts, None, "sess-rb", None],
    )
    conn.execute("ROLLBACK")

    after_top = [dict(r)["ts"] for r in conn.execute(sql, [5]).fetchall()]
    assert future_ts not in after_top, (
        f"rolled-back row ts={future_ts!r} must not appear in top-K after rollback; "
        f"got {after_top}"
    )
    assert after_top == before_top, (
        f"top-K must be identical to pre-rollback state after rollback:\n"
        f"  before={before_top}\n  after ={after_top}"
    )


def test_no_order_by_read_does_not_shadow_ts_index(tmp_path: Path) -> None:
    rows = _make_rows(200)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    sql = "SELECT * FROM events ORDER BY ts DESC LIMIT ?"

    conn.execute("SELECT * FROM events").fetchall()
    conn.execute("SELECT COUNT(*) FROM events").fetchall()

    conn.execute(sql, [10]).fetchall()
    conn.reset_full_scan_count()
    conn.execute(sql, [10]).fetchall()

    assert conn.full_scan_count() == 0, (
        f"warm ORDER BY ts DESC must pay 0 scans even after a prior no-ORDER-BY "
        f"events read; got {conn.full_scan_count()} (kind index shadowed ts)"
    )


def test_events_residual_nonindexed_predicate_vs_sqlite3(tmp_path: Path) -> None:
    rows: list[tuple] = []
    for i in range(30):
        ts = _ts(minute=i)
        sev = "rare" if i < 5 else "common"
        rows.append((f"ev-{i:02d}", "telemetry", sev, None, ts, None, "sess", None))

    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    sql = _SELECT_COLS + " WHERE severity = ? ORDER BY ts DESC LIMIT ?"
    _assert_parity(eng, sq, sql, ("rare", 5))
    _assert_parity(eng, sq, sql, ("common", 5))
    _assert_parity(eng, sq, sql, ("ABSENT", 5))

    sql_id = "SELECT id FROM events WHERE severity = ? ORDER BY ts DESC LIMIT ?"
    _assert_parity(eng, sq, sql_id, ("rare", 5))


def test_events_order_by_ts_offset_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(40)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    sql = "SELECT id FROM events ORDER BY ts DESC LIMIT ? OFFSET ?"
    _assert_parity(eng, sq, sql, (5, 10))
    _assert_parity(eng, sq, sql, (5, 0))
    _assert_parity(eng, sq, sql, (10, 25))
    _assert_parity(eng, sq, sql, (5, 100))


def test_events_do_update_refile_tie_order_vs_sqlite3(tmp_path: Path) -> None:
    same_ts = _ts(second=42)
    n = 30
    rows = [
        (f"ev-{i:03d}", "telemetry", "info", None, same_ts, None, f"sess-{i}", None)
        for i in range(n)
    ]

    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)

    sql = _SELECT_COLS + " ORDER BY ts DESC, id ASC LIMIT ?"
    eng.execute(sql, [10]).fetchall()

    eng.execute(
        _INSERT
        + " ON CONFLICT(id) DO UPDATE SET kind = excluded.kind",
        ["ev-015", "health", "info", None, same_ts, None, "sess-15", None],
    )

    sq = _seed_sqlite3(rows)
    sq.execute(
        _INSERT + " ON CONFLICT(id) DO UPDATE SET kind = excluded.kind",
        ("ev-015", "health", "info", None, same_ts, None, "sess-15", None),
    )
    sq.commit()

    for k in (1, 5, 15, n - 1, n):
        _assert_parity(eng, sq, sql, (k,))


def test_nullable_ordered_column_vs_sqlite3(tmp_path: Path) -> None:
    ddl = (
        "CREATE TABLE notes ("
        "id TEXT PRIMARY KEY, label TEXT, body TEXT)"
    )
    idx = "CREATE INDEX idx_notes_label ON notes(label)"
    insert = "INSERT INTO notes (id, label, body) VALUES (?, ?, ?)"

    rows = []
    for i in range(20):
        label = f"lbl-{i:02d}" if i % 2 == 0 else None
        rows.append((f"n-{i:02d}", label, f"body-{i}"))

    from iai_mcp_native import engine

    _DB_SEQ["n"] += 1
    eng = engine.Connection.open(str(tmp_path / f"notes_{_DB_SEQ['n']}.db"), 384)
    eng.execute(ddl)
    eng.execute(idx)
    eng.execute("BEGIN")
    for row in rows:
        eng.execute(insert, list(row))
    eng.execute("COMMIT")

    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(ddl)
    sq.execute(idx)
    sq.executemany(insert, rows)
    sq.commit()

    sql_tied = "SELECT id, label FROM notes ORDER BY label DESC, id ASC LIMIT ?"
    for k in (5, 15, 20):
        eng_rows = _norm(eng.execute(sql_tied, [k]).fetchall())
        sq_rows = _norm(sq.execute(sql_tied, (k,)).fetchall())
        assert eng_rows == sq_rows, (
            f"nullable ordered-column parity mismatch for LIMIT {k}:\n"
            f"  engine={eng_rows!r}\n  sqlite={sq_rows!r}"
        )

    sql_single = "SELECT id FROM notes ORDER BY label DESC LIMIT 20"
    eng_ids = {r[0] for r in eng.execute(sql_single, []).fetchall()}
    sq_ids = {r[0] for r in sq.execute(sql_single).fetchall()}
    assert eng_ids == sq_ids, (
        f"single-key nullable ORDER BY dropped rows (fast path not declined):\n"
        f"  engine={sorted(eng_ids)!r}\n  sqlite={sorted(sq_ids)!r}"
    )
    null_ids = {f"n-{i:02d}" for i in range(20) if i % 2 != 0}
    assert null_ids <= eng_ids, (
        f"NULL-label rows dropped from the result: missing {null_ids - eng_ids!r}"
    )

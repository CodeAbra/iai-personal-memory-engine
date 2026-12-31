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
    "community_id TEXT, "
    "embedding_pending INTEGER"
    ")"
)

_INDEXES = [
    "CREATE INDEX idx_records_tier      ON records(tier)",
    "CREATE INDEX idx_records_community ON records(community_id)",
]

_INSERT = (
    "INSERT INTO records (id, tier, community_id, embedding_pending)"
    " VALUES (?, ?, ?, ?)"
)

_TIERS = ["episodic", "semantic", "procedural"]
_COMMUNITIES = [f"comm-{i}" for i in range(8)]


def _make_rows(n: int = 300) -> list[tuple]:
    return [
        (
            f"rec-{i:04d}",
            _TIERS[i % len(_TIERS)],
            _COMMUNITIES[i % len(_COMMUNITIES)],
            i % 2,
        )
        for i in range(n)
    ]


def _engine_conn(tmp_path: Path):
    from iai_mcp_native import engine

    _DB_SEQ["n"] += 1
    conn = engine.Connection.open(str(tmp_path / f"secidx_{_DB_SEQ['n']}.db"), 384)
    assert isinstance(conn, engine.Connection), (
        "connection under test is not the Rust engine.Connection — "
        "refusing to run a false-green proof against a different engine"
    )
    return conn


def _seed_engine(conn, rows: list[tuple]) -> None:
    conn.execute(_DDL_RECORDS)
    for idx_sql in _INDEXES:
        conn.execute(idx_sql)
    conn.execute("BEGIN")
    for row in rows:
        conn.execute(_INSERT, list(row))
    conn.execute("COMMIT")


def _seed_sqlite3(rows: list[tuple]) -> sqlite3.Connection:
    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(_DDL_RECORDS)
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


def test_tier_eq_scan_equality_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(300)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        ("episodic",),
    )
    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        ("semantic",),
    )
    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        ("procedural",),
    )
    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        ("ABSENT",),
    )


def test_community_id_in_scan_equality_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(300)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE community_id IN (?, ?) ORDER BY vec_label",
        ("comm-0", "comm-1"),
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE community_id IN (?, ?, ?) ORDER BY vec_label",
        ("comm-3", "ABSENT", "comm-7"),
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE community_id IN (?) ORDER BY vec_label",
        ("comm-4",),
    )


def test_tier_and_community_compound_vs_sqlite3(tmp_path: Path) -> None:
    rows = _make_rows(300)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE tier = ? AND community_id IN (?, ?) ORDER BY vec_label",
        ("episodic", "comm-0", "comm-4"),
    )
    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE tier = ? AND community_id IN (?, ?, ?) ORDER BY vec_label",
        ("semantic", "comm-1", "comm-5", "ABSENT"),
    )


def test_tier_eq_no_full_scan_warm(tmp_path: Path) -> None:
    rows = _make_rows(300)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    conn.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        ["episodic"],
    ).fetchall()
    conn.reset_full_scan_count()

    conn.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        ["episodic"],
    ).fetchall()

    assert conn.full_scan_count() == 0, (
        f"expected full_scan_count==0 on the second tier = ? query (warm secondary index); "
        f"got {conn.full_scan_count()} — "
        "tier is not served by the catalog-driven index set"
    )


def test_community_id_in_no_full_scan_warm(tmp_path: Path) -> None:
    rows = _make_rows(300)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    conn.execute(
        "SELECT * FROM records WHERE community_id IN (?, ?) ORDER BY vec_label",
        ["comm-0", "comm-1"],
    ).fetchall()
    conn.reset_full_scan_count()

    conn.execute(
        "SELECT * FROM records WHERE community_id IN (?, ?) ORDER BY vec_label",
        ["comm-0", "comm-1"],
    ).fetchall()

    assert conn.full_scan_count() == 0, (
        f"expected full_scan_count==0 on the second community_id IN query (warm secondary index); "
        f"got {conn.full_scan_count()} — "
        "community_id is not served by the catalog-driven index set"
    )


def test_insert_maintenance_indexed_column(tmp_path: Path) -> None:
    rows = _make_rows(30)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    eng.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label", ["episodic"]
    ).fetchall()
    eng.reset_full_scan_count()

    new_row = ["rec-fresh", "FRESH_TIER", "comm-0", 0]
    eng.execute(_INSERT, new_row)
    sq.execute(_INSERT, new_row)
    sq.commit()

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        ("FRESH_TIER",),
    )
    assert eng.full_scan_count() == 0, (
        f"insert maintenance triggered an unexpected full scan; "
        f"full_scan_count={eng.full_scan_count()}"
    )


def test_update_maintenance_community_id(tmp_path: Path) -> None:
    rows = _make_rows(30)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    first_id = rows[0][0]
    old_community = rows[0][2]
    new_community = "comm-UPDATED"

    eng.execute(
        "SELECT * FROM records WHERE community_id IN (?, ?) ORDER BY vec_label",
        [old_community, new_community],
    ).fetchall()
    eng.reset_full_scan_count()

    update_sql = "UPDATE records SET community_id = ? WHERE id = ?"
    eng.execute(update_sql, [new_community, first_id])
    sq.execute(update_sql, (new_community, first_id))
    sq.commit()

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE community_id IN (?) ORDER BY vec_label",
        (new_community,),
    )
    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE community_id IN (?) ORDER BY vec_label",
        (old_community,),
    )
    eng.reset_full_scan_count()
    eng.execute(
        "SELECT * FROM records WHERE community_id IN (?) ORDER BY vec_label",
        [new_community],
    ).fetchall()
    assert eng.full_scan_count() == 0, (
        f"UPDATE maintenance triggered an unexpected full scan on the warm index; "
        f"full_scan_count={eng.full_scan_count()}"
    )


def test_delete_maintenance_tier(tmp_path: Path) -> None:
    rows = _make_rows(30)
    eng = _engine_conn(tmp_path)
    _seed_engine(eng, rows)
    sq = _seed_sqlite3(rows)

    target_tier = "episodic"
    victim_id = next(r[0] for r in rows if r[1] == target_tier)

    eng.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label", [target_tier]
    ).fetchall()
    eng.reset_full_scan_count()

    delete_sql = "DELETE FROM records WHERE id = ?"
    eng.execute(delete_sql, [victim_id])
    sq.execute(delete_sql, (victim_id,))
    sq.commit()

    _assert_parity(
        eng, sq,
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        (target_tier,),
    )
    eng.reset_full_scan_count()
    eng.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        [target_tier],
    ).fetchall()
    assert eng.full_scan_count() == 0, (
        f"DELETE maintenance triggered an unexpected full scan on the warm index; "
        f"full_scan_count={eng.full_scan_count()}"
    )


def test_warm_across_commit_non_indexed_update(tmp_path: Path) -> None:
    rows = _make_rows(30)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)

    conn.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label", ["episodic"]
    ).fetchall()
    conn.reset_full_scan_count()

    conn.execute("BEGIN")
    conn.execute(
        "UPDATE records SET embedding_pending = 0 WHERE id = ?", ["rec-0000"]
    )
    conn.execute("COMMIT")

    conn.reset_full_scan_count()
    conn.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label", ["episodic"]
    ).fetchall()
    assert conn.full_scan_count() == 0, (
        f"expected full_scan_count==0 after untainted commit; "
        f"got {conn.full_scan_count()}"
    )


def test_rollback_clears_index(tmp_path: Path) -> None:
    rows = _make_rows(30)
    conn = _engine_conn(tmp_path)
    _seed_engine(conn, rows)
    sq = _seed_sqlite3(rows)

    conn.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label", ["PHANTOM_TIER"]
    ).fetchall()

    conn.execute("BEGIN")
    conn.execute(_INSERT, ["rec-phantom", "PHANTOM_TIER", "comm-0", 0])
    conn.execute("ROLLBACK")

    _assert_parity(
        conn, sq,
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label",
        ("PHANTOM_TIER",),
    )


def test_partial_skip_column_full_scans_correctly(tmp_path: Path) -> None:
    from iai_mcp_native import engine as _engine

    _DB_SEQ["n"] += 1
    conn = _engine.Connection.open(
        str(tmp_path / f"partial_{_DB_SEQ['n']}.db"), 384
    )
    assert isinstance(conn, _engine.Connection)

    conn.execute(
        "CREATE TABLE records ("
        "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
        "id TEXT NOT NULL, "
        "tier TEXT, "
        "tombstoned_at TEXT"
        ")"
    )
    conn.execute(
        "CREATE INDEX idx_tomb ON records(tombstoned_at) WHERE tombstoned_at IS NOT NULL"
    )
    conn.execute("CREATE INDEX idx_tier ON records(tier)")

    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(
        "CREATE TABLE records ("
        "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
        "id TEXT NOT NULL, "
        "tier TEXT, "
        "tombstoned_at TEXT"
        ")"
    )
    sq.execute("CREATE INDEX idx_tomb ON records(tombstoned_at) WHERE tombstoned_at IS NOT NULL")
    sq.execute("CREATE INDEX idx_tier ON records(tier)")

    insert_sql = "INSERT INTO records (id, tier, tombstoned_at) VALUES (?, ?, ?)"
    data = [
        ("r-0", "episodic", None),
        ("r-1", "semantic", "2024-01-01"),
        ("r-2", "episodic", "2024-01-02"),
        ("r-3", "procedural", None),
    ]
    conn.execute("BEGIN")
    for d in data:
        conn.execute(insert_sql, list(d))
    conn.execute("COMMIT")
    sq.executemany(insert_sql, data)
    sq.commit()

    _assert_parity(
        conn, sq,
        "SELECT * FROM records WHERE tombstoned_at = ? ORDER BY vec_label",
        ("2024-01-01",),
    )
    conn.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label", ["episodic"]
    ).fetchall()
    conn.reset_full_scan_count()
    conn.execute(
        "SELECT * FROM records WHERE tier = ? ORDER BY vec_label", ["episodic"]
    ).fetchall()
    assert conn.full_scan_count() == 0, (
        "tier=? must resolve via hash index (non-partial), not full scan"
    )


def test_embedding_pending_index_resolved(tmp_path: Path) -> None:
    rows = _make_rows(60)
    conn = _engine_conn(tmp_path)

    conn.execute(
        "CREATE TABLE records ("
        "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
        "id TEXT NOT NULL, "
        "tier TEXT, "
        "community_id TEXT, "
        "embedding_pending INTEGER"
        ")"
    )
    conn.execute(
        "CREATE INDEX idx_pending ON records(embedding_pending) WHERE embedding_pending=1"
    )
    conn.execute("BEGIN")
    for r in rows:
        conn.execute(_INSERT, list(r))
    conn.execute("COMMIT")

    conn.execute(
        "SELECT * FROM records WHERE embedding_pending = 1 ORDER BY vec_label", []
    ).fetchall()
    conn.reset_full_scan_count()

    result = conn.execute(
        "SELECT * FROM records WHERE embedding_pending = 1 ORDER BY vec_label", []
    ).fetchall()
    assert conn.full_scan_count() == 0, (
        f"expected index-resolved path for embedding_pending=1; "
        f"full_scan_count={conn.full_scan_count()}"
    )
    assert len(result) == 30, f"expected 30 rows with embedding_pending=1; got {len(result)}"


_DDL_RECORDS_ROLE = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL, "
    "tier TEXT, "
    "role TEXT, "
    "tags_json TEXT, "
    "embedding_pending INTEGER"
    ")"
)

_INDEXES_ROLE = [
    "CREATE INDEX idx_records_tier_role ON records(tier)",
    "CREATE INDEX idx_records_role      ON records(role)",
]

_INSERT_ROLE = (
    "INSERT INTO records (id, tier, role, tags_json, embedding_pending)"
    " VALUES (?, ?, ?, ?, ?)"
)


def _derive_role_tag(tags_json_str: str) -> "str | None":
    import json as _json
    try:
        tags = _json.loads(tags_json_str)
    except Exception:
        return None
    for t in (tags or []):
        if isinstance(t, str) and t.startswith("role:"):
            return t[len("role:"):]
    return None


def _make_role_rows() -> list[tuple]:
    import json as _json
    rows: list[tuple] = []
    rows.append(("id-norole-ep", "episodic", None, _json.dumps(["capture"]), 0))
    rows.append(("id-user-ep", "episodic", "user", _json.dumps(["capture", "role:user"]), 0))
    rows.append(("id-asst-ep", "episodic", "assistant", _json.dumps(["capture", "role:assistant"]), 0))
    rows.append(("id-tool-ep", "episodic", "tool", _json.dumps(["capture", "role:tool"]), 0))
    rows.append(("id-user-sem", "semantic", "user", _json.dumps(["capture", "role:user"]), 0))
    for i in range(5):
        rows.append((
            f"id-user-ep-{i}",
            "episodic",
            "user",
            _json.dumps(["capture", "role:user"]),
            0,
        ))
    return rows


def _engine_conn_role(tmp_path: Path):
    from iai_mcp_native import engine

    _DB_SEQ["n"] += 1
    conn = engine.Connection.open(str(tmp_path / f"role_{_DB_SEQ['n']}.db"), 384)
    assert isinstance(conn, engine.Connection), (
        "connection under test is not the Rust engine.Connection — "
        "refusing to run a false-green proof against a different engine"
    )
    return conn


def _seed_engine_role(conn, rows: list[tuple]) -> None:
    conn.execute(_DDL_RECORDS_ROLE)
    for idx_sql in _INDEXES_ROLE:
        conn.execute(idx_sql)
    conn.execute("BEGIN")
    for row in rows:
        conn.execute(_INSERT_ROLE, list(row))
    conn.execute("COMMIT")


def _seed_sqlite3_role(rows: list[tuple]) -> sqlite3.Connection:
    sq = sqlite3.connect(":memory:")
    sq.row_factory = sqlite3.Row
    sq.execute(_DDL_RECORDS_ROLE)
    for idx_sql in _INDEXES_ROLE:
        sq.execute(idx_sql)
    sq.executemany(_INSERT_ROLE, rows)
    sq.commit()
    return sq


def test_role_eq_matches_legacy_tag_like_byte_identity(tmp_path: Path) -> None:
    rows = _make_role_rows()
    eng = _engine_conn_role(tmp_path)
    _seed_engine_role(eng, rows)
    sq = _seed_sqlite3_role(rows)

    eng_new = set(
        r[0] for r in eng.execute(
            "SELECT id FROM records"
            " WHERE tier='episodic' AND role='user'"
            " ORDER BY id"
        ).fetchall()
    )
    eng_old = set(
        r[0] for r in eng.execute(
            "SELECT id FROM records"
            " WHERE tier='episodic' AND tags_json LIKE '%\"role:user\"%'"
            " ORDER BY id"
        ).fetchall()
    )
    assert eng_new == eng_old, (
        f"role='user' and tags_json LIKE produce different id sets on engine:\n"
        f"  role='user' only : {sorted(eng_new - eng_old)}\n"
        f"  LIKE only        : {sorted(eng_old - eng_new)}"
    )

    sq_new = set(
        r[0] for r in sq.execute(
            "SELECT id FROM records"
            " WHERE tier='episodic' AND role='user'"
            " ORDER BY id"
        ).fetchall()
    )
    sq_old = set(
        r[0] for r in sq.execute(
            "SELECT id FROM records"
            " WHERE tier='episodic' AND tags_json LIKE '%\"role:user\"%'"
            " ORDER BY id"
        ).fetchall()
    )
    assert sq_new == sq_old, (
        f"role='user' and tags_json LIKE produce different id sets on sqlite3:\n"
        f"  role='user' only : {sorted(sq_new - sq_old)}\n"
        f"  LIKE only        : {sorted(sq_old - sq_new)}"
    )

    assert eng_new == sq_new, (
        f"engine and sqlite3 disagree on role='user' result set:\n"
        f"  engine only : {sorted(eng_new - sq_new)}\n"
        f"  sqlite3 only: {sorted(sq_new - eng_new)}"
    )

    expected_ids = {"id-user-ep"} | {f"id-user-ep-{i}" for i in range(5)}
    assert eng_new == expected_ids, (
        f"unexpected id set for role:user episodic rows: {sorted(eng_new)}"
    )


def test_role_eq_cross_driver_parity(tmp_path: Path) -> None:
    rows = _make_role_rows()
    eng = _engine_conn_role(tmp_path)
    _seed_engine_role(eng, rows)
    sq = _seed_sqlite3_role(rows)

    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE tier='episodic' AND role='user' ORDER BY id",
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE tier='episodic' AND role='assistant' ORDER BY id",
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE tier='episodic' AND role='tool' ORDER BY id",
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE tier='episodic' AND role IS NULL ORDER BY id",
    )
    _assert_parity(
        eng, sq,
        "SELECT id FROM records WHERE tier='semantic' AND role='user' ORDER BY id",
    )


_DDL_RECORDS_ROLE_NO_INDEX = (
    "CREATE TABLE records ("
    "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
    "id TEXT NOT NULL, "
    "tier TEXT, "
    "role TEXT, "
    "tags_json TEXT, "
    "embedding_pending INTEGER"
    ")"
)


def test_role_user_eq_no_full_scan_warm(tmp_path: Path) -> None:
    import json as _json
    seed_rows: list[tuple] = []
    for i in range(12):
        tier = "episodic" if i % 3 != 2 else "semantic"
        role_val = ["user", "assistant", "tool"][i % 3]
        seed_rows.append((
            f"sc-rec-{i:03d}",
            tier,
            role_val,
            _json.dumps(["capture", f"role:{role_val}"]),
            0,
        ))

    _DB_SEQ["n"] += 1
    from iai_mcp_native import engine as _eng
    conn = _eng.Connection.open(str(tmp_path / f"scancount_{_DB_SEQ['n']}.db"), 384)
    assert isinstance(conn, _eng.Connection), (
        "connection is not the Rust engine.Connection — "
        "false-green guard"
    )

    conn.execute(_DDL_RECORDS_ROLE_NO_INDEX)
    conn.execute("CREATE INDEX idx_records_role ON records(role)")
    conn.execute("BEGIN")
    for row in seed_rows:
        conn.execute(_INSERT_ROLE, list(row))
    conn.execute("COMMIT")

    conn.execute(
        "SELECT * FROM records WHERE tier='episodic' AND role='user' ORDER BY rowid DESC LIMIT 50",
        [],
    ).fetchall()
    conn.reset_full_scan_count()

    conn.execute(
        "SELECT * FROM records WHERE tier='episodic' AND role='user' ORDER BY rowid DESC LIMIT 50",
        [],
    ).fetchall()

    assert conn.full_scan_count() == 0, (
        f"expected full_scan_count==0 on the warm role='user' query "
        f"(index-resolved via idx_records_role); "
        f"got {conn.full_scan_count()}"
    )


def test_aes_fence_encrypted_columns_not_indexed(tmp_path: Path) -> None:
    from iai_mcp_native import engine as _engine

    _DB_SEQ["n"] += 1
    conn = _engine.Connection.open(
        str(tmp_path / f"aesfence_{_DB_SEQ['n']}.db"), 384
    )
    assert isinstance(conn, _engine.Connection)

    _SCHEMA_DDL = [
        (
            "CREATE TABLE records ("
            "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
            "id TEXT NOT NULL, "
            "tier TEXT, "
            "community_id TEXT, "
            "created_at TEXT, "
            "embedding_pending INTEGER, "
            "tombstoned_at TEXT, "
            "literal_surface BLOB, "
            "provenance_json BLOB, "
            "profile_modulation_gain_json BLOB"
            ")"
        ),
        "CREATE INDEX IF NOT EXISTS idx_records_id        ON records(id)",
        "CREATE INDEX IF NOT EXISTS idx_records_tier      ON records(tier)",
        "CREATE INDEX IF NOT EXISTS idx_records_community ON records(community_id)",
        "CREATE INDEX IF NOT EXISTS idx_records_tomb      ON records(tombstoned_at) WHERE tombstoned_at IS NOT NULL",
        "CREATE INDEX IF NOT EXISTS idx_records_pending   ON records(embedding_pending) WHERE embedding_pending=1",
        "CREATE INDEX IF NOT EXISTS idx_records_created_at ON records(created_at)",
        "CREATE TABLE edges (src TEXT NOT NULL, dst TEXT NOT NULL, edge_type TEXT)",
        "CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src)",
        "CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst)",
        (
            "CREATE TABLE events ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "kind TEXT, "
            "ts TEXT, "
            "session_id TEXT, "
            "data_json BLOB"
            ")"
        ),
        "CREATE INDEX IF NOT EXISTS idx_events_kind    ON events(kind)",
        "CREATE INDEX IF NOT EXISTS idx_events_ts      ON events(ts)",
        "CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id)",
    ]

    for ddl in _SCHEMA_DDL:
        conn.execute(ddl)

    _ENCRYPTED_COLUMNS = {
        "records": ["literal_surface", "provenance_json", "profile_modulation_gain_json"],
        "events": ["data_json"],
    }

    conn.execute(
        "INSERT INTO records (id, tier, community_id, created_at, embedding_pending, "
        "tombstoned_at, literal_surface, provenance_json, profile_modulation_gain_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ["r-1", "episodic", "comm-0", "2024-01-01", 0, None, b"enc1", b"enc2", b"enc3"],
    )
    conn.execute(
        "INSERT INTO events (kind, ts, session_id, data_json) VALUES (?, ?, ?, ?)",
        ["event_type_a", "2024-01-01T00:00:00", "sess-1", b"enc_data"],
    )

    for table, enc_cols in _ENCRYPTED_COLUMNS.items():
        for col in enc_cols:
            try:
                conn.execute(
                    f"SELECT * FROM {table} WHERE {col} = ? ORDER BY rowid",
                    [b"enc1"],
                ).fetchall()
                conn.reset_full_scan_count()
                conn.execute(
                    f"SELECT * FROM {table} WHERE {col} = ? ORDER BY rowid",
                    [b"enc1"],
                ).fetchall()
                scans = conn.full_scan_count()
                assert scans >= 1, (
                    f"encrypted column {table}.{col} appears to be hash-indexed "
                    f"(full_scan_count={scans} after warm query); "
                    "no encrypted column must ever be in the catalog-driven index set"
                )
            except Exception as exc:
                if "no such column" in str(exc).lower():
                    raise

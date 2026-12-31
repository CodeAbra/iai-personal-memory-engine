from __future__ import annotations

import pytest

@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch: pytest.MonkeyPatch):
    import keyring as _keyring

    fake: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(_keyring, "get_password", lambda s, u: fake.get((s, u)))
    monkeypatch.setattr(
        _keyring, "set_password", lambda s, u, p: fake.__setitem__((s, u), p)
    )
    monkeypatch.setattr(
        _keyring, "delete_password", lambda s, u: fake.pop((s, u), None)
    )
    yield fake

def test_schema_migration_already_idempotent(tmp_path):
    from pathlib import Path  # noqa: F401

    from iai_mcp.store import RECORDS_TABLE, MemoryStore

    store1 = MemoryStore(path=tmp_path)
    tbl1 = store1.db.open_table(RECORDS_TABLE)
    cols_after_first_open = set(tbl1.schema.names)

    store2 = MemoryStore(path=tmp_path)
    tbl2 = store2.db.open_table(RECORDS_TABLE)
    cols_after_second_open = set(tbl2.schema.names)

    assert cols_after_first_open == cols_after_second_open, (
        f"Column sets diverged between first and second open.\n"
        f"  First open : {sorted(cols_after_first_open)}\n"
        f"  Second open: {sorted(cols_after_second_open)}\n"
        f"  Added      : {sorted(cols_after_second_open - cols_after_first_open)}\n"
        f"  Removed    : {sorted(cols_after_first_open - cols_after_second_open)}"
    )

    migration_columns = (
        "tombstoned_at",
        "schema_bypass",
        "labile_until",
        "wing",
        "room",
        "drawer",
    )
    for col in migration_columns:
        assert col in cols_after_second_open, (
            f"Expected column {col!r} missing after second open"
        )


def _try_role_migrator(store):
    from iai_mcp.migrate import migrate_role_column  # type: ignore[attr-defined]
    return migrate_role_column(store)


def test_role_column_migration_idempotency_and_index_presence(tmp_path):
    from iai_mcp.store import MemoryStore

    store1 = MemoryStore(path=tmp_path)

    with store1.db._conn_lock:
        pragma_rows = store1.db._conn.execute(
            "PRAGMA table_info(records)"
        ).fetchall()
    col_names = [r["name"] for r in pragma_rows]
    assert col_names.count("role") == 1, (
        f"expected exactly one 'role' column; got {col_names.count('role')} "
        f"(all columns: {col_names})"
    )

    with store1.db._conn_lock:
        indexes = store1.db._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'records'"
        ).fetchall()
    index_names = [
        (r["name"] if hasattr(r, "keys") else r[0]) for r in indexes
    ]
    assert "idx_records_role" in index_names, (
        f"idx_records_role not found in index list: {index_names}"
    )

    first = _try_role_migrator(store1)

    store2 = MemoryStore(path=tmp_path)
    with store2.db._conn_lock:
        pragma_rows2 = store2.db._conn.execute(
            "PRAGMA table_info(records)"
        ).fetchall()
    col_names2 = [r["name"] for r in pragma_rows2]
    assert col_names2.count("role") == 1, (
        f"role column duplicated after second open: count={col_names2.count('role')}"
    )

    second = _try_role_migrator(store2)
    assert second.get("updated", 0) == 0, (
        f"second migrator run updated rows unexpectedly: {second!r}"
    )


def test_fresh_store_open_has_single_role_column_after_boot_migration(tmp_path):
    from iai_mcp.store import MemoryStore
    from iai_mcp.migrate import migrate_role_column

    store = MemoryStore(path=tmp_path)

    def _role_count() -> int:
        with store.db._conn_lock:
            rows = store.db._conn.execute("PRAGMA table_info(records)").fetchall()
        return [r["name"] for r in rows].count("role")

    assert _role_count() == 1, (
        f"fresh store open produced {_role_count()} 'role' columns; "
        "the migrator's ALTER must skip when the column already exists"
    )

    migrate_role_column(store)
    assert _role_count() == 1, (
        f"explicit migrator re-run produced {_role_count()} 'role' columns"
    )

    from iai_mcp.types import EMBED_DIM, MemoryRecord, SCHEMA_VERSION_CURRENT
    from datetime import datetime, timezone
    from uuid import uuid4

    rec = MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface="codec round-trip probe",
        aaak_index="",
        embedding=[0.1] * EMBED_DIM,
        community_id=None,
        centrality=0.0,
        detail_level=2,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[{"ts": "x", "cue": "y", "session_id": "z"}],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        tags=["capture", "role:user"],
        language="en",
        schema_version=SCHEMA_VERSION_CURRENT,
        structure_hv=b"",
    )
    store.insert(rec)
    recovered = list(store.iter_records())
    assert any(str(r.id) == str(rec.id) for r in recovered), (
        "inserted record did not round-trip through iter_records"
    )


def test_store_open_triggers_role_backfill_for_legacy_rows(tmp_path):
    from iai_mcp.store import MemoryStore
    from iai_mcp.types import EMBED_DIM, MemoryRecord, SCHEMA_VERSION_CURRENT
    from datetime import datetime, timezone
    from uuid import uuid4

    store1 = MemoryStore(path=tmp_path)
    rec = MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface="a user message",
        aaak_index="",
        embedding=[0.1] * EMBED_DIM,
        community_id=None,
        centrality=0.0,
        detail_level=2,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[{"ts": "x", "cue": "y", "session_id": "z"}],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        tags=["capture", "role:user"],
        language="en",
        schema_version=SCHEMA_VERSION_CURRENT,
        structure_hv=b"",
    )
    store1.insert(rec)

    from iai_mcp.migrate._role_column import _BACKFILL_MARKER_KEY

    with store1.db._conn_lock:
        store1.db._conn.execute("UPDATE records SET role = NULL")
        store1.db._conn.execute(
            "DELETE FROM _hippo_meta WHERE key = ?", (_BACKFILL_MARKER_KEY,)
        )
        store1.db._conn.commit()

    with store1.db._conn_lock:
        row = store1.db._conn.execute(
            "SELECT role FROM records WHERE id = ?", (str(rec.id),)
        ).fetchone()
    assert row is not None and row["role"] is None, (
        "precondition: role must be NULL before re-open"
    )

    store2 = MemoryStore(path=tmp_path)

    with store2.db._conn_lock:
        row2 = store2.db._conn.execute(
            "SELECT role FROM records WHERE id = ?", (str(rec.id),)
        ).fetchone()
    assert row2 is not None, f"record {rec.id} missing after re-open"
    assert row2["role"] == "user", (
        f"expected role='user' after re-open triggered boot migration; "
        f"got role={row2['role']!r}"
    )

from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

import pytest


def _migrator():
    from iai_mcp.migrate import migrate_role_column  # type: ignore[attr-defined]
    return migrate_role_column


@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch):
    import keyring as _keyring

    fake_store: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(_keyring, "get_password", lambda s, u: fake_store.get((s, u)))
    monkeypatch.setattr(_keyring, "set_password", lambda s, u, p: fake_store.__setitem__((s, u), p))
    monkeypatch.setattr(_keyring, "delete_password", lambda s, u: fake_store.pop((s, u), None))
    yield fake_store


def _make_record(
    text: str = "hello",
    tags: "list[str] | None" = None,
    tier: str = "episodic",
):
    from iai_mcp.types import EMBED_DIM, MemoryRecord, SCHEMA_VERSION_CURRENT

    return MemoryRecord(
        id=uuid4(),
        tier=tier,
        literal_surface=text,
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
        tags=tags or [],
        language="en",
        schema_version=SCHEMA_VERSION_CURRENT,
        structure_hv=b"",
    )


def _seed_store_with_roles(tmp_path, monkeypatch):
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path))
    from iai_mcp.store import MemoryStore

    store = MemoryStore()

    rec_user = _make_record(text="user turn text", tags=["capture", "role:user"])
    rec_asst = _make_record(text="assistant turn text", tags=["capture", "role:assistant"])
    rec_tool = _make_record(text="tool output text", tags=["capture", "role:tool"])
    rec_none = _make_record(text="no role tag text", tags=["capture"])

    store.insert(rec_user)
    store.insert(rec_asst)
    store.insert(rec_tool)
    store.insert(rec_none)

    with store.db._conn_lock:
        store.db._conn.execute("UPDATE records SET role = NULL")
        store.db._conn.execute(
            "DELETE FROM _hippo_meta WHERE key = 'role_backfill_done'"
        )
        store.db._conn.commit()

    return store, {
        "user": rec_user,
        "assistant": rec_asst,
        "tool": rec_tool,
        "none": rec_none,
    }


def _expected_role(tags: "list[str]") -> "str | None":
    for t in (tags or []):
        if t.startswith("role:"):
            return t[len("role:"):]
    return None


def test_migrate_role_column_symbol_will_exist():
    assert callable(_migrator())


def test_backfill_sets_correct_role_for_each_tag_variant(tmp_path, monkeypatch):
    migrate_role_column = _migrator()
    store, records = _seed_store_with_roles(tmp_path, monkeypatch)

    result = migrate_role_column(store)
    assert isinstance(result, dict)
    assert result.get("updated", 0) == 3, (
        f"expected 3 rows updated (role:user, role:assistant, role:tool); "
        f"got {result.get('updated')!r}"
    )

    with store.db._conn_lock:
        rows = store.db._conn.execute(
            "SELECT id, tags_json, role FROM records ORDER BY id"
        ).fetchall()

    id_to_row = {r["id"]: r for r in rows}
    for label, rec in records.items():
        rid = str(rec.id)
        assert rid in id_to_row, f"record {rid!r} ({label}) missing from store"
        db_role = id_to_row[rid]["role"]
        expected = _expected_role(rec.tags)
        assert db_role == expected, (
            f"role mismatch for {label!r} record {rid!r}: "
            f"got {db_role!r}, expected {expected!r}"
        )


def test_migrator_is_idempotent(tmp_path, monkeypatch):
    migrate_role_column = _migrator()
    store, records = _seed_store_with_roles(tmp_path, monkeypatch)

    first = migrate_role_column(store)
    assert first.get("updated", 0) == 3, (
        f"first run must update the 3 rows with role tags; got {first.get('updated')!r}"
    )

    second = migrate_role_column(store)
    assert second.get("updated", 0) == 0, (
        f"second migrator run must update 0 rows (already backfilled); "
        f"got updated={second.get('updated')!r}"
    )
    assert second.get("note") == "already migrated", (
        f"second run must short-circuit on the persisted stamp; "
        f"got note={second.get('note')!r}"
    )

    with store.db._conn_lock:
        rows = store.db._conn.execute(
            "SELECT id, tags_json, role FROM records ORDER BY id"
        ).fetchall()
    id_to_row = {r["id"]: r for r in rows}
    for label, rec in records.items():
        db_role = id_to_row[str(rec.id)]["role"]
        assert db_role == _expected_role(rec.tags), (
            f"role drifted for {label!r} after idempotent run: got {db_role!r}"
        )


def test_migrator_preserves_literal_surface_bytes(tmp_path, monkeypatch):
    migrate_role_column = _migrator()
    store, records = _seed_store_with_roles(tmp_path, monkeypatch)

    pre = {str(rec.id): rec.literal_surface for rec in records.values()}

    migrate_role_column(store)

    for rid, pre_text in pre.items():
        from uuid import UUID
        fetched = store.get(UUID(rid))
        assert fetched is not None, f"record {rid!r} missing after migration"
        assert fetched.literal_surface == pre_text, (
            f"literal_surface changed for {rid!r}: "
            f"before={pre_text!r}, after={fetched.literal_surface!r}"
        )


def test_migrator_dry_run_reports_count_without_mutating(tmp_path, monkeypatch):
    migrate_role_column = _migrator()
    store, _ = _seed_store_with_roles(tmp_path, monkeypatch)

    result = migrate_role_column(store, dry_run=True)
    assert isinstance(result, dict)
    would_update = result.get("updated", result.get("would_update", 0))
    assert would_update == 3, (
        f"dry_run should report 3 would-update rows (role-tagged records); "
        f"got {would_update!r}"
    )

    with store.db._conn_lock:
        rows = store.db._conn.execute(
            "SELECT id, role FROM records"
        ).fetchall()
    for row in rows:
        assert row["role"] is None, (
            f"dry_run mutated row {row['id']!r}: role={row['role']!r}"
        )


def _lilli_scan_count_conn(store):
    conn = store.db._conn
    if hasattr(conn, "full_scan_count") and hasattr(conn, "reset_full_scan_count"):
        return conn
    return None


def test_boot_migrator_no_full_scan_on_migrated_store(tmp_path, monkeypatch):
    migrate_role_column = _migrator()
    store, _ = _seed_store_with_roles(tmp_path, monkeypatch)

    conn = _lilli_scan_count_conn(store)
    if conn is None:
        pytest.skip("scan-count probe is lilli-engine only (stdlib driver lacks it)")

    first = migrate_role_column(store)
    assert first.get("updated", 0) == 3, (
        f"first run must backfill the 3 role-tagged rows; got {first.get('updated')!r}"
    )

    conn.reset_full_scan_count()
    second = migrate_role_column(store)
    assert second.get("updated", 0) == 0, (
        f"already-migrated store must update 0 rows; got {second.get('updated')!r}"
    )
    assert conn.full_scan_count() == 0, (
        f"boot migrator full-scanned an already-migrated store: "
        f"{conn.full_scan_count()} scans (the persisted stamp must gate the scan)"
    )


def test_backfill_stamp_persists_across_reopen(tmp_path, monkeypatch):
    migrate_role_column = _migrator()
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path))
    from iai_mcp.store import MemoryStore

    store, _ = _seed_store_with_roles(tmp_path, monkeypatch)
    migrate_role_column(store)
    store.close()

    store2 = MemoryStore()
    try:
        with store2.db._conn_lock:
            stamp = store2.db._conn.execute(
                "SELECT value FROM _hippo_meta WHERE key = 'role_backfill_done'"
            ).fetchone()
        assert stamp is not None, "completion stamp did not persist across re-open"

        conn = _lilli_scan_count_conn(store2)
        if conn is None:
            pytest.skip("scan-count probe is lilli-engine only (stdlib driver lacks it)")
        conn.reset_full_scan_count()
        migrate_role_column(store2)
        assert conn.full_scan_count() == 0, (
            f"re-opened already-migrated store full-scanned: "
            f"{conn.full_scan_count()} scans"
        )
    finally:
        store2.close()

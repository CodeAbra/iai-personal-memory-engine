from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from iai_mcp import errors
from iai_mcp.store import EVENTS_TABLE, RECORDS_TABLE, MemoryStore, flush_record_buffer
from iai_mcp.types import EMBED_DIM, MemoryRecord


@pytest.fixture(params=["lilli", "stdlib"])
def driver(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", request.param)
    return request.param


def _make_record(text: str = "guard test content") -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=[0.1] * EMBED_DIM,
        community_id=None,
        centrality=0.0,
        detail_level=1,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        tags=[],
        language="en",
    )


def _open_store(tmp_path: Path, driver: str) -> MemoryStore:
    store = MemoryStore(tmp_path, user_id="test")
    assert store.db._storage_driver == driver, (
        f"expected a real {driver!r}-driver store (on-disk format decided "
        f"at first open), got {store.db._storage_driver!r}"
    )
    return store


def test_hippotable_update_events_content_column_raises(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="write-once"):
            store.db.open_table(EVENTS_TABLE).update(
                where="id = '1'", values={"kind": "x"}
            )
    finally:
        store.close()


def test_hippotable_update_events_mixed_columns_raises(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="write-once"):
            store.db.open_table(EVENTS_TABLE).update(
                where="id = '1'", values={"data_json": "ct", "kind": "x"}
            )
    finally:
        store.close()


def test_hippotable_update_events_ciphertext_envelope_column_passes(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        from iai_mcp.events import write_event

        write_event(store, kind="probe", data={"x": 1}, severity="info")
        tbl = store.db.open_table(EVENTS_TABLE)
        eid = str(tbl.to_pandas().iloc[0]["id"])
        before = tbl.to_pandas()
        before_ct = before[before["id"] == eid].iloc[0]["data_json"]
        tbl.update(where=f"id = '{eid}'", values={"data_json": "new plaintext for re-encryption"})
        after = tbl.to_pandas()
        after_ct = after[after["id"] == eid].iloc[0]["data_json"]
        assert after_ct != before_ct
    finally:
        store.close()


def test_hippotable_delete_events_raises(tmp_path: Path, driver: str) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="append-only"):
            store.db.open_table(EVENTS_TABLE).delete(where="id = '1'")
    finally:
        store.close()


def test_hippotable_update_literal_surface_raises(tmp_path: Path, driver: str) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="write-once"):
            store.db.open_table(RECORDS_TABLE).update(
                where="id = '1'", values={"literal_surface": "corrupted"}
            )
    finally:
        store.close()


def test_hippotable_update_many_by_id_events_content_column_raises(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="write-once"):
            store.db.open_table(EVENTS_TABLE).update_many_by_id(
                [("1", {"kind": "x"})]
            )
    finally:
        store.close()


def test_raw_connection_delete_events_bareword_raises(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="append-only"):
            with store.db._conn_lock:
                store.db._conn.execute("DELETE FROM events WHERE id = ?", ("1",))
    finally:
        store.close()


def test_raw_connection_update_events_content_column_raises(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="write-once"):
            with store.db._conn_lock:
                store.db._conn.execute(
                    "UPDATE events SET kind = ? WHERE id = ?", ("x", "1")
                )
    finally:
        store.close()


def test_raw_connection_update_events_ciphertext_envelope_column_passes(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        from iai_mcp.events import write_event

        write_event(store, kind="probe", data={"x": 1}, severity="info")
        tbl = store.db.open_table(EVENTS_TABLE)
        eid = str(tbl.to_pandas().iloc[0]["id"])
        with store.db._conn_lock:
            store.db._conn.execute(
                "UPDATE events SET data_json = ? WHERE id = ?",
                ("iai:enc:v1:swap", eid),
            )
    finally:
        store.close()


@pytest.mark.parametrize(
    "quoted_form",
    ['"events"', "`events`", "[events]"],
    ids=["double-quoted", "backtick", "bracket"],
)
def test_raw_connection_quoted_events_identifier_raises(
    tmp_path: Path, driver: str, quoted_form: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation):
            with store.db._conn_lock:
                store.db._conn.execute(
                    f"UPDATE {quoted_form} SET kind = ? WHERE id = ?", ("x", "1")
                )
        with pytest.raises(errors.CanonicalSourceViolation, match="append-only"):
            with store.db._conn_lock:
                store.db._conn.execute(
                    f"DELETE FROM {quoted_form} WHERE id = ?", ("1",)
                )
    finally:
        store.close()


def test_raw_connection_leading_comment_events_update_raises(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="write-once"):
            with store.db._conn_lock:
                store.db._conn.execute(
                    "-- trace-id: abc\nUPDATE events SET kind = ? WHERE id = ?",
                    ("x", "1"),
                )
    finally:
        store.close()


@pytest.mark.parametrize(
    "quoted_form",
    ['"literal_surface"', "`literal_surface`", "[literal_surface]"],
    ids=["double-quoted", "backtick", "bracket"],
)
def test_raw_connection_quoted_literal_surface_assignment_raises(
    tmp_path: Path, driver: str, quoted_form: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="write-once"):
            with store.db._conn_lock:
                store.db._conn.execute(
                    f"UPDATE records SET {quoted_form} = ? WHERE id = ?",
                    ("corrupted", "1"),
                )
    finally:
        store.close()


def test_literal_surface_bare_update_rewrite_raises(tmp_path: Path, driver: str) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="write-once"):
            with store.db._conn_lock:
                store.db._conn.execute(
                    "UPDATE records SET literal_surface = ? WHERE id = ?",
                    ("corrupted", "1"),
                )
    finally:
        store.close()


def test_literal_surface_on_conflict_upsert_rewrite_raises(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        with pytest.raises(errors.CanonicalSourceViolation, match="write-once"):
            with store.db._conn_lock:
                store.db._conn.execute(
                    "INSERT INTO records (id, literal_surface) VALUES (?, ?) "
                    "ON CONFLICT (id) DO UPDATE SET "
                    "literal_surface=excluded.literal_surface",
                    ("1", "corrupted"),
                )
    finally:
        store.close()


def test_legitimate_non_protected_column_update_passes(
    tmp_path: Path, driver: str
) -> None:
    store = _open_store(tmp_path, driver)
    try:
        rec = _make_record()
        store.insert(rec)
        flush_record_buffer(store)
        with store.db._conn_lock:
            store.db._conn.execute(
                "UPDATE records SET centrality = ? WHERE id = ?",
                (0.5, str(rec.id)),
            )
            row = store.db._conn.execute(
                "SELECT centrality FROM records WHERE id = ?", (str(rec.id),)
            ).fetchone()
        assert float(row["centrality"]) == 0.5
    finally:
        store.close()


def test_normal_record_insert_still_succeeds(tmp_path: Path, driver: str) -> None:
    store = _open_store(tmp_path, driver)
    try:
        rec = _make_record("normal insert path")
        store.insert(rec)
        flush_record_buffer(store)
        retrieved = store.get(rec.id)
        assert retrieved is not None
        assert retrieved.literal_surface == "normal insert path"
    finally:
        store.close()


def test_events_mutable_column_allowlists_stay_in_sync() -> None:
    from iai_mcp.hippo import _ENCRYPTED_EVENTS_COLUMNS
    from iai_mcp.hippo._db import _EVENTS_MUTABLE_COLUMNS

    assert set(_ENCRYPTED_EVENTS_COLUMNS) == _EVENTS_MUTABLE_COLUMNS


def test_canonical_source_violation_not_caught_by_narrow_os_value_runtime_except() -> None:
    assert not issubclass(
        errors.CanonicalSourceViolation, (OSError, ValueError, RuntimeError)
    )


def test_cli_crypto_rotate_records_guard_violation_propagates_uncaught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    import os
    import secrets

    import iai_mcp.crypto as crypto_mod

    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path))
    monkeypatch.delenv("IAI_MCP_CRYPTO_PASSPHRASE", raising=False)
    key_path = tmp_path / ".crypto.key"
    key_path.write_bytes(secrets.token_bytes(32))
    os.chmod(key_path, 0o600)

    from iai_mcp.cli import cmd_crypto_rotate
    from iai_mcp.store import MemoryStore

    store = MemoryStore()
    store.insert(_make_record("rotate guard violation probe"))

    monkeypatch.setattr(
        crypto_mod,
        "encrypt_field",
        lambda plaintext, key, associated_data=b"": plaintext,
    )

    args = argparse.Namespace(user_id="default")
    with pytest.raises(errors.CanonicalSourceViolation):
        cmd_crypto_rotate(args)


def test_migrate_encryption_v2_to_v3_records_fallback_guard_violation_propagates_uncaught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iai_mcp.hippo._table import HippoMergeInsert
    from iai_mcp.migrate import migrate_encryption_v2_to_v3
    from iai_mcp.store import MemoryStore
    from tests.test_migrate_encryption import _make, _write_plaintext_row
    import iai_mcp.migrate._crypto_mig as crypto_mig_mod

    store = MemoryStore(path=tmp_path)
    rec = _make(text="migration guard violation probe")
    _write_plaintext_row(store, rec)

    monkeypatch.setattr(
        crypto_mig_mod,
        "encrypt_field",
        lambda plaintext, key, associated_data=b"": plaintext,
    )

    def _boom(self: "HippoMergeInsert", data: object) -> None:
        raise RuntimeError("forced merge_insert failure")

    monkeypatch.setattr(HippoMergeInsert, "execute", _boom)

    with pytest.raises(errors.CanonicalSourceViolation):
        migrate_encryption_v2_to_v3(store)

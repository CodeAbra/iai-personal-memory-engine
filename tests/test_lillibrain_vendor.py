from __future__ import annotations

import os
import sqlite3

from iai_mcp import errors
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from iai_mcp.hippo import HippoDB
from iai_mcp.lillibrain.connection import (
    LilliBrainConnection,
    _open_lilli_db,
    get_lilli_raw_conn,
)
from iai_mcp.types import EMBED_DIM
from iai_mcp_native import engine


def _unit_vec(seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(EMBED_DIM).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-10
    return v.tolist()


def _record_row(
    *,
    rid: str | None = None,
    literal_surface: str = "test surface",
    embedding: list[float] | None = None,
) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "id": rid or str(uuid4()),
        "tier": "episodic",
        "literal_surface": literal_surface,
        "provenance_json": '{"src": "test"}',
        "profile_modulation_gain_json": '{"g": 1.0}',
        "embedding": embedding or _unit_vec(),
        "created_at": now,
    }


@pytest.fixture()
def lilli_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")


@pytest.fixture()
def key_provider():
    key = os.urandom(32)
    return lambda: key


def test_cursor_dbapi(tmp_path: Path) -> None:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "engine.db")
    conn = LilliBrainConnection(pager, catalog, root_map)
    try:
        conn.execute(
            "CREATE TABLE records ("
            "vec_label INTEGER PRIMARY KEY AUTOINCREMENT, "
            "id TEXT NOT NULL UNIQUE)"
        )

        insert_cur = conn.execute(
            "INSERT INTO records (id) VALUES (?)", ("alpha",)
        )
        assert isinstance(insert_cur.lastrowid, int)
        assert insert_cur.lastrowid > 0
        first_label = insert_cur.lastrowid

        second_cur = conn.execute(
            "INSERT INTO records (id) VALUES (?)", ("beta",)
        )
        assert isinstance(second_cur.lastrowid, int)
        assert second_cur.lastrowid > first_label

        cur = conn.cursor()
        returned = cur.execute("SELECT id FROM records WHERE id = ?", ("alpha",))
        assert returned is cur
        rows = cur.fetchall()
        assert len(rows) == 1
        assert rows[0]["id"] == "alpha"

        assert [d[0] for d in cur.description] == ["id"]

        cur.close()
        insert_cur.close()
        post_close = conn.execute("SELECT id FROM records").fetchall()
        assert {r["id"] for r in post_close} == {"alpha", "beta"}

        select_cur = conn.execute("SELECT id FROM records WHERE id = ?", ("beta",))
        assert select_cur.lastrowid is None
    finally:
        conn.close()


def test_both_drivers_import() -> None:
    import iai_mcp.lillibrain.connection as _engine  # noqa: F401
    from iai_mcp.hippo import HippoDB as _HippoDB  # noqa: F401

    assert _engine.LilliBrainConnection is LilliBrainConnection
    assert _HippoDB is HippoDB


def test_default_driver_is_lilli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)
    db = HippoDB(tmp_path)
    try:
        assert isinstance(db._conn, engine.Connection)
    finally:
        db.close()


def test_driver_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    db_lilli = HippoDB(tmp_path / "lilli")
    try:
        assert isinstance(db_lilli._conn, engine.Connection)
    finally:
        db_lilli.close()

    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    db_stdlib = HippoDB(tmp_path / "stdlib")
    try:
        from iai_mcp import _sqlite_stdlib
        assert _sqlite_stdlib.is_stdlib_connection(db_stdlib._conn)
        assert not isinstance(db_stdlib._conn, LilliBrainConnection)
    finally:
        db_stdlib.close()


def test_lilli_opens_and_creates_tables(
    tmp_path: Path, lilli_driver: None
) -> None:
    db = HippoDB(tmp_path)
    try:
        assert isinstance(db._conn, engine.Connection)
        assert sorted(db.table_names()) == [
            "_hippo_meta",
            "budget_ledger",
            "edges",
            "events",
            "proc_transitions",
            "ratelimit_ledger",
            "record_tags",
            "records",
        ]
    finally:
        db.close()


def test_roundtrip_lilli(tmp_path: Path, lilli_driver: None, key_provider) -> None:
    db = HippoDB(tmp_path, crypto_key_provider=key_provider)
    try:
        rid = str(uuid4())
        row = _record_row(rid=rid, literal_surface="round trip")
        db.open_table("records").add([row])

        raw = db._conn.execute(
            "SELECT id, tier FROM records WHERE id = ?", (rid,)
        ).fetchall()
        assert len(raw) == 1
        assert raw[0]["id"] == rid
        assert raw[0]["tier"] == "episodic"

        df = db.open_table("records").to_pandas()
        match = df[df["id"] == rid]
        assert not match.empty
        stored = match.iloc[0]["literal_surface"]
        assert str(stored).startswith("iai:enc:v1:")
        plaintext = db._decrypt_record_field(rid, "literal_surface", stored)
        assert plaintext == "round trip"
    finally:
        db.close()


def test_aes_ciphertext_at_rest(
    tmp_path: Path, lilli_driver: None, key_provider
) -> None:
    db = HippoDB(tmp_path, crypto_key_provider=key_provider)
    db_path = db._db_path
    try:
        rid = str(uuid4())
        row = _record_row(rid=rid, literal_surface="secret phrase")
        db.open_table("records").add([row])

        raw_conn = get_lilli_raw_conn(db_path, allow_writer=True)
        assert raw_conn is not None
        stored = raw_conn.execute(
            "SELECT literal_surface FROM records WHERE id = ?", (rid,)
        ).fetchone()
        assert stored is not None
        assert str(stored["literal_surface"]).startswith("iai:enc:v1:")

        tier = raw_conn.execute(
            "SELECT tier FROM records WHERE id = ?", (rid,)
        ).fetchone()
        assert tier["tier"] == "episodic"

        df = db.open_table("records").to_pandas()
        cipher = df[df["id"] == rid].iloc[0]["literal_surface"]
        assert db._decrypt_record_field(rid, "literal_surface", cipher) == "secret phrase"
    finally:
        db.close()


def test_txn_rollback_runtimeerror_does_not_mask_original() -> None:
    import sqlite3 as _sqlite3
    from unittest.mock import MagicMock, patch
    from iai_mcp.hippo._db import _txn

    class _FakeConn:
        in_transaction = False
        row_factory = None

        def execute(self, sql, params=()):
            if sql.strip().upper() == "ROLLBACK":
                raise RuntimeError("simulated pager: no write transaction in progress")
            if sql.strip().upper() == "BEGIN":
                return None
            return None

        def commit(self):
            pass

    conn = _FakeConn()
    sentinel = ValueError("the original error")

    with pytest.raises(ValueError) as exc_info:
        with _txn(conn):
            raise sentinel

    assert exc_info.value is sentinel


def test_lilli_fast_fsync_fixture_teardown_pattern() -> None:
    prior_saved = os.environ.pop("LILLI_FSYNC_MODE", None)
    try:
        os.environ["LILLI_FSYNC_MODE"] = "fast"
        os.environ.pop("LILLI_FSYNC_MODE", None)
        assert "LILLI_FSYNC_MODE" not in os.environ
    finally:
        if prior_saved is not None:
            os.environ["LILLI_FSYNC_MODE"] = prior_saved

    original = "fullfsync"
    os.environ["LILLI_FSYNC_MODE"] = original
    try:
        os.environ["LILLI_FSYNC_MODE"] = "fast"
        os.environ["LILLI_FSYNC_MODE"] = original
        assert os.environ["LILLI_FSYNC_MODE"] == original
    finally:
        del os.environ["LILLI_FSYNC_MODE"]


def test_lilli_read_only_raises_on_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")

    db_rw = HippoDB(tmp_path, read_only=False)
    try:
        rid = str(uuid4())
        row = _record_row(rid=rid, literal_surface="ro test")
        db_rw.open_table("records").add([row])
    finally:
        db_rw.close()

    db_ro = HippoDB(tmp_path, read_only=True)
    try:
        with pytest.raises(errors.OperationalError, match="attempt to write a readonly database"):
            db_ro._conn.execute(
                "INSERT INTO records (id, tier) VALUES (?, ?)",
                (str(uuid4()), "episodic"),
            )
    finally:
        db_ro.close()


def test_lilli_read_only_false_still_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")

    db = HippoDB(tmp_path, read_only=False)
    try:
        rid = str(uuid4())
        row = _record_row(rid=rid, literal_surface="writable check")
        db.open_table("records").add([row])
        raw = db._conn.execute(
            "SELECT id FROM records WHERE id = ?", (rid,)
        ).fetchone()
        assert raw is not None
        assert raw["id"] == rid
    finally:
        db.close()


def test_storage_driver_recorded_at_open_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    db = HippoDB(tmp_path)
    assert db._storage_driver == "lilli"

    monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)

    assert db._storage_driver == "lilli"
    db.close()


def test_lilli_raw_conn_docstring_covers_production_paths() -> None:
    from iai_mcp.lillibrain.connection import LilliBrainRawConn

    doc = LilliBrainRawConn.__doc__ or ""
    assert "recall" in doc.lower() or "daemon-down" in doc.lower(), (
        "Docstring must reference the daemon-down recall production path"
    )
    assert "export" in doc.lower() or "runtime-graph" in doc.lower() or "rO export" in doc.lower(), (
        "Docstring must reference the runtime-graph RO export production path"
    )

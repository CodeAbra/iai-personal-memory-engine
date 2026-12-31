from __future__ import annotations

import os
import sqlite3

from iai_mcp import errors
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from iai_mcp.hippo._db import _open_storage_connection


@pytest.fixture
def lilli_driver(monkeypatch):
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")


def _path() -> str:
    return os.path.join(tempfile.mkdtemp(), "t.lilli")


def test_open_returns_rust_engine_connection(lilli_driver):
    from iai_mcp_native import engine

    conn, _owns = _open_storage_connection(_path(), embed_dim=384, cached_statements=128)
    assert type(conn) is engine.Connection


def test_routed_insert_select_roundtrip(lilli_driver):
    conn, _owns = _open_storage_connection(_path(), embed_dim=384, cached_statements=128)
    conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")
    conn.execute("INSERT INTO t (id) VALUES ('a')")
    rows = conn.execute("SELECT id FROM t").fetchall()
    assert len(rows) == 1
    assert rows[0]["id"] == "a"


def test_raw_conn_resolves_and_reads(lilli_driver):
    from iai_mcp.lillibrain.connection import get_lilli_raw_conn

    path = _path()
    conn, _owns = _open_storage_connection(path, embed_dim=384, cached_statements=128)
    conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")
    conn.execute("INSERT INTO t (id) VALUES ('a')")

    raw = get_lilli_raw_conn(path, read_only=True)
    assert raw is not None
    rows = raw.execute("SELECT id FROM t").fetchall()
    assert len(rows) == 1
    raw.close()


def test_raw_conn_read_only_blocks_write(lilli_driver):
    from iai_mcp.lillibrain.connection import get_lilli_raw_conn

    path = _path()
    conn, _owns = _open_storage_connection(path, embed_dim=384, cached_statements=128)
    conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")

    raw = get_lilli_raw_conn(path, read_only=True)
    with pytest.raises(errors.OperationalError, match="readonly"):
        raw.execute("INSERT INTO t (id) VALUES ('x')")
    raw.close()


def test_default_stdlib_branch_unchanged():
    path = os.path.join(tempfile.mkdtemp(), "b.sqlite3")
    conn, _owns = _open_storage_connection(
        path, embed_dim=384, cached_statements=128, driver="stdlib",
    )
    from iai_mcp import _sqlite_stdlib
    assert _sqlite_stdlib.is_stdlib_connection(conn)


def test_lillibrain_connection_stays_intact():
    from iai_mcp.lillibrain.connection import (
        LilliBrainConnection,
        LilliBrainRawConn,
    )

    assert hasattr(LilliBrainConnection, "raw_conn")
    assert hasattr(LilliBrainRawConn, "execute")


def test_get_lilli_raw_conn_ro_registry_hit_uses_dedicated_open_read_only(lilli_driver):
    from iai_mcp_native import engine as _engine

    import iai_mcp.lillibrain.connection as _conn_mod
    from iai_mcp.lillibrain.connection import (
        _OwnedEngineRawConn,
        get_lilli_raw_conn,
    )

    path = _path()
    writer_conn, _owns = _open_storage_connection(path, embed_dim=384, cached_statements=128)
    writer_conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")
    writer_conn.execute("INSERT INTO t (id) VALUES ('hello')")

    open_ro_called: list[str] = []
    writer_raw_conn_called_ro: list[bool] = []

    real_open_read_only = _engine.Connection.open_read_only

    def spy_open_read_only(p: str, flags: int):
        open_ro_called.append(p)
        return real_open_read_only(p, flags)

    real_get_lilli_engine_conn = _conn_mod.get_lilli_engine_conn

    def spying_get_lilli_engine_conn(p: str):
        underlying = real_get_lilli_engine_conn(p)
        if underlying is None:
            return None

        class _WriterProxy:
            def raw_conn(self, *, read_only: bool = False):
                if read_only:
                    writer_raw_conn_called_ro.append(True)
                return underlying.raw_conn(read_only=read_only)

            def __getattr__(self, name: str):
                return getattr(underlying, name)

        return _WriterProxy()

    with (
        patch.object(
            _engine.Connection, "open_read_only", staticmethod(spy_open_read_only)
        ),
        patch.object(_conn_mod, "get_lilli_engine_conn", spying_get_lilli_engine_conn),
    ):
        raw = get_lilli_raw_conn(path, read_only=True)

    assert raw is not None
    assert isinstance(raw, _OwnedEngineRawConn), (
        "registry-hit RO must return _OwnedEngineRawConn (dedicated open)"
    )
    assert open_ro_called, (
        "engine.Connection.open_read_only was not called on registry-hit read_only=True"
    )
    assert not writer_raw_conn_called_ro, (
        "writer conn.raw_conn(read_only=True) was called — this shares the writer mutex"
    )
    rows = raw.execute("SELECT id FROM t").fetchall()
    assert len(rows) == 1
    assert rows[0]["id"] == "hello"
    raw.close()

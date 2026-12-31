from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _legacy_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")


def test_sqlite_cache_size_pragma_is_capped(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test")

    from iai_mcp.hippo._db import HippoDB

    db = HippoDB(tmp_path / "store")
    try:
        row = db._conn.execute("PRAGMA cache_size").fetchone()
        assert row is not None
        cache_size = row[0]
        assert cache_size == -65536, (
            f"expected cache_size=-65536 (64 MiB cap), got {cache_size}"
        )
    finally:
        db.close()


def test_sqlite_cache_size_pragma_honors_env_override(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test")
    monkeypatch.setenv("IAI_MCP_SQLITE_CACHE_SIZE_KIB", "32768")

    from iai_mcp.hippo._db import HippoDB

    db = HippoDB(tmp_path / "store")
    try:
        row = db._conn.execute("PRAGMA cache_size").fetchone()
        assert row is not None
        assert row[0] == -32768
    finally:
        db.close()


def test_sqlite_cached_statements_is_set(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test")

    from iai_mcp.hippo._db import HippoDB

    db = HippoDB(tmp_path / "store")
    try:
        for i in range(200):
            db._conn.execute(f"SELECT {i}").fetchone()
    finally:
        db.close()


def test_sqlite_cache_size_pragma_invalid_env_falls_back_to_default(
    tmp_path: Path,
    monkeypatch,
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test")
    monkeypatch.setenv("IAI_MCP_SQLITE_CACHE_SIZE_KIB", "not-a-number")

    from iai_mcp.hippo._db import HippoDB

    db = HippoDB(tmp_path / "store")
    try:
        row = db._conn.execute("PRAGMA cache_size").fetchone()
        assert row is not None
        assert row[0] == -65536
    finally:
        db.close()


def test_sqlite_cache_size_tiny_env_clamps_to_floor(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test")
    monkeypatch.setenv("IAI_MCP_SQLITE_CACHE_SIZE_KIB", "1")

    from iai_mcp.hippo._db import HippoDB

    db = HippoDB(tmp_path / "store")
    try:
        row = db._conn.execute("PRAGMA cache_size").fetchone()
        assert row is not None
        cache_size = row[0]
        assert cache_size == -4096, (
            f"expected floor -4096 (4 MiB), got {cache_size}"
        )
    finally:
        db.close()


def test_sqlite_cache_size_zero_env_falls_back_to_default(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test")
    monkeypatch.setenv("IAI_MCP_SQLITE_CACHE_SIZE_KIB", "0")

    from iai_mcp.hippo._db import HippoDB

    db = HippoDB(tmp_path / "store")
    try:
        row = db._conn.execute("PRAGMA cache_size").fetchone()
        assert row is not None
        assert row[0] == -65536
    finally:
        db.close()


def test_sqlite_cache_size_negative_env_falls_back_to_default(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test")
    monkeypatch.setenv("IAI_MCP_SQLITE_CACHE_SIZE_KIB", "-32768")

    from iai_mcp.hippo._db import HippoDB

    db = HippoDB(tmp_path / "store")
    try:
        row = db._conn.execute("PRAGMA cache_size").fetchone()
        assert row is not None
        assert row[0] == -65536
    finally:
        db.close()


def test_sqlite_cache_size_sane_large_env_honored(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test")
    monkeypatch.setenv("IAI_MCP_SQLITE_CACHE_SIZE_KIB", "131072")

    from iai_mcp.hippo._db import HippoDB

    db = HippoDB(tmp_path / "store")
    try:
        row = db._conn.execute("PRAGMA cache_size").fetchone()
        assert row is not None
        assert row[0] == -131072
    finally:
        db.close()

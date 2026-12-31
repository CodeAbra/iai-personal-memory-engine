from __future__ import annotations

import gc

import pytest


def _require_lilli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test-pass-cascade")
    monkeypatch.setenv("LILLI_FSYNC_MODE", "fast")


def _import_hippo():
    try:
        from iai_mcp.hippo import HippoDB  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"native lilli engine unavailable: {exc!r}")
    return HippoDB


def test_borrower_can_write_after_owner_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _require_lilli(monkeypatch)
    HippoDB = _import_hippo()

    d = str(tmp_path)
    owner = HippoDB(d)
    owner._conn.execute("CREATE TABLE IF NOT EXISTS t (k INTEGER PRIMARY KEY)")
    owner._conn.commit()

    borrower = HippoDB(d)
    owner.close()
    try:
        borrower._conn.execute("INSERT INTO t (k) VALUES (1)")
        borrower._conn.commit()
    finally:
        try:
            borrower.close()
        except Exception:  # noqa: BLE001
            pass


def test_closed_writer_raw_open_releases_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _require_lilli(monkeypatch)
    HippoDB = _import_hippo()
    from iai_mcp.lillibrain.connection import get_lilli_raw_conn  # noqa: PLC0415

    d = str(tmp_path)
    db = HippoDB(d)
    path = db._db_path
    db.close()

    raw = get_lilli_raw_conn(path, read_only=False, allow_writer=True)
    try:
        db2 = HippoDB(d)
        db2.close()
    finally:
        try:
            raw.close()
        except Exception:  # noqa: BLE001
            pass


def test_closed_registered_conn_not_handed_out_stale(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _require_lilli(monkeypatch)
    HippoDB = _import_hippo()
    from iai_mcp.lillibrain.connection import _LILLI_CONN_REGISTRY  # noqa: PLC0415

    d = str(tmp_path)
    owner = HippoDB(d)
    path = owner._db_path
    engine_conn = getattr(owner._conn, "_wrapped", owner._conn)

    engine_conn.close()
    assert _LILLI_CONN_REGISTRY.get(path) is engine_conn

    db2 = HippoDB(d)
    db2.close()


def test_borrowed_writer_raw_open_release_is_last_holder_aware(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _require_lilli(monkeypatch)
    HippoDB = _import_hippo()
    from iai_mcp.lillibrain.connection import (  # noqa: PLC0415
        _LILLI_CONN_REGISTRY,
        get_lilli_raw_conn,
    )

    d = str(tmp_path)
    db = HippoDB(d)
    path = db._db_path
    db.close()

    raw = get_lilli_raw_conn(path, read_only=False, allow_writer=True)
    borrow = get_lilli_raw_conn(path, read_only=False, allow_writer=True)
    raw.close()

    assert _LILLI_CONN_REGISTRY.get(path) is None
    borrow.execute("CREATE TABLE IF NOT EXISTS t (k INTEGER PRIMARY KEY)")
    borrow.commit()
    borrow.close()

    db2 = HippoDB(d)
    db2.close()

    del raw, borrow
    gc.collect()


def test_last_reference_release_frees_lock_and_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _require_lilli(monkeypatch)
    HippoDB = _import_hippo()
    from iai_mcp.lillibrain.connection import _LILLI_CONN_REGISTRY  # noqa: PLC0415

    d = str(tmp_path)
    owner = HippoDB(d)
    path = owner._db_path
    borrower = HippoDB(d)

    owner.close()
    borrower.close()

    assert _LILLI_CONN_REGISTRY.get(path) is None, (
        "registry slot must be empty after the last holder closes"
    )

    del owner, borrower
    gc.collect()

    try:
        from iai_mcp_native import engine as _engine  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"native engine unavailable: {exc!r}")

    fresh = _engine.Connection.open(path, 0)
    fresh.close()


def _require_engine():
    try:
        from iai_mcp_native import engine as _engine  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"native engine unavailable: {exc!r}")
    return _engine


def test_owner_close_with_live_cursor_releases_lock_at_last_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _require_lilli(monkeypatch)
    _engine = _require_engine()

    path = str(tmp_path / "store")
    owner = _engine.Connection.open(path, 0)
    owner.execute("CREATE TABLE IF NOT EXISTS t (k INTEGER PRIMARY KEY)")
    owner.commit()

    cur = owner.cursor()
    owner.close()

    cur.close()

    assert owner is not None
    fresh = _engine.Connection.open(path, 0)
    fresh.close()


def test_owner_close_with_live_borrow_releases_lock_at_last_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _require_lilli(monkeypatch)
    _engine = _require_engine()

    path = str(tmp_path / "store")
    owner = _engine.Connection.open(path, 0)
    owner.execute("CREATE TABLE IF NOT EXISTS t (k INTEGER PRIMARY KEY)")
    owner.commit()

    borrow = owner.share()
    owner.close()

    borrow.execute("INSERT INTO t (k) VALUES (1)")
    borrow.commit()
    borrow.close()

    assert owner is not None
    fresh = _engine.Connection.open(path, 0)
    fresh.close()


def test_engine_close_is_idempotent_and_raises_after_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _require_lilli(monkeypatch)
    _engine = _require_engine()

    path = str(tmp_path / "store")
    conn = _engine.Connection.open(path, 0)
    conn.execute("CREATE TABLE IF NOT EXISTS t (k INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    assert conn.is_closed is True
    conn.close()

    with pytest.raises(Exception):
        conn.execute("SELECT 1")

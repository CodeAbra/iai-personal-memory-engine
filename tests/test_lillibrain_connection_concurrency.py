from __future__ import annotations

import sqlite3

from iai_mcp import errors as iai_errors
import threading
from pathlib import Path

import pytest

from iai_mcp.lillibrain.connection import (
    LilliBrainConnection,
    _noop,
    _open_lilli_db,
)


def _open_engine(tmp_path: Path) -> LilliBrainConnection:
    pager, catalog, root_map = _open_lilli_db(tmp_path / "engine.db")
    conn = LilliBrainConnection(pager, catalog, root_map)
    conn.execute("CREATE TABLE events (id TEXT, n INTEGER)")
    return conn


@pytest.mark.timeout(30)
def test_concurrent_writers_readers_no_deadlock(tmp_path: Path) -> None:
    conn = _open_engine(tmp_path)

    stop = threading.Event()
    errors: list[str] = []
    write_count = threading.Semaphore(0)

    def writer(worker: int) -> None:
        i = 0
        while not stop.is_set():
            try:
                conn.execute("BEGIN")
                conn.execute(
                    "INSERT INTO events (id, n) VALUES (?, ?)",
                    (f"w{worker}-{i}", i),
                )
                conn.execute("COMMIT")
                write_count.release()
                i += 1
            except iai_errors.OperationalError:
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(f"writer {worker}: {type(exc).__name__}: {exc}")
                return

    def reader() -> None:
        for _ in range(200):
            if stop.is_set():
                break
            try:
                cur = conn.execute("SELECT COUNT(*) FROM events")
                row = cur.fetchone()
                if row is None:
                    errors.append("reader: COUNT(*) returned no row")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"reader: {type(exc).__name__}: {exc}")
                return

    writers = [threading.Thread(target=writer, args=(w,)) for w in range(3)]
    readers = [threading.Thread(target=reader) for _ in range(3)]
    for t in writers + readers:
        t.start()

    for t in readers:
        t.join(timeout=20)
    stop.set()
    for t in writers:
        t.join(timeout=10)

    alive = [t for t in writers + readers if t.is_alive()]
    assert not alive, f"{len(alive)} thread(s) did not join — deadlock"
    assert not errors, f"unexpected thread errors: {errors[:5]}"

    final = conn.execute("SELECT COUNT(*) FROM events").fetchone()
    assert final is not None
    assert int(final[0]) >= 0
    conn.close()


@pytest.mark.timeout(30)
def test_nested_begin_raises(tmp_path: Path) -> None:
    conn = _open_engine(tmp_path)
    conn.execute("BEGIN")
    with pytest.raises(iai_errors.OperationalError) as engine_exc:
        conn.execute("BEGIN")
    assert "cannot start a transaction within a transaction" in str(engine_exc.value)
    conn.execute("ROLLBACK")
    conn.close()

    from iai_mcp import _sqlite_stdlib
    std = _sqlite_stdlib.connect(":memory:", isolation_level=None)
    std.execute("BEGIN")
    with pytest.raises(iai_errors.OperationalError) as std_exc:
        std.execute("BEGIN")
    assert "cannot start a transaction within a transaction" in str(std_exc.value)
    assert type(engine_exc.value) is type(std_exc.value)
    std.close()


@pytest.mark.timeout(10)
def test_cursor_execute_reentrant_under_mutex(tmp_path: Path) -> None:
    conn = _open_engine(tmp_path)
    conn.execute("INSERT INTO events (id, n) VALUES (?, ?)", ("seed", 1))

    with conn._exec_lock:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM events")
        row = cursor.fetchone()
    assert row is not None
    assert int(row[0]) == 1
    conn.close()


@pytest.mark.timeout(10)
def test_executemany_restores_pager_on_error(tmp_path: Path) -> None:
    conn = _open_engine(tmp_path)

    bad_rows = [("a", 1), ("b", object()), ("c", 3)]
    with pytest.raises(Exception):  # noqa: B017
        conn.executemany("INSERT INTO events (id, n) VALUES (?, ?)", bad_rows)

    assert conn._pager.begin_write is not _noop
    assert conn._pager.commit is not _noop
    assert conn._pager.rollback is not _noop
    assert conn._in_transaction is False

    conn.execute("BEGIN")
    conn.execute("INSERT INTO events (id, n) VALUES (?, ?)", ("ok", 42))
    conn.execute("COMMIT")
    row = conn.execute("SELECT COUNT(*) FROM events").fetchone()
    assert int(row[0]) == 1
    conn.close()


@pytest.mark.timeout(10)
def test_autocommit_dml_failure_does_not_brick_write_path(tmp_path: Path) -> None:
    conn = _open_engine(tmp_path)
    pager = conn._pager

    _real_commit = pager.__class__.commit

    raised: list[Exception] = []

    def _failing_commit(self) -> None:
        raise OSError("simulated EIO at commit — disk full")

    try:
        pager.__class__.commit = _failing_commit  # type: ignore[method-assign]
        try:
            conn.execute("INSERT INTO events (id, n) VALUES (?, ?)", ("fault", 1))
        except OSError as exc:
            raised.append(exc)
        finally:
            pager.__class__.commit = _real_commit  # type: ignore[method-assign]

        assert len(raised) == 1, "expected the injected OSError to propagate"
        assert "simulated EIO" in str(raised[0]), f"wrong exception: {raised[0]}"

        conn.execute("INSERT INTO events (id, n) VALUES (?, ?)", ("recovery", 99))

        rows = conn.execute("SELECT id FROM events ORDER BY id").fetchall()
        ids = [r[0] for r in rows]
        assert "recovery" in ids, "recovery INSERT did not persist"
        assert "fault" not in ids, "faulted INSERT must not have persisted"
    finally:
        conn.close()


@pytest.mark.timeout(10)
def test_autocommit_dml_failure_pager_journal_closed(tmp_path: Path) -> None:
    conn = _open_engine(tmp_path)
    pager = conn._pager
    _real_commit = pager.__class__.commit

    def _failing_commit(self) -> None:
        raise RuntimeError("simulated pager commit barrier failure")

    try:
        pager.__class__.commit = _failing_commit  # type: ignore[method-assign]
        try:
            conn.execute("INSERT INTO events (id, n) VALUES (?, ?)", ("x", 0))
        except RuntimeError:
            pass
        finally:
            pager.__class__.commit = _real_commit  # type: ignore[method-assign]

        assert pager._journal is None, (
            "pager journal left open after autocommit DML failure — "
            "the rollback did not fire"
        )
        assert conn._in_transaction is False, (
            "_in_transaction inconsistently True after autocommit failure"
        )
    finally:
        conn.close()


@pytest.mark.timeout(10)
def test_context_manager_leaves_connection_open(tmp_path: Path) -> None:
    conn = _open_engine(tmp_path)
    try:
        with conn:
            conn.execute("INSERT INTO events (id, n) VALUES (?, ?)", ("a", 1))

        row = conn.execute("SELECT COUNT(*) FROM events").fetchone()
        assert int(row[0]) == 1, "row inserted inside with-block not visible after exit"

        try:
            with conn:
                raise RuntimeError("deliberate error inside with-block")
        except RuntimeError:
            pass

        row = conn.execute("SELECT COUNT(*) FROM events").fetchone()
        assert int(row[0]) == 1, "connection unusable after error-path __exit__"

        with conn:
            conn.execute("INSERT INTO events (id, n) VALUES (?, ?)", ("c", 3))
        row = conn.execute("SELECT COUNT(*) FROM events").fetchone()
        assert int(row[0]) == 2, "third insert via with-block not visible"
    finally:
        conn.close()


@pytest.mark.timeout(10)
def test_close_with_open_txn_discards_uncommitted_rows(tmp_path: Path) -> None:
    db_file = tmp_path / "lr01.db"
    pager, catalog, root_map = _open_lilli_db(db_file)
    conn = LilliBrainConnection(pager, catalog, root_map)
    conn.execute("CREATE TABLE items (id TEXT, v INTEGER)")

    conn.execute("INSERT INTO items (id, v) VALUES (?, ?)", ("committed", 1))

    conn.execute("BEGIN")
    conn.execute("INSERT INTO items (id, v) VALUES (?, ?)", ("uncommitted", 2))
    assert conn._in_transaction is True, "sanity: BEGIN should set _in_transaction"
    conn.close()

    pager2, catalog2, root_map2 = _open_lilli_db(db_file)
    conn2 = LilliBrainConnection(pager2, catalog2, root_map2)
    try:
        rows = conn2.execute("SELECT id FROM items ORDER BY id").fetchall()
        ids = [r[0] for r in rows]
        assert "committed" in ids, "committed row must survive close"
        assert "uncommitted" not in ids, (
            "uncommitted row persisted after close() — close() committed instead of "
            "rolling back, breaking sqlite3 parity"
        )
    finally:
        conn2.close()

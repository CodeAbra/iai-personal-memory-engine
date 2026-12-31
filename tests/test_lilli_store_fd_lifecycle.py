from __future__ import annotations

import os
import tempfile

import pytest


def _fd_count() -> int:
    return len(os.listdir("/dev/fd"))


def _require_lilli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")


@pytest.mark.parametrize("n", [1, 10, 40])
def test_lilli_store_releases_all_fds_on_close(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    _require_lilli(monkeypatch)

    from iai_mcp.hippo import HippoDB  # noqa: PLC0415

    base = _fd_count()
    dirs = [tempfile.mkdtemp() for _ in range(n)]
    dbs = [HippoDB(d) for d in dirs]

    assert _fd_count() > base, "expected fds to increase while stores are open"

    for db in dbs:
        db.close()

    leaked = _fd_count() - base
    assert leaked == 0, (
        f"HippoDB.close() leaked {leaked} fd(s) across {n} store(s); "
        "the lilli engine must close the db and WAL file handles at close() time"
    )


def test_lilli_store_releases_fds_with_live_cursor_at_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_lilli(monkeypatch)

    from iai_mcp.hippo import HippoDB  # noqa: PLC0415

    n = 40
    base = _fd_count()
    dirs = [tempfile.mkdtemp() for _ in range(n)]
    dbs = [HippoDB(d) for d in dirs]

    cursors = [db._conn.cursor() for db in dbs]
    for db in dbs:
        db.close()

    for cur in cursors:
        cur.close()

    leaked = _fd_count() - base
    assert leaked == 0, (
        f"close with a live cursor leaked {leaked} fd(s) across {n} store(s); "
        "the last holder must release the db and WAL handles at close() time"
    )

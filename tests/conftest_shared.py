from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest

from iai_mcp.store import MemoryStore


def short_socket_path(prefix: str = "iai-sock-") -> Path:
    d = Path(tempfile.mkdtemp(prefix=prefix))
    return d / "d.sock"


@pytest.fixture()
def short_socket():
    d = Path(tempfile.mkdtemp(prefix="iai-sock-"))
    sock = d / "d.sock"
    yield sock
    shutil.rmtree(d, ignore_errors=True)


def make_tmp_store(tmp_path: Path) -> MemoryStore:
    store_root = tmp_path / "hippo"
    store_root.mkdir(parents=True, exist_ok=True)
    return MemoryStore(path=store_root)


def set_tmp_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "hippo"))
    monkeypatch.setenv("IAI_DAEMON_SOCKET_PATH", str(tmp_path / "test.sock"))


def retry_once_on_assertion(test_fn):
    import functools
    import sys as _sys

    @functools.wraps(test_fn)
    def wrapper(tmp_path, *args, **kwargs):
        last: AssertionError | None = None
        for attempt in (1, 2):
            sub = tmp_path / f"attempt{attempt}"
            sub.mkdir(exist_ok=True)
            try:
                return test_fn(sub, *args, **kwargs)
            except AssertionError as exc:
                last = exc
                if attempt == 2:
                    raise
                print(
                    f"perf bound missed on attempt 1 ({test_fn.__name__}): "
                    f"{exc} — retrying once on a fresh store",
                    file=_sys.stderr,
                )
        raise last

    return wrapper

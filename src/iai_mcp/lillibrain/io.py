from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

_DARWIN: bool = sys.platform == "darwin"


def _full_flush_disabled() -> bool:
    return os.environ.get("LILLI_FSYNC_MODE") == "fast"


def durable_fsync(fd: int) -> None:
    """Raises OSError on failure — callers must not silence this."""
    if _DARWIN and not _full_flush_disabled():
        try:
            ret = fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            if ret != 0:
                os.fsync(fd)
        except (AttributeError, OSError):
            os.fsync(fd)
    else:
        os.fsync(fd)


def durable_fdatasync(fd: int) -> None:
    """Raises OSError on failure — callers must not silence this."""
    if _DARWIN and not _full_flush_disabled():
        try:
            ret = fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            if ret != 0:
                os.fsync(fd)
        except (AttributeError, OSError):
            os.fsync(fd)
    else:
        _fdatasync = getattr(os, "fdatasync", None)
        if _fdatasync is not None:
            _fdatasync(fd)
        else:
            os.fsync(fd)


def fsync_directory(path: str | Path) -> None:
    """Some platforms (macOS) silently succeed on directory fsync without flushing; callers must also fsync the file itself when durability of the file content is required."""
    dir_path = str(path)
    dir_fd = os.open(dir_path, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)

from __future__ import annotations

try:
    from fcntl import LOCK_EX, LOCK_NB, LOCK_SH, LOCK_UN, flock  # noqa: F401

    SHARED_IS_EXCLUSIVE = False
except ImportError:
    import errno as _errno
    import msvcrt as _msvcrt
    import os as _os

    LOCK_SH = 0x1
    LOCK_EX = 0x2
    LOCK_NB = 0x4
    LOCK_UN = 0x8
    SHARED_IS_EXCLUSIVE = True

    def flock(fd: int, operation: int) -> None:
        _pos = _os.lseek(fd, 0, _os.SEEK_CUR)
        _os.lseek(fd, 0, _os.SEEK_SET)
        try:
            if operation & LOCK_UN:
                try:
                    _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
                return
            mode = _msvcrt.LK_NBLCK if operation & LOCK_NB else _msvcrt.LK_LOCK
            try:
                _msvcrt.locking(fd, mode, 1)
            except OSError as exc:
                raise OSError(_errno.EAGAIN, "lock held (msvcrt)") from exc
        finally:
            _os.lseek(fd, _pos, _os.SEEK_SET)

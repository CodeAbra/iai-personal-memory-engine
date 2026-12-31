from __future__ import annotations

import logging
import os
import random
import struct
from pathlib import Path
from typing import TYPE_CHECKING

from iai_mcp.lillibrain.constants import (
    PAGE_SIZE,
    WAL_FORMAT_VERSION,
    WAL_FRAME_HEADER_SIZE,
    WAL_FRAME_SIZE,
    WAL_HEADER_SIZE,
    WAL_MAGIC_BE,
)

from iai_mcp.lillibrain.io import durable_fsync  # noqa: E402

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    pass

_MASK: int = 0xFFFF_FFFF


def _wal_checksum(data: bytes, s0: int, s1: int) -> tuple[int, int]:
    assert len(data) % 8 == 0, "WAL checksum input must be a multiple of 8 bytes"
    offset = 0
    end = len(data)
    while offset < end:
        word0 = int.from_bytes(data[offset : offset + 4], "big")
        word1 = int.from_bytes(data[offset + 4 : offset + 8], "big")
        s0 = (s0 + word0 + s1) & _MASK
        s1 = (s1 + word1 + s0) & _MASK
        offset += 8
    return s0, s1


class WALWriter:
    """WALWriter itself is not thread-safe."""

    def __init__(self, db_path: str | Path, *, page_size: int = PAGE_SIZE) -> None:
        self._db_path = Path(db_path)
        self._page_size = page_size

        self._path: Path = self._db_path.parent / (self._db_path.name + "-wal")

        self._wal_fd: int = os.open(
            str(self._path), os.O_CREAT | os.O_RDWR, 0o600
        )
        os.chmod(str(self._path), 0o600)
        os.ftruncate(self._wal_fd, 0)

        self._salt1: int = random.randint(0, _MASK)
        self._salt2: int = random.randint(0, _MASK)
        self._checkpoint_seq: int = 0

        self._running_s0: int = 0
        self._running_s1: int = 0

        self._next_frame_offset: int = WAL_HEADER_SIZE

        self._wal_index: dict[int, int] = {}

        self._committed_frame_count: int = 0

        self._committed_s0: int = 0
        self._committed_s1: int = 0
        self._committed_next_frame_offset: int = WAL_HEADER_SIZE

        self._write_wal_header()

    def _write_wal_header(self) -> None:
        body = struct.pack(
            ">IIIIII",
            WAL_MAGIC_BE,
            WAL_FORMAT_VERSION,
            self._page_size,
            self._checkpoint_seq,
            self._salt1,
            self._salt2,
        )
        s0, s1 = _wal_checksum(body, 0, 0)
        header = body + struct.pack(">II", s0, s1)
        os.pwrite(self._wal_fd, header, 0)

        self._running_s0 = s0
        self._running_s1 = s1

        self._committed_s0 = s0
        self._committed_s1 = s1
        self._committed_next_frame_offset = WAL_HEADER_SIZE

    def _append_frame(
        self, page_no: int, page_data: bytes, db_size_after: int
    ) -> None:
        if len(page_data) != self._page_size:
            raise ValueError(
                f"page_data length {len(page_data)} != page_size {self._page_size}"
            )
        raw_header = struct.pack(
            ">IIII", page_no, db_size_after, self._salt1, self._salt2
        )
        new_s0, new_s1 = _wal_checksum(
            raw_header[:8] + page_data, self._running_s0, self._running_s1
        )
        full_header = raw_header + struct.pack(">II", new_s0, new_s1)
        os.pwrite(self._wal_fd, full_header + page_data, self._next_frame_offset)
        self._next_frame_offset += WAL_FRAME_SIZE
        self._running_s0 = new_s0
        self._running_s1 = new_s1

    def commit_transaction(
        self, dirty_pages: dict[int, bytes], db_size_after: int
    ) -> None:
        items = list(dirty_pages.items())
        if not items:
            return

        start_frame_idx = self._committed_frame_count
        for i, (page_no, page_data) in enumerate(items):
            is_last = i == len(items) - 1
            commit_size = db_size_after if is_last else 0
            self._append_frame(page_no, page_data, db_size_after=commit_size)

        durable_fsync(self._wal_fd)

        for idx, (page_no, _) in enumerate(items):
            self._wal_index[page_no] = start_frame_idx + idx

        self._committed_frame_count += len(items)

        self._committed_s0 = self._running_s0
        self._committed_s1 = self._running_s1
        self._committed_next_frame_offset = self._next_frame_offset

    def rollback(self) -> None:
        self._running_s0 = self._committed_s0
        self._running_s1 = self._committed_s1
        self._next_frame_offset = self._committed_next_frame_offset

    def read_page(self, page_no: int, db_fd: int) -> bytes:
        frame_idx = self._wal_index.get(page_no)
        if frame_idx is not None:
            frame_offset = WAL_HEADER_SIZE + frame_idx * WAL_FRAME_SIZE
            raw = os.pread(self._wal_fd, WAL_FRAME_SIZE, frame_offset)
            return raw[WAL_FRAME_HEADER_SIZE:]
        return os.pread(db_fd, self._page_size, (page_no - 1) * self._page_size)

    def checkpoint(self, db_fd: int) -> None:
        if not self._wal_index:
            return

        durable_fsync(self._wal_fd)

        for page_no, frame_idx in self._wal_index.items():
            frame_offset = WAL_HEADER_SIZE + frame_idx * WAL_FRAME_SIZE
            raw = os.pread(self._wal_fd, WAL_FRAME_SIZE, frame_offset)
            page_data = raw[WAL_FRAME_HEADER_SIZE:]
            os.pwrite(db_fd, page_data, (page_no - 1) * self._page_size)

        durable_fsync(db_fd)

        self._checkpoint_seq += 1
        self._salt2 = random.randint(0, _MASK)

        os.ftruncate(self._wal_fd, WAL_HEADER_SIZE)

        self._write_wal_header()

        self._wal_index.clear()
        self._committed_frame_count = 0
        self._next_frame_offset = WAL_HEADER_SIZE

    def close(self) -> None:
        try:
            os.close(self._wal_fd)
        except OSError:
            pass


def recover_wal_on_open(
    db_path: Path | str,
    wal_path: Path | str,
    page_size: int,
) -> None:
    db_path = Path(db_path)
    wal_path = Path(wal_path)

    if not wal_path.exists():
        return

    try:
        wal_fd = os.open(str(wal_path), os.O_RDONLY)
    except OSError as exc:
        logger.warning(
            "WAL recovery could not open sidecar %s; committed frames not "
            "replayed this open: %s",
            wal_path,
            exc,
        )
        return

    try:
        raw_header = os.pread(wal_fd, WAL_HEADER_SIZE, 0)
        if len(raw_header) < WAL_HEADER_SIZE:
            wal_path.unlink(missing_ok=True)
            return

        magic, _ver, hdr_pgsz, _chk_seq, hdr_salt1, hdr_salt2, hdr_s0, hdr_s1 = (
            struct.unpack(">IIIIIIII", raw_header)
        )
        if magic != WAL_MAGIC_BE:
            wal_path.unlink(missing_ok=True)
            return
        if hdr_pgsz != page_size:
            wal_path.unlink(missing_ok=True)
            return

        computed_s0, computed_s1 = _wal_checksum(raw_header[:24], 0, 0)
        if (computed_s0, computed_s1) != (hdr_s0, hdr_s1):
            wal_path.unlink(missing_ok=True)
            return

        running_s0, running_s1 = hdr_s0, hdr_s1

        pending: dict[int, bytes] = {}
        committed: dict[int, bytes] = {}

        read_offset = WAL_HEADER_SIZE
        while True:
            fh_raw = os.pread(wal_fd, WAL_FRAME_HEADER_SIZE, read_offset)
            if len(fh_raw) < WAL_FRAME_HEADER_SIZE:
                break

            page_data = os.pread(wal_fd, page_size, read_offset + WAL_FRAME_HEADER_SIZE)
            if len(page_data) < page_size:
                break

            page_no, db_size_after, f_salt1, f_salt2, f_s0, f_s1 = (
                struct.unpack(">IIIIII", fh_raw)
            )

            if (f_salt1, f_salt2) != (hdr_salt1, hdr_salt2):
                break

            new_s0, new_s1 = _wal_checksum(fh_raw[:8] + page_data, running_s0, running_s1)
            if (new_s0, new_s1) != (f_s0, f_s1):
                break

            running_s0, running_s1 = new_s0, new_s1
            pending[page_no] = page_data
            read_offset += WAL_FRAME_SIZE

            if db_size_after > 0:
                committed.update(pending)
                pending = {}

    finally:
        try:
            os.close(wal_fd)
        except OSError:
            pass

    if committed:
        db_fd = os.open(str(db_path), os.O_RDWR)
        try:
            for page_no, page_bytes in committed.items():
                os.pwrite(db_fd, page_bytes, (page_no - 1) * page_size)
            durable_fsync(db_fd)
        finally:
            try:
                os.close(db_fd)
            except OSError:
                pass

    wal_path.unlink(missing_ok=True)

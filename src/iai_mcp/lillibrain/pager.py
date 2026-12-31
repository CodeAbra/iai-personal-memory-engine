from __future__ import annotations

import errno
import logging
import mmap
import os
import struct
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING

from iai_mcp.lillibrain.constants import (
    DB_MAGIC,
    HDR_DB_SIZE_OFFSET,
    HDR_FIRST_FREELIST_OFFSET,
    HDR_FREELIST_COUNT_OFFSET,
    HDR_MAGIC_OFFSET,
    HDR_PAGE_SIZE_OFFSET,
    HDR_READ_VERSION_OFFSET,
    HDR_WRITE_VERSION_OFFSET,
    HEADER_SIZE,
    PAGE_SIZE,
    WAL_AUTOCHECKPOINT_FRAMES,
    WAL_WRITE_VERSION,
)
from iai_mcp.lillibrain.btree.page import write_leaf_header
from iai_mcp.lillibrain.io import durable_fsync, fsync_directory

if TYPE_CHECKING:
    from iai_mcp.lillibrain.wal import WALWriter

logger = logging.getLogger(__name__)


_JOURNAL_MAGIC = b"LILLI-JRNL\x00\x00"
_JOURNAL_HEADER_SIZE = 16
_JOURNAL_PAGE_RECORD_SIZE = 4


_HDR_FIELDS: dict[str, tuple[int, int, str]] = {
    "page_size":            (HDR_PAGE_SIZE_OFFSET,        2, ">H"),
    "write_version":        (HDR_WRITE_VERSION_OFFSET,    1, ">B"),
    "read_version":         (HDR_READ_VERSION_OFFSET,     1, ">B"),
    "db_size":              (HDR_DB_SIZE_OFFSET,          4, ">I"),
    "first_freelist_trunk": (HDR_FIRST_FREELIST_OFFSET,   4, ">I"),
    "freelist_count":       (HDR_FREELIST_COUNT_OFFSET,   4, ">I"),
}


class Journal:
    def __init__(self, journal_path: Path, fd: int) -> None:
        self._path = journal_path
        self._fd = fd
        self._page_count: int = 0
        self._journaled: set[int] = set()
        self._pending: list[tuple[int, bytes]] = []

        header = _JOURNAL_MAGIC + struct.pack(">I", 0)
        os.pwrite(self._fd, header, 0)

    def record_before_image(self, page_no: int, data: bytes | bytearray) -> None:
        if page_no in self._journaled:
            return
        self._journaled.add(page_no)
        self._pending.append((page_no, bytes(data)))
        self._page_count += 1

    def flush_pending(self) -> None:
        if not self._pending:
            return
        page_size = len(self._pending[0][1])
        record_size = 4 + page_size
        buf = bytearray(len(self._pending) * record_size)
        offset = 0
        for page_no, data in self._pending:
            struct.pack_into(">I", buf, offset, page_no)
            offset += 4
            buf[offset : offset + len(data)] = data
            offset += len(data)
        os.pwrite(self._fd, bytes(buf), _JOURNAL_HEADER_SIZE)
        self._pending.clear()

    @property
    def fd(self) -> int:
        return self._fd

    @property
    def page_count(self) -> int:
        return self._page_count


class Pager:
    """Not thread-safe: the caller must serialise access across threads."""

    def __init__(
        self,
        path: str | Path,
        *,
        page_size: int = PAGE_SIZE,
        use_mapped_reads: bool | None = None,
        max_cached_pages: int | None = None,
    ) -> None:
        self._path = Path(path)
        self._page_size = page_size
        self._page_cache: OrderedDict[int, bytearray] = OrderedDict()
        self._dirty: set[int] = set()
        self._pinned: set[int] = {1}
        self._max_cached_pages: int | None = max_cached_pages
        self._write_lock: threading.RLock = threading.RLock()
        self._closed: bool = False
        self._journal: Journal | None = None

        self._wal_mode: bool = False
        self._wal: WALWriter | None = None

        self.root_page_no: int = 2

        if use_mapped_reads is None:
            use_mapped_reads = os.getenv("LILLI_MMAP_READS", "").lower() in ("1", "true", "yes")
        self._use_mmap: bool = use_mapped_reads
        self._mmap: mmap.mmap | None = None

        raw_fd = os.open(str(self._path), os.O_CREAT | os.O_RDWR, 0o600)
        os.chmod(str(self._path), 0o600)
        self._db_fd: int = raw_fd

        existing_size = os.fstat(self._db_fd).st_size

        if existing_size == 0:
            self._init_fresh_file()
            if self._use_mmap:
                self._refresh_mmap()
        else:
            hdr_peek = os.pread(self._db_fd, HDR_PAGE_SIZE_OFFSET + 2, 0)
            if len(hdr_peek) >= HDR_PAGE_SIZE_OFFSET + 2:
                on_disk_ps = struct.unpack_from(">H", hdr_peek, HDR_PAGE_SIZE_OFFSET)[0]
                if on_disk_ps >= 512:
                    self._page_size = on_disk_ps
            self._recover_if_needed()
            if self._use_mmap:
                self._refresh_mmap()
            self._load_page_from_disk(1)

        logger.debug("Pager opened: %s (page_size=%d)", self._path, self._page_size)

    @property
    def page_cache(self) -> "OrderedDict[int, bytearray]":
        return self._page_cache

    @property
    def pinned(self) -> set[int]:
        return self._pinned

    def set_max_cached_pages(self, n: int | None) -> None:
        self._max_cached_pages = n
        self._evict_if_over_budget()

    def _touch(self, page_no: int) -> None:
        if page_no in self._page_cache:
            self._page_cache.move_to_end(page_no)

    def _evict_if_over_budget(self) -> None:
        if self._max_cached_pages is None:
            return
        if len(self._page_cache) <= self._max_cached_pages:
            return
        to_evict: list[int] = []
        target = self._max_cached_pages
        for page_no in self._page_cache:
            if len(self._page_cache) - len(to_evict) <= target:
                break
            if page_no in self._dirty or page_no in self._pinned:
                continue
            to_evict.append(page_no)
        for page_no in to_evict:
            self._page_cache.pop(page_no, None)

    @property
    def dirty(self) -> set[int]:
        return self._dirty

    @property
    def _journal_fd(self) -> int | None:
        return self._journal.fd if self._journal is not None else None

    @property
    def mmap_active(self) -> bool:
        return self._use_mmap and self._mmap is not None

    def _init_fresh_file(self) -> None:
        page = bytearray(self._page_size)

        page[HDR_MAGIC_OFFSET : HDR_MAGIC_OFFSET + len(DB_MAGIC)] = DB_MAGIC

        struct.pack_into(">H", page, HDR_PAGE_SIZE_OFFSET, self._page_size)

        struct.pack_into(">B", page, HDR_WRITE_VERSION_OFFSET, 1)

        struct.pack_into(">B", page, HDR_READ_VERSION_OFFSET, 1)

        struct.pack_into(">I", page, HDR_DB_SIZE_OFFSET, 2)

        os.pwrite(self._db_fd, bytes(page), 0)

        root_page = bytearray(self._page_size)
        write_leaf_header(root_page, num_cells=0, cell_content_start=self._page_size)
        os.pwrite(self._db_fd, bytes(root_page), self._page_size)

        durable_fsync(self._db_fd)

        self._page_cache[1] = page
        self._page_cache[2] = root_page

    def _load_page_from_disk(self, page_no: int) -> bytearray:
        offset = (page_no - 1) * self._page_size
        raw = os.pread(self._db_fd, self._page_size, offset)
        buf = bytearray(self._page_size)
        buf[: len(raw)] = raw
        self._page_cache[page_no] = buf
        self._touch(page_no)
        self._evict_if_over_budget()
        return buf

    def _refresh_mmap(self) -> None:
        if not self._use_mmap:
            return
        file_size = os.fstat(self._db_fd).st_size
        if file_size == 0:
            self._mmap = None
            return
        # Callers must not rely on stale views being valid after a remap.
        self._mmap = mmap.mmap(self._db_fd, 0, access=mmap.ACCESS_READ)

    def _close_mmap(self) -> None:
        if self._mmap is not None:
            try:
                self._mmap.close()
            except (OSError, BufferError):
                pass
            self._mmap = None

    def enable_wal_mode(self) -> None:
        if self._wal_mode:
            return

        from iai_mcp.lillibrain.wal import WALWriter  # noqa: PLC0415

        self._wal = WALWriter(self._path, page_size=self._page_size)
        self._wal_mode = True

        page1 = self._writable_cache_page(1)
        struct.pack_into(">B", page1, HDR_WRITE_VERSION_OFFSET, WAL_WRITE_VERSION)
        struct.pack_into(">B", page1, HDR_READ_VERSION_OFFSET, WAL_WRITE_VERSION)
        self._dirty.add(1)

        os.pwrite(self._db_fd, bytes(page1), 0)
        durable_fsync(self._db_fd)

    def _recover_if_needed(self) -> None:
        version_raw = os.pread(self._db_fd, 1, HDR_WRITE_VERSION_OFFSET)
        if len(version_raw) == 1 and version_raw[0] == WAL_WRITE_VERSION:
            wal_sidecar = self._path.parent / (self._path.name + "-wal")
            if wal_sidecar.exists():
                from iai_mcp.lillibrain.wal import recover_wal_on_open  # noqa: PLC0415
                recover_wal_on_open(self._path, wal_sidecar, self._page_size)
            return

        journal_path = self._journal_path()
        if not journal_path.exists():
            return

        try:
            journal_data = journal_path.read_bytes()
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                return
            logger.warning(
                "rollback journal unreadable, interrupted transaction NOT rolled "
                "back: %s: %s",
                journal_path,
                exc,
            )
            return

        if len(journal_data) < _JOURNAL_HEADER_SIZE:
            journal_path.unlink(missing_ok=True)
            return

        magic = journal_data[:12]
        if magic != _JOURNAL_MAGIC:
            journal_path.unlink(missing_ok=True)
            return

        (page_count,) = struct.unpack_from(">I", journal_data, 12)

        if page_count == 0:
            logger.debug("Discarding uncommitted journal (page_count=0): %s", journal_path)
            journal_path.unlink(missing_ok=True)
            return

        logger.debug("Recovering %d pages from journal: %s", page_count, journal_path)
        pos = _JOURNAL_HEADER_SIZE
        for _ in range(page_count):
            if pos + 4 + self._page_size > len(journal_data):
                break
            (page_no,) = struct.unpack_from(">I", journal_data, pos)
            pos += 4
            page_data = journal_data[pos : pos + self._page_size]
            pos += self._page_size
            file_offset = (page_no - 1) * self._page_size
            os.pwrite(self._db_fd, bytes(page_data), file_offset)

        durable_fsync(self._db_fd)

        journal_path.unlink(missing_ok=True)

    def read_page(self, page_no: int) -> bytearray | memoryview:
        """Callers must not hold a view across a write transaction boundary."""
        if self._closed:
            raise RuntimeError("Pager is closed")

        if page_no in self._dirty:
            if page_no in self._page_cache:
                self._touch(page_no)
                return self._page_cache[page_no]
            return self._load_page_from_disk(page_no)

        if self._wal_mode and self._wal is not None:
            page_bytes = self._wal.read_page(page_no, self._db_fd)
            buf = bytearray(self._page_size)
            buf[: len(page_bytes)] = page_bytes
            self._page_cache[page_no] = buf
            self._touch(page_no)
            self._evict_if_over_budget()
            return buf

        if page_no in self._page_cache:
            self._touch(page_no)
            return self._page_cache[page_no]

        if self._use_mmap and self._mmap is not None:
            start = (page_no - 1) * self._page_size
            end = start + self._page_size
            if end <= len(self._mmap):
                return memoryview(self._mmap)[start:end]

        return self._load_page_from_disk(page_no)

    def write_page(self, page_no: int, data: bytes | bytearray) -> None:
        if self._closed:
            raise RuntimeError("Pager is closed")
        if len(data) != self._page_size:
            raise ValueError(
                f"write_page: data length {len(data)} != page_size {self._page_size}"
            )
        with self._write_lock:
            if self._journal is not None and page_no not in self._journal._journaled:
                if page_no not in self._dirty and page_no in self._page_cache:
                    before: bytes = bytes(self._page_cache[page_no])
                elif page_no not in self._page_cache:
                    file_offset = (page_no - 1) * self._page_size
                    raw = os.pread(self._db_fd, self._page_size, file_offset)
                    before = raw.ljust(self._page_size, b"\x00")
                else:
                    before = bytes(self._page_cache[page_no])
                self._journal.record_before_image(page_no, before)
            self._page_cache[page_no] = bytearray(data)
            self._dirty.add(page_no)

    def extend_file(self) -> int:
        if self._closed:
            raise RuntimeError("Pager is closed")
        with self._write_lock:
            current_size = self.read_db_header_field("db_size")
            new_page_no = current_size + 1
            self._page_cache[new_page_no] = bytearray(self._page_size)
            self._dirty.add(new_page_no)
            self.update_db_header("db_size", new_page_no)
            return new_page_no

    def _writable_cache_page(self, page_no: int) -> bytearray:
        if page_no not in self._page_cache:
            return self._load_page_from_disk(page_no)
        return self._page_cache[page_no]

    def read_db_header_field(self, name: str) -> int:
        if name not in _HDR_FIELDS:
            raise KeyError(f"Unknown header field: {name!r}")
        offset, _width, fmt = _HDR_FIELDS[name]
        page = self.read_page(1)
        (value,) = struct.unpack_from(fmt, page, offset)
        return value

    def update_db_header(self, name: str, value: int) -> None:
        if name not in _HDR_FIELDS:
            raise KeyError(f"Unknown header field: {name!r}")
        offset, _width, fmt = _HDR_FIELDS[name]
        with self._write_lock:
            page = self._writable_cache_page(1)
            if self._journal is not None and 1 not in self._journal._journaled:
                self._journal.record_before_image(1, bytes(page))
            struct.pack_into(fmt, page, offset, value)
            self._dirty.add(1)

    def _journal_path(self) -> Path:
        return self._path.parent / (self._path.name + ".journal")

    def begin_write(self) -> Journal | None:
        if self._closed:
            raise RuntimeError("Pager is closed")

        if len(self._pinned) > 1:
            self._pinned = {1}

        if self._wal_mode:
            return None

        if self._journal is not None:
            raise RuntimeError("A write transaction is already in progress")

        journal_path = self._journal_path()
        j_fd = os.open(str(journal_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        os.chmod(str(journal_path), 0o600)
        self._journal = Journal(journal_path, j_fd)
        return self._journal

    def commit(self) -> None:
        if self._closed:
            raise RuntimeError("Pager is closed")

        if self._wal_mode and self._wal is not None:
            with self._write_lock:
                if self._dirty:
                    dirty_pages = {
                        pn: bytes(self._page_cache[pn]) for pn in self._dirty
                    }
                    db_size = self.read_db_header_field("db_size")
                    self._wal.commit_transaction(dirty_pages, db_size_after=db_size)
                    if self._wal._committed_frame_count >= WAL_AUTOCHECKPOINT_FRAMES:
                        self._wal.checkpoint(self._db_fd)
                        self._load_page_from_disk(1)
                        if self._use_mmap:
                            self._refresh_mmap()
                self._dirty.clear()
            return

        if self._journal is None:
            raise RuntimeError("No write transaction in progress")

        j = self._journal
        j_fd = j.fd

        with self._write_lock:
            j.flush_pending()

            durable_fsync(j_fd)

            count_data = struct.pack(">I", j.page_count)
            os.pwrite(j_fd, count_data, 12)

            durable_fsync(j_fd)

            for page_no in self._dirty:
                page_data = self._page_cache[page_no]
                file_offset = (page_no - 1) * self._page_size
                os.pwrite(self._db_fd, bytes(page_data), file_offset)

            durable_fsync(self._db_fd)

            if self._use_mmap:
                self._refresh_mmap()
                # Pages NOT in _dirty (e.g. rollback-restored before-images) are
                # left in place — they must remain authoritative until the next
                # transaction.
                for pn in self._dirty:
                    self._page_cache.pop(pn, None)

            journal_path = self._journal_path()
            os.close(j_fd)
            journal_path.unlink(missing_ok=True)

            fsync_directory(self._path.parent)

            self._journal = None
            self._dirty.clear()

    def rollback(self) -> None:
        if self._closed:
            raise RuntimeError("Pager is closed")

        if self._wal_mode and self._wal is not None:
            self._wal.rollback()
            self._dirty.clear()
            return

        if self._journal is None:
            raise RuntimeError("No write transaction in progress")

        j = self._journal
        j_fd = j.fd
        journal_path = self._journal_path()

        # A restored before-image is authoritative and must NOT be served from disk/WAL
        # afterward — pin it so the LRU never evicts it.
        for page_no, data in j._pending:
            self._page_cache[page_no] = bytearray(data)
            self._pinned.add(page_no)

        if not j._pending:
            try:
                journal_data = os.pread(
                    j_fd,
                    _JOURNAL_HEADER_SIZE + j.page_count * (4 + self._page_size),
                    0,
                )
            except OSError:
                journal_data = b""

            pos = _JOURNAL_HEADER_SIZE
            for _ in range(j.page_count):
                if pos + 4 + self._page_size > len(journal_data):
                    break
                (page_no,) = struct.unpack_from(">I", journal_data, pos)
                pos += 4
                page_bytes = journal_data[pos : pos + self._page_size]
                pos += self._page_size
                self._page_cache[page_no] = bytearray(page_bytes)
                self._pinned.add(page_no)

        os.close(j_fd)
        journal_path.unlink(missing_ok=True)
        self._journal = None
        self._dirty.clear()

    def checkpoint_wal(self) -> None:
        if not self._wal_mode or self._wal is None:
            return
        self._wal.checkpoint(self._db_fd)
        self._load_page_from_disk(1)
        if self._use_mmap:
            self._refresh_mmap()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._journal is not None:
            try:
                os.close(self._journal.fd)
            except OSError:
                pass
            self._journal = None

        if self._wal is not None:
            try:
                if self._wal._committed_frame_count > 0:
                    self._wal.checkpoint(self._db_fd)
            except OSError:
                pass
            try:
                self._wal.close()
            except OSError:
                pass
            self._wal = None

        self._close_mmap()

        try:
            os.close(self._db_fd)
        except OSError:
            pass

        self._page_cache.clear()
        self._dirty.clear()
        self._pinned.clear()
        logger.debug("Pager closed: %s", self._path)

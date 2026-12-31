"""The caller must hold an open write transaction (pager.begin_write()) for any insert that may split."""
from __future__ import annotations

import bisect
import logging
import struct
from typing import TYPE_CHECKING

from iai_mcp.lillibrain.btree.page import (
    get_next_leaf,
    page_type,
    read_all_leaf_cells,
    read_interior_header,
    read_interior_node,
    read_leaf_header,
    write_leaf_cells,
    write_leaf_header,
)
from iai_mcp.lillibrain.constants import (
    INTERIOR_HEADER_SIZE,
    LEAF_HEADER_SIZE,
    LEAF_MAX_CELLS,
    OVERFLOW_THRESHOLD,
    PAGE_INTERIOR_TABLE,
    PAGE_LEAF_TABLE,
    PAGE_SIZE,
)
from iai_mcp.lillibrain.record import decode_record_views, decode_varint, encode_varint

if TYPE_CHECKING:
    from iai_mcp.lillibrain.pager import Pager

logger = logging.getLogger(__name__)


_LEAF_PTR_ARRAY_START: int = LEAF_HEADER_SIZE + 4

_SMALL_CAP_SENTINEL: int = 9999


def _on_page_cell_size(k: int, declared_len: int) -> int:
    """The declared_len varint is always sized from the actual declared length, not from the on-page payload bytes, so len(returned_payload) must not be used for sizing."""
    payload_bytes = 4 if declared_len > OVERFLOW_THRESHOLD else declared_len
    return len(encode_varint(k)) + len(encode_varint(declared_len)) + payload_bytes


def _leaf_has_room_for(
    mv: memoryview,
    num_cells: int,
    exclude_idx: int | None,
    new_key: int,
    new_value: bytes,
) -> bool:
    existing_bytes = 0
    kept = 0
    for i in range(num_cells):
        if i == exclude_idx:
            continue
        (ptr,) = struct.unpack_from(">H", mv, _LEAF_PTR_ARRAY_START + i * 2)
        k, kn = decode_varint(mv, ptr)
        declared_len, _vn = decode_varint(mv, ptr + kn)
        existing_bytes += _on_page_cell_size(k, declared_len)
        kept += 1

    new_cell_bytes = _on_page_cell_size(new_key, len(new_value))

    n_total = kept + 1
    ptr_area = _LEAF_PTR_ARRAY_START + n_total * 2
    return ptr_area + existing_bytes + new_cell_bytes <= PAGE_SIZE


def _leaf_used_bytes(mv: memoryview, num_cells: int) -> int:
    used = _LEAF_PTR_ARRAY_START + num_cells * 2
    for i in range(num_cells):
        (ptr,) = struct.unpack_from(">H", mv, _LEAF_PTR_ARRAY_START + i * 2)
        k, kn = decode_varint(mv, ptr)
        declared_len, _vn = decode_varint(mv, ptr + kn)
        used += _on_page_cell_size(k, declared_len)
    return used


def _leaf_underflows(mv: memoryview, num_cells: int) -> bool:
    if num_cells == 0:
        return True
    return _leaf_used_bytes(mv, num_cells) < PAGE_SIZE // 2


def _interior_has_room_for(keys: list[int], new_key: int, page_size: int) -> bool:
    from iai_mcp.lillibrain.record import encode_varint  # noqa: PLC0415

    all_keys = list(keys) + [new_key]
    n = len(all_keys)
    ptr_area = INTERIOR_HEADER_SIZE + n * 2
    cell_bytes = sum(4 + len(encode_varint(k)) for k in all_keys)
    return ptr_area + cell_bytes <= page_size


def _raw_cell_bytes(mv: memoryview, cell_idx: int, num_cells: int) -> bytes:
    (ptr,) = struct.unpack_from(">H", mv, _LEAF_PTR_ARRAY_START + cell_idx * 2)
    _k, kn = decode_varint(mv, ptr)
    pl, vn = decode_varint(mv, ptr + kn)
    cell_len = kn + vn + (4 if pl > OVERFLOW_THRESHOLD else pl)
    return bytes(mv[ptr : ptr + cell_len])


def _raw_copy_leaf_excluding(
    mv: memoryview, num_cells: int, exclude_idx: int, sibling_link: int
) -> bytearray:
    from iai_mcp.lillibrain.btree.page import write_leaf_header as _wlh  # noqa: PLC0415
    from iai_mcp.lillibrain.constants import OVERFLOW_THRESHOLD as _OT  # noqa: PLC0415

    new_page = bytearray(PAGE_SIZE)
    write_pos = PAGE_SIZE
    ptrs: list[int] = []
    for i in range(num_cells):
        if i == exclude_idx:
            continue
        raw = _raw_cell_bytes(mv, i, num_cells)
        write_pos -= len(raw)
        new_page[write_pos : write_pos + len(raw)] = raw
        ptrs.append(write_pos)
    for j, p in enumerate(ptrs):
        struct.pack_into(">H", new_page, _LEAF_PTR_ARRAY_START + j * 2, p)
    ccs = write_pos if ptrs else PAGE_SIZE
    _wlh(new_page, num_cells=len(ptrs), cell_content_start=ccs)
    struct.pack_into(">I", new_page, 8, sibling_link)
    return new_page


def _write_leaf_replacing_one(
    pager: object,
    journal: object,
    page_no: int,
    mv: memoryview,
    num_cells: int,
    replace_idx: int,
    new_key: int,
    new_value: bytes,
    sibling_link: int,
) -> None:
    from iai_mcp.lillibrain.btree.overflow import alloc_overflow_chain as _aoc  # noqa: PLC0415
    from iai_mcp.lillibrain.btree.page import write_leaf_header as _wlh  # noqa: PLC0415

    key_enc = encode_varint(new_key)
    if len(new_value) > OVERFLOW_THRESHOLD:
        first_ovf = _aoc(pager, journal, new_value)  # type: ignore[arg-type]
        new_cell = key_enc + encode_varint(len(new_value)) + struct.pack(">I", first_ovf)
    else:
        new_cell = key_enc + encode_varint(len(new_value)) + new_value

    raw_cells: list[bytes] = []
    for i in range(num_cells):
        if i == replace_idx:
            raw_cells.append(new_cell)
        else:
            raw_cells.append(_raw_cell_bytes(mv, i, num_cells))

    new_page = bytearray(PAGE_SIZE)
    write_pos = PAGE_SIZE
    ptrs: list[int] = []
    for raw in raw_cells:
        write_pos -= len(raw)
        new_page[write_pos : write_pos + len(raw)] = raw
        ptrs.append(write_pos)
    for j, p in enumerate(ptrs):
        struct.pack_into(">H", new_page, _LEAF_PTR_ARRAY_START + j * 2, p)
    ccs = write_pos if ptrs else PAGE_SIZE
    _wlh(new_page, num_cells=len(ptrs), cell_content_start=ccs)
    struct.pack_into(">I", new_page, 8, sibling_link)
    pager.write_page(page_no, new_page)  # type: ignore[attr-defined]


def _write_leaf_inserting_one(
    pager: object,
    journal: object,
    page_no: int,
    mv: memoryview,
    num_cells: int,
    insert_idx: int,
    new_key: int,
    new_value: bytes,
    sibling_link: int,
) -> None:
    from iai_mcp.lillibrain.btree.overflow import alloc_overflow_chain as _aoc  # noqa: PLC0415
    from iai_mcp.lillibrain.btree.page import write_leaf_header as _wlh  # noqa: PLC0415

    key_enc = encode_varint(new_key)
    if len(new_value) > OVERFLOW_THRESHOLD:
        first_ovf = _aoc(pager, journal, new_value)  # type: ignore[arg-type]
        new_cell = key_enc + encode_varint(len(new_value)) + struct.pack(">I", first_ovf)
    else:
        new_cell = key_enc + encode_varint(len(new_value)) + new_value

    raw_cells: list[bytes] = []
    for i in range(num_cells):
        raw_cells.append(_raw_cell_bytes(mv, i, num_cells))
    raw_cells.insert(insert_idx, new_cell)

    new_page = bytearray(PAGE_SIZE)
    write_pos = PAGE_SIZE
    ptrs: list[int] = []
    for raw in raw_cells:
        write_pos -= len(raw)
        new_page[write_pos : write_pos + len(raw)] = raw
        ptrs.append(write_pos)
    for j, p in enumerate(ptrs):
        struct.pack_into(">H", new_page, _LEAF_PTR_ARRAY_START + j * 2, p)
    ccs = write_pos if ptrs else PAGE_SIZE
    _wlh(new_page, num_cells=len(ptrs), cell_content_start=ccs)
    struct.pack_into(">I", new_page, 8, sibling_link)
    pager.write_page(page_no, new_page)  # type: ignore[attr-defined]


class NeedsSplit(Exception):
    def __init__(self, leaf_page_no: int, path_stack: list[tuple[int, int]]) -> None:
        self.leaf_page_no = leaf_page_no
        self.path_stack = path_stack
        super().__init__(
            f"leaf page {leaf_page_no} is full (NeedsSplit); split required before insert"
        )


class BtreeCursor:
    def __init__(self, pager: Pager, root_page_no: int) -> None:
        self._pager = pager
        self._root_page_no = root_page_no

        self._path_stack: list[tuple[int, int]] = []

        self._scan_page_no: int | None = None
        self._scan_cell_idx: int = 0
        self._scan_cells: list[tuple[int, bytes]] = []

    def move_to(self, key: int) -> tuple[int, int]:
        self._path_stack = []
        page_no = self._root_page_no

        while True:
            page_data = self._pager.read_page(page_no)
            mv = memoryview(page_data)
            ptype = page_type(mv)

            if ptype == PAGE_LEAF_TABLE:
                cells = read_all_leaf_cells(mv)
                keys = [c[0] for c in cells]
                idx = bisect.bisect_left(keys, key)
                return page_no, idx

            keys, children = read_interior_node(mv)
            child_idx = bisect.bisect_right(keys, key)
            self._path_stack.append((page_no, child_idx))
            page_no = children[child_idx]

    def _leftmost_leaf(self) -> int:
        page_no = self._root_page_no
        while True:
            page_data = self._pager.read_page(page_no)
            mv = memoryview(page_data)
            ptype = page_type(mv)
            if ptype == PAGE_LEAF_TABLE:
                return page_no
            _keys, children = read_interior_node(mv)
            page_no = children[0]

    def max_key(self) -> int | None:
        page_no = self._root_page_no
        while True:
            page_data = self._pager.read_page(page_no)
            mv = memoryview(page_data)
            if page_type(mv) == PAGE_LEAF_TABLE:
                num_cells, _ccs, _fb, _frag = read_leaf_header(mv)
                if num_cells == 0:
                    return None
                (ptr,) = struct.unpack_from(
                    ">H", mv, _LEAF_PTR_ARRAY_START + (num_cells - 1) * 2
                )
                key, _n = decode_varint(mv, ptr)
                return key
            _num_cells, _ccs, rightmost = read_interior_header(mv)
            page_no = rightmost

    def path_stack(self) -> list[tuple[int, int]]:
        return list(self._path_stack)

    def insert(self, key: int, value: bytes) -> None:
        """The caller must hold an open write transaction (pager.begin_write()) before any insert that may trigger a split — the journal is required for freelist alloc."""
        leaf_page_no, insert_idx = self.move_to(key)
        page_data = self._pager.read_page(leaf_page_no)
        mv = memoryview(page_data)
        cells = read_all_leaf_cells(mv)

        if insert_idx < len(cells) and cells[insert_idx][0] == key:
            (old_cell_ptr,) = struct.unpack_from(">H", mv, _LEAF_PTR_ARRAY_START + insert_idx * 2)
            _old_key, _okn = decode_varint(mv, old_cell_ptr)
            old_payload_len, _ovn = decode_varint(mv, old_cell_ptr + _okn)

            if old_payload_len > OVERFLOW_THRESHOLD:
                _ovf_offset = old_cell_ptr + _okn + _ovn
                (old_first_ovf,) = struct.unpack_from(">I", mv, _ovf_offset)
                from iai_mcp.lillibrain.btree.overflow import free_overflow_chain as _foc  # noqa: PLC0415
                _foc(self._pager, self._pager._journal, old_first_ovf)

            if _leaf_has_room_for(mv, len(cells), insert_idx, key, value):
                sibling = struct.unpack_from(">I", page_data, 8)[0]
                _write_leaf_replacing_one(
                    self._pager, self._pager._journal, leaf_page_no,
                    mv, len(cells), insert_idx, key, value, sibling
                )
                logger.debug(
                    "BtreeCursor.insert (replace): key=%d leaf=%d", key, leaf_page_no
                )
                return
            if self._pager._journal is None and not self._pager._wal_mode:
                raise RuntimeError(
                    "BtreeCursor.insert (replace-grow): no write transaction open"
                )
            sibling_link = struct.unpack_from(">I", page_data, 8)[0]
            slimmed_page = _raw_copy_leaf_excluding(mv, len(cells), insert_idx, sibling_link)
            self._pager.write_page(leaf_page_no, slimmed_page)
            page_data = slimmed_page
            mv = memoryview(page_data)
            cells = read_all_leaf_cells(mv)

        if _leaf_has_room_for(mv, len(cells), None, key, value) and len(cells) < LEAF_MAX_CELLS:
            sibling = struct.unpack_from(">I", page_data, 8)[0]
            _write_leaf_inserting_one(
                self._pager, self._pager._journal, leaf_page_no,
                mv, len(cells), insert_idx, key, value, sibling
            )
            logger.debug(
                "BtreeCursor.insert: key=%d leaf=%d cells=%d", key, leaf_page_no, len(cells) + 1
            )
            return

        if self._pager._journal is None and not self._pager._wal_mode:
            raise RuntimeError(
                "BtreeCursor.insert: leaf is full but no write transaction is open; "
                "call pager.begin_write() before inserting when splits may occur"
            )
        journal = self._pager._journal

        from iai_mcp.lillibrain.btree.split import leaf_split_and_insert
        leaf_split_and_insert(
            self._pager,
            journal,
            list(self._path_stack),
            leaf_page_no,
            key,
            value,
        )
        logger.debug(
            "BtreeCursor.insert (split): key=%d leaf=%d", key, leaf_page_no
        )

    def next(self) -> tuple[int, bytes] | None:
        if self._scan_page_no is None:
            self._scan_page_no = self._leftmost_leaf()
            self._scan_cells = read_all_leaf_cells(
                memoryview(self._pager.read_page(self._scan_page_no)),
                pager=self._pager,
            )
            self._scan_cell_idx = 0

        while True:
            if self._scan_cell_idx < len(self._scan_cells):
                cell = self._scan_cells[self._scan_cell_idx]
                self._scan_cell_idx += 1
                return cell

            sibling = get_next_leaf(self._pager, self._scan_page_no)
            if sibling == 0:
                self._scan_page_no = None
                return None

            self._scan_page_no = sibling
            self._scan_cells = read_all_leaf_cells(
                memoryview(self._pager.read_page(sibling)),
                pager=self._pager,
            )
            self._scan_cell_idx = 0

    def delete(self, key: int) -> None:
        """The caller must hold an open write transaction (pager.begin_write()) before calling delete, because freed pages are journaled via the freelist."""
        from iai_mcp.lillibrain.btree.delete import (
            LEAF_MIN_CELLS,
            _rebalance_leaf,
            _shrink_root_if_needed,
            remove_cell_from_leaf,
        )

        if self._pager._journal is None and not self._pager._wal_mode:
            raise RuntimeError(
                "BtreeCursor.delete: no write transaction is open; "
                "call pager.begin_write() before delete"
            )
        journal = self._pager._journal

        leaf_page_no, _insert_idx = self.move_to(key)
        removed = remove_cell_from_leaf(self._pager, leaf_page_no, key)

        if not removed:
            logger.debug("BtreeCursor.delete: key=%d not found (no-op)", key)
            return

        logger.debug("BtreeCursor.delete: key=%d removed from leaf=%d", key, leaf_page_no)

        is_root_leaf = (leaf_page_no == self._root_page_no)
        if not is_root_leaf:
            page_data = self._pager.read_page(leaf_page_no)
            page_mv = memoryview(page_data)
            from iai_mcp.lillibrain.btree.page import read_all_leaf_cells
            cells = read_all_leaf_cells(page_mv)

            underflow = _leaf_underflows(page_mv, len(cells))
            if not underflow and LEAF_MAX_CELLS < _SMALL_CAP_SENTINEL:
                underflow = len(cells) < LEAF_MIN_CELLS

            if underflow:
                _rebalance_leaf(
                    self._pager,
                    journal,
                    list(self._path_stack),
                    leaf_page_no,
                )

        _shrink_root_if_needed(self._pager, journal)

    def full_scan(self) -> list[tuple[int, bytes]]:
        self._scan_page_no = None
        self._scan_cells = []
        self._scan_cell_idx = 0

        result: list[tuple[int, bytes]] = []
        item = self.next()
        while item is not None:
            result.append(item)
            item = self.next()

        self._scan_page_no = None
        self._scan_cells = []
        self._scan_cell_idx = 0
        return result

    def scan_column_views(
        self, col_index: int
    ) -> "collections.abc.Generator[tuple[int, memoryview | bytes], None, None]":
        import collections.abc  # noqa: PLC0415

        from iai_mcp.lillibrain.btree.overflow import read_overflow_chain  # noqa: PLC0415

        saved = None
        try:
            saved = (self._scan_page_no, self._scan_cells[:], self._scan_cell_idx)
            self._scan_page_no = None
            self._scan_cells = []
            self._scan_cell_idx = 0

            page_no = self._leftmost_leaf()
            while page_no != 0:
                page_buf = self._pager.read_page(page_no)
                page_mv = memoryview(page_buf)

                from iai_mcp.lillibrain.btree.page import read_leaf_header  # noqa: PLC0415

                num_cells, _ccs, _fb, _frag = read_leaf_header(page_mv)
                for i in range(num_cells):
                    (ptr,) = struct.unpack_from(">H", page_mv, _LEAF_PTR_ARRAY_START + i * 2)
                    key, kn = decode_varint(page_mv, ptr)
                    payload_len, vn = decode_varint(page_mv, ptr + kn)
                    payload_start = ptr + kn + vn

                    if payload_len > OVERFLOW_THRESHOLD:
                        (first_ovf,) = struct.unpack_from(">I", page_mv, payload_start)
                        payload_bytes = read_overflow_chain(
                            self._pager, first_ovf, payload_len
                        )
                        row_vals, _ = decode_record_views(payload_bytes, 0)
                    else:
                        payload_mv = page_mv[payload_start : payload_start + payload_len]
                        row_vals, _ = decode_record_views(payload_mv, 0)

                    col_val = row_vals[col_index] if col_index < len(row_vals) else None
                    yield key, col_val  # type: ignore[misc]

                from iai_mcp.lillibrain.btree.page import get_next_leaf  # noqa: PLC0415

                page_no = get_next_leaf(self._pager, page_no)
        finally:
            if saved is not None:
                self._scan_page_no, self._scan_cells, self._scan_cell_idx = saved

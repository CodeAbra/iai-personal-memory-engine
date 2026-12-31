from __future__ import annotations

import struct

import struct as _struct

from iai_mcp.lillibrain.constants import (
    INTERIOR_HEADER_SIZE,
    LEAF_HEADER_SIZE,
    OVERFLOW_DATA_OFFSET,
    OVERFLOW_THRESHOLD,
    PAGE_INTERIOR_TABLE,
    PAGE_LEAF_TABLE,
    PAGE_SIZE,
)
from iai_mcp.lillibrain.record import decode_varint, encode_varint


_LEAF_SIBLING_OFFSET = LEAF_HEADER_SIZE
_LEAF_PTR_ARRAY_START = LEAF_HEADER_SIZE + 4

_INTERIOR_PTR_ARRAY_START = INTERIOR_HEADER_SIZE

_INTERIOR_CHILD_SIZE = 4


def write_leaf_header(
    page: bytearray,
    num_cells: int,
    cell_content_start: int,
    first_freeblock: int = 0,
    fragmented_bytes: int = 0,
) -> None:
    struct.pack_into(
        ">B HHH B",
        page,
        0,
        PAGE_LEAF_TABLE,
        first_freeblock,
        num_cells,
        cell_content_start,
        fragmented_bytes,
    )


def read_leaf_header(page: memoryview) -> tuple[int, int, int, int]:
    _page_type, first_fb, num_cells, ccs, frag = struct.unpack_from(">B HHH B", page, 0)
    return num_cells, ccs, first_fb, frag


def write_interior_header(
    page: bytearray,
    num_cells: int,
    cell_content_start: int,
    rightmost_child: int,
) -> None:
    struct.pack_into(
        ">B HHH B I",
        page,
        0,
        PAGE_INTERIOR_TABLE,
        0,
        num_cells,
        cell_content_start,
        0,
        rightmost_child,
    )


def read_interior_header(page: memoryview) -> tuple[int, int, int]:
    _page_type, _first_fb, num_cells, ccs, _frag, rightmost = struct.unpack_from(
        ">B HHH B I", page, 0
    )
    return num_cells, ccs, rightmost


def insert_cell_ptr(
    page: bytearray,
    header_size: int,
    key_order_index: int,
    num_cells_before: int,
    cell_offset: int,
) -> None:
    ptr_array_start = header_size
    insert_at = ptr_array_start + key_order_index * 2
    tail_len = (num_cells_before - key_order_index) * 2

    if tail_len > 0:
        page[insert_at + 2 : insert_at + 2 + tail_len] = page[insert_at : insert_at + tail_len]

    struct.pack_into(">H", page, insert_at, cell_offset)


def write_leaf_cells(
    page: bytearray,
    cells: list[tuple[int, bytes]],
    *,
    pager: object = None,
    journal: object = None,
) -> None:
    from iai_mcp.lillibrain.btree.overflow import alloc_overflow_chain  # noqa: PLC0415

    write_pos = PAGE_SIZE
    ptrs: list[int] = []

    for key, payload in cells:
        key_enc = encode_varint(key)

        if pager is not None and len(payload) > OVERFLOW_THRESHOLD:
            first_ovf = alloc_overflow_chain(pager, journal, payload)  # type: ignore[arg-type]
            payload_len_enc = encode_varint(len(payload))
            cell = key_enc + payload_len_enc + _struct.pack(">I", first_ovf)
        else:
            payload_enc = encode_varint(len(payload))
            cell = key_enc + payload_enc + payload

        write_pos -= len(cell)
        page[write_pos : write_pos + len(cell)] = cell
        ptrs.append(write_pos)

    for i, ptr in enumerate(ptrs):
        struct.pack_into(">H", page, _LEAF_PTR_ARRAY_START + i * 2, ptr)

    cell_content_start = write_pos if cells else PAGE_SIZE
    write_leaf_header(page, num_cells=len(cells), cell_content_start=cell_content_start)


def read_all_leaf_cells(
    page: memoryview,
    pager: object = None,
) -> list[tuple[int, bytes]]:
    from iai_mcp.lillibrain.btree.overflow import read_overflow_chain  # noqa: PLC0415

    num_cells, _ccs, _fb, _frag = read_leaf_header(page)
    result: list[tuple[int, bytes]] = []

    for i in range(num_cells):
        (ptr,) = struct.unpack_from(">H", page, _LEAF_PTR_ARRAY_START + i * 2)
        key, n = decode_varint(page, ptr)
        payload_len, m = decode_varint(page, ptr + n)
        payload_start = ptr + n + m

        if payload_len > OVERFLOW_THRESHOLD:
            (first_ovf,) = struct.unpack_from(">I", page, payload_start)
            if pager is not None:
                payload = read_overflow_chain(pager, first_ovf, payload_len)  # type: ignore[arg-type]
            else:
                payload = bytes(page[payload_start : payload_start + 4])
        else:
            payload = bytes(page[payload_start : payload_start + payload_len])

        result.append((key, payload))

    return result


def write_interior_node(
    page: bytearray,
    keys: list[int],
    children: list[int],
) -> None:
    if len(children) != len(keys) + 1:
        raise ValueError(
            f"write_interior_node: len(children)={len(children)} must equal "
            f"len(keys)+1={len(keys)+1}"
        )

    rightmost = children[-1]

    write_pos = PAGE_SIZE
    ptrs: list[int] = []

    for i, key in enumerate(keys):
        left_child = children[i]
        key_enc = encode_varint(key)
        cell = struct.pack(">I", left_child) + key_enc
        write_pos -= len(cell)
        page[write_pos : write_pos + len(cell)] = cell
        ptrs.append(write_pos)

    for i, ptr in enumerate(ptrs):
        struct.pack_into(">H", page, _INTERIOR_PTR_ARRAY_START + i * 2, ptr)

    cell_content_start = write_pos if keys else PAGE_SIZE
    write_interior_header(
        page,
        num_cells=len(keys),
        cell_content_start=cell_content_start,
        rightmost_child=rightmost,
    )


def read_interior_node(page: memoryview) -> tuple[list[int], list[int]]:
    num_cells, _ccs, rightmost = read_interior_header(page)
    keys: list[int] = []
    children: list[int] = []

    for i in range(num_cells):
        (ptr,) = struct.unpack_from(">H", page, _INTERIOR_PTR_ARRAY_START + i * 2)
        (left_child,) = struct.unpack_from(">I", page, ptr)
        key, _n = decode_varint(page, ptr + _INTERIOR_CHILD_SIZE)
        children.append(left_child)
        keys.append(key)

    children.append(rightmost)
    return keys, children


def get_next_leaf(pager: object, page_no: int) -> int:
    page = pager.read_page(page_no)  # type: ignore[attr-defined]
    (sibling,) = struct.unpack_from(">I", page, _LEAF_SIBLING_OFFSET)
    return sibling


def set_next_leaf(pager: object, page_no: int, sibling_no: int) -> None:
    page = bytearray(pager.read_page(page_no))  # type: ignore[attr-defined]
    struct.pack_into(">I", page, _LEAF_SIBLING_OFFSET, sibling_no)
    pager.write_page(page_no, page)  # type: ignore[attr-defined]


def page_type(page: memoryview) -> int:
    (ptype,) = struct.unpack_from(">B", page, 0)
    if ptype not in (PAGE_LEAF_TABLE, PAGE_INTERIOR_TABLE):
        raise ValueError(
            f"unknown page type byte {ptype:#04x}; "
            f"expected {PAGE_LEAF_TABLE:#04x} (leaf) or {PAGE_INTERIOR_TABLE:#04x} (interior)"
        )
    return ptype

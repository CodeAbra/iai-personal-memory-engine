from __future__ import annotations

import bisect
import logging
import struct
from typing import TYPE_CHECKING

from iai_mcp.lillibrain.btree.page import (
    get_next_leaf,
    page_type,
    read_all_leaf_cells,
    read_interior_node,
    set_next_leaf,
    write_interior_node,
    write_leaf_cells,
)
from iai_mcp.lillibrain.constants import (
    LEAF_MAX_CELLS,
    OVERFLOW_THRESHOLD,
    PAGE_INTERIOR_TABLE,
    PAGE_LEAF_TABLE,
    PAGE_SIZE,
)
from iai_mcp.lillibrain.freelist import free_page

if TYPE_CHECKING:
    from iai_mcp.lillibrain.pager import Journal, Pager

logger = logging.getLogger(__name__)


LEAF_MIN_CELLS: int = LEAF_MAX_CELLS // 2

INTERIOR_MIN_KEYS: int = LEAF_MAX_CELLS // 2


def remove_cell_from_leaf(pager: Pager, leaf_page_no: int, key: int) -> bool:
    """The caller holds an open write transaction, so the chain free and the pointer removal commit or roll back together — no partial state survives a crash."""
    from iai_mcp.lillibrain.btree.overflow import free_overflow_chain  # noqa: PLC0415
    from iai_mcp.lillibrain.record import decode_varint  # noqa: PLC0415

    page_data = pager.read_page(leaf_page_no)
    mv = memoryview(page_data)

    cells = read_all_leaf_cells(mv)

    idx = bisect.bisect_left([c[0] for c in cells], key)
    if idx >= len(cells) or cells[idx][0] != key:
        return False

    from iai_mcp.lillibrain.btree.page import _LEAF_PTR_ARRAY_START  # noqa: PLC0415
    (cell_ptr,) = struct.unpack_from(">H", mv, _LEAF_PTR_ARRAY_START + idx * 2)
    _key_val, kn = decode_varint(mv, cell_ptr)
    payload_len, vn = decode_varint(mv, cell_ptr + kn)

    if payload_len > OVERFLOW_THRESHOLD:
        ovf_ptr_offset = cell_ptr + kn + vn
        (first_ovf,) = struct.unpack_from(">I", mv, ovf_ptr_offset)
        journal = pager._journal
        free_overflow_chain(pager, journal, first_ovf)

    num_cells, _ccs, _fb, _frag = _read_leaf_header_raw(mv)
    sibling = struct.unpack_from(">I", page_data, 8)[0]

    raw_cells: list[bytes] = []
    for i in range(num_cells):
        if i == idx:
            continue
        (ptr,) = struct.unpack_from(">H", mv, _LEAF_PTR_ARRAY_START + i * 2)
        _k, kn_i = decode_varint(mv, ptr)
        pl_i, vn_i = decode_varint(mv, ptr + kn_i)
        if pl_i > OVERFLOW_THRESHOLD:
            cell_len = kn_i + vn_i + 4
        else:
            cell_len = kn_i + vn_i + pl_i
        raw_cells.append(bytes(mv[ptr : ptr + cell_len]))

    new_page = bytearray(PAGE_SIZE)
    write_pos = PAGE_SIZE
    ptrs: list[int] = []
    for raw in raw_cells:
        write_pos -= len(raw)
        new_page[write_pos : write_pos + len(raw)] = raw
        ptrs.append(write_pos)

    from iai_mcp.lillibrain.btree.page import write_leaf_header as _wlh  # noqa: PLC0415
    for i, ptr in enumerate(ptrs):
        struct.pack_into(">H", new_page, _LEAF_PTR_ARRAY_START + i * 2, ptr)
    cell_content_start = write_pos if ptrs else PAGE_SIZE
    _wlh(new_page, num_cells=len(ptrs), cell_content_start=cell_content_start)
    struct.pack_into(">I", new_page, 8, sibling)
    pager.write_page(leaf_page_no, new_page)

    logger.debug(
        "remove_cell_from_leaf: leaf=%d key=%d remaining_cells=%d",
        leaf_page_no, key, len(ptrs),
    )
    return True


def _read_leaf_header_raw(mv: memoryview) -> tuple[int, int, int, int]:
    import struct as _s  # noqa: PLC0415
    _pt, fb, nc, ccs, frag = _s.unpack_from(">B HHH B", mv, 0)
    return nc, ccs, fb, frag


def _free_spilled_cell_chains(
    pager: Pager,
    journal: object,
    page_mv: memoryview,
    cell_indices: list[int],
) -> None:
    from iai_mcp.lillibrain.btree.overflow import free_overflow_chain  # noqa: PLC0415
    from iai_mcp.lillibrain.btree.page import _LEAF_PTR_ARRAY_START  # noqa: PLC0415
    from iai_mcp.lillibrain.record import decode_varint  # noqa: PLC0415

    for idx in cell_indices:
        (cell_ptr,) = struct.unpack_from(">H", page_mv, _LEAF_PTR_ARRAY_START + idx * 2)
        _key_val, kn = decode_varint(page_mv, cell_ptr)
        payload_len, vn = decode_varint(page_mv, cell_ptr + kn)
        if payload_len > OVERFLOW_THRESHOLD:
            ovf_ptr_offset = cell_ptr + kn + vn
            (first_ovf,) = struct.unpack_from(">I", page_mv, ovf_ptr_offset)
            free_overflow_chain(pager, journal, first_ovf)  # type: ignore[arg-type]


def _write_leaf_page_with_overflow(
    pager: Pager,
    journal: object,
    page_no: int,
    cells: list[tuple[int, bytes]],
    sibling_link: int,
) -> None:
    new_page = bytearray(PAGE_SIZE)
    write_leaf_cells(new_page, cells, pager=pager, journal=journal)  # type: ignore[arg-type]
    struct.pack_into(">I", new_page, 8, sibling_link)
    pager.write_page(page_no, new_page)


def _borrow_from_right_leaf(
    pager: Pager,
    path_stack: list[tuple[int, int]],
    leaf_page_no: int,
    right_sibling_no: int,
    parent_page_no: int,
    child_idx: int,
) -> None:
    journal = pager._journal

    left_page = pager.read_page(leaf_page_no)
    left_mv = memoryview(left_page)
    left_cells = read_all_leaf_cells(left_mv, pager=pager)
    left_sibling_link = struct.unpack_from(">I", left_page, 8)[0]

    right_page = pager.read_page(right_sibling_no)
    right_mv = memoryview(right_page)
    right_cells = read_all_leaf_cells(right_mv, pager=pager)
    right_sibling_link = struct.unpack_from(">I", right_page, 8)[0]

    n_right = len(right_cells)
    if n_right:
        _free_spilled_cell_chains(pager, journal, right_mv, list(range(n_right)))

    borrowed = right_cells[0]
    new_left_cells = left_cells + [borrowed]
    new_right_cells = right_cells[1:]

    new_separator = new_right_cells[0][0]

    _write_leaf_page_with_overflow(pager, journal, leaf_page_no, new_left_cells, left_sibling_link)

    _write_leaf_page_with_overflow(pager, journal, right_sibling_no, new_right_cells, right_sibling_link)

    _update_parent_separator(pager, parent_page_no, child_idx, new_separator)

    logger.debug(
        "_borrow_from_right_leaf: leaf=%d right=%d borrowed_key=%d new_sep=%d",
        leaf_page_no, right_sibling_no, borrowed[0], new_separator,
    )


def _borrow_from_left_leaf(
    pager: Pager,
    leaf_page_no: int,
    left_sibling_no: int,
    parent_page_no: int,
    child_idx: int,
) -> None:
    journal = pager._journal

    left_page = pager.read_page(left_sibling_no)
    left_mv = memoryview(left_page)
    left_cells = read_all_leaf_cells(left_mv, pager=pager)
    left_sibling_link = struct.unpack_from(">I", left_page, 8)[0]

    right_page = pager.read_page(leaf_page_no)
    right_mv = memoryview(right_page)
    right_cells = read_all_leaf_cells(right_mv, pager=pager)
    right_sibling_link = struct.unpack_from(">I", right_page, 8)[0]

    n_left = len(left_cells)
    if n_left:
        _free_spilled_cell_chains(pager, journal, left_mv, list(range(n_left)))
    n_right = len(right_cells)
    if n_right:
        _free_spilled_cell_chains(pager, journal, right_mv, list(range(n_right)))

    borrowed = left_cells[-1]
    new_left_cells = left_cells[:-1]
    new_right_cells = [borrowed] + right_cells

    new_separator = borrowed[0]

    _write_leaf_page_with_overflow(pager, journal, left_sibling_no, new_left_cells, left_sibling_link)

    _write_leaf_page_with_overflow(pager, journal, leaf_page_no, new_right_cells, right_sibling_link)

    _update_parent_separator(pager, parent_page_no, child_idx - 1, new_separator)

    logger.debug(
        "_borrow_from_left_leaf: leaf=%d left=%d borrowed_key=%d new_sep=%d",
        leaf_page_no, left_sibling_no, borrowed[0], new_separator,
    )


def _merged_leaf_footprint(cells: list[tuple[int, bytes]]) -> int:
    from iai_mcp.lillibrain.btree.cursor import (  # noqa: PLC0415
        _LEAF_PTR_ARRAY_START,
        _on_page_cell_size,
    )

    ptr_area = _LEAF_PTR_ARRAY_START + len(cells) * 2
    cell_bytes = sum(_on_page_cell_size(k, len(payload)) for k, payload in cells)
    return ptr_area + cell_bytes


def _byte_midpoint_split(
    cells: list[tuple[int, bytes]],
) -> tuple[list[tuple[int, bytes]], list[tuple[int, bytes]]]:
    n = len(cells)
    if n < 2:
        raise ValueError(
            f"_byte_midpoint_split needs at least 2 cells to split, got {n}"
        )

    best_idx: int | None = None
    best_max: int | None = None
    for split_idx in range(1, n):
        left = cells[:split_idx]
        right = cells[split_idx:]
        footprint_left = _merged_leaf_footprint(left)
        footprint_right = _merged_leaf_footprint(right)
        if footprint_left > PAGE_SIZE or footprint_right > PAGE_SIZE:
            continue
        larger_half = max(footprint_left, footprint_right)
        if best_max is None or larger_half < best_max:
            best_max = larger_half
            best_idx = split_idx

    if best_idx is None:
        raise RuntimeError(
            "redistribute: no two-page split keeps both halves within PAGE_SIZE "
            f"({PAGE_SIZE} bytes); cell set must spill payloads before this path"
        )

    return cells[:best_idx], cells[best_idx:]


def _balanced_nway_leaf_split(
    cells: list[tuple[int, bytes]],
) -> list[list[tuple[int, bytes]]]:
    for cell in cells:
        footprint = _merged_leaf_footprint([cell])
        if footprint > PAGE_SIZE:
            raise RuntimeError(
                f"leaf split: a single cell footprint {footprint} exceeds one "
                f"page ({PAGE_SIZE} bytes); payload must spill before this path"
            )

    groups: list[list[tuple[int, bytes]]] = []
    current: list[tuple[int, bytes]] = []
    for cell in cells:
        if current and _merged_leaf_footprint(current + [cell]) > PAGE_SIZE:
            groups.append(current)
            current = [cell]
        else:
            current.append(cell)
    if current:
        groups.append(current)

    return groups


def _borrow_fits_receiver(
    receiver_cells: list[tuple[int, bytes]],
    borrowed: tuple[int, bytes],
) -> bool:
    return _merged_leaf_footprint(receiver_cells + [borrowed]) <= PAGE_SIZE


def _merge_leaves(
    pager: Pager,
    journal: Journal,
    path_stack: list[tuple[int, int]],
    left_page_no: int,
    right_page_no: int,
    parent_page_no: int,
    separator_idx: int,
) -> None:
    left_page = pager.read_page(left_page_no)
    left_mv = memoryview(left_page)
    left_cells = read_all_leaf_cells(left_mv, pager=pager)

    right_page = pager.read_page(right_page_no)
    right_mv = memoryview(right_page)
    right_cells = read_all_leaf_cells(right_mv, pager=pager)

    right_sibling_link = struct.unpack_from(">I", right_page, 8)[0]

    n_left = len(left_cells)
    if n_left:
        _free_spilled_cell_chains(pager, journal, left_mv, list(range(n_left)))
    n_right = len(right_cells)
    if n_right:
        _free_spilled_cell_chains(pager, journal, right_mv, list(range(n_right)))

    merged_cells = left_cells + right_cells

    if _merged_leaf_footprint(merged_cells) <= PAGE_SIZE:
        _write_leaf_page_with_overflow(
            pager, journal, left_page_no, merged_cells, right_sibling_link
        )
        free_page(pager, right_page_no, journal=journal)

        logger.debug(
            "_merge_leaves (merge): left=%d right=%d (freed) merged_count=%d",
            left_page_no, right_page_no, len(merged_cells),
        )

        _remove_from_parent(
            pager, journal, path_stack, parent_page_no, separator_idx,
            right_child_idx=separator_idx + 1,
        )
        return

    new_left, new_right = _byte_midpoint_split(merged_cells)

    _write_leaf_page_with_overflow(pager, journal, left_page_no, new_left, right_page_no)
    _write_leaf_page_with_overflow(pager, journal, right_page_no, new_right, right_sibling_link)

    _update_parent_separator(pager, parent_page_no, separator_idx, new_right[0][0])

    logger.debug(
        "_merge_leaves (redistribute): left=%d right=%d left_count=%d right_count=%d new_sep=%d",
        left_page_no, right_page_no, len(new_left), len(new_right), new_right[0][0],
    )


def _update_parent_separator(
    pager: Pager,
    parent_page_no: int,
    key_idx: int,
    new_key: int,
) -> None:
    page_data = pager.read_page(parent_page_no)
    mv = memoryview(page_data)
    keys, children = read_interior_node(mv)

    keys[key_idx] = new_key

    new_page = bytearray(PAGE_SIZE)
    write_interior_node(new_page, keys, children)
    pager.write_page(parent_page_no, new_page)


def _remove_from_parent(
    pager: Pager,
    journal: Journal,
    path_stack: list[tuple[int, int]],
    parent_page_no: int,
    key_idx: int,
    right_child_idx: int,
) -> None:
    page_data = pager.read_page(parent_page_no)
    mv = memoryview(page_data)
    keys, children = read_interior_node(mv)

    new_keys = keys[:key_idx] + keys[key_idx + 1 :]
    new_children = children[:right_child_idx] + children[right_child_idx + 1 :]

    new_page = bytearray(PAGE_SIZE)
    write_interior_node(new_page, new_keys, new_children)
    pager.write_page(parent_page_no, new_page)

    logger.debug(
        "_remove_from_parent: parent=%d removed_key_idx=%d remaining_keys=%d",
        parent_page_no, key_idx, len(new_keys),
    )

    if not path_stack:
        return

    if len(new_keys) < INTERIOR_MIN_KEYS:
        _check_interior_underflow(pager, journal, path_stack, parent_page_no)


def _rebalance_leaf(
    pager: Pager,
    journal: Journal,
    path_stack: list[tuple[int, int]],
    leaf_page_no: int,
) -> None:
    if not path_stack:
        return

    parent_page_no, child_idx = path_stack[-1]
    parent_stack = path_stack[:-1]

    page_data = pager.read_page(parent_page_no)
    mv = memoryview(page_data)
    parent_keys, parent_children = read_interior_node(mv)

    assert parent_children[child_idx] == leaf_page_no, (
        f"_rebalance_leaf: parent={parent_page_no} child_idx={child_idx} "
        f"expected leaf_page_no={leaf_page_no}, got {parent_children[child_idx]}"
    )

    right_sibling_no = parent_children[child_idx + 1] if child_idx + 1 < len(parent_children) else None
    left_sibling_no = parent_children[child_idx - 1] if child_idx - 1 >= 0 else None

    recv_page = pager.read_page(leaf_page_no)
    recv_mv = memoryview(recv_page)
    recv_cells_raw = read_all_leaf_cells(recv_mv, pager=pager)

    if right_sibling_no is not None:
        right_page = pager.read_page(right_sibling_no)
        right_mv = memoryview(right_page)
        right_cells = read_all_leaf_cells(right_mv)
        if len(right_cells) > LEAF_MIN_CELLS:
            # Only borrow if it fits the receiving leaf by bytes; otherwise fall
            # through to merge/redistribute (a byte-full receiver must not
            # overflow).
            borrowed = read_all_leaf_cells(right_mv, pager=pager)[0]
            if _borrow_fits_receiver(recv_cells_raw, borrowed):
                _borrow_from_right_leaf(
                    pager, path_stack, leaf_page_no, right_sibling_no,
                    parent_page_no, child_idx
                )
                return

    if left_sibling_no is not None:
        left_page = pager.read_page(left_sibling_no)
        left_mv = memoryview(left_page)
        left_cells = read_all_leaf_cells(left_mv)
        if len(left_cells) > LEAF_MIN_CELLS:
            borrowed = read_all_leaf_cells(left_mv, pager=pager)[-1]
            if _borrow_fits_receiver(recv_cells_raw, borrowed):
                _borrow_from_left_leaf(
                    pager, leaf_page_no, left_sibling_no,
                    parent_page_no, child_idx
                )
                return

    if right_sibling_no is not None:
        separator_idx = child_idx
        _merge_leaves(
            pager, journal, parent_stack,
            leaf_page_no, right_sibling_no,
            parent_page_no, separator_idx,
        )
    elif left_sibling_no is not None:
        separator_idx = child_idx - 1
        _merge_leaves(
            pager, journal, parent_stack,
            left_sibling_no, leaf_page_no,
            parent_page_no, separator_idx,
        )
    else:
        logger.warning(
            "_rebalance_leaf: leaf=%d has no siblings (parent=%d children=%s); "
            "skipping rebalance",
            leaf_page_no, parent_page_no, parent_children,
        )


def _borrow_from_right_interior(
    pager: Pager,
    interior_page_no: int,
    right_sibling_no: int,
    parent_page_no: int,
    child_idx: int,
) -> None:
    left_page = pager.read_page(interior_page_no)
    left_keys, left_children = read_interior_node(memoryview(left_page))

    right_page = pager.read_page(right_sibling_no)
    right_keys, right_children = read_interior_node(memoryview(right_page))

    parent_page = pager.read_page(parent_page_no)
    parent_keys, parent_children = read_interior_node(memoryview(parent_page))

    pulled_separator = parent_keys[child_idx]
    pushed_up = right_keys[0]
    adopted_child = right_children[0]

    new_left_keys = left_keys + [pulled_separator]
    new_left_children = left_children + [adopted_child]

    new_right_keys = right_keys[1:]
    new_right_children = right_children[1:]

    new_parent_keys = parent_keys[:child_idx] + [pushed_up] + parent_keys[child_idx + 1 :]

    new_left_page = bytearray(PAGE_SIZE)
    write_interior_node(new_left_page, new_left_keys, new_left_children)
    pager.write_page(interior_page_no, new_left_page)

    new_right_page = bytearray(PAGE_SIZE)
    write_interior_node(new_right_page, new_right_keys, new_right_children)
    pager.write_page(right_sibling_no, new_right_page)

    new_parent_page = bytearray(PAGE_SIZE)
    write_interior_node(new_parent_page, new_parent_keys, parent_children)
    pager.write_page(parent_page_no, new_parent_page)

    logger.debug(
        "_borrow_from_right_interior: node=%d right=%d pulled=%d pushed_up=%d",
        interior_page_no, right_sibling_no, pulled_separator, pushed_up,
    )


def _borrow_from_left_interior(
    pager: Pager,
    interior_page_no: int,
    left_sibling_no: int,
    parent_page_no: int,
    child_idx: int,
) -> None:
    right_page = pager.read_page(interior_page_no)
    right_keys, right_children = read_interior_node(memoryview(right_page))

    left_page = pager.read_page(left_sibling_no)
    left_keys, left_children = read_interior_node(memoryview(left_page))

    parent_page = pager.read_page(parent_page_no)
    parent_keys, parent_children = read_interior_node(memoryview(parent_page))

    pulled_separator = parent_keys[child_idx - 1]
    pushed_up = left_keys[-1]
    donated_child = left_children[-1]

    new_right_keys = [pulled_separator] + right_keys
    new_right_children = [donated_child] + right_children

    new_left_keys = left_keys[:-1]
    new_left_children = left_children[:-1]

    new_parent_keys = (
        parent_keys[: child_idx - 1] + [pushed_up] + parent_keys[child_idx:]
    )

    new_right_page = bytearray(PAGE_SIZE)
    write_interior_node(new_right_page, new_right_keys, new_right_children)
    pager.write_page(interior_page_no, new_right_page)

    new_left_page = bytearray(PAGE_SIZE)
    write_interior_node(new_left_page, new_left_keys, new_left_children)
    pager.write_page(left_sibling_no, new_left_page)

    new_parent_page = bytearray(PAGE_SIZE)
    write_interior_node(new_parent_page, new_parent_keys, parent_children)
    pager.write_page(parent_page_no, new_parent_page)

    logger.debug(
        "_borrow_from_left_interior: node=%d left=%d pulled=%d pushed_up=%d",
        interior_page_no, left_sibling_no, pulled_separator, pushed_up,
    )


def _merge_interior_nodes(
    pager: Pager,
    journal: Journal,
    path_stack: list[tuple[int, int]],
    left_page_no: int,
    right_page_no: int,
    parent_page_no: int,
    separator_idx: int,
) -> None:
    left_page = pager.read_page(left_page_no)
    left_keys, left_children = read_interior_node(memoryview(left_page))

    right_page = pager.read_page(right_page_no)
    right_keys, right_children = read_interior_node(memoryview(right_page))

    parent_page = pager.read_page(parent_page_no)
    parent_keys, parent_children = read_interior_node(memoryview(parent_page))

    pulled_separator = parent_keys[separator_idx]

    merged_keys = left_keys + [pulled_separator] + right_keys
    merged_children = left_children + right_children

    new_left_page = bytearray(PAGE_SIZE)
    write_interior_node(new_left_page, merged_keys, merged_children)
    pager.write_page(left_page_no, new_left_page)

    free_page(pager, right_page_no, journal=journal)

    logger.debug(
        "_merge_interior_nodes: left=%d right=%d (freed) separator=%d merged_keys=%d",
        left_page_no, right_page_no, pulled_separator, len(merged_keys),
    )

    new_parent_keys = parent_keys[:separator_idx] + parent_keys[separator_idx + 1 :]
    new_parent_children = (
        parent_children[: separator_idx + 1] + parent_children[separator_idx + 2 :]
    )

    new_parent_page = bytearray(PAGE_SIZE)
    write_interior_node(new_parent_page, new_parent_keys, new_parent_children)
    pager.write_page(parent_page_no, new_parent_page)

    # Do not rebalance the root here.
    if not path_stack:
        return

    if len(new_parent_keys) < INTERIOR_MIN_KEYS:
        _check_interior_underflow(pager, journal, path_stack, parent_page_no)


def _check_interior_underflow(
    pager: Pager,
    journal: Journal,
    path_stack: list[tuple[int, int]],
    interior_page_no: int,
) -> None:
    if not path_stack:
        return

    parent_page_no, child_idx = path_stack[-1]
    parent_stack = path_stack[:-1]

    parent_page = pager.read_page(parent_page_no)
    parent_keys, parent_children = read_interior_node(memoryview(parent_page))

    assert parent_children[child_idx] == interior_page_no, (
        f"_check_interior_underflow: parent={parent_page_no} child_idx={child_idx} "
        f"expected={interior_page_no}, got={parent_children[child_idx]}"
    )

    right_sibling_no = (
        parent_children[child_idx + 1] if child_idx + 1 < len(parent_children) else None
    )
    left_sibling_no = parent_children[child_idx - 1] if child_idx - 1 >= 0 else None

    if right_sibling_no is not None:
        right_page = pager.read_page(right_sibling_no)
        right_keys, _ = read_interior_node(memoryview(right_page))
        if len(right_keys) > INTERIOR_MIN_KEYS:
            _borrow_from_right_interior(
                pager, interior_page_no, right_sibling_no, parent_page_no, child_idx
            )
            return

    if left_sibling_no is not None:
        left_page = pager.read_page(left_sibling_no)
        left_keys, _ = read_interior_node(memoryview(left_page))
        if len(left_keys) > INTERIOR_MIN_KEYS:
            _borrow_from_left_interior(
                pager, interior_page_no, left_sibling_no, parent_page_no, child_idx
            )
            return

    if right_sibling_no is not None:
        separator_idx = child_idx
        _merge_interior_nodes(
            pager, journal, parent_stack,
            interior_page_no, right_sibling_no,
            parent_page_no, separator_idx,
        )
    elif left_sibling_no is not None:
        separator_idx = child_idx - 1
        _merge_interior_nodes(
            pager, journal, parent_stack,
            left_sibling_no, interior_page_no,
            parent_page_no, separator_idx,
        )
    else:
        logger.warning(
            "_check_interior_underflow: node=%d has no siblings "
            "(parent=%d children=%s); skipping rebalance",
            interior_page_no, parent_page_no, parent_children,
        )


def _shrink_root_if_needed(pager: Pager, journal: Journal) -> None:
    while True:
        root_data = pager.read_page(pager.root_page_no)
        mv = memoryview(root_data)
        ptype = page_type(mv)

        if ptype == PAGE_LEAF_TABLE:
            return

        root_keys, root_children = read_interior_node(mv)

        if len(root_keys) > 0:
            return

        assert len(root_children) == 1, (
            f"_shrink_root_if_needed: root has 0 keys but "
            f"{len(root_children)} children (expected 1)"
        )

        only_child_no = root_children[0]

        child_data = pager.read_page(only_child_no)
        new_root_page = bytearray(child_data)
        pager.write_page(pager.root_page_no, new_root_page)

        free_page(pager, only_child_no, journal=journal)

        logger.debug(
            "_shrink_root_if_needed: root=%d promoted child=%d (freed); "
            "height decreased by one",
            pager.root_page_no, only_child_no,
        )

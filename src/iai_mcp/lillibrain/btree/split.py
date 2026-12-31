from __future__ import annotations

import bisect
import logging
import struct
from typing import TYPE_CHECKING

from iai_mcp.lillibrain.btree.page import (
    get_next_leaf,
    read_all_leaf_cells,
    read_interior_node,
    set_next_leaf,
    write_interior_node,
    write_leaf_cells,
)
from iai_mcp.lillibrain.constants import INTERIOR_HEADER_SIZE, PAGE_SIZE
from iai_mcp.lillibrain.freelist import alloc_page

if TYPE_CHECKING:
    from iai_mcp.lillibrain.pager import Journal, Pager

logger = logging.getLogger(__name__)


def _interior_fits(keys: list[int]) -> bool:
    from iai_mcp.lillibrain.record import encode_varint  # noqa: PLC0415

    n = len(keys)
    ptr_area = INTERIOR_HEADER_SIZE + n * 2
    cell_bytes = sum(4 + len(encode_varint(k)) for k in keys)
    return ptr_area + cell_bytes <= PAGE_SIZE


def _insert_run_into_interior(
    pager: Pager,
    journal: Journal,
    path_stack: list[tuple[int, int]],
    parent_page_no: int,
    old_child_page_no: int,
    new_child_page_nos: list[int],
    separators: list[int],
) -> None:
    from iai_mcp.lillibrain.constants import LEAF_MAX_CELLS  # noqa: PLC0415

    page_data = pager.read_page(parent_page_no)
    mv = memoryview(page_data)
    old_keys, old_children = read_interior_node(mv)

    j = old_children.index(old_child_page_no)
    new_keys = old_keys[:j] + list(separators) + old_keys[j:]
    new_children = (
        old_children[: j + 1] + list(new_child_page_nos) + old_children[j + 1 :]
    )

    if len(new_keys) <= LEAF_MAX_CELLS and _interior_fits(new_keys):
        new_page = bytearray(PAGE_SIZE)
        write_interior_node(new_page, new_keys, new_children)
        pager.write_page(parent_page_no, new_page)
        logger.debug(
            "_insert_run_into_interior: parent=%d keys=%s children=%s",
            parent_page_no, new_keys, new_children,
        )
    else:
        if pager._journal is not None and parent_page_no not in pager._journal._journaled:
            pager._journal.record_before_image(
                parent_page_no, pager.read_page(parent_page_no)
            )
        interior_split_and_insert(
            pager, journal, path_stack, parent_page_no, new_keys, new_children
        )


def leaf_split_and_insert(
    pager: Pager,
    journal: Journal,
    path_stack: list[tuple[int, int]],
    leaf_page_no: int,
    new_key: int,
    new_value: bytes,
) -> None:
    page_data = pager.read_page(leaf_page_no)
    mv = memoryview(page_data)
    old_cells = read_all_leaf_cells(mv, pager=pager)

    from iai_mcp.lillibrain.btree.delete import _free_spilled_cell_chains  # noqa: PLC0415
    n_old = len(old_cells)
    if n_old:
        _free_spilled_cell_chains(pager, journal, mv, list(range(n_old)))

    idx = bisect.bisect_left([c[0] for c in old_cells], new_key)
    all_cells = old_cells[:idx] + [(new_key, new_value)] + old_cells[idx:]

    from iai_mcp.lillibrain.btree.delete import _balanced_nway_leaf_split  # noqa: PLC0415
    groups = _balanced_nway_leaf_split(all_cells)

    if len(groups) == 1:
        old_right_sibling = struct.unpack_from(">I", page_data, 8)[0]
        new_leaf = bytearray(PAGE_SIZE)
        write_leaf_cells(new_leaf, all_cells, pager=pager, journal=journal)
        pager.write_page(leaf_page_no, new_leaf)
        set_next_leaf(pager, leaf_page_no, old_right_sibling)
        logger.debug(
            "leaf_split_and_insert: leaf=%d single-group no-op (byte-fitting)",
            leaf_page_no,
        )
        return

    new_page_nos = [alloc_page(pager, journal=journal) for _ in groups[1:]]
    group0_page_no = leaf_page_no
    group_page_nos = [group0_page_no] + new_page_nos

    old_right_sibling = struct.unpack_from(">I", page_data, 8)[0]

    for page_no, group in zip(group_page_nos, groups):
        new_leaf = bytearray(PAGE_SIZE)
        write_leaf_cells(new_leaf, group, pager=pager, journal=journal)
        pager.write_page(page_no, new_leaf)

    for i, page_no in enumerate(group_page_nos):
        next_link = (
            group_page_nos[i + 1] if i + 1 < len(group_page_nos) else old_right_sibling
        )
        set_next_leaf(pager, page_no, next_link)

    separators = [groups[i][0][0] for i in range(1, len(groups))]

    for i in range(1, len(groups)):
        sep = separators[i - 1]
        right_keys = [c[0] for c in groups[i]]
        assert sep == groups[i][0][0], (
            f"copy-up invariant violated at boundary {i}: separator={sep} "
            f"!= group first key {groups[i][0][0]}"
        )
        assert sep in right_keys, (
            f"copy-up invariant violated at boundary {i}: separator={sep} "
            f"not found in right group keys {right_keys}"
        )

    assert get_next_leaf(pager, group_page_nos[-1]) == old_right_sibling, (
        "sibling chain tail does not point to the old right sibling"
    )
    if len(group_page_nos) > 1:
        assert get_next_leaf(pager, group0_page_no) == group_page_nos[1], (
            "sibling chain head does not point to the first new leaf"
        )

    logger.debug(
        "leaf_split_and_insert: leaf=%d groups=%d new_pages=%s separators=%s",
        leaf_page_no, len(groups), new_page_nos, separators,
    )

    if not path_stack:
        _root_from_children(pager, journal, group_page_nos, separators)
    else:
        parent_page_no, _ = path_stack.pop()
        _insert_run_into_interior(
            pager, journal, path_stack, parent_page_no,
            group0_page_no, new_page_nos, separators,
        )


def _balanced_nway_interior_split(
    all_keys: list[int],
    all_children: list[int],
) -> tuple[list[tuple[list[int], list[int]]], list[int]]:
    nodes: list[tuple[list[int], list[int]]] = []
    push_up_keys: list[int] = []

    cur_children: list[int] = [all_children[0]]
    cur_keys: list[int] = []

    for i, key in enumerate(all_keys):
        next_child = all_children[i + 1]
        if cur_keys and not _interior_fits(cur_keys + [key]):
            nodes.append((cur_keys, cur_children))
            push_up_keys.append(key)
            cur_keys = []
            cur_children = [next_child]
        else:
            cur_keys.append(key)
            cur_children.append(next_child)

    nodes.append((cur_keys, cur_children))
    return nodes, push_up_keys


def interior_split_and_insert(
    pager: Pager,
    journal: Journal,
    path_stack: list[tuple[int, int]],
    interior_page_no: int,
    all_keys: list[int],
    all_children: list[int],
) -> None:
    nodes, push_up_keys = _balanced_nway_interior_split(all_keys, all_children)

    if len(nodes) == 1:
        node_page = bytearray(PAGE_SIZE)
        write_interior_node(node_page, all_keys, all_children)
        pager.write_page(interior_page_no, node_page)
        logger.debug(
            "interior_split_and_insert: interior=%d single-node no-op (byte-fitting)",
            interior_page_no,
        )
        return

    total_node_keys = sum(len(keys) for keys, _ in nodes)
    assert total_node_keys + len(push_up_keys) == len(all_keys), (
        f"push-up invariant violated: key count not conserved: "
        f"{total_node_keys} + {len(push_up_keys)} != {len(all_keys)}"
    )
    for b, push_up_key in enumerate(push_up_keys):
        left_keys = nodes[b][0]
        right_keys = nodes[b + 1][0]
        assert push_up_key not in left_keys and push_up_key not in right_keys, (
            f"push-up invariant violated at boundary {b}: push_up_key={push_up_key} "
            f"found in adjacent node keys"
        )

    new_page_nos = [alloc_page(pager, journal=journal) for _ in nodes[1:]]
    node_page_nos = [interior_page_no] + new_page_nos

    for page_no, (keys, children) in zip(node_page_nos, nodes):
        node_page = bytearray(PAGE_SIZE)
        write_interior_node(node_page, keys, children)
        pager.write_page(page_no, node_page)

    logger.debug(
        "interior_split_and_insert: interior=%d new_pages=%s push_up=%s",
        interior_page_no, new_page_nos, push_up_keys,
    )

    if not path_stack:
        _root_from_children(pager, journal, node_page_nos, push_up_keys)
    else:
        parent_page_no, _ = path_stack.pop()
        _insert_run_into_interior(
            pager, journal, path_stack, parent_page_no,
            interior_page_no, new_page_nos, push_up_keys,
        )


def _root_from_children(
    pager: Pager,
    journal: Journal,
    node_page_nos: list[int],
    separators: list[int],
) -> None:
    root_page_no = node_page_nos[0]

    new_node0_page_no = alloc_page(pager, journal=journal)
    root_data = pager.read_page(root_page_no)
    pager.write_page(new_node0_page_no, bytearray(root_data))

    children = [new_node0_page_no] + node_page_nos[1:]

    new_root_page = bytearray(PAGE_SIZE)
    write_interior_node(new_root_page, keys=list(separators), children=children)
    pager.write_page(root_page_no, new_root_page)

    logger.debug(
        "_root_from_children: root=%d node0->%d children=%s separators=%s",
        root_page_no, new_node0_page_no, children, separators,
    )

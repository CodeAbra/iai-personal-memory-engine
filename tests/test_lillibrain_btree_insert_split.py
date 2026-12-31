from __future__ import annotations

from pathlib import Path

import pytest

from iai_mcp.lillibrain import constants as constants_module
from iai_mcp.lillibrain.btree import cursor as cursor_module
from iai_mcp.lillibrain.btree.cursor import BtreeCursor
from iai_mcp.lillibrain.btree.delete import (
    _balanced_nway_leaf_split,
    _merged_leaf_footprint,
)
from iai_mcp.lillibrain.check_integrity import check_integrity
from iai_mcp.lillibrain.constants import (
    PAGE_INTERIOR_TABLE,
    PAGE_LEAF_TABLE,
    PAGE_SIZE,
)
from iai_mcp.lillibrain.pager import Pager


@pytest.fixture()
def lilli_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")


def _fresh_tree(db_path: Path) -> tuple[Pager, int]:
    pager = Pager(db_path)
    return pager, pager.root_page_no


def _payload(n_bytes: int, fill: int) -> bytes:
    return bytes([fill & 0xFF]) * n_bytes


def test_nway_partition_unsplittable_set_makes_three_groups() -> None:
    cells = [(10, _payload(5198, 0xAA)), (15, _payload(7828, 0xCC)), (20, _payload(2067, 0xBB))]
    groups = _balanced_nway_leaf_split(cells)

    assert len(groups) == 3, f"expected 3 groups, got {len(groups)}"
    assert [k for grp in groups for k, _ in grp] == [10, 15, 20], "key order not preserved"
    for grp in groups:
        assert grp, "no group may be empty"
        assert _merged_leaf_footprint(grp) <= PAGE_SIZE, "group overflows one page"


def test_nway_partition_uniform_large_each_group_fits() -> None:
    cells = [(k, _payload(1656, k)) for k in range(1, 41)]
    groups = _balanced_nway_leaf_split(cells)

    assert len(groups) >= 2, "a 40-cell large set must span multiple groups"
    flat = [k for grp in groups for k, _ in grp]
    assert flat == list(range(1, 41)), "key order not preserved across groups"
    for grp in groups:
        assert grp, "no group may be empty"
        assert _merged_leaf_footprint(grp) <= PAGE_SIZE, "group overflows one page"


def test_nway_partition_preserves_every_cell_once() -> None:
    cells = [(k, _payload(3000 + (k * 311) % 4000, k)) for k in range(1, 31)]
    groups = _balanced_nway_leaf_split(cells)

    rebuilt = [c for grp in groups for c in grp]
    assert rebuilt == cells, "cells must be conserved in order with no loss/dup"
    for grp in groups:
        assert grp and _merged_leaf_footprint(grp) <= PAGE_SIZE


def test_count_midpoint_colocation_splits_without_overflow(
    lilli_driver: None, tmp_path: Path
) -> None:
    pager, root_page_no = _fresh_tree(tmp_path / "colocation.db")
    cursor = BtreeCursor(pager, root_page_no)

    small_keys = list(range(16, 30))
    large_keys = [1000, 1001]
    inserted: dict[int, bytes] = {}

    pager.begin_write()
    for k in small_keys:
        v = _payload(200, k)
        cursor.insert(k, v)
        inserted[k] = v
    for k in large_keys:
        v = _payload(4000, k & 0xFF)
        cursor.insert(k, v)
        inserted[k] = v
    extra_key = 30
    extra_val = _payload(200, extra_key)
    cursor.insert(extra_key, extra_val)
    inserted[extra_key] = extra_val
    pager.commit()

    survivors = cursor.full_scan()
    keys = [k for k, _ in survivors]
    expected = sorted(inserted)

    assert keys == expected, f"keys not ascending/complete: {keys} != {expected}"
    assert len(survivors) == len(expected), (
        f"row count {len(survivors)} != expected {len(expected)}"
    )
    for k, payload in survivors:
        assert payload == inserted[k], f"payload corrupted for key {k}"
    check_integrity(pager, raise_on_error=True)


def test_no_two_way_split_unsplittable_case(
    lilli_driver: None, tmp_path: Path
) -> None:
    pager, root_page_no = _fresh_tree(tmp_path / "unsplittable.db")
    cursor = BtreeCursor(pager, root_page_no)

    cells = {10: _payload(5198, 0xAA), 20: _payload(2067, 0xBB), 15: _payload(7828, 0xCC)}

    pager.begin_write()
    cursor.insert(10, cells[10])
    cursor.insert(20, cells[20])
    cursor.insert(15, cells[15])
    pager.commit()

    survivors = cursor.full_scan()
    keys = [k for k, _ in survivors]

    assert keys == [10, 15, 20], f"keys not ascending/complete: {keys} != [10, 15, 20]"
    assert len(survivors) == 3, f"row count {len(survivors)} != 3"
    for k, payload in survivors:
        assert payload == cells[k], f"payload corrupted for key {k}"
    check_integrity(pager, raise_on_error=True)


def test_parent_cascade_interior_split_new_root(
    lilli_driver: None, tmp_path: Path
) -> None:
    pager, root_page_no = _fresh_tree(tmp_path / "cascade.db")
    cursor = BtreeCursor(pager, root_page_no)

    n_rows = 400
    inserted: dict[int, bytes] = {}

    pager.begin_write()
    for k in range(1, n_rows + 1):
        size = 4000 + (k * 137) % 3001
        v = _payload(size, k)
        cursor.insert(k, v)
        inserted[k] = v
    pager.commit()

    survivors = cursor.full_scan()
    keys = [k for k, _ in survivors]
    expected = list(range(1, n_rows + 1))

    assert keys == expected, "keys not ascending/complete across the cascade"
    assert len(survivors) == n_rows, f"row count {len(survivors)} != {n_rows}"
    for k, payload in survivors:
        assert payload == inserted[k], f"payload corrupted for key {k}"
    check_integrity(pager, raise_on_error=True)


def _root_page_type(pager: Pager) -> int:
    return pager.read_page(pager.root_page_no)[0]


def test_count_capped_split_on_byte_fitting_leaf_no_degenerate_root(
    lilli_driver: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cursor_module, "LEAF_MAX_CELLS", 4)
    monkeypatch.setattr(constants_module, "LEAF_MAX_CELLS", 4)

    pager, root_page_no = _fresh_tree(tmp_path / "count_cap_byte_fit.db")
    cursor = BtreeCursor(pager, root_page_no)

    inserted: dict[int, bytes] = {}
    pager.begin_write()
    for k in range(1, 6):
        v = _payload(8, k)
        cursor.insert(k, v)
        inserted[k] = v
    pager.commit()

    root_type = _root_page_type(pager)
    if root_type == PAGE_INTERIOR_TABLE:
        from iai_mcp.lillibrain.btree.page import read_interior_node

        keys, children = read_interior_node(memoryview(pager.read_page(root_page_no)))
        assert len(children) >= 2, (
            f"degenerate root: interior root with {len(children)} child(ren) "
            f"and keys={keys} (a one-group split must not build a root)"
        )
    else:
        assert root_type == PAGE_LEAF_TABLE, (
            f"unexpected root page type {root_type:#x}"
        )

    survivors = cursor.full_scan()
    keys = [k for k, _ in survivors]
    expected = sorted(inserted)
    assert keys == expected, f"keys not ascending/complete: {keys} != {expected}"
    assert len(survivors) == len(expected), (
        f"row count {len(survivors)} != expected {len(expected)}"
    )
    for k, payload in survivors:
        assert payload == inserted[k], f"payload corrupted for key {k}"
    check_integrity(pager, raise_on_error=True)


def test_count_cap_genuine_overflow_still_splits_nway(
    lilli_driver: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cursor_module, "LEAF_MAX_CELLS", 4)
    monkeypatch.setattr(constants_module, "LEAF_MAX_CELLS", 4)

    pager, root_page_no = _fresh_tree(tmp_path / "count_cap_real_overflow.db")
    cursor = BtreeCursor(pager, root_page_no)

    inserted: dict[int, bytes] = {}
    pager.begin_write()
    for k in range(1, 6):
        v = _payload(3000, k)
        cursor.insert(k, v)
        inserted[k] = v
    pager.commit()

    root_type = _root_page_type(pager)
    assert root_type == PAGE_INTERIOR_TABLE, (
        "an overflowing leaf must promote to a multi-child interior root"
    )
    from iai_mcp.lillibrain.btree.page import read_interior_node

    root_keys, root_children = read_interior_node(
        memoryview(pager.read_page(root_page_no))
    )
    assert len(root_children) >= 2 and len(root_keys) >= 1, (
        f"real overflow must yield >=2 children / >=1 separator, "
        f"got children={len(root_children)} keys={root_keys}"
    )

    survivors = cursor.full_scan()
    keys = [k for k, _ in survivors]
    expected = sorted(inserted)
    assert keys == expected, f"keys not ascending/complete: {keys} != {expected}"
    assert len(survivors) == len(expected)
    for k, payload in survivors:
        assert payload == inserted[k], f"payload corrupted for key {k}"
    check_integrity(pager, raise_on_error=True)

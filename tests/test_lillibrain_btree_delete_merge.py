from __future__ import annotations

from pathlib import Path

import pytest

from iai_mcp.lillibrain.btree.cursor import BtreeCursor
from iai_mcp.lillibrain.btree.delete import (
    _byte_midpoint_split,
    _merged_leaf_footprint,
)
from iai_mcp.lillibrain.check_integrity import check_integrity
from iai_mcp.lillibrain.constants import PAGE_SIZE
from iai_mcp.lillibrain.pager import Pager


@pytest.fixture()
def lilli_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")


def _fresh_tree(db_path: Path) -> tuple[Pager, int]:
    pager = Pager(db_path)
    return pager, pager.root_page_no


def _payload(n_bytes: int, fill: int) -> bytes:
    return bytes([fill & 0xFF]) * n_bytes


def test_small_payload_merge_redistributes_without_overflow(
    lilli_driver: None, tmp_path: Path
) -> None:
    pager, root_page_no = _fresh_tree(tmp_path / "small_payload.db")
    cursor = BtreeCursor(pager, root_page_no)

    cell_size = 700
    seeded = list(range(1, 21))
    pager.begin_write()
    for k in seeded:
        cursor.insert(k, _payload(cell_size, k))
    pager.commit()

    deleted = [2, 4, 6, 8, 10, 12, 14]
    pager.begin_write()
    for k in deleted:
        cursor.delete(k)
    pager.commit()

    survivors = cursor.full_scan()
    keys = [k for k, _ in survivors]
    expected = [k for k in seeded if k not in deleted]

    assert keys == expected, f"keys not ascending/correct: {keys} != {expected}"
    assert len(survivors) == len(expected), (
        f"row count {len(survivors)} != expected {len(expected)}"
    )
    for k, payload in survivors:
        assert payload == _payload(cell_size, k), f"payload corrupted for key {k}"
    check_integrity(pager, raise_on_error=True)


def test_large_payload_merge_redistributes_without_overflow(
    lilli_driver: None, tmp_path: Path
) -> None:
    pager, root_page_no = _fresh_tree(tmp_path / "records_geometry.db")
    cursor = BtreeCursor(pager, root_page_no)

    cell_size = 1656
    seeded = list(range(1, 11))
    pager.begin_write()
    for k in seeded:
        cursor.insert(k, _payload(cell_size, k))
    pager.commit()

    deleted = [3, 5, 7, 9, 1]
    pager.begin_write()
    for k in deleted:
        cursor.delete(k)
    pager.commit()

    survivors = cursor.full_scan()
    keys = [k for k, _ in survivors]
    expected = [k for k in seeded if k not in deleted]

    assert keys == expected, f"keys not ascending/correct: {keys} != {expected}"
    assert len(survivors) == 5, f"remaining count {len(survivors)} != 5"
    for k, payload in survivors:
        assert payload == _payload(cell_size, k), f"payload corrupted for key {k}"
    check_integrity(pager, raise_on_error=True)


def test_unequal_cell_split_keeps_both_halves_within_page() -> None:
    cells = [
        (1, _payload(7000, 1)),
        (2, _payload(5000, 2)),
        (3, _payload(3000, 3)),
    ]
    left, right = _byte_midpoint_split(cells)

    assert [k for k, _ in left] + [k for k, _ in right] == [1, 2, 3], (
        "split must preserve ascending key order across the boundary"
    )
    assert left and right, "both halves must be non-empty"
    assert _merged_leaf_footprint(left) <= PAGE_SIZE, (
        f"left half overflows page: {_merged_leaf_footprint(left)} > {PAGE_SIZE}"
    )
    assert _merged_leaf_footprint(right) <= PAGE_SIZE, (
        f"right half overflows page: {_merged_leaf_footprint(right)} > {PAGE_SIZE}"
    )


def test_byte_midpoint_split_rejects_under_two_cells() -> None:
    with pytest.raises(ValueError, match="at least 2 cells"):
        _byte_midpoint_split([])
    with pytest.raises(ValueError, match="at least 2 cells"):
        _byte_midpoint_split([(1, _payload(100, 1))])


def test_byte_midpoint_split_both_halves_fit_over_unequal_sizes() -> None:
    sizes_pool = [7000, 6500, 6000, 5000, 4000, 3000, 2000, 1500, 800, 400, 200]
    seen_redistribute = False
    for i, big in enumerate(sizes_pool):
        for j, mid in enumerate(sizes_pool):
            for small in sizes_pool:
                cells = [
                    (1, _payload(big, 1)),
                    (2, _payload(mid, 2)),
                    (3, _payload(small, 3)),
                ]
                if _merged_leaf_footprint(cells) <= PAGE_SIZE:
                    continue
                if not any(
                    _merged_leaf_footprint(cells[:c]) <= PAGE_SIZE
                    and _merged_leaf_footprint(cells[c:]) <= PAGE_SIZE
                    for c in range(1, len(cells))
                ):
                    continue
                left, right = _byte_midpoint_split(cells)
                seen_redistribute = True
                assert [k for k, _ in left] + [k for k, _ in right] == [1, 2, 3]
                assert left and right
                assert _merged_leaf_footprint(left) <= PAGE_SIZE
                assert _merged_leaf_footprint(right) <= PAGE_SIZE
    assert seen_redistribute, "sweep never exercised an overflowing merged set"

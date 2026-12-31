from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from iai_mcp.lillibrain.pager import Journal, Pager

_TRUNK_FIXED_SIZE = 8
_TRUNK_ENTRY_SIZE = 4


@dataclass
class FreelistTrunkPage:
    next_trunk: int
    leaf_pages: list[int] = field(default_factory=list)

    @classmethod
    def decode(cls, data: bytes | bytearray | memoryview) -> FreelistTrunkPage:
        (next_trunk,) = struct.unpack_from(">I", data, 0)
        (leaf_count,) = struct.unpack_from(">I", data, 4)
        leaf_pages: list[int] = []
        for i in range(leaf_count):
            offset = _TRUNK_FIXED_SIZE + i * _TRUNK_ENTRY_SIZE
            (pno,) = struct.unpack_from(">I", data, offset)
            leaf_pages.append(pno)
        return cls(next_trunk=next_trunk, leaf_pages=leaf_pages)

    def encode(self, page_size: int) -> bytes:
        max_leaves = (page_size - _TRUNK_FIXED_SIZE) // _TRUNK_ENTRY_SIZE
        if len(self.leaf_pages) > max_leaves:
            raise ValueError(
                f"FreelistTrunkPage: {len(self.leaf_pages)} leaf entries exceed "
                f"max {max_leaves} for page_size={page_size}"
            )
        buf = bytearray(page_size)
        struct.pack_into(">I", buf, 0, self.next_trunk)
        struct.pack_into(">I", buf, 4, len(self.leaf_pages))
        for i, pno in enumerate(self.leaf_pages):
            struct.pack_into(">I", buf, _TRUNK_FIXED_SIZE + i * _TRUNK_ENTRY_SIZE, pno)
        return bytes(buf)


class FreelistCorruptionError(RuntimeError):
    pass


def alloc_page(pager: Pager, *, journal: Journal | None) -> int:
    first_trunk = pager.read_db_header_field("first_freelist_trunk")

    if first_trunk == 0:
        return pager.extend_file()

    trunk_data = pager.read_page(first_trunk)
    if journal is not None:
        journal.record_before_image(first_trunk, trunk_data)

    if journal is not None:
        journal.record_before_image(1, pager.read_page(1))

    trunk = FreelistTrunkPage.decode(trunk_data)

    if trunk.leaf_pages:
        allocated = trunk.leaf_pages.pop()
        pager.write_page(first_trunk, trunk.encode(pager._page_size))
        freelist_count = pager.read_db_header_field("freelist_count")
        pager.update_db_header("freelist_count", max(0, freelist_count - 1))
        return allocated
    else:
        next_trunk = trunk.next_trunk
        pager.update_db_header("first_freelist_trunk", next_trunk)
        freelist_count = pager.read_db_header_field("freelist_count")
        pager.update_db_header("freelist_count", max(0, freelist_count - 1))
        return first_trunk


def free_page(pager: Pager, page_no: int, *, journal: Journal | None) -> None:
    first_trunk = pager.read_db_header_field("first_freelist_trunk")
    page_size = pager._page_size
    max_leaves = (page_size - _TRUNK_FIXED_SIZE) // _TRUNK_ENTRY_SIZE

    header_data = pager.read_page(1)
    if journal is not None:
        journal.record_before_image(1, header_data)

    if first_trunk == 0:
        new_trunk = FreelistTrunkPage(next_trunk=0, leaf_pages=[])
        pager.write_page(page_no, new_trunk.encode(page_size))
        pager.update_db_header("first_freelist_trunk", page_no)
        freelist_count = pager.read_db_header_field("freelist_count")
        pager.update_db_header("freelist_count", freelist_count + 1)
        return

    trunk_data = pager.read_page(first_trunk)
    trunk = FreelistTrunkPage.decode(trunk_data)

    if len(trunk.leaf_pages) < max_leaves:
        if journal is not None:
            journal.record_before_image(first_trunk, trunk_data)
        trunk.leaf_pages.append(page_no)
        pager.write_page(first_trunk, trunk.encode(page_size))
        freelist_count = pager.read_db_header_field("freelist_count")
        pager.update_db_header("freelist_count", freelist_count + 1)
    else:
        new_trunk = FreelistTrunkPage(next_trunk=first_trunk, leaf_pages=[])
        pager.write_page(page_no, new_trunk.encode(page_size))
        pager.update_db_header("first_freelist_trunk", page_no)
        freelist_count = pager.read_db_header_field("freelist_count")
        pager.update_db_header("freelist_count", freelist_count + 1)


def freelist_pages(pager: Pager) -> set[int]:
    result: set[int] = set()
    db_size = pager.read_db_header_field("db_size")
    trunk_no = pager.read_db_header_field("first_freelist_trunk")
    seen: set[int] = set()

    while trunk_no != 0:
        if trunk_no in seen:
            raise FreelistCorruptionError(
                f"Freelist chain cycle detected: page {trunk_no} repeated "
                f"(seen={sorted(seen)})"
            )
        if trunk_no > db_size:
            raise FreelistCorruptionError(
                f"Freelist trunk page {trunk_no} exceeds db_size={db_size}"
            )
        seen.add(trunk_no)
        result.add(trunk_no)

        trunk_data = pager.read_page(trunk_no)
        trunk = FreelistTrunkPage.decode(trunk_data)

        for leaf_no in trunk.leaf_pages:
            if leaf_no in seen:
                raise FreelistCorruptionError(
                    f"Freelist chain cycle detected: leaf page {leaf_no} repeated "
                    f"(seen={sorted(seen)})"
                )
            seen.add(leaf_no)
            result.add(leaf_no)

        trunk_no = trunk.next_trunk

    return result

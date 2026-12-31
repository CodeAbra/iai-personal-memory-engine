from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING

from iai_mcp.lillibrain.constants import (
    OVERFLOW_DATA_OFFSET,
    OVERFLOW_NEXT_OFFSET,
    OVERFLOW_THRESHOLD,
    PAGE_SIZE,
)
from iai_mcp.lillibrain.freelist import alloc_page, free_page

if TYPE_CHECKING:
    from iai_mcp.lillibrain.pager import Journal, Pager

_OVERFLOW_USABLE: int = PAGE_SIZE - OVERFLOW_DATA_OFFSET


class OverflowChainError(RuntimeError):
    pass


def alloc_overflow_chain(
    pager: Pager,
    journal: Journal | None,
    payload: bytes,
) -> int:
    if not payload:
        raise ValueError("alloc_overflow_chain: payload must be non-empty")

    page_count = math.ceil(len(payload) / _OVERFLOW_USABLE)

    page_nos: list[int] = []
    for _ in range(page_count):
        pno = alloc_page(pager, journal=journal)
        page_nos.append(pno)

    first_page_no = page_nos[0]
    assert first_page_no != 0, "alloc_overflow_chain: freelist returned page 0"

    for i, pno in enumerate(page_nos):
        next_pno = page_nos[i + 1] if i + 1 < page_count else 0
        chunk_start = i * _OVERFLOW_USABLE
        chunk = payload[chunk_start : chunk_start + _OVERFLOW_USABLE]

        buf = bytearray(PAGE_SIZE)
        struct.pack_into(">I", buf, OVERFLOW_NEXT_OFFSET, next_pno)
        buf[OVERFLOW_DATA_OFFSET : OVERFLOW_DATA_OFFSET + len(chunk)] = chunk
        pager.write_page(pno, buf)

    return first_page_no


def read_overflow_chain(
    pager: Pager,
    first_overflow_page: int,
    total_len: int,
) -> bytes:
    db_size = pager.read_db_header_field("db_size")
    chunks: list[bytes] = []
    collected = 0
    current = first_overflow_page
    seen: set[int] = set()

    while current != 0:
        if current in seen:
            raise OverflowChainError(
                f"overflow chain cycle detected at page {current}"
            )
        if current < 1 or current > db_size:
            raise OverflowChainError(
                f"overflow chain: page number {current} out of range "
                f"(db_size={db_size})"
            )
        seen.add(current)

        page_data = pager.read_page(current)
        (next_pg,) = struct.unpack_from(">I", page_data, OVERFLOW_NEXT_OFFSET)

        chunk = bytes(page_data[OVERFLOW_DATA_OFFSET:])
        remaining = total_len - collected
        if next_pg == 0:
            chunk = chunk[:remaining]
        chunks.append(chunk)
        collected += len(chunk)
        current = next_pg

    if collected < total_len:
        raise OverflowChainError(
            f"overflow chain starting at page {first_overflow_page}: "
            f"collected {collected} bytes but declared total_len={total_len}"
        )

    result = b"".join(chunks)
    assert len(result) == total_len, (
        f"overflow reassembly: got {len(result)} bytes, expected {total_len}"
    )
    return result


def free_overflow_chain(
    pager: Pager,
    journal: Journal | None,
    first_overflow_page: int,
) -> None:
    current = first_overflow_page
    seen: set[int] = set()
    while current != 0:
        if current in seen:
            raise OverflowChainError(
                f"overflow chain cycle during free at page {current}"
            )
        seen.add(current)
        page_data = pager.read_page(current)
        (next_pg,) = struct.unpack_from(">I", page_data, OVERFLOW_NEXT_OFFSET)
        free_page(pager, current, journal=journal)
        current = next_pg

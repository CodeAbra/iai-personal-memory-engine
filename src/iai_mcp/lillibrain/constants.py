from __future__ import annotations

import logging
import os

_log = logging.getLogger(__name__)


DB_MAGIC = b"LILLI storage 1\x00"
PAGE_SIZE = 8192
HEADER_SIZE = 100


PAGE_LEAF_TABLE = 0x0D
PAGE_INTERIOR_TABLE = 0x05


LEAF_HEADER_SIZE = 8
INTERIOR_HEADER_SIZE = 12


LEAF_MAX_CELLS: int = int(os.getenv("LILLI_LEAF_MAX_CELLS", "9999"))


HDR_MAGIC_OFFSET = 0
HDR_PAGE_SIZE_OFFSET = 16
HDR_WRITE_VERSION_OFFSET = 18
HDR_READ_VERSION_OFFSET = 19
HDR_DB_SIZE_OFFSET = 28
HDR_FIRST_FREELIST_OFFSET = 32
HDR_FREELIST_COUNT_OFFSET = 36
HDR_SCHEMA_COOKIE_OFFSET = 40


WAL_MAGIC_BE = 0x377F0683
WAL_FORMAT_VERSION = 3_007_000
WAL_HEADER_SIZE = 32
WAL_FRAME_HEADER_SIZE = 24
WAL_WRITE_VERSION = 2
WAL_FRAME_SIZE = WAL_FRAME_HEADER_SIZE + PAGE_SIZE


WAL_AUTOCHECKPOINT_FRAMES = 1_000


OVERFLOW_THRESHOLD: int = PAGE_SIZE - 35

OVERFLOW_NEXT_OFFSET: int = 0

OVERFLOW_DATA_OFFSET: int = 4

# Never written to a page (overflow pages carry no distinguishable type byte; the first four
# bytes are the next-page pointer).
PAGE_TYPE_OVERFLOW: int = 0xFF


MIN_CACHE_KIB = 4096
MAIN_CACHE_KIB = 65536
RO_CONN_CACHE_KIB = 8192


def resolve_cache_size_kib(env_key: str, default_kib: int, env=os.environ) -> int:
    raw = env.get(env_key, str(default_kib))
    try:
        kib = int(raw)
    except (TypeError, ValueError):
        return default_kib
    if kib <= 0:
        return default_kib
    if kib < MIN_CACHE_KIB:
        return MIN_CACHE_KIB
    return kib


RO_AGGREGATE_CEILING_KIB = 4 * MAIN_CACHE_KIB


def resolve_ro_slot_cache_kib(pool_size: int, env=os.environ) -> int:
    resolved = resolve_cache_size_kib(
        "IAI_MCP_RO_CONN_CACHE_SIZE_KIB", RO_CONN_CACHE_KIB, env=env
    )
    per_slot_ceiling = RO_AGGREGATE_CEILING_KIB // max(1, pool_size)
    clamped = max(MIN_CACHE_KIB, min(resolved, per_slot_ceiling))
    if resolved > per_slot_ceiling:
        _log.warning(
            "RO connection cache clamped: %d KiB/slot * pool_size=%d would "
            "exceed the %d KiB aggregate ceiling; using %d KiB/slot instead",
            resolved, pool_size, RO_AGGREGATE_CEILING_KIB, clamped,
        )
    return clamped

from __future__ import annotations

import os
import re
from pathlib import Path


_URI_RE = re.compile(r"^file:(?P<path>[^?]*)")


def _bare_path(path: str) -> str:
    m = _URI_RE.match(path)
    return m.group("path") if m else path


def open_store_conn(
    path: str | Path, *, read_only: bool = False, allow_writer: bool = False
):
    from iai_mcp.hippo._db import _resolve_effective_driver  # noqa: PLC0415

    driver = _resolve_effective_driver(_bare_path(str(path)))
    if driver != "lilli":
        return None

    from iai_mcp.lillibrain.connection import get_lilli_raw_conn  # noqa: PLC0415

    bare = _bare_path(str(path))
    conn = get_lilli_raw_conn(bare, read_only=read_only, allow_writer=allow_writer)
    if conn is None:
        raise RuntimeError(
            f"lilli driver active but no engine connection for {path!r}"
        )
    return conn

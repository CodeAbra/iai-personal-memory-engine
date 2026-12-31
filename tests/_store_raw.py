from __future__ import annotations

import sqlite3
import struct
from pathlib import Path


def open_store_raw(path: str | Path):
    from iai_mcp.hippo._db import _resolve_effective_driver  # noqa: PLC0415

    driver = _resolve_effective_driver(str(path))
    if driver != "lilli":
        return sqlite3.connect(str(path))

    from iai_mcp.lillibrain.connection import get_lilli_raw_conn  # noqa: PLC0415

    conn = get_lilli_raw_conn(str(path), allow_writer=True)
    if conn is None:
        raise RuntimeError(
            f"lilli driver active but no engine connection for {path!r}"
        )
    return conn


def simulate_daemon_reembed(
    store_root: "Path | str",
    *,
    text_fragment: str,
    embedding: "list[float]",
) -> None:
    root = Path(store_root)
    db_path = root / "hippo" / "brain.sqlite3"
    blob = struct.pack(f"<{len(embedding)}f", *embedding)
    from iai_mcp.hippo._raw_open import open_store_conn  # noqa: PLC0415
    _eng = open_store_conn(db_path, allow_writer=True)
    if _eng is not None:
        conn = _eng
    else:
        conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(
            "UPDATE records SET embedding = ?, embedding_pending = 0"
            " WHERE literal_surface LIKE ?",
            (blob, f"%{text_fragment}%"),
        )
        conn.commit()
    finally:
        conn.close()

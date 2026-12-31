from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, Iterator

from iai_mcp import _sqlite_stdlib
from iai_mcp import errors

from iai_mcp.hippo import open_store_conn


DEFAULT_RECORDS_CHUNK_SIZE: int = 2000
DEFAULT_EDGES_CHUNK_SIZE: int = 5000


def open_ro_connection(db_path: Path) -> Any:
    _eng = open_store_conn(db_path, read_only=True)
    if _eng is not None:
        conn = _eng
    else:
        conn = _sqlite_stdlib.connect(
            f"file:{db_path}?mode=ro",
            uri=True,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = _sqlite_stdlib.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA busy_timeout=2000")
    return conn


@contextlib.contextmanager
def read_transaction(conn: Any):
    if not _sqlite_stdlib.is_stdlib_connection(conn):
        yield
        return
    conn.execute("BEGIN DEFERRED")
    try:
        yield
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except errors.Error:
            pass
        raise
    else:
        try:
            conn.execute("COMMIT")
        except errors.Error:
            pass


def iter_records_chunks(
    conn: Any,
    chunk_size: int = DEFAULT_RECORDS_CHUNK_SIZE,
) -> Iterator[list[tuple[str, bytes, str]]]:
    cursor = -1
    sql = (
        "SELECT vec_label, id, embedding, created_at FROM records"
        " WHERE tombstoned_at IS NULL"
        " AND COALESCE(embedding_pending, 0) = 0"
        " AND vec_label > ?"
        " ORDER BY vec_label"
        " LIMIT ?"
    )
    while True:
        rows = conn.execute(sql, (cursor, chunk_size)).fetchall()
        if not rows:
            return
        chunk: list[tuple[str, bytes, str]] = []
        for row in rows:
            chunk.append((
                str(row["id"]),
                bytes(row["embedding"]),
                str(row["created_at"] or ""),
            ))
            cursor = int(row["vec_label"])
        yield chunk
        if len(rows) < chunk_size:
            return


def _fetch_active_ids(conn: Any) -> set[str]:
    sql = (
        "SELECT id FROM records"
        " WHERE tombstoned_at IS NULL"
        " AND COALESCE(embedding_pending, 0) = 0"
    )
    rows = conn.execute(sql).fetchall()
    return {str(row["id"]) for row in rows}


def iter_edges_chunks(
    conn: Any,
    chunk_size: int = DEFAULT_EDGES_CHUNK_SIZE,
) -> Iterator[list[tuple[str, str, float, str]]]:
    active_ids = _fetch_active_ids(conn)

    if not _sqlite_stdlib.is_stdlib_connection(conn):
        sql = "SELECT src, dst, edge_type, weight FROM edges"
        all_rows = conn.execute(sql).fetchall()
        chunk: list[tuple[str, str, float, str]] = []
        for row in all_rows:
            row_src = str(row["src"])
            row_dst = str(row["dst"])
            if row_src in active_ids and row_dst in active_ids:
                chunk.append((
                    row_src, row_dst, float(row["weight"]),
                    str(row["edge_type"]),
                ))
                if len(chunk) >= chunk_size:
                    yield chunk
                    chunk = []
        if chunk:
            yield chunk
        return

    src = ""
    dst = ""
    edge_type = ""
    sql = (
        "SELECT src, dst, edge_type, weight"
        " FROM edges"
        " WHERE (src, dst, edge_type) > (?, ?, ?)"
        " ORDER BY src, dst, edge_type"
        " LIMIT ?"
    )
    while True:
        rows = conn.execute(sql, (src, dst, edge_type, chunk_size)).fetchall()
        if not rows:
            return
        chunk = []
        for row in rows:
            row_src = str(row["src"])
            row_dst = str(row["dst"])
            row_et = str(row["edge_type"])
            src = row_src
            dst = row_dst
            edge_type = row_et
            if row_src in active_ids and row_dst in active_ids:
                chunk.append((row_src, row_dst, float(row["weight"]), row_et))
        if chunk:
            yield chunk
        if len(rows) < chunk_size:
            return

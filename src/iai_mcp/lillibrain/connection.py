from __future__ import annotations

import logging
from iai_mcp import errors
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from iai_mcp.lillibrain.btree.cursor import BtreeCursor
from iai_mcp.lillibrain.btree.page import write_leaf_header
from iai_mcp.lillibrain.constants import (
    RO_CONN_CACHE_KIB,
    resolve_cache_size_kib,
    resolve_ro_slot_cache_kib,
)
from iai_mcp.lillibrain.record import decode_record, encode_record

if TYPE_CHECKING:
    from iai_mcp.lillibrain.pager import Pager
    from iai_mcp.lillibrain.sql.catalog import Catalog

logger = logging.getLogger(__name__)


META_TABLE_PAGE: int = 3


_PAGE_TYPE_LEAF = 0x0D
_PAGE_TYPE_INTERIOR = 0x05


def _page_is_initialised_btree(page: bytearray) -> bool:
    return len(page) > 0 and page[0] in (_PAGE_TYPE_LEAF, _PAGE_TYPE_INTERIOR)


def _meta_cursor(pager: Pager) -> BtreeCursor:
    return BtreeCursor(pager, META_TABLE_PAGE)


def _meta_next_key(pager: Pager) -> int:
    cursor = _meta_cursor(pager)
    rows = cursor.full_scan()
    if not rows:
        return 1
    return rows[-1][0] + 1


def _init_meta_page(pager: Pager) -> None:
    from iai_mcp.lillibrain.constants import PAGE_SIZE  # noqa: PLC0415

    pager.begin_write()
    new_page_no = pager.extend_file()
    if new_page_no != META_TABLE_PAGE:
        pager.rollback()
        raise RuntimeError(
            f"Expected meta table at page {META_TABLE_PAGE}, "
            f"got page {new_page_no}. File may be corrupt."
        )
    page = bytearray(PAGE_SIZE)
    write_leaf_header(page, num_cells=0, cell_content_start=PAGE_SIZE)
    pager.write_page(META_TABLE_PAGE, page)
    pager.commit()
    logger.debug("Initialised meta table at page %d", META_TABLE_PAGE)


def _write_meta_ddl_row(pager: Pager, seq: int, ddl_text: str) -> None:
    key = _meta_next_key(pager)
    payload = encode_record(["ddl", seq, ddl_text])
    cursor = _meta_cursor(pager)
    pager.begin_write()
    cursor.insert(key, payload)
    pager.commit()


def _write_meta_root_row(pager: Pager, table_name: str, root_page_no: int) -> None:
    key = _meta_next_key(pager)
    payload = encode_record(["root", table_name, root_page_no])
    cursor = _meta_cursor(pager)
    pager.begin_write()
    cursor.insert(key, payload)
    pager.commit()


def _read_meta_rows(pager: Pager) -> list[list]:
    cursor = _meta_cursor(pager)
    result: list[list] = []
    for _key, payload in cursor.full_scan():
        values, _ = decode_record(payload, 0)
        result.append(values)
    return result


def _read_hwm_from_meta(pager: Pager, table_name: str) -> int:
    rows = _read_meta_rows(pager)
    hwm = 0
    for row in rows:
        if row and len(row) >= 3 and row[0] == "hwm" and row[1] == table_name:
            hwm = int(row[2])
    return hwm


def _update_hwm_in_meta(
    pager: Pager,
    table_name: str,
    old_meta_key: int | None,
    new_hwm: int,
) -> int:
    cursor = _meta_cursor(pager)
    payload = encode_record(["hwm", table_name, new_hwm])
    pager.begin_write()
    if old_meta_key is None:
        key = _meta_next_key(pager)
        cursor.insert(key, payload)
    else:
        cursor.insert(old_meta_key, payload)
    pager.commit()
    return old_meta_key if old_meta_key is not None else _meta_next_key_after(pager)


def _meta_next_key_after(pager: Pager) -> int:
    cursor = _meta_cursor(pager)
    rows = cursor.full_scan()
    return rows[-1][0] if rows else 1


def _find_hwm_meta_key(pager: Pager, table_name: str) -> int | None:
    cursor = _meta_cursor(pager)
    for key, payload in cursor.full_scan():
        values, _ = decode_record(payload, 0)
        if values and len(values) >= 3 and values[0] == "hwm" and values[1] == table_name:
            return key
    return None


def register_table(
    pager: Pager,
    catalog: Catalog,
    root_map: dict[str, int],
    ddl: str,
) -> int:
    table_name = _extract_table_name(ddl)
    if table_name in root_map:
        if table_name not in catalog._tables:
            from iai_mcp.lillibrain.sql.executor import run  # noqa: PLC0415
            run(ddl, [], pager, catalog, root_map)
        return root_map[table_name]

    from iai_mcp.lillibrain.constants import PAGE_SIZE  # noqa: PLC0415

    existing = _read_meta_rows(pager)
    ddl_rows = [r for r in existing if r and r[0] == "ddl"]
    seq = len(ddl_rows)

    pager.begin_write()
    root_page_no = pager.extend_file()
    root_page = bytearray(PAGE_SIZE)
    write_leaf_header(root_page, num_cells=0, cell_content_start=PAGE_SIZE)
    pager.write_page(root_page_no, root_page)
    pager.commit()

    _write_meta_ddl_row(pager, seq, ddl)
    _write_meta_root_row(pager, table_name, root_page_no)

    from iai_mcp.lillibrain.sql.executor import run  # noqa: PLC0415
    run(ddl, [], pager, catalog, root_map)

    root_map[table_name] = root_page_no

    logger.debug(
        "Registered table %r at root page %d (seq=%d)", table_name, root_page_no, seq
    )
    return root_page_no


def _open_lilli_db(
    db_path: str | Path,
    *,
    embed_dim: int = 0,
) -> tuple[Pager, Catalog, dict[str, int]]:
    from iai_mcp.lillibrain.pager import Pager  # noqa: PLC0415
    from iai_mcp.lillibrain.sql.catalog import Catalog  # noqa: PLC0415

    db_path = Path(db_path)
    pager = Pager(db_path)
    catalog = Catalog()
    root_map: dict[str, int] = {}

    db_size = pager.read_db_header_field("db_size")

    if db_size < META_TABLE_PAGE:
        _init_meta_page(pager)
        logger.debug("_open_lilli_db: fresh file, initialised meta page at %d", META_TABLE_PAGE)
    else:
        page3 = pager.read_page(META_TABLE_PAGE)
        if not _page_is_initialised_btree(page3):
            _init_meta_page(pager)
            logger.debug(
                "_open_lilli_db: page 3 existed but was uninitialised; re-initialised"
            )
        else:
            _replay_meta(pager, catalog, root_map)
            logger.debug(
                "_open_lilli_db: replayed meta table, %d tables restored",
                len(root_map),
            )

    return pager, catalog, root_map


def _replay_meta(
    pager: Pager,
    catalog: Catalog,
    root_map: dict[str, int],
) -> None:
    from iai_mcp.lillibrain.sql.ast_nodes import DDLStmt  # noqa: PLC0415
    from iai_mcp.lillibrain.sql.parser import parse_sql  # noqa: PLC0415

    rows = _read_meta_rows(pager)

    ddl_rows: list[tuple[int, str]] = []
    root_rows: list[tuple[str, int]] = []

    for row in rows:
        if not row:
            continue
        kind = row[0]
        if kind == "ddl" and len(row) >= 3:
            seq = int(row[1])
            ddl_text = str(row[2])
            ddl_rows.append((seq, ddl_text))
        elif kind == "root" and len(row) >= 3:
            table_name = str(row[1])
            root_page_no = int(row[2])
            root_rows.append((table_name, root_page_no))

    ddl_rows.sort(key=lambda t: t[0])
    for _seq, ddl_text in ddl_rows:
        stmt = parse_sql(ddl_text)
        if isinstance(stmt, DDLStmt):
            catalog.apply_ddl(stmt)

    for table_name, root_page_no in root_rows:
        root_map[table_name] = root_page_no

    stale = [name for name in list(root_map) if name not in catalog._tables]
    for name in stale:
        del root_map[name]


def _extract_table_name(ddl: str) -> str:
    import re  # noqa: PLC0415

    match = re.search(
        r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?\[?(\w+)\]?",
        ddl,
        re.IGNORECASE,
    )
    if match is None:
        raise ValueError(f"Cannot extract table name from DDL: {ddl!r}")
    return match.group(1)


def _extract_rename_names(ddl: str) -> tuple[str, str]:
    import re  # noqa: PLC0415

    match = re.search(
        r"ALTER\s+TABLE\s+\[?(\w+)\]?\s+RENAME\s+TO\s+\[?(\w+)\]?",
        ddl,
        re.IGNORECASE,
    )
    if match is None:
        raise ValueError(f"Cannot extract rename names from DDL: {ddl!r}")
    return match.group(1), match.group(2)


def _extract_drop_name(ddl: str) -> str:
    import re  # noqa: PLC0415

    match = re.search(
        r"DROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?\[?(\w+)\]?",
        ddl,
        re.IGNORECASE,
    )
    if match is None:
        raise ValueError(f"Cannot extract table name from DDL: {ddl!r}")
    return match.group(1)


def _find_root_meta_keys(pager: Pager, table_name: str) -> list[int]:
    cursor = _meta_cursor(pager)
    keys: list[int] = []
    for key, payload in cursor.full_scan():
        values, _ = decode_record(payload, 0)
        if values and len(values) >= 3 and values[0] == "root" and values[1] == table_name:
            keys.append(key)
    return keys


import re as _re  # noqa: E402

from iai_mcp.lillibrain.sql.types import SqlNull  # noqa: E402


class LilliBrainRow(dict):
    def __init__(self, data: dict, col_names: list[str]) -> None:
        normalised = {
            k: (None if (v is SqlNull or v is None) else v)
            for k, v in data.items()
        }
        super().__init__(normalised)
        self._col_names: list[str] = col_names

    def __getitem__(self, key: str | int):  # type: ignore[override]
        if isinstance(key, int):
            col = self._col_names[key]
            return super().__getitem__(col)
        return super().__getitem__(key)

    def __iter__(self):  # type: ignore[override]
        for col in self._col_names:
            yield super().__getitem__(col)


class LilliBrainCursor:
    def __init__(
        self,
        rows: list[dict],
        col_names: list[str],
        connection: "LilliBrainConnection | None" = None,
    ) -> None:
        self._col_names: list[str] = col_names
        self._rows: list[LilliBrainRow] = [
            LilliBrainRow(r, col_names) for r in rows
        ]
        self._pos: int = 0
        self.lastrowid: int | None = None
        self._connection: "LilliBrainConnection | None" = connection

    @property
    def description(self) -> tuple:
        return tuple(
            (name, None, None, None, None, None, None)
            for name in self._col_names
        )

    def execute(self, sql: str, params=()) -> "LilliBrainCursor":
        if self._connection is None:
            raise RuntimeError(
                "LilliBrainCursor.execute requires a connection-bound cursor; "
                "obtain one via connection.cursor()"
            )
        result = self._connection.execute(sql, params)
        self._col_names = result._col_names
        self._rows = result._rows
        self._pos = result._pos
        self.lastrowid = result.lastrowid
        return self

    def executemany(self, sql: str, seq_of_params) -> "LilliBrainCursor":
        if self._connection is None:
            raise RuntimeError(
                "LilliBrainCursor.executemany requires a connection-bound cursor; "
                "obtain one via connection.cursor()"
            )
        result = self._connection.executemany(sql, seq_of_params)
        self._col_names = result._col_names
        self._rows = result._rows
        self._pos = result._pos
        self.lastrowid = result.lastrowid
        return self

    def close(self) -> None:
        pass

    def fetchone(self) -> LilliBrainRow | None:
        if self._pos >= len(self._rows):
            return None
        row = self._rows[self._pos]
        self._pos += 1
        return row

    def fetchall(self) -> list[LilliBrainRow]:
        remaining = self._rows[self._pos:]
        self._pos = len(self._rows)
        return remaining

    def fetchmany(self, size: int) -> list[LilliBrainRow]:
        batch = self._rows[self._pos: self._pos + size]
        self._pos += len(batch)
        return batch

    def __iter__(self):
        while self._pos < len(self._rows):
            row = self._rows[self._pos]
            self._pos += 1
            yield row


def _noop(*_args, **_kwargs):  # type: ignore[return]
    pass


class LilliBrainConnection:
    row_factory = None

    _NOOP_PRAGMA_PREFIXES = (
        "PRAGMA SYNCHRONOUS",
        "PRAGMA FOREIGN_KEYS",
    )

    def __init__(
        self,
        pager: "Pager",  # type: ignore[name-defined]
        catalog: "Catalog",  # type: ignore[name-defined]
        root_map: dict[str, int],
    ) -> None:
        self._pager = pager
        self._catalog = catalog
        self._root_map = root_map
        self._in_transaction: bool = False
        self._vec_label_hwm: dict[str, int] = {}
        self._hwm_meta_key: dict[str, int | None] = {}
        self._id_row_cache: dict[str, dict[str, int] | None] = {}
        self._exec_lock = threading.RLock()
        self._query_only: bool = False

    @property
    def in_transaction(self) -> bool:
        return self._in_transaction

    def _suppress_pager_txn(self) -> tuple:
        orig_begin = self._pager.begin_write
        orig_commit = self._pager.commit
        orig_rollback = self._pager.rollback
        self._pager.begin_write = _noop  # type: ignore[method-assign]
        self._pager.commit = _noop  # type: ignore[method-assign]
        self._pager.rollback = _noop  # type: ignore[method-assign]
        return orig_begin, orig_commit, orig_rollback

    def _restore_pager_txn(self, orig: tuple) -> None:
        self._pager.begin_write, self._pager.commit, self._pager.rollback = orig

    def _build_id_row_cache(self, table: str) -> dict[str, int]:
        from iai_mcp.lillibrain.btree.cursor import BtreeCursor  # noqa: PLC0415
        from iai_mcp.lillibrain.record import decode_record  # noqa: PLC0415

        root_page = self._root_map.get(table)
        if root_page is None:
            return {}
        col_names = self._catalog.column_names(table)
        try:
            id_col_idx = col_names.index("id")
        except ValueError:
            return {}
        cursor = BtreeCursor(self._pager, root_page)
        index: dict[str, int] = {}
        for key, payload in cursor.full_scan():
            vals, _ = decode_record(payload, 0)
            if id_col_idx < len(vals):
                id_val = vals[id_col_idx]
                if isinstance(id_val, str):
                    index[id_val] = key
        return index

    def _get_id_index_for_update(self, table: str) -> "dict[str, int] | None":
        cached = self._id_row_cache.get(table)
        if cached is None and table in self._id_row_cache:
            new_cache = self._build_id_row_cache(table)
            self._id_row_cache[table] = new_cache
            return new_cache
        if cached is not None:
            return cached
        new_cache = self._build_id_row_cache(table)
        if new_cache:
            self._id_row_cache[table] = new_cache
        return new_cache if new_cache else None

    def _invalidate_id_cache(self, table: str) -> None:
        if table in self._id_row_cache:
            self._id_row_cache[table] = None  # type: ignore[assignment]

    def _run(
        self, sql: str, params: list, named_params: "dict | None" = None
    ) -> LilliBrainCursor:
        from iai_mcp.lillibrain.sql.executor import run  # noqa: PLC0415

        sql_upper = sql.lstrip().upper()
        is_select = sql_upper.startswith("SELECT ")
        is_update = sql_upper.startswith("UPDATE ")
        is_mutating = is_update or sql_upper.startswith(("INSERT ", "DELETE "))

        _table_for_cache: str | None = None
        if is_mutating:
            import re as _re_local  # noqa: PLC0415
            _m = _re_local.match(
                r"(?:UPDATE|INSERT\s+(?:OR\s+\w+\s+)?INTO|DELETE\s+FROM)\s+(\w+)",
                sql.lstrip(), _re_local.IGNORECASE,
            )
            if _m:
                _table_for_cache = _m.group(1).lower()

        _table_for_select: str | None = None
        if is_select:
            import re as _re_local  # noqa: PLC0415
            _ms = _re_local.search(
                r"FROM\s+(\w+)", sql.lstrip(), _re_local.IGNORECASE,
            )
            if _ms:
                _table_for_select = _ms.group(1).lower()

        id_index: "dict[str, int] | None" = None
        if is_update and _table_for_cache:
            id_index = self._get_id_index_for_update(_table_for_cache)
        elif is_select and _table_for_select:
            id_index = self._get_id_index_for_update(_table_for_select)

        if self._in_transaction:
            orig = self._suppress_pager_txn()
            try:
                rows, col_names = run(
                    sql, params, self._pager, self._catalog, self._root_map,
                    id_index=id_index, named_params=named_params,
                )
            finally:
                self._restore_pager_txn(orig)
        else:
            try:
                rows, col_names = run(
                    sql, params, self._pager, self._catalog, self._root_map,
                    id_index=id_index, named_params=named_params,
                )
            except BaseException:
                try:
                    self._pager.rollback()
                except RuntimeError:
                    pass
                raise

        if _table_for_cache and (
            sql_upper.startswith("INSERT ") or sql_upper.startswith("DELETE ")
        ):
            self._invalidate_id_cache(_table_for_cache)

        return LilliBrainCursor(rows, col_names)

    def execute(self, sql: str, params=()) -> LilliBrainCursor:
        with self._exec_lock:
            sql_stripped = sql.strip()
            sql_upper = sql_stripped.upper()

            if self._query_only and sql_upper.startswith(
                ("INSERT ", "UPDATE ", "DELETE ", "CREATE ", "ALTER ", "DROP ")
            ):
                raise errors.OperationalError("attempt to write a readonly database")

            if sql_upper in (
                "BEGIN",
                "BEGIN DEFERRED",
                "BEGIN IMMEDIATE",
                "BEGIN EXCLUSIVE",
            ):
                if self._in_transaction:
                    raise errors.OperationalError(
                        "cannot start a transaction within a transaction"
                    )
                self._pager.begin_write()
                self._in_transaction = True
                return LilliBrainCursor([], [])

            if sql_upper == "COMMIT":
                self._pager.commit()
                self._in_transaction = False
                return LilliBrainCursor([], [])

            if sql_upper == "ROLLBACK":
                self._pager.rollback()
                self._in_transaction = False
                return LilliBrainCursor([], [])

            if sql_upper.startswith("PRAGMA JOURNAL_MODE"):
                if "=" in sql_upper:
                    mode_part = sql_upper.split("=", 1)[1].strip()
                    if mode_part == "WAL":
                        self._pager.enable_wal_mode()
                return LilliBrainCursor([{"journal_mode": "wal"}], ["journal_mode"])

            if sql_upper == "PRAGMA FOREIGN_KEYS":
                return LilliBrainCursor([{"foreign_keys": 1}], ["foreign_keys"])

            if sql_upper.startswith("PRAGMA BUSY_TIMEOUT"):
                if "=" in sql_stripped:
                    try:
                        self._busy_timeout = int(sql_stripped.split("=", 1)[1].strip())
                    except ValueError:
                        pass
                    return LilliBrainCursor([], [])
                return LilliBrainCursor(
                    [{"busy_timeout": getattr(self, "_busy_timeout", 0)}],
                    ["busy_timeout"],
                )

            if sql_upper.startswith("PRAGMA CACHE_SIZE"):
                if "=" in sql_stripped:
                    page_size = getattr(self._pager, "_page_size", 0) or 1
                    raw = sql_stripped.split("=", 1)[1].strip().rstrip(";").strip()
                    try:
                        value = int(raw)
                    except ValueError:
                        value = 0
                    if value < 0:
                        max_pages: int | None = max(1, (abs(value) * 1024) // page_size)
                    elif value > 0:
                        max_pages = max(1, value)
                    else:
                        max_pages = None
                    self._pager.set_max_cached_pages(max_pages)
                    return LilliBrainCursor([], [])
                return LilliBrainCursor([], [])

            if sql_upper.startswith("PRAGMA WAL_CHECKPOINT"):
                self._pager.checkpoint_wal()
                return LilliBrainCursor([], [])

            if sql_upper.startswith("PRAGMA QUERY_ONLY"):
                if "=" in sql_upper:
                    rhs = sql_upper.split("=", 1)[1].strip().rstrip(";").strip()
                    self._query_only = rhs in ("ON", "1", "TRUE")
                    return LilliBrainCursor([], [])
                return LilliBrainCursor(
                    [{"query_only": int(self._query_only)}], ["query_only"]
                )

            if any(sql_upper.startswith(p) for p in self._NOOP_PRAGMA_PREFIXES):
                return LilliBrainCursor([], [])

            if sql_upper == "VACUUM":
                return LilliBrainCursor([], [])

            m_ti = _re.search(r"PRAGMA\s+TABLE_INFO\s*\(\s*(\w+)\s*\)", sql_stripped, _re.IGNORECASE)
            if m_ti:
                table = m_ti.group(1)
                rows = self._table_info_rows(table)
                return LilliBrainCursor(
                    rows, ["cid", "name", "type", "notnull", "dflt_value", "pk"]
                )

            if "SQLITE_MASTER" in sql_upper:
                tables = sorted(self._catalog._tables)  # type: ignore[attr-defined]
                rows = [{"name": t} for t in tables if not t.startswith("sqlite_")]
                return LilliBrainCursor(rows, ["name"])

            if sql_upper.startswith("CREATE TABLE"):
                ctas_match = _re.match(
                    r"CREATE\s+TABLE\s+(\w+)\s+AS\s+(SELECT\b.*)",
                    sql_stripped,
                    _re.IGNORECASE | _re.DOTALL,
                )
                if ctas_match:
                    new_table = ctas_match.group(1)
                    select_sql = ctas_match.group(2)
                    self._execute_ctas(new_table, select_sql, params)
                    return LilliBrainCursor([], [])
                if self._in_transaction:
                    orig = self._suppress_pager_txn()
                    try:
                        register_table(self._pager, self._catalog, self._root_map, sql_stripped)
                    finally:
                        self._restore_pager_txn(orig)
                else:
                    register_table(self._pager, self._catalog, self._root_map, sql_stripped)
                return LilliBrainCursor([], [])

            if sql_upper.startswith("ALTER TABLE"):
                is_rename = " RENAME " in f" {sql_upper} "
                rename_old = rename_new = None
                rename_root: int | None = None
                if is_rename:
                    rename_old, rename_new = _extract_rename_names(sql_stripped)
                    rename_root = self._root_map.get(rename_old)

                result = self._run(sql_stripped, [])

                if is_rename and rename_root is not None:
                    self._root_map[rename_new] = self._root_map.pop(rename_old)

                existing_rows = _read_meta_rows(self._pager)
                ddl_rows = [r for r in existing_rows if r and r[0] == "ddl"]
                seq = len(ddl_rows)
                if self._in_transaction:
                    cursor = _meta_cursor(self._pager)
                    meta_key = _meta_next_key(self._pager)
                    payload = encode_record(["ddl", seq, sql_stripped])
                    cursor.insert(meta_key, payload)
                    if is_rename and rename_root is not None:
                        root_key = _meta_next_key(self._pager)
                        root_payload = encode_record(["root", rename_new, rename_root])
                        cursor.insert(root_key, root_payload)
                        for stale_key in _find_root_meta_keys(self._pager, rename_old):
                            cursor.delete(stale_key)
                else:
                    _write_meta_ddl_row(self._pager, seq, sql_stripped)
                    if is_rename and rename_root is not None:
                        _write_meta_root_row(self._pager, rename_new, rename_root)
                        stale_root_keys = _find_root_meta_keys(self._pager, rename_old)
                        if stale_root_keys:
                            cursor = _meta_cursor(self._pager)
                            self._pager.begin_write()
                            for stale_key in stale_root_keys:
                                cursor.delete(stale_key)
                            self._pager.commit()
                return result

            if sql_upper.startswith("DROP TABLE"):
                drop_name = _extract_drop_name(sql_stripped)
                result = self._run(sql_stripped, [])

                self._root_map.pop(drop_name, None)

                existing_rows = _read_meta_rows(self._pager)
                ddl_rows = [r for r in existing_rows if r and r[0] == "ddl"]
                seq = len(ddl_rows)
                stale_root_keys = _find_root_meta_keys(self._pager, drop_name)
                if self._in_transaction:
                    cursor = _meta_cursor(self._pager)
                    meta_key = _meta_next_key(self._pager)
                    payload = encode_record(["ddl", seq, sql_stripped])
                    cursor.insert(meta_key, payload)
                    for root_key in stale_root_keys:
                        cursor.delete(root_key)
                else:
                    _write_meta_ddl_row(self._pager, seq, sql_stripped)
                    if stale_root_keys:
                        cursor = _meta_cursor(self._pager)
                        self._pager.begin_write()
                        for root_key in stale_root_keys:
                            cursor.delete(root_key)
                        self._pager.commit()
                return result

            if isinstance(params, Mapping):
                final_sql, _final_params, injected_label = self._maybe_inject_vec_label(
                    sql_stripped, []
                )
                cursor = self._run(final_sql, [], named_params=dict(params))
                cursor.lastrowid = injected_label
                return cursor

            final_sql, final_params, injected_label = self._maybe_inject_vec_label(
                sql_stripped, list(params)
            )
            cursor = self._run(final_sql, final_params)
            cursor.lastrowid = injected_label
            return cursor

    def executemany(self, sql: str, seq_of_params) -> LilliBrainCursor:
        with self._exec_lock:
            seq = list(seq_of_params)
            if not seq:
                return LilliBrainCursor([], [])

            if self._in_transaction:
                for params in seq:
                    row_sql, row_params, _ = self._maybe_inject_vec_label(sql, list(params))
                    self._run(row_sql, row_params)
            else:
                orig = self._suppress_pager_txn()
                self._restore_pager_txn(orig)
                self._pager.begin_write()
                self._in_transaction = True
                orig2 = self._suppress_pager_txn()
                try:
                    for params in seq:
                        row_sql, row_params, _ = self._maybe_inject_vec_label(sql, list(params))
                        self._run(row_sql, row_params)
                except BaseException:
                    self._restore_pager_txn(orig2)
                    self._pager.rollback()
                    self._in_transaction = False
                    raise
                else:
                    self._restore_pager_txn(orig2)
                    self._pager.commit()
                    self._in_transaction = False

            return LilliBrainCursor([], [])

    def cursor(self) -> LilliBrainCursor:
        return LilliBrainCursor([], [], connection=self)

    def commit(self) -> None:
        with self._exec_lock:
            if self._in_transaction:
                self._pager.commit()
                self._in_transaction = False

    def close(self) -> None:
        with self._exec_lock:
            if self._in_transaction:
                try:
                    self._pager.rollback()
                except RuntimeError:
                    pass
                self._in_transaction = False
            self._pager.close()

    def __enter__(self) -> "LilliBrainConnection":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # Matches stdlib sqlite3.Connection.__exit__: commit on success, rollback on
        # error, but leave the connection open and reusable — do NOT close the pager.
        with self._exec_lock:
            if exc_type is None:
                self.commit()
            else:
                if self._in_transaction:
                    try:
                        self._pager.rollback()
                    except RuntimeError:
                        pass
                    self._in_transaction = False

    _INSERT_RE = _re.compile(
        r"INSERT\s+(?:OR\s+\w+\s+)?INTO\s+(\w+)\s*\(([^)]+)\)",
        _re.IGNORECASE,
    )

    def _has_autoincrement_vec_label(self, table: str) -> bool:
        try:
            columns = self._catalog.get(table)  # type: ignore[attr-defined]
        except Exception:
            return False
        return any(
            col.name == "vec_label" and col.primary_key
            for col in columns
        )

    def _ensure_hwm_loaded(self, table: str) -> None:
        if table not in self._vec_label_hwm:
            hwm = _read_hwm_from_meta(self._pager, table)
            self._vec_label_hwm[table] = hwm
            self._hwm_meta_key[table] = _find_hwm_meta_key(self._pager, table)

    def set_vec_label_hwm(self, table: str, value: int) -> None:
        with self._exec_lock:
            self._ensure_hwm_loaded(table)
            if value <= self._vec_label_hwm[table]:
                return
            old_key = self._hwm_meta_key.get(table)
            _update_hwm_in_meta(self._pager, table, old_key, value)
            if old_key is None:
                self._hwm_meta_key[table] = _find_hwm_meta_key(self._pager, table)
            self._vec_label_hwm[table] = value

    def _next_vec_label(self, table: str) -> int:
        self._ensure_hwm_loaded(table)
        hwm = self._vec_label_hwm[table]
        new_label = hwm + 1
        old_key = self._hwm_meta_key.get(table)
        if self._in_transaction:
            cursor = _meta_cursor(self._pager)
            payload = encode_record(["hwm", table, new_label])
            if old_key is None:
                meta_key = _meta_next_key(self._pager)
                cursor.insert(meta_key, payload)
                self._hwm_meta_key[table] = meta_key
            else:
                cursor.insert(old_key, payload)
        else:
            _update_hwm_in_meta(self._pager, table, old_key, new_label)
            if old_key is None:
                self._hwm_meta_key[table] = _find_hwm_meta_key(self._pager, table)
        self._vec_label_hwm[table] = new_label
        return new_label

    def _maybe_inject_vec_label(
        self, sql: str, params: list
    ) -> tuple[str, list, int | None]:
        m = self._INSERT_RE.match(sql)
        if m is None:
            return sql, params, None
        table = m.group(1)
        col_names_raw = [c.strip() for c in m.group(2).split(",")]
        col_names_lower = [c.lower() for c in col_names_raw]
        if "vec_label" in col_names_lower:
            return sql, params, None
        if not self._has_autoincrement_vec_label(table):
            return sql, params, None

        next_label = self._next_vec_label(table)
        new_col_list = "vec_label, " + m.group(2)
        new_sql = sql[: m.start(2)] + new_col_list + sql[m.end(2):]
        new_sql = _re.sub(
            r"VALUES\s*\(",
            "VALUES (??, ",
            new_sql,
            count=1,
            flags=_re.IGNORECASE,
        ).replace("??", "?", 1)
        new_params = [next_label] + params
        logger.debug(
            "_inject_vec_label: table=%r label=%d", table, next_label
        )
        return new_sql, new_params, next_label

    def raw_conn(self, *, read_only: bool = False) -> "LilliBrainRawConn":
        return LilliBrainRawConn(self, read_only=read_only)

    def _execute_ctas(
        self, new_table: str, select_sql: str, params: tuple | list
    ) -> None:
        from iai_mcp.lillibrain.sql.executor import run as _run_sql  # noqa: PLC0415

        rows, col_names = _run_sql(
            select_sql,
            list(params),
            self._pager,
            self._catalog,
            self._root_map,
        )

        col_defs = ", ".join(f"{c} TEXT" for c in col_names)
        create_ddl = f"CREATE TABLE {new_table} ({col_defs})"

        if self._in_transaction:
            orig = self._suppress_pager_txn()
            try:
                register_table(self._pager, self._catalog, self._root_map, create_ddl)
            finally:
                self._restore_pager_txn(orig)
        else:
            register_table(self._pager, self._catalog, self._root_map, create_ddl)

        if rows and col_names:
            placeholders = ", ".join("?" * len(col_names))
            col_list = ", ".join(col_names)
            insert_sql = f"INSERT INTO {new_table} ({col_list}) VALUES ({placeholders})"
            for row in rows:
                row_params = [row.get(c) for c in col_names]
                self._run(insert_sql, row_params)

        logger.debug(
            "CTAS: created %r with %d columns, %d rows",
            new_table, len(col_names), len(rows),
        )

    def _table_info_rows(self, table: str) -> list[dict]:
        try:
            columns = self._catalog.get(table)  # type: ignore[attr-defined]
        except Exception:
            return []
        result = []
        for i, col in enumerate(columns):
            result.append({
                "cid": i,
                "name": col.name,
                "type": col.affinity if hasattr(col, "affinity") else col.col_type,
                "notnull": int(not col.nullable),
                "dflt_value": None,
                "pk": int(col.primary_key),
            })
        return result


class LilliBrainRawConn:
    """Production paths include daemon-down recall and runtime-graph RO export."""

    row_factory = None

    def __init__(self, conn: LilliBrainConnection, *, read_only: bool = False) -> None:
        self._conn = conn
        self._ro: bool = read_only

    def execute(self, sql: str, params=()) -> LilliBrainCursor:
        sql_stripped = sql.strip()
        sql_upper = sql_stripped.upper()
        # Intercept PRAGMA query_only at the adapter — do NOT forward to the shared
        # writer connection.
        if sql_upper.startswith("PRAGMA QUERY_ONLY"):
            if "=" in sql_upper:
                rhs = sql_upper.split("=", 1)[1].strip().rstrip(";").strip()
                self._ro = rhs in ("ON", "1", "TRUE")
                return LilliBrainCursor([], [])
            return LilliBrainCursor(
                [{"query_only": int(self._ro)}], ["query_only"]
            )
        if self._ro and sql_upper.startswith(
            ("INSERT ", "UPDATE ", "DELETE ", "CREATE ", "ALTER ", "DROP ")
        ):
            raise errors.OperationalError("attempt to write a readonly database")
        return self._conn.execute(sql, params)

    def commit(self) -> None:
        pass

    def close(self) -> None:
        pass


class _OwnedLilliBrainRawConn(LilliBrainRawConn):
    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001
            pass


class _OwnedEngineRawConn:
    row_factory = None

    def __init__(
        self,
        engine_conn,
        *,
        read_only: bool = False,
        path: str | None = None,
        ro_pool_size: int | None = None,
    ) -> None:
        self._engine_conn = engine_conn
        self._read_only = read_only
        self._path = path
        self._raw = engine_conn.raw_conn(read_only=read_only)
        if read_only and ro_pool_size is not None:
            _ro_cache_kib = resolve_ro_slot_cache_kib(ro_pool_size)
        else:
            _ro_cache_kib = resolve_cache_size_kib(
                "IAI_MCP_RO_CONN_CACHE_SIZE_KIB", RO_CONN_CACHE_KIB
            )
        try:
            self._raw.execute(f"PRAGMA cache_size=-{_ro_cache_kib}")
        except Exception:
            try:
                self._raw.close()
            except Exception:  # noqa: BLE001
                pass
            engine_conn.close()
            raise
        if not read_only and path is not None:
            register_lilli_conn(path, engine_conn)

    def execute(self, sql: str, params=()):
        return self._raw.execute(sql, params)

    def refresh(self) -> bool:
        return bool(self._raw.refresh())

    def col_index_ready(self, table: str) -> bool:
        return bool(self._raw.col_index_ready(table))

    def id_index_ready(self, table: str) -> bool:
        return bool(self._raw.id_index_ready(table))

    def cells_visited_count(self) -> int:
        return int(self._raw.cells_visited_count())

    def commit(self) -> None:
        if self._read_only:
            return
        self._engine_conn.commit()

    def close(self) -> None:
        raw_close = getattr(self._raw, "close", None)
        if callable(raw_close):
            try:
                raw_close()
            except Exception:  # noqa: BLE001
                pass
        if not self._read_only and self._path is not None:
            try:
                self._engine_conn.close()
            finally:
                deregister_lilli_conn(self._path, self._engine_conn)
            return
        try:
            self._engine_conn.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "_OwnedEngineRawConn":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        # Release the engine connection (and its exclusive advisory lock) on every exit
        # path, including an exception — a writer raw open must not rely on garbage
        # collection to free the lock.
        self.close()
        return False


_LILLI_CONN_REGISTRY: dict[str, "LilliBrainConnection"] = {}


def register_lilli_conn(path: str, conn: "LilliBrainConnection") -> None:
    existing = _LILLI_CONN_REGISTRY.get(path)
    if existing is not None and existing is not conn:
        return
    _LILLI_CONN_REGISTRY[path] = conn


def deregister_lilli_conn(path: str, conn: "LilliBrainConnection | None" = None) -> None:
    if conn is None:
        _LILLI_CONN_REGISTRY.pop(path, None)
    elif _LILLI_CONN_REGISTRY.get(path) is conn:
        _LILLI_CONN_REGISTRY.pop(path, None)


def get_lilli_engine_conn(path: str):
    conn = _LILLI_CONN_REGISTRY.get(path)
    if conn is None:
        return None
    is_closed = getattr(conn, "is_closed", False)
    if is_closed:
        if _LILLI_CONN_REGISTRY.get(path) is conn:
            _LILLI_CONN_REGISTRY.pop(path, None)
        return None
    share = getattr(conn, "share", None)
    if callable(share):
        return share()
    return conn


_RAW_WRITER_FENCE_MESSAGE = (
    "A raw writer connection bypasses the read-only pool's generation fence; a "
    "mutation through it is NOT seen by warm pooled readers. For mutations that "
    "must be visible to read-path readers, use the proxy writer connection "
    "(store.db._conn). If a raw writer is required (at-rest test "
    "writes), pass allow_writer=True and, when readers must observe the write, "
    "invalidate the owning store's read-only pool for that path after committing."
)


def get_lilli_raw_conn(
    path: str,
    *,
    read_only: bool = False,
    allow_writer: bool = False,
    ro_pool_size: int | None = None,
) -> "LilliBrainRawConn | None":
    conn = get_lilli_engine_conn(path)
    if conn is not None:
        if not read_only:
            if not allow_writer:
                raise errors.DatabaseError(_RAW_WRITER_FENCE_MESSAGE)
            return conn.raw_conn(read_only=False)
        try:
            from iai_mcp_native import engine as _engine  # noqa: PLC0415

            engine_conn = _engine.Connection.open_read_only(str(path), 0)
            # NEVER wait on a busy writer for this: adoption is only an accelerator,
            # and a blocking export stalls every RO open (and with it the recall
            # path) for the length of the writer's op.
            try:
                _try_export = getattr(conn, "try_export_built_indexes", None)
                _snap = (
                    _try_export()
                    if callable(_try_export)
                    else conn.export_built_indexes()
                )
                if _snap is not None:
                    engine_conn.adopt_built_indexes(_snap)
            except Exception:  # noqa: BLE001
                pass
            return _OwnedEngineRawConn(
                engine_conn, read_only=True, path=str(path), ro_pool_size=ro_pool_size
            )
        except errors.DatabaseError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise errors.DatabaseError(
                f"file is not a database (corrupt lilli file): {path}"
            ) from exc

    from pathlib import Path as _Path  # noqa: PLC0415

    p = _Path(path)
    if not p.exists():
        return None
    if not read_only and not allow_writer:
        raise errors.DatabaseError(_RAW_WRITER_FENCE_MESSAGE)
    try:
        with p.open("rb") as _fh:
            header = _fh.read(16)
    except OSError:
        return None
    if header[:6] == b"SQLite":
        return None

    try:
        from iai_mcp_native import engine as _engine  # noqa: PLC0415

        if read_only:
            engine_conn = _engine.Connection.open_read_only(str(path), 0)
        else:
            engine_conn = _engine.Connection.open(str(path), 0)
        return _OwnedEngineRawConn(
            engine_conn,
            read_only=read_only,
            path=str(path),
            ro_pool_size=ro_pool_size if read_only else None,
        )
    except errors.DatabaseError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise errors.DatabaseError(
            f"file is not a database (corrupt lilli file): {path}"
        ) from exc

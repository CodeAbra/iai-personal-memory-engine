from __future__ import annotations

import logging
import re as _re
from iai_mcp import errors
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from iai_mcp.lillibrain.constants import PAGE_SIZE
from iai_mcp.lillibrain.record import decode_record, decode_record_projected, encode_record
from iai_mcp.lillibrain.sql.types import (
    SqlNull,
    sql_and,
    sql_compare,
    sql_is_null,
    sql_not,
    sql_or,
)

if TYPE_CHECKING:
    from iai_mcp.lillibrain.btree.cursor import BtreeCursor
    from iai_mcp.lillibrain.pager import Pager
    from iai_mcp.lillibrain.sql.ast_nodes import Expr
    from iai_mcp.lillibrain.sql.catalog import Catalog
    from iai_mcp.lillibrain.sql.planner import PhysicalPlan

logger = logging.getLogger(__name__)


Row = dict[str, Any]


_ROWID = "rowid"
_ROWID_SOURCE = "vec_label"
_ROWKEY = "_rowkey"


def seq_scan(
    cursor: BtreeCursor,
    catalog: Catalog,
    table: str,
) -> Iterator[Row]:
    col_names = catalog.column_names(table)
    for btree_key, payload in cursor.full_scan():
        values, _ = decode_record(payload, 0)
        while len(values) < len(col_names):
            values.append(SqlNull)
        row = dict(zip(col_names, values))
        row["_rowkey"] = btree_key
        yield row


def seq_scan_projected(
    cursor: BtreeCursor,
    catalog: Catalog,
    table: str,
    decode_indices: "frozenset[int]",
    all_col_names: list[str],
) -> Iterator[Row]:
    import struct as _struct  # noqa: PLC0415

    from iai_mcp.lillibrain.btree.overflow import read_overflow_chain  # noqa: PLC0415
    from iai_mcp.lillibrain.btree.page import (  # noqa: PLC0415
        _LEAF_PTR_ARRAY_START,
        get_next_leaf,
        read_leaf_header,
    )
    from iai_mcp.lillibrain.constants import OVERFLOW_THRESHOLD  # noqa: PLC0415
    from iai_mcp.lillibrain.record import decode_varint  # noqa: PLC0415

    n_catalog = len(all_col_names)
    pager = cursor._pager

    page_no = cursor._leftmost_leaf()
    while page_no != 0:
        page_buf = pager.read_page(page_no)
        page_mv = memoryview(page_buf)
        num_cells, _ccs, _fb, _frag = read_leaf_header(page_mv)

        for i in range(num_cells):
            (ptr,) = _struct.unpack_from(">H", page_mv, _LEAF_PTR_ARRAY_START + i * 2)
            _key, kn = decode_varint(page_mv, ptr)
            payload_len, vn = decode_varint(page_mv, ptr + kn)
            payload_start = ptr + kn + vn

            if payload_len > OVERFLOW_THRESHOLD:
                (first_ovf,) = _struct.unpack_from(">I", page_mv, payload_start)
                payload: bytes | memoryview = read_overflow_chain(pager, first_ovf, payload_len)
            else:
                payload = page_mv[payload_start : payload_start + payload_len]

            by_index, _ = decode_record_projected(payload, 0, decode_indices)
            row: Row = {}
            for idx in decode_indices:
                if idx < n_catalog:
                    row[all_col_names[idx]] = by_index.get(idx, SqlNull)
            row["_rowkey"] = _key
            yield row

        page_no = get_next_leaf(pager, page_no)


def count_leaf_cells(cursor: BtreeCursor) -> int:
    from iai_mcp.lillibrain.btree.page import (  # noqa: PLC0415
        get_next_leaf,
        read_leaf_header,
    )

    pager = cursor._pager
    total = 0
    page_no = cursor._leftmost_leaf()
    while page_no != 0:
        page_buf = pager.read_page(page_no)
        num_cells, _ccs, _fb, _frag = read_leaf_header(memoryview(page_buf))
        total += num_cells
        page_no = get_next_leaf(pager, page_no)
    return total


def filter_op(
    source: Iterator[Row],
    predicate: Expr,
    params: list,
) -> Iterator[Row]:
    for row in source:
        result = eval_expr(predicate, row, params)
        if result is not SqlNull and result:
            yield row


def project_op(
    source: Iterator[Row],
    columns: list[str],
) -> Iterator[Row]:
    for row in source:
        if columns == ["*"]:
            # Strip internal bookkeeping keys that must not appear in results.
            if _ROWKEY in row or _ROWID in row:
                row = {k: v for k, v in row.items() if k not in (_ROWKEY, _ROWID)}
            yield row
        else:
            yield {c: row[c] for c in columns}


def limit_op(
    source: Iterator[Row],
    n: int,
) -> Iterator[Row]:
    for i, row in enumerate(source):
        if i >= n:
            return
        yield row


_CLASS_NULL = 0
_CLASS_NUMBER = 1
_CLASS_TEXT = 2
_CLASS_BLOB = 3


def _order_key(value: object) -> tuple[int, object]:
    if value is SqlNull or value is None:
        return (_CLASS_NULL, 0)
    if isinstance(value, bool):
        return (_CLASS_NUMBER, int(value))
    if isinstance(value, (int, float)):
        return (_CLASS_NUMBER, value)
    if isinstance(value, str):
        return (_CLASS_TEXT, value)
    if isinstance(value, memoryview):
        return (_CLASS_BLOB, value.tobytes())
    if isinstance(value, (bytes, bytearray)):
        return (_CLASS_BLOB, bytes(value))
    return (_CLASS_NUMBER, value)


class _Descending:
    __slots__ = ("key",)

    def __init__(self, key: tuple[int, object]) -> None:
        self.key = key

    def __lt__(self, other: "_Descending") -> bool:
        return other.key < self.key

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Descending) and other.key == self.key


def _sort_value(row: Row, col: str, as_datetime: bool) -> object:
    val = row.get(col, SqlNull)
    if as_datetime:
        return _datetime_scalar(val)
    return val


def _order_by(rows: list[Row], col: str, desc: bool, as_datetime: bool = False) -> list[Row]:
    if desc:
        rows.sort(key=lambda r: _Descending(_order_key(_sort_value(r, col, as_datetime))))
    else:
        rows.sort(key=lambda r: _order_key(_sort_value(r, col, as_datetime)))
    return rows


def _order_by_keys(rows: list[Row], keys: list[tuple[str, bool, bool]]) -> list[Row]:
    def composite(r: Row) -> tuple:
        parts: list[object] = []
        for col, desc, as_datetime in keys:
            k = _order_key(_sort_value(r, col, as_datetime))
            parts.append(_Descending(k) if desc else k)
        return tuple(parts)

    rows.sort(key=composite)
    return rows


def _resolve_rowid(row: Row) -> Row:
    if _ROWID_SOURCE in row:
        row[_ROWID] = row[_ROWID_SOURCE]
    else:
        row[_ROWID] = row.get(_ROWKEY, SqlNull)
    return row


def eval_expr(expr: Expr, row: Row, params: list) -> object:
    """Caller must supply params as a mutable list; consumed items are popped from the front via a shared mutable context (passed as a list, not an index)."""
    from iai_mcp.lillibrain.sql.ast_nodes import (  # noqa: PLC0415
        BinOp,
        Coalesce,
        ColumnRef,
        ExcludedRef,
        FuncCall,
        InList,
        IsNull,
        Literal,
        UnaryOp,
    )

    if isinstance(expr, Literal):
        return expr.value

    if isinstance(expr, ColumnRef):
        val = row.get(expr.name)
        return SqlNull if val is None else val

    if isinstance(expr, ExcludedRef):
        return SqlNull

    if isinstance(expr, BinOp):
        op = expr.op.upper()
        if op == "AND":
            left_val = eval_expr(expr.left, row, params)
            right_val = eval_expr(expr.right, row, params)
            return sql_and(left_val, right_val)
        if op == "OR":
            left_val = eval_expr(expr.left, row, params)
            right_val = eval_expr(expr.right, row, params)
            return sql_or(left_val, right_val)
        if op == "LIKE":
            left_val = eval_expr(expr.left, row, params)
            right_val = eval_expr(expr.right, row, params)
            return _sql_like(left_val, right_val)
        if op == "NOT LIKE":
            left_val = eval_expr(expr.left, row, params)
            right_val = eval_expr(expr.right, row, params)
            result = _sql_like(left_val, right_val)
            return sql_not(result)
        left_val = eval_expr(expr.left, row, params)
        right_val = eval_expr(expr.right, row, params)
        left_val, right_val = _coerce_for_compare(left_val, right_val)
        return sql_compare(op, left_val, right_val)

    if isinstance(expr, UnaryOp):
        operand_val = eval_expr(expr.operand, row, params)
        if expr.op.upper() == "NOT":
            return sql_not(operand_val)
        raise ValueError(f"eval_expr: unknown unary op {expr.op!r}")

    if isinstance(expr, IsNull):
        operand_val = eval_expr(expr.operand, row, params)
        is_null = sql_is_null(operand_val)
        return not is_null if expr.negated else is_null

    if isinstance(expr, InList):
        operand_val = eval_expr(expr.operand, row, params)
        if operand_val is SqlNull:
            return SqlNull
        found_null = False
        for item_expr in expr.items:
            item_val = eval_expr(item_expr, row, params)
            if item_val is SqlNull:
                found_null = True
                continue
            if sql_compare("=", operand_val, item_val) is True:
                return True
        return SqlNull if found_null else False

    if isinstance(expr, Coalesce):
        for arg_expr in expr.args:
            arg_val = eval_expr(arg_expr, row, params)
            if arg_val is not SqlNull:
                return arg_val
        return SqlNull

    if isinstance(expr, FuncCall):
        if expr.name == "datetime":
            arg_val = eval_expr(expr.args[0], row, params)
            return _datetime_scalar(arg_val)
        raise ValueError(f"eval_expr: unsupported scalar function {expr.name!r}")

    raise ValueError(f"eval_expr: unknown expression type {type(expr).__name__!r}")


def _datetime_scalar(value: object) -> object:
    if value is SqlNull or value is None:
        return SqlNull
    import datetime as _datetime  # noqa: PLC0415

    if isinstance(value, _datetime.datetime):
        dt = value
    elif isinstance(value, _datetime.date):
        dt = _datetime.datetime(value.year, value.month, value.day)
    else:
        text = str(value).replace("Z", "+00:00").replace(" ", "T")
        try:
            dt = _datetime.datetime.fromisoformat(text)
        except ValueError:
            return SqlNull
    if dt.tzinfo is not None:
        dt = dt.astimezone(_datetime.timezone.utc).replace(tzinfo=None)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _collect_column_names(expr: "Expr") -> set[str]:
    from iai_mcp.lillibrain.sql.ast_nodes import (  # noqa: PLC0415
        BinOp,
        Coalesce,
        ColumnRef,
        FuncCall,
        InList,
        IsNull,
        UnaryOp,
    )

    if isinstance(expr, ColumnRef):
        return {expr.name}
    if isinstance(expr, BinOp):
        return _collect_column_names(expr.left) | _collect_column_names(expr.right)
    if isinstance(expr, UnaryOp):
        return _collect_column_names(expr.operand)
    if isinstance(expr, IsNull):
        return _collect_column_names(expr.operand)
    if isinstance(expr, InList):
        names: set[str] = _collect_column_names(expr.operand)
        for item in expr.items:
            names |= _collect_column_names(item)
        return names
    if isinstance(expr, Coalesce):
        coalesce_names: set[str] = set()
        for arg in expr.args:
            coalesce_names |= _collect_column_names(arg)
        return coalesce_names
    if isinstance(expr, FuncCall):
        func_names: set[str] = set()
        for arg in expr.args:
            func_names |= _collect_column_names(arg)
        return func_names
    return set()


def _coerce_for_compare(a: object, b: object) -> tuple[object, object]:
    if isinstance(a, int) and isinstance(b, str):
        try:
            return a, int(b)
        except (ValueError, TypeError):
            pass
    if isinstance(a, str) and isinstance(b, int):
        try:
            return int(a), b
        except (ValueError, TypeError):
            pass
    return a, b


def _sql_like(value: object, pattern: object) -> object:
    if value is SqlNull or pattern is SqlNull:
        return SqlNull
    if not isinstance(pattern, str):
        return False
    if not isinstance(value, str):
        value = str(value)
    _REGEX_META = frozenset(r"\.^$*+?{}[]|()")
    parts: list[str] = ["^"]
    for ch in pattern:
        if ch == "%":
            parts.append(".*")
        elif ch == "_":
            parts.append(".")
        elif ch in _REGEX_META:
            parts.append(_re.escape(ch))
        else:
            parts.append(ch)
    parts.append("$")
    regex = "".join(parts)
    return bool(_re.match(regex, value, _re.IGNORECASE))


def _bind_params(
    expr: Expr,
    params_queue: list,
    named: "dict | None" = None,
    seen: "dict | None" = None,
) -> Expr:
    from iai_mcp.lillibrain.sql.ast_nodes import (  # noqa: PLC0415
        BinOp,
        Coalesce,
        ExcludedRef,
        FuncCall,
        InList,
        IsNull,
        Literal,
        NamedParam,
        UnaryOp,
    )

    if seen is None:
        seen = {"positional": False, "named": False}

    if isinstance(expr, NamedParam):
        if named is None:
            raise errors.ProgrammingError(
                "bind_params: a :name placeholder requires a dict param "
                f"(none supplied for {expr.name!r})"
            )
        if expr.name not in named:
            raise errors.ProgrammingError(
                f"bind_params: no value supplied for named parameter {expr.name!r}"
            )
        seen["named"] = True
        if seen["positional"]:
            raise errors.ProgrammingError(
                "bind_params: cannot mix named (:name) and positional (?) "
                "parameters in one statement"
            )
        val = named[expr.name]
        return Literal(SqlNull if val is None else val)

    if isinstance(expr, Literal):
        if expr.value == "?":
            seen["positional"] = True
            if seen["named"]:
                raise errors.ProgrammingError(
                    "bind_params: cannot mix named (:name) and positional (?) "
                    "parameters in one statement"
                )
            if not params_queue:
                raise errors.ProgrammingError(
                    "bind_params: too few bound parameters for '?' placeholders"
                )
            val = params_queue.pop(0)
            return Literal(SqlNull if val is None else val)
        return expr

    if isinstance(expr, BinOp):
        return BinOp(
            expr.op,
            _bind_params(expr.left, params_queue, named, seen),
            _bind_params(expr.right, params_queue, named, seen),
        )

    if isinstance(expr, UnaryOp):
        return UnaryOp(expr.op, _bind_params(expr.operand, params_queue, named, seen))

    if isinstance(expr, IsNull):
        return IsNull(_bind_params(expr.operand, params_queue, named, seen), expr.negated)

    if isinstance(expr, InList):
        return InList(
            _bind_params(expr.operand, params_queue, named, seen),
            [_bind_params(item, params_queue, named, seen) for item in expr.items],
        )

    if isinstance(expr, Coalesce):
        return Coalesce([_bind_params(arg, params_queue, named, seen) for arg in expr.args])

    if isinstance(expr, FuncCall):
        return FuncCall(
            expr.name,
            [_bind_params(arg, params_queue, named, seen) for arg in expr.args],
        )

    return expr


def _bind_value_expr(expr: Expr, params_queue: list) -> Expr:
    from iai_mcp.lillibrain.sql.ast_nodes import Literal  # noqa: PLC0415

    if isinstance(expr, Literal) and expr.value == "?":
        if not params_queue:
            raise ValueError("bind_value_expr: too few bound parameters")
        val = params_queue.pop(0)
        return Literal(SqlNull if val is None else val)
    return expr


def execute(
    plan: PhysicalPlan,
    pager: Pager,
    root_map: dict[str, int],
    id_index: "dict[str, int] | None" = None,
) -> tuple[list[Row], list[str]]:
    if plan.scan_type == "constant":
        return _execute_constant(plan, pager)

    if plan.stmt_type == "ddl":
        return ([], [])

    table = plan.table
    if table not in root_map:
        raise ValueError(f"execute: unknown table {table!r}")

    root_page_no = root_map[table]

    from iai_mcp.lillibrain.btree.cursor import BtreeCursor  # noqa: PLC0415
    from iai_mcp.lillibrain.sql.catalog import Catalog  # noqa: PLC0415

    catalog: Catalog = getattr(plan, "_catalog", None)  # type: ignore[assignment]
    if catalog is None:
        raise ValueError(
            "execute: no catalog attached to plan; use run() instead of execute() directly"
        )

    cursor = BtreeCursor(pager, root_page_no)

    if plan.stmt_type == "select":
        return _execute_select(plan, cursor, catalog, table, pager, id_index=id_index)
    if plan.stmt_type == "insert":
        return _execute_insert(plan, cursor, catalog, table, pager)
    if plan.stmt_type == "update":
        return _execute_update(plan, cursor, catalog, table, pager, id_index=id_index)
    if plan.stmt_type == "delete":
        return _execute_delete(plan, cursor, catalog, table, pager)

    raise ValueError(f"execute: unsupported stmt_type {plan.stmt_type!r}")


def _execute_constant(
    plan: PhysicalPlan,
    pager: Pager,
) -> tuple[list[Row], list[str]]:
    try:
        page_count = pager.read_db_header_field("db_size")
    except Exception:
        page_count = 0

    estimate = page_count * PAGE_SIZE

    col_name = plan.aggregate_column or "pgsize"
    row: Row = {col_name: estimate}
    logger.debug("executor.constant: dbstat estimate=%d bytes", estimate)
    return ([row], [col_name])


def _execute_select_exprs(
    plan: PhysicalPlan,
    cursor: BtreeCursor,
    catalog: Catalog,
    table: str,
    col_names: list[str],
    bound_select_exprs: list[tuple[Expr, str]],
    bound_where: "Expr | None",
    effective_limit: int | None,
    effective_offset: int | None = None,
) -> tuple[list[Row], list[str]]:
    name_to_idx = {name: i for i, name in enumerate(col_names)}
    aliases = [alias for _, alias in bound_select_exprs]

    needed_names: set[str] = set()
    selects_rowid = False
    for expr, _ in bound_select_exprs:
        expr_names = _collect_column_names(expr)
        needed_names |= expr_names
        if _ROWID in expr_names:
            selects_rowid = True
    if bound_where is not None:
        needed_names |= _collect_column_names(bound_where)
    if plan.order_by_col is not None:
        needed_names.add(plan.order_by_col)
    if plan.order_by_col2 is not None:
        needed_names.add(plan.order_by_col2)

    decode_indices_set: set[int] = {
        name_to_idx[n] for n in needed_names if n in name_to_idx
    }
    if (selects_rowid or plan.order_by_col == _ROWID) and _ROWID_SOURCE in name_to_idx:
        decode_indices_set.add(name_to_idx[_ROWID_SOURCE])
    decode_indices = frozenset(decode_indices_set)

    source: Iterator[Row] = seq_scan_projected(
        cursor, catalog, table, decode_indices, col_names
    )
    if bound_where is not None:
        source = filter_op(source, bound_where, [])

    if plan.order_by_col is not None:
        def _sort_col_exprs(c: str) -> str:
            if c != _ROWID:
                return c
            return _ROWID_SOURCE if _ROWID_SOURCE in name_to_idx else _ROWKEY

        if plan.order_by_col2 is not None:
            sort_keys_exprs = [
                (_sort_col_exprs(plan.order_by_col), plan.order_by_desc, plan.order_by_datetime),
                (_sort_col_exprs(plan.order_by_col2), plan.order_by_desc2, plan.order_by_datetime2),
            ]
            source = iter(_order_by_keys(list(source), sort_keys_exprs))
        else:
            source = iter(_order_by(
                list(source), _sort_col_exprs(plan.order_by_col),
                plan.order_by_desc, plan.order_by_datetime,
            ))

    materialised = list(source)
    if selects_rowid or plan.order_by_col == _ROWID:
        for row in materialised:
            _resolve_rowid(row)

    out_rows: list[Row] = []
    for row in materialised:
        out_rows.append(
            {alias: eval_expr(expr, row, []) for expr, alias in bound_select_exprs}
        )

    if effective_limit == 0:
        return ([], aliases)
    if effective_offset is not None and effective_offset > 0:
        out_rows = out_rows[effective_offset:]
    if effective_limit is not None and effective_limit > 0:
        out_rows = out_rows[:effective_limit]

    logger.debug(
        "executor.select_exprs: table=%r rows=%d aliases=%r",
        table, len(out_rows), aliases,
    )
    return (out_rows, aliases)


def _execute_group_by(
    plan: PhysicalPlan,
    cursor: BtreeCursor,
    catalog: Catalog,
    table: str,
    bound_where: "Expr | None",
    effective_limit: int | None,
    effective_offset: int | None = None,
) -> tuple[list[Row], list[str]]:
    group_col = plan.group_by_col
    assert group_col is not None

    source: Iterator[Row] = seq_scan(cursor, catalog, table)
    if bound_where is not None:
        source = filter_op(source, bound_where, [])

    if plan.group_select:
        projection: list[tuple[str, str, str]] = list(plan.group_select)
    else:
        projection = [("col", c, c) for c in plan.columns]
    out_names = [out_name for _, out_name, _ in projection]

    buckets: dict[tuple[int, object], tuple[Row, int]] = {}
    for row in source:
        key = _order_key(row.get(group_col, SqlNull))
        if key in buckets:
            first_row, n = buckets[key]
            buckets[key] = (first_row, n + 1)
        else:
            buckets[key] = (row, 1)

    ordered_buckets = sorted(buckets.items(), key=lambda kv: kv[0])

    grouped_pairs: list[tuple[Row, int]] = []
    for _key, (first_row, n) in ordered_buckets:
        out_row: Row = {}
        for kind, out_name, src_name in projection:
            if kind == "count":
                out_row[out_name] = n
            else:
                out_row[out_name] = first_row.get(src_name, SqlNull)
        grouped_pairs.append((out_row, n))

    if plan.having_op is not None:
        op = plan.having_op
        rhs = plan.having_value
        grouped_pairs = [
            pair for pair in grouped_pairs
            if sql_compare(op, pair[1], rhs) is True
        ]

    grouped: list[Row] = [out_row for out_row, _ in grouped_pairs]

    if plan.order_by_col is not None:
        keys: list[tuple[str, bool, bool]] = [(plan.order_by_col, plan.order_by_desc, False)]
        if plan.order_by_col2 is not None:
            keys.append((plan.order_by_col2, plan.order_by_desc2, False))
        grouped = _order_by_keys(grouped, keys)

    if effective_limit == 0:
        return ([], out_names)
    if effective_offset is not None and effective_offset > 0:
        grouped = grouped[effective_offset:]
    if effective_limit is not None and effective_limit > 0:
        grouped = grouped[:effective_limit]

    logger.debug(
        "executor.group_by: table=%r group_col=%r groups=%d",
        table, group_col, len(grouped),
    )
    return (grouped, out_names)


def _execute_select(
    plan: PhysicalPlan,
    cursor: BtreeCursor,
    catalog: Catalog,
    table: str,
    pager: Pager,
    id_index: "dict[str, int] | None" = None,
) -> tuple[list[Row], list[str]]:
    col_names = catalog.column_names(table)
    columns = list(plan.columns) if plan.columns else ["*"]

    params_queue = list(plan.params)
    named = plan.named_params
    seen = {"positional": False, "named": False}
    bound_select_exprs: list[tuple[Expr, str]] = []
    if plan.select_exprs:
        for expr, alias in plan.select_exprs:
            bound_select_exprs.append((_bind_params(expr, params_queue, named, seen), alias))
    bound_where = None
    if plan.where is not None:
        bound_where = _bind_params(plan.where, params_queue, named, seen)

    effective_limit = plan.limit
    if plan.limit_is_param:
        seen["positional"] = True
        if seen["named"]:
            raise ValueError(
                "bind_params: cannot mix named (:name) and positional (?) "
                "parameters in one statement"
            )
        limit_val = params_queue.pop(0) if params_queue else None
        effective_limit = None if limit_val is None else int(limit_val)

    effective_offset: int | None = plan.offset
    if plan.offset_is_param:
        seen["positional"] = True
        if seen["named"]:
            raise ValueError(
                "bind_params: cannot mix named (:name) and positional (?) "
                "parameters in one statement"
            )
        offset_val = params_queue.pop(0) if params_queue else None
        effective_offset = None if offset_val is None else int(offset_val)

    if bound_select_exprs:
        return _execute_select_exprs(
            plan=plan,
            cursor=cursor,
            catalog=catalog,
            table=table,
            col_names=col_names,
            bound_select_exprs=bound_select_exprs,
            bound_where=bound_where,
            effective_limit=effective_limit,
            effective_offset=effective_offset,
        )

    if plan.group_by_col is not None:
        return _execute_group_by(
            plan=plan,
            cursor=cursor,
            catalog=catalog,
            table=table,
            bound_where=bound_where,
            effective_limit=effective_limit,
            effective_offset=effective_offset,
        )

    if (
        bound_where is not None
        and id_index is not None
        and effective_limit is not None
        and effective_limit >= 1
    ):
        id_val = _extract_id_eq(bound_where)
        if id_val is not None:
            if id_val not in id_index:
                out_col_names = col_names if columns == ["*"] else columns
                return ([], out_col_names)
            from iai_mcp.lillibrain.btree.page import read_all_leaf_cells  # noqa: PLC0415
            row_key = id_index[id_val]
            leaf_page_no, insert_idx = cursor.move_to(row_key)
            page_data = cursor._pager.read_page(leaf_page_no)
            cells = read_all_leaf_cells(memoryview(page_data))
            if insert_idx < len(cells) and cells[insert_idx][0] == row_key:
                payload = cells[insert_idx][1]
                vals, _ = decode_record(payload, 0)
                while len(vals) < len(col_names):
                    vals.append(SqlNull)
                row = dict(zip(col_names, vals))
                result = eval_expr(bound_where, row, [])
                if result is not SqlNull and result:
                    if columns != ["*"]:
                        if _ROWID in columns:
                            _resolve_rowid(row)
                        row = {c: row[c] for c in columns}
                    out_col_names = col_names if columns == ["*"] else columns
                    return ([row], out_col_names)

    use_projected_scan = (
        columns != ["*"]
        and plan.aggregate is None
    )

    if plan.aggregate == "count" and plan.group_by_col is None and plan.order_by_col is None:
        label = plan.count_alias or "COUNT(*)"
        name_to_idx = {name: i for i, name in enumerate(col_names)}
        if bound_where is None:
            count = count_leaf_cells(cursor)
            logger.debug(
                "executor.select COUNT(*) cell-count: table=%r count=%d", table, count
            )
            return ([{label: count}], [label])
        where_col_indices = {
            name_to_idx[wc]
            for wc in _collect_column_names(bound_where)
            if wc in name_to_idx
        }
        decode_indices = frozenset(where_col_indices)
        source = seq_scan_projected(
            cursor, catalog, table, decode_indices, col_names
        )
        source = filter_op(source, bound_where, [])
        count = sum(1 for _ in source)
        logger.debug(
            "executor.select COUNT(*) projected: table=%r count=%d", table, count
        )
        return ([{label: count}], [label])

    if use_projected_scan:
        name_to_idx = {name: i for i, name in enumerate(col_names)}
        output_indices: set[int] = {
            name_to_idx[c] for c in columns if c in name_to_idx
        }
        where_col_indices: set[int] = set()
        if bound_where is not None:
            for wc in _collect_column_names(bound_where):
                if wc in name_to_idx:
                    where_col_indices.add(name_to_idx[wc])
        order_col_indices: set[int] = set()
        if plan.order_by_col is not None and plan.order_by_col in name_to_idx:
            order_col_indices.add(name_to_idx[plan.order_by_col])
        if plan.order_by_col2 is not None and plan.order_by_col2 in name_to_idx:
            order_col_indices.add(name_to_idx[plan.order_by_col2])
        rowid_indices: set[int] = set()
        if (_ROWID in columns or plan.order_by_col == _ROWID) and _ROWID_SOURCE in name_to_idx:
            rowid_indices.add(name_to_idx[_ROWID_SOURCE])
        decode_indices = frozenset(
            output_indices | where_col_indices | order_col_indices | rowid_indices
        )
        source: Iterator[Row] = seq_scan_projected(
            cursor, catalog, table, decode_indices, col_names
        )
    else:
        source = seq_scan(cursor, catalog, table)

    if bound_where is not None:
        source = filter_op(source, bound_where, [])

    if plan.order_by_col is not None and plan.aggregate is None:
        def _sort_col_name(c: str) -> str:
            if c != _ROWID:
                return c
            return _ROWID_SOURCE if _ROWID_SOURCE in name_to_idx else _ROWKEY

        if plan.order_by_col2 is not None:
            sort_keys = [
                (_sort_col_name(plan.order_by_col), plan.order_by_desc, plan.order_by_datetime),
                (_sort_col_name(plan.order_by_col2), plan.order_by_desc2, plan.order_by_datetime2),
            ]
            source = iter(_order_by_keys(list(source), sort_keys))
        else:
            source = iter(
                _order_by(
                    list(source), _sort_col_name(plan.order_by_col),
                    plan.order_by_desc, plan.order_by_datetime,
                )
            )

    if effective_limit == 0:
        if plan.aggregate == "count":
            return ([], [plan.count_alias or "COUNT(*)"])
        if plan.aggregate == "sum":
            agg_col = plan.aggregate_column or ""
            return ([], [f"SUM({agg_col})"])
        if plan.aggregate == "min":
            agg_col = plan.aggregate_column or ""
            return ([], [f"MIN({agg_col})"])
        if plan.aggregate == "max":
            agg_col = plan.aggregate_column or ""
            return ([], [f"MAX({agg_col})"])
        out_col_names = col_names if columns == ["*"] else columns
        return ([], out_col_names)

    if plan.aggregate == "count":
        count = sum(1 for _ in source)
        label = plan.count_alias or "COUNT(*)"
        logger.debug("executor.select COUNT(*): table=%r count=%d", table, count)
        return ([{label: count}], [label])

    if plan.aggregate == "sum":
        agg_col = plan.aggregate_column or ""
        total = 0
        for row in source:
            val = row.get(agg_col, SqlNull)
            if val is not SqlNull and isinstance(val, int):
                total += val
        label = f"SUM({agg_col})"
        logger.debug("executor.select SUM(%s): table=%r sum=%d", agg_col, table, total)
        return ([{label: total}], [label])

    if plan.aggregate in ("min", "max"):
        agg_col = plan.aggregate_column or ""
        want_max = plan.aggregate == "max"
        best: object = SqlNull
        best_key: tuple[int, object] | None = None
        for row in source:
            val = row.get(agg_col, SqlNull)
            if val is SqlNull or val is None:
                continue
            key = _order_key(val)
            if best_key is None or (key > best_key if want_max else key < best_key):
                best_key = key
                best = val
        label = f"{'MAX' if want_max else 'MIN'}({agg_col})"
        logger.debug(
            "executor.select %s: table=%r result=%r", label, table, best
        )
        return ([{label: best}], [label])

    if _ROWID in columns:
        source = (_resolve_rowid(row) for row in source)
    source = project_op(source, columns)
    if effective_offset is not None and effective_offset > 0:
        rows_before_limit = list(source)
        rows_before_limit = rows_before_limit[effective_offset:]
        source = iter(rows_before_limit)
    if effective_limit is not None and effective_limit > 0:
        source = limit_op(source, effective_limit)

    rows = list(source)
    out_col_names = col_names if columns == ["*"] else columns
    logger.debug("executor.select: table=%r rows=%d", table, len(rows))
    return (rows, out_col_names)


def _execute_insert(
    plan: PhysicalPlan,
    cursor: BtreeCursor,
    catalog: Catalog,
    table: str,
    pager: Pager,
) -> tuple[list[Row], list[str]]:
    from iai_mcp.lillibrain.sql.ast_nodes import ExcludedRef  # noqa: PLC0415

    col_names = catalog.column_names(table)
    insert_cols = list(plan.insert_columns)
    params_queue = list(plan.params)

    if len(params_queue) < len(insert_cols):
        params_queue.extend([SqlNull] * (len(insert_cols) - len(params_queue)))

    value_map: dict[str, object] = {}
    for col, val in zip(insert_cols, params_queue):
        value_map[col] = SqlNull if val is None else val

    conflict_keys = list(plan.conflict_keys)
    conflict_action = plan.conflict_action
    or_ignore = plan.or_ignore
    or_replace = plan.or_replace

    def _build_payload() -> list:
        from iai_mcp.lillibrain.sql.catalog import _SENTINEL  # noqa: PLC0415

        col_meta_local = catalog.get(table)
        out = []
        for cm in col_meta_local:
            val = value_map.get(cm.name, SqlNull)
            if (val is SqlNull or val is None) and cm.default is not _SENTINEL:
                val = cm.default if cm.default is not None else SqlNull
            out.append(val)
        for cm, val in zip(col_meta_local, out):
            if not cm.nullable and (val is SqlNull or val is None):
                raise ValueError(
                    f"NOT NULL constraint failed: {table}.{cm.name}"
                )
        return out

    if (or_ignore or or_replace) and not conflict_keys:
        conflict_keys = [
            cm.name for cm in catalog.get(table) if cm.primary_key
        ]
        if not conflict_keys:
            all_cols = catalog.column_names(table)
            if all_cols:
                conflict_keys = [all_cols[0]]

    needs_conflict_scan = bool(
        (conflict_action or or_ignore or or_replace) and conflict_keys
    )
    if needs_conflict_scan:
        existing_pairs = list(cursor.full_scan())
        existing_keys = [k for k, _ in existing_pairs]
        next_key = (max(existing_keys) + 1) if existing_keys else 1
    else:
        max_existing = cursor.max_key()
        next_key = (max_existing + 1) if max_existing is not None else 1
        existing_pairs = []

    if needs_conflict_scan:
        for key, payload in existing_pairs:
            existing_vals, _ = decode_record(payload, 0)
            while len(existing_vals) < len(col_names):
                existing_vals.append(SqlNull)
            existing_row = dict(zip(col_names, existing_vals))
            match = all(
                sql_compare("=", existing_row.get(ck, SqlNull), value_map.get(ck, SqlNull)) is True
                for ck in conflict_keys
            )
            if match:
                if conflict_action == "update":
                    updated_row = dict(existing_row)
                    for set_col, set_expr in plan.set_clauses:
                        if isinstance(set_expr, ExcludedRef):
                            updated_row[set_col] = value_map.get(set_expr.col_name, SqlNull)
                        else:
                            updated_row[set_col] = eval_expr(set_expr, existing_row, [])
                    payload_vals = [updated_row.get(cn, SqlNull) for cn in col_names]
                    pager.begin_write()
                    cursor.insert(key, encode_record(payload_vals))
                    pager.commit()
                elif or_replace:
                    replace_payload = _build_payload()
                    pager.begin_write()
                    cursor.insert(key, encode_record(replace_payload))
                    pager.commit()
                return ([], [])

    payload_vals = _build_payload()

    pager.begin_write()
    cursor.insert(next_key, encode_record(payload_vals))
    pager.commit()
    logger.debug("executor.insert: table=%r key=%d", table, next_key)
    return ([], [])


def _extract_id_eq(where: "Expr") -> "str | None":
    from iai_mcp.lillibrain.sql.ast_nodes import BinOp, ColumnRef, Literal  # noqa: PLC0415

    if (
        isinstance(where, BinOp)
        and where.op == "="
        and isinstance(where.left, ColumnRef)
        and where.left.name == "id"
        and isinstance(where.right, Literal)
        and isinstance(where.right.value, str)
    ):
        return where.right.value
    return None


def _execute_update(
    plan: PhysicalPlan,
    cursor: BtreeCursor,
    catalog: Catalog,
    table: str,
    pager: Pager,
    id_index: "dict[str, int] | None" = None,
) -> tuple[list[Row], list[str]]:
    col_names = catalog.column_names(table)
    params_queue = list(plan.params)
    named = plan.named_params
    seen = {"positional": False, "named": False}

    bound_set_clauses: list[tuple[str, object]] = []
    for set_col, set_expr in plan.set_clauses:
        bound_expr = _bind_params(set_expr, params_queue, named, seen)
        bound_val = eval_expr(bound_expr, {}, [])
        bound_set_clauses.append((set_col, bound_val))

    bound_where = None
    if plan.where is not None:
        bound_where = _bind_params(plan.where, params_queue, named, seen)

    to_update: list[tuple[int, Row]] = []
    used_fast_path = False
    if bound_where is not None and id_index is not None:
        id_val = _extract_id_eq(bound_where)
        if id_val is not None and id_val in id_index:
            from iai_mcp.lillibrain.btree.page import read_all_leaf_cells  # noqa: PLC0415
            row_key = id_index[id_val]
            leaf_page_no, insert_idx = cursor.move_to(row_key)
            page_data = cursor._pager.read_page(leaf_page_no)
            cells = read_all_leaf_cells(memoryview(page_data))
            if insert_idx < len(cells) and cells[insert_idx][0] == row_key:
                payload = cells[insert_idx][1]
                vals, _ = decode_record(payload, 0)
                while len(vals) < len(col_names):
                    vals.append(SqlNull)
                row = dict(zip(col_names, vals))
                result = eval_expr(bound_where, row, [])
                if result is not SqlNull and result:
                    to_update.append((row_key, row))
            used_fast_path = True
        elif id_val is not None and id_val not in id_index:
            return ([], [])

    if not to_update and not used_fast_path:
        for key, payload in cursor.full_scan():
            vals, _ = decode_record(payload, 0)
            while len(vals) < len(col_names):
                vals.append(SqlNull)
            row = dict(zip(col_names, vals))
            if bound_where is None:
                to_update.append((key, row))
            else:
                result = eval_expr(bound_where, row, [])
                if result is not SqlNull and result:
                    to_update.append((key, row))

    if not to_update:
        return ([], [])

    pager.begin_write()
    for key, row in to_update:
        updated = dict(row)
        for set_col, set_val in bound_set_clauses:
            updated[set_col] = set_val
        payload_vals = [updated.get(cn, SqlNull) for cn in col_names]
        cursor.insert(key, encode_record(payload_vals))
    pager.commit()
    logger.debug("executor.update: table=%r rows_updated=%d", table, len(to_update))
    return ([], [])


def _execute_delete(
    plan: PhysicalPlan,
    cursor: BtreeCursor,
    catalog: Catalog,
    table: str,
    pager: Pager,
) -> tuple[list[Row], list[str]]:
    col_names = catalog.column_names(table)
    params_queue = list(plan.params)
    named = plan.named_params
    seen = {"positional": False, "named": False}

    bound_where = None
    if plan.where is not None:
        bound_where = _bind_params(plan.where, params_queue, named, seen)

    to_delete: list[int] = []
    for key, payload in cursor.full_scan():
        vals, _ = decode_record(payload, 0)
        while len(vals) < len(col_names):
            vals.append(SqlNull)
        row = dict(zip(col_names, vals))
        if bound_where is None:
            to_delete.append(key)
        else:
            result = eval_expr(bound_where, row, [])
            if result is not SqlNull and result:
                to_delete.append(key)

    if not to_delete:
        return ([], [])

    pager.begin_write()
    for key in to_delete:
        cursor.delete(key)
    pager.commit()
    logger.debug("executor.delete: table=%r rows_deleted=%d", table, len(to_delete))
    return ([], [])


def run(
    sql: str,
    params: list,
    pager: Pager,
    catalog: Catalog,
    root_map: dict[str, int],
    id_index: "dict[str, int] | None" = None,
    named_params: "dict | None" = None,
) -> tuple[list[Row], list[str]]:
    from iai_mcp.lillibrain.sql.ast_nodes import DDLStmt  # noqa: PLC0415
    from iai_mcp.lillibrain.sql.parser import parse_sql  # noqa: PLC0415
    from iai_mcp.lillibrain.sql.planner import plan_stmt  # noqa: PLC0415

    stmt = parse_sql(sql)

    if isinstance(stmt, DDLStmt):
        catalog.apply_ddl(stmt)
        return ([], [])

    plan = plan_stmt(stmt, catalog, params, named_params)

    object.__setattr__(plan, "_catalog", catalog)

    return execute(plan, pager, root_map, id_index=id_index)

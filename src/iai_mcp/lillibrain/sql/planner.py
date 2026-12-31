from __future__ import annotations

from iai_mcp import errors
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from iai_mcp.lillibrain.sql.ast_nodes import Expr, Stmt
    from iai_mcp.lillibrain.sql.catalog import Catalog


_VIRTUAL_TABLES: frozenset[str] = frozenset({"dbstat"})


@dataclass(frozen=True)
class PhysicalPlan:
    stmt_type: str
    table: str
    scan_type: str = "full"
    columns: tuple[str, ...] = field(default_factory=tuple)
    where: object = None
    limit: int | None = None
    limit_is_param: bool = False
    offset: int | None = None
    offset_is_param: bool = False
    params: tuple = field(default_factory=tuple)
    named_params: dict | None = None
    aggregate: str | None = None
    aggregate_column: str | None = None
    count_alias: str | None = None
    order_by_col: str | None = None
    order_by_desc: bool = False
    order_by_col2: str | None = None
    order_by_desc2: bool = False
    order_by_datetime: bool = False
    order_by_datetime2: bool = False
    select_exprs: tuple = field(default_factory=tuple)
    group_by_col: str | None = None
    group_count_alias: str | None = None
    group_select: tuple = field(default_factory=tuple)
    having_op: str | None = None
    having_value: int | None = None
    insert_columns: tuple[str, ...] = field(default_factory=tuple)
    set_clauses: tuple = field(default_factory=tuple)
    conflict_keys: tuple[str, ...] = field(default_factory=tuple)
    conflict_action: str | None = None
    or_ignore: bool = False
    or_replace: bool = False


def plan_stmt(
    stmt: Stmt,
    catalog: Catalog,
    params: list,
    named_params: dict | None = None,
) -> PhysicalPlan:
    from iai_mcp.lillibrain.sql.ast_nodes import (  # noqa: PLC0415
        DDLStmt,
        DeleteStmt,
        InsertStmt,
        SelectStmt,
        UpdateStmt,
    )

    if isinstance(stmt, SelectStmt):
        return _plan_select(stmt, catalog, params, named_params)
    if isinstance(stmt, InsertStmt):
        return _plan_insert(stmt, catalog, params, named_params)
    if isinstance(stmt, UpdateStmt):
        return _plan_update(stmt, catalog, params, named_params)
    if isinstance(stmt, DeleteStmt):
        return _plan_delete(stmt, catalog, params, named_params)
    if isinstance(stmt, DDLStmt):
        return _plan_ddl(stmt, params)

    raise ValueError(f"plan_stmt: unsupported statement type {type(stmt).__name__!r}")


def _plan_select(
    stmt: SelectStmt,
    catalog: Catalog,
    params: list,
    named_params: dict | None = None,
) -> PhysicalPlan:
    table = stmt.table

    if table.lower() in _VIRTUAL_TABLES:
        return PhysicalPlan(
            stmt_type="select",
            table=table,
            scan_type="constant",
            columns=tuple(stmt.columns),
            where=stmt.where,
            limit=stmt.limit,
            limit_is_param=stmt.limit_is_param,
            offset=stmt.offset,
            offset_is_param=stmt.offset_is_param,
            params=tuple(params),
            named_params=named_params,
            aggregate=stmt.aggregate,
            aggregate_column=stmt.aggregate_column,
            count_alias=stmt.count_alias,
            order_by_col=stmt.order_by_col,
            order_by_desc=stmt.order_by_desc,
            order_by_col2=stmt.order_by_col2,
            order_by_desc2=stmt.order_by_desc2,
            order_by_datetime=stmt.order_by_datetime,
            order_by_datetime2=stmt.order_by_datetime2,
            select_exprs=tuple(stmt.select_exprs),
            group_by_col=stmt.group_by_col,
            group_count_alias=stmt.group_count_alias,
            group_select=tuple(stmt.group_select),
            having_op=stmt.having_op,
            having_value=stmt.having_value,
        )

    catalog.column_names(table)

    return PhysicalPlan(
        stmt_type="select",
        table=table,
        scan_type="full",
        columns=tuple(stmt.columns),
        where=stmt.where,
        limit=stmt.limit,
        limit_is_param=stmt.limit_is_param,
        offset=stmt.offset,
        offset_is_param=stmt.offset_is_param,
        params=tuple(params),
        named_params=named_params,
        aggregate=stmt.aggregate,
        aggregate_column=stmt.aggregate_column,
        count_alias=stmt.count_alias,
        order_by_col=stmt.order_by_col,
        order_by_desc=stmt.order_by_desc,
        order_by_col2=stmt.order_by_col2,
        order_by_desc2=stmt.order_by_desc2,
        order_by_datetime=stmt.order_by_datetime,
        order_by_datetime2=stmt.order_by_datetime2,
        select_exprs=tuple(stmt.select_exprs),
        group_by_col=stmt.group_by_col,
        group_count_alias=stmt.group_count_alias,
        group_select=tuple(stmt.group_select),
        having_op=stmt.having_op,
        having_value=stmt.having_value,
    )


def _plan_insert(
    stmt: InsertStmt,
    catalog: Catalog,
    params: list,
    named_params: dict | None = None,
) -> PhysicalPlan:
    catalog.column_names(stmt.table)

    from iai_mcp.lillibrain.sql.ast_nodes import Literal, NamedParam  # noqa: PLC0415
    from iai_mcp.lillibrain.sql.types import SqlNull  # noqa: PLC0415

    params_queue = list(params)
    resolved: list = []
    for val_expr in stmt.values:
        if isinstance(val_expr, NamedParam):
            if named_params is None or val_expr.name not in named_params:
                raise ValueError(
                    f"no value supplied for named parameter {val_expr.name!r} in INSERT"
                )
            v = named_params[val_expr.name]
            resolved.append(SqlNull if v is None else v)
        elif isinstance(val_expr, Literal):
            if val_expr.value == "?":
                if not params_queue:
                    raise errors.ProgrammingError(
                        "Incorrect number of bindings supplied: too few parameters "
                        "for '?' placeholders in INSERT VALUES"
                    )
                val = params_queue.pop(0)
                resolved.append(SqlNull if val is None else val)
            else:
                resolved.append(val_expr.value)
        else:
            raise ValueError(
                f"unsupported VALUES expression type {type(val_expr).__name__!r} in INSERT"
            )

    if params_queue:
        raise errors.ProgrammingError(
            "Incorrect number of bindings supplied: "
            f"{len(params_queue)} surplus parameter(s) for INSERT VALUES"
        )

    return PhysicalPlan(
        stmt_type="insert",
        table=stmt.table,
        scan_type="full",
        columns=tuple(stmt.columns),
        params=tuple(resolved),
        named_params=named_params,
        insert_columns=tuple(stmt.columns),
        set_clauses=tuple(stmt.set_clauses),
        conflict_keys=tuple(stmt.conflict_keys),
        conflict_action=stmt.conflict_action,
        or_ignore=stmt.or_ignore,
        or_replace=stmt.or_replace,
        where=None,
    )


def _plan_update(
    stmt: UpdateStmt,
    catalog: Catalog,
    params: list,
    named_params: dict | None = None,
) -> PhysicalPlan:
    catalog.column_names(stmt.table)

    return PhysicalPlan(
        stmt_type="update",
        table=stmt.table,
        scan_type="full",
        params=tuple(params),
        named_params=named_params,
        set_clauses=tuple(stmt.set_clauses),
        where=stmt.where,
    )


def _plan_delete(
    stmt: DeleteStmt,
    catalog: Catalog,
    params: list,
    named_params: dict | None = None,
) -> PhysicalPlan:
    catalog.column_names(stmt.table)

    return PhysicalPlan(
        stmt_type="delete",
        table=stmt.table,
        scan_type="full",
        params=tuple(params),
        named_params=named_params,
        where=stmt.where,
    )


def _plan_ddl(stmt: DDLStmt, params: list) -> PhysicalPlan:
    return PhysicalPlan(
        stmt_type="ddl",
        table="",
        scan_type="full",
        params=tuple(params),
    )

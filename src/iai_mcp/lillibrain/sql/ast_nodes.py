from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Literal:
    value: Any


@dataclass
class NamedParam:
    name: str


@dataclass
class ColumnRef:
    name: str


@dataclass
class ExcludedRef:
    col_name: str


@dataclass
class BinOp:
    op: str
    left: Expr
    right: Expr


@dataclass
class UnaryOp:
    op: str
    operand: Expr


@dataclass
class IsNull:
    operand: Expr
    negated: bool = False


@dataclass
class InList:
    operand: Expr
    items: list[Expr] = field(default_factory=list)


@dataclass
class Coalesce:
    args: list[Expr] = field(default_factory=list)


@dataclass
class FuncCall:
    name: str
    args: list[Expr] = field(default_factory=list)


Expr = (
    Literal | NamedParam | ColumnRef | ExcludedRef | BinOp | UnaryOp | IsNull
    | InList | Coalesce | FuncCall
)


@dataclass
class SelectStmt:
    table: str
    columns: list[str]
    where: Expr | None = None
    limit: int | None = None
    limit_is_param: bool = False
    offset: int | None = None
    offset_is_param: bool = False
    aggregate: str | None = None
    aggregate_column: str | None = None
    count_alias: str | None = None
    order_by_col: str | None = None
    order_by_desc: bool = False
    order_by_col2: str | None = None
    order_by_desc2: bool = False
    order_by_datetime: bool = False
    order_by_datetime2: bool = False
    select_exprs: list[tuple[Expr, str]] = field(default_factory=list)
    group_by_col: str | None = None
    group_count_alias: str | None = None
    group_select: list[tuple[str, str, str]] = field(default_factory=list)
    having_op: str | None = None
    having_value: int | None = None


@dataclass
class InsertStmt:
    table: str
    columns: list[str]
    values: list[Expr] = field(default_factory=list)
    or_ignore: bool = False
    or_replace: bool = False
    conflict_keys: list[str] = field(default_factory=list)
    conflict_action: str | None = None
    set_clauses: list[tuple[str, Expr]] = field(default_factory=list)


@dataclass
class UpdateStmt:
    table: str
    set_clauses: list[tuple[str, Expr]] = field(default_factory=list)
    where: Expr | None = None


@dataclass
class DeleteStmt:
    table: str
    where: Expr | None = None


@dataclass
class DDLStmt:
    kind: str
    raw: str


Stmt = SelectStmt | InsertStmt | UpdateStmt | DeleteStmt | DDLStmt

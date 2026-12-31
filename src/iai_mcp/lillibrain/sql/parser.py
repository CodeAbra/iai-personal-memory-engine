from __future__ import annotations

from iai_mcp.lillibrain.sql.ast_nodes import (
    BinOp,
    Coalesce,
    ColumnRef,
    DDLStmt,
    DeleteStmt,
    ExcludedRef,
    Expr,
    FuncCall,
    InList,
    InsertStmt,
    IsNull,
    Literal,
    NamedParam,
    SelectStmt,
    Stmt,
    UnaryOp,
    UpdateStmt,
)
from iai_mcp.lillibrain.sql.lexer import TT, Token, tokenize


class ParseError(SyntaxError):
    pass


_MAX_NESTING_DEPTH: int = 50
_MAX_IN_LIST_SIZE: int = 1000

_COUNT_STAR_MARKER: str = "\x00COUNT(*)"

_JOIN_KEYWORDS: frozenset[str] = frozenset({
    "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "CROSS", "FULL", "NATURAL",
})


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

    def _peek(self) -> Token:
        return self._tokens[self._pos]

    def _peek_value(self) -> str:
        return self._tokens[self._pos].value.upper()

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _expect(self, value: str) -> Token:
        tok = self._peek()
        if tok.value.upper() != value.upper():
            raise ParseError(
                f"expected {value!r}, got {tok.value!r} at position {self._pos}"
            )
        return self._advance()

    def _expect_type(self, tt: TT) -> Token:
        tok = self._peek()
        if tok.type != tt:
            raise ParseError(
                f"expected token type {tt.name}, got {tok.type.name} ({tok.value!r})"
            )
        return self._advance()

    def _expect_name(self) -> Token:
        tok = self._peek()
        if tok.type not in (TT.IDENT, TT.KEYWORD):
            raise ParseError(
                f"expected identifier or name, got {tok.type.name} ({tok.value!r})"
            )
        return self._advance()

    def _at_eof(self) -> bool:
        return self._peek().type == TT.EOF

    def _at_keyword(self, *values: str) -> bool:
        tok = self._peek()
        return (
            tok.type in (TT.KEYWORD, TT.IDENT)
            and tok.value.upper() in {v.upper() for v in values}
        )

    def _at_punct(self, value: str) -> bool:
        return self._peek().type == TT.PUNCT and self._peek().value == value

    def parse(self) -> Stmt:
        tok = self._peek()
        if tok.type == TT.EOF:
            raise ParseError("empty SQL statement")

        upper = tok.value.upper()

        if upper == "WITH":
            raise ParseError(
                "CTEs (WITH ... AS) are not supported in this SQL subset"
            )

        if upper == "EXPLAIN":
            self._advance()
            if self._at_keyword("QUERY"):
                self._advance()
                if self._at_keyword("PLAN"):
                    self._advance()
            raw_parts: list[str] = []
            while not self._at_eof():
                raw_parts.append(self._advance().value)
            return DDLStmt(kind="pragma", raw=" ".join(raw_parts))

        if upper == "SELECT":
            stmt = self._parse_select()
        elif upper == "INSERT":
            stmt = self._parse_insert()
        elif upper == "UPDATE":
            stmt = self._parse_update()
        elif upper == "DELETE":
            stmt = self._parse_delete()
        elif upper in ("CREATE", "ALTER", "DROP", "PRAGMA"):
            stmt = self._parse_ddl()
        else:
            raise ParseError(f"unsupported statement type: {tok.value!r}")

        if self._at_keyword("UNION", "INTERSECT", "EXCEPT"):
            kw = self._peek().value.upper()
            raise ParseError(
                f"{kw} is not supported; set operations are outside the supported grammar"
            )

        if not self._at_eof():
            tok = self._peek()
            raise ParseError(
                f"unexpected trailing tokens after statement: "
                f"{tok.value!r} at position {self._pos}"
            )

        return stmt

    def _parse_select(self) -> SelectStmt:
        self._expect("SELECT")

        if self._at_keyword("DISTINCT"):
            raise ParseError(
                "DISTINCT is not supported in this SQL subset"
            )

        aggregate: str | None = None
        aggregate_column: str | None = None
        count_alias: str | None = None
        columns: list[str] = []
        select_exprs: list[tuple[Expr, str]] = []
        group_select: list[tuple[str, str]] = []
        group_count_alias: str | None = None

        if self._peek().type == TT.PUNCT and self._peek().value == "*":
            self._advance()
            columns = ["*"]
        elif self._at_keyword("COUNT") and self._count_star_is_sole_select():
            self._advance()
            self._expect("(")
            self._expect("*")
            self._expect(")")
            aggregate = "count"
            aggregate_column = None
            count_alias = self._parse_optional_alias()
        elif self._at_keyword("SUM"):
            self._advance()
            self._expect("(")
            col_tok = self._expect_name()
            aggregate_column = col_tok.value
            self._expect(")")
            aggregate = "sum"
        elif self._at_keyword("MIN", "MAX"):
            agg_kw = self._advance().value.lower()
            self._expect("(")
            col_tok = self._expect_name()
            aggregate_column = col_tok.value
            self._expect(")")
            aggregate = agg_kw
        else:
            items: list[tuple["Expr | str", str | None]] = [self._parse_select_item()]
            while self._at_punct(","):
                self._advance()
                items.append(self._parse_select_item())

            has_count = any(node == _COUNT_STAR_MARKER for node, _ in items)
            if has_count:
                for node, alias in items:
                    if node == _COUNT_STAR_MARKER:
                        group_count_alias = alias or "COUNT(*)"
                        group_select.append(("count", group_count_alias, ""))
                    elif isinstance(node, str):
                        group_select.append(("col", alias or node, node))
                    else:
                        raise ParseError(
                            "a grouped COUNT(*) select list supports only plain "
                            "columns beside the aggregate"
                        )
            elif all(isinstance(node, str) and alias is None for node, alias in items):
                columns = [node for node, _ in items]  # type: ignore[misc]
            else:
                for node, alias in items:
                    if isinstance(node, str):
                        select_exprs.append((ColumnRef(node), alias or node))
                    elif alias is None:
                        if isinstance(node, Literal):
                            lit_name = str(node.value) if node.value is not None else "NULL"
                            select_exprs.append((node, lit_name))
                        else:
                            raise ParseError(
                                "a COALESCE projection requires an output name "
                                "(use AS <name>)"
                            )
                    else:
                        select_exprs.append((node, alias))

        self._expect("FROM")
        table_tok = self._peek()
        if table_tok.type not in (TT.IDENT, TT.KEYWORD):
            raise ParseError(f"expected table name, got {table_tok.value!r}")
        table = self._advance().value

        self._reject_join()

        where = self._parse_where()

        group_by_col: str | None = None
        having_op: str | None = None
        having_value: int | None = None
        if self._at_keyword("GROUP"):
            self._advance()
            self._expect("BY")
            group_by_col = self._expect_name().value
            if self._at_keyword("HAVING"):
                self._advance()
                self._expect("COUNT")
                self._expect("(")
                self._expect("*")
                self._expect(")")
                op_tok = self._peek()
                if op_tok.type != TT.OP or op_tok.value not in (
                    ">=", ">", "<=", "<", "=", "!=", "<>"
                ):
                    raise ParseError(
                        f"HAVING COUNT(*) expects a comparison operator, got "
                        f"{op_tok.value!r}"
                    )
                having_op = self._advance().value
                if having_op == "<>":
                    having_op = "!="
                val_tok = self._expect_type(TT.INTEGER)
                having_value = int(val_tok.value)
        elif self._at_keyword("HAVING"):
            raise ParseError("HAVING without GROUP BY is not supported")

        order_by_col: str | None = None
        order_by_desc = False
        order_by_col2: str | None = None
        order_by_desc2 = False
        order_by_datetime = False
        order_by_datetime2 = False
        if self._at_keyword("ORDER"):
            self._advance()
            self._expect("BY")
            order_by_col, order_by_datetime = self._parse_order_by_key()
            if self._at_keyword("DESC"):
                self._advance()
                order_by_desc = True
            elif self._at_keyword("ASC"):
                self._advance()
            if self._at_punct(","):
                self._advance()
                order_by_col2, order_by_datetime2 = self._parse_order_by_key()
                if self._at_keyword("DESC"):
                    self._advance()
                    order_by_desc2 = True
                elif self._at_keyword("ASC"):
                    self._advance()

        limit: int | None = None
        limit_is_param = False
        offset: int | None = None
        offset_is_param = False
        if self._at_keyword("LIMIT"):
            self._advance()
            if self._peek().type == TT.PLACEHOLDER:
                self._advance()
                limit_is_param = True
            else:
                limit_tok = self._expect_type(TT.INTEGER)
                limit = int(limit_tok.value)
            if self._at_keyword("OFFSET"):
                self._advance()
                if self._peek().type == TT.PLACEHOLDER:
                    self._advance()
                    offset_is_param = True
                else:
                    offset_tok = self._expect_type(TT.INTEGER)
                    offset = int(offset_tok.value)

        return SelectStmt(
            table=table,
            columns=columns,
            where=where,
            limit=limit,
            limit_is_param=limit_is_param,
            offset=offset,
            offset_is_param=offset_is_param,
            aggregate=aggregate,
            aggregate_column=aggregate_column,
            count_alias=count_alias,
            order_by_col=order_by_col,
            order_by_desc=order_by_desc,
            order_by_col2=order_by_col2,
            order_by_desc2=order_by_desc2,
            order_by_datetime=order_by_datetime,
            order_by_datetime2=order_by_datetime2,
            select_exprs=select_exprs,
            group_by_col=group_by_col,
            group_count_alias=group_count_alias,
            group_select=group_select,
            having_op=having_op,
            having_value=having_value,
        )

    def _parse_order_by_key(self) -> tuple[str, bool]:
        if (
            self._at_keyword("DATETIME")
            and self._pos + 1 < len(self._tokens)
            and self._tokens[self._pos + 1].type == TT.PUNCT
            and self._tokens[self._pos + 1].value == "("
        ):
            self._advance()
            self._expect("(")
            col = self._expect_name().value
            self._expect(")")
            return (col, True)
        return (self._expect_name().value, False)

    def _parse_select_item(self) -> tuple["Expr | str", str | None]:
        if self._at_keyword("COUNT") and self._peek_next_is_open_paren():
            self._advance()
            self._expect("(")
            self._expect("*")
            self._expect(")")
            alias = self._parse_optional_alias()
            return (_COUNT_STAR_MARKER, alias)

        if self._at_keyword("COALESCE") and self._peek_next_is_open_paren():
            self._advance()
            self._expect("(")
            args: list[Expr] = [self._parse_primary()]
            while self._at_punct(","):
                self._advance()
                args.append(self._parse_primary())
            self._expect(")")
            if len(args) != 2:
                raise ParseError(
                    f"COALESCE expects exactly 2 arguments, got {len(args)}"
                )
            alias = self._parse_optional_alias()
            return (Coalesce(args=args), alias)

        tok = self._peek()
        if tok.type in (TT.INTEGER, TT.REAL, TT.STRING, TT.BLOB, TT.PLACEHOLDER, TT.NAMED_PARAM):
            lit_expr = self._parse_primary()
            alias = self._parse_optional_alias()
            return (lit_expr, alias)
        if tok.type == TT.KEYWORD and tok.value.upper() in ("NULL", "TRUE", "FALSE"):
            lit_expr = self._parse_primary()
            alias = self._parse_optional_alias()
            return (lit_expr, alias)

        name = self._expect_name().value
        if self._at_punct("("):
            self._advance()
            depth = 1
            while not self._at_eof() and depth > 0:
                if self._at_punct("("):
                    depth += 1
                elif self._at_punct(")"):
                    depth -= 1
                self._advance()
            if self._at_keyword("OVER"):
                raise ParseError(
                    "window functions (OVER) are not supported in this SQL subset"
                )
            raise ParseError(
                "function calls are not supported in the SELECT list; "
                "use COUNT(*) or SUM(col) for aggregates, or COALESCE(col, lit)"
            )
        alias = self._parse_optional_alias()
        return (name, alias)

    def _peek_next_is_open_paren(self) -> bool:
        nxt = self._pos + 1
        return (
            nxt < len(self._tokens)
            and self._tokens[nxt].type == TT.PUNCT
            and self._tokens[nxt].value == "("
        )

    def _count_star_is_sole_select(self) -> bool:
        toks = self._tokens
        p = self._pos
        if not (
            p + 3 < len(toks)
            and toks[p + 1].type == TT.PUNCT and toks[p + 1].value == "("
            and toks[p + 2].type == TT.PUNCT and toks[p + 2].value == "*"
            and toks[p + 3].type == TT.PUNCT and toks[p + 3].value == ")"
        ):
            return False
        after = p + 4
        if after >= len(toks):
            return True
        nxt = toks[after]
        if nxt.type == TT.PUNCT and nxt.value == ",":
            return False
        if nxt.value.upper() == "AS" and after + 1 < len(toks):
            after += 2
        elif nxt.type in (TT.IDENT, TT.KEYWORD) and nxt.value.upper() != "FROM":
            after += 1
        if after < len(toks) and toks[after].type == TT.PUNCT and toks[after].value == ",":
            return False
        return True

    def _parse_optional_alias(self) -> str | None:
        if self._at_keyword("AS"):
            self._advance()
            return self._expect_name().value
        tok = self._peek()
        if (
            tok.type in (TT.IDENT, TT.KEYWORD)
            and not self._at_keyword("FROM")
        ):
            return self._advance().value
        return None

    def _parse_insert(self) -> InsertStmt:
        self._expect("INSERT")

        or_ignore = False
        or_replace = False
        if self._at_keyword("OR"):
            self._advance()
            if self._at_keyword("IGNORE"):
                self._advance()
                or_ignore = True
            elif self._at_keyword("REPLACE"):
                self._advance()
                or_replace = True
            else:
                raise ParseError(
                    f"expected IGNORE or REPLACE after OR, got "
                    f"{self._peek().value!r} at position {self._pos}"
                )

        self._expect("INTO")
        table = self._expect_name().value

        self._expect("(")
        columns: list[str] = [self._expect_name().value]
        while self._at_punct(","):
            self._advance()
            columns.append(self._expect_name().value)
        self._expect(")")

        self._expect("VALUES")

        self._expect("(")
        values: list = [self._parse_primary()]
        while self._at_punct(","):
            self._advance()
            values.append(self._parse_primary())
        self._expect(")")

        conflict_keys: list[str] = []
        conflict_action: str | None = None
        set_clauses: list[tuple[str, object]] = []

        if self._at_keyword("ON"):
            self._advance()
            self._expect("CONFLICT")
            self._expect("(")
            conflict_keys.append(self._expect_name().value)
            while self._at_punct(","):
                self._advance()
                conflict_keys.append(self._expect_name().value)
            self._expect(")")
            self._expect("DO")

            if self._at_keyword("NOTHING"):
                self._advance()
                conflict_action = "nothing"
            elif self._at_keyword("UPDATE"):
                self._advance()
                conflict_action = "update"
                self._expect("SET")
                set_clauses = self._parse_set_clauses(allow_excluded=True)
            else:
                raise ParseError(
                    f"expected NOTHING or UPDATE after DO, got {self._peek().value!r}"
                )

        return InsertStmt(
            table=table,
            columns=columns,
            values=values,
            or_ignore=or_ignore,
            or_replace=or_replace,
            conflict_keys=conflict_keys,
            conflict_action=conflict_action,
            set_clauses=set_clauses,
        )

    def _parse_update(self) -> UpdateStmt:
        self._expect("UPDATE")
        table = self._expect_name().value
        self._expect("SET")
        set_clauses = self._parse_set_clauses(allow_excluded=False)
        where = self._parse_where()
        return UpdateStmt(table=table, set_clauses=set_clauses, where=where)

    def _parse_delete(self) -> DeleteStmt:
        self._expect("DELETE")
        self._expect("FROM")
        table = self._expect_name().value
        where = self._parse_where()
        return DeleteStmt(table=table, where=where)

    def _parse_ddl(self) -> DDLStmt:
        first = self._peek().value.upper()
        raw_parts: list[str] = []
        while not self._at_eof():
            raw_parts.append(self._advance().value)

        raw = " ".join(raw_parts)

        if first == "CREATE":
            raw_words = raw.split()
            second = raw_words[1].upper() if len(raw_words) > 1 else ""
            if second == "INDEX" or (second == "UNIQUE" and len(raw_words) > 2 and raw_words[2].upper() == "INDEX"):
                kind = "create_index"
            else:
                kind = "create_table"
        elif first == "ALTER":
            raw_upper = raw.upper()
            if " RENAME " in raw_upper:
                kind = "alter_rename_table"
            elif " DROP " in raw_upper:
                kind = "alter_drop_column"
            else:
                kind = "alter_add_column"
        elif first == "DROP":
            kind = "drop_table"
        else:
            kind = "pragma"

        return DDLStmt(kind=kind, raw=raw)

    def _parse_set_clauses(
        self, *, allow_excluded: bool
    ) -> list[tuple[str, object]]:
        clauses: list[tuple[str, object]] = []
        col = self._expect_name().value
        self._expect("=")
        val = self._parse_set_rhs(allow_excluded=allow_excluded)
        clauses.append((col, val))

        while self._at_punct(","):
            self._advance()
            col = self._expect_name().value
            self._expect("=")
            val = self._parse_set_rhs(allow_excluded=allow_excluded)
            clauses.append((col, val))

        return clauses

    def _parse_set_rhs(self, *, allow_excluded: bool) -> object:
        if (
            allow_excluded
            and self._peek().type == TT.KEYWORD
            and self._peek().value.upper() == "EXCLUDED"
        ):
            self._advance()
            self._expect(".")
            col_tok = self._expect_name()
            return ExcludedRef(col_name=col_tok.value)
        return self._parse_primary()

    def _parse_where(self) -> object | None:
        if not self._at_keyword("WHERE"):
            return None
        self._advance()
        return self._parse_expr()

    def _parse_expr(self) -> object:
        return self._parse_or()

    def _parse_or(self) -> object:
        left = self._parse_and()
        while self._at_keyword("OR"):
            self._advance()
            right = self._parse_and()
            left = BinOp(op="OR", left=left, right=right)
        return left

    def _parse_and(self) -> object:
        left = self._parse_not()
        while self._at_keyword("AND"):
            self._advance()
            right = self._parse_not()
            left = BinOp(op="AND", left=left, right=right)
        return left

    def _parse_not(self) -> object:
        if self._at_keyword("NOT"):
            self._advance()
            operand = self._parse_comparison()
            return UnaryOp(op="NOT", operand=operand)
        return self._parse_comparison()

    def _parse_comparison(self) -> object:
        left = self._parse_primary()

        if self._at_keyword("OVER"):
            raise ParseError(
                "window functions (OVER) are not supported in this SQL subset"
            )

        if self._at_keyword("IS"):
            self._advance()
            negated = False
            if self._at_keyword("NOT"):
                self._advance()
                negated = True
            self._expect("NULL")
            return IsNull(operand=left, negated=negated)

        if self._at_keyword("IN"):
            self._advance()
            self._expect("(")
            if self._at_keyword("SELECT"):
                raise ParseError(
                    "subquery in IN (...) is not supported; use parameterized IN (?, ...) instead"
                )
            items = self._parse_in_items()
            self._expect(")")
            return InList(operand=left, items=items)

        if self._at_keyword("NOT") and self._tokens[self._pos + 1].value.upper() == "IN":
            self._advance()
            self._advance()
            self._expect("(")
            if self._at_keyword("SELECT"):
                raise ParseError(
                    "subquery in IN (...) is not supported; use parameterized IN (?, ...) instead"
                )
            items = self._parse_in_items()
            self._expect(")")
            return UnaryOp(op="NOT", operand=InList(operand=left, items=items))

        if self._at_keyword("LIKE"):
            self._advance()
            right = self._parse_primary()
            return BinOp(op="LIKE", left=left, right=right)

        if self._at_keyword("NOT") and self._pos + 1 < len(self._tokens) and self._tokens[self._pos + 1].value.upper() == "LIKE":
            self._advance()
            self._advance()
            right = self._parse_primary()
            return BinOp(op="NOT LIKE", left=left, right=right)

        if self._peek().type == TT.OP:
            op = self._advance().value
            right = self._parse_primary()
            return BinOp(op=op, left=left, right=right)

        return left

    def _parse_in_items(self) -> list:
        items = [self._parse_primary()]
        while self._at_punct(","):
            self._advance()
            if self._at_keyword("SELECT"):
                raise ParseError(
                    "subquery in IN (...) is not supported; use parameterized IN (?, ...) instead"
                )
            items.append(self._parse_primary())
            if len(items) > _MAX_IN_LIST_SIZE:
                raise ParseError(
                    f"IN list exceeds maximum allowed size of {_MAX_IN_LIST_SIZE}; "
                    "reduce the number of items or use a temporary table"
                )
        return items

    def _parse_primary(self) -> object:
        tok = self._peek()

        if tok.type == TT.PUNCT and tok.value == "(":
            self._advance()
            self._depth += 1
            if self._depth > _MAX_NESTING_DEPTH:
                raise ParseError(
                    f"expression nesting depth exceeds maximum of {_MAX_NESTING_DEPTH}; "
                    "simplify the predicate"
                )
            if self._at_keyword("SELECT"):
                raise ParseError(
                    "subquery is not supported in this SQL subset"
                )
            expr = self._parse_expr()
            self._expect(")")
            self._depth -= 1
            return expr

        if tok.type == TT.PLACEHOLDER:
            self._advance()
            return Literal(value="?")

        if tok.type == TT.NAMED_PARAM:
            self._advance()
            return NamedParam(name=tok.value[1:])

        if tok.type == TT.STRING:
            self._advance()
            raw = tok.value
            if raw.startswith("'") and raw.endswith("'"):
                raw = raw[1:-1]
            return Literal(value=raw)

        if tok.type == TT.BLOB:
            self._advance()
            return Literal(value=bytes.fromhex(tok.value[2:-1]))

        if tok.type == TT.INTEGER:
            self._advance()
            return Literal(value=int(tok.value))

        if tok.type == TT.REAL:
            self._advance()
            return Literal(value=float(tok.value))

        if tok.type == TT.KEYWORD:
            upper = tok.value.upper()
            if upper == "NULL":
                self._advance()
                from iai_mcp.lillibrain.sql.types import SqlNull
                return Literal(value=SqlNull)
            if upper == "TRUE":
                self._advance()
                return Literal(value=1)
            if upper == "FALSE":
                self._advance()
                return Literal(value=0)

        if (
            tok.type in (TT.IDENT, TT.KEYWORD)
            and tok.value.upper() == "COALESCE"
            and self._pos + 1 < len(self._tokens)
            and self._tokens[self._pos + 1].type == TT.PUNCT
            and self._tokens[self._pos + 1].value == "("
        ):
            self._advance()
            self._expect("(")
            args = [self._parse_primary()]
            while self._at_punct(","):
                self._advance()
                args.append(self._parse_primary())
            self._expect(")")
            if len(args) != 2:
                raise ParseError(
                    f"COALESCE expects exactly 2 arguments, got {len(args)}"
                )
            from iai_mcp.lillibrain.sql.ast_nodes import Coalesce  # noqa: PLC0415
            return Coalesce(args=args)

        if (
            tok.type in (TT.IDENT, TT.KEYWORD)
            and tok.value.upper() == "DATETIME"
            and self._pos + 1 < len(self._tokens)
            and self._tokens[self._pos + 1].type == TT.PUNCT
            and self._tokens[self._pos + 1].value == "("
        ):
            self._advance()
            self._depth += 1
            if self._depth > _MAX_NESTING_DEPTH:
                raise ParseError(
                    f"expression nesting depth exceeds maximum of {_MAX_NESTING_DEPTH}; "
                    "simplify the predicate"
                )
            self._expect("(")
            args = [self._parse_primary()]
            while self._at_punct(","):
                self._advance()
                args.append(self._parse_primary())
            self._expect(")")
            self._depth -= 1
            if len(args) != 1:
                raise ParseError(
                    f"datetime() expects exactly 1 argument, got {len(args)}"
                )
            return FuncCall(name="datetime", args=args)

        if tok.type == TT.KEYWORD and tok.value.upper() == "EXCLUDED":
            raise ParseError(
                f"unexpected keyword EXCLUDED in expression context"
            )

        if tok.type in (TT.IDENT, TT.KEYWORD):
            name = self._advance().value
            if self._at_punct("."):
                self._advance()
                col = self._expect_name().value
                return ColumnRef(name=f"{name}.{col}")
            if self._at_keyword("OVER"):
                raise ParseError(
                    f"window functions (OVER) are not supported in this SQL subset"
                )
            return ColumnRef(name=name)

        raise ParseError(f"unexpected token {tok.value!r} in expression")

    def _reject_join(self) -> None:
        if self._at_keyword(*_JOIN_KEYWORDS):
            tok_val = self._peek().value
            raise ParseError(
                f"JOIN ({tok_val}) is not supported; only single-table queries are allowed"
            )


def parse_sql(sql: str) -> Stmt:
    tokens = tokenize(sql)
    parser = Parser(tokens)
    return parser.parse()

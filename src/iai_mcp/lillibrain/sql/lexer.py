from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto


class TT(Enum):
    KEYWORD = auto()
    IDENT = auto()
    INTEGER = auto()
    REAL = auto()
    STRING = auto()
    BLOB = auto()
    PLACEHOLDER = auto()
    NAMED_PARAM = auto()
    OP = auto()
    PUNCT = auto()
    EOF = auto()


@dataclass(frozen=True)
class Token:
    type: TT
    value: str


_KEYWORDS: frozenset[str] = frozenset({
    "SELECT", "INSERT", "UPDATE", "DELETE", "FROM", "WHERE", "AND", "OR", "NOT",
    "IS", "NULL", "IN", "LIKE", "LIMIT", "INTO", "VALUES", "SET", "ON", "CONFLICT",
    "DO", "NOTHING", "EXCLUDED", "CREATE", "TABLE", "IF", "EXISTS", "INDEX",
    "ALTER", "ADD", "COLUMN", "PRAGMA", "BEGIN", "COMMIT", "ROLLBACK",
    "INTEGER", "TEXT", "REAL", "BLOB", "PRIMARY", "KEY", "AUTOINCREMENT",
    "UNIQUE", "DEFAULT", "ORDER", "BY", "ASC", "DESC", "COUNT", "SUM",
    "MIN", "MAX", "IGNORE", "REPLACE", "TRUE", "FALSE",
})

_SCANNER: re.Scanner = re.Scanner([  # type: ignore[attr-defined]
    (r"--[^\n]*",               lambda s, t: None),
    (r"\s+",                    lambda s, t: None),
    (r"==|!=|<>|<=|>=|[=<>]",  lambda s, t: (TT.OP, "=" if t == "==" else t)),
    (r"\?",                     lambda s, t: (TT.PLACEHOLDER, t)),
    (r":[A-Za-z_][A-Za-z0-9_]*", lambda s, t: (TT.NAMED_PARAM, t)),
    (r"[(),;.*]",               lambda s, t: (TT.PUNCT, t)),
    (r"[0-9]+\.[0-9]+",        lambda s, t: (TT.REAL, t)),
    (r"[0-9]+",                 lambda s, t: (TT.INTEGER, t)),
    (r"'(?:[^'\\]|\\.)*'",     lambda s, t: (TT.STRING, t)),
    (r"[xX]'[0-9a-fA-F]*'",     lambda s, t: (TT.BLOB, t)),
    (r"\[[^\]]+\]",             lambda s, t: (TT.IDENT, t[1:-1])),
    (r"[A-Za-z_][A-Za-z0-9_]*", lambda s, t: (
        TT.KEYWORD if t.upper() in _KEYWORDS else TT.IDENT, t
    )),
])


def tokenize(sql: str) -> list[Token]:
    tokens_raw, remainder = _SCANNER.scan(sql)
    if remainder.strip():
        raise SyntaxError(f"unexpected token near: {remainder[:20]!r}")
    return [Token(tt, v) for tt, v in tokens_raw if tt is not None] + [Token(TT.EOF, "")]

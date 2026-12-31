from __future__ import annotations


class _SqlNullType:
    _instance: _SqlNullType | None = None

    def __new__(cls) -> _SqlNullType:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __bool__(self) -> bool:  # noqa: ANN101
        return False

    def __repr__(self) -> str:
        return "SqlNull"


SqlNull = _SqlNullType()


def sql_compare(op: str, a: object, b: object) -> bool | _SqlNullType:
    if a is SqlNull or b is SqlNull:
        return SqlNull
    if op == "=":
        return a == b
    if op == "!=":
        return a != b
    if op == "<":
        return a < b  # type: ignore[operator]
    if op == "<=":
        return a <= b  # type: ignore[operator]
    if op == ">":
        return a > b  # type: ignore[operator]
    if op == ">=":
        return a >= b  # type: ignore[operator]
    raise ValueError(f"sql_compare: unknown operator {op!r}")


def sql_is_null(a: object) -> bool:
    return a is SqlNull


def sql_and(a: object, b: object) -> bool | _SqlNullType:
    if (a is not SqlNull and not bool(a)) or (b is not SqlNull and not bool(b)):
        return False
    if a is SqlNull or b is SqlNull:
        return SqlNull
    return bool(a) and bool(b)


def sql_or(a: object, b: object) -> bool | _SqlNullType:
    if (a is not SqlNull and bool(a)) or (b is not SqlNull and bool(b)):
        return True
    if a is SqlNull or b is SqlNull:
        return SqlNull
    return bool(a) or bool(b)


def sql_not(a: object) -> bool | _SqlNullType:
    if a is SqlNull:
        return SqlNull
    return not bool(a)

"""Catching discipline: `except OperationalError` must NOT swallow disk damage, so corruption raises the bare `DatabaseError` parent — mirror that split in new code."""

from __future__ import annotations


class Error(Exception):
    pass


class DatabaseError(Error):
    pass


class OperationalError(DatabaseError):
    pass


class IntegrityError(DatabaseError):
    pass


class CanonicalSourceViolation(IntegrityError):
    pass

class ProgrammingError(DatabaseError):
    pass


class DataError(DatabaseError):
    pass


class InterfaceError(Error):
    pass


ERR_EMBEDDER_REFUSAL = -32011

from __future__ import annotations

import shlex
import shutil
from typing import Callable, Optional


def quote_posix(value: str) -> str:
    return shlex.quote(value)


def quote_powershell(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def resolve_bash(which: Optional[Callable[[str], Optional[str]]] = None) -> str:
    finder = which or shutil.which
    return finder("bash") or "bash"

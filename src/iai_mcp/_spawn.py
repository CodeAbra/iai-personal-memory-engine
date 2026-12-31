from __future__ import annotations

import multiprocessing
from multiprocessing import util
from multiprocessing.context import SpawnContext

_inherited_flags = util._args_from_interpreter_flags


def _flags_with_safe_path() -> list[str]:
    flags = _inherited_flags()
    return flags if "-P" in flags or "-I" in flags else [*flags, "-P"]


def spawn_context() -> SpawnContext:
    util._args_from_interpreter_flags = _flags_with_safe_path
    return multiprocessing.get_context("spawn")

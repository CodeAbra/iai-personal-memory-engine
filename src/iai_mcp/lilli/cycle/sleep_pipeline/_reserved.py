from __future__ import annotations

from typing import Any, Callable


def step_reserved(
    self, interrupt_check: Callable[[], bool] | None,
) -> tuple[bool, dict[str, Any]]:
    return True, {}

from __future__ import annotations

import logging
import threading
from typing import Callable

logger = logging.getLogger(__name__)

_REGISTRY_LOCK = threading.RLock()
_PURGE_CALLBACKS: list[Callable[[int], None]] = []

_PURGE_FAILURE_COUNTS: dict[str, int] = {}


def register_store_purge(fn: Callable[[int], None]) -> None:
    with _REGISTRY_LOCK:
        if fn not in _PURGE_CALLBACKS:
            _PURGE_CALLBACKS.append(fn)


def purge_failure_counts() -> dict[str, int]:
    with _REGISTRY_LOCK:
        return dict(_PURGE_FAILURE_COUNTS)


def purge_store(store_id: int) -> None:
    with _REGISTRY_LOCK:
        callbacks = list(_PURGE_CALLBACKS)
    for fn in callbacks:
        try:
            fn(store_id)
        except Exception as exc:  # noqa: BLE001
            name = getattr(fn, "__name__", repr(fn))
            with _REGISTRY_LOCK:
                _PURGE_FAILURE_COUNTS[name] = _PURGE_FAILURE_COUNTS.get(name, 0) + 1
            logger.error(
                "purge_store_callback_failed",
                extra={"callback": name, "err": str(exc)[:200]},
            )
            continue

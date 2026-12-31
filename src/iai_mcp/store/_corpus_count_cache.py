from __future__ import annotations

import logging
import threading
from collections.abc import Callable

__all__ = ["CorpusCountCache"]

_log = logging.getLogger(__name__)

COUNT_KEYS: tuple[str, ...] = ("active", "pending", "edges")


class CorpusCountCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, int] = {}
        self._gen: int = 0
        self.on_invalidate: Callable[[], None] | None = None

    def get(self, key: str) -> int | None:
        with self._lock:
            return self._data.get(key)

    def put(self, key: str, value: int) -> None:
        with self._lock:
            self._data[key] = value

    def generation(self) -> int:
        with self._lock:
            return self._gen

    def put_if_gen(self, key: str, value: int, gen: int) -> None:
        with self._lock:
            if gen == self._gen:
                self._data[key] = value

    def adjust(self, key: str, delta: int) -> None:
        with self._lock:
            self._gen += 1
            if key in self._data:
                self._data[key] += delta
        self._fire_on_invalidate()

    def invalidate(self, *keys: str) -> None:
        with self._lock:
            self._gen += 1
            for key in keys:
                self._data.pop(key, None)
        self._fire_on_invalidate()

    def clear(self) -> None:
        with self._lock:
            self._gen += 1
            self._data.clear()
        self._fire_on_invalidate()

    def _fire_on_invalidate(self) -> None:
        hook = self.on_invalidate
        if hook is None:
            return
        try:
            hook()
        except Exception as exc:  # noqa: BLE001
            _log.debug("CorpusCountCache.on_invalidate hook failed: %s", exc)

    def __repr__(self) -> str:
        with self._lock:
            snapshot = dict(self._data)
        return f"CorpusCountCache({snapshot!r})"

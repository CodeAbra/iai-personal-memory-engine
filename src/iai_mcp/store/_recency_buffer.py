from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator

__all__ = ["RecencyMarker", "RecencyBuffer"]

_MIN_DT = datetime.min.replace(tzinfo=timezone.utc)


def _as_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return _MIN_DT
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@dataclass
class RecencyMarker:
    id: str
    literal_surface: str
    created_at: datetime | None
    session_id: str | None
    embedding_pending: int
    role: str | None
    source_rowid: int
    tier: str = "episodic"


class RecencyBuffer:
    def __init__(self, maxlen: int = 200) -> None:
        if maxlen < 1:
            raise ValueError(f"maxlen must be >= 1, got {maxlen}")
        self._maxlen = maxlen
        self._entries: dict[str, RecencyMarker] = {}
        self._lock = threading.Lock()
        self._warm = False

    @property
    def is_warm(self) -> bool:
        return self._warm

    @is_warm.setter
    def is_warm(self, value: bool) -> None:
        self._warm = value

    def push(self, entry: RecencyMarker) -> None:
        with self._lock:
            self._entries[entry.id] = entry
            if len(self._entries) > self._maxlen:
                self._evict_oldest()

    def reconcile_reembed(self, entry_id: str) -> None:
        with self._lock:
            existing = self._entries.get(entry_id)
            if existing is not None:
                self._entries[entry_id] = RecencyMarker(
                    id=existing.id,
                    literal_surface=existing.literal_surface,
                    created_at=existing.created_at,
                    session_id=existing.session_id,
                    embedding_pending=0,
                    role=existing.role,
                    source_rowid=existing.source_rowid,
                    tier=existing.tier,
                )

    def markers(self, n: int) -> list[RecencyMarker]:
        with self._lock:
            snapshot = list(self._entries.values())

        eligible = [
            e for e in snapshot
            if e.embedding_pending == 1
            or (e.role == "user" and e.tier == "episodic")
        ]

        def _sort_key(r: RecencyMarker):
            epoch = _as_utc(r.created_at).timestamp()
            branch_rank = 0 if r.embedding_pending == 1 else 1
            return (-epoch, branch_rank, -r.source_rowid)

        eligible.sort(key=_sort_key)
        return eligible[:n]

    def evict(self, entry_id: str) -> None:
        with self._lock:
            self._entries.pop(entry_id, None)

    def replace_all(self, entries: list[RecencyMarker]) -> None:
        with self._lock:
            self._entries = {}
            for e in entries:
                self._entries[e.id] = e
                if len(self._entries) > self._maxlen:
                    self._evict_oldest()
            self._warm = True

    def merge_warm(self, entries: list[RecencyMarker]) -> None:
        with self._lock:
            sentinels = {
                eid: e
                for eid, e in self._entries.items()
                if e.source_rowid == -1
            }
            new_entries: dict[str, RecencyMarker] = {}
            for e in entries:
                new_entries[e.id] = e
                if len(new_entries) > self._maxlen:
                    oldest_id = min(
                        new_entries,
                        key=lambda eid: _as_utc(new_entries[eid].created_at),
                    )
                    del new_entries[oldest_id]
            for eid, sentinel in sentinels.items():
                if eid not in new_entries:
                    new_entries[eid] = sentinel
            self._entries = new_entries
            self._warm = True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._warm = False

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __iter__(self) -> Iterator[RecencyMarker]:
        with self._lock:
            snapshot = list(self._entries.values())
        return iter(snapshot)

    def _evict_oldest(self) -> None:
        """Called under the lock."""
        oldest_id = min(
            self._entries,
            key=lambda eid: _as_utc(self._entries[eid].created_at),
        )
        del self._entries[oldest_id]

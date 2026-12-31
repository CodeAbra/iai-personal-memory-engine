from __future__ import annotations

import threading

import numpy as np

__all__ = ["ExactCosineIndex"]


def _normalize_row(vec: np.ndarray) -> tuple[np.ndarray, bool]:
    v = np.asarray(vec, dtype=np.float32)
    coerced = False
    if not bool(np.isfinite(v).all()):
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        coerced = True
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return np.zeros_like(v, dtype=np.float32), coerced
    return (v / norm).astype(np.float32), coerced


class ExactCosineIndex:
    def __init__(self, embed_dim: int = 384) -> None:
        self._embed_dim = embed_dim
        self._lock = threading.Lock()
        self._m: np.ndarray | None = None
        self._count = 0
        self._ids: list[str] = []
        self._id_to_row: dict[str, int] = {}
        self._warm = False
        self._generation = 0
        self._coerced_cue_total = 0
        self._coerced_row_total = 0

    @property
    def is_warm(self) -> bool:
        with self._lock:
            return self._warm

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def coerced_cue_total(self) -> int:
        return self._coerced_cue_total

    @property
    def coerced_row_total(self) -> int:
        return self._coerced_row_total

    def build(
        self,
        rows: list[tuple[str, bytes]],
        expected_generation: int | None = None,
    ) -> bool:
        expected_len = self._embed_dim * 4
        capacity = max(len(rows), 16)
        matrix = np.zeros((capacity, self._embed_dim), dtype=np.float32)
        ids: list[str] = []
        id_to_row: dict[str, int] = {}

        row_idx = 0
        coerced_rows = 0
        for record_id, blob in rows:
            if not blob or len(blob) != expected_len:
                continue
            vec = np.frombuffer(blob, dtype=np.float32)
            unit, coerced = _normalize_row(vec)
            matrix[row_idx] = unit
            if coerced:
                coerced_rows += 1
            ids.append(record_id)
            id_to_row[record_id] = row_idx
            row_idx += 1

        with self._lock:
            if (
                expected_generation is not None
                and self._generation != expected_generation
            ):
                return False
            self._m = matrix
            self._ids = ids
            self._id_to_row = id_to_row
            self._count = row_idx
            self._warm = True
            self._coerced_row_total += coerced_rows
            return True

    def top_k(
        self, vec: list[float] | np.ndarray, k: int
    ) -> list[tuple[str, float]] | None:
        """Returns None when cold (caller must rebuild via ``build()``)."""
        cue = np.asarray(vec, dtype=np.float32)
        cue_unit, cue_coerced = _normalize_row(cue)

        with self._lock:
            if cue_coerced:
                self._coerced_cue_total += 1
            if not self._warm or self._m is None:
                return None
            count = self._count
            if count == 0:
                return []

            active = self._m[:count]
            sims = active @ cue_unit

            k_eff = min(k, count)
            order = np.argsort(-sims, kind="stable")[:k_eff]

            ids = self._ids
            return [(ids[i], float(sims[i])) for i in order]

    def upsert(self, record_id: str, vec: list[float] | np.ndarray) -> None:
        cue = np.asarray(vec, dtype=np.float32)
        unit, coerced = _normalize_row(cue)

        with self._lock:
            if not self._warm or self._m is None:
                return
            if coerced:
                self._coerced_row_total += 1

            existing_row = self._id_to_row.get(record_id)
            if existing_row is not None:
                self._m[existing_row] = unit
                return

            if self._count >= self._m.shape[0]:
                new_capacity = max(self._m.shape[0] * 2, 16)
                grown = np.zeros((new_capacity, self._embed_dim), dtype=np.float32)
                grown[: self._count] = self._m[: self._count]
                self._m = grown

            row_idx = self._count
            self._m[row_idx] = unit
            self._ids.append(record_id)
            self._id_to_row[record_id] = row_idx
            self._count += 1

    def invalidate(self) -> None:
        with self._lock:
            self._warm = False
            self._m = None
            self._ids = []
            self._id_to_row = {}
            self._count = 0
            self._generation += 1

    def __len__(self) -> int:
        with self._lock:
            return self._count

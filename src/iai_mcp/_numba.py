from __future__ import annotations

import os

os.environ.setdefault("NUMBA_CACHE_DIR", "")
os.environ.setdefault("NUMBA_CACHE_LOCATOR_CLASSES", "")

from numba import njit  # noqa: E402

__all__ = ["njit"]

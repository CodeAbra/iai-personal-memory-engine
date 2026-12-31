"""The step is wrapped fail-soft: the helper must never raise on any platform, because it runs after a successful step whose progress is already persisted."""
from __future__ import annotations

import gc
import logging
import time

logger = logging.getLogger(__name__)


def _current_rss_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001
        return 0


def _step_memory_relief(label: str = "") -> dict:
    t0 = time.monotonic()
    rss_before = _current_rss_bytes()

    try:
        gc.collect()
    except Exception as exc:  # noqa: BLE001
        logger.debug("gc.collect failed for step %s: %s", label, exc)

    rss_after = _current_rss_bytes()
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    rss_before_mb = rss_before / 1e6
    rss_after_mb = rss_after / 1e6
    rss_signed = rss_before_mb - rss_after_mb
    return {
        "rss_before_mb": round(rss_before_mb, 3),
        "rss_after_mb": round(rss_after_mb, 3),
        "rss_delta_mb": round(max(0.0, rss_signed), 3),
        "rss_signed_delta_mb": round(rss_signed, 3),
        "zone_reclaimed_mb": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
    }

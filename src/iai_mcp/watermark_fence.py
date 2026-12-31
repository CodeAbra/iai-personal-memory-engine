from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

CONSOLIDATION_LAG_WARN_SEC: int = 48 * 3600

_STATUS_CURRENT = "current"
_STATUS_LAGGING = "lagging"
_STATUS_IMPOSSIBLE = "impossible"
_STATUS_NEVER_RUN = "never_run"

_PACK_WATERMARK_RE = re.compile(r"^<!-- iai-mcp:source_watermark=(.*) -->$")

_DEFAULT_PACK_CACHE_PATH = Path.home() / ".iai-mcp" / ".session-start-payload.cached.md"


@dataclass(frozen=True)
class LayerStatus:
    status: str
    value: "str | None"


@dataclass(frozen=True)
class FenceResult:
    episodic: "str | None"
    pack: LayerStatus
    consolidation: LayerStatus
    ok: bool


def read_episodic_watermark(store_root: "Path | str") -> "str | None":
    from iai_mcp import store_watermark

    return store_watermark.read(Path(store_root) / "hippo")


def read_consolidation_watermark(store_root: "Path | str | None" = None) -> "str | None":
    from iai_mcp.lifecycle_state import lifecycle_state_path, load_state

    record = load_state(lifecycle_state_path(store_root))
    value = record.get("consolidated_watermark")
    return value if isinstance(value, str) and value else None


def read_pack_watermark(cache_path: "Path | str | None" = None) -> "str | None":
    path = Path(cache_path) if cache_path is not None else _DEFAULT_PACK_CACHE_PATH
    try:
        with path.open("r", encoding="utf-8") as fh:
            first_line = fh.readline().rstrip("\n")
    except OSError:
        return None
    match = _PACK_WATERMARK_RE.match(first_line)
    return match.group(1) if match else None


def _normalize_ts(value: "str | None") -> "datetime | None":
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _pack_layer_status(
    episodic_dt: "datetime | None", pack: "str | None",
) -> "tuple[str, bool]":
    if not pack:
        return _STATUS_CURRENT, True
    pack_dt = _normalize_ts(pack)
    if pack_dt is None or episodic_dt is None:
        return _STATUS_CURRENT, True
    if pack_dt > episodic_dt:
        return _STATUS_IMPOSSIBLE, False
    if pack_dt == episodic_dt:
        return _STATUS_CURRENT, True
    return _STATUS_LAGGING, True


def _consolidation_layer_status(
    episodic_dt: "datetime | None", consolidation: "str | None", warn_lag_sec: float,
) -> "tuple[str, bool]":
    if not consolidation:
        return _STATUS_NEVER_RUN, True
    cons_dt = _normalize_ts(consolidation)
    if cons_dt is None:
        return _STATUS_NEVER_RUN, True
    if episodic_dt is None:
        return _STATUS_CURRENT, True
    if cons_dt > episodic_dt:
        return _STATUS_IMPOSSIBLE, False
    lag_sec = (episodic_dt - cons_dt).total_seconds()
    if lag_sec > warn_lag_sec:
        return _STATUS_LAGGING, True
    return _STATUS_CURRENT, True


def check_fence(
    episodic: "str | None",
    consolidation: "str | None",
    pack: "str | None",
    *,
    now: "datetime | None" = None,
    warn_lag_sec: float = CONSOLIDATION_LAG_WARN_SEC,
) -> FenceResult:
    del now
    episodic_dt = _normalize_ts(episodic)

    pack_status, pack_ok = _pack_layer_status(episodic_dt, pack)
    consolidation_status, consolidation_ok = _consolidation_layer_status(
        episodic_dt, consolidation, warn_lag_sec,
    )

    return FenceResult(
        episodic=episodic,
        pack=LayerStatus(status=pack_status, value=pack),
        consolidation=LayerStatus(status=consolidation_status, value=consolidation),
        ok=pack_ok and consolidation_ok,
    )


__all__ = [
    "CONSOLIDATION_LAG_WARN_SEC",
    "LayerStatus",
    "FenceResult",
    "read_episodic_watermark",
    "read_consolidation_watermark",
    "read_pack_watermark",
    "check_fence",
]

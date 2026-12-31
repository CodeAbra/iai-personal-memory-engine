from __future__ import annotations

import base64
import json
import logging
import os
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from iai_mcp.store import MemoryStore

from iai_mcp.store import EDGES_TABLE, RECORDS_TABLE
from iai_mcp.store._purge_registry import purge_store, register_store_purge

logger = logging.getLogger(__name__)


_record_buffer: dict[int, list[dict]] = {}
_record_last_flush_at: dict[int, datetime] = {}


def _record_id_is_durable(store: "MemoryStore", record_id: object) -> bool:
    if record_id is None:
        return False
    with store.db._conn_lock:
        row = store.db._conn.execute(
            "SELECT 1 FROM records WHERE id = ? LIMIT 1", (str(record_id),)
        ).fetchone()
    return row is not None


_QUARANTINE_DIRNAME = ".record-quarantine"


def _recoverable_row(row: dict) -> dict:
    def _enc(v: object) -> object:
        if isinstance(v, (bytes, bytearray)):
            return {"__bytes_b64__": base64.b64encode(bytes(v)).decode("ascii")}
        return v

    return {k: _enc(v) for k, v in row.items()}


def _quarantine_record_row(store: "MemoryStore", row: dict, reason: str) -> str | None:
    record_id = row.get("id") if isinstance(row, dict) else None
    try:
        now = datetime.now(timezone.utc)
        qdir = store.root / _QUARANTINE_DIRNAME
        qdir.mkdir(parents=True, exist_ok=True)
        os.chmod(qdir, 0o700)
        target = qdir / f"{now:%Y%m%dT%H%M%S}-{os.getpid()}.jsonl"
        line = json.dumps(
            {
                "quarantined_at": now.isoformat(),
                "reason": reason,
                "id": record_id,
                "row": _recoverable_row(row),
            },
            ensure_ascii=False,
            default=str,
        )
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(target, 0o600)
        return str(target)
    except Exception as exc:  # noqa: BLE001
        logger.critical(
            "flush_record_buffer_quarantine_write_failed",
            extra={"id": record_id, "err": str(exc)[:200]},
        )
        return None


def _flush_records_isolating_integrity_errors(
    store: "MemoryStore", pending: list[dict]
) -> tuple[list[dict], list[dict]]:
    from iai_mcp.errors import IntegrityError

    tbl = store.db.open_table(RECORDS_TABLE)
    landed: list[dict] = []
    terminal: list[dict] = []
    for row in pending:
        try:
            tbl.add([row])
        except IntegrityError as exc:
            msg = str(exc)
            record_id = row.get("id") if isinstance(row, dict) else None
            if "UNIQUE constraint failed" in msg and _record_id_is_durable(
                store, record_id
            ):
                logger.warning(
                    "flush_record_buffer_dropped_durable_duplicate",
                    extra={"id": record_id, "err": msg[:200]},
                )
                terminal.append(row)
                continue
            qpath = _quarantine_record_row(store, row, reason=msg[:200])
            logger.error(
                "flush_record_buffer_integrity_quarantined",
                extra={"id": record_id, "err": msg[:200], "quarantine": qpath},
            )
            try:
                from iai_mcp.events import write_event

                write_event(
                    store,
                    "record_quarantined",
                    {
                        "id": record_id,
                        "reason": msg[:200],
                        "quarantine_path": qpath,
                        "recoverable": qpath is not None,
                    },
                    severity="error",
                    buffered=False,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("record_quarantined telemetry failed: %s", str(exc)[:120])
            terminal.append(row)
            continue
        except (OSError, RuntimeError, ValueError) as exc:
            record_id = row.get("id") if isinstance(row, dict) else None
            logger.warning(
                "flush_record_buffer_row_retry_transient",
                extra={"id": record_id, "err": str(exc)[:120]},
            )
            break
        landed.append(row)
        terminal.append(row)
    return landed, terminal


def flush_record_buffer(store: "MemoryStore") -> int:
    from iai_mcp.errors import IntegrityError
    from iai_mcp.events import _BUFFER_LOCK

    with _BUFFER_LOCK:
        store_id = id(store)
        # Snapshot WITHOUT removing: records carry verbatim literal_surface and must
        # never be dropped on a write fault.
        buffered = _record_buffer.get(store_id)
        if not buffered:
            return 0
        pending = list(buffered)
        n_pending = len(pending)
        try:
            store.db.open_table(RECORDS_TABLE).add(pending)
            landed = pending
            terminal_rows = pending
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning(
                "flush_record_buffer_failed",
                extra={"n": n_pending, "err": str(exc)[:120]},
            )
            return 0
        except IntegrityError:
            landed, terminal_rows = _flush_records_isolating_integrity_errors(
                store, pending
            )
        flushed_ids = {id(p) for p in terminal_rows}
        remaining = [r for r in _record_buffer.get(store_id, []) if id(r) not in flushed_ids]
        if remaining:
            _record_buffer[store_id] = remaining
        else:
            _record_buffer.pop(store_id, None)
        _record_last_flush_at[store_id] = datetime.now(timezone.utc)
        pending = landed
        n_pending = len(landed)
        try:
            _cc = getattr(store, "_corpus_count_cache", None)
            if _cc is not None:
                _n_active = _n_pending = 0
                for _r in pending:
                    if _r.get("tombstoned_at") is not None:
                        continue
                    if int(_r.get("embedding_pending", 0) or 0):
                        _n_pending += 1
                    else:
                        _n_active += 1
                if _n_active:
                    _cc.adjust("active", _n_active)
                if _n_pending:
                    _cc.adjust("pending", _n_pending)
        except Exception:  # noqa: BLE001
            pass
        _feed_exact = getattr(store, "_feed_exact_index", None)
        if _feed_exact is not None:
            for _item in pending:
                try:
                    if int(_item.get("embedding_pending", 0) or 0) == 1:
                        continue
                    _feed_exact(_item["id"], _item["embedding"])
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "exact-index feed failed for %s: %s",
                        _item.get("id") if isinstance(_item, dict) else None,
                        type(exc).__name__,
                    )
                    continue
        try:
            _lex = getattr(store, "_lexical_idx", None)
            if _lex is not None and _lex.generation is not None:
                _gen = None
                try:
                    _gen = store._corpus_count_cache.generation()
                except Exception:  # noqa: BLE001
                    pass
                _lex.restamp(_gen)
        except Exception:  # noqa: BLE001
            pass
        try:
            from iai_mcp.events import write_event
            write_event(
                store,
                "lance_buffer_flush",
                {"table": "records", "count": n_pending},
                severity="info",
                buffered=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("lance_buffer_flush telemetry failed: %s", str(exc)[:120])
        return n_pending


def should_flush_record_buffer(store_id: int, max_size: int | None = None) -> bool:
    if max_size is None:
        try:
            max_size = int(os.environ.get("IAI_MCP_RECORD_BUFFER_MAX", "500"))
        except ValueError:
            max_size = 500
    return len(_record_buffer.get(store_id, [])) >= max_size


def should_flush_record_buffer_by_time(
    store_id: int,
    last_flush_at: datetime | None,
    max_age_sec: float = 5.0,
) -> bool:
    if not _record_buffer.get(store_id):
        return False
    if last_flush_at is None:
        return True
    return (datetime.now(timezone.utc) - last_flush_at).total_seconds() >= max_age_sec


_edge_buffer: dict[int, list[dict]] = {}
_edge_last_flush_at: dict[int, datetime] = {}


def _reset_record_edge_buffers(store_id: int) -> None:
    from iai_mcp.events import _BUFFER_LOCK

    with _BUFFER_LOCK:
        _record_buffer.pop(store_id, None)
        _record_last_flush_at.pop(store_id, None)
        _edge_buffer.pop(store_id, None)
        _edge_last_flush_at.pop(store_id, None)


register_store_purge(_reset_record_edge_buffers)


def reset_store_buffers(store_id: int) -> None:
    purge_store(store_id)


def flush_edge_buffer(store: "MemoryStore") -> int:
    from iai_mcp.events import _BUFFER_LOCK

    with _BUFFER_LOCK:
        store_id = id(store)
        buffered = _edge_buffer.get(store_id)
        if not buffered:
            return 0
        pending = list(buffered)
        n_pending = len(pending)
        try:
            store.db.open_table(EDGES_TABLE).merge_insert(["src", "dst", "edge_type"]).execute(pending)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning(
                "flush_edge_buffer_failed",
                extra={"n": n_pending, "err": str(exc)[:120]},
            )
            return 0
        flushed_ids = {id(p) for p in pending}
        remaining = [r for r in _edge_buffer.get(store_id, []) if id(r) not in flushed_ids]
        if remaining:
            _edge_buffer[store_id] = remaining
        else:
            _edge_buffer.pop(store_id, None)
        _edge_last_flush_at[store_id] = datetime.now(timezone.utc)
        try:
            _cc = getattr(store, "_corpus_count_cache", None)
            if _cc is not None:
                _cc.invalidate("edges")
        except Exception:  # noqa: BLE001
            pass
        try:
            from iai_mcp.events import write_event
            write_event(
                store,
                "lance_buffer_flush",
                {"table": "edges", "count": n_pending},
                severity="info",
                buffered=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("lance_buffer_flush telemetry failed: %s", str(exc)[:120])
        return n_pending


def should_flush_edge_buffer(store_id: int, max_size: int | None = None) -> bool:
    if max_size is None:
        try:
            max_size = int(os.environ.get("IAI_MCP_EDGE_BUFFER_MAX", "500"))
        except ValueError:
            max_size = 500
    return len(_edge_buffer.get(store_id, [])) >= max_size


def should_flush_edge_buffer_by_time(
    store_id: int,
    last_flush_at: datetime | None,
    max_age_sec: float = 5.0,
) -> bool:
    if not _edge_buffer.get(store_id):
        return False
    if last_flush_at is None:
        return True
    return (datetime.now(timezone.utc) - last_flush_at).total_seconds() >= max_age_sec

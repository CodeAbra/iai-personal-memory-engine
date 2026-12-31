from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from collections.abc import Sequence
from typing import Any, Callable
from uuid import UUID

import logging

from iai_mcp.hippo import _REAL_IAI_ROOT, AccessMode, HippoDB, HippoIntegrityError

from iai_mcp.hippo import _schema

from iai_mcp.crypto import (
    CryptoKey,
    decrypt_field,
    encrypt_field,
    is_encrypted,
)
from iai_mcp.types import (
    EPISTEMIC_STATUS_ENUM,
    HV_TIER_ENUM,
    SALIENCE_LEVEL_ENUM,
    SALIENCE_LEVEL_RANK,
    SCHEMA_VERSION_CURRENT,
    MemoryRecord,
    TIER_ENUM,
)

from iai_mcp.store import (
    RECORDS_TABLE, EDGES_TABLE, EDGE_TYPES, _STC_TIER_ORDER, GateAction, GatePayload, _resolve_embed_dim, _PendingTurn,
)
from iai_mcp.store._buffers import (
    _record_buffer, _record_last_flush_at,
    _edge_buffer, _edge_last_flush_at,
    flush_record_buffer, should_flush_record_buffer,
    flush_edge_buffer, should_flush_edge_buffer,
    reset_store_buffers,
)

logger = logging.getLogger(__name__)

# Every write site that chunks pairs into boost_edges must stay at or under this size, or it
# falls onto the full-table scan.
BOOST_EDGES_SMALL_BATCH = 4


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _slow_ann_log_threshold_ms() -> float:
    try:
        return float(os.environ.get("IAI_MCP_SLOW_ANN_LOG_MS", "500"))
    except ValueError:
        return 500.0


def _recency_buffer_maxlen() -> int:
    import os as _os
    raw = _os.environ.get("IAI_MCP_RECENCY_BUFFER_MAXLEN", "")
    try:
        v = int(raw)
        return v if v > 0 else 200
    except (TypeError, ValueError):
        return 200


_UUID_HYPHEN_POSITIONS = (8, 13, 18, 23)
_UUID_HEX = frozenset("0123456789abcdefABCDEF")


def _is_canonical_uuid_str(s: str) -> bool:
    if len(s) != 36:
        return False
    for i, ch in enumerate(s):
        if i in _UUID_HYPHEN_POSITIONS:
            if ch != "-":
                return False
        elif ch not in _UUID_HEX:
            return False
    return True


def _uuid_literal(value):
    from iai_mcp.store import _uuid_literal as _impl
    return _impl(value)


def _normalize_ts_for_compare(value) -> str:
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if hasattr(value, "to_pydatetime"):
        dt = value.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    try:
        dt = datetime.fromisoformat(
            str(value).replace("Z", "+00:00").replace(" ", "T")
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"must be ISO-8601, got {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _derive_role(tags: list[str] | None) -> str | None:
    for t in (tags or []):
        if isinstance(t, str) and t.startswith("role:"):
            return t[len("role:"):]
    return None


def _derive_live(tombstoned_at: "str | None") -> int:
    return 0 if tombstoned_at else 1


def _parse_ts_field(val: Any) -> "datetime | None":
    import pandas as pd
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    if hasattr(val, "to_pydatetime"):
        dt = val.to_pydatetime()
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(val).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@dataclass
class RankCandidateView:
    id: UUID
    embedding: "list[float] | None"
    literal_surface: str
    aaak_index: str = ""
    created_at: datetime = field(default_factory=_utc_now)
    stability: float = 0.0
    tier: str = "episodic"
    tags: list = field(default_factory=list)
    language: str = "en"
    community_id: "UUID | None" = None
    structure_hv: bytes = b""
    salience_level: str = "unflagged"
    provenance: list = field(default_factory=list)
    profile_modulation_gain: dict = field(default_factory=dict)
    valence: float = 0.0
    directive: bool = False


class MemoryStore:

    def __init__(
        self,
        path: Path | str | None = None,
        user_id: str = "default",
        read_consistency_interval: timedelta | None = None,
        *,
        access_mode: AccessMode = AccessMode.EXCLUSIVE,
        read_only: bool = False,
        persist_index: bool = True,
    ) -> None:
        from iai_mcp.store import DEFAULT_STORAGE_PATH as _DSP
        env_path = os.environ.get("IAI_MCP_STORE")
        if path is not None:
            self.root = Path(path)
        elif env_path:
            self.root = Path(env_path)
        else:
            self.root = Path(_DSP)
        if os.environ.get("PYTEST_CURRENT_TEST") and self.root == _REAL_IAI_ROOT:
            raise RuntimeError(
                "hermeticity guard: store-root resolved to the real home store "
                "during a test run; tests must use a tmp path (autouse redirect "
                "fixture). This guard never fires in normal operation."
            )
        self.root.mkdir(parents=True, exist_ok=True)
        from iai_mcp.store._buffers import reset_store_buffers
        reset_store_buffers(id(self))
        self._read_consistency_interval: timedelta | None = read_consistency_interval
        self._user_id: str = user_id
        self._crypto_key_wrapper: CryptoKey = CryptoKey(user_id=user_id, store_root=self.root)
        self._crypto_key: bytes | None = None
        import weakref
        _weak_key = weakref.WeakMethod(self._key)
        def _key_via_weakref() -> bytes:
            fn = _weak_key()
            if fn is None:
                raise RuntimeError("MemoryStore already collected")
            return fn()
        self.db: HippoDB = HippoDB(
            self.root,
            crypto_key_provider=_key_via_weakref,
            access_mode=access_mode,
            read_only=read_only,
            persist_index=persist_index,
        )
        self._embed_dim: int = _resolve_embed_dim()
        self._record_tags_backfill_ok: bool = True
        self._ensure_tables()
        self._run_boot_migrations()
        self._graph_sync_hook: Callable[[str, "MemoryRecord"], None] | None = None
        from iai_mcp.store._recency_buffer import RecencyBuffer as _RecencyBuffer
        self._recency_buffer = _RecencyBuffer(maxlen=_recency_buffer_maxlen())
        _weak_reconcile = weakref.ref(self._recency_buffer)

        def _recency_reconcile_via_weakref(rid) -> None:
            buf = _weak_reconcile()
            if buf is not None:
                buf.reconcile_reembed(str(rid))

        self.db.register_recency_reconcile(_recency_reconcile_via_weakref)
        _weak_feed = weakref.WeakMethod(self._feed_recency_pending)

        def _feed_recency_pending_via_weakref(**kwargs) -> None:
            fn = _weak_feed()
            if fn is not None:
                fn(**kwargs)

        self.db.register_recency_pending_feed(_feed_recency_pending_via_weakref)
        self._recency_warm_lock = threading.Lock()
        self._write_queue = None  # type: ignore[assignment]
        self._async_loop: asyncio.AbstractEventLoop | None = None
        self._async_thread: threading.Thread | None = None
        self._async_conn = None
        self._provenance_queue = None  # type: ignore[assignment]
        self._reinforce_queue = None  # type: ignore[assignment]
        self._count_memo_local = threading.local()
        from iai_mcp.store._corpus_count_cache import CorpusCountCache as _CorpusCountCache
        self._corpus_count_cache = _CorpusCountCache()
        _mark_stale = getattr(self.db, "mark_ro_pool_stale", None)
        if _mark_stale is not None:
            self._corpus_count_cache.on_invalidate = _mark_stale
        _weak_invalidate = weakref.WeakMethod(self._invalidate_corpus_count)

        def _invalidate_corpus_count_via_weakref(*keys: str) -> None:
            fn = _weak_invalidate()
            if fn is not None:
                fn(*keys)

        self.db.register_corpus_count_invalidate(_invalidate_corpus_count_via_weakref)

        _weak_adjust = weakref.WeakMethod(self._adjust_corpus_count)

        def _adjust_corpus_count_via_weakref(key: str, delta: int) -> None:
            fn = _weak_adjust()
            if fn is not None:
                fn(key, delta)

        _register_adjust = getattr(self.db, "register_corpus_count_adjust", None)
        if _register_adjust is not None:
            _register_adjust(_adjust_corpus_count_via_weakref)

        from iai_mcp.store._exact_index import ExactCosineIndex as _ExactCosineIndex
        self._exact_index = _ExactCosineIndex(self._embed_dim)
        self._exact_index_build_cooldown_until = 0.0
        # Single-flight guard for the cold-matrix build: concurrent callers (a warm-up
        # probe racing a first recall) must never run two whole-corpus builds of the
        # same matrix side by side.
        self._exact_index_build_lock = threading.Lock()
        # Rate-limit gate for the cue-coercion telemetry emit (recall is a hot path; an
        # upstream NaN-cue source must not emit every call).
        self._last_cue_nonfinite_emit_at = 0.0
        _weak_exact_feed = weakref.WeakMethod(self._feed_exact_index)

        def _feed_exact_index_via_weakref(record_id: str, vec) -> None:
            fn = _weak_exact_feed()
            if fn is not None:
                fn(record_id, vec)

        self.db.register_exact_index_feed(_feed_exact_index_via_weakref)

    def _invalidate_corpus_count(self, *keys: str) -> None:
        try:
            self._corpus_count_cache.invalidate(*keys)
        except Exception:  # noqa: BLE001
            pass

    def _adjust_corpus_count(self, key: str, delta: int) -> None:
        try:
            self._corpus_count_cache.adjust(key, delta)
        except Exception:  # noqa: BLE001
            pass

    @contextmanager
    def count_memo(self):
        if getattr(self._count_memo_local, "memo", None) is not None:
            yield
            return
        self._count_memo_local.memo = {}
        try:
            yield
        finally:
            self._count_memo_local.memo = None

    def close(self) -> None:
        if self.db is None:
            return

        from iai_mcp.events import _BUFFER_LOCK, flush_event_buffer

        with _BUFFER_LOCK:
            _log = logging.getLogger(__name__)
            try:
                flush_event_buffer(self)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "memorystore_close_drain_failed",
                    extra={
                        "flush": "flush_event_buffer",
                        "err_type": type(exc).__name__,
                        "err": str(exc)[:120],
                    },
                )
            try:
                flush_record_buffer(self)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "memorystore_close_drain_failed",
                    extra={
                        "flush": "flush_record_buffer",
                        "err_type": type(exc).__name__,
                        "err": str(exc)[:120],
                    },
                )
            try:
                flush_edge_buffer(self)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "memorystore_close_drain_failed",
                    extra={
                        "flush": "flush_edge_buffer",
                        "err_type": type(exc).__name__,
                        "err": str(exc)[:120],
                    },
                )

            try:
                from iai_mcp.retrieve import _tv_cache, _tv_cache_dirty
                _tv_cache.pop(self, None)
                _tv_cache_dirty.pop(self, None)
            except (ImportError, TypeError):
                pass

            self._drain_async_writes_on_close()

            self.db.close()
            self.db = None

        reset_store_buffers(id(self))

    def _drain_async_writes_on_close(self) -> None:
        _log = logging.getLogger(__name__)
        try:
            self.disable_provenance_queue()
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "memorystore_close_drain_failed",
                extra={
                    "flush": "disable_provenance_queue",
                    "err_type": type(exc).__name__,
                    "err": str(exc)[:120],
                },
            )
        try:
            self.disable_reinforce_queue()
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "memorystore_close_drain_failed",
                extra={
                    "flush": "disable_reinforce_queue",
                    "err_type": type(exc).__name__,
                    "err": str(exc)[:120],
                },
            )

        if self._write_queue is None:
            return

        bg_loop = self._async_loop
        queue = self._write_queue
        try:
            if bg_loop is not None:
                asyncio.run_coroutine_threadsafe(
                    queue.stop(), bg_loop
                ).result(timeout=5.0)
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "memorystore_close_drain_failed",
                extra={
                    "flush": "async_write_queue_stop",
                    "err_type": type(exc).__name__,
                    "err": str(exc)[:120],
                },
            )
        finally:
            try:
                if bg_loop is not None:
                    bg_loop.call_soon_threadsafe(bg_loop.stop)
                if self._async_thread is not None:
                    self._async_thread.join(timeout=5.0)
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "memorystore_close_drain_failed",
                    extra={
                        "flush": "async_loop_thread_stop",
                        "err_type": type(exc).__name__,
                        "err": str(exc)[:120],
                    },
                )
            finally:
                self._write_queue = None
                self._async_loop = None
                self._async_thread = None
                self._async_conn = None

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


    def _ensure_tables(self) -> None:
        try:
            tbl = self.db.open_table(RECORDS_TABLE)
            arrow_schema = tbl.schema
            emb_field = arrow_schema.field("embedding")
            actual_dim = getattr(emb_field.type, "list_size", None)
            if actual_dim and int(actual_dim) > 0:
                self._embed_dim = int(actual_dim)
        except (OSError, KeyError, ValueError, AttributeError) as exc:
            logger.debug("records table schema introspection skipped: %s", exc)

    def _run_boot_migrations(self) -> None:
        from iai_mcp.migrate._role_column import migrate_role_column
        try:
            migrate_role_column(self)
        except Exception as exc:  # noqa: BLE001
            logger.warning("boot migration migrate_role_column failed (non-fatal): %s", exc)

        from iai_mcp.migrate._live_flag_backfill import migrate_live_flag_backfill
        try:
            migrate_live_flag_backfill(self)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "boot migration migrate_live_flag_backfill failed (non-fatal): %s", exc
            )

        from iai_mcp.migrate._live_flag_backfill import reconcile_live_flag_drift
        try:
            reconcile_live_flag_drift(self)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "boot migration reconcile_live_flag_drift failed (non-fatal): %s", exc
            )

        from iai_mcp.migrate._record_tags_backfill import migrate_record_tags_backfill
        try:
            result = migrate_record_tags_backfill(self)
            self._record_tags_backfill_ok = bool(result.get("ok", False))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "boot migration migrate_record_tags_backfill failed (non-fatal): %s", exc
            )
            self._record_tags_backfill_ok = False

        from iai_mcp.migrate._salience_auto_migration import stamp_native_if_fresh
        try:
            stamp_native_if_fresh(self)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "boot migration stamp_native_if_fresh failed (non-fatal): %s", exc
            )

    def _table_names(self) -> list[str]:
        result = self.db.list_tables()
        if hasattr(result, "tables"):
            return list(result.tables)
        return list(result)

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    @property
    def user_id(self) -> str:
        return self._user_id


    def _key(self) -> bytes:
        if self._crypto_key is None:
            self._crypto_key = self._crypto_key_wrapper.get_or_create()
        return self._crypto_key

    def _ad(self, record_id: UUID | str) -> bytes:
        return _uuid_literal(record_id).encode("ascii")

    def _encrypt_for_record(self, record_id: UUID, value: str) -> str:
        if is_encrypted(value):
            return value
        return encrypt_field(value, self._key(), associated_data=self._ad(record_id))

    def _decrypt_for_record(self, record_id: UUID, value: str) -> str:
        if not is_encrypted(value):
            return value
        try:
            return decrypt_field(
                value, self._key(), associated_data=self._ad(record_id)
            )
        except ValueError as exc:
            raise HippoIntegrityError(
                f"records decrypt failed for id={record_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            from cryptography.exceptions import InvalidTag

            if not isinstance(exc, InvalidTag):
                raise
            raise HippoIntegrityError(
                f"records decrypt failed for id={record_id}: InvalidTag "
                "(wrong key generation? run `iai-mcp crypto recover-prior-key` "
                "with the retained .crypto.key.pre-rotate file)"
            ) from exc

    def _decrypt_for_record_or_none(
        self, record_id: UUID, value: str
    ) -> str | None:
        """None when the ciphertext opens under no available key — redaction and recovery paths classify such rows; they must never die on them, whatever exception taxonomy _decrypt_for_record adopts."""
        try:
            return self._decrypt_for_record(record_id, value)
        except HippoIntegrityError:
            return None

    def register_graph_sync_hook(
        self, hook: Callable[[str, MemoryRecord], None] | None
    ) -> None:
        self._graph_sync_hook = hook

    def _fire_graph_sync_hook(self, op: str, record: MemoryRecord) -> None:
        hook = self._graph_sync_hook
        if hook is None:
            return
        try:
            hook(op, record)
        except Exception as exc:  # noqa: BLE001
            logger.warning("graph_sync_hook failed op=%s: %s", op, exc, exc_info=True)
            try:
                sys.stderr.write(
                    json.dumps({
                        "event": "graph_sync_failed",
                        "op": op,
                        "record_id": str(getattr(record, "id", "")),
                        "error": str(exc),
                        "ts": datetime.now(timezone.utc).isoformat(),
                    })
                    + "\n"
                )
            except Exception:  # noqa: BLE001
                pass

    def _feed_recency(self, record: "MemoryRecord") -> None:
        try:
            from iai_mcp.store._recency_buffer import RecencyMarker as _RecencyMarker
            role = _derive_role(record.tags)
            ep = int(getattr(record, "embedding_pending", 0) or 0)
            if role != "user" and ep != 1:
                return
            session_id: str | None = None
            if record.provenance:
                try:
                    session_id = record.provenance[0].get("session_id")
                except Exception:  # noqa: BLE001
                    pass
            source_rowid = -1
            try:
                with self.db._conn_lock:
                    row = self.db._conn.execute(
                        "SELECT rowid FROM records WHERE id = ? LIMIT 1",
                        (str(record.id),),
                    ).fetchone()
                if row is not None:
                    source_rowid = int(row[0])
            except Exception as exc:  # noqa: BLE001
                logger.debug("recency_feed rowid lookup failed id=%s: %s", record.id, exc)
            from datetime import timezone as _tz_feed
            created_at = record.created_at
            if created_at is not None and created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=_tz_feed.utc)
            marker = _RecencyMarker(
                id=str(record.id),
                literal_surface=record.literal_surface,
                created_at=created_at,
                session_id=session_id,
                embedding_pending=ep,
                role=role,
                source_rowid=source_rowid,
                tier=getattr(record, "tier", "episodic") or "episodic",
            )
            self._recency_buffer.push(marker)
        except Exception as exc:  # noqa: BLE001
            logger.debug("recency_feed failed: %s", exc)

    def _feed_working(self, record: "MemoryRecord") -> None:
        """Mirrors _feed_recency's isolation contract exactly: a failure here must never crash or block a write."""
        try:
            from iai_mcp import working_tier
            working_tier.update_from_record(record, store=self)
        except Exception as exc:  # noqa: BLE001
            logger.debug("working_feed failed: %s", exc)

    def _feed_lexical(self, record: "MemoryRecord", *, restamp: bool = False) -> None:
        try:
            idx = getattr(self, "_lexical_idx", None)
            if idx is None or idx.generation is None:
                return
            idx.add_document(str(record.id), record.literal_surface or "")
            if restamp:
                try:
                    gen = self._corpus_count_cache.generation()
                except Exception:  # noqa: BLE001
                    gen = None
                idx.restamp(gen)
        except Exception as exc:  # noqa: BLE001
            logger.debug("lexical_feed failed: %s", exc)

    def _emit_store_watermark(self, record: "MemoryRecord") -> None:
        try:
            from iai_mcp.store_watermark import emit
            created = getattr(record, "created_at", None)
            sidecar_dir = getattr(self.db, "_hippo_dir", self.root / "hippo")
            emit(sidecar_dir, created.isoformat() if created is not None else "")
        except Exception as exc:  # noqa: BLE001
            logger.debug("watermark emit failed: %s", exc)

    def _feed_recency_pending(
        self,
        *,
        record_id: str,
        literal_surface: str,
        tags_json: str,
        provenance_json: str,
        created_at: str,
        tier: str = "episodic",
    ) -> None:
        try:
            import json as _json
            from iai_mcp.store._recency_buffer import RecencyMarker as _RecencyMarker
            from datetime import timezone as _tz

            role: str | None = None
            try:
                tags_list = _json.loads(tags_json) if tags_json else []
                for t in tags_list:
                    if isinstance(t, str) and t.startswith("role:"):
                        role = t[len("role:"):]
                        break
            except Exception:  # noqa: BLE001
                pass

            if role != "user":
                return

            ca = None
            try:
                ca = datetime.fromisoformat(
                    str(created_at).replace("Z", "+00:00").replace(" ", "T")
                )
                if ca.tzinfo is None:
                    ca = ca.replace(tzinfo=_tz.utc)
            except (TypeError, ValueError):
                pass

            session_id: str | None = None
            try:
                prov = _json.loads(provenance_json) if provenance_json else []
                if prov:
                    session_id = prov[0].get("session_id")
            except Exception:  # noqa: BLE001
                pass

            source_rowid = -1
            try:
                with self.db._conn_lock:
                    row = self.db._conn.execute(
                        "SELECT rowid FROM records WHERE id = ? LIMIT 1",
                        (record_id,),
                    ).fetchone()
                if row is not None:
                    source_rowid = int(row[0])
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "recency_pending_feed rowid lookup failed id=%s: %s",
                    record_id, exc,
                )

            marker = _RecencyMarker(
                id=record_id,
                literal_surface=literal_surface,
                created_at=ca,
                session_id=session_id,
                embedding_pending=1,
                role=role,
                source_rowid=source_rowid,
                tier=tier or "episodic",
            )
            self._recency_buffer.push(marker)
        except Exception as exc:  # noqa: BLE001
            logger.debug("recency_pending_feed failed: %s", exc)

    def insert_pending(
        self,
        *,
        record_id: str,
        tier: str,
        literal_surface: str,
        tags_json: str,
        provenance_json: str,
        created_at: str,
        updated_at: str,
    ) -> None:
        self.db.insert_pending_row(
            record_id=record_id,
            tier=tier,
            literal_surface=literal_surface,
            tags_json=tags_json,
            provenance_json=provenance_json,
            created_at=created_at,
            updated_at=updated_at,
        )

    def warm_recency_buffer(self) -> None:
        from iai_mcp.store._recency_buffer import RecencyMarker as _RecencyMarker
        import json as _json
        from datetime import timezone as _tz

        maxlen = self._recency_buffer._maxlen

        _RECENCY_BOOT_SQL = (
            "SELECT"
            " rowid, id, literal_surface, provenance_json,"
            " created_at, embedding_pending, role, tier, tags_json"
            " FROM records"
            " WHERE tombstoned_at IS NULL"
            "   AND ("
            "        COALESCE(embedding_pending, 0) = 1"
            "        OR (role = 'user' AND tier = 'episodic')"
            "       )"
            " ORDER BY created_at DESC"
            " LIMIT ?"
        )

        with self.db._conn_lock:
            rows = self.db._conn.execute(_RECENCY_BOOT_SQL, (maxlen,)).fetchall()

        new_buffer_entries: list[_RecencyMarker] = []
        for raw in rows:
            row = dict(raw)
            row_id = row.get("id") or ""
            ep = int(row.get("embedding_pending") or 0)
            role_raw = row.get("role")
            role: str | None = str(role_raw) if role_raw is not None else None
            tier_raw = row.get("tier")
            tier_val = str(tier_raw) if tier_raw is not None else None
            role_eligible = role == "user" and tier_val == "episodic"
            if ep != 1 and not role_eligible:
                continue

            literal_raw = row.get("literal_surface") or ""
            try:
                from uuid import UUID as _UUID
                row_uuid = _UUID(row_id)
                if is_encrypted(literal_raw):
                    literal_raw = self._decrypt_for_record(row_uuid, literal_raw)
            except Exception as exc:  # noqa: BLE001
                logger.debug("warm_recency_buffer decrypt failed id=%s: %s", row_id, exc)

            session_id: str | None = None
            prov_raw = row.get("provenance_json") or "[]"
            try:
                from uuid import UUID as _UUID2
                if is_encrypted(prov_raw):
                    prov_raw = self._decrypt_for_record(_UUID2(row_id), prov_raw)
                prov = _json.loads(prov_raw)
                if prov:
                    session_id = prov[0].get("session_id")
            except Exception:  # noqa: BLE001
                pass

            ca = None
            ca_raw = row.get("created_at")
            try:
                ca = datetime.fromisoformat(
                    str(ca_raw).replace("Z", "+00:00").replace(" ", "T")
                )
                if ca.tzinfo is None:
                    ca = ca.replace(tzinfo=_tz.utc)
            except (TypeError, ValueError):
                pass

            source_rowid = int(row.get("rowid") or -1)

            new_buffer_entries.append(_RecencyMarker(
                id=row_id,
                literal_surface=literal_raw,
                created_at=ca,
                session_id=session_id,
                embedding_pending=ep,
                role=role,
                source_rowid=source_rowid,
                tier=tier_val or "episodic",
            ))

        self._recency_buffer.merge_warm(new_buffer_entries)

    def insert(self, record: MemoryRecord) -> None:
        if record.tier not in TIER_ENUM:
            raise ValueError(f"invalid tier {record.tier!r}")
        if len(record.embedding) != self._embed_dim:
            raise ValueError(
                f"embedding must be {self._embed_dim}d, got {len(record.embedding)}"
            )
        if not record.structure_hv:
            try:
                from iai_mcp.tem import bind_structure
                record.structure_hv = bind_structure(record)
            except ImportError:
                pass

        from iai_mcp.daemon_config import _load_patsep_config
        from iai_mcp.events import TELEMETRY_EMBED_NONFINITE, write_event
        import numpy as _np_ins
        _emb_arr = _np_ins.asarray(record.embedding, dtype=_np_ins.float32)
        if not bool(_np_ins.all(_np_ins.isfinite(_emb_arr))):
            write_event(
                self,
                TELEMETRY_EMBED_NONFINITE,
                {
                    "record_id": str(record.id),
                    "nan_count": int(_np_ins.sum(_np_ins.isnan(_emb_arr))),
                    "inf_count": int(_np_ins.sum(_np_ins.isinf(_emb_arr))),
                },
                severity="error",
            )
            raise ValueError(
                f"embedding for record {record.id} contains non-finite values "
                f"(NaN or inf); a corrupt embedding must not be persisted"
            )
        _psep_cfg = _load_patsep_config()
        (
            _psep_action,
            _psep_payload,
            _psep_hits,
        ) = self._pattern_separation_gate_with_hits(record)
        _psep_near_dup_hit_id: str | None = None
        _psep_near_dup_cos: float | None = None
        _psep_edges_seeded = 0
        _psep_top_k_probed = len(_psep_hits)
        _psep_ann_prefilter_cos = getattr(record, "_psep_ann_prefilter_cos", None)
        _psep_exact_confirm_cos = getattr(record, "_psep_exact_confirm_cos", None)
        if _psep_action == GateAction.SKIP:
            _psep_near_dup_hit_id = str(_psep_payload)
            if _psep_hits:
                _psep_near_dup_cos = float(_psep_hits[0][1])
            if not _psep_cfg.dry_run:
                existing_id = (
                    _psep_payload if isinstance(_psep_payload, UUID)
                    else UUID(str(_psep_payload))
                )
                self.reinforce_record(existing_id)
                record.id = existing_id
                write_event(self, "pattern_separation_pass", {
                    "action": "skip",
                    "near_dup_hit_id": _psep_near_dup_hit_id,
                    "near_dup_cos": _psep_near_dup_cos,
                    "edges_seeded": 0,
                    "top_k_probed": _psep_top_k_probed,
                    "threshold_near_dup": float(_psep_cfg.near_dup_threshold),
                    "threshold_link": float(_psep_cfg.link_threshold),
                    "dry_run_mode": False,
                    "ann_prefilter_cos": _psep_ann_prefilter_cos,
                    "exact_confirm_cos": _psep_exact_confirm_cos,
                }, severity="info", buffered=True)
                return
            write_event(self, "pattern_separation_pass", {
                "action": "skip",
                "near_dup_hit_id": _psep_near_dup_hit_id,
                "near_dup_cos": _psep_near_dup_cos,
                "edges_seeded": 0,
                "top_k_probed": _psep_top_k_probed,
                "threshold_near_dup": float(_psep_cfg.near_dup_threshold),
                "threshold_link": float(_psep_cfg.link_threshold),
                "dry_run_mode": True,
                "ann_prefilter_cos": _psep_ann_prefilter_cos,
                "exact_confirm_cos": _psep_exact_confirm_cos,
            }, severity="info", buffered=True)

        if _psep_action == GateAction.INSERT:
            self._maybe_tag_schema_bypass(record)
            self._maybe_spatial_tag(record)

        if self._write_queue is not None and self._async_loop is not None:
            coro = self._write_queue.enqueue(record)
            submit = asyncio.run_coroutine_threadsafe(coro, self._async_loop)
            fut = submit.result()
            done_event = threading.Event()
            result_box: dict = {}

            def _watch(_f: asyncio.Future) -> None:
                if _f.cancelled():
                    result_box["exc"] = asyncio.CancelledError()
                elif _f.exception() is not None:
                    result_box["exc"] = _f.exception()
                else:
                    result_box["val"] = _f.result()
                done_event.set()

            self._async_loop.call_soon_threadsafe(fut.add_done_callback, _watch)
            done_event.wait()
            if "exc" in result_box:
                raise result_box["exc"]
            _merged = result_box.get("val")
            if isinstance(_merged, UUID) and _merged != record.id:
                record.id = _merged
            if _psep_action == GateAction.INSERT and not _psep_cfg.dry_run:
                self.boost_edges(
                    [(record.id, record.id)],
                    delta=float(_psep_cfg.link_initial_weight),
                    edge_type="hebbian",
                )
                if _psep_payload:
                    edge_targets = _psep_payload
                    pairs = [
                        (record.id, target_uuid) for target_uuid, _cos in edge_targets
                    ]
                    self.boost_edges(
                        pairs,
                        delta=float(_psep_cfg.link_initial_weight),
                        edge_type="pattern_separation_seed",
                    )
                    _psep_edges_seeded = len(edge_targets)
            if not (_psep_action == GateAction.SKIP and _psep_cfg.dry_run):
                write_event(self, "pattern_separation_pass", {
                    "action": "insert",
                    "near_dup_hit_id": _psep_near_dup_hit_id,
                    "near_dup_cos": _psep_near_dup_cos,
                    "edges_seeded": _psep_edges_seeded,
                    "top_k_probed": _psep_top_k_probed,
                    "threshold_near_dup": float(_psep_cfg.near_dup_threshold),
                    "threshold_link": float(_psep_cfg.link_threshold),
                    "dry_run_mode": bool(_psep_cfg.dry_run),
                    "ann_prefilter_cos": _psep_ann_prefilter_cos,
                    "exact_confirm_cos": _psep_exact_confirm_cos,
                }, severity="info", buffered=True)
            return

        row = self._to_row(record)
        _record_buffer.setdefault(id(self), []).append(row)
        if should_flush_record_buffer(id(self)):
            flush_record_buffer(self)
        from iai_mcp.retrieve import invalidate_temporal_validity_cache
        invalidate_temporal_validity_cache(self)
        self._fire_graph_sync_hook("insert", record)
        self._feed_recency(record)
        self._feed_working(record)
        self._feed_lexical(record)
        self._emit_store_watermark(record)
        if _psep_action == GateAction.INSERT and not _psep_cfg.dry_run:
            self.boost_edges(
                [(record.id, record.id)],
                delta=float(_psep_cfg.link_initial_weight),
                edge_type="hebbian",
            )
            if _psep_payload:
                edge_targets = _psep_payload
                pairs = [
                    (record.id, target_uuid) for target_uuid, _cos in edge_targets
                ]
                self.boost_edges(
                    pairs,
                    delta=float(_psep_cfg.link_initial_weight),
                    edge_type="pattern_separation_seed",
                )
                _psep_edges_seeded = len(edge_targets)
        if not (_psep_action == GateAction.SKIP and _psep_cfg.dry_run):
            write_event(self, "pattern_separation_pass", {
                "action": "insert",
                "near_dup_hit_id": _psep_near_dup_hit_id,
                "near_dup_cos": _psep_near_dup_cos,
                "edges_seeded": _psep_edges_seeded,
                "top_k_probed": _psep_top_k_probed,
                "threshold_near_dup": float(_psep_cfg.near_dup_threshold),
                "threshold_link": float(_psep_cfg.link_threshold),
                "dry_run_mode": bool(_psep_cfg.dry_run),
                "ann_prefilter_cos": _psep_ann_prefilter_cos,
                "exact_confirm_cos": _psep_exact_confirm_cos,
            }, severity="info", buffered=True)


    async def enable_async_writes(
        self,
        coalesce_ms: int = 100,
        max_batch: int = 128,
        max_queue_size: int = 4096,
    ) -> None:
        if self._write_queue is not None:
            return

        from iai_mcp.write_queue import AsyncWriteQueue

        ready = threading.Event()
        loop_holder: dict = {}

        def _run() -> None:
            import concurrent.futures as _cf

            loop = asyncio.new_event_loop()
            executor = _cf.ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="iai-mcp-async-writes-io",
            )
            loop.set_default_executor(executor)
            loop_holder["loop"] = loop
            asyncio.set_event_loop(loop)
            ready.set()
            try:
                loop.run_forever()
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
                loop.close()

        thread = threading.Thread(
            target=_run, name="iai-mcp-async-writes", daemon=True,
        )
        thread.start()
        ready.wait()
        bg_loop: asyncio.AbstractEventLoop = loop_holder["loop"]

        sync_records_tbl = self.db.open_table(RECORDS_TABLE)

        to_row = self._to_row

        class _RecordTableAdapter:

            def __init__(self, real_tbl, to_row_fn) -> None:
                self._real = real_tbl
                self._to_row = to_row_fn

            async def add(self, records: list) -> None:
                rows = [self._to_row(r) for r in records]
                await asyncio.to_thread(self._real.add, rows)

        adapter = _RecordTableAdapter(sync_records_tbl, to_row)

        fire_hook = self._fire_graph_sync_hook
        feed = self._feed_recency
        feed_exact = self._feed_exact_index
        feed_working = self._feed_working

        def _on_flushed(batch: list) -> None:
            try:
                n_active = sum(
                    1
                    for rec in batch
                    if getattr(rec, "tombstoned_at", None) is None
                    and not int(getattr(rec, "embedding_pending", 0) or 0)
                )
                if n_active:
                    self._adjust_corpus_count("active", n_active)
            except Exception:  # noqa: BLE001
                pass
            for rec in batch:
                fire_hook("insert", rec)
                feed(rec)
                feed_working(rec)
                try:
                    feed_exact(str(rec.id), rec.embedding)
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "exact-index feed failed on flush for %s: %s",
                        getattr(rec, "id", None),
                        type(exc).__name__,
                    )

        queue = AsyncWriteQueue(
            adapter,
            coalesce_ms=coalesce_ms,
            max_batch=max_batch,
            max_queue_size=max_queue_size,
            on_flushed=_on_flushed,
        )
        asyncio.run_coroutine_threadsafe(queue.start(), bg_loop).result()

        self._async_loop = bg_loop
        self._async_thread = thread
        self._async_conn = None
        self._write_queue = queue

        self.enable_provenance_queue()
        self.enable_reinforce_queue()

    async def disable_async_writes(self) -> None:
        if self._write_queue is None:
            self.disable_provenance_queue()
            self.disable_reinforce_queue()
            return
        self.disable_provenance_queue()
        self.disable_reinforce_queue()
        bg_loop = self._async_loop
        queue = self._write_queue
        try:
            asyncio.run_coroutine_threadsafe(queue.stop(), bg_loop).result()
        finally:
            if bg_loop is not None:
                bg_loop.call_soon_threadsafe(bg_loop.stop)
            if self._async_thread is not None:
                self._async_thread.join(timeout=5.0)
            self._write_queue = None
            self._async_loop = None
            self._async_thread = None
            self._async_conn = None


    def enable_provenance_queue(self, *, coalesce_ms: int = 50) -> None:
        if self._provenance_queue is not None:
            return
        from iai_mcp.provenance_queue import ProvenanceWriteQueue

        q = ProvenanceWriteQueue(self, coalesce_ms=coalesce_ms)
        q.start()
        self._provenance_queue = q

    def disable_provenance_queue(self) -> None:
        q = self._provenance_queue
        if q is None:
            return
        try:
            q.flush(timeout=2.0)
        except (OSError, RuntimeError, TimeoutError) as exc:
            logger.debug("provenance queue flush during teardown: %s", exc)
        try:
            q.stop()
        except (OSError, RuntimeError) as exc:
            logger.debug("provenance queue stop during teardown: %s", exc)
        self._provenance_queue = None

    def queue_provenance_batch(
        self,
        pairs: "list[tuple[UUID, dict]]",
        records_cache: "dict | None" = None,
    ) -> None:
        if not pairs:
            return
        q = self._provenance_queue
        if q is not None:
            q.enqueue(pairs)
            return
        self.append_provenance_batch(pairs, records_cache=records_cache)

    def enable_reinforce_queue(self, *, coalesce_ms: int = 50) -> None:
        if self._reinforce_queue is not None:
            return
        from iai_mcp.reinforce_queue import ReinforceWriteQueue
        q = ReinforceWriteQueue(self, coalesce_ms=coalesce_ms)
        q.start()
        self._reinforce_queue = q

    def disable_reinforce_queue(self) -> None:
        q = self._reinforce_queue
        if q is None:
            return
        try:
            q.flush(timeout=2.0)
        except (OSError, RuntimeError, TimeoutError) as exc:
            logger.debug("reinforce queue flush during teardown: %s", exc)
        try:
            q.stop()
        except (OSError, RuntimeError) as exc:
            logger.debug("reinforce queue stop during teardown: %s", exc)
        self._reinforce_queue = None

    def queue_coactivation(
        self, pairs: "list[tuple[UUID, UUID]]", delta: float,
    ) -> None:
        if not pairs:
            return
        q = self._reinforce_queue
        if q is not None and hasattr(q, "enqueue_pairs"):
            q.enqueue_pairs(list(pairs), delta)
            return
        try:
            self.boost_edges(list(pairs), delta=delta, edge_type="hebbian")
        except Exception as exc:  # noqa: BLE001
            logger.debug("queue_coactivation_sync_fallback_failed: %s", exc)

    def queue_profile_modulate(
        self, pairs: "list[tuple[UUID, UUID]]", deltas: "list[float]",
    ) -> None:
        if not pairs:
            return
        if len(deltas) != len(pairs):
            raise ValueError(
                f"deltas length {len(deltas)} != pairs length {len(pairs)}"
            )
        q = self._reinforce_queue
        if q is not None and hasattr(q, "enqueue_pairs"):
            by_delta: dict[float, list] = {}
            for (a, b), d in zip(pairs, deltas):
                by_delta.setdefault(float(d), []).append((a, b))
            for delta, group in by_delta.items():
                q.enqueue_pairs(group, delta, edge_type="profile_modulates")
            return
        for start in range(0, len(pairs), BOOST_EDGES_SMALL_BATCH):
            chunk_pairs = pairs[start:start + BOOST_EDGES_SMALL_BATCH]
            chunk_deltas = deltas[start:start + BOOST_EDGES_SMALL_BATCH]
            try:
                self.boost_edges(chunk_pairs, delta=chunk_deltas, edge_type="profile_modulates")
            except Exception as exc:  # noqa: BLE001
                logger.debug("queue_profile_modulate_sync_fallback_failed: %s", exc)

    def queue_reinforce(self, record_ids: "list[UUID]") -> None:
        if not record_ids:
            return
        q = self._reinforce_queue
        if q is not None:
            q.enqueue(list(record_ids))
            return
        # Synchronous fallback: reinforce each id directly.
        for rid in record_ids:
            try:
                self.reinforce_record(rid, is_retrieval=True)
            except Exception as exc:  # noqa: BLE001
                logger.debug("queue_reinforce_sync_fallback_failed: rid=%s err=%s", rid, exc)

    def update(self, record: MemoryRecord) -> None:
        if len(record.embedding) != self._embed_dim:
            raise ValueError(
                f"embedding must be {self._embed_dim}d, got {len(record.embedding)}"
            )
        tbl = self.db.open_table(RECORDS_TABLE)
        df = tbl.to_pandas()
        if df.empty or str(record.id) not in set(df["id"].tolist()):
            return
        literal_ct = self._encrypt_for_record(record.id, record.literal_surface)
        tbl.update(
            where=f"id = '{_uuid_literal(record.id)}'",
            values={
                "literal_surface": literal_ct,
                "embedding": [float(x) for x in record.embedding],
                "centrality": float(record.centrality),
                "tier": record.tier,
                "pinned": bool(record.pinned),
                "updated_at": datetime.now(timezone.utc),
            },
        )
        self._fire_graph_sync_hook("update", record)
        self._feed_recency(record)
        self._feed_working(record)
        self._feed_lexical(record, restamp=True)

    def delete(self, record_id: UUID) -> None:
        tbl = self.db.open_table(RECORDS_TABLE)
        try:
            tbl.delete(where=f"id = '{_uuid_literal(record_id)}'")
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("store delete normalised to no-op for %s: %s", record_id, exc)
            return

        self._invalidate_corpus_count("active")
        # The deleted id must never linger in the resident exact-cosine matrix:
        # invalidate so the next exact_top_k rebuilds from the post-delete SQL state.
        self.invalidate_exact_index()

        class _DeleteShim:
            def __init__(self, rid):
                self.id = rid
        self._fire_graph_sync_hook("delete", _DeleteShim(record_id))

    def get(self, record_id: UUID) -> MemoryRecord | None:
        tbl = self.db.open_table(RECORDS_TABLE)
        df = (
            tbl.search()
            .where(f"id = '{_uuid_literal(record_id)}'")
            .limit(1)
            .to_pandas()
        )
        if df.empty:
            return None
        return self._from_row(df.iloc[0].to_dict())

    def all_records(self) -> list[MemoryRecord]:
        tbl = self.db.open_table(RECORDS_TABLE)
        df = tbl.to_pandas()
        return [self._from_row(r.to_dict()) for _, r in df.iterrows()]

    def active_records_count(self) -> int:
        memo: dict[str, int] | None = getattr(self._count_memo_local, "memo", None)
        if memo is not None and "active" in memo:
            return memo["active"]
        try:
            cached = self._corpus_count_cache.get("active")
        except Exception:  # noqa: BLE001
            cached = None
        if cached is not None:
            if memo is not None:
                memo["active"] = cached
            return cached
        try:
            gen = self._corpus_count_cache.generation()
        except Exception:  # noqa: BLE001
            gen = None
        with self.db.ro_conn() as _ro:
            row = _ro.execute(
                "SELECT COUNT(*) FROM records"
                " WHERE tombstoned_at IS NULL"
                " AND COALESCE(embedding_pending, 0) = 0"
            ).fetchone()
        value = int(row[0]) if row else 0
        try:
            if gen is not None:
                self._corpus_count_cache.put_if_gen("active", value, gen)
        except Exception:  # noqa: BLE001
            pass
        if memo is not None:
            memo["active"] = value
        return value

    def pending_records_count(self) -> int:
        memo: dict[str, int] | None = getattr(self._count_memo_local, "memo", None)
        if memo is not None and "pending" in memo:
            return memo["pending"]
        try:
            cached = self._corpus_count_cache.get("pending")
        except Exception:  # noqa: BLE001
            cached = None
        if cached is not None:
            if memo is not None:
                memo["pending"] = cached
            return cached
        try:
            gen = self._corpus_count_cache.generation()
        except Exception:  # noqa: BLE001
            gen = None
        with self.db._conn_lock:
            row = self.db._conn.execute(
                "SELECT COUNT(*) FROM records WHERE embedding_pending = 1"
            ).fetchone()
        value = int(row[0]) if row else 0
        try:
            if gen is not None:
                self._corpus_count_cache.put_if_gen("pending", value, gen)
        except Exception:  # noqa: BLE001
            pass
        if memo is not None:
            memo["pending"] = value
        return value

    def edges_count(self) -> int:
        memo: dict[str, int] | None = getattr(self._count_memo_local, "memo", None)
        if memo is not None and "edges" in memo:
            return memo["edges"]
        try:
            cached = self._corpus_count_cache.get("edges")
        except Exception:  # noqa: BLE001
            cached = None
        if cached is not None:
            if memo is not None:
                memo["edges"] = cached
            return cached
        try:
            gen = self._corpus_count_cache.generation()
        except Exception:  # noqa: BLE001
            gen = None
        value = int(self.db.open_table("edges").count_rows())
        try:
            if gen is not None:
                self._corpus_count_cache.put_if_gen("edges", value, gen)
        except Exception:  # noqa: BLE001
            pass
        if memo is not None:
            memo["edges"] = value
        return value

    def find_record_by_tag(self, tag: str) -> UUID | None:
        if not getattr(self, "_record_tags_backfill_ok", True):
            found = self._find_record_by_tag_like_scan(tag)
            if found is not None:
                return found
            return self._find_buffered_record_by_tag(tag)

        with self.db._conn_lock:
            candidates = self.db._conn.execute(
                "SELECT record_id FROM record_tags WHERE tag = ? ORDER BY rowid",
                (tag,),
            ).fetchall()
            for cand in candidates:
                raw_id = cand["record_id"]
                if raw_id is None:
                    continue
                exists = self.db._conn.execute(
                    "SELECT 1 FROM records WHERE id = ? LIMIT 1",
                    (str(raw_id),),
                ).fetchone()
                if exists is None:
                    continue
                try:
                    return UUID(str(raw_id))
                except (ValueError, AttributeError):
                    continue
        return self._find_buffered_record_by_tag(tag)

    def _find_buffered_record_by_tag(self, tag: str) -> UUID | None:
        from iai_mcp.store._buffers import _record_buffer

        for row in list(_record_buffer.get(id(self), [])):
            try:
                if tag in json.loads(row.get("tags_json") or "[]"):
                    return UUID(str(row.get("id")))
            except (TypeError, ValueError):
                continue
        return None

    def add_tags(self, record_id: UUID, tags: "list[str]") -> bool:
        new_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        if not new_tags:
            return False
        rec = self.get(record_id)
        if rec is None:
            return False
        current = list(rec.tags or [])
        missing = [t for t in new_tags if t not in current]
        if not missing:
            return False
        tags_json = json.dumps(current + missing)
        self.db.open_table(RECORDS_TABLE).update(
            where=f"id = '{_uuid_literal(record_id)}'",
            values={"tags_json": tags_json},
        )
        from iai_mcp.hippo._table import _upsert_record_tags
        with self.db._conn_lock:
            _upsert_record_tags(self.db._conn, str(record_id), tags_json)
        return True

    def set_aaak_index(self, record_id: UUID, aaak_index: str) -> bool:
        with self.db._conn_lock:
            row = self.db._conn.execute(
                f"SELECT aaak_index FROM {RECORDS_TABLE}"
                " WHERE id = ? AND tombstoned_at IS NULL",
                (_uuid_literal(record_id),),
            ).fetchone()
        if row is None or str(row["aaak_index"] or "") == str(aaak_index):
            return False
        self.db.open_table(RECORDS_TABLE).update(
            where=f"id = '{_uuid_literal(record_id)}'",
            values={"aaak_index": str(aaak_index)},
        )
        return True

    def remove_tags(self, record_id: UUID, tags: "list[str]") -> bool:
        drop = {str(t).strip() for t in (tags or []) if str(t).strip()}
        if not drop:
            return False
        rec = self.get(record_id)
        if rec is None:
            return False
        current = list(rec.tags or [])
        kept = [t for t in current if t not in drop]
        if len(kept) == len(current):
            return False
        self.db.open_table(RECORDS_TABLE).update(
            where=f"id = '{_uuid_literal(record_id)}'",
            values={"tags_json": json.dumps(kept)},
        )
        with self.db._conn_lock:
            try:
                self.db._conn.executemany(
                    "DELETE FROM record_tags WHERE record_id = ? AND tag = ?",
                    [(str(record_id), t) for t in sorted(drop)],
                )
            except Exception:  # noqa: BLE001
                logger.debug(
                    "record_tags delete failed for %s", record_id, exc_info=True,
                )
        return True

    def _find_record_by_tag_like_scan(self, tag: str) -> UUID | None:
        tag_json_literal = json.dumps(tag)
        sql = (
            "SELECT id, tags_json FROM records"
            " WHERE tags_json LIKE :pat"
        )
        params = {"pat": f"%{tag_json_literal}%"}
        with self.db._conn_lock:
            rows = self.db._conn.execute(sql, params).fetchall()
        if rows is None:
            raise HippoIntegrityError(
                "find_record_by_tag: fetchall() returned None — connection may be"
                " in an error state"
            )
        for row in rows:
            tags_raw = row["tags_json"] if row["tags_json"] else "[]"
            try:
                tags = json.loads(tags_raw)
            except (ValueError, TypeError):
                continue
            if tag in tags:
                raw_id = row["id"]
                if raw_id is None:
                    continue
                try:
                    return UUID(str(raw_id))
                except (ValueError, AttributeError):
                    continue
        return None

    def centrality_for_ids(self, ids: list[UUID]) -> dict[UUID, float]:
        if not ids:
            return {}
        target = frozenset(str(i) for i in ids)
        out: dict[UUID, float] = {}
        for row in self.iter_record_columns(["id", "centrality"]):
            raw_id = row.get("id")
            if raw_id is None:
                continue
            id_str = str(raw_id)
            if id_str not in target:
                continue
            try:
                centrality = float(row.get("centrality") or 0.0)
            except (TypeError, ValueError):
                centrality = 0.0
            try:
                out[UUID(id_str)] = centrality
            except (ValueError, AttributeError):
                continue
        return out

    _RECENT_USER_TURNS_COLUMNS = [
        "id",
        "tier",
        "literal_surface",
        "tags_json",
        "provenance_json",
        "created_at",
        "embedding_pending",
        "salience_level",
    ]

    _RECENT_USER_TURNS_MAX_WIDEN_DOUBLINGS = 6

    def _recent_user_turns_candidate_rows(self, k: int) -> list:
        cols = ", ".join([*self._RECENT_USER_TURNS_COLUMNS, "tombstoned_at"])
        sql = f"SELECT {cols} FROM records ORDER BY created_at DESC LIMIT ?"
        window = int(k)
        for _ in range(self._RECENT_USER_TURNS_MAX_WIDEN_DOUBLINGS + 1):
            with self.db._conn_lock:
                rows = self.db._conn.execute(sql, (window,)).fetchall()
            live = [row for row in rows if row["tombstoned_at"] is None]
            if len(live) >= k or len(rows) < window:
                break
            window *= 2
        return [self._from_row(dict(row)) for row in live[: int(k)]]

    def recent_user_turns(
        self,
        n: int = 10,
        session_id: str | None = None,
        pending_live_events: "list | None" = None,
    ) -> "list":
        from iai_mcp.capture import _idem_tag as _cap_idem_tag

        n_effective = max(1, int(n)) if n and n > 0 else 1
        k = max(4 * n_effective, 40)
        cands: list = []
        doublings = 0
        while True:
            fetched = self._recent_user_turns_candidate_rows(k)
            cands = [
                r for r in fetched
                if r.tier == "episodic"
                and (
                    "role:user" in (r.tags or [])
                    or r.embedding_pending
                )
            ]
            if session_id:
                cands = [
                    r for r in cands
                    if (r.provenance or [{}])[0].get("session_id") == session_id
                ]
            enough_matches = len(cands) >= n_effective
            window_exhausted = len(fetched) < k
            if enough_matches or window_exhausted:
                break
            if doublings >= self._RECENT_USER_TURNS_MAX_WIDEN_DOUBLINGS:
                break
            k *= 2
            doublings += 1

        if pending_live_events is not None:
            seen_pending_idem: set[str] = set()

            pending_wrappers = []
            for ev in pending_live_events:
                if ev.get("role") != "user":
                    continue
                ev_session = ev.get("session_id", "-")
                if session_id and ev_session != session_id:
                    continue
                src_uuid = ev.get("source_uuid")
                ts_iso = ev["ts_iso"]
                text = ev.get("text", "")
                idem = _cap_idem_tag(ev_session, "user", ts_iso, text, source_uuid=src_uuid)
                if self.find_record_by_tag(idem) is not None:
                    continue
                if idem in seen_pending_idem:
                    continue
                seen_pending_idem.add(idem)
                pending_wrappers.append(_PendingTurn(
                    text=text,
                    session_id=ev_session,
                    ts=ev["ts"],
                    idem_tag=idem,
                    source_uuid=src_uuid,
                ))

            cands = list(cands) + pending_wrappers  # type: ignore[arg-type]

        cands.sort(key=lambda r: r.created_at or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        return cands[:n]

    def iter_records(
        self,
        *,
        columns: list[str] | None = None,
        batch_size: int = 1024,
        where: str | None = None,
    ):
        tbl = self.db.open_table(RECORDS_TABLE)
        query = tbl.search()
        if where is not None:
            query = query.where(where)
        if columns is not None:
            query = query.select(columns)
        reader = query.to_batches(batch_size=batch_size)
        for batch in reader:
            for row_dict in batch.to_pylist():
                yield self._from_row(row_dict)

    def iter_record_columns(
        self,
        columns: list[str],
        *,
        batch_size: int = 1024,
        where: str | None = None,
    ):
        if not columns:
            raise ValueError("iter_record_columns requires a non-empty columns list")
        db_path = getattr(self.db, "_db_path", None)
        if not db_path:
            tbl = self.db.open_table(RECORDS_TABLE)
            query = tbl.search()
            if where is not None:
                query = query.where(where)
            query = query.select(columns)
            for batch in query.to_batches(batch_size=batch_size):
                yield from batch.to_pylist()
            return

        from iai_mcp import errors as _errors
        from iai_mcp.hippo._ro_pool import _is_snapshot_fence

        want = list(columns)
        select_cols = want if "id" in want else ["id", *want]
        col_sql = ", ".join(select_cols)
        where_sql = f"({where}) AND " if where else ""
        page_sql = (
            f"SELECT {col_sql} FROM {RECORDS_TABLE} WHERE {where_sql}id > ?"
            f" ORDER BY id LIMIT {int(batch_size)}"
        )

        strip_id = "id" not in want
        conn = self._open_keyset_snapshot(db_path)
        last_id = ""
        _MAX_CONSECUTIVE_FENCE = 8
        consecutive_fence = 0
        try:
            while True:
                try:
                    rows = conn.execute(page_sql, (last_id,)).fetchall()
                except _errors.OperationalError as exc:
                    if not _is_snapshot_fence(exc):
                        raise
                    consecutive_fence += 1
                    if consecutive_fence > _MAX_CONSECUTIVE_FENCE:
                        raise
                    try:
                        conn.close()
                    except Exception:  # noqa: BLE001
                        pass
                    time.sleep(0.005 * consecutive_fence)
                    conn = self._open_keyset_snapshot(db_path)
                    continue
                consecutive_fence = 0
                if not rows:
                    break
                for row in rows:
                    d = dict(row)
                    last_id = d["id"]
                    if strip_id:
                        d.pop("id", None)
                    yield self._decode_raw_row(d)
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def _open_keyset_snapshot(self, db_path: str):
        import contextlib as _cl

        from iai_mcp import _sqlite_stdlib
        from iai_mcp.hippo._raw_open import open_store_conn

        conn = open_store_conn(db_path, read_only=True)
        if conn is None:
            conn = _sqlite_stdlib.connect(
                f"file:{db_path}?mode=ro",
                uri=True, check_same_thread=False, isolation_level=None,
            )
            conn.row_factory = _sqlite_stdlib.Row
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA busy_timeout=2000")
            return conn
        with _cl.suppress(Exception):
            conn.execute("PRAGMA busy_timeout=2000")
        with _cl.suppress(Exception):
            conn.execute("PRAGMA query_only=ON")
        return conn

    _EXACT_INDEX_BUILD_BACKOFF_SEC = 30.0
    _CUE_NONFINITE_EMIT_WINDOW_SEC = 60.0

    def _maybe_emit_cue_nonfinite(self, count: int, total: int) -> None:
        now = time.monotonic()
        if total > count and (now - self._last_cue_nonfinite_emit_at) < self._CUE_NONFINITE_EMIT_WINDOW_SEC:
            return
        self._last_cue_nonfinite_emit_at = now
        from iai_mcp.events import TELEMETRY_EMBED_NONFINITE, emit_best_effort
        emit_best_effort(
            self,
            TELEMETRY_EMBED_NONFINITE,
            {
                "source": "cue",
                "action": "coerced",
                "context": "cue",
                "count": count,
                "total": total,
            },
            severity="warning",
        )

    def _build_exact_index_sync(self) -> None:
        with self._exact_index_build_lock:
            try:
                if self._exact_index.is_warm:
                    return
                _cooldown_until = getattr(self, "_exact_index_build_cooldown_until", 0.0)
                if time.monotonic() < _cooldown_until:
                    return
                _expected_gen = self._exact_index.generation
                _sql = (
                    "SELECT id, embedding FROM records"
                    " WHERE tombstoned_at IS NULL"
                    " AND COALESCE(embedding_pending, 0) = 0"
                )
                rows = None
                _snap = None
                try:
                    from iai_mcp.hippo._raw_open import open_store_conn

                    _db_path = getattr(self.db, "_db_path", None)
                    if _db_path is not None:
                        _snap = open_store_conn(_db_path, read_only=True)
                except Exception:  # noqa: BLE001
                    _snap = None
                if _snap is not None:
                    try:
                        rows = _snap.execute(_sql).fetchall()
                    finally:
                        try:
                            _snap.close()
                        except Exception:  # noqa: BLE001
                            pass
                if rows is None:
                    with self.db.ro_conn() as conn:
                        rows = conn.execute(_sql).fetchall()
                build_rows = [(row["id"], row["embedding"]) for row in rows]
                _before_row = self._exact_index.coerced_row_total
                try:
                    self._exact_index.build(build_rows, expected_generation=_expected_gen)
                except Exception:
                    self._exact_index_build_cooldown_until = (
                        time.monotonic() + self._EXACT_INDEX_BUILD_BACKOFF_SEC
                    )
                    logger.warning(
                        "exact-cosine matrix build failed; backing off for %.0fs",
                        self._EXACT_INDEX_BUILD_BACKOFF_SEC,
                        exc_info=True,
                    )
                else:
                    _after_row = self._exact_index.coerced_row_total
                    if _after_row > _before_row:
                        try:
                            from iai_mcp.events import (
                                TELEMETRY_EMBED_NONFINITE,
                                write_event,
                            )
                            write_event(
                                self,
                                TELEMETRY_EMBED_NONFINITE,
                                {
                                    "source": "row",
                                    "action": "coerced",
                                    "context": "build",
                                    "count": _after_row - _before_row,
                                    "total": _after_row,
                                },
                                severity="warning",
                            )
                        except Exception:  # noqa: BLE001
                            pass
            except Exception:  # noqa: BLE001
                logger.debug("exact-cosine matrix build failed", exc_info=True)

    def _schedule_exact_index_build(self) -> None:
        try:
            threading.Thread(
                target=self._build_exact_index_sync,
                name="exact-index-build",
                daemon=True,
            ).start()
        except Exception:  # noqa: BLE001
            logger.debug("exact-index build scheduling failed", exc_info=True)

    def lexical_search(
        self, query: str, k: int = 10,
    ) -> "list[tuple[MemoryRecord, float]]":
        from iai_mcp.store._lexical_index import LexicalIndex

        idx = getattr(self, "_lexical_idx", None)
        if idx is None:
            idx = LexicalIndex()
            self._lexical_idx = idx
        try:
            gen = self._corpus_count_cache.generation()
        except Exception:  # noqa: BLE001
            gen = None
        if idx.generation is None or idx.generation != gen:
            with idx.build_lock:
                if idx.generation is None or idx.generation != gen:
                    ids: list[UUID] = []
                    for row in self.iter_record_columns(
                        ["id"],
                        batch_size=2048,
                        where="tombstoned_at IS NULL",
                    ):
                        try:
                            ids.append(UUID(str(row["id"])))
                        except (TypeError, ValueError):
                            continue
                    rows: list[tuple[str, str]] = []
                    for i in range(0, len(ids), 400):
                        batch = self.get_batch(ids[i : i + 400])
                        rows.extend(
                            (str(rid), rec.literal_surface or "")
                            for rid, rec in batch.items()
                        )
                    idx.build(rows, gen)
        pairs = idx.query(query, k=k)
        if not pairs:
            return []
        recs = self.get_batch(
            [u for u in (self._maybe_uuid(rid) for rid, _s in pairs) if u],
            live_only=True,
        )
        out: "list[tuple[MemoryRecord, float]]" = []
        for rid, score in pairs:
            rec = recs.get(self._maybe_uuid(rid))
            if rec is not None:
                out.append((rec, score))
        return out

    def lexical_query_warm(
        self, query: str, k: int = 10, *, min_idf: "float | None" = None,
    ) -> "list[tuple[str, float]]":
        idx = getattr(self, "_lexical_idx", None)
        if idx is None or idx.generation is None:
            return []
        try:
            gen = self._corpus_count_cache.generation()
        except Exception:  # noqa: BLE001
            gen = None
        if idx.generation != gen:
            return []
        if min_idf is not None and idx.max_idf(query) < min_idf:
            return []
        return idx.query(query, k=k)

    @staticmethod
    def _maybe_uuid(value: str) -> "UUID | None":
        try:
            return UUID(str(value))
        except (TypeError, ValueError):
            return None

    def exact_top_k(
        self, vec: list[float], k: int = 10, *, build_if_cold: bool = True,
    ) -> list[tuple[UUID, float]]:
        """A broken exact-similarity authority must never make recall worse than baseline."""
        try:
            if not self._exact_index.is_warm:
                _cooldown_until = getattr(self, "_exact_index_build_cooldown_until", 0.0)
                if time.monotonic() < _cooldown_until:
                    return []
                if build_if_cold:
                    self._build_exact_index_sync()
                else:
                    self._schedule_exact_index_build()
                    return []
            _before_cue = self._exact_index.coerced_cue_total
            result = self._exact_index.top_k(vec, k)
            _after_cue = self._exact_index.coerced_cue_total
            if _after_cue > _before_cue:
                try:
                    self._maybe_emit_cue_nonfinite(_after_cue - _before_cue, _after_cue)
                except Exception:  # noqa: BLE001
                    pass
            if result is None:
                return []
            return [(UUID(rid), score) for rid, score in result]
        except Exception:  # noqa: BLE001
            logger.debug("exact_top_k failed; returning empty result", exc_info=True)
            return []

    def _feed_exact_index(self, record_id: str, vec) -> None:
        try:
            _before_row = self._exact_index.coerced_row_total
            self._exact_index.upsert(record_id, vec)
            _after_row = self._exact_index.coerced_row_total
            if _after_row > _before_row:
                try:
                    from iai_mcp.events import TELEMETRY_EMBED_NONFINITE, emit_best_effort
                    emit_best_effort(
                        self,
                        TELEMETRY_EMBED_NONFINITE,
                        {
                            "source": "row",
                            "action": "coerced",
                            "context": "upsert",
                            "count": _after_row - _before_row,
                            "total": _after_row,
                        },
                        severity="warning",
                    )
                except Exception:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "exact-index upsert failed for %s: %s",
                record_id,
                type(exc).__name__,
            )

    def invalidate_exact_index(self) -> None:
        try:
            self._exact_index.invalidate()
        except Exception:  # noqa: BLE001
            pass
        self._exact_index_build_cooldown_until = 0.0

    def query_similar(
        self,
        vec: list[float],
        k: int = 10,
        tier: str | None = None,
        *,
        n: int | None = None,
        over_fetch_factor: int = 3,
        decode: str = "full",
        substage_timings: "dict | None" = None,
    ) -> "list[tuple[MemoryRecord | RankCandidateView, float]]":
        _lazy_decode = (
            decode == "rank"
            and os.environ.get("IAI_MCP_LAZY_DECODE_OFF") != "1"
        )
        _decode_row = self._from_row_rank_view if _lazy_decode else self._from_row
        _return_records_only = n is not None
        if n is not None:
            k = n
        if tier is not None and tier not in TIER_ENUM:
            raise ValueError(
                f"invalid tier {tier!r}; must be one of {sorted(TIER_ENUM)}"
            )

        tbl = self.db.open_table(RECORDS_TABLE)
        if self.active_records_count() == 0:
            return []
        q = tbl.search(list(vec)).distance_type("cosine")
        where_clause = "tombstoned_at IS NULL AND COALESCE(embedding_pending, 0) = 0"
        if tier is not None:
            where_clause = f"tier = '{tier}' AND " + where_clause
        q = q.where(where_clause)
        k_effective = max(1, int(k) * max(1, int(over_fetch_factor)))
        q = q.limit(k_effective)
        if _lazy_decode:
            q = q.select_rank_view()

        out: list[tuple[MemoryRecord, float]] | None = None
        _slow_t0 = time.perf_counter()
        _fetch_ms: float | None = None
        _decode_ms: float | None = None
        _rows_fetched = 0
        if os.environ.get("IAI_MCP_ANN_FAST_DECODE_OFF") != "1":
            try:
                row_dicts = (
                    q.to_row_dicts(substage_timings=substage_timings)
                    if substage_timings is not None
                    else q.to_row_dicts()
                )
                _fetch_ms = (time.perf_counter() - _slow_t0) * 1000.0
                _rows_fetched = len(row_dicts)
                if substage_timings is not None:
                    substage_timings["rows_fetched"] = float(_rows_fetched)
                _decode_t0 = time.perf_counter()
                fast_out: list[tuple[MemoryRecord, float]] = []
                for row in row_dicts:
                    if row.get("tombstoned_at") is not None:
                        continue
                    if row.get("embedding_pending") not in (None, 0, False):
                        continue
                    record = _decode_row(row)
                    distance = float(row.get("_distance", 1.0)) if "_distance" in row else 1.0
                    score = 1.0 - distance
                    fast_out.append((record, score))
                    if len(fast_out) >= k:
                        break
                _decode_ms = (time.perf_counter() - _decode_t0) * 1000.0
                if substage_timings is not None:
                    substage_timings["escalation_decode_ms"] = (
                        substage_timings.get("escalation_decode_ms", 0.0) + _decode_ms
                    )
                out = fast_out
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "query_similar fast decode branch failed, falling back to "
                    "the DataFrame materialization path: %s", exc,
                )
                out = None

        if out is None:
            results = q.to_pandas()
            out = []
            for _, row in results.iterrows():
                record = _decode_row(row.to_dict())
                distance = float(row.get("_distance", 1.0)) if "_distance" in row else 1.0
                score = 1.0 - distance
                out.append((record, score))

        _total_ms = (time.perf_counter() - _slow_t0) * 1000.0
        if _total_ms >= _slow_ann_log_threshold_ms():
            logger.warning(
                "slow ann seed query: total=%.0fms fetch=%s decode=%s "
                "rows=%d k_effective=%d",
                _total_ms,
                f"{_fetch_ms:.0f}ms" if _fetch_ms is not None else "n/a",
                f"{_decode_ms:.0f}ms" if _decode_ms is not None else "n/a",
                _rows_fetched,
                k_effective,
            )

        out = out[:k]
        if substage_timings is not None:
            substage_timings["rows_served"] = float(len(out))
        if _return_records_only:
            return [r for r, _s in out]
        return out

    def query_similar_temporal(
        self,
        vec: list[float] | None = None,
        *,
        as_of: str | None = None,
        k: int = 10,
        tier: str | None = None,
        over_fetch_factor: int = 3,
    ) -> list[tuple[MemoryRecord, float]]:
        if tier is not None and tier not in TIER_ENUM:
            raise ValueError(
                f"invalid tier {tier!r}; must be one of {sorted(TIER_ENUM)}"
            )

        if vec is not None and as_of is None:
            return self.query_similar(list(vec), k=k, tier=tier)

        if vec is None and as_of is None:
            return []

        if vec is None and as_of is not None:
            sql_where = [
                "(tombstoned_at IS NULL OR datetime(tombstoned_at) > datetime(?))",
                "COALESCE(embedding_pending, 0) = 0",
                "datetime(created_at) <= datetime(?)",
            ]
            params: list = [as_of, as_of]
            if tier is not None:
                sql_where.append("tier = ?")
                params.append(tier)
            sql = (
                "SELECT"
                " id, tier, literal_surface, aaak_index,"
                " community_id, centrality, detail_level, pinned,"
                " stability, difficulty, last_reviewed, never_decay, never_merge,"
                " provenance_json, created_at, updated_at, tags_json, language,"
                " s5_trust_score, profile_modulation_gain_json, schema_version,"
                " hv_tier, structure_hv_payload,"
                " COALESCE(embedding_pending, 0) AS embedding_pending"
                " FROM records"
                f" WHERE {' AND '.join(sql_where)}"
                " ORDER BY datetime(created_at) DESC"
                " LIMIT ?"
            )
            params.append(int(k))
            with self.db._conn_lock:
                cursor = self.db._conn.execute(sql, params)
                rows = cursor.fetchall()
            out: list[tuple[MemoryRecord, float]] = []
            for row in rows:
                record = self._from_row(dict(row))
                out.append((record, 0.0))
            return out

        tbl = self.db.open_table(RECORDS_TABLE)
        if tbl.count_rows() == 0:
            return []
        k_effective = max(1, int(k) * max(1, int(over_fetch_factor)))
        q = tbl.search(list(vec)).distance_type("cosine")
        as_of = _normalize_ts_for_compare(as_of)
        where_clause = (
            f"datetime(created_at) <= datetime('{as_of}')"
            f" AND (tombstoned_at IS NULL OR datetime(tombstoned_at) > datetime('{as_of}'))"
            " AND COALESCE(embedding_pending, 0) = 0"
        )
        if tier is not None:
            where_clause = f"tier = '{tier}' AND " + where_clause
        q = q.where(where_clause)
        results = q.limit(k_effective).to_pandas()
        out_hybrid: list[tuple[MemoryRecord, float]] = []
        for _, row in results.iterrows():
            record = self._from_row(row.to_dict())
            distance = float(row.get("_distance", 1.0)) if "_distance" in row else 1.0
            score = 1.0 - distance
            out_hybrid.append((record, score))
        return out_hybrid[:k]

    def pattern_separation_gate(
        self,
        record: MemoryRecord,
    ) -> tuple["GateAction", "GatePayload"]:
        action, payload, _hits = self._pattern_separation_gate_with_hits(record)
        return (action, payload)

    def _exact_scan_full_corpus(
        self, record: MemoryRecord,
    ) -> list[tuple[UUID, float]]:
        """Write-path only: ``build_if_cold=True`` must never reach recall."""
        corpus_size = len(self._exact_index)
        k = max(corpus_size, 10)
        return self.exact_top_k(list(record.embedding), k=k, build_if_cold=True)

    def _exact_confirm_near_dup(
        self,
        record: MemoryRecord,
        candidate_id: UUID,
        threshold: float,
    ) -> bool:
        for exact_id, exact_cos in self._exact_scan_full_corpus(record):
            if exact_id == candidate_id:
                return exact_cos >= threshold
        return False

    def _exact_near_dup_target(
        self,
        record: MemoryRecord,
        threshold: float,
    ) -> tuple[UUID, float] | None:
        if getattr(record, "never_merge", False) or getattr(record, "directive", False):
            return None
        for exact_id, exact_cos in self._exact_scan_full_corpus(record):
            if exact_cos < threshold:
                break
            neighbour = self.get(exact_id)
            if neighbour is None:
                continue
            if getattr(neighbour, "never_merge", False):
                continue
            return (exact_id, float(exact_cos))
        return None

    def _pattern_separation_gate_with_hits(
        self,
        record: MemoryRecord,
    ) -> tuple["GateAction", "GatePayload", list[tuple[MemoryRecord, float]]]:
        from iai_mcp.daemon_config import _load_patsep_config
        cfg = _load_patsep_config()

        record._psep_ann_prefilter_cos = None
        record._psep_exact_confirm_cos = None

        hits = self.query_similar(list(record.embedding), k=cfg.top_k)
        hits = [
            (rec, cos) for rec, cos in hits if rec.tier == record.tier
        ]

        _ortho_enabled = os.environ.get(
            "IAI_MCP_ORTHO_ENABLED", "",
        ).lower() in {"1", "true"}
        if _ortho_enabled and hits:
            try:
                from iai_mcp.pattern_separation import orthogonalize_for_routing
                import numpy as _np
                neighbor_vecs = [r.embedding for r, _ in hits]
                routing_vec, _ortho_result = orthogonalize_for_routing(
                    list(record.embedding), neighbor_vecs, strength=0.3,
                )
                _rv = _np.asarray(routing_vec, dtype=_np.float32)
                _rv_norm = float(_np.linalg.norm(_rv))
                if _rv_norm > 1e-8:
                    _rv = _rv / _rv_norm
                    _new_hits: list[tuple[MemoryRecord, float]] = []
                    for _rec, _ in hits:
                        _ev = _np.asarray(
                            _rec.embedding, dtype=_np.float32,
                        )
                        _en = float(_np.linalg.norm(_ev))
                        if _en > 1e-8:
                            _ev = _ev / _en
                            _new_hits.append(
                                (_rec, float(_np.dot(_rv, _ev))),
                            )
                        else:
                            _new_hits.append((_rec, 0.0))
                    hits = _new_hits
            except Exception as _exc:  # noqa: BLE001
                logger.debug(
                    "pattern_separation orthogonalize skipped: %s",
                    str(_exc)[:120],
                )

        _record_tags = list(getattr(record, "tags", None) or [])
        _is_conv = (
            record.tier == "episodic"
            and ("role:user" in _record_tags or "role:assistant" in _record_tags)
        )
        if _is_conv:
            _idem_tag_val: str | None = next(
                (t for t in _record_tags if t.startswith("idem:")), None
            )
            if _idem_tag_val is not None:
                _existing_id = self.find_record_by_tag(_idem_tag_val)
                if _existing_id is not None:
                    return (GateAction.SKIP, _existing_id, hits)
        else:
            if hits:
                top_record, top_cos = hits[0]
                if top_cos >= cfg.near_dup_threshold:
                    target = self._exact_near_dup_target(
                        record, cfg.near_dup_threshold,
                    )
                    record._psep_ann_prefilter_cos = float(top_cos)
                    record._psep_exact_confirm_cos = (
                        target[1] if target is not None else None
                    )
                    if target is not None:
                        return (GateAction.SKIP, target[0], hits)

        edges: list[tuple[UUID, float]] = []
        for rec, cos in hits:
            if cfg.link_threshold <= cos < cfg.near_dup_threshold:
                edges.append((rec.id, float(cos)))
        return (GateAction.INSERT, edges, hits)

    def update_record(self, record: MemoryRecord) -> None:
        tbl = self.db.open_table(RECORDS_TABLE)
        predicate = f"id = '{_uuid_literal(record.id)}'"
        tbl.update(
            where=predicate,
            values={
                "stability": float(record.stability),
                "difficulty": float(record.difficulty),
                "last_reviewed": record.last_reviewed,
                "updated_at": datetime.now(timezone.utc),
            },
        )


    def append_provenance(self, record_id: UUID, entry: dict) -> None:
        tbl = self.db.open_table(RECORDS_TABLE)
        predicate = f"id = '{_uuid_literal(record_id)}'"
        df = tbl.search().where(predicate).limit(1).to_pandas()
        if df.empty:
            return
        raw = df.iloc[0].get("provenance_json") or "[]"
        if is_encrypted(raw):
            raw = self._decrypt_for_record(record_id, raw)
        try:
            existing = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            existing = []
        existing.append(entry)
        new_json_plain = json.dumps(existing)
        new_json_ct = self._encrypt_for_record(record_id, new_json_plain)
        tbl.update(
            where=f"id = '{_uuid_literal(record_id)}'",
            values={
                "provenance_json": new_json_ct,
                "updated_at": datetime.now(timezone.utc),
            },
        )

    def append_provenance_batch(
        self, pairs: "list[tuple[UUID, dict]]",
        records_cache: "dict | None" = None,
    ) -> None:
        if not pairs:
            return
        tbl = self.db.open_table(RECORDS_TABLE)

        from collections import defaultdict
        grouped: dict[str, list[dict]] = defaultdict(list)
        for rid, entry in pairs:
            grouped[str(rid)].append(entry)

        now = datetime.now(timezone.utc)
        update_ids: list[str] = []
        update_prov: list[str] = []

        if records_cache is not None:
            for rid_str, entries in grouped.items():
                try:
                    canonical = _uuid_literal(rid_str)
                except ValueError:
                    continue
                try:
                    rec = records_cache.get(UUID(rid_str))
                except (TypeError, ValueError):
                    rec = None
                if rec is None:
                    rec = records_cache.get(rid_str)
                if rec is None:
                    continue
                existing = list(rec.provenance or [])
                existing.extend(entries)
                new_plain = json.dumps(existing)
                new_ct = self._encrypt_for_record(UUID(rid_str), new_plain)
                update_ids.append(canonical)
                update_prov.append(new_ct)
        else:
            target_ids = list(grouped.keys())
            ph = ", ".join("?" for _ in target_ids)
            sql = (  # nosemgrep: sql-injection
                f"SELECT id, provenance_json FROM records WHERE id IN ({ph})"  # noqa: S608
            )
            with self.db._conn_lock:
                rows = self.db._conn.execute(sql, target_ids).fetchall()
            prov_by_id: dict[str, str] = {}
            for raw in rows:
                rid_key = str(raw[0] if hasattr(raw, "__getitem__") else raw["id"])
                prov_by_id[rid_key] = (
                    raw[1] if hasattr(raw, "__getitem__") else raw["provenance_json"]
                )
            for rid_str, entries in grouped.items():
                if rid_str not in prov_by_id:
                    continue
                try:
                    canonical = _uuid_literal(rid_str)
                except ValueError:
                    continue
                raw_prov = prov_by_id[rid_str] or "[]"
                if is_encrypted(raw_prov):
                    try:
                        raw_prov = self._decrypt_for_record(UUID(rid_str), raw_prov)
                    except (ValueError, OSError, TypeError) as exc:
                        logger.warning("provenance decrypt failed for %s: %s", rid_str, exc)
                        raw_prov = "[]"
                try:
                    existing = json.loads(raw_prov)
                except (TypeError, ValueError):
                    existing = []
                existing.extend(entries)
                new_plain = json.dumps(existing)
                new_ct = self._encrypt_for_record(UUID(rid_str), new_plain)
                update_ids.append(canonical)
                update_prov.append(new_ct)

        if not update_ids:
            return

        from iai_mcp.hippo import _schema
        update_tbl = _schema.table({
            "id": update_ids,
            "provenance_json": update_prov,
            "updated_at": [now] * len(update_ids),
        })
        try:
            tbl.merge_insert("id").when_matched_update_all().execute(update_tbl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("provenance merge_insert fallback triggered: %s", exc, exc_info=True)
            for rid_str, new_json in zip(update_ids, update_prov):
                try:
                    tbl.update(
                        where=f"id = '{rid_str}'",
                        values={
                            "provenance_json": new_json,
                            "updated_at": now,
                        },
                    )
                except Exception as exc_inner:  # noqa: BLE001
                    logger.debug("provenance per-row update failed for %s: %s", rid_str, exc_inner)
                    continue


    _RECORD_COLS = (
        "id, tier, literal_surface, aaak_index, embedding, structure_hv,"
        " community_id, centrality, detail_level, pinned,"
        " stability, difficulty, last_reviewed, never_decay, never_merge,"
        " provenance_json, created_at, updated_at, tags_json, language,"
        " s5_trust_score, profile_modulation_gain_json, schema_version,"
        " hv_tier, structure_hv_payload,"
        " COALESCE(embedding_pending, 0) AS embedding_pending,"
        " role, epistemic_status, salience_level, valence, directive"
    )

    # Soft-tombstoned rows (tombstoned_at IS NOT NULL) are dead and must never surface as
    # recency markers.
    _PENDING_READ_SQL = (
        f"SELECT {_RECORD_COLS} FROM records"  # noqa: S608
        " WHERE embedding_pending = 1 AND tombstoned_at IS NULL"
        " ORDER BY rowid DESC LIMIT ?"
    )

    _ROLE_USER_READ_SQL = (
        f"SELECT {_RECORD_COLS} FROM records"  # noqa: S608
        " WHERE tier='episodic' AND role='user' AND tombstoned_at IS NULL"
        " ORDER BY rowid DESC LIMIT ?"
    )

    @staticmethod
    def _decode_raw_row(row: "dict") -> "dict":
        import numpy as _np
        emb_raw = row.get("embedding")
        if isinstance(emb_raw, (bytes, bytearray, memoryview)):
            n = emb_raw.nbytes if isinstance(emb_raw, memoryview) else len(emb_raw)
            if n:
                row = dict(row)
                row["embedding"] = _np.frombuffer(emb_raw, dtype=_np.float32).tolist()
        return row

    def incident_edges(
        self,
        ids: "list[UUID]",
        edge_types: "list[str] | None" = None,
        top_k: "int | None" = 5,
        neighbor_keys_as_str: bool = False,
    ) -> "dict[UUID, list[tuple[UUID, str, float]]] | dict[UUID, list[tuple[str, str, float]]]":
        if not ids:
            return {}

        str_ids = [str(i) for i in ids]
        id_set = set(str_ids)

        ph = ", ".join("?" for _ in str_ids)
        sql = (  # nosemgrep: sql-injection
            f"SELECT src, dst, edge_type, weight FROM edges"  # noqa: S608
            f" WHERE (src IN ({ph}) OR dst IN ({ph}))"
        )
        params: list = str_ids + str_ids

        if edge_types is not None:
            et_ph = ", ".join("?" for _ in edge_types)
            sql += f" AND edge_type IN ({et_ph})"
            params += list(edge_types)

        with self.db.ro_conn() as conn:
            rows = conn.execute(sql, params).fetchall()

        result: dict = {i: [] for i in ids}
        id_to_uuid: dict[str, UUID] = {str(i): i for i in ids}

        for row in rows:
            src_s = str(row[0] if hasattr(row, "__getitem__") else row["src"])
            dst_s = str(row[1] if hasattr(row, "__getitem__") else row["dst"])
            et = str(row[2] if hasattr(row, "__getitem__") else row["edge_type"])
            wt = float(row[3] if hasattr(row, "__getitem__") else row["weight"])

            if src_s in id_set:
                qid = id_to_uuid[src_s]
                if neighbor_keys_as_str:
                    if _is_canonical_uuid_str(dst_s):
                        result[qid].append((dst_s, et, wt))
                else:
                    try:
                        neighbour = UUID(dst_s)
                    except (ValueError, AttributeError):
                        continue
                    result[qid].append((neighbour, et, wt))

            if dst_s in id_set and dst_s != src_s:
                qid = id_to_uuid[dst_s]
                if neighbor_keys_as_str:
                    if _is_canonical_uuid_str(src_s):
                        result[qid].append((src_s, et, wt))
                else:
                    try:
                        neighbour = UUID(src_s)
                    except (ValueError, AttributeError):
                        continue
                    result[qid].append((neighbour, et, wt))

        if top_k is not None:
            for uid, edges in result.items():
                edges.sort(key=lambda t: (-t[2], str(t[0]), t[1]))
                result[uid] = edges[:top_k]

        return result

    _GET_BATCH_CHUNK = 400

    def get_batch(
        self, ids: "list[UUID]", *, decode: str = "full", conn=None,
        live_only: bool = False,
    ) -> "dict[UUID, MemoryRecord | RankCandidateView]":
        """A recall fetch whose result can become an answer must pass it; a by-id read that has to see hidden rows must not."""
        if not ids:
            return {}

        _lazy_decode = (
            decode == "rank"
            and os.environ.get("IAI_MCP_LAZY_DECODE_OFF") != "1"
        )
        _decode_row = self._from_row_rank_view if _lazy_decode else self._from_row

        seen_ids: set[str] = set()
        uniq: list[str] = []
        for i in ids:
            id_str = str(i)
            if id_str not in seen_ids:
                seen_ids.add(id_str)
                uniq.append(id_str)

        out: "dict[UUID, MemoryRecord | RankCandidateView]" = {}
        skipped = 0
        cols = self._RECORD_COLS + (", tombstoned_at" if live_only else "")

        def _run_chunks(_conn) -> None:
            nonlocal skipped
            for start in range(0, len(uniq), self._GET_BATCH_CHUNK):
                chunk = uniq[start : start + self._GET_BATCH_CHUNK]
                ph = ", ".join("?" for _ in chunk)
                sql = (  # nosemgrep: sql-injection
                    f"SELECT {cols} FROM records"  # noqa: S608
                    f" WHERE id IN ({ph})"
                )
                raw_rows = _conn.execute(sql, chunk).fetchall()
                for raw in raw_rows:
                    # _decode_raw_row must run before either decode fn: it
                    # is the only place the embedding BLOB is turned into a
                    # float list — skipping it silently mis-reads the
                    # vector.
                    row_dict = self._decode_raw_row(dict(raw))
                    if live_only and row_dict.pop("tombstoned_at") is not None:
                        continue
                    try:
                        rec = _decode_row(row_dict)
                        out[rec.id] = rec
                    except Exception as exc:  # noqa: BLE001
                        skipped += 1
                        logger.debug(
                            "skipping undeserializable record %s: %s",
                            row_dict.get("id"),
                            type(exc).__name__,
                        )
                        continue

        if conn is not None:
            _run_chunks(conn)
        else:
            with self.db.ro_conn() as _owned_conn:
                _run_chunks(_owned_conn)
        if skipped:
            logger.warning(
                "skipped %d undeserializable record(s) in get_batch", skipped
            )
        return out

    def _recency_marker_to_record(self, marker) -> "MemoryRecord":
        from uuid import UUID as _UUID
        prov: list[dict] = []
        if marker.session_id is not None:
            prov = [{"session_id": marker.session_id}]
        return MemoryRecord(
            id=_UUID(marker.id),
            tier="episodic",
            literal_surface=marker.literal_surface,
            aaak_index="",
            embedding=[],
            community_id=None,
            centrality=0.0,
            detail_level=1,
            pinned=False,
            stability=0.0,
            difficulty=0.0,
            last_reviewed=None,
            never_decay=False,
            never_merge=False,
            provenance=prov,
            created_at=marker.created_at or datetime.min.replace(tzinfo=timezone.utc),
            updated_at=marker.created_at or datetime.min.replace(tzinfo=timezone.utc),
            language="en",
            embedding_pending=marker.embedding_pending,
            role=marker.role,
        )

    def _recent_pending_markers_sql(self, n: int) -> "list[MemoryRecord]":
        seen: dict[UUID, "MemoryRecord"] = {}
        skipped = 0

        with self.db._conn_lock:
            rows_a = self.db._conn.execute(
                self._PENDING_READ_SQL, (n,)
            ).fetchall()

        for raw in rows_a:
            row_dict = self._decode_raw_row(dict(raw))
            try:
                rec = self._from_row(row_dict)
                if rec.id not in seen:
                    seen[rec.id] = rec
            except Exception as exc:  # noqa: BLE001
                skipped += 1
                logger.debug(
                    "skipping undeserializable record %s: %s",
                    row_dict.get("id"),
                    type(exc).__name__,
                )
                continue

        over_fetch = n * 4
        with self.db._conn_lock:
            rows_b = self.db._conn.execute(
                self._ROLE_USER_READ_SQL, (over_fetch,)
            ).fetchall()

        for raw in rows_b:
            row_dict = self._decode_raw_row(dict(raw))
            try:
                rec = self._from_row(row_dict)
            except Exception as exc:  # noqa: BLE001
                skipped += 1
                logger.debug(
                    "skipping undeserializable record %s: %s",
                    row_dict.get("id"),
                    type(exc).__name__,
                )
                continue
            if rec.id not in seen:
                seen[rec.id] = rec

        if skipped:
            logger.warning(
                "skipped %d undeserializable record(s) in _recent_pending_markers_sql",
                skipped,
            )
        candidates = list(seen.values())
        candidates.sort(
            key=lambda r: r.created_at or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        )
        return candidates[:n]

    def recent_pending_markers(self, n: int = 50) -> "list[MemoryRecord]":
        buf = self._recency_buffer
        if not buf.is_warm:
            with self._recency_warm_lock:
                if not buf.is_warm:
                    try:
                        self.warm_recency_buffer()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("recency_buffer lazy warm failed, using SQL: %s", exc)
                        return self._recent_pending_markers_sql(n)

        try:
            return [self._recency_marker_to_record(m) for m in buf.markers(n)]
        except Exception as exc:  # noqa: BLE001
            logger.debug("recency_buffer serve failed, falling back to SQL: %s", exc)
            return self._recent_pending_markers_sql(n)


    def boost_edges(
        self,
        pairs: list[tuple[UUID, UUID]],
        delta: float | Sequence[float] = 0.1,
        edge_type: str = "hebbian",
    ) -> dict[tuple[str, str], float]:
        if edge_type not in EDGE_TYPES:
            raise ValueError(
                f"invalid edge_type {edge_type!r}; must be one of {sorted(EDGE_TYPES)}"
            )

        if isinstance(delta, (int, float)):
            deltas = [float(delta)] * len(pairs)
        else:
            deltas = [float(d) for d in delta]
            if len(deltas) != len(pairs):
                raise ValueError(
                    f"deltas length {len(deltas)} != pairs length {len(pairs)}"
                )

        if not pairs:
            return {}

        coalesced: dict[tuple[str, str], float] = {}
        for (a, b), d in zip(pairs, deltas):
            key = (str(a), str(b))
            canonical = tuple(sorted(key))
            coalesced[canonical] = coalesced.get(canonical, 0.0) + d
        if not coalesced:
            return {}

        tbl = self.db.open_table(EDGES_TABLE)

        update_rows: list[dict] = []
        insert_rows: list[dict] = []
        new_weights: dict[tuple[str, str], float] = {}
        now = datetime.now(timezone.utc)

        if len(coalesced) <= BOOST_EDGES_SMALL_BATCH:
            for (src_str, dst_str), accum_delta in coalesced.items():
                with self.db._conn_lock:
                    row = self.db._conn.execute(
                        f"SELECT weight FROM {EDGES_TABLE}"
                        " WHERE src = ? AND dst = ? AND edge_type = ? LIMIT 1",
                        (src_str, dst_str, edge_type),
                    ).fetchone()
                if row is not None:
                    cur = float(row["weight"])
                    nw = cur + accum_delta
                    update_rows.append({
                        "src": src_str, "dst": dst_str,
                        "edge_type": edge_type,
                        "weight": nw, "updated_at": now,
                    })
                else:
                    nw = accum_delta
                    insert_rows.append({
                        "src": src_str, "dst": dst_str,
                        "edge_type": edge_type,
                        "weight": nw, "updated_at": now,
                    })
                new_weights[(src_str, dst_str)] = nw
        else:
            with self.db._conn_lock:
                _edge_rows = self.db._conn.execute(
                    f"SELECT src, dst, weight FROM {EDGES_TABLE}"
                    " WHERE edge_type = ?",
                    (edge_type,),
                ).fetchall()
            existing_weights: dict[tuple[str, str], float] = {
                (r["src"], r["dst"]): float(r["weight"]) for r in _edge_rows
            }
            for (src_str, dst_str), accum_delta in coalesced.items():
                cur = existing_weights.get((src_str, dst_str))
                if cur is not None:
                    nw = cur + accum_delta
                    update_rows.append({
                        "src": src_str, "dst": dst_str,
                        "edge_type": edge_type,
                        "weight": nw, "updated_at": now,
                    })
                else:
                    nw = accum_delta
                    insert_rows.append({
                        "src": src_str, "dst": dst_str,
                        "edge_type": edge_type,
                        "weight": nw, "updated_at": now,
                    })
                new_weights[(src_str, dst_str)] = nw

        if update_rows:
            try:
                upd_arrow = _schema.Table.from_pylist(
                    update_rows,
                    schema=_schema.schema(
                        [
                            ("src", _schema.string()),
                            ("dst", _schema.string()),
                            ("edge_type", _schema.string()),
                            ("weight", _schema.float32()),
                            ("updated_at", _schema.timestamp("us", tz="UTC")),
                        ]
                    ),
                )
                _WRITE_RETRYABLE_SIGNALS = (
                    "retryable commit conflict",
                    "too many concurrent writers",
                )
                _WRITE_MAX_RETRIES = 2
                for _w_attempt in range(_WRITE_MAX_RETRIES + 1):
                    try:
                        (
                            tbl.merge_insert(["src", "dst", "edge_type"])
                            .when_matched_update_all()
                            .execute(upd_arrow)
                        )
                        break
                    except (RuntimeError, OSError) as _w_exc:
                        _w_msg = str(_w_exc).lower()
                        if (
                            any(sig in _w_msg for sig in _WRITE_RETRYABLE_SIGNALS)
                            and _w_attempt < _WRITE_MAX_RETRIES
                        ):
                            time.sleep(0.050 + random.uniform(0, 0.050))
                            try:
                                tbl = self.db.open_table(EDGES_TABLE)
                            except (OSError, RuntimeError, ValueError):
                                pass
                        else:
                            raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("edge merge_insert fallback triggered: %s", exc, exc_info=True)
                for r in update_rows:
                    tbl.update(
                        where=(
                            f"src = '{_uuid_literal(r['src'])}' "
                            f"AND dst = '{_uuid_literal(r['dst'])}' "
                            f"AND edge_type = '{edge_type}'"
                        ),
                        values={
                            "weight": r["weight"],
                            "updated_at": r["updated_at"],
                        },
                    )

        if insert_rows:
            buf = _edge_buffer.setdefault(id(self), [])
            buf.extend(insert_rows)
            if should_flush_edge_buffer(id(self)):
                flush_edge_buffer(self)

        return new_weights

    def reinforce_record(
        self,
        record_id: UUID,
        anchor_id: UUID | None = None,
        edge_type: str = "hebbian",
        delta: float = 0.1,
        *,
        is_retrieval: bool = False,
    ) -> dict[tuple[str, str], float]:
        if anchor_id is None:
            pair = (record_id, record_id)
        else:
            pair = (anchor_id, record_id)
        result = self.boost_edges([pair], delta=delta, edge_type=edge_type)
        if is_retrieval:
            # Must not depend on the reconsolidation dry-run flag or config load.
            now = _utc_now()
            values: dict[str, object] = {"last_reviewed": now}
            try:
                from iai_mcp.daemon_config import _load_reconsolidation_config
                cfg = _load_reconsolidation_config()
                if not cfg.dry_run:
                    values["labile_until"] = now + timedelta(
                        seconds=cfg.labile_window_sec
                    )
            except (ImportError, ValueError) as exc:
                logger.debug("reconsolidation config unavailable, skipped: %s", exc)
            from iai_mcp.errors import DatabaseError

            tbl = self.db.open_table(RECORDS_TABLE)
            try:
                tbl.update(
                    where=f"id = '{_uuid_literal(record_id)}'",
                    values=values,
                )
            except (RuntimeError, ValueError, OSError, KeyError, DatabaseError) as exc:
                msg = str(exc).lower()
                column_missing = (
                    "last_reviewed" in msg
                    or "labile_until" in msg
                    or "no such column" in msg
                    or ("column" in msg and "not found" in msg)
                )
                if not column_missing:
                    raise
                logger.debug("records column missing, skipped: %s", exc)
        return result

    def raise_salience_level_if_higher(self, record_id: UUID, level: str) -> bool:
        if level not in SALIENCE_LEVEL_ENUM:
            return False
        flush_record_buffer(self)
        current = self.get(record_id)
        if current is None:
            return False
        if SALIENCE_LEVEL_RANK.get(level, 0) <= SALIENCE_LEVEL_RANK.get(
            current.salience_level, 0
        ):
            return False
        tbl = self.db.open_table(RECORDS_TABLE)
        tbl.update(
            where=f"id = '{_uuid_literal(record_id)}'",
            values={"salience_level": level},
        )
        current.salience_level = level
        self._fire_graph_sync_hook("update", current)
        return True

    def raise_valence(self, record_id: UUID, new_value: float) -> bool:
        if os.environ.get("IAI_MCP_VALENCE_WRITE_OFF") == "1":
            return False
        try:
            _raw = float(new_value)
        except (TypeError, ValueError):
            return False
        clamped = 0.0 if _raw != _raw else max(0.0, min(1.0, _raw))
        flush_record_buffer(self)
        current = self.get(record_id)
        if current is None:
            return False
        if clamped <= current.valence:
            return False
        tbl = self.db.open_table(RECORDS_TABLE)
        tbl.update(
            where=f"id = '{_uuid_literal(record_id)}'",
            values={"valence": clamped},
        )
        current.valence = clamped
        self._fire_graph_sync_hook("update", current)
        return True

    def upgrade_tier(
        self,
        record_id: UUID,
        new_tier: str,
        *,
        trigger_event_type: str,
        dry_run: bool = False,
    ) -> bool:
        record = self.get(record_id)
        if record is None:
            return False
        current_tier = record.tier
        if new_tier not in _STC_TIER_ORDER:
            raise ValueError(
                f"upgrade_tier: invalid new_tier {new_tier!r}, "
                f"expected one of {set(_STC_TIER_ORDER.keys())}"
            )
        if _STC_TIER_ORDER[new_tier] <= _STC_TIER_ORDER[current_tier]:
            raise ValueError(
                f"upgrade_tier: refusing non-upgrade "
                f"{current_tier!r} -> {new_tier!r} (never downgrade)"
            )

        if not dry_run:
            tbl = self.db.open_table(RECORDS_TABLE)
            try:
                tbl.update(
                    where=f"id = '{_uuid_literal(record_id)}'",
                    values={
                        "tier": new_tier,
                        "updated_at": datetime.now(timezone.utc),
                    },
                )
            except (RuntimeError, ValueError, OSError, KeyError) as exc:
                msg = str(exc).lower()
                column_missing = (
                    "tier" in msg
                    and (
                        "no such column" in msg
                        or ("column" in msg and "not found" in msg)
                    )
                )
                if not column_missing:
                    raise
                logger.debug("tier column missing in upgrade_tier, skipped: %s", exc)
            else:
                record.tier = new_tier
                self._fire_graph_sync_hook("update", record)

        from iai_mcp.events import write_event
        write_event(
            self,
            "stc_upgrade_pass",
            {
                "record_id": str(record_id),
                "from_tier": current_tier,
                "to_tier": new_tier,
                "trigger_event_type": trigger_event_type,
                "dry_run_mode": dry_run,
            },
            severity="info",
            source_ids=[record_id],
        )
        return True

    def add_contradicts_edge(self, original: UUID, new_id: UUID) -> None:
        flush_record_buffer(self)
        row = {
            "src": str(original),
            "dst": str(new_id),
            "edge_type": "contradicts",
            "weight": 1.0,
            "updated_at": datetime.now(timezone.utc),
        }
        _edge_buffer.setdefault(id(self), []).append(row)
        flush_edge_buffer(self)


    def _to_row(self, r: MemoryRecord) -> dict:
        literal_ct = self._encrypt_for_record(r.id, r.literal_surface)
        provenance_plain = json.dumps(r.provenance)
        provenance_ct = self._encrypt_for_record(r.id, provenance_plain)
        gain_plain = json.dumps(r.profile_modulation_gain or {})
        gain_ct = self._encrypt_for_record(r.id, gain_plain)
        return {
            "id": str(r.id),
            "tier": r.tier,
            "literal_surface": literal_ct,
            "aaak_index": r.aaak_index,
            "embedding": [float(x) for x in r.embedding],
            "structure_hv": bytes(r.structure_hv or b""),
            "community_id": str(r.community_id) if r.community_id else "",
            "centrality": float(r.centrality),
            "detail_level": int(r.detail_level),
            "pinned": bool(r.pinned),
            "stability": float(r.stability),
            "difficulty": float(r.difficulty),
            "last_reviewed": r.last_reviewed,
            "never_decay": bool(r.never_decay),
            "never_merge": bool(r.never_merge),
            "provenance_json": provenance_ct,
            "created_at": r.created_at,
            "updated_at": r.updated_at,
            "tags_json": json.dumps(r.tags),
            "language": str(r.language),
            "s5_trust_score": float(r.s5_trust_score),
            "profile_modulation_gain_json": gain_ct,
            "schema_version": int(r.schema_version),
            "schema_bypass": bool(getattr(r, "_schema_bypass", False)),
            "labile_until": getattr(r, "_labile_until", None),
            "wing": getattr(r, "wing", None),
            "room": getattr(r, "room", None),
            "drawer": getattr(r, "drawer", None),
            "hv_tier": r.hv_tier,
            "structure_hv_payload": bytes(r.structure_hv_payload or b""),
            "role": _derive_role(r.tags),
            "epistemic_status": r.epistemic_status,
            "salience_level": r.salience_level,
            "valence": float(r.valence),
            "live": _derive_live(None),
            "directive": bool(r.directive),
        }

    def _maybe_tag_schema_bypass(self, record: MemoryRecord) -> None:
        max_cos: float = 0.0
        tagged: bool = False
        dry_run: bool = False
        try:
            from iai_mcp.daemon_config import _load_reconsolidation_config
            cfg = _load_reconsolidation_config()
            dry_run = bool(cfg.dry_run)
            centroids: dict[Any, list[float]] = {}
            try:
                from iai_mcp import runtime_graph_cache
                cached = runtime_graph_cache.try_load(self)
                if cached is not None:
                    assignment = cached[0]
                    centroids = (
                        getattr(assignment, "community_centroids", {}) or {}
                    )
            except (OSError, ValueError, ImportError, RuntimeError) as exc:
                logger.debug("schema-bypass centroid load skipped: %s", exc)
                centroids = {}
            if centroids:
                emb = record.embedding
                emb_dim = len(emb)
                import numpy as _np
                e_arr = _np.asarray(emb, dtype=_np.float32)
                e_norm = float(_np.linalg.norm(e_arr))
                if e_norm > 0.0:
                    for cent in centroids.values():
                        if cent is None or len(cent) != emb_dim:
                            continue
                        c_arr = _np.asarray(cent, dtype=_np.float32)
                        c_norm = float(_np.linalg.norm(c_arr))
                        if c_norm <= 0.0:
                            continue
                        sim = float(
                            _np.dot(e_arr, c_arr) / (e_norm * c_norm)
                        )
                        if sim > max_cos:
                            max_cos = sim
                if max_cos >= float(cfg.schema_bypass_cos_threshold):
                    tagged = True
            if tagged and not dry_run:
                record._schema_bypass = True
            else:
                pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("schema-bypass tagging failed (advisory): %s", exc, exc_info=True)
            return
        try:
            from iai_mcp.events import write_event
            write_event(
                self,
                "schema_bypass_pass",
                {
                    "record_id": str(record.id),
                    "max_cos": float(max_cos),
                    "tagged": bool(tagged and not dry_run),
                    "dry_run_mode": bool(dry_run),
                },
                severity="info",
            )
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            logger.debug("schema_bypass_pass event emit failed: %s", exc)

    def _maybe_spatial_tag(self, record: MemoryRecord) -> None:
        try:
            from iai_mcp.daemon_config import _load_spatial_config
            config = _load_spatial_config()
        except Exception as exc:  # noqa: BLE001
            logger.warning("spatial config load failed (advisory): %s", exc, exc_info=True)
            return
        if not config.auto_tag:
            return

        existing_wing = getattr(record, "wing", None)
        existing_room = getattr(record, "room", None)
        existing_drawer = getattr(record, "drawer", None)
        if (
            existing_wing is not None
            or existing_room is not None
            or existing_drawer is not None
        ):
            return

        source_path: str | None = None
        try:
            prov = getattr(record, "provenance", None)
            if isinstance(prov, list):
                for entry in prov:
                    if isinstance(entry, dict) and "source_path" in entry:
                        candidate = entry.get("source_path")
                        if isinstance(candidate, str) and candidate.strip():
                            source_path = candidate
                            break
        except (TypeError, ValueError, AttributeError) as exc:
            logger.debug("spatial source_path extraction skipped: %s", exc)
            source_path = None

        wing: str | None = None
        room: str | None = None
        drawer: str | None = None
        try:
            from iai_mcp.spatial_tagger import SpatialTagger
            wing, room, drawer = SpatialTagger.tag(
                record,
                source_path,
                default_wing=config.default_wing,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("spatial tagger inference failed (advisory): %s", exc, exc_info=True)
            wing, room, drawer = (None, None, None)

        if not config.dry_run:
            record.wing = wing
            record.room = room
            record.drawer = drawer

        try:
            from iai_mcp.events import write_event
            write_event(
                self,
                "spatial_tag_pass",
                {
                    "record_id": str(record.id),
                    "wing": wing,
                    "room": room,
                    "drawer": drawer,
                    "source_path": source_path,
                    "dry_run_mode": bool(config.dry_run),
                },
                severity="info",
            )
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            logger.debug("spatial_tag_pass event emit failed: %s", exc)

    def _from_row(self, row: dict) -> MemoryRecord:
        from uuid import UUID as _UUID

        _parse_ts = _parse_ts_field

        def _safe_int(val: Any, default: int) -> int:
            if val is None:
                return default
            try:
                fval = float(val)
                if fval != fval:
                    return default
                return int(fval)
            except (TypeError, ValueError):
                return default

        if "id" not in row:
            raise KeyError(
                "iter_records consumer must include 'id' in column projection"
            )

        structure_raw = row.get("structure_hv")
        if structure_raw is None:
            structure_hv = b""
        elif isinstance(structure_raw, (bytes, bytearray, memoryview)):
            structure_hv = bytes(structure_raw)
        else:
            structure_hv = b""

        from iai_mcp import events as _ev_mod
        _codec_event_kind = getattr(
            _ev_mod,
            "TELEMETRY_CODEC_MARKER_MISSING",
            "codec_marker_missing",
        )
        hv_tier_raw = row.get("hv_tier")
        structure_hv_payload_raw = row.get("structure_hv_payload")
        _codec_reason: str | None = None

        if hv_tier_raw is None:
            hv_tier = "bsc"
            structure_hv_payload = b""
        elif hv_tier_raw not in HV_TIER_ENUM:
            _codec_reason = f"hv_tier {hv_tier_raw!r} not in HV_TIER_ENUM; reset to bsc"
            hv_tier = "bsc"
            structure_hv_payload = b""
        elif structure_hv_payload_raw is not None and not isinstance(
            structure_hv_payload_raw, (bytes, bytearray, memoryview)
        ):
            _codec_reason = (
                f"structure_hv_payload expected bytes, "
                f"got {type(structure_hv_payload_raw).__name__}"
            )
            hv_tier = "bsc"
            structure_hv_payload = b""
        else:
            hv_tier = str(hv_tier_raw)
            structure_hv_payload = (
                bytes(structure_hv_payload_raw)
                if isinstance(structure_hv_payload_raw, (bytes, bytearray, memoryview))
                else b""
            )

        if _codec_reason is not None:
            try:
                _ev_mod.write_event(
                    self,
                    kind=_codec_event_kind,
                    data={
                        "record_id": row.get("id", ""),
                        "reason": _codec_reason,
                    },
                    severity="warning",
                )
            except Exception:  # noqa: BLE001
                pass

        _community_val = row.get("community_id")
        try:
            import math as _math
            if _community_val is not None and not isinstance(_community_val, str):
                if _math.isnan(float(_community_val)):
                    _community_val = None
        except (TypeError, ValueError):
            pass
        community_raw = (_community_val or "")
        community_id = _UUID(community_raw) if community_raw and isinstance(community_raw, str) else None

        lang_raw = row.get("language")
        raw_version = row.get("schema_version")
        try:
            version_int = int(raw_version) if raw_version is not None else SCHEMA_VERSION_CURRENT
        except (TypeError, ValueError):
            version_int = SCHEMA_VERSION_CURRENT
        schema_version = version_int

        is_empty_language = lang_raw is None or (isinstance(lang_raw, str) and lang_raw == "")
        if is_empty_language and schema_version == 1:
            language = "__LEGACY_EMPTY__"
        elif is_empty_language:
            language = "en"
        else:
            language = str(lang_raw)

        s5_raw = row.get("s5_trust_score")
        try:
            _s5 = float(s5_raw) if s5_raw is not None else 0.5
            s5_trust_score = _s5 if (_s5 == _s5 and 0.0 <= _s5 <= 1.0) else 0.5
        except (TypeError, ValueError):
            s5_trust_score = 0.5

        from uuid import UUID as _UUID2
        _row_uuid = _UUID2(row["id"])
        gain_raw = row.get("profile_modulation_gain_json") or "{}"
        if is_encrypted(gain_raw):
            gain_raw = self._decrypt_for_record(_row_uuid, gain_raw)
        try:
            profile_modulation_gain = json.loads(gain_raw) or {}
        except (TypeError, json.JSONDecodeError):
            profile_modulation_gain = {}

        last_reviewed = _parse_ts(row.get("last_reviewed"))

        row_uuid = _UUID(row["id"])
        literal_raw = row.get("literal_surface", "")
        if is_encrypted(literal_raw):
            literal_raw = self._decrypt_for_record(row_uuid, literal_raw)
        provenance_raw = row.get("provenance_json") or "[]"
        if is_encrypted(provenance_raw):
            provenance_raw = self._decrypt_for_record(row_uuid, provenance_raw)
        try:
            provenance_list = json.loads(provenance_raw) if provenance_raw else []
        except (TypeError, json.JSONDecodeError):
            provenance_list = []

        role_raw = row.get("role")
        role = str(role_raw) if role_raw is not None else None

        epistemic_status_raw = row.get("epistemic_status")
        if epistemic_status_raw is None or epistemic_status_raw not in EPISTEMIC_STATUS_ENUM:
            epistemic_status = "unknown"
        else:
            epistemic_status = str(epistemic_status_raw)

        salience_level_raw = row.get("salience_level")
        if salience_level_raw is None or salience_level_raw not in SALIENCE_LEVEL_ENUM:
            salience_level = "unflagged"
        else:
            salience_level = str(salience_level_raw)

        valence_raw = row.get("valence")
        try:
            _valence = float(valence_raw) if valence_raw is not None else 0.0
            valence = _valence if (_valence == _valence and 0.0 <= _valence <= 1.0) else 0.0
        except (TypeError, ValueError):
            valence = 0.0

        directive = bool(row.get("directive") or False)

        rec = MemoryRecord(
            id=row_uuid,
            tier=row.get("tier", "episodic"),
            literal_surface=literal_raw,
            aaak_index=row.get("aaak_index") or "",
            embedding=(
                list(row["embedding"])
                if row.get("embedding") is not None
                else []
            ),
            community_id=community_id,
            centrality=float(row.get("centrality", 0.0) or 0.0),
            detail_level=_safe_int(row.get("detail_level"), 1),
            pinned=bool(row.get("pinned", False) or False),
            stability=float(row.get("stability") or 0.0),
            difficulty=float(row.get("difficulty") or 0.0),
            last_reviewed=last_reviewed,
            never_decay=bool(row.get("never_decay", False) or False),
            never_merge=bool(row.get("never_merge", False) or False),
            provenance=provenance_list,
            created_at=_parse_ts(row.get("created_at")) or datetime.min.replace(tzinfo=timezone.utc),
            updated_at=_parse_ts(row.get("updated_at")) or datetime.min.replace(tzinfo=timezone.utc),
            tags=json.loads((row.get("tags_json") or "[]") if isinstance(row.get("tags_json"), str) else "[]"),
            language=language,
            s5_trust_score=s5_trust_score,
            profile_modulation_gain=profile_modulation_gain,
            schema_version=schema_version,
            structure_hv=structure_hv,
            hv_tier=hv_tier,
            structure_hv_payload=structure_hv_payload,
            embedding_pending=_safe_int(row.get("embedding_pending"), 0),
            role=role,
            epistemic_status=epistemic_status,
            salience_level=salience_level,
            valence=valence,
            directive=directive,
        )
        if language == "__LEGACY_EMPTY__":
            rec.language = ""
        return rec

    def _from_row_rank_view(self, row: dict) -> RankCandidateView:
        if "id" not in row:
            raise KeyError(
                "query_similar/get_batch rank-view decode requires 'id' in "
                "the column projection"
            )
        row_uuid = UUID(row["id"])

        structure_raw = row.get("structure_hv")
        if isinstance(structure_raw, (bytes, bytearray, memoryview)):
            structure_hv = bytes(structure_raw)
        else:
            structure_hv = b""

        _community_val = row.get("community_id")
        try:
            import math as _math
            if _community_val is not None and not isinstance(_community_val, str):
                if _math.isnan(float(_community_val)):
                    _community_val = None
        except (TypeError, ValueError):
            pass
        community_raw = (_community_val or "")
        community_id = (
            UUID(community_raw)
            if community_raw and isinstance(community_raw, str)
            else None
        )

        literal_raw = row.get("literal_surface", "")
        if is_encrypted(literal_raw):
            literal_raw = self._decrypt_for_record(row_uuid, literal_raw)

        tags_json_raw = row.get("tags_json")
        tags = json.loads(
            (tags_json_raw or "[]") if isinstance(tags_json_raw, str) else "[]"
        )

        salience_level_raw = row.get("salience_level")
        if salience_level_raw is None or salience_level_raw not in SALIENCE_LEVEL_ENUM:
            salience_level = "unflagged"
        else:
            salience_level = str(salience_level_raw)

        valence_raw = row.get("valence")
        try:
            _valence = float(valence_raw) if valence_raw is not None else 0.0
            valence = _valence if (_valence == _valence and 0.0 <= _valence <= 1.0) else 0.0
        except (TypeError, ValueError):
            valence = 0.0

        directive = bool(row.get("directive") or False)

        lang_raw = row.get("language")
        raw_version = row.get("schema_version")
        try:
            schema_version = int(raw_version) if raw_version is not None else SCHEMA_VERSION_CURRENT
        except (TypeError, ValueError):
            schema_version = SCHEMA_VERSION_CURRENT
        is_empty_language = lang_raw is None or (isinstance(lang_raw, str) and lang_raw == "")
        if is_empty_language and schema_version == 1:
            language = "__LEGACY_EMPTY__"
        elif is_empty_language:
            language = "en"
        else:
            language = str(lang_raw)

        rv = RankCandidateView(
            id=row_uuid,
            embedding=(
                list(row["embedding"]) if row.get("embedding") is not None else []
            ),
            literal_surface=literal_raw,
            aaak_index=row.get("aaak_index") or "",
            created_at=_parse_ts_field(row.get("created_at")) or datetime.min.replace(tzinfo=timezone.utc),
            stability=float(row.get("stability") or 0.0),
            tier=row.get("tier", "episodic"),
            tags=tags,
            language=language,
            community_id=community_id,
            structure_hv=structure_hv,
            salience_level=salience_level,
            valence=valence,
            directive=directive,
        )
        if language == "__LEGACY_EMPTY__":
            rv.language = ""
        return rv

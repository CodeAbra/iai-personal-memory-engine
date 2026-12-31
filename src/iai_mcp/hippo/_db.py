from __future__ import annotations

import contextlib
import errno
from iai_mcp import _flock as fcntl
import json
import logging
import os
import re
import tempfile
import threading
import time
import weakref
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from iai_mcp.hippo import _vecindex
import numpy as np
from iai_mcp import _sqlite_stdlib
from iai_mcp import errors
from iai_mcp.hippo import _schema

from iai_mcp.crypto import (
    decrypt_field,
    encrypt_field,
    is_encrypted,
)

from iai_mcp.hippo import AccessMode  # noqa: E402

_log = logging.getLogger(__name__)

DEFAULT_STORAGE_DRIVER = "lilli"


_RO_POOLS_BY_PATH: dict[str, "weakref.WeakSet"] = {}
_RO_POOLS_LOCK = threading.Lock()


def _register_ro_pool(db_path: str, pool: Any) -> None:
    with _RO_POOLS_LOCK:
        _RO_POOLS_BY_PATH.setdefault(db_path, weakref.WeakSet()).add(pool)


def _mark_path_pools_stale(db_path: str) -> None:
    with _RO_POOLS_LOCK:
        pools = list(_RO_POOLS_BY_PATH.get(db_path, ()))
    for pool in pools:
        try:
            pool.mark_stale()
        except Exception as exc:  # noqa: BLE001
            _log.debug("mark_stale failed for pool on %s: %s", db_path, exc)


# Mirrors _ENCRYPTED_EVENTS_COLUMNS in hippo/__init__.py -- keep in sync
# (test_write_once_guard.py asserts they match).
_EVENTS_MUTABLE_COLUMNS = frozenset({"data_json"})

_SQL_EVENTS_IDENT = r'(?:"events"|`events`|\[events\]|events\b)'
_SQL_SCHEMA_PREFIX = r"(?:\w+\s*\.\s*)?"
_SQL_EVENTS_REF = rf"{_SQL_SCHEMA_PREFIX}{_SQL_EVENTS_IDENT}"
_LEADING_COMMENT_OR_SPACE = r"(?:\s|--[^\n]*\n|/\*.*?\*/)*"

_EVENTS_UPDATE_RE = re.compile(
    rf"^{_LEADING_COMMENT_OR_SPACE}UPDATE\s+{_SQL_EVENTS_REF}\s+SET\b",
    re.I | re.S,
)
_EVENTS_DELETE_RE = re.compile(
    rf"^{_LEADING_COMMENT_OR_SPACE}DELETE\s+FROM\s+{_SQL_EVENTS_REF}",
    re.I | re.S,
)
_SET_CLAUSE_RE = re.compile(r"\bSET\b(?P<clause>.*?)(?:\bWHERE\b|$)", re.I | re.S)
_LITERAL_SURFACE_ASSIGN_RE = re.compile(
    r'(?:"literal_surface"|`literal_surface`|\[literal_surface\]|\bliteral_surface\b)\s*=',
    re.I,
)
_SET_ASSIGN_COLUMN_RE = re.compile(
    r'(?:"(?P<dq>\w+)"|`(?P<bq>\w+)`|\[(?P<bk>\w+)\]|\b(?P<bare>\w+)\b)\s*='
)


def _set_clause_columns(clause: str) -> set[str]:
    cols: set[str] = set()
    for m in _SET_ASSIGN_COLUMN_RE.finditer(clause):
        name = m.group("dq") or m.group("bq") or m.group("bk") or m.group("bare")
        if name:
            cols.add(name.lower())
    return cols


_LITERAL_SURFACE_ASSIGN_VALUE_RE = re.compile(
    r'(?:"literal_surface"|`literal_surface`|\[literal_surface\]|\bliteral_surface\b)'
    r"\s*=\s*(?P<rhs>\?|[^\s,]+)",
    re.I,
)


def _literal_surface_swap_permitted(clause: str, params: Any) -> bool:
    m = _LITERAL_SURFACE_ASSIGN_VALUE_RE.search(clause)
    if not m or m.group("rhs") != "?":
        return False
    if not isinstance(params, (list, tuple)) or not params:
        return False
    idx = clause[: m.start("rhs")].count("?")
    first = params[0]
    rows = params if isinstance(first, (list, tuple)) else [params]
    for row in rows:
        if not isinstance(row, (list, tuple)) or idx >= len(row):
            return False
        if not is_encrypted(row[idx]):
            return False
    return True


def _reject_if_forbidden(sql: Any, params: Any = None) -> None:
    try:
        text = str(sql)
    except Exception:  # noqa: BLE001
        return
    if _EVENTS_DELETE_RE.match(text):
        raise errors.CanonicalSourceViolation(
            f"events table is append-only: {text[:120]!r}"
        )
    set_match = _SET_CLAUSE_RE.search(text)
    if _EVENTS_UPDATE_RE.match(text):
        clause = set_match.group("clause") if set_match else ""
        assigned_cols = _set_clause_columns(clause)
        if not assigned_cols or (assigned_cols - _EVENTS_MUTABLE_COLUMNS):
            raise errors.CanonicalSourceViolation(
                "events content is write-once; only the encryption envelope "
                f"column(s) {sorted(_EVENTS_MUTABLE_COLUMNS)!r} may be "
                f"rewritten (ciphertext-swap only): {text[:120]!r}"
            )
    if set_match and _LITERAL_SURFACE_ASSIGN_RE.search(set_match.group("clause")):
        if not _literal_surface_swap_permitted(set_match.group("clause"), params):
            raise errors.CanonicalSourceViolation(
                f"literal_surface is write-once: {text[:120]!r}"
            )


class _MutationSignallingConn:
    _MUTATING_VERBS = frozenset(
        {
            "INSERT",
            "UPDATE",
            "DELETE",
            "REPLACE",
            "CREATE",
            "ALTER",
            "DROP",
            "VACUUM",
            "COMMIT",
            "END",
        }
    )

    def __init__(self, wrapped: Any, on_mutation: Callable[[], None]) -> None:
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_on_mutation", on_mutation)

    def _signal_if_mutating(self, sql: Any) -> None:
        try:
            text = str(sql)
            verb = text.lstrip().split(None, 1)[0].rstrip(";").upper()
        except (AttributeError, IndexError):
            return
        mutating = verb in self._MUTATING_VERBS
        if not mutating and verb == "WITH":
            upper = text.upper()
            mutating = any(
                re.search(rf"\b{v}\b", upper)
                for v in ("INSERT", "UPDATE", "DELETE", "REPLACE")
            )
        if mutating:
            try:
                self._on_mutation()
            except Exception as exc:  # noqa: BLE001
                _log.debug("RO-pool mutation signal failed: %s", exc)

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            _reject_if_forbidden(args[0], args[1] if len(args) > 1 else None)
        result = self._wrapped.execute(*args, **kwargs)
        if args:
            self._signal_if_mutating(args[0])
        return result

    def executemany(self, *args: Any, **kwargs: Any) -> Any:
        if args:
            _reject_if_forbidden(args[0], args[1] if len(args) > 1 else None)
        result = self._wrapped.executemany(*args, **kwargs)
        if args:
            self._signal_if_mutating(args[0])
        return result

    def commit(self) -> Any:
        result = self._wrapped.commit()
        try:
            self._on_mutation()
        except Exception as exc:  # noqa: BLE001
            _log.debug("RO-pool mutation signal failed: %s", exc)
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_wrapped"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_wrapped"), name, value)

    @property
    def __class__(self) -> type:  # type: ignore[override]
        return type(object.__getattribute__(self, "_wrapped"))


REEMBED_BATCH_SIZE_DEFAULT = 128
REEMBED_RSS_SOFT_CAP_DEFAULT_BYTES = 2_684_354_560
REEMBED_RSS_GROWTH_BUDGET_BYTES = 805_306_368
REEMBED_RSS_HARD_CEILING_FRACTION = 0.5


def _reembed_rss_hard_ceiling() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().total * REEMBED_RSS_HARD_CEILING_FRACTION)
    except Exception:  # noqa: BLE001
        return 0


def _reembed_batch_size() -> int:
    raw = os.environ.get("IAI_MCP_REEMBED_BATCH_SIZE")
    if raw is None:
        return REEMBED_BATCH_SIZE_DEFAULT
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return REEMBED_BATCH_SIZE_DEFAULT
    return val if val > 0 else 0


def _reembed_rss_soft_cap() -> int:
    raw = os.environ.get("IAI_MCP_REEMBED_RSS_SOFT_CAP_BYTES")
    if raw is None:
        return REEMBED_RSS_SOFT_CAP_DEFAULT_BYTES
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return REEMBED_RSS_SOFT_CAP_DEFAULT_BYTES
    return val if val > 0 else 0


EMBED_INTEGRITY_ZERO_SCAN_BATCH_DEFAULT = 2000
EMBED_INTEGRITY_SAMPLE_SIZE_DEFAULT = 500
EMBED_INTEGRITY_COSINE_FLOOR_DEFAULT = 0.98
EMBED_INTEGRITY_MASS_MISMATCH_FRACTION_DEFAULT = 0.20
EMBED_INTEGRITY_MIN_MASS_SAMPLE = 25
# A method-level (not per-row) write-back fault holds the lane cursor so the window retries —
# but a permanent storage fault must not livelock the lane on one window forever.
EMBED_INTEGRITY_MAX_WRITEBACK_RETRIES = 3
EMBED_INTEGRITY_CURSOR_FILE = ".embed-integrity-cursor.json"


def _embed_integrity_zero_scan_batch() -> int:
    raw = os.environ.get("IAI_MCP_EMBED_INTEGRITY_ZERO_SCAN_BATCH")
    if raw is None:
        return EMBED_INTEGRITY_ZERO_SCAN_BATCH_DEFAULT
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return EMBED_INTEGRITY_ZERO_SCAN_BATCH_DEFAULT
    return val if val > 0 else EMBED_INTEGRITY_ZERO_SCAN_BATCH_DEFAULT


def _embed_integrity_sample_size() -> int:
    raw = os.environ.get("IAI_MCP_EMBED_INTEGRITY_SAMPLE_SIZE")
    if raw is None:
        return EMBED_INTEGRITY_SAMPLE_SIZE_DEFAULT
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return EMBED_INTEGRITY_SAMPLE_SIZE_DEFAULT
    return val if val > 0 else EMBED_INTEGRITY_SAMPLE_SIZE_DEFAULT


def _embed_integrity_cosine_floor() -> float:
    raw = os.environ.get("IAI_MCP_EMBED_INTEGRITY_COSINE_FLOOR")
    if raw is None:
        return EMBED_INTEGRITY_COSINE_FLOOR_DEFAULT
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return EMBED_INTEGRITY_COSINE_FLOOR_DEFAULT
    return val if 0.0 < val <= 1.0 else EMBED_INTEGRITY_COSINE_FLOOR_DEFAULT


def _embed_integrity_mass_mismatch_fraction() -> float:
    raw = os.environ.get("IAI_MCP_EMBED_INTEGRITY_MASS_MISMATCH_FRACTION")
    if raw is None:
        return EMBED_INTEGRITY_MASS_MISMATCH_FRACTION_DEFAULT
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return EMBED_INTEGRITY_MASS_MISMATCH_FRACTION_DEFAULT
    return val if 0.0 < val <= 1.0 else EMBED_INTEGRITY_MASS_MISMATCH_FRACTION_DEFAULT


def _ro_pool_off() -> bool:
    return os.environ.get("IAI_MCP_RO_POOL_OFF", "").strip() in ("1", "true", "TRUE", "yes")


_txn_owners: dict[int, int] = {}
_txn_owners_lock: threading.Lock = threading.Lock()


@contextlib.contextmanager  # type: ignore[misc]
def _txn(conn: Any):
    from iai_mcp.hippo import HippoIntegrityError
    conn_id = id(getattr(conn, "_wrapped", conn))
    if conn.in_transaction:
        with _txn_owners_lock:
            owner = _txn_owners.get(conn_id)
        if owner is None:
            yield
            return
        if owner == threading.get_ident():
            yield
            return
        raise HippoIntegrityError(
            f"Shared connection transaction owned by thread {owner} "
            f"observed by thread {threading.get_ident()} — a transactional "
            f"mutator site is missing _conn_lock serialization."
        )
    with _txn_owners_lock:
        _txn_owners[conn_id] = threading.get_ident()
    try:
        conn.execute("BEGIN")
        try:
            yield
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except (errors.Error, RuntimeError):
                pass
            raise
        conn.execute("COMMIT")
    finally:
        with _txn_owners_lock:
            _txn_owners.pop(conn_id, None)


_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_table_name(name: str) -> str:
    if not _TABLE_NAME_RE.match(name):
        raise ValueError(
            f"Invalid table name {name!r}: must match [A-Za-z_][A-Za-z0-9_]*"
        )
    return name


def _resolve_effective_driver(db_path: str) -> str:
    from iai_mcp.lillibrain.constants import DB_MAGIC  # noqa: PLC0415

    _SQLITE_MAGIC = b"SQLite format 3\x00"

    env_driver = os.environ.get("LILLI_STORAGE_DRIVER", DEFAULT_STORAGE_DRIVER).lower()

    try:
        with open(db_path, "rb") as fh:
            header = fh.read(len(DB_MAGIC))
    except OSError:
        header = b""

    if not header:
        return env_driver

    if header[:len(DB_MAGIC)] == DB_MAGIC:
        detected = "lilli"
    elif header[:len(_SQLITE_MAGIC)] == _SQLITE_MAGIC:
        detected = "stdlib"
    else:
        return env_driver

    if detected != env_driver:
        _log.info(
            "storage driver resolved from on-disk format: file=%s detected=%s "
            "env=%s — using detected (on-disk format is authoritative)",
            db_path,
            detected,
            env_driver,
        )
    return detected


def _open_storage_connection(
    db_path: str,
    *,
    embed_dim: int,
    cached_statements: int,
    driver: str | None = None,
):
    if driver is None:
        driver = _resolve_effective_driver(db_path)
    if driver == "lilli":
        from iai_mcp.lillibrain.connection import (  # noqa: PLC0415
            get_lilli_engine_conn,
            register_lilli_conn,
        )
        from iai_mcp_native import engine  # noqa: PLC0415

        # The borrower does not own the connection and must not close it (the owner —
        # the first opener — closes it).
        existing = get_lilli_engine_conn(db_path)
        if existing is not None:
            return existing, False

        _deadline = time.monotonic() + 2.0
        while True:
            try:
                conn = engine.Connection.open(db_path, embed_dim)
                break
            except errors.OperationalError as exc:
                if (
                    "store is locked" not in str(exc)
                    or time.monotonic() >= _deadline
                ):
                    raise
                time.sleep(0.05)
        register_lilli_conn(db_path, conn)
        return conn, True
    conn = _sqlite_stdlib.connect(
        db_path,
        check_same_thread=False,
        isolation_level=None,
        cached_statements=cached_statements,
    )
    return conn, True


class HippoDB:

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        crypto_key_provider: Callable[[], bytes] | None = None,
        access_mode: AccessMode = AccessMode.EXCLUSIVE,
        read_only: bool = False,
        persist_index: bool = True,
        _lock_timeout_override: float | None = None,
    ) -> None:
        from iai_mcp.hippo import _resolve_root, EMBED_DIM as _EMBED_DIM
        self._crypto_key_provider: Callable[[], bytes] | None = crypto_key_provider
        self._access_mode: AccessMode = access_mode
        self._read_only: bool = read_only
        self._persist_index: bool = persist_index

        root = _resolve_root(path)
        self._store_root: Path = root
        self._hippo_dir: Path = root / "hippo"
        self._hippo_dir.mkdir(parents=True, exist_ok=True)

        self._lock_path: Path = self._hippo_dir / ".lock"
        self._lock_key: str = str(self._lock_path.resolve())

        if access_mode is AccessMode.EXCLUSIVE:
            self._acquire_exclusive_lock()
        else:
            self._acquire_shared_lock(
                lock_timeout_override=_lock_timeout_override,
            )

        db_path = self._hippo_dir / "brain.sqlite3"
        self._db_path: str = str(db_path)
        _cached_stmts_raw = os.environ.get("IAI_MCP_SQLITE_CACHED_STATEMENTS", "128")
        try:
            _cached_stmts = max(0, int(_cached_stmts_raw))
        except ValueError:
            _cached_stmts = 128

        _env_dim = os.environ.get("IAI_MCP_EMBED_DIM")
        self._embed_dim: int = (
            int(_env_dim) if _env_dim and _env_dim.isdigit() else _EMBED_DIM
        )

        self._storage_driver: str = _resolve_effective_driver(self._db_path)
        self._conn, self._owns_conn = _open_storage_connection(
            self._db_path,
            embed_dim=self._embed_dim,
            cached_statements=_cached_stmts,
            driver=self._storage_driver,
        )
        if self._storage_driver == "lilli":
            self._conn = _MutationSignallingConn(
                self._conn,
                lambda _p=self._db_path: _mark_path_pools_stale(_p),
            )
        else:
            self._conn.row_factory = _sqlite_stdlib.Row
            self._conn = _MutationSignallingConn(self._conn, lambda: None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=2000")
        from iai_mcp.lillibrain.constants import (  # noqa: PLC0415
            MAIN_CACHE_KIB,
            resolve_cache_size_kib,
        )

        _cache_kib_int = resolve_cache_size_kib("IAI_MCP_SQLITE_CACHE_SIZE_KIB", MAIN_CACHE_KIB)
        self._conn.execute(f"PRAGMA cache_size=-{_cache_kib_int}")
        if read_only:
            self._conn.execute("PRAGMA query_only=ON")

        self._closed: bool = False
        self._hnsw_path: Path = self._hippo_dir / "records.hnsw"
        self._hnsw_tmp_path: Path = self._hippo_dir / "records.hnsw.tmp"
        self._hnsw_lock: threading.RLock = threading.RLock()
        self._conn_lock: threading.RLock = threading.RLock()
        self._rebuild_lock: threading.RLock = threading.RLock()
        self._ann_journal: "list[tuple[str, Any, int, str]] | None" = None
        if not read_only:
            self._ensure_tables()

        if not read_only:
            with self._conn_lock:
                meta_dim = self._conn.execute(
                    "SELECT value FROM _hippo_meta WHERE key = 'embed_dim'"
                ).fetchone()
            if meta_dim is not None:
                self._embed_dim = int(meta_dim[0])
        self._label_map: dict[str, int] = {}
        self._label_map_degraded: bool = False
        self._write_counter: int = 0
        self._reuse_collision_count: int = 0
        self._recency_reconcile: "Callable[[str], None] | None" = None
        self._recency_pending_feed: "Callable | None" = None
        self._corpus_count_invalidate: "Callable | None" = None
        self._corpus_count_adjust: "Callable | None" = None
        self._exact_index_feed: "Callable | None" = None

        self._ro_pool: "Any | None" = None
        if self._storage_driver == "lilli":
            from iai_mcp.hippo._ro_pool import RoConnPool as _RoConnPool
            self._ro_pool = _RoConnPool(self._db_path)
            _register_ro_pool(self._db_path, self._ro_pool)

        if read_only:
            self._hnsw: _vecindex.Index | None = None  # type: ignore[assignment]
            self._hnsw_standby: _vecindex.Index | None = None
            try:
                self._repopulate_label_map_from_sqlite()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "read-only label map repopulation failed on %s: %s",
                    self._db_path,
                    exc,
                )
                self._label_map_degraded = True
        else:
            self._repopulate_label_map_from_sqlite()
            self._initialize_hnsw_index()

        self._readonly_index_gap_logged: bool = False

    @property
    def storage_driver(self) -> str:
        return self._storage_driver

    def _debug_log_readonly_index_gap(self, conn: object) -> None:
        if self._readonly_index_gap_logged or not self._read_only:
            return
        counter = getattr(conn, "full_scan_count", None)
        if counter is None:
            return
        try:
            scans = counter()
        except Exception:  # noqa: BLE001
            return
        if scans > 0:
            self._readonly_index_gap_logged = True
            _log.debug(
                "read-only open served a vec_label lookup by full scan "
                "(records vec_label index absent from engine meta): a store "
                "upgraded on an older binary whose first post-upgrade open is "
                "read-only stays on the slow path until a read-write open "
                "persists the index. A read-write daemon boot heals it."
            )

    def _acquire_exclusive_lock(self) -> None:
        from iai_mcp.hippo import (
            HippoLockHeldError,
            _PROCESS_LOCKS,
            _PROCESS_LOCKS_SHARED,
            _PROCESS_LOCKS_GUARD,
        )
        with _PROCESS_LOCKS_GUARD:
            if self._lock_key in _PROCESS_LOCKS_SHARED:
                raise HippoLockHeldError(
                    self._lock_path,
                    "same-process-holds-SHARED",
                )
            held = _PROCESS_LOCKS.get(self._lock_key)
            if held is not None:
                base_fd, refcount = held
                self._lock_fd = os.dup(base_fd)
                _PROCESS_LOCKS[self._lock_key] = (base_fd, refcount + 1)
            else:
                base_fd = os.open(
                    str(self._lock_path),
                    os.O_CREAT | os.O_RDWR,
                    0o600,
                )
                os.chmod(str(self._lock_path), 0o600)
                try:
                    fcntl.flock(base_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    os.close(base_fd)
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        raise HippoLockHeldError(self._lock_path, "unknown") from exc
                    raise
                self._lock_fd = os.dup(base_fd)
                _PROCESS_LOCKS[self._lock_key] = (base_fd, 1)

    def _acquire_shared_lock(
        self,
        lock_timeout_override: float | None = None,
    ) -> None:
        from iai_mcp.hippo import (
            HippoLockHeldError,
            ConsolidationPendingError,
            _PROCESS_LOCKS,
            _PROCESS_LOCKS_SHARED,
            _PROCESS_LOCKS_GUARD,
            _SHARED_LOCK_TIMEOUT_S,
            _SHARED_RETRY_SLEEP_S,
            _SHARED_MAX_RETRIES,
            _consolidation_intent_is_stale,
        )
        _intent_path = self._hippo_dir / ".consolidation-pending"

        def _intent_blocks() -> bool:
            # An orphaned intent (PID dead / unreadable / past the time ceiling) is
            # left behind by a crashed daemon — a dead daemon must NEVER gate a
            # write, so self-heal by removing it and proceeding to acquire SH.
            if not _intent_path.exists():
                return False
            if _consolidation_intent_is_stale(_intent_path):
                try:
                    _intent_path.unlink()
                    _log.warning(
                        "hippo_shared_lock: removed orphaned consolidation "
                        "intent at %s (no live holder) — proceeding with "
                        "daemon-free acquisition",
                        _intent_path,
                    )
                except FileNotFoundError:
                    pass
                except OSError:
                    return True
                return False
            return True

        with _PROCESS_LOCKS_GUARD:
            if self._lock_key in _PROCESS_LOCKS:
                raise HippoLockHeldError(
                    self._lock_path,
                    "same-process-holds-EXCLUSIVE",
                )
            held_sh = _PROCESS_LOCKS_SHARED.get(self._lock_key)
            if held_sh is not None:
                base_fd, refcount = held_sh
                self._lock_fd = os.dup(base_fd)
                _PROCESS_LOCKS_SHARED[self._lock_key] = (base_fd, refcount + 1)
                return

            base_fd = os.open(
                str(self._lock_path),
                os.O_CREAT | os.O_RDWR,
                0o600,
            )
            os.chmod(str(self._lock_path), 0o600)

        _timeout = (
            lock_timeout_override
            if lock_timeout_override is not None
            else _SHARED_LOCK_TIMEOUT_S
        )
        deadline = time.monotonic() + _timeout
        acquired = False
        for _ in range(_SHARED_MAX_RETRIES + 1):
            if _intent_blocks():
                if time.monotonic() >= deadline:
                    break
                time.sleep(_SHARED_RETRY_SLEEP_S)
                continue

            try:
                fcntl.flock(base_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(_SHARED_RETRY_SLEEP_S)
                    continue
                os.close(base_fd)
                raise

            if _intent_blocks():
                fcntl.flock(base_fd, fcntl.LOCK_UN)
                if time.monotonic() >= deadline:
                    break
                time.sleep(_SHARED_RETRY_SLEEP_S)
                continue

            acquired = True
            break

        if not acquired:
            os.close(base_fd)
            raise ConsolidationPendingError(self._lock_path)

        with _PROCESS_LOCKS_GUARD:
            held_sh = _PROCESS_LOCKS_SHARED.get(self._lock_key)
            if held_sh is not None:
                fcntl.flock(base_fd, fcntl.LOCK_UN)
                os.close(base_fd)
                base_fd2, refcount2 = held_sh
                self._lock_fd = os.dup(base_fd2)
                _PROCESS_LOCKS_SHARED[self._lock_key] = (base_fd2, refcount2 + 1)
            else:
                self._lock_fd = os.dup(base_fd)
                _PROCESS_LOCKS_SHARED[self._lock_key] = (base_fd, 1)


    def downgrade_to_shared(self) -> None:
        from iai_mcp.hippo import (
            _PROCESS_LOCKS,
            _PROCESS_LOCKS_SHARED,
            _PROCESS_LOCKS_GUARD,
        )
        _intent_path = self._hippo_dir / ".consolidation-pending"

        with _PROCESS_LOCKS_GUARD:
            if self._access_mode is not AccessMode.EXCLUSIVE:
                return
            held = _PROCESS_LOCKS.get(self._lock_key)
            if held is None:
                return
            base_fd, refcount = held
            if fcntl.SHARED_IS_EXCLUSIVE:
                pass
            else:
                try:
                    fcntl.flock(base_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except OSError as exc:
                    _log.warning(
                        "shared-lock demote failed on %s; staying exclusive: %s",
                        self._db_path,
                        exc,
                    )
                    return
            del _PROCESS_LOCKS[self._lock_key]
            _PROCESS_LOCKS_SHARED[self._lock_key] = (base_fd, refcount)
        self._access_mode = AccessMode.SHARED

        try:
            _intent_path.unlink()
        except FileNotFoundError:
            pass

    def escalate_to_exclusive(self, intent_budget_ms: int = 4000) -> None:
        from iai_mcp.hippo import (
            HippoLockHeldError,
            _PROCESS_LOCKS,
            _PROCESS_LOCKS_SHARED,
            _PROCESS_LOCKS_GUARD,
        )
        _intent_path = self._hippo_dir / ".consolidation-pending"

        _intent_payload = f"{os.getpid()}\n{time.time()}\n".encode()
        _intent_tmp = self._hippo_dir / f".consolidation-pending.tmp.{os.getpid()}"
        try:
            fd = os.open(str(_intent_tmp), os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
            try:
                os.write(fd, _intent_payload)
            finally:
                os.close(fd)
            os.replace(str(_intent_tmp), str(_intent_path))
        except OSError:
            try:
                _intent_tmp.unlink()
            except OSError:
                pass

        if self._access_mode is AccessMode.EXCLUSIVE:
            return

        with _PROCESS_LOCKS_GUARD:
            held = _PROCESS_LOCKS_SHARED.get(self._lock_key)
        if held is None:
            base_fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        else:
            base_fd, _ = held

        deadline = time.monotonic() + intent_budget_ms / 1000.0
        acquired = False
        if held is not None and fcntl.SHARED_IS_EXCLUSIVE:
            acquired = True
        while not acquired and time.monotonic() < deadline:
            try:
                fcntl.flock(base_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    time.sleep(0.040)
                    continue
                raise

        if not acquired:
            if held is None:
                os.close(base_fd)
            raise HippoLockHeldError(self._lock_path, "escalate_timeout")

        with _PROCESS_LOCKS_GUARD:
            if held is not None:
                _, refcount = held
                del _PROCESS_LOCKS_SHARED[self._lock_key]
            else:
                refcount = 1
                self._lock_fd = os.dup(base_fd)
            _PROCESS_LOCKS[self._lock_key] = (base_fd, refcount)
        self._access_mode = AccessMode.EXCLUSIVE


    def _initialize_hnsw_index(self) -> None:
        from iai_mcp.hippo import (
            HNSW_INITIAL_CAPACITY,
            HNSW_EF_CONSTRUCTION,
            HNSW_M,
            HNSW_EF,
            RECALL_INDEX_EF,
            HippoIntegrityError,
        )
        with self._conn_lock:
            _sqlite_count_row = self._conn.execute(
                "SELECT COUNT(*) FROM records"
                " WHERE tombstoned_at IS NULL"
                " AND COALESCE(embedding_pending, 0) = 0"
            ).fetchone()
        if _sqlite_count_row is None:
            raise HippoIntegrityError(
                "_initialize_hnsw_index: SELECT COUNT(*) returned no row — "
                "connection may be in an error state"
            )
        sqlite_count = _sqlite_count_row[0]
        cap = max(HNSW_INITIAL_CAPACITY, sqlite_count * 2)

        loaded = False

        for candidate in (self._hnsw_tmp_path, self._hnsw_path):
            if candidate.exists():
                try:
                    idx = _vecindex.Index(space="cosine", dim=self._embed_dim)
                    idx.load_index(str(candidate), max_elements=cap, allow_replace_deleted=True)
                    idx.set_ef(max(HNSW_EF, RECALL_INDEX_EF))
                    idx.set_num_threads(1)
                    self._hnsw: _vecindex.Index = idx
                    loaded = True
                    break
                except Exception as exc:  # noqa: BLE001
                    _log.warning("Failed to load vector index from %s: %s", candidate, exc)

        if not loaded:
            self._hnsw = _vecindex.Index(space="cosine", dim=self._embed_dim)
            self._hnsw.init_index(
                max_elements=cap,
                ef_construction=HNSW_EF_CONSTRUCTION,
                M=HNSW_M,
                allow_replace_deleted=True,
            )
            self._hnsw.set_ef(max(HNSW_EF, RECALL_INDEX_EF))
            self._hnsw.set_num_threads(1)
            if sqlite_count > 0:
                _log.info(
                    "No valid vector-index file found; rebuilding from %d SQLite records",
                    sqlite_count,
                )
                self._rebuild_index_from_sqlite()
                self._allocate_standby_index(cap)
                return

        active_label_count = len(self._label_map)
        hnsw_loaded_count = self._hnsw.get_current_count()
        vectors_match = self._loaded_hnsw_matches_sqlite_sample()
        if (
            active_label_count != sqlite_count
            or hnsw_loaded_count != sqlite_count
            or not vectors_match
        ):
            _log.info(
                "Boot integrity check: labels=%d hnsw=%d sqlite=%d "
                "vectors_match=%s — rebuilding",
                active_label_count,
                hnsw_loaded_count,
                sqlite_count,
                vectors_match,
            )
            self._rebuild_index_from_sqlite()

        self._allocate_standby_index(cap)

    def _loaded_hnsw_matches_sqlite_sample(self) -> bool:
        with self._conn_lock:
            rows = self._conn.execute(
                "SELECT vec_label, embedding FROM records"
                " WHERE tombstoned_at IS NULL"
                " AND COALESCE(embedding_pending, 0) = 0"
                " ORDER BY vec_label LIMIT 3"
            ).fetchall()
            rows += self._conn.execute(
                "SELECT vec_label, embedding FROM records"
                " WHERE tombstoned_at IS NULL"
                " AND COALESCE(embedding_pending, 0) = 0"
                " ORDER BY vec_label DESC LIMIT 3"
            ).fetchall()
        try:
            for row in rows:
                stored = np.frombuffer(row["embedding"], dtype=np.float32)
                indexed = self._hnsw.get_items([int(row["vec_label"])])[0]
                norm = float(np.linalg.norm(stored))
                expected = stored if norm == 0.0 else stored / norm
                if indexed.shape != expected.shape or not np.allclose(
                    indexed,
                    expected,
                    rtol=1e-4,
                    atol=1e-5,
                ):
                    return False
        except (RuntimeError, ValueError, IndexError):
            return False
        return True

    def _allocate_standby_index(self, cap: int) -> None:
        from iai_mcp.hippo import (
            HNSW_EF_CONSTRUCTION,
            HNSW_M,
            HNSW_EF,
            RECALL_INDEX_EF,
        )
        standby = _vecindex.Index(space="cosine", dim=self._embed_dim)
        standby.init_index(
            max_elements=cap,
            ef_construction=HNSW_EF_CONSTRUCTION,
            M=HNSW_M,
            allow_replace_deleted=True,
        )
        standby.set_ef(max(HNSW_EF, RECALL_INDEX_EF))
        standby.set_num_threads(1)
        self._hnsw_standby: _vecindex.Index | None = standby

    def _load_label_map_from_sqlite(self) -> "dict[str, int]":
        _lock = getattr(self, "_conn_lock", None)
        if _lock is not None:
            with _lock:
                rows = self._conn.execute(
                    "SELECT id, vec_label FROM records"
                    " WHERE tombstoned_at IS NULL"
                    " AND COALESCE(embedding_pending, 0) = 0"
                ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id, vec_label FROM records"
                " WHERE tombstoned_at IS NULL"
                " AND COALESCE(embedding_pending, 0) = 0"
            ).fetchall()
        from iai_mcp.hippo import HippoIntegrityError  # noqa: PLC0415

        label_map: dict[str, int] = {}
        for row in rows:
            label = row["vec_label"]
            if label is None:
                raise HippoIntegrityError(
                    f"records row {row['id']!r} has NULL vec_label; the "
                    "records table lost its INTEGER PRIMARY KEY alias — "
                    "reopen the store to heal, and report the writer"
                )
            label_map[row["id"]] = int(label)
        return label_map

    def _repopulate_label_map_from_sqlite(self) -> None:
        fresh = self._load_label_map_from_sqlite()
        self._label_map.clear()
        self._label_map.update(fresh)

    def _rebuild_index_from_sqlite(self) -> dict:
        with self._rebuild_lock:
            try:
                return self._rebuild_index_impl()
            finally:
                with self._hnsw_lock:
                    self._ann_journal = None

    def _rebuild_index_impl(self) -> dict:
        from iai_mcp.hippo import (
            HNSW_INITIAL_CAPACITY,
            HNSW_EF_CONSTRUCTION,
            HNSW_M,
            HNSW_EF,
            RECALL_INDEX_EF,
        )
        with self._hnsw_lock:
            self._ann_journal = []
        with self._conn_lock:
            rows = self._conn.execute(
                "SELECT vec_label, embedding FROM records"
                " WHERE tombstoned_at IS NULL"
                " AND COALESCE(embedding_pending, 0) = 0"
                " ORDER BY vec_label"
            ).fetchall()

        n = len(rows)
        cap = max(HNSW_INITIAL_CAPACITY, n * 2)

        vecs = None
        labels = None
        if n > 0:
            vecs = np.stack([
                np.frombuffer(row["embedding"], dtype=np.float32) for row in rows
            ])
            labels = np.array([int(row["vec_label"]) for row in rows], dtype=np.int64)

        if getattr(self, "_hnsw_standby", None) is None:
            self._hnsw = _vecindex.Index(space="cosine", dim=self._embed_dim)
            self._hnsw.init_index(
                max_elements=cap,
                ef_construction=HNSW_EF_CONSTRUCTION,
                M=HNSW_M,
                allow_replace_deleted=True,
            )
            self._hnsw.set_ef(max(HNSW_EF, RECALL_INDEX_EF))
            self._hnsw.set_num_threads(1)
            if n > 0:
                self._hnsw.add_items(vecs, labels)
            self._save_index_atomic()
            self._repopulate_label_map_from_sqlite()
            return {"action": "rebuild", "rebuilt_count": n}

        standby = self._hnsw_standby
        self._refill_index_in_place(standby, vecs, labels)

        commit_buffer = standby
        if n > 0 and not self._standby_has_all_labels(standby, labels):
            _log.warning(
                "ANN reuse-path rebuild dropped live records (expected %d labels);"
                " falling back to a fresh-allocation rebuild",
                n,
            )
            self._reuse_collision_count += 1
            commit_buffer = self._build_fresh_index(cap, vecs, labels)

        new_label_map = self._load_label_map_from_sqlite()
        self._save_index_atomic(index=commit_buffer)

        with self._hnsw_lock:
            journal = self._ann_journal
            self._ann_journal = None
            if journal:
                self._apply_ann_journal(commit_buffer, journal, new_label_map)
            if commit_buffer is standby:
                self._hnsw, self._hnsw_standby = self._hnsw_standby, self._hnsw
            else:
                self._hnsw, self._hnsw_standby = commit_buffer, self._hnsw
            self._label_map = new_label_map

        return {
            "action": "rebuild",
            "rebuilt_count": n,
            "reuse_collisions_total": self._reuse_collision_count,
        }

    @staticmethod
    def _refill_index_in_place(
        index: "_vecindex.Index", vecs: "np.ndarray | None", labels: "np.ndarray | None"
    ) -> None:
        incoming: "dict[int, int]" = (
            {int(l): i for i, l in enumerate(labels)} if labels is not None else {}
        )
        in_lookup = {int(x) for x in index.get_ids_list()}
        for stale in in_lookup - set(incoming):
            try:
                index.mark_deleted(stale)
            except RuntimeError:
                pass
        survivors = [l for l in incoming if l in in_lookup]
        for l in survivors:
            try:
                index.unmark_deleted(l)
            except RuntimeError:
                pass
        if survivors:
            index.add_items(
                vecs[[incoming[l] for l in survivors]],
                np.array(survivors, dtype=np.int64),
            )
        new = [l for l in incoming if l not in in_lookup]
        if new:
            needed = index.get_current_count() + len(new)
            if needed > index.get_max_elements():
                index.resize_index(max(needed * 2, 16))
            index.add_items(
                vecs[[incoming[l] for l in new]],
                np.array(new, dtype=np.int64),
                replace_deleted=True,
            )

    def _apply_ann_journal(
        self,
        buffer: "_vecindex.Index",
        entries: "list[tuple[str, Any, int, str]]",
        label_map: "dict[str, int] | None" = None,
    ) -> None:
        for op, vec, label, rid in entries:
            if op == "add":
                try:
                    buffer.unmark_deleted(label)
                except RuntimeError:
                    pass
                try:
                    needed = buffer.get_current_count() + 1
                    if needed > buffer.get_max_elements():
                        buffer.resize_index(max(needed * 2, 16))
                    buffer.add_items(vec, np.array([label], dtype=np.int64))
                except RuntimeError as exc:
                    _log.warning(
                        "ANN journal replay: add of label %d failed: %s", label, exc
                    )
                    continue
                if label_map is not None and rid:
                    label_map[rid] = int(label)
            else:
                try:
                    buffer.mark_deleted(label)
                except RuntimeError:
                    pass
                if label_map is not None and rid:
                    label_map.pop(rid, None)

    @staticmethod
    def _standby_has_all_labels(index: "_vecindex.Index", labels: np.ndarray) -> bool:
        try:
            if index.get_current_count() < len(labels):
                return False
            index.get_items(labels.tolist())
        except RuntimeError:
            return False
        return True

    def _build_fresh_index(
        self, cap: int, vecs: np.ndarray, labels: np.ndarray
    ) -> "_vecindex.Index":
        from iai_mcp.hippo import (
            HNSW_EF_CONSTRUCTION,
            HNSW_M,
            HNSW_EF,
            RECALL_INDEX_EF,
        )
        fresh = _vecindex.Index(space="cosine", dim=self._embed_dim)
        fresh.init_index(
            max_elements=cap,
            ef_construction=HNSW_EF_CONSTRUCTION,
            M=HNSW_M,
            allow_replace_deleted=True,
        )
        fresh.set_ef(max(HNSW_EF, RECALL_INDEX_EF))
        fresh.set_num_threads(1)
        fresh.add_items(vecs, labels)
        return fresh

    def _save_index_atomic(self, index: "_vecindex.Index | None" = None) -> None:
        if not self._persist_index:
            _log.debug("hnsw index save skipped: non-persisting handle")
            return
        import tempfile as _tempfile

        target = index if index is not None else self._hnsw
        tmp_name: "str | None" = None
        try:
            fd, tmp_name = _tempfile.mkstemp(
                dir=str(self._hnsw_path.parent),
                prefix=self._hnsw_path.name + ".",
                suffix=".tmp",
            )
            os.close(fd)
            target.save_index(tmp_name)
            os.replace(tmp_name, self._hnsw_path)
            tmp_name = None
        except OSError as exc:
            _log.warning("vector index save failed: %s", exc)
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def _maybe_resize(self) -> None:
        from iai_mcp.hippo import HNSW_RESIZE_HEADROOM
        current = self._hnsw.get_current_count()
        max_el = self._hnsw.get_max_elements()
        if max_el > 0 and current > HNSW_RESIZE_HEADROOM * max_el:
            self._hnsw.resize_index(max_el * 2)

    def register_recency_reconcile(self, cb: "Callable[[str], None]") -> None:
        self._recency_reconcile = cb

    def register_recency_pending_feed(self, cb: "Callable") -> None:
        self._recency_pending_feed = cb

    def register_corpus_count_invalidate(self, cb: "Callable") -> None:
        self._corpus_count_invalidate = cb

    def register_corpus_count_adjust(self, cb: "Callable") -> None:
        self._corpus_count_adjust = cb

    def mark_ro_pool_stale(self) -> None:
        pool = getattr(self, "_ro_pool", None)
        if pool is None:
            return
        try:
            pool.mark_stale()
        except Exception as exc:  # noqa: BLE001
            _log.debug("mark_ro_pool_stale failed: %s", exc)

    @contextlib.contextmanager
    def ro_conn(self):
        pool = getattr(self, "_ro_pool", None)
        borrowed = None
        if pool is not None and not _ro_pool_off():
            try:
                borrowed = pool.borrow()
            except Exception as exc:  # noqa: BLE001
                _log.debug("ro_conn: pool borrow failed, falling back to writer conn: %s", exc)
                try:
                    pool.writer_fallback_count += 1
                except Exception:  # noqa: BLE001
                    pass
                borrowed = None
        if borrowed is not None:
            with borrowed as conn:
                yield conn
            return
        with self._conn_lock:
            yield self._conn

    def register_exact_index_feed(self, cb: "Callable") -> None:
        self._exact_index_feed = cb

    def insert_pending_row(
        self,
        *,
        record_id: str,
        tier: str,
        literal_surface: str,
        tags_json: str,
        provenance_json: str,
        created_at: str,
        updated_at: str,
        directive: bool = False,
    ) -> None:
        import struct as _struct
        zero_blob = _struct.pack(f"<{self._embed_dim}f", *([0.0] * self._embed_dim))
        _plaintext_surface = literal_surface
        _plaintext_provenance = provenance_json
        literal_surface = self._encrypt_for_uuid(record_id, literal_surface)
        provenance_json = self._encrypt_for_uuid(record_id, provenance_json)
        import json as _json
        _pending_role: str | None = None
        try:
            _tags_list = _json.loads(tags_json) if tags_json else []
            for _t in (_tags_list or []):
                if isinstance(_t, str) and _t.startswith("role:"):
                    _pending_role = _t[len("role:"):]
                    break
        except Exception:  # noqa: BLE001
            pass

        from iai_mcp.hippo._table import _upsert_record_tags
        with self._conn_lock, _txn(self._conn):
            self._conn.execute(
                "INSERT INTO records"
                " (id, tier, literal_surface, aaak_index, embedding, embedding_pending,"
                "  provenance_json, created_at, updated_at, tags_json,"
                "  community_id, detail_level, centrality, stability, difficulty,"
                "  pinned, never_decay, never_merge, s5_trust_score,"
                "  schema_version, language,"
                "  hv_tier, structure_hv_payload, role, live, directive)"
                " VALUES (?, ?, ?, '', ?, 1, ?, ?, ?, ?, '', 1, 0.0, 0.0, 0.0,"
                "  0, 0, 0, 0.5, 1, 'en', 'bsc', x'', ?, 1, ?)",
                (
                    record_id,
                    tier,
                    literal_surface,
                    zero_blob,
                    provenance_json,
                    created_at,
                    updated_at,
                    tags_json,
                    _pending_role,
                    1 if directive else 0,
                ),
            )
            _upsert_record_tags(self._conn, record_id, tags_json)

        # Hook isolation: any failure must not disrupt the insert.
        _rfeed = self._recency_pending_feed
        if _rfeed is not None:
            try:
                _rfeed(
                    record_id=record_id,
                    literal_surface=_plaintext_surface,
                    tags_json=tags_json,
                    provenance_json=_plaintext_provenance,
                    created_at=created_at,
                    tier=tier,
                )
            except Exception as _exc:  # noqa: BLE001
                _log.debug(
                    "recency_pending_feed callback failed id=%s: %s", record_id, _exc
                )

        _cca = self._corpus_count_adjust
        if _cca is not None:
            try:
                _cca("pending", 1)
            except Exception as _exc:  # noqa: BLE001
                _log.debug(
                    "corpus_count_adjust callback failed (pending) id=%s: %s",
                    record_id,
                    _exc,
                )
        else:
            _cci = self._corpus_count_invalidate
            if _cci is not None:
                try:
                    _cci("pending")
                except Exception as _exc:  # noqa: BLE001
                    _log.debug(
                        "corpus_count_invalidate callback failed (pending) id=%s: %s",
                        record_id,
                        _exc,
                    )
        self.mark_ro_pool_stale()

    def has_pending_rows(self) -> bool:
        with self._conn_lock:
            row = self._conn.execute(
                "SELECT 1 FROM records WHERE COALESCE(embedding_pending, 0) = 1"
                " AND tombstoned_at IS NULL LIMIT 1"
            ).fetchone()
        return row is not None

    def reembed_pending_rows(
        self,
        embedder: Any,
        *,
        batch_size: int = 0,
        rss_soft_cap_bytes: int = 0,
    ) -> int:
        with self._conn_lock:
            ids = [
                r["id"]
                for r in self._conn.execute(
                    "SELECT id FROM records"
                    " WHERE COALESCE(embedding_pending, 0) = 1"
                    " AND tombstoned_at IS NULL"
                    " ORDER BY rowid"
                ).fetchall()
            ]
        if not ids:
            return 0
        written, _ = self._reembed_write_ids(
            ids,
            embedder,
            batch_size=batch_size,
            rss_soft_cap_bytes=rss_soft_cap_bytes,
            count_transition=True,
        )
        return written

    def _reembed_write_ids(
        self,
        ids: list[str],
        embedder: Any,
        *,
        batch_size: int = 0,
        rss_soft_cap_bytes: int = 0,
        count_transition: bool = True,
    ) -> tuple[int, int]:
        import struct as _struct

        if not ids:
            return 0, -1

        window = batch_size if batch_size and batch_size > 0 else len(ids)
        # The hard ceiling (fraction of physical memory) backstops the float — a
        # creeping baseline must not carry the "cap" toward an OS memory kill.
        soft_cap = rss_soft_cap_bytes if rss_soft_cap_bytes and rss_soft_cap_bytes > 0 else 0
        if soft_cap > 0:
            rss_start = self._reembed_rss_bytes()
            if rss_start > 0:
                soft_cap = max(soft_cap, rss_start + REEMBED_RSS_GROWTH_BUDGET_BYTES)
            hard_ceiling = _reembed_rss_hard_ceiling()
            if hard_ceiling > 0:
                soft_cap = min(soft_cap, hard_ceiling)
        bounded = bool(batch_size and batch_size > 0)

        count = 0
        last_attempted = -1
        for start in range(0, len(ids), window):
            if soft_cap > 0 and start > 0:
                rss_now = self._reembed_rss_bytes()
                if rss_now > soft_cap:
                    _log.info(
                        "reembed_pending_rows: rss soft cap hit (rss=%d > cap=%d),"
                        " %d rows left pending",
                        rss_now,
                        soft_cap,
                        len(ids) - start,
                    )
                    break

            window_ids = ids[start:start + window]
            placeholders = ", ".join("?" for _ in window_ids)
            with self._conn_lock:
                surface_rows = self._conn.execute(
                    "SELECT id, literal_surface FROM records"
                    f" WHERE id IN ({placeholders})",  # nosemgrep: sql-injection
                    tuple(window_ids),
                ).fetchall()
            surfaces = {r["id"]: (r["literal_surface"] or "") for r in surface_rows}

            embedded: list[tuple[bytes, str]] = []
            vecs: dict[str, list[float]] = {}
            for rid in window_ids:
                if rid not in surfaces:
                    continue
                try:
                    surface = self._decrypt_record_field(
                        rid, "literal_surface", surfaces[rid]
                    )
                except Exception as exc:  # noqa: BLE001
                    _log.warning(
                        "reembed_pending_rows: decrypt failed for id=%s: %s", rid, exc
                    )
                    continue
                if not (surface or "").strip():
                    continue
                try:
                    vec = list(embedder.embed(surface))
                except Exception as exc:  # noqa: BLE001
                    _log.warning(
                        "reembed_pending_rows: embed failed for id=%s: %s", rid, exc
                    )
                    continue
                embedded.append((_struct.pack(f"<{len(vec)}f", *vec), rid))
                vecs[rid] = vec

            window_count = len(embedded)
            if window_count > 0:
                with self._conn_lock:
                    self._conn.executemany(
                        "UPDATE records SET embedding = ?, embedding_pending = 0"
                        " WHERE id = ?",
                        embedded,
                    )
                    self._conn.commit()
                count += window_count

            for _blob, rid in embedded:
                _rr = self._recency_reconcile
                if _rr is not None:
                    try:
                        _rr(str(rid))
                    except Exception as _exc:  # noqa: BLE001
                        _log.debug(
                            "recency_reconcile callback failed id=%s: %s", rid, _exc
                        )
                try:
                    self._ann_add_flipped_row(str(rid), vecs[rid])
                except Exception as _exc:  # noqa: BLE001
                    _log.debug(
                        "ann incremental add failed id=%s: %s", rid, _exc
                    )
                _xf = self._exact_index_feed
                if _xf is not None:
                    try:
                        _xf(str(rid), vecs[rid])
                    except Exception as _exc:  # noqa: BLE001
                        _log.debug(
                            "exact_index_feed callback failed id=%s: %s", rid, _exc
                        )
                if count_transition:
                    _cca = self._corpus_count_adjust
                    if _cca is not None:
                        try:
                            _cca("active", 1)
                            _cca("pending", -1)
                        except Exception as _exc:  # noqa: BLE001
                            _log.debug(
                                "corpus_count_adjust callback failed (active,pending)"
                                " id=%s: %s",
                                rid,
                                _exc,
                            )
                    else:
                        _cci = self._corpus_count_invalidate
                        if _cci is not None:
                            try:
                                _cci("active", "pending")
                            except Exception as _exc:  # noqa: BLE001
                                _log.debug(
                                    "corpus_count_invalidate callback failed (active,pending)"
                                    " id=%s: %s",
                                    rid,
                                    _exc,
                                )
            if window_count > 0:
                self.mark_ro_pool_stale()

            if bounded and window_count > 0:
                self._reembed_window_relief()

            last_attempted = start + len(window_ids) - 1

        return count, last_attempted

    @staticmethod
    def _reembed_rss_bytes() -> int:
        try:
            import psutil

            return int(psutil.Process().memory_info().rss)
        except Exception:  # noqa: BLE001
            return 0

    @staticmethod
    def _reembed_window_relief() -> None:
        try:
            from iai_mcp.lilli.cycle.sleep_pipeline._memory_relief import (
                _step_memory_relief,
            )

            _step_memory_relief(label="reembed_pending")
        except Exception as exc:  # noqa: BLE001
            _log.debug("reembed_pending_rows: window relief failed: %s", exc)

    def _embed_integrity_cursor_path(self) -> Path:
        return self._store_root / EMBED_INTEGRITY_CURSOR_FILE

    def _load_embed_integrity_cursor(self) -> dict:
        try:
            with open(
                self._embed_integrity_cursor_path(), "r", encoding="utf-8"
            ) as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    def _save_embed_integrity_cursor(
        self,
        zero_scan_last_id: str,
        sample_last_id: str,
        sample_sweeps_completed: int,
        zero_writeback_faults: int = 0,
        sample_writeback_faults: int = 0,
    ) -> None:
        path = self._embed_integrity_cursor_path()
        payload = {
            "zero_scan_last_id": zero_scan_last_id,
            "sample_last_id": sample_last_id,
            "sample_sweeps_completed": int(sample_sweeps_completed),
            "zero_writeback_faults": int(zero_writeback_faults),
            "sample_writeback_faults": int(sample_writeback_faults),
        }
        directory = str(path.parent) or "."
        fd, tmp = tempfile.mkstemp(prefix=".embed-integrity-cursor.", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, str(path))
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def selfheal_degraded_embeddings(
        self,
        embedder: Any,
        *,
        zero_scan_batch: int = 0,
        sample_size: int = 0,
        cosine_floor: float | None = None,
        mass_mismatch_fraction: float | None = None,
        batch_size: int = 0,
        rss_soft_cap_bytes: int = 0,
        embedder_for_zero_lane: Any = None,
        interrupt_check: Callable[[], bool] | None = None,
    ) -> dict:
        import numpy as _np

        zero_scan_batch = (
            zero_scan_batch if zero_scan_batch and zero_scan_batch > 0
            else _embed_integrity_zero_scan_batch()
        )
        sample_size = (
            sample_size if sample_size and sample_size > 0
            else _embed_integrity_sample_size()
        )
        floor = (
            cosine_floor if cosine_floor is not None
            else _embed_integrity_cosine_floor()
        )
        mm_fraction = (
            mass_mismatch_fraction if mass_mismatch_fraction is not None
            else _embed_integrity_mass_mismatch_fraction()
        )
        bs = batch_size if batch_size and batch_size > 0 else _reembed_batch_size()
        rss = (
            rss_soft_cap_bytes if rss_soft_cap_bytes and rss_soft_cap_bytes > 0
            else _reembed_rss_soft_cap()
        )

        cursor = self._load_embed_integrity_cursor()
        zero_last = str(cursor.get("zero_scan_last_id", "") or "")
        sample_last = str(cursor.get("sample_last_id", "") or "")
        sweeps = int(cursor.get("sample_sweeps_completed", 0) or 0)
        zero_faults = int(cursor.get("zero_writeback_faults", 0) or 0)
        sample_faults = int(cursor.get("sample_writeback_faults", 0) or 0)

        result: dict = {
            "zero_found": 0,
            "zero_healed": 0,
            "sample_scanned": 0,
            "sample_flagged": 0,
            "sample_healed": 0,
            "mass_mismatch_detected": False,
            "flagged_fraction": 0.0,
            "low_sample": False,
            "cursor_wrapped_a": False,
            "cursor_wrapped_b": False,
            "zero_lane_embedder_unavailable": embedder_for_zero_lane is None,
            "sample_lane_skipped": embedder is None,
            "sample_lane_deferred": False,
        }
        new_zero_last = zero_last
        new_sample_last = sample_last

        def _decode_vec(blob):
            if isinstance(blob, (bytes, bytearray, memoryview)):
                return _np.frombuffer(blob, dtype=_np.float32)
            return _np.asarray(
                list(blob) if blob is not None else [], dtype=_np.float32
            )

        try:
            with self._conn_lock:
                rows_a = self._conn.execute(
                    "SELECT id, embedding FROM records"
                    " WHERE tombstoned_at IS NULL"
                    "   AND COALESCE(embedding_pending, 0) = 0"
                    "   AND id > ?"
                    " ORDER BY id LIMIT ?",
                    (zero_last, int(zero_scan_batch)),
                ).fetchall()
        except Exception as exc:  # noqa: BLE001
            _log.warning("selfheal zero-scan query failed: %s", exc)
            rows_a = []

        result["cursor_wrapped_a"] = len(rows_a) < zero_scan_batch
        scan_a_last = zero_last
        zero_flagged: list[str] = []
        for r in rows_a:
            rid = r["id"]
            scan_a_last = rid
            try:
                vec = _decode_vec(r["embedding"])
            except Exception:  # noqa: BLE001
                continue
            if vec.size == 0 or not bool(_np.any(vec)):
                result["zero_found"] += 1
                zero_flagged.append(rid)

        can_advance_a = True
        new_zero_faults = 0
        if zero_flagged:
            if embedder_for_zero_lane is None:
                can_advance_a = False
                new_zero_faults = zero_faults
            else:
                writeback_failed = False
                try:
                    written_a, last_idx_a = self._reembed_write_ids(
                        zero_flagged, embedder_for_zero_lane,
                        batch_size=bs, rss_soft_cap_bytes=rss,
                        count_transition=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    _log.warning("selfheal zero-lane write-back failed: %s", exc)
                    written_a, last_idx_a = 0, -1
                    writeback_failed = True
                result["zero_healed"] = written_a
                if writeback_failed:
                    new_zero_faults = zero_faults + 1
                    if new_zero_faults >= EMBED_INTEGRITY_MAX_WRITEBACK_RETRIES:
                        _log.warning(
                            "selfheal zero-lane write-back failed %d cycles at the"
                            " same window; advancing past it (rows stay"
                            " recoverable from literal_surface)",
                            new_zero_faults,
                        )
                        can_advance_a = True
                        new_zero_faults = 0
                    else:
                        can_advance_a = False
                else:
                    can_advance_a = last_idx_a >= len(zero_flagged) - 1

        if can_advance_a:
            new_zero_last = "" if result["cursor_wrapped_a"] else scan_a_last

        def _foreground_waiting() -> bool:
            if interrupt_check is None:
                return False
            try:
                return bool(interrupt_check())
            except Exception:  # noqa: BLE001
                return False

        new_sample_faults = sample_faults
        if embedder is None:
            result["sample_lane_skipped"] = True
        elif _foreground_waiting():
            result["sample_lane_deferred"] = True
        else:
            advance_b, scan_b_last, new_sample_faults = self._selfheal_drift_lane(
                embedder, floor, mm_fraction, bs, rss, sample_size,
                sample_last, sample_faults, result, _decode_vec,
                _foreground_waiting,
            )
            if advance_b:
                if result["cursor_wrapped_b"]:
                    new_sample_last = ""
                    sweeps += 1
                else:
                    new_sample_last = scan_b_last

        try:
            self._save_embed_integrity_cursor(
                new_zero_last, new_sample_last, sweeps,
                zero_writeback_faults=new_zero_faults,
                sample_writeback_faults=new_sample_faults,
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("selfheal cursor save failed: %s", exc)

        return result

    def _selfheal_drift_lane(
        self, embedder, floor, mm_fraction, bs, rss, sample_size,
        sample_last, sample_faults, result: dict, decode_vec,
        foreground_waiting,
    ) -> tuple[bool, str, int]:
        import numpy as _np
        from iai_mcp.write import cosine as _cosine

        try:
            with self._conn_lock:
                rows_b = self._conn.execute(
                    "SELECT id, literal_surface, embedding FROM records"
                    " WHERE tombstoned_at IS NULL"
                    "   AND COALESCE(embedding_pending, 0) = 0"
                    "   AND id > ?"
                    " ORDER BY id LIMIT ?",
                    (sample_last, int(sample_size)),
                ).fetchall()
        except Exception as exc:  # noqa: BLE001
            _log.warning("selfheal drift-sample query failed: %s", exc)
            rows_b = []

        result["cursor_wrapped_b"] = len(rows_b) < sample_size
        scan_b_last = sample_last
        compared = 0
        examined = 0
        flagged_ids: list[str] = []
        for idx, r in enumerate(rows_b):
            if idx and idx % 32 == 0 and foreground_waiting():
                result["sample_scanned"] = examined
                result["sample_lane_deferred"] = True
                return False, sample_last, sample_faults
            examined += 1
            rid = r["id"]
            scan_b_last = rid
            raw = r["literal_surface"] or ""
            try:
                surface = self._decrypt_record_field(rid, "literal_surface", raw)
            except Exception:  # noqa: BLE001
                continue
            if not (surface or "").strip():
                continue
            try:
                stored = decode_vec(r["embedding"])
            except Exception:  # noqa: BLE001
                continue
            if stored.size == 0 or not bool(_np.any(stored)):
                continue
            try:
                fresh = list(embedder.embed(surface))
            except Exception:  # noqa: BLE001
                continue
            compared += 1
            try:
                cos = _cosine(fresh, stored.tolist())
            except Exception:  # noqa: BLE001
                continue
            if cos < floor:
                flagged_ids.append(rid)

        result["sample_scanned"] = examined
        result["sample_flagged"] = len(flagged_ids)
        if compared > 0:
            result["flagged_fraction"] = len(flagged_ids) / compared

        breaker = (
            len(flagged_ids) > 0 and result["flagged_fraction"] > mm_fraction
        )
        low_sample = breaker and compared < EMBED_INTEGRITY_MIN_MASS_SAMPLE

        advance_b = True
        new_sample_faults = sample_faults
        if breaker and not low_sample:
            result["mass_mismatch_detected"] = True
            new_sample_faults = 0
        elif low_sample:
            result["low_sample"] = True
            advance_b = False
        elif flagged_ids:
            writeback_failed = False
            try:
                written_b, last_idx_b = self._reembed_write_ids(
                    flagged_ids, embedder,
                    batch_size=bs, rss_soft_cap_bytes=rss,
                    count_transition=False,
                )
            except Exception as exc:  # noqa: BLE001
                _log.warning("selfheal drift-lane write-back failed: %s", exc)
                written_b, last_idx_b = 0, -1
                writeback_failed = True
            result["sample_healed"] = written_b
            if writeback_failed:
                new_sample_faults = sample_faults + 1
                if new_sample_faults >= EMBED_INTEGRITY_MAX_WRITEBACK_RETRIES:
                    _log.warning(
                        "selfheal drift-lane write-back failed %d cycles at the"
                        " same window; advancing past it (rows stay recoverable"
                        " from literal_surface)",
                        new_sample_faults,
                    )
                    advance_b = True
                    new_sample_faults = 0
                else:
                    advance_b = False
            else:
                advance_b = last_idx_b >= len(flagged_ids) - 1
                new_sample_faults = 0
        else:
            new_sample_faults = 0

        return advance_b, scan_b_last, new_sample_faults

    def ingest_pending_embeddings(self) -> int:
        import json as _json
        import struct as _struct

        sidecar_dir = self._store_root / ".pending-embeddings"
        if not sidecar_dir.exists():
            return 0

        ingested = 0
        for npy_path in sorted(sidecar_dir.glob("*.npy")):
            uuid_str = npy_path.stem
            json_path = sidecar_dir / f"{uuid_str}.json"
            if not json_path.exists():
                _log.debug("ingest_pending_embeddings: skipping partial sidecar %s (no .json)", npy_path)
                continue
            try:
                vec_bytes = npy_path.read_bytes()
                n_floats = len(vec_bytes) // 4
                if n_floats == 0 or len(vec_bytes) % 4 != 0:
                    _log.warning("ingest_pending_embeddings: malformed .npy %s, skipping", npy_path)
                    continue
                vec = list(_struct.unpack(f"<{n_floats}f", vec_bytes))
                meta = _json.loads(json_path.read_text(encoding="utf-8"))
                vec_label = int(meta["vec_label"])
            except Exception as exc:  # noqa: BLE001
                _log.warning("ingest_pending_embeddings: failed to load %s: %s", npy_path, exc)
                continue

            import numpy as _np
            with self._hnsw_lock:
                self._maybe_resize()
                _ingest_vec = _np.array([vec], dtype=_np.float32)
                self._hnsw.add_items(
                    _ingest_vec,
                    _np.array([vec_label], dtype=_np.int64),
                )
                if self._ann_journal is not None:
                    self._ann_journal.append(("add", _ingest_vec, vec_label, uuid_str))
                self._label_map[uuid_str] = vec_label
                self._save_index_atomic()

            try:
                npy_path.unlink()
                json_path.unlink()
            except OSError as exc:
                _log.warning("ingest_pending_embeddings: cleanup failed for %s: %s", npy_path, exc)

            ingested += 1
        return ingested

    def _ann_add_flipped_row(self, rid: str, vec) -> None:
        import numpy as _np

        with self._hnsw_lock:
            with self._conn_lock:
                row = self._conn.execute(
                    "SELECT rowid FROM records WHERE id = ?", (rid,)
                ).fetchone()
            if row is None:
                return
            vec_label = int(row[0])
            emb_vec = _np.array(vec, dtype=_np.float32).reshape(1, -1)
            self._hnsw.add_items(emb_vec, _np.array([vec_label], dtype=_np.int64))
            if self._ann_journal is not None:
                self._ann_journal.append(("add", emb_vec, vec_label, rid))
            self._label_map[rid] = vec_label
            self._write_counter += 1
            self._maybe_resize()

    def pending_embeddings_wake_sequence(self, embedder: Any | None = None) -> dict:
        has_pending = self.has_pending_rows()
        sidecar_dir = self._store_root / ".pending-embeddings"
        has_sidecars = sidecar_dir.exists() and any(sidecar_dir.glob("*.npy"))
        from iai_mcp.hippo import HippoIntegrityError
        with self._conn_lock:
            non_pending_row = self._conn.execute(
                "SELECT COUNT(*) FROM records"
                " WHERE tombstoned_at IS NULL"
                " AND COALESCE(embedding_pending, 0) = 0"
            ).fetchone()
        if non_pending_row is None:
            raise HippoIntegrityError(
                "pending_embeddings_wake_sequence: COUNT(*) returned no row"
            )
        non_pending_count = non_pending_row[0]
        index_count = len(self._label_map)
        has_mismatch = (index_count != non_pending_count)

        if not has_pending and not has_sidecars and not has_mismatch:
            return {"action": "skip", "reason": "clean"}

        reembed_count = 0
        if has_pending and embedder is not None:
            reembed_count = self.reembed_pending_rows(
                embedder,
                batch_size=_reembed_batch_size(),
                rss_soft_cap_bytes=_reembed_rss_soft_cap(),
            )

        ingest_count = 0
        if has_sidecars:
            ingest_count = self.ingest_pending_embeddings()

        if has_mismatch or ingest_count > 0:
            rebuild_result = self._rebuild_index_from_sqlite()
        else:
            rebuild_result = {"action": "skip", "reason": "incremental_adds"}

        if reembed_count > 0 or ingest_count > 0:
            try:
                from iai_mcp import runtime_graph_cache as _rgc
                _rgc.invalidate_at_root(self._store_root)
            except Exception:  # noqa: BLE001
                pass

        return {
            "action": "wake_sequence",
            "reembed_count": reembed_count,
            "ingest_count": ingest_count,
            "rebuild": rebuild_result,
        }


    def _encrypt_for_uuid(self, uuid_str: str, value: str) -> str:
        if self._crypto_key_provider is None:
            return value
        if value is None:
            return value
        if is_encrypted(value):
            return value
        key = self._crypto_key_provider()
        ad = uuid_str.lower().encode("ascii")
        return encrypt_field(value, key, associated_data=ad)

    def _decrypt_record_field(self, uuid_str: str, column: str, value: str) -> str:
        from iai_mcp.hippo import HippoDecryptError
        if self._crypto_key_provider is None:
            return value
        if value is None or not is_encrypted(value):
            return value
        key = self._crypto_key_provider()
        ad = uuid_str.lower().encode("ascii")
        try:
            return decrypt_field(value, key, associated_data=ad)
        except Exception as exc:
            try:
                self._emit_record_decrypt_failed(
                    uuid_str=uuid_str,
                    column=column,
                    error=f"{type(exc).__name__}: {exc}"[:200],
                )
            except Exception:
                pass
            raise HippoDecryptError(
                f"records.{column} decrypt failed for id={uuid_str}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _decrypt_event_field(self, uuid_str: str, column: str, value: str) -> str:
        if self._crypto_key_provider is None:
            return value
        if value is None or not is_encrypted(value):
            return value
        key = self._crypto_key_provider()
        ad = uuid_str.lower().encode("ascii")
        try:
            return decrypt_field(value, key, associated_data=ad)
        except Exception:
            return "{}" if column.endswith("_json") else ""

    def _emit_record_decrypt_failed(
        self,
        *,
        uuid_str: str,
        column: str,
        error: str,
    ) -> None:
        import json as _json
        from uuid import uuid4

        event_id = str(uuid4())
        ts = datetime.now(timezone.utc).isoformat()
        payload = _json.dumps({
            "record_id": uuid_str,
            "column": column,
            "error": error,
        })
        try:
            with self._conn_lock, _txn(self._conn):
                self._conn.execute(
                    "INSERT INTO events (id, kind, severity, domain, ts, "
                    "data_json, session_id, source_ids_json) VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        event_id,
                        "record_decrypt_failed",
                        "error",
                        "storage",
                        ts,
                        payload,
                        None,
                        None,
                    ),
                )
        except Exception:
            pass


    def _ensure_tables(self) -> None:
        from iai_mcp.hippo import (
            _DDL_RECORDS,
            _DDL_RECORDS_INDEXES,
            _DDL_EDGES,
            _DDL_EDGES_INDEXES,
            _DDL_EVENTS,
            _DDL_EVENTS_INDEXES,
            _DDL_BUDGET_LEDGER,
            _DDL_BUDGET_LEDGER_INDEXES,
            _DDL_RATELIMIT_LEDGER,
            _DDL_HIPPO_META,
            _DDL_RECORD_TAGS,
            _DDL_RECORD_TAGS_INDEXES,
            _DDL_PROC_TRANSITIONS,
            _DDL_PROC_TRANSITIONS_INDEXES,
        )
        conn = self._conn
        with self._conn_lock, _txn(conn):
            conn.execute(_DDL_RECORDS)
            self._reconcile_columns(
                "records",
                [
                    ("wing", "TEXT"),
                    ("room", "TEXT"),
                    ("drawer", "TEXT"),
                    ("valence", "REAL DEFAULT 0.0"),
                    ("hv_tier", "TEXT NOT NULL DEFAULT 'bsc'"),
                    ("structure_hv_payload", "BLOB NOT NULL DEFAULT x''"),
                    ("embedding_pending", "INTEGER NOT NULL DEFAULT 0"),
                    ("role", "TEXT"),
                    ("epistemic_status", "TEXT NOT NULL DEFAULT 'unknown'"),
                    ("salience_level", "TEXT NOT NULL DEFAULT 'unflagged'"),
                    ("live", "INTEGER"),
                    ("directive", "INTEGER"),
                ],
            )
            for idx in _DDL_RECORDS_INDEXES:
                conn.execute(idx)

            conn.execute(_DDL_EDGES)
            for idx in _DDL_EDGES_INDEXES:
                conn.execute(idx)

            conn.execute(_DDL_EVENTS)
            for idx in _DDL_EVENTS_INDEXES:
                conn.execute(idx)

            conn.execute(_DDL_BUDGET_LEDGER)
            for idx in _DDL_BUDGET_LEDGER_INDEXES:
                conn.execute(idx)

            conn.execute(_DDL_RATELIMIT_LEDGER)

            conn.execute(_DDL_HIPPO_META)
            conn.execute(
                "INSERT OR IGNORE INTO _hippo_meta (key, value) VALUES (?, ?)",
                ("schema_version", "1"),
            )
            conn.execute(
                "INSERT OR IGNORE INTO _hippo_meta (key, value) VALUES (?, ?)",
                ("embed_dim", str(self._embed_dim)),
            )

            conn.execute(_DDL_RECORD_TAGS)
            for idx in _DDL_RECORD_TAGS_INDEXES:
                conn.execute(idx)

            conn.execute(_DDL_PROC_TRANSITIONS)
            for idx in _DDL_PROC_TRANSITIONS_INDEXES:
                conn.execute(idx)

        self._heal_null_vec_labels()

    def _heal_null_vec_labels(self) -> None:
        with self._conn_lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM records WHERE vec_label IS NULL"
            ).fetchone()
        n_null = int(row[0]) if row is not None else 0
        if n_null == 0:
            return
        _log.warning(
            "healing %d records rows with NULL vec_label (backfill from rowid)",
            n_null,
        )
        with self._conn_lock, _txn(self._conn):
            self._conn.execute(
                "UPDATE records SET vec_label = rowid WHERE vec_label IS NULL"
            )

    def _reconcile_columns(
        self, table_name: str, expected: list[tuple[str, str]]
    ) -> None:
        plain_to_pa = {
            "TEXT": _schema.string(),
            "INTEGER": _schema.int64(),
            "REAL": _schema.float64(),
            "BLOB": _schema.binary(),
        }
        allowed_with_default = {
            "REAL DEFAULT 0.0",
            "INTEGER DEFAULT 0",
            "INTEGER DEFAULT 1",
            "TEXT NOT NULL DEFAULT 'bsc'",
            "BLOB NOT NULL DEFAULT x''",
            "INTEGER NOT NULL DEFAULT 0",
            "TEXT NOT NULL DEFAULT 'unknown'",
            "TEXT NOT NULL DEFAULT 'unflagged'",
        }
        safe_table = _validate_table_name(table_name)
        pragma_stmt = "PRAGMA table_info(" + safe_table + ")"
        _lock = getattr(self, "_conn_lock", None)
        if _lock is not None:
            with _lock:
                _pragma_rows = self._conn.execute(pragma_stmt).fetchall()
        else:
            _pragma_rows = self._conn.execute(pragma_stmt).fetchall()
        existing = {row["name"] for row in _pragma_rows}

        tbl = self.open_table(safe_table)
        missing_plain: list[_schema.Field] = []
        missing_with_default: list[tuple[str, str]] = []
        for col_name, sqlite_type in expected:
            if col_name in existing:
                continue
            if sqlite_type in plain_to_pa:
                missing_plain.append(_schema.field(col_name, plain_to_pa[sqlite_type]))
            elif sqlite_type in allowed_with_default:
                missing_with_default.append((col_name, sqlite_type))
            else:
                raise RuntimeError(
                    f"_reconcile_columns rejected non-canonical type "
                    f"declaration {sqlite_type!r} for column {col_name!r}"
                )

        failing: list[str] = []
        if missing_plain:
            try:
                tbl.add_columns(missing_plain)
            except Exception:  # noqa: BLE001
                failing.extend(f.name for f in missing_plain)

        for col_name, sqlite_type in missing_with_default:
            if col_name in failing:
                continue
            safe_col = _validate_table_name(col_name)
            alter_stmt = (
                "ALTER TABLE " + safe_table + " ADD COLUMN "
                + safe_col + " " + sqlite_type
            )
            try:
                self._conn.execute(alter_stmt)
            except Exception:  # noqa: BLE001
                failing.append(col_name)

        if failing:
            raise RuntimeError(
                f"schema reconciliation failed for table {safe_table!r}: "
                f"could not add columns {failing!r}"
            )


    def table_names(self) -> list[str]:
        with self._conn_lock:
            rows = self._conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            ).fetchall()
        return [row["name"] for row in rows]

    def list_tables(self) -> "HippoTableList":
        from iai_mcp.hippo import HippoTableList
        return HippoTableList(self.table_names())


    def open_table(self, name: str) -> "HippoTable":
        from iai_mcp.hippo import HippoTable
        return HippoTable(self._conn, name, embed_dim=self._embed_dim, db=self)

    def create_table(
        self,
        name: str,
        schema: _schema.Schema | None = None,
        data: Any = None,
    ) -> "HippoTable":
        from iai_mcp.hippo import HippoTable, _pa_type_to_sqlite
        _validate_table_name(name)
        if name not in self.table_names():
            if schema is not None:
                cols = []
                for f in schema:
                    sqlite_type = _pa_type_to_sqlite(f.type)
                    col_name = _validate_table_name(f.name)
                    cols.append(f"{col_name} {sqlite_type}")
                ddl = f"CREATE TABLE IF NOT EXISTS {name} ({', '.join(cols)})"
                with self._conn_lock, _txn(self._conn):
                    self._conn.execute(ddl)
        return HippoTable(self._conn, name, embed_dim=self._embed_dim, db=self)

    def drop_table(self, name: str) -> None:
        _validate_table_name(name)
        with self._conn_lock, _txn(self._conn):
            self._conn.execute(f"DROP TABLE IF EXISTS {name}")


    def close(self) -> None:
        from iai_mcp.hippo import (
            _PROCESS_LOCKS,
            _PROCESS_LOCKS_SHARED,
            _PROCESS_LOCKS_GUARD,
        )
        if self._closed:
            return
        self._closed = True
        _pool = getattr(self, "_ro_pool", None)
        if _pool is not None:
            try:
                _pool.close()
            except Exception:  # noqa: BLE001
                pass
        if hasattr(self, "_hnsw"):
            try:
                with self._hnsw_lock:
                    self._save_index_atomic()
            except Exception:  # noqa: BLE001
                pass
        owns_conn = getattr(self, "_owns_conn", True)
        if owns_conn:
            try:
                self._conn.commit()
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "commit at close failed on %s: %s", self._db_path, exc
                )
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            if getattr(self, "_storage_driver", "stdlib") == "lilli":
                try:
                    from iai_mcp.lillibrain.connection import (  # noqa: PLC0415
                        deregister_lilli_conn,
                    )

                    _conn_for_dereg = getattr(self, "_conn", None)
                    _conn_for_dereg = getattr(_conn_for_dereg, "_wrapped", _conn_for_dereg)
                    deregister_lilli_conn(self._db_path, _conn_for_dereg)
                except Exception:  # noqa: BLE001
                    pass
        elif getattr(self, "_storage_driver", "stdlib") == "lilli":
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
        if self._lock_fd is not None:
            lock_key = getattr(self, "_lock_key", None)
            access_mode = getattr(self, "_access_mode", AccessMode.EXCLUSIVE)
            registry = (
                _PROCESS_LOCKS_SHARED
                if access_mode is AccessMode.SHARED
                else _PROCESS_LOCKS
            )
            with _PROCESS_LOCKS_GUARD:
                held = registry.get(lock_key) if lock_key else None
                if held is not None:
                    base_fd, refcount = held
                    if refcount <= 1:
                        try:
                            fcntl.flock(base_fd, fcntl.LOCK_UN)
                        except Exception:  # noqa: BLE001
                            pass
                        try:
                            os.close(base_fd)
                        except Exception:  # noqa: BLE001
                            pass
                        del registry[lock_key]
                    else:
                        registry[lock_key] = (base_fd, refcount - 1)
                try:
                    os.close(self._lock_fd)
                except Exception:  # noqa: BLE001
                    pass
                self._lock_fd = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "HippoDB":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

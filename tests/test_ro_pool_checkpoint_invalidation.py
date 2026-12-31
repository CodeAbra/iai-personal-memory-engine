from __future__ import annotations

import os
import sqlite3

from iai_mcp import errors
import struct
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from iai_mcp.hippo._db import DEFAULT_STORAGE_DRIVER
from iai_mcp.hippo._ro_pool import _RO_SNAPSHOT_FENCE_MARKER
from iai_mcp.store import MemoryStore

_LILLI = os.environ.get("LILLI_STORAGE_DRIVER", DEFAULT_STORAGE_DRIVER).lower() == "lilli"

_EMBED_DIM = 384

_lilli_only = pytest.mark.skipif(
    not _LILLI,
    reason="RoConnPool is lilli-only; skipped under stdlib entirely "
    "(no stdlib-parity case applies -- ro_conn() never constructs a pool there)",
)


def _norm_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(_EMBED_DIM).astype(np.float32)
    v /= np.linalg.norm(v)
    return v.tolist()


def _embedding_blob(seed: int) -> bytes:
    return struct.pack(f"<{_EMBED_DIM}f", *_norm_vec(seed))


def _make_store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(path=tmp_path)


def _insert_record_direct(store: MemoryStore, seed: int) -> str:
    db = store.db
    rid = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    with db._conn_lock:
        db._conn.execute(
            "INSERT INTO records "
            "(id, tier, literal_surface, embedding, tombstoned_at, "
            " embedding_pending, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rid,
                "episodic",
                None,
                _embedding_blob(seed),
                None,
                0,
                now_iso,
                now_iso,
            ),
        )
        db._conn.commit()
    return rid


def _force_wal_checkpoint(store: MemoryStore) -> None:
    with store.db._conn_lock:
        store.db._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _reinforce_style_update(store: MemoryStore, rid: str) -> str:
    marker = f"iai:enc:v1:reinforced-{uuid.uuid4()}"
    with store.db._conn_lock:
        store.db._conn.execute(
            "UPDATE records SET literal_surface = ? WHERE id = ?",
            (marker, rid),
        )
        store.db._conn.commit()
    return marker


@_lilli_only
def test_borrow_self_heals_after_checkpoint_invalidation(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    pool = store.db._ro_pool

    rid = _insert_record_direct(store, 0)
    _force_wal_checkpoint(store)

    with pool.borrow() as conn:
        conn.execute("SELECT COUNT(*) FROM records").fetchone()

    written = _reinforce_style_update(store, rid)
    _force_wal_checkpoint(store)

    gen_before = pool._current_generation()

    with pool.borrow() as conn:
        row = conn.execute(
            "SELECT literal_surface FROM records WHERE id = ?", (rid,)
        ).fetchone()
    assert row is not None
    assert row[0] == written, (
        "the self-healed slot must serve the POST-checkpoint value, not a "
        "stale pre-checkpoint snapshot"
    )

    with pool.borrow() as conn:
        row2 = conn.execute(
            "SELECT literal_surface FROM records WHERE id = ?", (rid,)
        ).fetchone()
    assert row2 is not None
    assert row2[0] == written

    assert pool._current_generation() == gen_before

    store.close()


@_lilli_only
def test_bounded_retry_exhaustion_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _make_store(tmp_path)
    pool = store.db._ro_pool
    pool._size = 1

    with pool.borrow():
        pass

    class _AlwaysFenced:
        def execute(self, sql, params=()):
            raise errors.OperationalError(
                f"{_RO_SNAPSHOT_FENCE_MARKER}: simulated permanent invalidation"
            )

        def close(self):
            pass

    slot = pool._queue.get()
    slot.conn = _AlwaysFenced()
    pool._queue.put_nowait(slot)

    reopen_calls = {"n": 0}

    def _spy_open_slot():
        reopen_calls["n"] += 1
        return _AlwaysFenced()

    monkeypatch.setattr(pool, "_open_slot", _spy_open_slot)

    with pytest.raises(errors.OperationalError) as excinfo:
        pool.borrow()

    assert _RO_SNAPSHOT_FENCE_MARKER in str(excinfo.value)
    from iai_mcp.hippo._ro_pool import _MAX_FENCE_REOPEN_ATTEMPTS

    assert reopen_calls["n"] == _MAX_FENCE_REOPEN_ATTEMPTS, (
        f"expected exactly {_MAX_FENCE_REOPEN_ATTEMPTS} reopen attempts before "
        f"raising, got {reopen_calls['n']} -- retry must be bounded, not spin "
        f"forever nor exit early"
    )

    store.close()


@_lilli_only
def test_non_fence_operational_error_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _make_store(tmp_path)
    pool = store.db._ro_pool
    pool._size = 1

    with pool.borrow():
        pass

    class _GenuinelyBroken:
        def execute(self, sql, params=()):
            raise errors.OperationalError("disk I/O error: simulated real failure")

        def close(self):
            pass

    def _spy_open_slot():
        return _GenuinelyBroken()

    monkeypatch.setattr(pool, "_open_slot", _spy_open_slot)

    slot = pool._queue.get()
    slot.conn = _GenuinelyBroken()
    pool._queue.put_nowait(slot)

    with pytest.raises(errors.OperationalError) as excinfo:
        pool.borrow()

    assert _RO_SNAPSHOT_FENCE_MARKER not in str(excinfo.value)
    assert "disk I/O error" in str(excinfo.value), (
        "a non-fence OperationalError must propagate with its original "
        "message, not be swallowed or converted"
    )

    store.close()


@_lilli_only
def test_ro_conn_end_to_end_survives_checkpoint_invalidation(tmp_path: Path) -> None:
    store = _make_store(tmp_path)

    rid = _insert_record_direct(store, 0)
    _force_wal_checkpoint(store)

    with store.db.ro_conn() as conn:
        conn.execute(
            "SELECT literal_surface FROM records WHERE id = ?", (rid,)
        ).fetchone()

    written = _reinforce_style_update(store, rid)
    _force_wal_checkpoint(store)

    with store.db.ro_conn() as conn:
        row = conn.execute(
            "SELECT literal_surface FROM records WHERE id = ?", (rid,)
        ).fetchone()
    assert row is not None
    assert row[0] == written

    with store.db.ro_conn() as conn:
        row2 = conn.execute(
            "SELECT literal_surface FROM records WHERE id = ?", (rid,)
        ).fetchone()
    assert row2 is not None
    assert row2[0] == written

    store.close()


@_lilli_only
def test_existing_generation_refresh_still_works(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    pool = store.db._ro_pool

    rid = _insert_record_direct(store, 0)

    with pool.borrow() as conn:
        row = conn.execute(
            "SELECT id FROM records WHERE id = ?", (rid,)
        ).fetchone()
    assert row is not None

    store.db.mark_ro_pool_stale()
    gen_after = pool._current_generation()
    assert gen_after > 0

    with pool.borrow() as conn:
        conn.execute("SELECT COUNT(*) FROM records").fetchone()

    store.close()

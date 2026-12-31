from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from iai_mcp import prime_cache
from iai_mcp.lilli.cycle.chunk import persist_proc_chunk
from iai_mcp.lilli.cycle.proc_mine import (
    MIN_DISTINCT_SESSIONS,
    PAIR_COUNT_FLOOR,
    CofirePairCandidate,
)
from iai_mcp.store import RECORDS_TABLE, MemoryStore


def _fresh_store(tmp_path: Path) -> "tuple[MemoryStore, Path]":
    home = tmp_path / "operator-home"
    store_root = home / ".iai-mcp"
    store = MemoryStore(path=store_root)
    return store, home


def _plant_transition(
    store: MemoryStore,
    *,
    src: str,
    dst: str,
    chunk_id: str | None,
    source: str = "cofired_mine",
    count: int = 5,
    session_count: int = 3,
) -> None:
    store.db.open_table("proc_transitions").merge_insert(
        ["src", "dst", "source"]
    ).execute(
        [
            {
                "src": src,
                "dst": dst,
                "source": source,
                "count": count,
                "session_count": session_count,
                "first_ts": "2026-01-01T00:00:00+00:00",
                "last_ts": "2026-01-01T00:00:01+00:00",
                "chunk_id": chunk_id,
                "updated_at": "2026-01-01T00:00:01+00:00",
            }
        ]
    )


_MINT_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _candidate(pair: tuple[str, str]) -> CofirePairCandidate:
    return CofirePairCandidate(
        pair=pair,
        source="retrieval_cofired",
        count=PAIR_COUNT_FLOOR,
        session_count=MIN_DISTINCT_SESSIONS,
        sessions=frozenset({"s1", "s2", "s3"}),
        first_ts=_MINT_TS,
        last_ts=_MINT_TS + timedelta(minutes=5),
    )


def test_build_excludes_tombstoned_chunk(tmp_path: Path) -> None:
    store, _ = _fresh_store(tmp_path)
    dead_id = persist_proc_chunk(store, _candidate(("alice", "bob")))
    live_id = persist_proc_chunk(store, _candidate(("carol", "dave")))
    assert dead_id is not None and live_id is not None

    store.db.open_table(RECORDS_TABLE).update(
        where=f"id = '{dead_id}'",
        values={"tombstoned_at": _MINT_TS.isoformat(), "live": 0},
    )

    with store.db._conn_lock:
        row = store.db._conn.execute(
            "SELECT tombstoned_at FROM records WHERE id = ?", (str(dead_id),),
        ).fetchone()
    assert row is not None and row["tombstoned_at"] is not None

    blob = prime_cache.build(store)

    dead_s, live_s = str(dead_id), str(live_id)
    assert dead_s not in blob["chunk_members"]
    assert live_s in blob["chunk_members"]
    assert dead_s not in blob["seed_to_chunks"].get("alice", [])
    assert live_s in blob["seed_to_chunks"]["carol"]


def test_build_lists_multiple_chunks_per_src(tmp_path: Path) -> None:
    store, _ = _fresh_store(tmp_path)
    _plant_transition(store, src="A", dst="B", chunk_id="c1")
    _plant_transition(store, src="A", dst="C", chunk_id="c2")

    blob = prime_cache.build(store)

    assert blob["seed_to_chunks"]["A"] == ["c1", "c2"]
    assert blob["chunk_members"]["c1"] == ["A", "B"]
    assert blob["chunk_members"]["c2"] == ["A", "C"]


def test_build_excludes_rows_with_null_chunk_id(tmp_path: Path) -> None:
    store, _ = _fresh_store(tmp_path)
    _plant_transition(store, src="A", dst="B", chunk_id="c1")
    _plant_transition(store, src="A", dst="D", chunk_id=None)

    blob = prime_cache.build(store)

    assert blob["seed_to_chunks"]["A"] == ["c1"]
    assert list(blob["chunk_members"].values()) == [["A", "B"]]


def test_save_load_round_trips_through_hippo_meta(tmp_path: Path) -> None:
    store, home = _fresh_store(tmp_path)
    blob = {
        "seed_to_chunks": {"A": ["c1", "c2"]},
        "chunk_members": {"c1": ["A", "B"], "c2": ["A", "C"]},
    }
    assert prime_cache.save(store, blob) is True

    store2 = MemoryStore(path=home / ".iai-mcp")
    loaded = prime_cache.load(store2)

    assert loaded["seed_to_chunks"] == {"A": ["c1", "c2"]}
    assert loaded["chunk_members"] == {"c1": ["A", "B"], "c2": ["A", "C"]}


def test_ciphertext_at_rest(tmp_path: Path) -> None:
    from iai_mcp.crypto import is_encrypted

    marker = "unmistakably-plaintext-marker-not-base64-safe-zzzzzzzzzzzzzz"
    store, _ = _fresh_store(tmp_path)
    prime_cache.save(
        store,
        {"seed_to_chunks": {"A": [marker]}, "chunk_members": {marker: ["A", "B"]}},
    )

    with store.db._conn_lock:
        row = store.db._conn.execute(
            "SELECT value FROM _hippo_meta WHERE key = ?",
            (prime_cache.PRIME_CACHE_META_KEY,),
        ).fetchone()
    assert row is not None
    assert is_encrypted(row["value"])
    assert marker not in row["value"]


def test_load_on_fresh_store_returns_empty_and_never_raises(tmp_path: Path) -> None:
    store, _ = _fresh_store(tmp_path)
    assert prime_cache.load(store) == {}


def test_load_raw_read_failure_degrades_to_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    class _RaisingConn:
        def execute(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("simulated raw-read failure")

    class _RaisingDB:
        def __init__(self) -> None:
            self._conn = _RaisingConn()
            self._conn_lock = threading.RLock()

    store, _ = _fresh_store(tmp_path)
    monkeypatch.setattr(prime_cache, "_hippo_db", lambda _store: _RaisingDB())

    assert prime_cache.load(store) == {}


def test_load_corrupt_row_degrades_to_empty(tmp_path: Path) -> None:
    store, _ = _fresh_store(tmp_path)
    with store.db._conn_lock:
        store.db._conn.execute(
            "DELETE FROM _hippo_meta WHERE key = ?",
            (prime_cache.PRIME_CACHE_META_KEY,),
        )
        store.db._conn.execute(
            "INSERT OR IGNORE INTO _hippo_meta (key, value) VALUES (?, ?)",
            (prime_cache.PRIME_CACHE_META_KEY, "not-encrypted-plaintext"),
        )
        store.db._conn.commit()

    assert prime_cache.load(store) == {}


def test_invalidate_forces_reread_after_save(tmp_path: Path) -> None:
    store, _ = _fresh_store(tmp_path)
    prime_cache.save(
        store, {"seed_to_chunks": {"A": ["c1"]}, "chunk_members": {"c1": ["A", "B"]}},
    )
    first = prime_cache.load(store)
    assert first["seed_to_chunks"] == {"A": ["c1"]}

    prime_cache.save(
        store,
        {
            "seed_to_chunks": {"A": ["c1", "c2"]},
            "chunk_members": {"c1": ["A", "B"], "c2": ["A", "C"]},
        },
    )
    still_stale = prime_cache.load(store)
    assert still_stale["seed_to_chunks"] == {"A": ["c1"]}

    prime_cache.invalidate(store)
    fresh = prime_cache.load(store)
    assert fresh["seed_to_chunks"] == {"A": ["c1", "c2"]}


def _run_proc_mine_writes_prime_cache(tmp_path: Path) -> None:
    from iai_mcp.lifecycle_event_log import LifecycleEventLog
    from iai_mcp.lilli.cycle.proc_mine import MIN_DISTINCT_SESSIONS, PAIR_COUNT_FLOOR
    from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline
    from tests.test_proc_mine import _emit_cofired, _repeated_pair_ids
    from tests.test_proc_mine import _fresh_store as _proc_mine_fresh_store

    real_store, home = _proc_mine_fresh_store(tmp_path)
    pipeline = SleepPipeline(
        store=real_store,
        lifecycle_state_path=home / "lifecycle_state.json",
        event_log=LifecycleEventLog(log_dir=home / "logs"),
        quarantine_ttl_hours=24.0,
    )

    a, b = str(uuid4()), str(uuid4())
    for i in range(MIN_DISTINCT_SESSIONS):
        ids = _repeated_pair_ids((a, b), PAIR_COUNT_FLOOR, f"f{i}")
        _emit_cofired(real_store, f"sess-{i}", ids, ids)

    done, payload = pipeline._step_proc_mine(None)

    assert done is True
    assert set(payload.keys()) == {"candidates_gated", "chunks_persisted"}
    assert payload["chunks_persisted"] >= 1

    with real_store.db._conn_lock:
        row = real_store.db._conn.execute(
            "SELECT chunk_id FROM proc_transitions WHERE src = ? AND dst = ?",
            (a, b),
        ).fetchone()
    assert row is not None
    chunk_id = row["chunk_id"]
    assert chunk_id

    store2 = MemoryStore(path=home / ".iai-mcp")
    blob = prime_cache.load(store2)

    assert chunk_id in blob["seed_to_chunks"][a]
    assert blob["chunk_members"][chunk_id] == [a, b]


def test_proc_mine_writes_prime_cache(tmp_path: Path) -> None:
    _run_proc_mine_writes_prime_cache(tmp_path)


def test_proc_mine_writes_prime_cache_no_autoflush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IAI_MCP_TEST_NO_AUTOFLUSH", "1")
    _run_proc_mine_writes_prime_cache(tmp_path)

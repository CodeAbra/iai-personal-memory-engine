from __future__ import annotations

import asyncio
import json
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_store import _make  # noqa: E402

from iai_mcp.store import MemoryStore
from iai_mcp.types import EMBED_DIM, MemoryRecord


@pytest.fixture(autouse=True)
def _close_stores(monkeypatch):
    created: list[MemoryStore] = []
    orig_init = MemoryStore.__init__

    def _tracking_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(MemoryStore, "__init__", _tracking_init)
    try:
        yield
    finally:
        for store in created:
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass


def _random_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.random(EMBED_DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).tolist()


def _monkeypatch_env(monkeypatch, tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir(exist_ok=True)
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("IAI_DAEMON_SOCKET_PATH", str(tmp_path / "daemon.sock"))
    monkeypatch.setenv("IAI_MCP_RECALL_SAMPLE_RATE", "1.0")


def _make_role_user(text: str, created_at: datetime, seed: int = 0) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=_random_vec(seed) if seed else [0.1] * EMBED_DIM,
        community_id=None,
        centrality=0.0,
        detail_level=2,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=created_at,
        updated_at=created_at,
        tags=["capture", "role:user"],
        language="en",
    )


def _sql_recent_pending_markers(store: MemoryStore, n: int) -> list[tuple]:
    markers = store.recent_pending_markers(n=n)
    result = []
    for r in markers:
        ca_iso = r.created_at.isoformat() if r.created_at else None
        session_id = (r.provenance[0].get("session_id") if r.provenance else None)
        result.append((str(r.id), r.literal_surface, ca_iso, session_id))
    return result


def _sql_recent_pending_markers_direct(store: MemoryStore, n: int) -> list[tuple]:
    from iai_mcp.store._store import MemoryStore as _MS
    seen: dict[UUID, MemoryRecord] = {}

    with store.db._conn_lock:
        rows_a = store.db._conn.execute(
            _MS._PENDING_READ_SQL, (n,)
        ).fetchall()

    for raw in rows_a:
        row_dict = _MS._decode_raw_row(dict(raw))
        try:
            rec = store._from_row(row_dict)
            if rec.id not in seen:
                seen[rec.id] = rec
        except Exception:  # noqa: BLE001
            continue

    over_fetch = n * 4
    with store.db._conn_lock:
        rows_b = store.db._conn.execute(
            _MS._ROLE_USER_READ_SQL, (over_fetch,)
        ).fetchall()

    for raw in rows_b:
        row_dict = _MS._decode_raw_row(dict(raw))
        try:
            rec = store._from_row(row_dict)
        except Exception:  # noqa: BLE001
            continue
        if rec.id not in seen:
            seen[rec.id] = rec

    candidates = list(seen.values())
    candidates.sort(
        key=lambda r: r.created_at or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    candidates = candidates[:n]

    result = []
    for r in candidates:
        ca_iso = r.created_at.isoformat() if r.created_at else None
        session_id = (r.provenance[0].get("session_id") if r.provenance else None)
        result.append((str(r.id), r.literal_surface, ca_iso, session_id))
    return result


def _build_role_mixed_corpus(
    store: MemoryStore,
    *,
    n_role_user: int = 25,
    n_role_asst: int = 15,
    n_no_role: int = 10,
    n_pending: int = 5,
    base_ts: datetime | None = None,
) -> dict:
    if base_ts is None:
        base_ts = datetime(2026, 1, 1, tzinfo=timezone.utc)

    role_user_ids: list[UUID] = []
    for i in range(n_role_user):
        ca = base_ts + timedelta(minutes=i)
        rec = _make_role_user(f"role user turn {i}", created_at=ca, seed=100 + i)
        store.insert(rec)
        role_user_ids.append(rec.id)

    for i in range(n_role_asst):
        rec = MemoryRecord(
            id=uuid4(),
            tier="episodic",
            literal_surface=f"assistant turn {i}",
            aaak_index="",
            embedding=_random_vec(200 + i),
            community_id=None,
            centrality=0.0,
            detail_level=2,
            pinned=False,
            stability=0.0,
            difficulty=0.0,
            last_reviewed=None,
            never_decay=False,
            never_merge=False,
            provenance=[],
            created_at=base_ts + timedelta(minutes=i),
            updated_at=base_ts + timedelta(minutes=i),
            tags=["capture", "role:assistant"],
            language="en",
        )
        store.insert(rec)

    for i in range(n_no_role):
        rec = _make(text=f"no-role record {i}", vec=_random_vec(300 + i))
        store.insert(rec)

    pending_ids: list[str] = []
    for i in range(n_pending):
        pid = str(UUID(int=900_000 + i))
        ca = base_ts + timedelta(minutes=n_role_user + i)
        store.db.insert_pending_row(
            record_id=pid,
            tier="episodic",
            literal_surface=f"pending user turn {i}",
            provenance_json=json.dumps([{"ts": ca.isoformat(), "session_id": f"sess-{i}"}]),
            created_at=ca.isoformat(),
            updated_at=ca.isoformat(),
            tags_json=json.dumps(["capture", "role:user"]),
        )
        pending_ids.append(pid)

    return {"role_user": role_user_ids, "pending": pending_ids}


def _build_created_at_tie_corpus(store: MemoryStore) -> dict:
    tie_ts = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    ids = []
    for i in range(4):
        rec = _make_role_user(f"tie corpus record {i}", created_at=tie_ts, seed=400 + i)
        store.insert(rec)
        ids.append(rec.id)
    id_a, id_b, id_c, id_d = ids

    rec_a_reinsert = _make_role_user(
        "tie corpus record 0 reinserted",
        created_at=tie_ts,
        seed=400,
    )
    rec_a2 = _make_role_user("tie corpus late rowid record", created_at=tie_ts, seed=401)
    store.insert(rec_a2)

    pending_tie_id = str(UUID(int=911_111))
    store.db.insert_pending_row(
        record_id=pending_tie_id,
        tier="episodic",
        literal_surface="pending tie corpus record",
        provenance_json=json.dumps([{"ts": tie_ts.isoformat(), "session_id": "tie-sess"}]),
        created_at=tie_ts.isoformat(),
        updated_at=tie_ts.isoformat(),
        tags_json=json.dumps(["capture", "role:user"]),
    )

    return {
        "tie_ts": tie_ts,
        "original_role_ids": ids,
        "late_rowid_id": rec_a2.id,
        "pending_tie_id": pending_tie_id,
        "all_tie_ids": ids + [rec_a2.id] + [pending_tie_id],
    }


def test_recency_buffer_byte_identical(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "byte-id-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    _build_role_mixed_corpus(store)
    n = 50

    sql_golden = _sql_recent_pending_markers_direct(store, n)

    store.warm_recency_buffer()

    buf_result = _sql_recent_pending_markers(store, n)

    assert buf_result == sql_golden, (
        "buffer-served recent_pending_markers diverged from SQL golden\n"
        f"  sql_golden[:5]={sql_golden[:5]}\n"
        f"  buf_result[:5]={buf_result[:5]}"
    )


def test_recency_buffer_byte_identical_created_at_ties(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "tie-corpus-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    _build_created_at_tie_corpus(store)
    n = 20

    sql_golden = _sql_recent_pending_markers_direct(store, n)

    store.warm_recency_buffer()  # type: ignore[attr-defined]

    buf_result = _sql_recent_pending_markers(store, n)

    assert buf_result == sql_golden, (
        "buffer tie-break ordering diverged from SQL golden\n"
        f"  sql_golden={[t[0] for t in sql_golden]}\n"
        f"  buf_result={[t[0] for t in buf_result]}"
    )


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_recency_buffer_byte_identical_both_drivers(driver, tmp_path, monkeypatch):
    if driver == "lilli":
        try:
            import iai_mcp_native  # noqa: F401
        except ImportError:
            pytest.skip("iai_mcp_native not built — lilli driver unavailable in this env")

    _monkeypatch_env(monkeypatch, tmp_path)
    if driver == "lilli":
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    else:
        monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)

    store_path = tmp_path / f"driver-{driver}-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    _build_role_mixed_corpus(store, n_role_user=15, n_pending=3)
    n = 20

    sql_golden = _sql_recent_pending_markers_direct(store, n)

    store.warm_recency_buffer()  # type: ignore[attr-defined]

    buf_result = _sql_recent_pending_markers(store, n)

    assert buf_result == sql_golden, (
        f"[driver={driver}] buffer result diverged from SQL golden\n"
        f"  sql={sql_golden[:5]}\n"
        f"  buf={buf_result[:5]}"
    )


def test_recency_buffer_recall_decodes_no_embedding(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "no-decode-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    _build_role_mixed_corpus(store, n_role_user=20, n_pending=4)

    store.warm_recency_buffer()  # type: ignore[attr-defined]

    decode_calls: list[int] = [0]
    original_decode = store._decode_raw_row

    def _spy_decode(row):
        decode_calls[0] += 1
        return original_decode(row)

    monkeypatch.setattr(store, "_decode_raw_row", _spy_decode)

    store.recent_pending_markers(n=50)

    assert decode_calls[0] == 0, (
        f"hot buffer read triggered {decode_calls[0]} _decode_raw_row call(s); "
        "expected 0 — the buffer must serve from RAM without per-row SQL decode"
    )


def test_all_write_paths_feed_buffer(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "write-paths-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    now = datetime.now(timezone.utc)

    rec_sync = _make_role_user("sync write path record", created_at=now, seed=500)
    store.insert(rec_sync)

    buffer = store._recency_buffer  # type: ignore[attr-defined]
    buffer_ids = {str(entry.id) for entry in buffer}
    assert str(rec_sync.id) in buffer_ids, (
        "sync-inserted role:user record not found in recency buffer "
        "without warm_recency_buffer() call"
    )

    async def _run_async():
        await store.enable_async_writes()
        rec_async = _make_role_user(
            "async write path record",
            created_at=now + timedelta(seconds=1),
            seed=501,
        )
        store.insert(rec_async)
        await asyncio.sleep(0.5)
        return rec_async.id

    async_id = asyncio.run(_run_async())

    buffer2 = store._recency_buffer  # type: ignore[attr-defined]
    buffer2_ids = {str(entry.id) for entry in buffer2}
    assert str(async_id) in buffer2_ids, (
        "async-write-queue role:user record not found in recency buffer"
    )

    pending_id = str(UUID(int=800_001))
    pending_ts = (now + timedelta(seconds=2)).isoformat()
    store.db.insert_pending_row(
        record_id=pending_id,
        tier="episodic",
        literal_surface="pending capture write path record",
        provenance_json=json.dumps([{"ts": pending_ts, "session_id": "s-write-paths"}]),
        created_at=pending_ts,
        updated_at=pending_ts,
        tags_json=json.dumps(["capture", "role:user"]),
    )

    buffer3 = store._recency_buffer  # type: ignore[attr-defined]
    buffer3_ids = {str(entry.id) for entry in buffer3}
    assert pending_id in buffer3_ids, (
        "pending-capture role:user record not found in recency buffer — "
        "insert_pending_row must feed the buffer"
    )


def test_pending_survives_reembed_in_buffer(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "reembed-survive-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    assert store.db._recency_reconcile is not None, (  # type: ignore[attr-defined]
        "store.db._recency_reconcile is None immediately after MemoryStore construction; "
        "it must be wired in __init__ (eager registration). "
        "A lazy-on-warm registration leaves the callback None here and the reembed "
        "pass fires without notifying the buffer."
    )

    pending_id = str(UUID(int=777_002))
    now = datetime.now(timezone.utc)
    store.db.insert_pending_row(
        record_id=pending_id,
        tier="episodic",
        literal_surface="pending reembed survival test record",
        provenance_json=json.dumps([{"ts": now.isoformat(), "session_id": "s-reembed"}]),
        created_at=now.isoformat(),
        updated_at=now.isoformat(),
        tags_json=json.dumps(["capture", "role:user"]),
    )

    buffer_before = store._recency_buffer  # type: ignore[attr-defined]
    ids_before = {str(e.id) for e in buffer_before}
    assert pending_id in ids_before, (
        "pending role:user marker not in buffer after insert_pending_row — "
        "the write path must feed the buffer without a warm call"
    )

    from iai_mcp.embed import Embedder
    embedder = Embedder()
    embedded = store.db.reembed_pending_rows(embedder)
    assert embedded >= 1, (
        f"reembed_pending_rows embedded {embedded} rows; expected >= 1"
    )

    buffer_after = store._recency_buffer  # type: ignore[attr-defined]
    ids_after = {str(e.id) for e in buffer_after}
    assert pending_id in ids_after, (
        "pending role:user marker dropped from buffer after reembed — "
        "the reconcile callback must flip embedding_pending on the existing entry, "
        "not drop it. store.db._recency_reconcile must be registered at __init__."
    )

    id_list = [str(e.id) for e in buffer_after]
    assert id_list.count(pending_id) == 1, (
        f"pending id {pending_id} appears {id_list.count(pending_id)} times in buffer "
        "after reembed — reembed must reconcile the existing entry, not append a duplicate"
    )


def test_boot_rebuild_bounded_and_embedding_free(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "boot-rebuild-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    base_ts = datetime(2026, 3, 1, tzinfo=timezone.utc)
    n_records = 30
    for i in range(n_records):
        ca = base_ts + timedelta(minutes=i)
        rec = _make_role_user(f"boot rebuild record {i}", created_at=ca, seed=600 + i)
        store.insert(rec)
    for i in range(5):
        pid = str(UUID(int=920_000 + i))
        ca = base_ts + timedelta(minutes=n_records + i)
        store.db.insert_pending_row(
            record_id=pid,
            tier="episodic",
            literal_surface=f"boot pending {i}",
            provenance_json="[]",
            created_at=ca.isoformat(),
            updated_at=ca.isoformat(),
            tags_json=json.dumps(["capture", "role:user"]),
        )

    decode_calls: list[int] = [0]
    original_decode = store._decode_raw_row

    def _spy_decode(row):
        decode_calls[0] += 1
        return original_decode(row)

    monkeypatch.setattr(store, "_decode_raw_row", _spy_decode)

    store.warm_recency_buffer()  # type: ignore[attr-defined]

    buffer = store._recency_buffer  # type: ignore[attr-defined]
    buf_len = len(buffer)
    assert buf_len <= 200, (
        f"recency buffer length {buf_len} exceeds maxlen 200 — "
        "boot rebuild must respect the capacity bound"
    )

    markers = store.recent_pending_markers(n=min(10, n_records))
    assert len(markers) > 0, "warm_recency_buffer() built an empty buffer"
    for i in range(len(markers) - 1):
        ca_a = markers[i].created_at or datetime.min.replace(tzinfo=timezone.utc)
        ca_b = markers[i + 1].created_at or datetime.min.replace(tzinfo=timezone.utc)
        assert ca_a >= ca_b, (
            f"buffer entries not in created_at DESC order at positions {i}/{i+1}: "
            f"{ca_a} < {ca_b}"
        )

    assert decode_calls[0] == 0, (
        f"boot rebuild triggered {decode_calls[0]} embedding decode(s); "
        "the bounded boot query must NOT decode the embedding column"
    )


def test_recency_buffer_never_persisted(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "never-persisted-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    sentinel_text = "RECENCY_BUFFER_SENTINEL_LITERAL_20260630"
    now = datetime.now(timezone.utc)
    rec = _make_role_user(sentinel_text, created_at=now, seed=700)
    store.insert(rec)

    pending_id = str(UUID(int=930_001))
    pending_sentinel = "RECENCY_BUFFER_PENDING_SENTINEL_20260630"
    store.db.insert_pending_row(
        record_id=pending_id,
        tier="episodic",
        literal_surface=pending_sentinel,
        provenance_json="[]",
        created_at=now.isoformat(),
        updated_at=now.isoformat(),
        tags_json=json.dumps(["capture", "role:user"]),
    )

    def _disk_texts(root: Path) -> dict[Path, str]:
        result = {}
        for p in root.rglob("*"):
            if p.is_file():
                try:
                    content = p.read_text(errors="replace")
                    result[p] = content
                except OSError:
                    pass
        return result

    before_files = _disk_texts(store_path)

    store.warm_recency_buffer()  # type: ignore[attr-defined]

    after_files = _disk_texts(store_path)

    for p, content in after_files.items():
        if p not in before_files:
            assert sentinel_text not in content, (
                f"plaintext role:user sentinel found in new file {p} "
                "— buffer must be RAM-only, never persisted to disk"
            )
            assert pending_sentinel not in content, (
                f"plaintext pending sentinel found in new file {p} "
                "— pending buffer entries must be RAM-only"
            )

    buffer_artifacts = list(store_path.rglob("*recency_buffer*"))
    assert not buffer_artifacts, (
        f"buffer artifact file(s) found on disk: {buffer_artifacts} — "
        "the buffer must not be serialized to disk"
    )


def test_recency_buffer_store_fallback_on_miss(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "fallback-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    _build_role_mixed_corpus(store, n_role_user=10, n_pending=3)
    n = 15

    sql_golden = _sql_recent_pending_markers_direct(store, n)
    assert len(sql_golden) > 0, "corpus built zero role:user markers — check fixture"

    buf = store._recency_buffer  # type: ignore[attr-defined]
    buf.clear()  # type: ignore[attr-defined]
    if hasattr(buf, "_warm"):
        buf._warm = False
    elif hasattr(buf, "warm"):
        buf.warm = False

    result = store.recent_pending_markers(n=n)
    result_tuples = []
    for r in result:
        ca_iso = r.created_at.isoformat() if r.created_at else None
        session_id = (r.provenance[0].get("session_id") if r.provenance else None)
        result_tuples.append((str(r.id), r.literal_surface, ca_iso, session_id))

    assert result_tuples == sql_golden, (
        "fallback on buffer miss returned wrong results — "
        "the store SQL path must be the authoritative fallback\n"
        f"  sql_golden[:5]={sql_golden[:5]}\n"
        f"  fallback_result[:5]={result_tuples[:5]}"
    )


def test_recency_buffer_rss_bounded(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "rss-bounded-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    large_surface = "X" * 2000
    base_ts = datetime(2026, 5, 1, tzinfo=timezone.utc)
    for i in range(250):
        ca = base_ts + timedelta(seconds=i)
        rec = _make_role_user(large_surface, created_at=ca, seed=800 + (i % 50))
        store.insert(rec)

    buffer = store._recency_buffer  # type: ignore[attr-defined]

    assert len(buffer) <= 200, (  # type: ignore[arg-type]
        f"recency buffer length {len(buffer)} exceeds maxlen 200 — "
        "bounded deque must evict oldest entries when over capacity"
    )

    for entry in buffer:
        emb = getattr(entry, "embedding", None)
        if emb is not None:
            if hasattr(emb, "__len__"):
                assert len(emb) == 0, (  # type: ignore[arg-type]
                    f"buffer entry carries a non-empty embedding (len={len(emb)}) — "
                    "the buffer must NOT store embedding BLOBs"
                )


def test_recency_buffer_lazy_warm_on_first_read(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "lazy-warm-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    _build_role_mixed_corpus(store, n_role_user=12, n_pending=3)
    n = 20

    sql_golden = _sql_recent_pending_markers_direct(store, n)
    assert len(sql_golden) > 0, "corpus built zero markers — check fixture"

    store._recency_buffer.clear()  # type: ignore[attr-defined]
    assert not store._recency_buffer.is_warm, (  # type: ignore[attr-defined]
        "buffer is already warm before any recent_pending_markers call — "
        "cannot test lazy-warm path"
    )

    first_result = store.recent_pending_markers(n=n)

    assert store._recency_buffer.is_warm, (  # type: ignore[attr-defined]
        "buffer is still cold after the first recent_pending_markers call — "
        "lazy warm-on-first-read did not fire"
    )

    first_tuples = []
    for r in first_result:
        ca_iso = r.created_at.isoformat() if r.created_at else None
        sid = r.provenance[0].get("session_id") if r.provenance else None
        first_tuples.append((str(r.id), r.literal_surface, ca_iso, sid))
    assert first_tuples == sql_golden, (
        "lazy-warm first call returned wrong results\n"
        f"  expected[:3]={sql_golden[:3]}\n"
        f"  got[:3]={first_tuples[:3]}"
    )

    decode_calls: list[int] = [0]
    original_decode = store._decode_raw_row

    def _spy(row):
        decode_calls[0] += 1
        return original_decode(row)

    monkeypatch.setattr(store, "_decode_raw_row", _spy)

    store.recent_pending_markers(n=n)

    assert decode_calls[0] == 0, (
        f"second call triggered {decode_calls[0]} _decode_raw_row call(s); "
        "expected 0 — after lazy warm the buffer must serve from RAM"
    )


def _make_role_assistant(text: str, created_at: datetime, seed: int) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=_random_vec(seed),
        community_id=None,
        centrality=0.0,
        detail_level=2,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=created_at,
        updated_at=created_at,
        tags=["capture", "role:assistant"],
        language="en",
    )


def test_recency_buffer_byte_identical_assistant_interleaved(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "asst-interleaved-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    store._recency_buffer._maxlen = 30

    base_ts = datetime(2026, 2, 1, tzinfo=timezone.utc)
    for i in range(40):
        store.insert(_make_role_user(f"user turn {i}", base_ts + timedelta(minutes=i), seed=100 + i))
    for i in range(60):
        ca = base_ts + timedelta(minutes=100 + i)
        store.insert(_make_role_assistant(f"assistant turn {i}", ca, seed=300 + i))
    for i in range(20):
        ca = base_ts + timedelta(minutes=200 + i)
        store.insert(_make(text=f"no-role record {i}", vec=_random_vec(500 + i)))

    n = 25
    sql_golden = _sql_recent_pending_markers_direct(store, n)
    assert len(sql_golden) == n, (
        f"authority returned {len(sql_golden)} eligible markers; expected {n} "
        "(40 user turns exist, so n=25 must be fully served by the authority)"
    )

    store.warm_recency_buffer()
    buf_result = _sql_recent_pending_markers(store, n)

    assert buf_result == sql_golden, (
        "warm buffer under-populated vs SQL authority on an assistant-interleaved "
        "corpus — the warm LIMIT must apply AFTER the eligibility predicate\n"
        f"  sql_golden ids[:5]={[t[0] for t in sql_golden[:5]]}\n"
        f"  buf_result ids[:5]={[t[0] for t in buf_result[:5]]}\n"
        f"  len(sql)={len(sql_golden)} len(buf)={len(buf_result)}"
    )


def test_recency_buffer_concurrent_cold_reads_no_empty(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "concurrent-cold-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    _build_role_mixed_corpus(store, n_role_user=60, n_pending=10)
    n = 50
    expected_len = len(_sql_recent_pending_markers_direct(store, n))
    assert expected_len > 0

    store._recency_buffer.clear()

    results: list[int] = []
    errors: list[Exception] = []
    barrier = threading.Barrier(16)

    def _worker():
        try:
            barrier.wait()
            out = store.recent_pending_markers(n=n)
            results.append(len(out))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"concurrent cold reads raised: {errors[:3]}"
    assert results, "no worker produced a result"
    assert all(r == expected_len for r in results), (
        "a concurrent cold read observed a truncated/empty buffer "
        f"(expected every result == {expected_len}, got distinct lengths "
        f"{sorted(set(results))}) — the lazy-warm TOCTOU is not closed"
    )


def test_recency_buffer_tombstone_consistent_with_sql(tmp_path, monkeypatch):
    from iai_mcp.migrate._dedupe import migrate_dedupe_episodic_captures

    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "tombstone-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    base_ts = datetime(2026, 4, 1, tzinfo=timezone.utc)
    for i in range(5):
        store.insert(_make_role_user(f"plain user {i}", base_ts + timedelta(minutes=i), seed=100 + i))

    idem = "idem:dup-recency-tombstone"
    for i in range(2):
        rec = _make_role_user("duplicate user turn", base_ts + timedelta(minutes=10 + i), seed=700 + i)
        rec.tags = ["capture", "role:user", idem]
        store.insert(rec)

    store.warm_recency_buffer()

    res = migrate_dedupe_episodic_captures(store, dry_run=False)
    assert res["tombstoned"] >= 1, f"dedupe tombstoned {res['tombstoned']}; expected >= 1"

    n = 20
    sql_golden = _sql_recent_pending_markers_direct(store, n)
    buf_result = _sql_recent_pending_markers(store, n)

    assert buf_result == sql_golden, (
        "buffer diverged from SQL authority after a dedupe soft-tombstone — "
        "both paths must exclude tombstoned rows\n"
        f"  sql ids={[t[0] for t in sql_golden]}\n"
        f"  buf ids={[t[0] for t in buf_result]}"
    )


def test_recency_buffer_non_episodic_role_user_excluded(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "non-episodic-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    base_ts = datetime(2026, 5, 1, tzinfo=timezone.utc)
    for i in range(4):
        store.insert(_make_role_user(f"episodic user {i}", base_ts + timedelta(minutes=i), seed=100 + i))

    sem = MemoryRecord(
        id=uuid4(),
        tier="semantic",
        literal_surface="semantic role user row",
        aaak_index="",
        embedding=_random_vec(900),
        community_id=None,
        centrality=0.0,
        detail_level=2,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=base_ts + timedelta(minutes=100),
        updated_at=base_ts + timedelta(minutes=100),
        tags=["capture", "role:user"],
        language="en",
    )
    store.insert(sem)

    store.warm_recency_buffer()

    n = 20
    sql_golden = _sql_recent_pending_markers_direct(store, n)
    buf_result = _sql_recent_pending_markers(store, n)

    sql_ids = {t[0] for t in sql_golden}
    assert str(sem.id) not in sql_ids, "authority unexpectedly included a semantic role:user row"
    assert buf_result == sql_golden, (
        "buffer included a non-episodic role:user row the SQL authority excludes\n"
        f"  sql ids={[t[0] for t in sql_golden]}\n"
        f"  buf ids={[t[0] for t in buf_result]}"
    )


def test_recency_buffer_naive_datetime_orders_as_utc(tmp_path, monkeypatch):
    from iai_mcp.store._recency_buffer import RecencyBuffer, RecencyMarker

    monkeypatch.setenv("TZ", "America/New_York")
    try:
        import time as _time
        _time.tzset()
    except (AttributeError, OSError):
        pass

    buf = RecencyBuffer(maxlen=10)
    instant_naive = datetime(2026, 6, 1, 12, 0, 0)
    instant_aware = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    buf.push(RecencyMarker(
        id="naive", literal_surface="n", created_at=instant_naive,
        session_id=None, embedding_pending=0, role="user", source_rowid=2,
        tier="episodic",
    ))
    buf.push(RecencyMarker(
        id="aware", literal_surface="a", created_at=instant_aware,
        session_id=None, embedding_pending=0, role="user", source_rowid=1,
        tier="episodic",
    ))

    out = buf.markers(10)
    assert [m.id for m in out] == ["naive", "aware"], (
        "naive created_at did not normalize to UTC for ordering — it was likely "
        f"interpreted in host-local time. got order={[m.id for m in out]}"
    )


def test_recency_buffer_replace_all_atomic_no_torn_read(tmp_path, monkeypatch):
    from iai_mcp.store._recency_buffer import RecencyBuffer, RecencyMarker

    buf = RecencyBuffer(maxlen=200)
    full_set = [
        RecencyMarker(
            id=f"id-{i}", literal_surface=f"s{i}",
            created_at=datetime(2026, 6, 1, tzinfo=timezone.utc) + timedelta(seconds=i),
            session_id=None, embedding_pending=0, role="user", source_rowid=i,
            tier="episodic",
        )
        for i in range(120)
    ]
    buf.replace_all(full_set)

    stop = threading.Event()
    saw_empty: list[int] = []

    def _swapper():
        while not stop.is_set():
            buf.replace_all(full_set)

    def _reader():
        for _ in range(20000):
            got = buf.markers(200)
            if len(got) == 0:
                saw_empty.append(1)
                break

    sw = threading.Thread(target=_swapper)
    rd = threading.Thread(target=_reader)
    sw.start()
    rd.start()
    rd.join()
    stop.set()
    sw.join()

    assert not saw_empty, (
        "reader observed an EMPTY buffer during a concurrent replace_all — "
        "the swap is not atomic (clear-then-fill window is open)"
    )

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from iai_mcp.store import MemoryStore, flush_record_buffer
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
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_TEST_NO_AUTOFLUSH", "1")


def _make_role_user(text: str, seed: int) -> MemoryRecord:
    now = datetime.now(timezone.utc)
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
        created_at=now,
        updated_at=now,
        tags=["capture", "role:user"],
        language="en",
    )


def _sql_row_exists(store: MemoryStore, record_id) -> bool:
    with store.db.ro_conn() as conn:
        row = conn.execute(
            "SELECT id FROM records WHERE id = ?", (str(record_id),)
        ).fetchone()
    return row is not None


def test_sync_insert_invisible_until_flush_then_visible(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "sync-buffer-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    rec = _make_role_user("buffered-not-yet-flushed distinctive record", seed=1)
    store.insert(rec)

    assert not _sql_row_exists(store, rec.id), (
        "a just-inserted record was already visible to a ro_conn reader "
        "before flush_record_buffer — the autoflush opt-out is not exercising "
        "the real buffered window"
    )

    flush_record_buffer(store)

    assert _sql_row_exists(store, rec.id), (
        "record still not visible after flush_record_buffer — the "
        "buffered->flushed->visible contract is broken"
    )


def test_sync_warm_recency_serves_still_buffered_marker(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "sync-warm-recency-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    store.warm_recency_buffer()
    assert store._recency_buffer.is_warm

    rec = _make_role_user("still-buffered distinctive recency marker", seed=2)
    store.insert(rec)

    assert not _sql_row_exists(store, rec.id), (
        "setup invariant broken: record must still be unflushed for this "
        "assertion to mean anything"
    )

    markers = store.recent_pending_markers(n=50)
    marker_ids = {str(m.id) for m in markers}
    assert str(rec.id) in marker_ids, (
        "a still-buffered role:user marker was not served by "
        "recent_pending_markers on an already-warm buffer"
    )


def test_async_insert_blocks_until_visible(tmp_path, monkeypatch):
    _monkeypatch_env(monkeypatch, tmp_path)
    store_path = tmp_path / "async-visible-store"
    store_path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(store_path))

    rec = _make_role_user("async blocks-until-visible distinctive record", seed=3)

    async def _run() -> None:
        await store.enable_async_writes()
        store.insert(rec)

    asyncio.run(_run())

    assert _sql_row_exists(store, rec.id), (
        "async-path insert() returned but the row is not yet visible to a "
        "fresh ro_conn reader — the blocks-until-visible contract is broken: "
        "the write-queue future must resolve only after the SQL add "
        "completes, so no later read can fall into a visibility window"
    )

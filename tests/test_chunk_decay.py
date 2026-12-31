from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from iai_mcp.lilli.cycle import chunk as chunk_module
from iai_mcp.lilli.cycle.chunk import persist_proc_chunk
from iai_mcp.lilli.cycle.proc_mine import (
    MIN_DISTINCT_SESSIONS,
    PAIR_COUNT_FLOOR,
    CofirePairCandidate,
)
from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline
from iai_mcp.store import RECORDS_TABLE, MemoryStore
from iai_mcp.types import MemoryRecord, SCHEMA_VERSION_CURRENT

_MINT_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)
_DECAY_NOW = _MINT_TS + timedelta(days=500)


def _fresh_store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(path=tmp_path / "operator-home" / ".iai-mcp")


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


def _row_for(df: pd.DataFrame, rid) -> dict | None:
    sub = df[df["id"] == str(rid)]
    return None if sub.empty else sub.iloc[0].to_dict()


def _is_tombstoned(row: dict) -> bool:
    val = row.get("tombstoned_at")
    return val is not None and not pd.isna(val)


def _backdate(store: MemoryStore, record_id, *, created_at: datetime, last_reviewed: datetime | None) -> None:
    tbl = store.db.open_table(RECORDS_TABLE)
    tbl.update(
        where=f"id = '{record_id}'",
        values={
            "created_at": created_at.isoformat(),
            "last_reviewed": last_reviewed.isoformat() if last_reviewed is not None else None,
        },
    )


def _mint_old_chunk(store: MemoryStore, *, last_reviewed: datetime = _MINT_TS):
    chunk_id = persist_proc_chunk(store, _candidate(("alice", "bob")))
    assert chunk_id is not None
    _backdate(store, chunk_id, created_at=_MINT_TS, last_reviewed=last_reviewed)
    return chunk_id


def _insert_semantic_record(store: MemoryStore, *, created_at: datetime, last_reviewed: datetime | None):
    rec = MemoryRecord(
        id=uuid4(),
        tier="semantic",
        literal_surface="alice prefers dark roast coffee",
        aaak_index="",
        embedding=[0.01] * store._embed_dim,
        community_id=None,
        centrality=0.0,
        detail_level=1,
        pinned=False,
        stability=0.5,
        difficulty=0.3,
        last_reviewed=last_reviewed,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=created_at,
        updated_at=created_at,
        tags=[],
        language="en",
        s5_trust_score=0.5,
        profile_modulation_gain={},
        schema_version=SCHEMA_VERSION_CURRENT,
    )
    store.insert(rec)
    return rec.id


def _run_proc_mine(store: MemoryStore, tmp_path: Path, monkeypatch, *, now: datetime) -> None:
    monkeypatch.setattr(
        "iai_mcp.lilli.cycle.sleep_pipeline._utc_now", lambda: now,
    )
    pipeline = SleepPipeline(
        store=store, lifecycle_state_path=tmp_path / "lifecycle_state.json",
    )
    done, payload = pipeline._step_proc_mine(None)
    assert done is True, payload


def _assert_live(store: MemoryStore, record_id) -> None:
    row = _row_for(store.db.open_table(RECORDS_TABLE).to_pandas(), record_id)
    assert row is not None, "the record was deleted"
    assert not _is_tombstoned(row), (
        f"the record was hidden, tombstoned_at={row['tombstoned_at']!r}"
    )
    assert row["live"] == 1


def test_chunk_module_has_no_decay_settings():
    for name in (
        "decay_proc_chunks",
        "CHUNK_DECAY_AGE_DAYS",
        "CHUNK_DECAY_STALENESS_DAYS",
    ):
        assert not hasattr(chunk_module, name), f"the chunk module defines {name}"


def test_stale_procedural_chunk_stays_live(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path)
    chunk_id = _mint_old_chunk(store)

    _run_proc_mine(store, tmp_path, monkeypatch, now=_DECAY_NOW)

    _assert_live(store, chunk_id)


def test_reinforced_chunk_survives_same_decay_pass(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path)
    chunk_id = _mint_old_chunk(store, last_reviewed=_DECAY_NOW - timedelta(days=5))

    _run_proc_mine(store, tmp_path, monkeypatch, now=_DECAY_NOW)

    _assert_live(store, chunk_id)


def test_chunk_and_semantic_record_both_stay_live(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path)
    chunk_id = _mint_old_chunk(store)
    semantic_id = _insert_semantic_record(store, created_at=_MINT_TS, last_reviewed=_MINT_TS)

    _run_proc_mine(store, tmp_path, monkeypatch, now=_DECAY_NOW)

    _assert_live(store, chunk_id)
    _assert_live(store, semantic_id)


def test_repeated_nights_leave_the_chunk_live(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path)
    chunk_id = _mint_old_chunk(store)

    for now in (_DECAY_NOW, _DECAY_NOW + timedelta(days=365)):
        _run_proc_mine(store, tmp_path, monkeypatch, now=now)
        _assert_live(store, chunk_id)


def test_chunk_module_never_reads_erasure_env():
    repo_root = Path(__file__).resolve().parent.parent
    source = (repo_root / "src" / "iai_mcp" / "lilli" / "cycle" / "chunk.py").read_text(
        encoding="utf-8"
    )
    assert "IAI_MCP_ERASURE_" not in source
    assert "PYTEST_CURRENT_TEST" not in source

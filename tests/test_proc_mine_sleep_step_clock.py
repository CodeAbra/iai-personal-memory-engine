from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

import pandas as pd
import pytest

from iai_mcp.lifecycle_state import default_state, save_state
from iai_mcp.lilli.cycle import sleep_pipeline as _sleep_pipeline_pkg
from iai_mcp.lilli.cycle.chunk import persist_proc_chunk
from iai_mcp.lilli.cycle.proc_mine import MIN_DISTINCT_SESSIONS, PAIR_COUNT_FLOOR, CofirePairCandidate
from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline
from iai_mcp.store import RECORDS_TABLE, MemoryStore

_REAL_NOW = datetime.now(timezone.utc)
_MINT_TS = _REAL_NOW - timedelta(days=400)
_FUTURE_NOW = _REAL_NOW + timedelta(days=3650)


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


def _backdate(store: MemoryStore, record_id, *, created_at: datetime, last_reviewed: datetime) -> None:
    tbl = store.db.open_table(RECORDS_TABLE)
    tbl.update(
        where=f"id = '{record_id}'",
        values={
            "created_at": created_at.isoformat(),
            "last_reviewed": last_reviewed.isoformat(),
        },
    )


def _row_for(df: pd.DataFrame, rid) -> dict | None:
    sub = df[df["id"] == str(rid)]
    return None if sub.empty else sub.iloc[0].to_dict()


def _is_tombstoned(row: dict) -> bool:
    val = row.get("tombstoned_at")
    return val is not None and not pd.isna(val)


def _plant_aged_chunk(store: MemoryStore, pair: tuple[str, str]) -> UUID:
    chunk_id = persist_proc_chunk(store, _candidate(pair))
    assert chunk_id is not None
    _backdate(store, chunk_id, created_at=_MINT_TS, last_reviewed=_MINT_TS)
    return chunk_id


def _run_step(store: MemoryStore, tmp_path: Path, label: str) -> dict:
    lifecycle_path = tmp_path / f"lifecycle-{label}.json"
    save_state(default_state(), lifecycle_path)
    pipeline = SleepPipeline(store=store, lifecycle_state_path=lifecycle_path)

    done, payload = pipeline._step_proc_mine(interrupt_check=None)
    assert done is True
    return payload


def _assert_live(store: MemoryStore, chunk_id: UUID, leg: str) -> None:
    tbl = store.db.open_table(RECORDS_TABLE)
    row = _row_for(tbl.to_pandas(), chunk_id)
    assert row is not None, f"{leg}: the chunk was deleted"
    assert not _is_tombstoned(row), (
        f"{leg}: the chunk was hidden, tombstoned_at={row['tombstoned_at']!r}"
    )
    assert row["live"] == 1, f"{leg}: the chunk is not live"


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_aged_chunk_stays_live_whatever_the_clock_says(tmp_path, monkeypatch, driver):
    if driver == "lilli":
        pytest.importorskip("iai_mcp_native")
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", driver)
    store = MemoryStore(path=tmp_path / "operator-home" / ".iai-mcp")
    assert store.db.storage_driver == driver

    chunk_id = _plant_aged_chunk(store, ("alice", "bob"))

    payload = _run_step(store, tmp_path, "real")
    _assert_live(store, chunk_id, "real clock")
    assert payload["chunks_persisted"] == 0

    monkeypatch.setattr(_sleep_pipeline_pkg, "_utc_now", lambda: _FUTURE_NOW)
    payload = _run_step(store, tmp_path, "future")
    _assert_live(store, chunk_id, "future clock")
    assert payload["chunks_persisted"] == 0

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest

from iai_mcp.events import query_events
from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline
from iai_mcp.store import RECORDS_TABLE, MemoryStore
from iai_mcp.types import MemoryRecord

FROZEN_NOW = datetime(2026, 5, 16, 12, 0, tzinfo=timezone.utc)

HIGH_UTILITY_N = 5
LOW_UTILITY_N = 10
PROTECTED_N = 4
TOTAL_N = HIGH_UTILITY_N + LOW_UTILITY_N + PROTECTED_N

def _make_record(
    *,
    tier: str,
    centrality: float,
    pinned: bool,
    never_decay: bool,
    last_reviewed: datetime | None,
    created_at: datetime,
    embed_dim: int,
    literal_surface: str = "alice prefers tea over coffee",
    directive: bool = False,
) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tier=tier,
        literal_surface=literal_surface,
        aaak_index="",
        embedding=[0.01] * embed_dim,
        community_id=None,
        centrality=centrality,
        detail_level=1,
        pinned=pinned,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=last_reviewed,
        never_decay=never_decay,
        never_merge=False,
        provenance=[],
        created_at=created_at,
        updated_at=created_at,
        language="en",
        directive=directive,
    )

def _build_three_cohort_store(
    store: MemoryStore, now: datetime,
) -> dict[str, list[UUID]]:
    age_60d = now - timedelta(days=60)
    recent_review = now - timedelta(days=7)
    embed_dim = store._embed_dim

    cohort_ids: dict[str, list[UUID]] = {
        "high_utility": [],
        "low_utility": [],
        "protected": [],
    }

    for _ in range(HIGH_UTILITY_N):
        rec = _make_record(
            tier="episodic",
            centrality=0.5,
            pinned=False,
            never_decay=False,
            last_reviewed=recent_review,
            created_at=age_60d,
            embed_dim=embed_dim,
            literal_surface="alice's notes on graph topology stability",
        )
        store.insert(rec)
        cohort_ids["high_utility"].append(rec.id)

    for _ in range(LOW_UTILITY_N):
        rec = _make_record(
            tier="episodic",
            centrality=0.005,
            pinned=False,
            never_decay=False,
            last_reviewed=None,
            created_at=age_60d,
            embed_dim=embed_dim,
            literal_surface="bob mentioned the weather on a forgotten day",
        )
        store.insert(rec)
        cohort_ids["low_utility"].append(rec.id)

    for i in range(PROTECTED_N):
        is_pinned = i < 2
        is_never_decay = not is_pinned
        rec = _make_record(
            tier="episodic",
            centrality=0.005,
            pinned=is_pinned,
            never_decay=is_never_decay,
            last_reviewed=None,
            created_at=age_60d,
            embed_dim=embed_dim,
            literal_surface=(
                "alice locked this as a permanent reminder"
                if is_pinned
                else "bob marked this never_decay for the long memory"
            ),
        )
        store.insert(rec)
        cohort_ids["protected"].append(rec.id)

    return cohort_ids

@pytest.fixture
def iai_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.fail.Keyring")
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "test-forgetting-passphrase")
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / ".iai-mcp" / "lancedb"))
    import keyring.core

    keyring.core._keyring_backend = None
    yield tmp_path
    keyring.core._keyring_backend = None

@pytest.fixture
def pipeline(iai_home, tmp_path, monkeypatch):
    monkeypatch.setenv("IAI_MCP_ERASURE_DRY_RUN", "false")

    monkeypatch.setattr(
        "iai_mcp.lilli.cycle.sleep_pipeline._utc_now", lambda: FROZEN_NOW,
    )

    store = MemoryStore()
    cohort_ids = _build_three_cohort_store(store, FROZEN_NOW)

    tbl = store.db.open_table(RECORDS_TABLE)
    assert tbl.count_rows() == TOTAL_N, (
        f"three-cohort fixture must insert exactly {TOTAL_N} records, "
        f"got {tbl.count_rows()}"
    )

    pipe = SleepPipeline(
        store=store,
        lifecycle_state_path=tmp_path / "lifecycle_state.json",
    )
    return pipe, store, cohort_ids

def _row_for(df, rid: UUID) -> dict | None:
    sub = df[df["id"] == str(rid)]
    if sub.empty:
        return None
    return sub.iloc[0].to_dict()

def _is_tombstoned(row: dict) -> bool:
    import pandas as pd

    val = row.get("tombstoned_at")
    return val is not None and not pd.isna(val)

def _run_first_six_steps(pipe: SleepPipeline) -> None:
    for step in pipe._STEP_ORDER[:6]:
        done, payload = pipe._step_methods[step](None)
        assert done is True, f"{step.name}: {payload}"

def _texts_of(
    store: MemoryStore, cohort_ids: dict[str, list[UUID]],
) -> dict[UUID, str]:
    texts = {
        rid: store.get(rid).literal_surface
        for ids in cohort_ids.values()
        for rid in ids
    }
    assert len(texts) == TOTAL_N
    return texts

def _hidden_ids(store: MemoryStore, ids) -> set[UUID]:
    df = store.db.open_table(RECORDS_TABLE).to_pandas()
    rows = {rid: _row_for(df, rid) for rid in ids}
    return {
        rid for rid, row in rows.items()
        if row is not None and _is_tombstoned(row)
    }

def _assert_all_present(store: MemoryStore, ids) -> None:
    df = store.db.open_table(RECORDS_TABLE).to_pandas()
    gone = [rid for rid in ids if _row_for(df, rid) is None]
    assert not gone, f"{len(gone)} rows were deleted by a night of sleep"

def _assert_all_live(store: MemoryStore, texts: dict[UUID, str]) -> None:
    _assert_all_present(store, texts)
    hidden = _hidden_ids(store, texts)
    assert not hidden, f"{len(hidden)} rows were hidden by a night of sleep"
    df = store.db.open_table(RECORDS_TABLE).to_pandas()
    for rid, text in texts.items():
        assert _row_for(df, rid)["live"] == 1, f"row {rid} is not live"
        assert store.get(rid).literal_surface == text, f"row {rid} changed text"

def test_low_utility_cohort_stays_live_after_a_night(pipeline):
    pipe, store, cohort_ids = pipeline
    texts = _texts_of(store, cohort_ids)

    _run_first_six_steps(pipe)

    _assert_all_live(store, texts)

def test_protected_cohort_survives_multiple_passes(pipeline):
    pipe, store, cohort_ids = pipeline

    for pass_idx in range(3):
        _run_first_six_steps(pipe)

        tbl = store.db.open_table(RECORDS_TABLE)
        df = tbl.to_pandas()
        for rid in cohort_ids["protected"]:
            row = _row_for(df, rid)
            assert row is not None, (
                f"pass {pass_idx}: protected row {rid} disappeared"
            )
            assert not _is_tombstoned(row), (
                f"pass {pass_idx}: protected row {rid} was tombstoned; "
                f"protected carve-out failed. "
                f"pinned={row.get('pinned')} never_decay={row.get('never_decay')}"
            )

def test_nothing_is_dropped_on_a_night_past_seven_days(pipeline, monkeypatch):
    pipe, store, cohort_ids = pipeline
    texts = _texts_of(store, cohort_ids)

    _run_first_six_steps(pipe)
    hidden_after_first_night = _hidden_ids(store, texts)

    monkeypatch.setattr(
        "iai_mcp.lilli.cycle.sleep_pipeline._utc_now",
        lambda: FROZEN_NOW + timedelta(days=8),
    )
    _run_first_six_steps(pipe)

    _assert_all_present(store, texts)
    assert not hidden_after_first_night, (
        f"{len(hidden_after_first_night)} rows were hidden by the first night"
    )
    _assert_all_live(store, texts)

@pytest.mark.parametrize("dry_run", ["true", "false"])
def test_dry_run_variable_changes_nothing(
    iai_home, tmp_path, monkeypatch, dry_run,
):
    monkeypatch.setenv("IAI_MCP_ERASURE_DRY_RUN", dry_run)
    monkeypatch.setattr(
        "iai_mcp.lilli.cycle.sleep_pipeline._utc_now", lambda: FROZEN_NOW,
    )

    store = MemoryStore()
    cohort_ids = _build_three_cohort_store(store, FROZEN_NOW)
    texts = _texts_of(store, cohort_ids)
    pipe = SleepPipeline(
        store=store,
        lifecycle_state_path=tmp_path / "lifecycle_state.json",
    )

    _run_first_six_steps(pipe)

    _assert_all_live(store, texts)

def test_no_erasure_event_is_written(pipeline):
    pipe, store, _ = pipeline

    _run_first_six_steps(pipe)

    assert query_events(store, kind="hippo_compacted", limit=10), (
        "the night did not reach compaction"
    )
    for kind in ("erasure_agent_pass", "erasure_optimize_drops"):
        events = query_events(store, kind=kind, limit=10)
        assert events == [], f"{kind} event was written: {events}"

def test_directive_stays_live_after_a_night(
    iai_home, tmp_path, monkeypatch,
):
    monkeypatch.setenv("IAI_MCP_ERASURE_DRY_RUN", "false")
    monkeypatch.setattr(
        "iai_mcp.lilli.cycle.sleep_pipeline._utc_now", lambda: FROZEN_NOW,
    )

    store = MemoryStore()
    age_60d = FROZEN_NOW - timedelta(days=60)
    rec = _make_record(
        tier="episodic",
        centrality=0.005,
        pinned=False,
        never_decay=False,
        last_reviewed=None,
        created_at=age_60d,
        embed_dim=store._embed_dim,
        literal_surface="alice always wants terse commit messages",
        directive=True,
    )
    store.insert(rec)

    pipe = SleepPipeline(
        store=store,
        lifecycle_state_path=tmp_path / "lifecycle_state.json",
    )
    _run_first_six_steps(pipe)

    assert store.get(rec.id).directive is True
    _assert_all_live(store, {rec.id: "alice always wants terse commit messages"})

def test_retired_directive_stays_live_after_a_night(
    iai_home, tmp_path, monkeypatch,
):
    monkeypatch.setenv("IAI_MCP_ERASURE_DRY_RUN", "false")
    monkeypatch.setattr(
        "iai_mcp.lilli.cycle.sleep_pipeline._utc_now", lambda: FROZEN_NOW,
    )

    store = MemoryStore()
    embed_dim = store._embed_dim
    age_60d = FROZEN_NOW - timedelta(days=60)
    rec = _make_record(
        tier="episodic",
        centrality=0.005,
        pinned=False,
        never_decay=False,
        last_reviewed=None,
        created_at=age_60d,
        embed_dim=embed_dim,
        literal_surface="alice always wants terse commit messages",
        directive=True,
    )
    store.insert(rec)

    from iai_mcp.retrieve import contradict
    contradict(
        store, rec.id,
        "alice now prefers verbose commit messages",
        [0.9] * embed_dim,
    )

    assert store.get(rec.id).directive is False, "contradict must retire it"

    pipe = SleepPipeline(
        store=store,
        lifecycle_state_path=tmp_path / "lifecycle_state.json",
    )
    _run_first_six_steps(pipe)

    _assert_all_live(store, {rec.id: "alice always wants terse commit messages"})

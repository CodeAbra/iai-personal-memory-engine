from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pandas as pd
import pytest

from iai_mcp.core import dispatch
from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline
from iai_mcp.store import RECORDS_TABLE, MemoryStore
from iai_mcp.types import EMBED_DIM, MemoryRecord

FROZEN_NOW = datetime.now(timezone.utc)
CREATED_AT = FROZEN_NOW - timedelta(days=60)


def _native_available() -> bool:
    try:
        from iai_mcp_native import engine  # noqa: F401

        return True
    except ImportError:
        return False


_DRIVER_PARAMS = [
    pytest.param("stdlib", id="stdlib"),
    pytest.param(
        "lilli",
        id="lilli",
        marks=pytest.mark.skipif(
            not _native_available(),
            reason="iai_mcp_native.engine not installed (build the native "
            "wheel to run engine-driver tests)",
        ),
    ),
]


def _make_record(
    *,
    literal_surface: str,
    embedding: list[float],
    centrality: float = 0.005,
    pinned: bool = False,
    never_decay: bool = False,
    created_at: datetime = CREATED_AT,
    last_reviewed: datetime | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=literal_surface,
        aaak_index="",
        embedding=embedding,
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
        tags=[],
        language="en",
    )


def _read_last_reviewed(store: MemoryStore, record_id: UUID):
    with store.db._conn_lock:
        row = store.db._conn.execute(
            "SELECT last_reviewed FROM records WHERE id = ?",
            (str(record_id),),
        ).fetchone()
    return row[0] if row else None


def _row_for(df: pd.DataFrame, rid: UUID) -> dict | None:
    sub = df[df["id"] == str(rid)]
    if sub.empty:
        return None
    return sub.iloc[0].to_dict()


def _is_tombstoned(row: dict) -> bool:
    val = row.get("tombstoned_at")
    return val is not None and not pd.isna(val)


def _make_pipeline(store: MemoryStore, tmp_path, monkeypatch) -> SleepPipeline:
    monkeypatch.setattr(
        "iai_mcp.lilli.cycle.sleep_pipeline._utc_now", lambda: FROZEN_NOW,
    )
    monkeypatch.setattr(
        "iai_mcp.store._store._utc_now", lambda: FROZEN_NOW,
    )
    return SleepPipeline(
        store=store, lifecycle_state_path=tmp_path / "lifecycle_state.json",
    )


def _record_gate(failures: list[str], condition: bool, message: str) -> bool:
    if not condition:
        failures.append(message)
    return condition


@pytest.mark.parametrize("driver", _DRIVER_PARAMS)
def test_retrieval_stamps_only_the_recalled_record_and_both_survive(
    tmp_path, monkeypatch, driver,
):
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", driver)
    monkeypatch.setenv("IAI_MCP_ERASURE_DRY_RUN", "false")

    store = MemoryStore(path=tmp_path)
    assert store.db.storage_driver == driver
    pipe = _make_pipeline(store, tmp_path, monkeypatch)

    failures: list[str] = []

    treatment = _make_record(
        literal_surface="alice's note kept alive by being retrieved",
        embedding=[0.9] + [0.01] * (EMBED_DIM - 1),
    )
    store.insert(treatment)

    resp = dispatch(
        store,
        "memory_recall",
        {
            "cue": "alice's note kept alive by being retrieved",
            "session_id": "s1",
            "cue_embedding": treatment.embedding,
        },
    )

    hit_ids = {h["record_id"] for h in resp["hits"]}
    _record_gate(
        failures,
        str(treatment.id) in hit_ids,
        "the recall must return the treatment record before its stamp can be "
        f"asserted; got hits={hit_ids}",
    )

    control = _make_record(
        literal_surface="bob's note never retrieved, identical age otherwise",
        embedding=[0.01] * (EMBED_DIM - 1) + [0.9],
        created_at=CREATED_AT,
    )
    store.insert(control)

    treatment_stamp = _read_last_reviewed(store, treatment.id)
    control_stamp = _read_last_reviewed(store, control.id)
    stamp_landed = _record_gate(
        failures,
        treatment_stamp is not None,
        "retrieving a record must stamp last_reviewed on it; got None",
    )
    _record_gate(
        failures,
        control_stamp is None,
        "a record never retrieved must not carry a last_reviewed stamp; "
        f"got {control_stamp!r}",
    )
    if stamp_landed:
        stamp_text = str(treatment_stamp)
        _record_gate(
            failures,
            stamp_text.startswith(FROZEN_NOW.strftime("%Y-%m-%d")),
            "the stamp's on-disk text form must start with the recall date; "
            f"got {stamp_text!r}",
        )

    for step in pipe._STEP_ORDER[:6]:
        done, payload = pipe._step_methods[step](None)
        assert done is True, f"{step.name}: {payload}"

    tbl = store.db.open_table(RECORDS_TABLE)
    df = tbl.to_pandas()

    for name, rid in (("control", control.id), ("treatment", treatment.id)):
        row = _row_for(df, rid)
        if _record_gate(
            failures, row is not None, f"{name} record disappeared from the table",
        ):
            _record_gate(
                failures,
                not _is_tombstoned(row) and row["live"] == 1,
                f"{name} record must stay live through a night; got "
                f"tombstoned_at={row.get('tombstoned_at')!r} "
                f"live={row.get('live')!r}",
            )

    if failures:
        pytest.fail("\n".join(failures))


def test_two_recently_retrieved_records_form_a_replay_cluster(tmp_path, monkeypatch):
    store = MemoryStore(path=tmp_path)
    pipe = _make_pipeline(store, tmp_path, monkeypatch)

    failures: list[str] = []

    first = _make_record(
        literal_surface="alice's cluster-replay record one",
        embedding=[0.9] + [0.01] * (EMBED_DIM - 1),
    )
    second = _make_record(
        literal_surface="alice's cluster-replay record two",
        embedding=[0.01] * (EMBED_DIM - 1) + [0.9],
    )
    store.insert(first)
    store.insert(second)

    resp = dispatch(
        store,
        "memory_recall",
        {
            "cue": "alice's cluster-replay record one",
            "session_id": "s1",
            "cue_embedding": first.embedding,
        },
    )

    hit_ids = {h["record_id"] for h in resp["hits"]}
    _record_gate(
        failures,
        len(resp["hits"]) >= 2,
        f"the recall must return both records for a cluster to form; got {resp['hits']}",
    )
    _record_gate(
        failures,
        {str(first.id), str(second.id)} <= hit_ids,
        f"both records must be among the recall hits; got {hit_ids}",
    )

    first_stamp = _read_last_reviewed(store, first.id)
    second_stamp = _read_last_reviewed(store, second.id)
    _record_gate(
        failures,
        first_stamp is not None and second_stamp is not None,
        "both retrieved records must carry a last_reviewed stamp before "
        f"replay can see them; got {first_stamp!r}, {second_stamp!r}",
    )

    ok, payload = pipe._step_cluster_replay(None)
    assert ok is True, payload
    _record_gate(
        failures,
        payload.get("clusters_replayed", 0) >= 1,
        "cluster replay must count a cluster over two records retrieved "
        f"inside its lookback window; got {payload}",
    )

    if failures:
        pytest.fail("\n".join(failures))


def test_cluster_replay_forms_no_cluster_over_records_never_retrieved(
    tmp_path, monkeypatch,
):
    store = MemoryStore(path=tmp_path)
    pipe = _make_pipeline(store, tmp_path, monkeypatch)

    first = _make_record(
        literal_surface="bob's untouched record one",
        embedding=[0.9] + [0.01] * (EMBED_DIM - 1),
    )
    second = _make_record(
        literal_surface="bob's untouched record two",
        embedding=[0.01] * (EMBED_DIM - 1) + [0.9],
    )
    store.insert(first)
    store.insert(second)

    ok, payload = pipe._step_cluster_replay(None)
    assert ok is True, payload
    assert payload.get("clusters_replayed", 0) == 0, (
        f"records that were never retrieved must not form a replay cluster; got {payload}"
    )


def test_retrieval_reinforce_issues_exactly_one_records_update(tmp_path, monkeypatch):
    from iai_mcp.hippo._table import HippoTable

    monkeypatch.setenv("IAI_MCP_RECONSOLIDATION_DRY_RUN", "false")

    store = MemoryStore(path=tmp_path)
    record = _make_record(
        literal_surface="alice's record reinforced exactly once",
        embedding=[0.9] + [0.01] * (EMBED_DIM - 1),
    )
    store.insert(record)

    calls: list[tuple[str | None, str, dict]] = []
    orig_update = HippoTable.update

    def _spy_update(self, where, values):
        calls.append((getattr(self, "_name", None), where, dict(values)))
        return orig_update(self, where, values)

    monkeypatch.setattr(HippoTable, "update", _spy_update)

    store.reinforce_record(record.id, is_retrieval=True)

    records_calls = [c for c in calls if c[0] == "records"]
    assert len(records_calls) == 1, (
        "a retrieval reinforce must issue exactly one records-table update; "
        f"got {len(records_calls)}: {records_calls}"
    )
    values = records_calls[0][2]
    assert "last_reviewed" in values, (
        f"the single records update must carry last_reviewed; got {values!r}"
    )
    assert "labile_until" in values, (
        "when reconsolidation is live, the same update must also carry "
        f"labile_until rather than issuing a second statement; got {values!r}"
    )


def test_reinforce_without_retrieval_does_not_stamp(tmp_path, monkeypatch):
    store = MemoryStore(path=tmp_path)
    record = _make_record(
        literal_surface="bob's record reinforced without being retrieved",
        embedding=[0.9] + [0.01] * (EMBED_DIM - 1),
    )
    store.insert(record)

    store.reinforce_record(record.id)

    assert _read_last_reviewed(store, record.id) is None, (
        "reinforcement with is_retrieval=False must not stamp last_reviewed"
    )


def test_malformed_reconsolidation_config_does_not_cancel_the_stamp(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("IAI_MCP_LABILE_WINDOW_SEC", "not-a-number")

    store = MemoryStore(path=tmp_path)
    record = _make_record(
        literal_surface="alice's record reinforced under a broken config",
        embedding=[0.9] + [0.01] * (EMBED_DIM - 1),
    )
    store.insert(record)

    store.reinforce_record(record.id, is_retrieval=True)

    assert _read_last_reviewed(store, record.id) is not None, (
        "a malformed reconsolidation config must not cancel the last_reviewed stamp"
    )


def test_missing_column_error_degrades_without_raising(tmp_path, monkeypatch):
    from iai_mcp.errors import OperationalError
    from iai_mcp.hippo._table import HippoTable

    store = MemoryStore(path=tmp_path)
    record = _make_record(
        literal_surface="alice's record whose table lacks last_reviewed",
        embedding=[0.9] + [0.01] * (EMBED_DIM - 1),
    )
    store.insert(record)

    orig_update = HippoTable.update

    def _raise_missing_column(self, where, values):
        if getattr(self, "_name", None) == "records":
            raise OperationalError("no such column: last_reviewed")
        return orig_update(self, where, values)

    monkeypatch.setattr(HippoTable, "update", _raise_missing_column)

    store.reinforce_record(record.id, is_retrieval=True)

    assert _read_last_reviewed(store, record.id) is None, (
        "a missing-column error must degrade without ever writing the stamp"
    )


def test_unrelated_records_update_error_still_propagates(tmp_path, monkeypatch):
    from iai_mcp.errors import OperationalError
    from iai_mcp.hippo._table import HippoTable

    store = MemoryStore(path=tmp_path)
    record = _make_record(
        literal_surface="bob's record whose table update fails for an unrelated reason",
        embedding=[0.9] + [0.01] * (EMBED_DIM - 1),
    )
    store.insert(record)

    orig_update = HippoTable.update

    def _raise_unrelated(self, where, values):
        if getattr(self, "_name", None) == "records":
            raise OperationalError("disk I/O error")
        return orig_update(self, where, values)

    monkeypatch.setattr(HippoTable, "update", _raise_unrelated)

    with pytest.raises(OperationalError):
        store.reinforce_record(record.id, is_retrieval=True)

from __future__ import annotations

import base64
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import pytest

import iai_mcp.claude_cli
import iai_mcp.reconsolidation_critic
from iai_mcp import foresight, runtime_graph_cache
from iai_mcp.brainview import BrainView
from iai_mcp.capture import capture_turn
from iai_mcp.community import CommunityAssignment
from iai_mcp.core import _resident_feed, dispatch
from iai_mcp.embed import embedder_for_store
from iai_mcp.events import query_events
from iai_mcp.graph import MemoryGraph
from iai_mcp.hippo._table import HippoTable
from iai_mcp.lifecycle_event_log import LifecycleEventLog
from iai_mcp.lifecycle_state import default_state, load_state, save_state
from iai_mcp.lilli.cycle import sleep_pipeline as sp
from iai_mcp.lilli.cycle.chunk import persist_proc_chunk
from iai_mcp.lilli.cycle.proc_mine import (
    MIN_DISTINCT_SESSIONS,
    PAIR_COUNT_FLOOR,
    CofirePairCandidate,
)
from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline, SleepStep
from iai_mcp.memory_bank import bank_recall_substring, write_processed_salience_top_n
from iai_mcp.pipeline import _collect_graph_pool, _find_anti_hits, recall_for_response
from iai_mcp.session import _l2_segments, _rich_club_admission
from iai_mcp.store import (
    RECORDS_TABLE,
    MemoryStore,
    flush_edge_buffer,
    flush_record_buffer,
)
from iai_mcp.store._rank_index import rank_index_for
from iai_mcp.study import study_document
from iai_mcp.types import MemoryHit, MemoryRecord

DRIVERS = ("stdlib", "lilli")

LANTERN = "The spare lantern for the boathouse hangs on the hook behind the blue door."
BAKERY = "Alice orders the rye loaf from the bakery on Mill Road every Friday morning."
CHOIR = "The choir rehearses in the chapel hall on the second Wednesday of each month."
FERRY = "The last ferry to the island leaves the north pier at a quarter past nine."

STEP_VALUES = [1, 2, 4, 5, 3, 6, 7, 9, 10, 11, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]


def _no_claude(*_args, **_kwargs):
    raise AssertionError("a test must never start a paid Claude call")


@pytest.fixture(autouse=True)
def _isolated_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("IAI_DAEMON_SOCKET_PATH", str(tmp_path / "test.sock"))
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "alice-test-passphrase")
    monkeypatch.setenv("IAI_MCP_ERASURE_DRY_RUN", "false")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(iai_mcp.claude_cli, "invoke_claude_sync", _no_claude)
    monkeypatch.setattr(iai_mcp.claude_cli, "invoke_claude_once", _no_claude)
    monkeypatch.setattr(
        iai_mcp.reconsolidation_critic,
        "evaluate_batch_reconsolidation",
        lambda *_args, **_kwargs: {},
    )


@pytest.fixture
def driver() -> str:
    return "lilli"


@pytest.fixture
def store(tmp_path, monkeypatch, driver):
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", driver)
    opened = MemoryStore(path=tmp_path / "store")
    assert opened.db.storage_driver == driver
    yield opened
    opened.close()


def _pipeline(store, tmp_path) -> SleepPipeline:
    return SleepPipeline(
        store=store,
        lifecycle_state_path=tmp_path / "lifecycle_state.json",
        event_log=LifecycleEventLog(log_dir=tmp_path / "logs"),
    )


def _night(store, tmp_path, monkeypatch, *, days: int = 0) -> None:
    monkeypatch.setattr(
        sp, "_utc_now", lambda: datetime.now(timezone.utc) + timedelta(days=days),
    )
    result = _pipeline(store, tmp_path).run()
    assert result["failed_step"] is None, (result["failed_step"], result["error"])
    assert not result["interrupted"] and not result["quarantine_triggered"]
    assert len(result["completed_steps"]) == len(SleepStep)


def _cleanup(store, tmp_path) -> dict:
    done, payload = _pipeline(store, tmp_path)._step_hippo_cleanup(None)
    assert done is True
    return payload


def _capture(store, text: str, *, days_old: int = 0) -> UUID:
    stamp = datetime.now(timezone.utc) - timedelta(days=days_old)
    result = capture_turn(
        store, cue="", text=text, session_id="alice-chat", role="user",
        ts=stamp.isoformat(),
    )
    assert result["status"] == "inserted", result
    flush_record_buffer(store)
    return UUID(result["record_id"])


def _insert_row(store, monkeypatch, text: str, *, rid=None, tags=()) -> UUID:
    now = datetime.now(timezone.utc)
    record = MemoryRecord(
        id=rid or uuid4(),
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=list(embedder_for_store(store).embed(text)),
        community_id=None,
        centrality=0.0,
        detail_level=2,
        pinned=False,
        stability=0.5,
        difficulty=0.3,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=now,
        updated_at=now,
        tags=list(tags),
        language="en",
    )
    with monkeypatch.context() as patch:
        patch.setenv("IAI_MCP_PATSEP_DRY_RUN", "1")
        store.insert(record)
    flush_record_buffer(store)
    assert str(record.id) in _state(store)
    return record.id


def _hide(store, rid, stamp) -> None:
    store.db.open_table(RECORDS_TABLE).update(
        where=f"id = '{rid}'", values={"tombstoned_at": stamp, "live": 0},
    )
    store._invalidate_corpus_count("active")
    store.invalidate_exact_index()
    store.db._rebuild_index_from_sqlite()


def _state(store) -> dict:
    with store.db._conn_lock:
        rows = store.db._conn.execute(
            "SELECT id, tombstoned_at, live FROM records",
        ).fetchall()
    return {str(r["id"]): (r["tombstoned_at"], r["live"]) for r in rows}


def _live(store, ids) -> set:
    state = _state(store)
    return {rid for rid in ids if state.get(str(rid)) == (None, 1)}


def _texts(store, ids) -> dict:
    got = store.get_batch([UUID(str(i)) for i in ids])
    return {str(k): v.literal_surface for k, v in got.items()}


def _recalled(store, cue: str) -> set:
    response = dispatch(
        store, "memory_recall",
        {"cue": cue, "session_id": "s1", "budget_tokens": 4000},
    )
    return {hit["record_id"] for hit in response["hits"]}


def _searched(store, query: str) -> set:
    response = dispatch(store, "memory_search", {"query": query, "k": 24})
    return {hit["record_id"] for hit in response["hits"]}


def _edges(store) -> set:
    flush_edge_buffer(store)
    with store.db._conn_lock:
        rows = store.db._conn.execute(
            "SELECT src, dst, edge_type FROM edges",
        ).fetchall()
    return {(frozenset((str(r["src"]), str(r["dst"]))), str(r["edge_type"])) for r in rows}


def _link(store, rid, other, edge_type: str) -> tuple:
    if edge_type == "contradicts":
        store.add_contradicts_edge(rid, other)
    else:
        store.boost_edges([(rid, other)], delta=1.0, edge_type=edge_type)
    edge = (frozenset((str(rid), str(other))), edge_type)
    assert edge in _edges(store)
    return edge


def _save_progress(tmp_path, *, index: int, attempt: int = 0) -> None:
    record = default_state()
    record["sleep_cycle_progress"] = {
        "last_completed_index": index,
        "attempt": attempt,
        "last_error": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    save_state(record, tmp_path / "lifecycle_state.json")


def _stub_steps(monkeypatch, ran: list, *, done: bool, keep=()) -> None:
    real_methods = SleepPipeline._step_methods.fget

    def stub(step):
        def run_step(_interrupt_check):
            ran.append(step)
            return done, {}

        return run_step

    def methods(self):
        table = real_methods(self)
        return {s: m if s in keep else stub(s) for s, m in table.items()}

    monkeypatch.setattr(SleepPipeline, "_step_methods", property(methods))


@pytest.mark.parametrize("driver", DRIVERS)
def test_every_record_survives_a_month_of_nights(store, tmp_path, monkeypatch):
    note = tmp_path / "house.md"
    note.write_text(
        "The boiler in the basement loses pressure slowly and is topped up "
        "to one point four bar every six weeks.",
    )
    year_back = (datetime.now(timezone.utc) - timedelta(days=365)).timestamp()
    os.utime(note, (year_back, year_back))
    assert study_document(store, path=note, source_name="house.md")["inserted"] >= 1
    for text, age in ((LANTERN, 60), (BAKERY, 200), (CHOIR, 400)):
        _capture(store, text, days_old=age)
    flush_record_buffer(store)

    originals = list(_state(store))
    text_before = _texts(store, originals)
    assert len(originals) >= 4 and set(text_before) == set(originals)

    cut = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    exposed = store.db.open_table(RECORDS_TABLE).count_rows(
        filter=(
            "centrality < 0.02 "
            f"AND (last_reviewed IS NULL OR last_reviewed < '{cut}') "
            f"AND created_at < '{cut}' AND pinned = false AND never_decay = false "
            "AND tombstoned_at IS NULL AND (directive = 0 OR directive IS NULL)"
        ),
    )
    assert exposed == len(originals), "a record is recent, recalled or protected"

    record_deletes: list = []
    real_delete = HippoTable.delete

    def spy_delete(table, where):
        if table._name == RECORDS_TABLE:
            record_deletes.append(where)
        return real_delete(table, where)

    monkeypatch.setattr(HippoTable, "delete", spy_delete)

    for days in (0, 31, 32, 40):
        _night(store, tmp_path, monkeypatch, days=days)
        state = _state(store)
        assert {i: state.get(i) for i in originals} == dict.fromkeys(originals, (None, 1)), (
            f"night +{days} hid or deleted records"
        )

    assert record_deletes == []
    assert _texts(store, originals) == text_before
    for rid, text in text_before.items():
        assert rid in _recalled(store, text), text


@pytest.mark.parametrize("driver", DRIVERS)
def test_rows_hidden_with_a_bound_timestamp_come_back_recallable(
    store, tmp_path, monkeypatch,
):
    anchor = _capture(store, FERRY)
    fresh = _capture(store, LANTERN)
    aged = _capture(store, BAKERY)
    seen = datetime.now(timezone.utc)
    chunk = persist_proc_chunk(
        store,
        CofirePairCandidate(
            pair=("orchard_ledger", "frost_warning"),
            source="retrieval_cofired",
            count=PAIR_COUNT_FLOOR,
            session_count=MIN_DISTINCT_SESSIONS,
            sessions=frozenset({"s1", "s2", "s3"}),
            first_ts=seen,
            last_ts=seen,
        ),
    )
    flush_record_buffer(store)
    edge = _link(store, fresh, anchor, "hebbian")

    hidden = [fresh, aged, chunk]
    text_before = _texts(store, hidden)

    def assert_answered() -> None:
        for rid in (fresh, aged):
            assert str(rid) in _recalled(store, text_before[str(rid)])
        assert str(chunk) in _searched(store, text_before[str(chunk)])

    assert_answered()

    now = datetime.now(timezone.utc)
    _hide(store, fresh, now)
    _hide(store, aged, now - timedelta(days=30))
    _hide(store, chunk, now)
    store.close()
    store = MemoryStore(path=tmp_path / "store")
    assert str(aged) not in _recalled(store, text_before[str(aged)])

    _night(store, tmp_path, monkeypatch)

    state = _state(store)
    assert {r: state.get(str(r)) for r in hidden} == dict.fromkeys(hidden, (None, 1))
    assert _texts(store, hidden) == text_before
    assert_answered()
    assert edge in _edges(store)
    assert _cleanup(store, tmp_path).get("records_restored") == 0
    store.close()


@pytest.mark.parametrize("driver", DRIVERS)
def test_cycle_resumed_at_the_edge_sweep_restores_rows_with_their_links(
    store, tmp_path,
):
    hidden = _capture(store, LANTERN)
    friend = _capture(store, BAKERY)
    rival = _capture(store, CHOIR)
    edges = {
        _link(store, hidden, friend, "hebbian"),
        _link(store, hidden, rival, "contradicts"),
    }
    _hide(store, hidden, datetime.now(timezone.utc))
    _save_progress(tmp_path, index=2)

    result = _pipeline(store, tmp_path).run()

    assert edges <= _edges(store), "the sweep removed links of a row that was waiting"
    assert _live(store, [hidden]) == {hidden}
    assert result["failed_step"] is None, result["error"]
    assert result["completed_steps"][0] is SleepStep.HIPPO_CLEANUP


def test_failed_restore_skips_the_edge_sweep(store, tmp_path, monkeypatch):
    hidden = _capture(store, LANTERN)
    friend = _capture(store, BAKERY)
    edges = {_link(store, hidden, friend, "hebbian")}
    _hide(store, hidden, datetime.now(timezone.utc))
    real_update = HippoTable.update

    def refuse_unhide(table, where, values):
        if "tombstoned_at" in values and values["tombstoned_at"] is None:
            raise RuntimeError("no space left for the restore")
        return real_update(table, where, values)

    with monkeypatch.context() as patch:
        patch.setattr(HippoTable, "update", refuse_unhide)
        payload = _cleanup(store, tmp_path)

    assert edges <= _edges(store), "links of a still hidden row were swept"
    assert "error" in payload and "orphan_edges_deleted" not in payload

    payload = _cleanup(store, tmp_path)

    assert _live(store, [hidden]) == {hidden}
    assert edges <= _edges(store)
    assert payload.get("records_restored") == 1


def test_failure_between_restore_windows_keeps_what_came_back(
    store, tmp_path, monkeypatch,
):
    from iai_mcp.lilli.cycle.sleep_pipeline import _compact

    friend = _capture(store, CHOIR)
    cues = {_capture(store, LANTERN): LANTERN, _capture(store, BAKERY): BAKERY}
    edges = {_link(store, rid, friend, "hebbian") for rid in cues}
    for rid in cues:
        _hide(store, rid, datetime.now(timezone.utc))
    real_update = HippoTable.update
    unhides: list = []

    def fail_second_unhide(table, where, values):
        if "tombstoned_at" in values and values["tombstoned_at"] is None:
            unhides.append(where)
            if len(unhides) == 2:
                raise RuntimeError("no space left for the restore")
        return real_update(table, where, values)

    store.close()
    reopened = MemoryStore(path=tmp_path / "store")

    def in_vector_index(rid) -> bool:
        vec = list(embedder_for_store(reopened).embed(cues[rid]))
        return rid in {r.id for r, _ in reopened.query_similar(vec, k=10)}

    try:
        assert not any(in_vector_index(rid) for rid in cues)

        with monkeypatch.context() as patch:
            patch.setattr(_compact, "_RESTORE_CHUNK_SIZE", 1, raising=False)
            patch.setattr(HippoTable, "update", fail_second_unhide)
            payload = _cleanup(reopened, tmp_path)

        assert edges <= _edges(reopened), "links of a still hidden row were swept"
        assert "error" in payload and "orphan_edges_deleted" not in payload
        [back] = _live(reopened, cues)
        assert [rid for rid in cues if in_vector_index(rid)] == [back]
        traces = query_events(reopened, kind="hidden_records_restored", limit=5)
        assert [event["data"]["count"] for event in traces] == [1]

        payload = _cleanup(reopened, tmp_path)

        assert payload.get("records_restored") == 1
        assert _live(reopened, cues) == set(cues)
        assert all(in_vector_index(rid) for rid in cues)
        assert edges <= _edges(reopened)
    finally:
        reopened.close()


@pytest.mark.parametrize("driver", DRIVERS)
def test_rows_hidden_by_cleanup_commands_stay_hidden(store, tmp_path, monkeypatch):
    from iai_mcp.migrate._blob_quarantine import quarantine_notification_blobs
    from iai_mcp.migrate._cleanup import cleanup_idem_duplicates
    from iai_mcp.migrate._dedupe import migrate_dedupe_episodic_captures
    from iai_mcp.migrate._template_pollution import sweep_template_pollution

    root = tmp_path / "store"
    hidden: dict = {}
    survivors: list = []

    def run_command(seeded: list, command) -> None:
        command()
        state = _state(store)
        newly = [r for r in seeded if state[str(r)][0] is not None]
        assert len(newly) == 1, f"the command must hide exactly one row, hid {newly}"
        hidden[str(newly[0])] = state[str(newly[0])][0]
        survivors.extend(r for r in seeded if r not in newly)

    def twins(text: str, digit: str) -> list:
        tags = ["capture", "role:user", "idem:" + digit * 64]
        return [_insert_row(store, monkeypatch, text, tags=tags) for _ in range(2)]

    run_command(
        twins(CHOIR, "1"),
        lambda: migrate_dedupe_episodic_captures(store, dry_run=False),
    )
    run_command(
        twins(BAKERY, "2"),
        lambda: cleanup_idem_duplicates(store, apply=True, store_path=root),
    )
    blob = "<task-notification>\n<status>completed</status>\n</task-notification>"
    run_command(
        [_insert_row(store, monkeypatch, blob)],
        lambda: quarantine_notification_blobs(store, apply=True, store_path=root),
    )
    leak = _insert_row(store, monkeypatch, FERRY)
    run_command(
        [leak],
        lambda: sweep_template_pollution(
            store, apply=True, store_path=root, explicit_ids=[str(leak)],
        ),
    )
    text_before = _texts(store, hidden)
    assert len(hidden) == 4 and len(text_before) == 4

    for days in (0, 9):
        _night(store, tmp_path, monkeypatch, days=days)

    state = _state(store)
    assert {r: state.get(r) for r in hidden} == {r: (s, 0) for r, s in hidden.items()}
    assert [str(s)[10] for s in hidden.values()] == ["T"] * 4
    assert _texts(store, hidden) == text_before
    for rid, text in text_before.items():
        assert rid not in _recalled(store, text), text
    assert _live(store, survivors) == set(survivors)


@pytest.mark.parametrize(
    ("copies", "come_back"),
    [
        pytest.param(
            [(1, ("datetime", 5)), (2, ("datetime", 1))], {2}, id="hidden-last",
        ),
        pytest.param(
            [(1, ("datetime", 5)), (2, ("isoformat", 1))], set(), id="command-later",
        ),
        pytest.param(
            [(2, ("datetime", 1)), (1, ("datetime", 1))], {1}, id="same-stamp",
        ),
        pytest.param([(1, None), (2, ("datetime", 1))], set(), id="live-copy"),
        pytest.param(
            [(1, ("isoformat", 5)), (2, ("datetime", 1))], {2}, id="command-earlier",
        ),
    ],
)
@pytest.mark.parametrize("driver", DRIVERS)
def test_shared_turn_restores_only_the_copy_hidden_last(
    store, tmp_path, monkeypatch, copies, come_back,
):
    now = datetime.now(timezone.utc)
    tags = ["capture", "role:user", "idem:" + "a" * 64]
    ids = []
    for number, stamp in copies:
        rid = _insert_row(store, monkeypatch, CHOIR, rid=UUID(int=number), tags=tags)
        ids.append(rid)
        if stamp is not None:
            form, age_days = stamp
            when = now - timedelta(days=age_days)
            _hide(store, rid, when if form == "datetime" else when.isoformat())
    live_before = _live(store, ids)

    payload = _cleanup(store, tmp_path)

    assert _live(store, ids) == live_before | {UUID(int=n) for n in come_back}
    assert "error" not in payload
    assert payload.get("records_restored", 0) == len(come_back)


def _hidden_copies(store, monkeypatch, stamps) -> list:
    tags = ["capture", "role:user", "idem:" + "b" * 64]
    start = datetime.now(timezone.utc) - timedelta(days=len(stamps))
    ids = []
    for number, form in enumerate(stamps):
        rid = _insert_row(store, monkeypatch, CHOIR, tags=tags)
        when = start + timedelta(days=number)
        _hide(store, rid, when if form == "datetime" else when.isoformat())
        ids.append(rid)
    return ids


def _damage(store, rid, damage: str) -> None:
    column, value = {
        "unreadable": (
            "literal_surface",
            "iai:enc:v1:" + base64.b64encode(bytes(48)).decode("ascii"),
        ),
        "short-vector": ("embedding", bytes(40)),
    }[damage]
    with store.db._conn_lock:
        store.db._conn.execute(
            f"UPDATE records SET {column} = ? WHERE id = ?", (value, str(rid)),
        )


@pytest.mark.parametrize("window", [1, 400])
@pytest.mark.parametrize("damage", ["unreadable", "short-vector"])
@pytest.mark.parametrize("driver", DRIVERS)
def test_damaged_copy_leaves_the_turn_to_the_next_healthy_one(
    store, tmp_path, monkeypatch, damage, window,
):
    from iai_mcp.lilli.cycle.sleep_pipeline import _compact

    oldest, healthy, damaged = _hidden_copies(store, monkeypatch, ["datetime"] * 3)
    _damage(store, damaged, damage)
    monkeypatch.setattr(_compact, "_RESTORE_CHUNK_SIZE", window)

    payload = _cleanup(store, tmp_path)

    assert _live(store, [oldest, healthy, damaged]) == {healthy}
    assert payload.get("records_restored") == 1
    assert _cleanup(store, tmp_path).get("records_restored") == 0
    assert _live(store, [oldest, healthy, damaged]) == {healthy}


@pytest.mark.parametrize("window", [1, 400])
@pytest.mark.parametrize("damage", [None, "short-vector"])
@pytest.mark.parametrize("driver", DRIVERS)
def test_copy_the_user_sent_to_fade_keeps_its_duplicates_hidden(
    store, tmp_path, monkeypatch, damage, window,
):
    from iai_mcp.lilli.cycle.sleep_pipeline import _compact

    older, asked = _hidden_copies(store, monkeypatch, ["datetime"] * 2)
    store.append_provenance(
        asked,
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "cue": "user-forget-hint",
            "session_id": "brainview",
        },
    )
    if damage is not None:
        _damage(store, asked, damage)
    monkeypatch.setattr(_compact, "_RESTORE_CHUNK_SIZE", window)

    payload = _cleanup(store, tmp_path)

    assert _live(store, [older, asked]) == set()
    assert payload.get("records_restored") == 0


@pytest.mark.parametrize("window", [1, 400])
@pytest.mark.parametrize("driver", DRIVERS)
def test_rows_of_no_captured_turn_all_come_back(store, tmp_path, monkeypatch, window):
    from iai_mcp.lilli.cycle.sleep_pipeline import _compact

    ids = [_insert_row(store, monkeypatch, text) for text in (LANTERN, BAKERY)]
    for rid in ids:
        _hide(store, rid, datetime.now(timezone.utc))
    monkeypatch.setattr(_compact, "_RESTORE_CHUNK_SIZE", window)

    payload = _cleanup(store, tmp_path)

    assert _live(store, ids) == set(ids)
    assert payload.get("records_restored") == 2


@pytest.mark.parametrize("driver", DRIVERS)
def test_row_still_waiting_for_its_vector_comes_back(store, tmp_path):
    rid, now = uuid4(), datetime.now(timezone.utc)
    store.db.insert_pending_row(
        record_id=str(rid), tier="episodic", literal_surface=LANTERN,
        tags_json='["capture", "role:user"]', provenance_json="[]",
        created_at=now.isoformat(), updated_at=now.isoformat(),
    )
    _hide(store, rid, now)

    assert _cleanup(store, tmp_path).get("records_restored") == 1
    assert _live(store, [rid]) == {rid}


@pytest.mark.parametrize("driver", DRIVERS)
def test_restore_reads_only_copies_that_may_come_back(store, tmp_path, monkeypatch):
    from iai_mcp.lilli.cycle.sleep_pipeline import _compact

    older, on_purpose = _hidden_copies(store, monkeypatch, ["datetime", "isoformat"])
    alone = _capture(store, LANTERN)
    _hide(store, alone, datetime.now(timezone.utc))
    command_only = _capture(store, BAKERY)
    _hide(store, command_only, datetime.now(timezone.utc).isoformat())
    asked_for: list = []
    real_get_batch = store.get_batch

    def get_batch(ids, **kwargs):
        asked_for.extend(ids)
        return real_get_batch(ids, **kwargs)

    monkeypatch.setattr(_compact, "_RESTORE_CHUNK_SIZE", 1)
    monkeypatch.setattr(store, "get_batch", get_batch)

    _cleanup(store, tmp_path)

    assert asked_for == [alone]
    assert _live(store, [older, on_purpose, alone, command_only]) == {alone}


@pytest.mark.parametrize("driver", DRIVERS)
def test_hidden_text_is_not_written_for_recall_without_the_service(store, tmp_path):
    hidden = _capture(store, LANTERN)
    kept = _capture(store, BAKERY)
    _hide(store, hidden, datetime.now(timezone.utc).isoformat())

    write_processed_salience_top_n(store)

    written = (
        tmp_path / ".iai-mcp" / ".memory-bank" / "processed" / "salience-top-N.jsonl"
    ).read_text(encoding="utf-8")
    assert str(kept) in written and str(hidden) not in written
    assert LANTERN not in written

    def recalled(text: str) -> list:
        found = bank_recall_substring(text, include_recent=False)
        return [hit["record_id"] for hit in found["hits"]]

    assert recalled(BAKERY) == [str(kept)]
    assert recalled(LANTERN) == []


@pytest.mark.parametrize("driver", DRIVERS)
def test_record_the_user_sent_to_fade_stays_hidden(store, tmp_path):
    asked = _capture(store, LANTERN)
    withdrawn = _capture(store, BAKERY)
    untouched = _capture(store, CHOIR)
    for rid, cues in (
        (asked, ("user-rescue", "user-forget-hint")),
        (withdrawn, ("user-forget-hint", "user-rescue")),
    ):
        for cue in cues:
            store.append_provenance(
                rid,
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "cue": cue,
                    "session_id": "brainview",
                },
            )
        assert [p["cue"] for p in store.get(rid).provenance][-2:] == list(cues)
    for rid in (asked, withdrawn, untouched):
        _hide(store, rid, datetime.now(timezone.utc))

    payload = _cleanup(store, tmp_path)

    assert _live(store, [asked, withdrawn, untouched]) == {withdrawn, untouched}
    assert _state(store)[str(asked)][0] is not None
    assert payload.get("records_restored") == 2


def test_erasure_environment_variables_are_ignored(store, tmp_path, monkeypatch):
    ids = [_capture(store, text) for text in (LANTERN, BAKERY, CHOIR)]
    for suffix in (
        "CENTRALITY_THRESHOLD",
        "AGE_DAYS",
        "RETRIEVAL_WINDOW_DAYS",
        "TOMBSTONE_TTL_SEC",
        "DRY_RUN",
    ):
        monkeypatch.setenv(f"IAI_MCP_ERASURE_{suffix}", "abc")

    _night(store, tmp_path, monkeypatch)

    assert _live(store, ids) == set(ids)


def test_every_saved_position_resumes_at_the_following_step(tmp_path, monkeypatch):
    ran: list = []
    _stub_steps(monkeypatch, ran, done=False)
    resumed = {}
    for position in range(21):
        ran.clear()
        _save_progress(tmp_path, index=position)
        _pipeline(None, tmp_path).run()
        resumed[position] = list(ran)

    expected = {p: [SleepStep(STEP_VALUES[(p + 1) % 21])] for p in range(21)}
    assert resumed == expected


def test_cycle_with_two_failed_attempts_on_the_reserved_slot_completes(
    tmp_path, monkeypatch,
):
    ran: list = []
    _stub_steps(monkeypatch, ran, done=True, keep=(SleepStep(6),))
    _save_progress(tmp_path, index=4, attempt=2)

    result = _pipeline(None, tmp_path).run()

    assert (result["failed_step"], result["quarantine_triggered"]) == (None, False), (
        result["error"]
    )
    assert load_state(tmp_path / "lifecycle_state.json")["sleep_cycle_progress"] is None


@pytest.mark.parametrize("driver", DRIVERS)
def test_hidden_stamp_keeps_its_separator(store, tmp_path, monkeypatch, driver):
    bound = _capture(store, LANTERN)
    text = _capture(store, BAKERY)
    _hide(store, bound, datetime.now(timezone.utc))
    _hide(store, text, datetime.now(timezone.utc).isoformat())

    def separators(opened) -> list:
        state = _state(opened)
        return [str(state[str(r)][0])[10] for r in (bound, text)]

    assert separators(store) == [" ", "T"]

    if driver == "stdlib":
        from iai_mcp.migrate import migrate_sqlite_to_lilli

        source = store.db._db_path
        store.close()
        target = tmp_path / "migrated"
        migrate_sqlite_to_lilli(source, target)
        monkeypatch.setenv("IAI_MCP_STORE", str(target))
        migrated = MemoryStore(path=target)
        try:
            assert target in Path(migrated.db._db_path).parents
            assert migrated.db.storage_driver == "lilli"
            assert separators(migrated) == [" ", "T"]
        finally:
            migrated.close()


@pytest.mark.parametrize("driver", DRIVERS)
def test_damaged_hidden_rows_do_not_block_the_others(store, tmp_path):
    unreadable = _capture(store, LANTERN)
    torn = _capture(store, BAKERY)
    short = _capture(store, CHOIR)
    healthy = _capture(store, FERRY)
    damaged = [unreadable, torn, short]
    for rid in (*damaged, healthy):
        _hide(store, rid, datetime.now(timezone.utc))
    not_a_ciphertext = "iai:enc:v1:" + base64.b64encode(bytes(48)).decode("ascii")
    with store.db._conn_lock:
        for column, value, rid in (
            ("literal_surface", not_a_ciphertext, unreadable),
            ("embedding", bytes(10), torn),
            ("embedding", bytes(40), short),
        ):
            store.db._conn.execute(
                f"UPDATE records SET {column} = ? WHERE id = ?", (value, str(rid)),
            )
    assert store.get_batch([unreadable]) == {}

    payload = _cleanup(store, tmp_path)

    assert _live(store, [healthy]) == {healthy}
    assert str(healthy) in _recalled(store, FERRY)
    state = _state(store)
    assert all(state[str(r)][0] is not None and state[str(r)][1] == 0 for r in damaged)
    assert "error" not in payload
    assert payload.get("records_restored") == 1
    store.db._rebuild_index_from_sqlite()
    assert _cleanup(store, tmp_path).get("records_restored") == 0
    assert _live(store, damaged) == set()


@pytest.mark.parametrize("driver", DRIVERS)
def test_record_hidden_from_the_dashboard_stays_hidden_until_brought_back(
    store, tmp_path, monkeypatch,
):
    protected = _capture(store, LANTERN)
    ordinary = _capture(store, BAKERY)
    store.db.open_table(RECORDS_TABLE).update(
        where=f"id = '{protected}'", values={"never_decay": True},
    )
    ids = [protected, ordinary]
    text_before = _texts(store, ids)
    for rid in ids:
        assert str(rid) in _recalled(store, text_before[str(rid)])

    view = BrainView(store)
    for rid in ids:
        view.forget_hint(str(rid))
    assert _live(store, ids) == set(), "the click left the record in recall"
    stamps = {r: _state(store)[str(r)][0] for r in ids}
    assert [str(s)[10] for s in stamps.values()] == ["T", "T"]

    for days in (0, 31):
        _night(store, tmp_path, monkeypatch, days=days)

    state = _state(store)
    assert {r: state.get(str(r)) for r in ids} == {r: (stamps[r], 0) for r in ids}
    assert _texts(store, ids) == text_before
    for rid in ids:
        assert str(rid) not in _recalled(store, text_before[str(rid)])

    for rid in ids:
        assert view.rescue(str(rid))["status"] == "rescued"
        assert str(rid) in _recalled(store, text_before[str(rid)])

    _night(store, tmp_path, monkeypatch, days=32)
    assert _live(store, ids) == set(ids)


@pytest.mark.parametrize("graph_built", [True, False])
@pytest.mark.parametrize("driver", DRIVERS)
def test_hide_and_bring_back_reach_every_warm_recall_index(
    store, tmp_path, monkeypatch, caplog, graph_built,
):
    said_at = datetime.now(timezone.utc).isoformat()

    def say(target, text: str, stamp: str) -> dict:
        result = capture_turn(
            target, cue="", text=text, session_id="alice-chat", role="user", ts=stamp,
        )
        flush_record_buffer(target)
        return result

    turn = UUID(say(store, LANTERN, said_at)["record_id"])
    plain = _insert_row(store, monkeypatch, CHOIR)
    neighbor = _capture(store, BAKERY)
    for rid in (turn, plain):
        _link(store, rid, neighbor, "hebbian")
    texts = {str(turn): LANTERN, str(plain): CHOIR}

    def answered(target, cue: str) -> set:
        response = dispatch(
            target, "memory_recall",
            {"cue": cue, "session_id": "s1", "budget_tokens": 4000},
        )
        return {h["record_id"] for h in response["hits"] + response["anti_hits"]}

    def recent(target) -> set:
        response = dispatch(target, "episodes_recent", {"n": 20})
        return {t["record_id"] for t in response["turns"]}

    def session_start(target) -> str:
        if not graph_built:
            return ""
        payload = dispatch(target, "session_start_payload", {"session_id": "s1"})
        payload.pop("live_state", None)
        return json.dumps(payload)

    def assert_hidden(target) -> None:
        started = session_start(target)
        for rid, text in texts.items():
            assert text[:30] not in started, f"session start still shows {text!r}"
            assert rid not in answered(target, text), f"recall still answers {text!r}"
            assert rid not in answered(target, BAKERY), f"a link still serves {text!r}"
            assert rid not in _searched(target, text), f"search still finds {text!r}"
        assert str(turn) not in recent(target)
        assert str(neighbor) in answered(target, BAKERY)

    def assert_recallable(target) -> None:
        for rid, text in texts.items():
            assert rid in answered(target, text), f"recall does not answer {text!r}"
            assert rid in _searched(target, text), f"search does not find {text!r}"
        assert str(turn) in recent(target)

    session_start(store)
    assert_recallable(store)
    assert (getattr(store, "_warm_graph_bundle", None) is not None) is graph_built
    assert runtime_graph_cache._cache_path(store).exists() is graph_built
    assert store._lexical_idx.generation is not None
    assert store._recency_buffer.is_warm
    resident = rank_index_for(store)
    _resident_feed(resident, store.get_batch([UUID(r) for r in texts], decode="rank"))
    assert all(resident.resident.get(UUID(r)) is not None for r in texts)

    view = BrainView(store)
    for rid in texts:
        view.forget_hint(rid)
    assert_hidden(store)
    assert all(resident.resident.get(UUID(r)) is None for r in texts)

    def assert_linked(target) -> None:
        if not graph_built:
            return
        graph = target._warm_graph_bundle[0][0]
        for rid in texts:
            assert str(neighbor) in graph._adj.get(rid, {}), "it came back unlinked"

    for rid in texts:
        assert view.rescue(rid)["status"] == "rescued"
    assert_linked(store)
    assert_recallable(store)
    for rid in texts:
        view.forget_hint(rid)
    assert_hidden(store)

    store._warm_graph_bundle = None
    assert_hidden(store)

    say(store, FERRY, datetime.now(timezone.utc).isoformat())
    assert_hidden(store)

    assert say(store, LANTERN, said_at)["status"] != "inserted"
    assert_hidden(store)

    store.close()
    reopened = MemoryStore(path=tmp_path / "store")
    try:
        assert_hidden(reopened)
        reopened.db._rebuild_index_from_sqlite()

        view = BrainView(reopened)
        for rid in texts:
            assert view.rescue(rid)["status"] == "rescued"
        assert_linked(reopened)
        assert_recallable(reopened)

        say(reopened, "The garden gate key sits under the clay pot.",
            datetime.now(timezone.utc).isoformat())
        assert_recallable(reopened)
    finally:
        reopened.close()
    assert "recall index sync failed" not in caplog.text


@pytest.mark.parametrize("driver", DRIVERS)
def test_replaced_document_text_comes_back_and_is_recallable_again(store, tmp_path):
    part_a = " ".join(
        f"The orchard ledger notes that row {n} of the pear trees is pruned in "
        "February and fed with compost in April."
        for n in range(1, 8)
    )
    part_b = (
        "The greenhouse thermostat by the north door is set to fourteen degrees at "
        "night, the vents open by themselves above twenty six degrees, the misting "
        "line runs for three minutes every two hours in July, the seed potatoes wait "
        "in shallow crates under the north window until the soil has warmed, the "
        "watering cans hang from the three iron hooks by the gate, and the spare "
        "fuse for the circulation fan is kept in the blue tin beside the seed trays "
        "on the second shelf."
    )
    whole = f"{part_a} {part_b}"
    assert study_document(store, text=whole, source_name="garden.md")["inserted"] == 2
    texts = _texts(store, _state(store))
    [replaced] = [UUID(i) for i, t in texts.items() if "blue tin" in t]
    replaced_text = texts[str(replaced)]

    study_document(store, text=part_a, source_name="garden.md")
    assert "restudy-supersede" in [p.get("cue") for p in store.get(replaced).provenance]

    _hide(store, replaced, datetime.now(timezone.utc))
    _cleanup(store, tmp_path)
    assert _live(store, [replaced]) == {replaced}

    study_document(store, text=whole, source_name="garden.md")

    assert str(replaced) in _recalled(store, replaced_text)
    assert list(_texts(store, _state(store)).values()).count(replaced_text) == 1


def test_restore_leaves_a_trace(store, tmp_path):
    ids = [_capture(store, LANTERN), _capture(store, BAKERY)]

    def traces() -> list:
        return query_events(store, kind="hidden_records_restored", limit=5)

    _cleanup(store, tmp_path)
    assert traces() == []

    for rid in ids:
        _hide(store, rid, datetime.now(timezone.utc))
    _cleanup(store, tmp_path)

    assert _live(store, ids) == set(ids)
    assert [event["data"]["count"] for event in traces()] == [2]

    _cleanup(store, tmp_path)
    assert len(traces()) == 1


ORCHARD = "The quince tree by the gate is pruned after the first hard frost."


@pytest.mark.parametrize("driver", DRIVERS)
def test_hide_reaches_a_capture_still_in_the_write_buffer(store, monkeypatch):
    monkeypatch.setenv("IAI_MCP_TEST_NO_AUTOFLUSH", "1")
    result = capture_turn(
        store, cue="", text=ORCHARD, session_id="alice-chat", role="user",
    )
    rid = result["record_id"]
    assert rid not in _state(store), "the capture is already on disk"

    assert BrainView(store).forget_hint(rid)["status"] == "hidden"
    flush_record_buffer(store)

    assert _state(store)[rid][1] == 0


@pytest.mark.parametrize("driver", DRIVERS)
def test_brought_back_record_returns_to_the_rebuilt_vector_index(store):
    rid = _capture(store, ORCHARD)
    vector = list(embedder_for_store(store).embed(ORCHARD))

    def nearest() -> set:
        return {record.id for record, _cos in store.query_similar(vector, k=5)}

    view = BrainView(store)
    view.forget_hint(str(rid))
    store.db._rebuild_index_from_sqlite()
    assert rid not in nearest()

    view.rescue(str(rid))

    assert rid in nearest()


@pytest.mark.parametrize("driver", DRIVERS)
def test_brought_back_turn_returns_to_the_recent_markers(store):
    rid = _capture(store, ORCHARD)

    def marked() -> set:
        return {record.id for record in store.recent_pending_markers(n=20)}

    assert rid in marked() and store._recency_buffer.is_warm
    view = BrainView(store)
    view.forget_hint(str(rid))
    assert rid not in marked()

    view.rescue(str(rid))

    assert rid in marked()


def _found_by_word(store, word: str) -> set:
    return {record.id for record, _score in store.lexical_search(word, k=10)}


@pytest.mark.parametrize("driver", DRIVERS)
def test_brought_back_record_stays_findable_by_its_words(store):
    rid = _capture(store, ORCHARD)
    assert rid in _found_by_word(store, "quince")
    view = BrainView(store)
    view.forget_hint(str(rid))
    assert rid not in _found_by_word(store, "quince")

    view.rescue(str(rid))
    _capture(store, FERRY)

    assert rid in _found_by_word(store, "quince")


@pytest.mark.parametrize("driver", DRIVERS)
def test_word_search_skips_a_row_the_index_still_holds(store):
    rid = _capture(store, ORCHARD)
    assert rid in _found_by_word(store, "quince")
    BrainView(store).forget_hint(str(rid))
    _capture(store, FERRY)
    assert str(rid) in {i for i, _s in store.lexical_query_warm("quince")}

    assert rid not in _found_by_word(store, "quince")


@pytest.mark.parametrize("driver", DRIVERS)
def test_hide_drops_the_record_from_the_warm_graph_and_exact_index(store):
    rid = _capture(store, ORCHARD)
    _capture(store, FERRY)
    dispatch(store, "session_start_payload", {"session_id": "s1"})
    graph = store._warm_graph_bundle[0][0]
    vector = list(embedder_for_store(store).embed(ORCHARD))

    def exact() -> set:
        return {found for found, _cos in store.exact_top_k(vector, k=5)}

    assert graph.has_node(rid) and rid in exact()

    BrainView(store).forget_hint(str(rid))

    assert not graph.has_node(rid)
    assert rid not in exact()


@pytest.mark.parametrize("driver", DRIVERS)
def test_recall_skips_a_hidden_record_the_stored_rich_club_names(store, monkeypatch):
    rid = _capture(store, ORCHARD)
    _capture(store, FERRY)
    real = runtime_graph_cache.load_recall_structural

    def naming_the_record(target):
        assignment, _club, *rest = real(target)
        return (assignment, [rid], *rest)

    monkeypatch.setattr(runtime_graph_cache, "load_recall_structural", naming_the_record)
    monkeypatch.setattr(store, "query_similar", lambda *_a, **_k: [])
    monkeypatch.setattr(store, "exact_top_k", lambda *_a, **_k: [])
    assert str(rid) in _recalled(store, ORCHARD)

    BrainView(store).forget_hint(str(rid))

    assert str(rid) not in _recalled(store, ORCHARD)


@pytest.mark.parametrize("driver", DRIVERS)
def test_session_start_segments_skip_hidden_records(store):
    rid = _capture(store, ORCHARD)
    community = uuid4()
    assignment = CommunityAssignment(
        top_communities=[community], mid_regions={community: [rid]},
    )

    def segments() -> tuple:
        members = " ".join(_l2_segments(store, assignment))
        hubs = [row[0] for row in _rich_club_admission(store, [rid], budget=1000)]
        return "quince" in members, rid in hubs

    assert segments() == (True, True)

    BrainView(store).forget_hint(str(rid))

    assert segments() == (False, False)


@pytest.mark.parametrize("driver", DRIVERS)
def test_next_turn_pack_does_not_quote_a_hidden_correction(store):
    old = _capture(store, ORCHARD)
    new = _capture(store, "The quince tree by the gate was felled in March.")
    store.add_contradicts_edge(old, new)

    def packed() -> str:
        lines: list = []
        foresight._pack_candidates(
            store, [(store.get(old), 0.9)], {}, start=0, slot_limit=1,
            session_id="today", min_cos=0.1, blocked=set(), seen_surfaces=set(),
            lines=lines, packed_ids=[], report=defaultdict(int), used_chars=0,
            budget_chars=4000, now_dt=datetime.now(timezone.utc),
        )
        return " ".join(lines)

    assert "felled" in packed()

    BrainView(store).forget_hint(str(new))

    assert "contradicted" in packed() and "felled" not in packed()


@pytest.mark.parametrize("driver", DRIVERS)
def test_anti_hits_skip_a_hidden_record(store):
    old = _capture(store, ORCHARD)
    new = _capture(store, "The quince tree by the gate was felled in March.")
    store.add_contradicts_edge(old, new)
    seed = MemoryHit(
        record_id=old, score=0.9, reason="seed", literal_surface=ORCHARD,
        adjacent_suggestions=[],
    )

    def against() -> list:
        return [h.record_id for h in _find_anti_hits([seed], store, MemoryGraph())]

    assert against() == [new]

    BrainView(store).forget_hint(str(new))

    assert against() == []


@pytest.mark.parametrize("driver", DRIVERS)
def test_graph_without_vectors_does_not_offer_a_hidden_record(store):
    kept = _capture(store, FERRY)
    hidden = _capture(store, ORCHARD)
    graph = MemoryGraph()
    for rid in (kept, hidden):
        graph.add_node(rid, community_id=None, embedding=[])

    def pool() -> set:
        return set(_collect_graph_pool(graph, {}, store)[0])

    assert pool() == {kept, hidden}

    _hide(store, hidden, datetime.now(timezone.utc).isoformat())

    assert pool() == {kept}


@pytest.mark.parametrize("driver", DRIVERS)
def test_recall_over_a_graph_without_texts_skips_a_hidden_record(store, monkeypatch):
    kept = _capture(store, FERRY)
    hidden = _insert_row(store, monkeypatch, ORCHARD)
    embedder = embedder_for_store(store)
    graph = MemoryGraph()
    for rid in (kept, hidden):
        graph.add_node(rid, community_id=None, embedding=store.get(rid).embedding)

    def answered() -> set:
        response = recall_for_response(
            store=store, graph=graph, assignment=CommunityAssignment(),
            rich_club=[], embedder=embedder, cue=ORCHARD, session_id="s1",
            budget_tokens=4000,
        )
        return {hit.record_id for hit in response.hits}

    assert hidden in answered()

    _hide(store, hidden, datetime.now(timezone.utc).isoformat())

    assert hidden not in answered() and kept in answered()


@pytest.mark.parametrize("driver", DRIVERS)
def test_picture_does_not_draw_an_older_hidden_neighbour_as_live(store, monkeypatch):
    anchor = _capture(store, FERRY)
    linked = _insert_row(store, monkeypatch, ORCHARD)
    _link(store, anchor, linked, "hebbian")
    view = BrainView(store)

    def drawn() -> set:
        return {node["id"] for node in view.graph_direct()["nodes"]}

    assert str(linked) in drawn()
    table = store.db.open_table(RECORDS_TABLE)
    table.update(
        where=f"id = '{linked}'",
        values={"tombstoned_at": "2026-01-01T00:00:00+00:00", "live": 0},
    )
    for n in range(40):
        later = _insert_row(store, monkeypatch, f"Ledger line {n}: crate {n * 7} is full.")
        table.update(
            where=f"id = '{later}'",
            values={"tombstoned_at": "2026-02-01T00:00:00+00:00", "live": 0},
        )

    assert str(linked) not in drawn()

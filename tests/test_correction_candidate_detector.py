from __future__ import annotations

import ast
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from iai_mcp.store import MemoryStore, flush_record_buffer
from iai_mcp.types import EMBED_DIM, MemoryRecord

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CAPTURE_PY = _REPO_ROOT / "src" / "iai_mcp" / "capture.py"

_FORBIDDEN_IMPORT_SUBSTR = "contradict"
_FORBIDDEN_ATTR = "add_contradicts_edge"


def _select_driver(driver: str, monkeypatch) -> None:
    if driver == "lilli":
        try:
            import iai_mcp_native  # noqa: F401, PLC0415
        except ImportError:
            pytest.skip("iai_mcp_native not built")
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    else:
        monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)


def _record(text: str) -> MemoryRecord:
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=[0.01] * EMBED_DIM,
        community_id=None,
        centrality=0.0,
        detail_level=2,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[{"ts": now.isoformat(), "cue": "seed", "session_id": "-", "role": "assistant"}],
        created_at=now,
        updated_at=now,
        tags=[],
        language="en",
    )


def _mark_surfaced(store: MemoryStore, session_id: str, record_id, *, age_sec: float = 0.0) -> None:
    from iai_mcp import foresight

    foresight._save_state(
        store,
        {"session_id": session_id, "served": {str(record_id): time.time() - age_sec}},
    )


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_correction_turn_with_surfaced_belief_queues_one_candidate(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-correction-1"

    surfaced = _record("The meeting is on Tuesday.")
    store.insert(surfaced)
    flush_record_buffer(store)
    _mark_surfaced(store, session, surfaced.id)

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import pending_questions

    result = capture_turn(
        store, cue="", text="нет, правильно — встреча в среду",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)
    assert result["status"] == "inserted"

    qs = pending_questions(store, session_id=session)
    assert len(qs) == 1
    assert str(surfaced.id) in [str(t) for t in qs[0].triggered_by_record_ids]

    edges = store.incident_edges([surfaced.id], edge_types=["contradicts"], top_k=None)
    assert not any(edges.values())


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_queued_candidate_cue_is_trigger_record_surface_not_raw_turn_text(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-cue-topical-1"

    surfaced = _record("The meeting is on Tuesday.")
    store.insert(surfaced)
    flush_record_buffer(store)
    _mark_surfaced(store, session, surfaced.id)

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import pending_questions

    capture_turn(
        store, cue="", text="на самом деле встреча перенесена",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)

    qs = pending_questions(store, session_id=session)
    assert len(qs) == 1
    assert qs[0].cue == "The meeting is on Tuesday."
    assert "correction-candidate" not in qs[0].cue


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_non_correction_turn_queues_nothing(tmp_path, monkeypatch, driver) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-neutral-1"

    surfaced = _record("The meeting is on Tuesday.")
    store.insert(surfaced)
    flush_record_buffer(store)
    _mark_surfaced(store, session, surfaced.id)

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import pending_questions

    capture_turn(
        store, cue="", text="let's continue planning the rest of the week",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)

    assert pending_questions(store, session_id=session) == []


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_correction_pattern_with_nothing_to_correct_queues_nothing(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-no-surface-1"

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import pending_questions

    capture_turn(
        store, cue="", text="нет, правильно — это было в мае",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)

    assert pending_questions(store, session_id=session) == []


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_lexical_false_positive_casual_aside_queues_nothing(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-casual-1"

    surfaced = _record("The meeting is on Tuesday.")
    store.insert(surfaced)
    flush_record_buffer(store)
    _mark_surfaced(store, session, surfaced.id)

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import pending_questions

    capture_turn(
        store, cue="", text="нет, не совсем, но давай продолжим",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)

    assert pending_questions(store, session_id=session) == []


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_stale_served_record_outside_recency_window_queues_nothing(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-stale-1"

    from iai_mcp.capture import CORRECTION_CANDIDATE_RECENCY_WINDOW_SEC

    surfaced = _record("The meeting is on Tuesday.")
    store.insert(surfaced)
    flush_record_buffer(store)
    _mark_surfaced(
        store, session, surfaced.id,
        age_sec=CORRECTION_CANDIDATE_RECENCY_WINDOW_SEC + 60,
    )

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import pending_questions

    capture_turn(
        store, cue="", text="нет, правильно — встреча в среду",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)

    assert pending_questions(store, session_id=session) == []


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_pending_cap_blocks_a_third_correction_candidate(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-cap-1"

    from iai_mcp.capture import (
        CORRECTION_CANDIDATE_MAX_PENDING_PER_SESSION,
        capture_turn,
    )
    from iai_mcp.curiosity import pending_questions

    recs = [_record(f"Fact number {i}.") for i in range(4)]
    for r in recs:
        store.insert(r)
    flush_record_buffer(store)

    for i in range(CORRECTION_CANDIDATE_MAX_PENDING_PER_SESSION + 1):
        _mark_surfaced(store, session, recs[i].id)
        capture_turn(
            store, cue="", text="на самом деле это другое",
            tier="episodic", session_id=session, role="user", live_turn=True,
        )
        flush_record_buffer(store)

    assert len(pending_questions(store, session_id=session)) == (
        CORRECTION_CANDIDATE_MAX_PENDING_PER_SESSION
    )


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_queued_candidate_preserves_absent_prior_curiosity_turn_signal(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-turn-none-1"

    surfaced = _record("The meeting is on Tuesday.")
    store.insert(surfaced)
    flush_record_buffer(store)
    _mark_surfaced(store, session, surfaced.id)

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import _last_curiosity_turn

    assert _last_curiosity_turn(store, session) is None

    capture_turn(
        store, cue="", text="нет, правильно — встреча в среду",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)

    assert _last_curiosity_turn(store, session) is None


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_queued_candidate_preserves_existing_prior_curiosity_turn_signal(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-turn-preserve-1"

    surfaced = _record("The meeting is on Tuesday.")
    store.insert(surfaced)
    flush_record_buffer(store)
    _mark_surfaced(store, session, surfaced.id)

    from iai_mcp.events import write_event

    write_event(
        store,
        kind="curiosity_question",
        data={
            "question_id": str(uuid4()),
            "text": "an earlier, unrelated question",
            "tier": "question",
            "entropy": 0.95,
            "turn": 7,
            "cue": "unrelated-cue",
            "triggered_by": [],
        },
        severity="info",
        session_id=session,
    )
    flush_record_buffer(store)

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import _last_curiosity_turn

    assert _last_curiosity_turn(store, session) == 7

    capture_turn(
        store, cue="", text="нет, правильно — встреча в среду",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)

    assert _last_curiosity_turn(store, session) == 7


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_vanished_trigger_record_queues_nothing(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-vanished-1"

    from uuid import uuid4 as _uuid4

    ghost_id = _uuid4()
    _mark_surfaced(store, session, ghost_id)

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import pending_questions

    capture_turn(
        store, cue="", text="нет, правильно — встреча в среду",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)

    assert pending_questions(store, session_id=session) == []


def test_capture_module_has_no_contradict_import_or_call() -> None:
    tree = ast.parse(_CAPTURE_PY.read_text(encoding="utf-8"), filename=str(_CAPTURE_PY))

    bad_imports: list[str] = []
    bad_attrs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _FORBIDDEN_IMPORT_SUBSTR in alias.name.lower():
                    bad_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                if (
                    _FORBIDDEN_IMPORT_SUBSTR in mod.lower()
                    or _FORBIDDEN_IMPORT_SUBSTR in alias.name.lower()
                ):
                    bad_imports.append(f"{mod}.{alias.name}")
        elif isinstance(node, ast.Attribute):
            if node.attr == _FORBIDDEN_ATTR:
                bad_attrs.append(node.attr)

    assert not bad_imports, (
        f"capture.py must not import a contradiction-write symbol: {bad_imports}"
    )
    assert not bad_attrs, (
        f"capture.py must not reference {_FORBIDDEN_ATTR}: {bad_attrs}"
    )


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_queued_candidate_surfaced_by_get_pending_questions_and_resolves(
    tmp_path, monkeypatch, driver,
) -> None:
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    session = "sess-confirm-1"

    surfaced = _record("The meeting is on Tuesday.")
    store.insert(surfaced)
    flush_record_buffer(store)
    _mark_surfaced(store, session, surfaced.id)

    from iai_mcp.capture import capture_turn
    from iai_mcp.curiosity import get_pending_questions, pending_questions

    capture_turn(
        store, cue="", text="no, actually the meeting moved to Wednesday",
        tier="episodic", session_id=session, role="user", live_turn=True,
    )
    flush_record_buffer(store)

    before = get_pending_questions(store, limit=10)
    assert len(before) == 1
    assert before[0]["text"]

    qs = pending_questions(store, session_id=session)
    assert len(qs) == 1
    question_id = str(qs[0].id)

    from iai_mcp.events import write_event

    write_event(
        store,
        kind="curiosity_resolved",
        data={"question_id": question_id, "reason": "confirmed"},
        severity="info",
        session_id=session,
    )
    flush_record_buffer(store)

    after = get_pending_questions(store, limit=10)
    assert after == []

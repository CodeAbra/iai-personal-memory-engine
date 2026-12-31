from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from iai_mcp.types import EMBED_DIM, MemoryRecord


@pytest.fixture(autouse=True)
def _clear_crisis_cache():
    import iai_mcp.core as _core
    _core._CRISIS_STATE_CACHE.clear()
    yield
    _core._CRISIS_STATE_CACHE.clear()


def _make_record(
    text: str = "hello world",
    vec: list[float] | None = None,
) -> MemoryRecord:
    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=text,
        aaak_index="",
        embedding=vec if vec is not None else [0.1] * EMBED_DIM,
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
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        tags=[],
        language="en",
    )


def _make_store(tmp_path):
    from iai_mcp.store import MemoryStore

    return MemoryStore(path=tmp_path)


def _set_crisis(monkeypatch: pytest.MonkeyPatch, crisis_mode: bool):
    monkeypatch.setattr(
        "iai_mcp.lifecycle_state.load_state",
        lambda *_a, **_kw: {"crisis_mode": crisis_mode, "current_state": "SLEEP" if crisis_mode else "WAKE"},
    )


class _FakeEmbedder:
    def __init__(self, vec: list[float]):
        self._vec = vec

    def embed(self, _text: str) -> list[float]:
        return list(self._vec)


class _RaisingEmbedder:
    def embed(self, _text: str) -> list[float]:
        raise RuntimeError("synthetic embed failure")


def test_crisis_recall_serves_hits_when_data_matches(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    from iai_mcp.core import dispatch

    store = _make_store(tmp_path)
    target_vec = [0.9] + [0.05] * (EMBED_DIM - 1)
    seeded = _make_record(text="the target memory", vec=target_vec)
    store.insert(seeded)
    store.insert(_make_record(text="unrelated memory one", vec=[0.0] * EMBED_DIM))
    store.insert(_make_record(text="unrelated memory two", vec=[-0.2] * EMBED_DIM))

    _set_crisis(monkeypatch, True)
    monkeypatch.setattr(
        "iai_mcp.embed.embedder_for_store",
        lambda _store: _FakeEmbedder(target_vec),
    )

    resp = dispatch(store, "memory_recall", {"cue": "find the target memory"})

    assert resp["_degraded"] is True
    assert resp["_reason"] == "daemon_consolidation_stuck"
    assert len(resp["hits"]) > 0
    hit = resp["hits"][0]
    assert hit["literal_surface"] == "the target memory"
    assert set(["record_id", "score", "reason", "literal_surface"]).issubset(hit.keys())


def test_crisis_recall_empty_store_returns_empty_hits_degraded(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    from iai_mcp.core import dispatch

    store = _make_store(tmp_path)

    _set_crisis(monkeypatch, True)
    monkeypatch.setattr(
        "iai_mcp.embed.embedder_for_store",
        lambda _store: _FakeEmbedder([0.1] * EMBED_DIM),
    )

    resp = dispatch(store, "memory_recall", {"cue": "anything"})

    assert resp["hits"] == []
    assert resp["_degraded"] is True
    assert resp["_reason"] == "daemon_consolidation_stuck"


def test_crisis_recall_internal_failure_falls_back_to_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    from iai_mcp.core import dispatch

    store = _make_store(tmp_path)
    store.insert(_make_record(text="some memory"))

    _set_crisis(monkeypatch, True)
    monkeypatch.setattr(
        "iai_mcp.embed.embedder_for_store",
        lambda _store: _RaisingEmbedder(),
    )

    resp = dispatch(store, "memory_recall", {"cue": "anything"})

    assert resp["hits"] == []
    assert resp["_degraded"] is True
    assert resp["_reason"] == "daemon_consolidation_stuck"


def test_crisis_recall_authority_off_still_serves_ann_hits(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    from iai_mcp.core import dispatch

    store = _make_store(tmp_path)
    target_vec = [0.9] + [0.05] * (EMBED_DIM - 1)
    store.insert(_make_record(text="target via ann only", vec=target_vec))

    _set_crisis(monkeypatch, True)
    monkeypatch.setattr(
        "iai_mcp.embed.embedder_for_store",
        lambda _store: _FakeEmbedder(target_vec),
    )
    monkeypatch.setenv("IAI_MCP_EXACT_AUTHORITY_OFF", "1")

    resp = dispatch(store, "memory_recall", {"cue": "find it"})

    assert resp["_degraded"] is True
    assert len(resp["hits"]) > 0
    assert resp["hits"][0]["literal_surface"] == "target via ann only"


def test_crisis_recall_one_bad_hit_does_not_collapse_all(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    from iai_mcp.core import dispatch
    import iai_mcp.core._serializers as _serializers

    store = _make_store(tmp_path)
    target_vec = [0.9] + [0.05] * (EMBED_DIM - 1)
    store.insert(_make_record(text="good memory one", vec=target_vec))
    store.insert(_make_record(text="good memory two", vec=[0.85] + [0.06] * (EMBED_DIM - 1)))

    _set_crisis(monkeypatch, True)
    monkeypatch.setattr(
        "iai_mcp.embed.embedder_for_store",
        lambda _store: _FakeEmbedder(target_vec),
    )

    _real_hit_to_json = _serializers._hit_to_json
    _calls = {"n": 0}

    def _flaky_hit_to_json(hit):
        _calls["n"] += 1
        if _calls["n"] == 1:
            raise RuntimeError("synthetic serialization failure on first hit")
        return _real_hit_to_json(hit)

    monkeypatch.setattr(_serializers, "_hit_to_json", _flaky_hit_to_json)

    resp = dispatch(store, "memory_recall", {"cue": "find memories"})

    assert resp["_degraded"] is True
    assert resp["_reason"] == "daemon_consolidation_stuck"
    assert len(resp["hits"]) >= 1


def test_crisis_last_resort_returns_fresh_hits_list(monkeypatch: pytest.MonkeyPatch):
    import iai_mcp.core as _core

    a = _core._crisis_degraded_last_resort()
    b = _core._crisis_degraded_last_resort()

    assert a["hits"] == [] and b["hits"] == []
    assert a["hits"] is not b["hits"]
    a["hits"].append("mutated")
    assert b["hits"] == []


def test_memory_recall_warm_path_when_crisis_mode_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    from iai_mcp.core import dispatch

    _set_crisis(monkeypatch, False)

    store = _make_store(tmp_path)
    resp = dispatch(store, "memory_recall", {"cue": "Hello there"})

    assert resp.get("_degraded") is not True or resp.get("_reason") != "daemon_consolidation_stuck"


def test_memory_recall_crisis_state_read_is_cached_per_ttl_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    import iai_mcp.core as _core

    call_count = 0

    def _counting_load(*_a, **_kw):
        nonlocal call_count
        call_count += 1
        return {"crisis_mode": False, "current_state": "WAKE"}

    _core._CRISIS_STATE_CACHE.clear()

    monkeypatch.setattr("iai_mcp.lifecycle_state.load_state", _counting_load)

    store = _make_store(tmp_path)
    for _ in range(5):
        _core.dispatch(store, "memory_recall", {"cue": "bench"})

    assert call_count == 1, (
        f"Expected 1 filesystem read within the TTL window, got {call_count}"
    )


def test_memory_recall_guards_against_load_state_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    from iai_mcp.core import dispatch

    def _boom(*_a, **_kw):
        raise RuntimeError("synthetic lifecycle_state read failure")

    monkeypatch.setattr("iai_mcp.lifecycle_state.load_state", _boom)

    store = _make_store(tmp_path)
    resp = dispatch(store, "memory_recall", {"cue": "Hello there"})

    assert resp.get("_reason") != "daemon_consolidation_stuck"

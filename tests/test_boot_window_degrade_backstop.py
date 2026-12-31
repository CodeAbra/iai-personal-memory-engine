from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from iai_mcp.store import MemoryStore
from iai_mcp.types import EMBED_DIM, MemoryRecord


@pytest.fixture(autouse=True)
def _clean_singleflight_cache():
    from iai_mcp import embed as embed_mod

    embed_mod._reset_embedder_singleton()
    yield
    embed_mod._reset_embedder_singleton()


def _seed_one_record(store: MemoryStore) -> None:
    _seed_records(store, n=1)


def _seed_records(store: MemoryStore, *, n: int) -> None:
    now = datetime.now(timezone.utc)
    for i in range(n):
        store.insert(
            MemoryRecord(
                id=uuid4(),
                tier="episodic",
                literal_surface=f"boot window degrade backstop probe record {i}",
                aaak_index="",
                embedding=[1.0] + [0.0] * (EMBED_DIM - 1),
                community_id=None,
                centrality=0.0,
                detail_level=1,
                pinned=False,
                stability=0.0,
                difficulty=0.0,
                last_reviewed=None,
                never_decay=False,
                never_merge=False,
                provenance=[],
                created_at=now,
                updated_at=now,
                tags=[],
                language="en",
            )
        )


def test_degraded_recall_returns_fast_despite_concurrent_slow_construction(
    tmp_path, monkeypatch,
):
    import iai_mcp.embed as _embed_mod
    from iai_mcp import core

    store = MemoryStore(path=tmp_path)
    _seed_records(store, n=20)

    _embed_mod._reset_embedder_singleton()

    hold_sec = 1.2
    lock_held = threading.Event()
    may_release = threading.Event()

    def _hold_lock():
        with _embed_mod._embedder_lock:
            lock_held.set()
            may_release.wait(10)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    assert lock_held.wait(5), "helper thread never acquired the embedder lock"
    threading.Timer(hold_sec, may_release.set).start()

    probe_ms: list[float] = []
    real_build_or_get = _embed_mod._build_or_get_shared_embedder

    def _timed_build_or_get(*args, **kwargs):
        _t0 = time.perf_counter()
        try:
            return real_build_or_get(*args, **kwargs)
        finally:
            probe_ms.append((time.perf_counter() - _t0) * 1000.0)

    monkeypatch.setattr(
        _embed_mod, "_build_or_get_shared_embedder", _timed_build_or_get
    )

    try:
        t0 = time.monotonic()
        resp = core.dispatch(
            store, "memory_recall",
            {"cue": "boot window degrade backstop probe record", "session_id": "probe"},
        )
        elapsed = time.monotonic() - t0
    finally:
        may_release.set()
        holder.join(5)

    assert "error" not in resp, f"memory_recall returned an error: {resp.get('error')}"
    result = resp
    assert result.get("_source") == "embedder-build-degrade", (
        f"expected the degrade indicator to fire, got _source={result.get('_source')!r}"
    )
    assert result.get("hits"), (
        "degraded recall returned zero hits on a 20-record corpus -- a fast "
        "but empty answer is not a valid degrade"
    )

    assert elapsed < 0.9, (
        f"degraded recall took {elapsed:.3f}s while a concurrent construction "
        f"held the embedder lock for {hold_sec}s -- the degrade backstop must "
        f"bound TOTAL latency, not track the concurrent construction's cost"
    )

    assert len(probe_ms) == 1, (
        f"expected exactly one single-flight construction attempt (the "
        f"bounded acquire), got {len(probe_ms)}: {probe_ms}"
    )
    assert probe_ms[0] < 0.5 * hold_sec * 1000.0, (
        f"the single-flight construction attempt took {probe_ms[0]:.1f}ms, "
        f"tracking the concurrent hold duration ({hold_sec}s) instead of its "
        f"own bounded acquire budget -- the degrade path re-entered the "
        f"unbounded construction wait"
    )


def test_recall_skips_reembed_when_allow_cue_reembed_is_false(tmp_path, monkeypatch):
    import iai_mcp.embed as _embed_mod
    from iai_mcp import retrieve
    from iai_mcp.types import EMBED_DIM

    store = MemoryStore(path=tmp_path)
    _seed_one_record(store)

    calls = {"n": 0}

    def _spy_embedder_for_store(_store, **_kwargs):
        calls["n"] += 1
        raise AssertionError("embedder_for_store must not be called")

    monkeypatch.setattr(_embed_mod, "embedder_for_store", _spy_embedder_for_store)

    resp = retrieve.recall(
        store=store,
        cue_embedding=[0.0] * EMBED_DIM,
        cue_text="boot window degrade backstop probe record",
        session_id="probe",
        allow_cue_reembed=False,
    )

    assert calls["n"] == 0, "embedder_for_store was called despite allow_cue_reembed=False"
    assert resp is not None


def test_sleep_cortex_fallback_bounds_embedder_acquire_under_concurrent_construction(
    tmp_path, monkeypatch,
):
    import iai_mcp.embed as _embed_mod
    from iai_mcp import core

    store = MemoryStore(path=tmp_path)
    _seed_records(store, n=20)

    monkeypatch.setattr(
        "iai_mcp.daemon_state.load_state", lambda: {"current_state": "SLEEP"},
    )
    monkeypatch.setattr("iai_mcp.daemon_state.save_state", lambda s: None)
    monkeypatch.setattr(
        core, "_CRISIS_STATE_CACHE", {"crisis": {"crisis_mode": False}},
    )

    hold_sec = 1.2
    lock_held = threading.Event()
    may_release = threading.Event()

    def _hold_lock():
        with _embed_mod._embedder_lock:
            lock_held.set()
            may_release.wait(10)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    assert lock_held.wait(5), "helper thread never acquired the embedder lock"
    threading.Timer(hold_sec, may_release.set).start()

    try:
        t0 = time.monotonic()
        resp = core.dispatch(
            store, "memory_recall",
            {"cue": "boot window degrade backstop probe record", "session_id": "probe"},
        )
        elapsed = time.monotonic() - t0
    finally:
        may_release.set()
        holder.join(5)

    assert "error" not in resp, f"memory_recall returned an error: {resp.get('error')}"
    assert resp.get("_source") == "cortex-fallback", (
        f"expected the cortex-fallback indicator, got _source={resp.get('_source')!r}"
    )
    assert resp.get("hits"), (
        "cortex-fallback recall returned zero hits on a 20-record corpus"
    )
    assert elapsed < 0.9, (
        f"cortex-fallback recall took {elapsed:.3f}s while a concurrent "
        f"construction held the embedder lock for {hold_sec}s -- the sibling "
        f"site must bound its acquire, not track the concurrent build's cost"
    )


def test_generic_fallback_bounds_embedder_acquire_under_concurrent_construction(
    tmp_path, monkeypatch,
):
    import iai_mcp.embed as _embed_mod
    import iai_mcp.pipeline as _pipeline_mod
    from iai_mcp import core

    store = MemoryStore(path=tmp_path)
    _seed_records(store, n=20)

    monkeypatch.delattr(_pipeline_mod, "K_CANDIDATES", raising=True)

    hold_sec = 1.2
    lock_held = threading.Event()
    may_release = threading.Event()

    def _hold_lock():
        with _embed_mod._embedder_lock:
            lock_held.set()
            may_release.wait(10)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    assert lock_held.wait(5), "helper thread never acquired the embedder lock"
    threading.Timer(hold_sec, may_release.set).start()

    try:
        t0 = time.monotonic()
        resp = core.dispatch(
            store, "memory_recall",
            {"cue": "boot window degrade backstop probe record", "session_id": "probe"},
        )
        elapsed = time.monotonic() - t0
    finally:
        may_release.set()
        holder.join(5)

    assert "error" not in resp, f"memory_recall returned an error: {resp.get('error')}"
    assert resp.get("hits"), (
        "generic-fallback recall returned zero hits on a 20-record corpus"
    )
    assert elapsed < 0.9, (
        f"generic-fallback recall took {elapsed:.3f}s while a concurrent "
        f"construction held the embedder lock for {hold_sec}s -- the sibling "
        f"site must bound its acquire, not track the concurrent build's cost"
    )


def test_sibling_fallback_reembeds_cue_when_embedder_ready(tmp_path, monkeypatch):
    import iai_mcp.embed as _embed_mod
    from iai_mcp import core

    store = MemoryStore(path=tmp_path)
    _seed_records(store, n=5)

    calls = {"n": 0}

    def _spy_embedder_for_store(_store, **_kwargs):
        calls["n"] += 1

        class _S:
            def embed(self, text):
                return [1.0] + [0.0] * (EMBED_DIM - 1)

        return _S()

    monkeypatch.setattr(_embed_mod, "embedder_for_store", _spy_embedder_for_store)
    monkeypatch.setattr(
        "iai_mcp.daemon_state.load_state", lambda: {"current_state": "SLEEP"},
    )
    monkeypatch.setattr("iai_mcp.daemon_state.save_state", lambda s: None)
    monkeypatch.setattr(
        core, "_CRISIS_STATE_CACHE", {"crisis": {"crisis_mode": False}},
    )

    resp = core.dispatch(
        store, "memory_recall",
        {"cue": "boot window degrade backstop probe record", "session_id": "probe"},
    )

    assert "error" not in resp, f"memory_recall returned an error: {resp.get('error')}"
    assert resp.get("_source") == "cortex-fallback"
    assert calls["n"] >= 1, (
        "embedder_for_store was never called -- the sibling site did not "
        "re-embed the cue despite the embedder being resident"
    )
    assert resp.get("hits"), "expected real hits from the reembedded cue"


def test_generic_fallback_propagates_identity_mismatch_instead_of_degrading(
    tmp_path, monkeypatch,
):
    import iai_mcp.embed as _embed_mod
    import iai_mcp.pipeline as _pipeline_mod
    from iai_mcp import core

    store = MemoryStore(path=tmp_path)
    _seed_records(store, n=5)

    monkeypatch.delattr(_pipeline_mod, "K_CANDIDATES", raising=True)

    def _refuse(_store, **_kwargs):
        raise _embed_mod.EmbedIdentityMismatch("simulated vector space mismatch")

    monkeypatch.setattr(_embed_mod, "embedder_for_store", _refuse)

    with pytest.raises(_embed_mod.EmbedIdentityMismatch):
        core.dispatch(
            store, "memory_recall",
            {"cue": "boot window degrade backstop probe record", "session_id": "probe"},
        )


def test_recall_reembeds_by_default_when_cue_vector_invalid(tmp_path, monkeypatch):
    import iai_mcp.embed as _embed_mod
    from iai_mcp import retrieve
    from iai_mcp.types import EMBED_DIM

    store = MemoryStore(path=tmp_path)
    _seed_one_record(store)

    calls = {"n": 0}

    def _spy_embedder_for_store(_store, **_kwargs):
        calls["n"] += 1

        class _S:
            def embed(self, text):
                return [1.0] + [0.0] * (EMBED_DIM - 1)

        return _S()

    monkeypatch.setattr(_embed_mod, "embedder_for_store", _spy_embedder_for_store)

    retrieve.recall(
        store=store,
        cue_embedding=[0.0] * EMBED_DIM,
        cue_text="boot window degrade backstop probe record",
        session_id="probe",
    )

    assert calls["n"] == 1, "default behavior must still re-embed an invalid cue vector"

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from iai_mcp.hippo import HippoDB
from iai_mcp.store import MemoryStore, flush_record_buffer
from iai_mcp.types import MemoryRecord
from iai_mcp.write import cosine


@pytest.fixture(autouse=True)
def _crypto_passphrase(monkeypatch):
    monkeypatch.setenv("IAI_MCP_CRYPTO_PASSPHRASE", "embed-integrity-test-pass")
    yield


@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch):
    import keyring as _keyring

    fake: dict = {}
    monkeypatch.setattr(_keyring, "get_password", lambda s, u: fake.get((s, u)))
    monkeypatch.setattr(_keyring, "set_password", lambda s, u, p: fake.__setitem__((s, u), p))
    monkeypatch.setattr(_keyring, "delete_password", lambda s, u: fake.pop((s, u), None))
    yield fake


class _DeterministicEmbedder:
    def __init__(self, dim: int) -> None:
        self._dim = dim

    def embed(self, text: str) -> list[float]:
        seed = abs(hash(text)) % (2**32)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self._dim).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        return v.tolist()

    def embed_batch(self, texts):
        return [self.embed(t) for t in texts]


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(path=tmp_path / "store")


@pytest.fixture
def emb(store: MemoryStore) -> _DeterministicEmbedder:
    return _DeterministicEmbedder(store.embed_dim)


@pytest.fixture
def pipeline(store: MemoryStore, tmp_path: Path):
    from iai_mcp.lifecycle_event_log import LifecycleEventLog
    from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline

    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return SleepPipeline(
        store=store,
        lifecycle_state_path=tmp_path / "lifecycle_state.json",
        event_log=LifecycleEventLog(log_dir=log_dir),
    )


def _make_record(store, text, embedding, rid=None) -> MemoryRecord:
    now = datetime.now(timezone.utc)
    return MemoryRecord(
        id=rid or uuid4(), tier="episodic",
        literal_surface=text, aaak_index="", embedding=list(embedding),
        community_id=None, centrality=0.0, detail_level=2, pinned=False,
        stability=0.0, difficulty=0.0, last_reviewed=None, never_decay=False,
        never_merge=False, provenance=[], created_at=now, updated_at=now,
        tags=["capture", "role:user"], language="en",
    )


def _insert(store, text, embedding, rid=None) -> UUID:
    rid = rid or uuid4()
    store.insert(_make_record(store, text, embedding, rid=rid))
    return rid


def _stored(store, rid) -> list[float]:
    rec = store.get(rid)
    assert rec is not None
    return list(rec.embedding)


def _pending_flag(store, rid) -> int:
    with store.db._conn_lock:
        row = store.db._conn.execute(
            "SELECT embedding_pending FROM records WHERE id = ?", (str(rid),)
        ).fetchone()
    assert row is not None
    return int(row[0] or 0)


def test_zero_vector_active_row_autoheals(store, emb):
    text = "The daemon consolidates memories only during the nightly sleep cycle."
    rid = _insert(store, text, [0.0] * store.embed_dim)
    flush_record_buffer(store)

    assert not any(_stored(store, rid)), "seed must be all-zero before heal"
    assert _pending_flag(store, rid) == 0, "seed row must be active (not pending)"
    count_before = store.active_records_count()

    result = store.db.selfheal_degraded_embeddings(emb, embedder_for_zero_lane=emb)

    assert result["zero_found"] == 1
    assert result["zero_healed"] == 1
    healed = _stored(store, rid)
    assert any(healed), "vector must no longer be all-zero"
    assert cosine(healed, list(emb.embed(text))) > 0.98
    assert store.get(rid).literal_surface == text
    assert _pending_flag(store, rid) == 0
    assert store.active_records_count() == count_before, (
        "count_transition=False: an already-active row must not shift the count"
    )


def test_mismatched_active_row_autoheals(store, emb):
    correct = "Orbital mechanics govern how a satellite holds a stable trajectory."
    wrong = "Sourdough fermentation depends on wild yeast and ambient temperature."
    for i in range(9):
        t = f"unrelated healthy record number {i} with its own distinct content"
        _insert(store, t, list(emb.embed(t)))
    rid = _insert(store, correct, list(emb.embed(wrong)))
    flush_record_buffer(store)

    assert cosine(_stored(store, rid), list(emb.embed(wrong))) > 0.999

    result = store.db.selfheal_degraded_embeddings(emb, embedder_for_zero_lane=emb)

    assert result["sample_flagged"] == 1
    assert result["sample_healed"] == 1
    assert result["mass_mismatch_detected"] is False
    post = _stored(store, rid)
    assert cosine(post, list(emb.embed(correct))) > 0.98
    assert cosine(post, list(emb.embed(wrong))) < 0.5, "the vector actually changed"


def test_rss_truncated_write_back_retries_next_cycle_not_next_rotation(
    store, emb, monkeypatch,
):
    rids = [
        _insert(store, f"zero-vector row number {i} carrying real recoverable text", [0.0] * store.embed_dim)
        for i in range(3)
    ]
    flush_record_buffer(store)

    calls = {"n": 0}

    def fake_rss():
        calls["n"] += 1
        return 1000 if calls["n"] == 1 else 10**12

    monkeypatch.setattr(HippoDB, "_reembed_rss_bytes", staticmethod(fake_rss))

    r1 = store.db.selfheal_degraded_embeddings(
        emb, embedder_for_zero_lane=emb,
        zero_scan_batch=3, batch_size=2, rss_soft_cap_bytes=1,
    )
    assert r1["zero_found"] == 3
    assert r1["zero_healed"] == 2, "only the first write-back window fits the budget"
    cur1 = store.db._load_embed_integrity_cursor()
    assert cur1.get("zero_scan_last_id", "") == "", (
        "a budget-truncated window must NOT advance the cursor"
    )
    healed_count = sum(1 for r in rids if any(_stored(store, r)))
    assert healed_count == 2

    calls["n"] = 0
    r2 = store.db.selfheal_degraded_embeddings(
        emb, embedder_for_zero_lane=emb,
        zero_scan_batch=3, batch_size=2, rss_soft_cap_bytes=1,
    )
    assert r2["zero_found"] == 1, "the two healed rows are no longer zero"
    assert r2["zero_healed"] == 1
    cur2 = store.db._load_embed_integrity_cursor()
    assert cur2.get("zero_scan_last_id", "") != "", (
        "a fully-healed window advances the cursor"
    )
    assert all(any(_stored(store, r)) for r in rids), "all three healed within two cycles"


def test_cursor_wraps_and_resweeps(store, emb):
    wrong = "one shared wrong provenance label reused for every seeded row"
    rids = [
        _insert(store, f"drifted record number {i} with unique recoverable content", list(emb.embed(wrong)))
        for i in range(5)
    ]
    flush_record_buffer(store)

    total_healed = 0
    wrapped = False
    for _ in range(3):
        r = store.db.selfheal_degraded_embeddings(
            emb, embedder_for_zero_lane=emb,
            sample_size=2, mass_mismatch_fraction=1.1,
        )
        total_healed += r["sample_healed"]
        wrapped = wrapped or r["cursor_wrapped_b"]

    assert total_healed == 5, "every row healed exactly once across the sweep"
    assert wrapped, "the sample cursor wrapped at end-of-corpus"
    for rid, i in zip(rids, range(5)):
        text = f"drifted record number {i} with unique recoverable content"
        assert cosine(_stored(store, rid), list(emb.embed(text))) > 0.98


def test_mass_mismatch_trips_circuit_breaker(store, emb):
    wrong = "single shared wrong label across every degraded row in the sample"
    for i in range(20):
        t = f"healthy record number {i} with its own genuinely distinct content"
        _insert(store, t, list(emb.embed(t)))
    bad_ids = [
        _insert(store, f"drifted record number {i} with distinct recoverable text", list(emb.embed(wrong)))
        for i in range(10)
    ]
    flush_record_buffer(store)

    result = store.db.selfheal_degraded_embeddings(emb, embedder_for_zero_lane=emb)

    assert result["mass_mismatch_detected"] is True
    assert result["low_sample"] is False
    assert result["sample_healed"] == 0, "a systemic signal heals nothing this cycle"
    for rid in bad_ids:
        assert cosine(_stored(store, rid), list(emb.embed(wrong))) > 0.999, (
            "no row's embedding may change when the breaker trips"
        )
    cur = store.db._load_embed_integrity_cursor()
    assert cur.get("sample_sweeps_completed", 0) >= 1


def test_low_sample_systemic_drift_defers_not_mass_rewrites(store, emb):
    wrong = "one shared wrong label so every drifted small-store row reads low"
    for i in range(5):
        t = f"healthy small-store record number {i} with its own distinct content"
        _insert(store, t, list(emb.embed(t)))
    bad_ids = [
        _insert(
            store,
            f"drifted small-store record number {i} with recoverable text",
            list(emb.embed(wrong)),
        )
        for i in range(5)
    ]
    flush_record_buffer(store)

    result = store.db.selfheal_degraded_embeddings(emb, embedder_for_zero_lane=emb)

    assert result["low_sample"] is True
    assert result["mass_mismatch_detected"] is False
    assert result["sample_flagged"] == 5
    assert result["sample_healed"] == 0, (
        "a low-sample systemic signal defers — it rewrites no vector"
    )
    for i, rid in enumerate(bad_ids):
        assert cosine(_stored(store, rid), list(emb.embed(wrong))) > 0.999, (
            "no flagged row's vector may change on a deferred low-sample cycle"
        )
        assert store.get(rid).literal_surface == (
            f"drifted small-store record number {i} with recoverable text"
        ), "literal_surface stays intact so --reembed-from-text can recover"
    cur = store.db._load_embed_integrity_cursor()
    assert cur.get("sample_last_id", "") == "", "a deferred low-sample lane holds its cursor"


def test_permanent_writeback_fault_is_bounded_not_livelocked(store, emb, monkeypatch):
    from iai_mcp.hippo import _db as dbmod

    text = "a zero row whose write-back keeps failing at the storage layer"
    rid = _insert(store, text, [0.0] * store.embed_dim)
    flush_record_buffer(store)

    def boom(*a, **k):
        raise RuntimeError("permanent storage fault in the write-back")

    monkeypatch.setattr(store.db, "_reembed_write_ids", boom)

    for expected in range(1, dbmod.EMBED_INTEGRITY_MAX_WRITEBACK_RETRIES):
        r = store.db.selfheal_degraded_embeddings(emb, embedder_for_zero_lane=emb)
        assert r["zero_found"] == 1
        assert r["zero_healed"] == 0, "a failing write-back heals nothing"
        assert not any(_stored(store, rid)), "the vector stays zero while the fault persists"
        cur = store.db._load_embed_integrity_cursor()
        assert cur.get("zero_writeback_faults", 0) == expected

    store.db.selfheal_degraded_embeddings(emb, embedder_for_zero_lane=emb)
    cur = store.db._load_embed_integrity_cursor()
    assert cur.get("zero_writeback_faults", 0) == 0, (
        "reaching the retry bound resets the counter (the window is advanced past)"
    )
    assert store.get(rid).literal_surface == text


def test_identity_mismatch_skips_lane_b_still_heals_lane_a(
    store, emb, pipeline, monkeypatch,
):
    import iai_mcp.embed as embmod
    import iai_mcp.events as evmod
    from iai_mcp.embed import EmbedIdentityMismatch

    def fake_resolve(store_arg, *, allow_identity_mismatch=False):
        if not allow_identity_mismatch:
            raise EmbedIdentityMismatch("test: stamped identity does not match runtime")
        return emb

    monkeypatch.setattr(embmod, "embedder_for_store", fake_resolve)

    captured: list[tuple[str, str]] = []
    real_we = evmod.write_event

    def spy_we(store_arg, kind, data, **kw):
        captured.append((kind, kw.get("severity")))
        return real_we(store_arg, kind, data, **kw)

    monkeypatch.setattr(evmod, "write_event", spy_we)

    zero_text = "a zero vector is no answer at all and must be refillable"
    zero_rid = _insert(store, zero_text, [0.0] * store.embed_dim)
    wrong = "a wrong-space vector that Lane B alone would be allowed to touch"
    mismatch_rid = _insert(store, "correct anchor text for the drifted row", list(emb.embed(wrong)))
    flush_record_buffer(store)

    done, result = pipeline._step_embedding_integrity(None)

    assert done is True
    assert result["sample_lane_skipped"] is True
    assert result["zero_lane_embedder_unavailable"] is False
    assert result["zero_healed"] == 1
    assert cosine(_stored(store, zero_rid), list(emb.embed(zero_text))) > 0.98
    assert cosine(_stored(store, mismatch_rid), list(emb.embed(wrong))) > 0.999
    assert ("embed_integrity_selfheal", "warning") in captured


def test_identity_mismatch_bypass_also_fails_detects_only(
    store, emb, pipeline, monkeypatch,
):
    import iai_mcp.embed as embmod
    from iai_mcp.embed import EmbedderConfigError, EmbedIdentityMismatch

    def fake_resolve(store_arg, *, allow_identity_mismatch=False):
        if not allow_identity_mismatch:
            raise EmbedIdentityMismatch("test: identity mismatch")
        raise EmbedderConfigError("test: no embedder resolvable at all")

    monkeypatch.setattr(embmod, "embedder_for_store", fake_resolve)

    zero_rid = _insert(store, "text for a zero row that cannot be healed this cycle", [0.0] * store.embed_dim)
    flush_record_buffer(store)

    done, result = pipeline._step_embedding_integrity(None)

    assert done is True
    assert result["zero_found"] == 1
    assert result["zero_healed"] == 0
    assert result["zero_lane_embedder_unavailable"] is True
    assert not any(_stored(store, zero_rid)), "nothing written when no embedder resolves"


def test_recall_reaches_healed_zero_vector_record(store, emb):
    for i in range(4):
        t = f"an unrelated decoy record number {i} about assorted topics"
        _insert(store, t, list(emb.embed(t)))
    text = "the rich-club hubs integrate distributed brain-network communities"
    rid = _insert(store, text, [0.0] * store.embed_dim)
    flush_record_buffer(store)

    result = store.db.selfheal_degraded_embeddings(emb, embedder_for_zero_lane=emb)
    assert result["zero_healed"] == 1

    hits = store.query_similar(list(emb.embed(text)), k=5)
    hit_ids = {str(rec.id) for rec, _score in hits}
    assert str(rid) in hit_ids, "the healed record must be reachable by similarity recall"


def test_step_never_raises_on_embed_failure(store, pipeline, monkeypatch):
    import iai_mcp.embed as embmod
    import iai_mcp.events as evmod

    class _RaisingEmbedder:
        def embed(self, text):
            raise RuntimeError("boom: embed always fails")

        def embed_batch(self, texts):
            raise RuntimeError("boom: batch always fails")

    monkeypatch.setattr(embmod, "embedder_for_store", lambda s, **k: _RaisingEmbedder())

    captured: list[tuple[str, str]] = []
    real_we = evmod.write_event

    def spy_we(store_arg, kind, data, **kw):
        captured.append((kind, kw.get("severity")))
        return real_we(store_arg, kind, data, **kw)

    monkeypatch.setattr(evmod, "write_event", spy_we)

    _insert(store, "a real zero row whose heal will fail at embed time", [0.0] * store.embed_dim)
    flush_record_buffer(store)

    done, result = pipeline._step_embedding_integrity(None)

    assert done is True
    assert isinstance(result, dict)
    assert "error" not in result, "a per-row embed failure is not a step error"
    assert result["zero_found"] == 1
    assert result["zero_healed"] == 0
    assert ("embed_integrity_selfheal", "warning") in captured


def test_drift_lane_defers_to_a_waiting_foreground(store, emb):
    wrong = "one shared wrong label so every seeded row reads as drifted"
    for i in range(40):
        _insert(store, f"drifted record number {i} with its own recoverable text", list(emb.embed(wrong)))
    flush_record_buffer(store)

    calls = {"n": 0}

    def interrupt():
        calls["n"] += 1
        return calls["n"] >= 2

    result = store.db.selfheal_degraded_embeddings(
        emb, embedder_for_zero_lane=emb, interrupt_check=interrupt,
    )

    assert result["sample_lane_deferred"] is True
    assert result["sample_healed"] == 0
    assert result["sample_scanned"] == 32, "reports rows actually examined, not fetched"
    cur = store.db._load_embed_integrity_cursor()
    assert cur.get("sample_last_id", "") == "", "a deferred lane holds its cursor"


def test_foreground_deferred_lane_reports_warning(store, emb, pipeline, monkeypatch):
    import iai_mcp.embed as embmod
    import iai_mcp.events as evmod

    monkeypatch.setattr(embmod, "embedder_for_store", lambda s, **k: emb)

    captured: list[tuple[str, str]] = []
    real_we = evmod.write_event

    def spy_we(store_arg, kind, data, **kw):
        captured.append((kind, kw.get("severity")))
        return real_we(store_arg, kind, data, **kw)

    monkeypatch.setattr(evmod, "write_event", spy_we)

    for i in range(5):
        t = f"a healthy nonzero record number {i} with its own content"
        _insert(store, t, list(emb.embed(t)))
    flush_record_buffer(store)

    calls = {"n": 0}

    def interrupt():
        calls["n"] += 1
        return calls["n"] >= 2

    done, result = pipeline._step_embedding_integrity(interrupt)

    assert done is True
    assert result["sample_lane_deferred"] is True
    assert result["zero_found"] == 0
    assert result["sample_flagged"] == 0
    assert ("embed_integrity_selfheal", "warning") in captured, (
        "a deferred lane carried its window forward and must not report info"
    )


def test_step_never_raises_when_selfheal_itself_raises(store, pipeline, monkeypatch):
    import iai_mcp.embed as embmod

    monkeypatch.setattr(
        embmod, "embedder_for_store",
        lambda s, **k: _DeterministicEmbedder(store.embed_dim),
    )

    def boom(*a, **k):
        raise RuntimeError("total self-heal failure")

    monkeypatch.setattr(store.db, "selfheal_degraded_embeddings", boom)

    done, result = pipeline._step_embedding_integrity(None)

    assert done is True
    assert "error" in result, "the mandatory outer never-raise guard must catch it"

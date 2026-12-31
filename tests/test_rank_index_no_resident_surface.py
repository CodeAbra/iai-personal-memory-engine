from __future__ import annotations

import inspect
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from iai_mcp import pipeline
from iai_mcp.pipeline import SimpleRecordView, _t11_t12_flags, _trigram_jaccard
from iai_mcp.types import EMBED_DIM
from tests.test_recall_core_unit import _FakeEmbedder, _build_store_and_graph, _flat_assignment

_DIM = 4


def _rec_view(rid: UUID, surface: str, tier: str = "episodic") -> SimpleRecordView:
    return SimpleRecordView(
        id=rid,
        embedding=None,
        literal_surface=surface,
        centrality=0.0,
        tier=tier,
        aaak_index="",
        created_at=datetime.now(timezone.utc),
        stability=0.5,
    )


def _build_index(surfaces: "list[str]", aaak: "list[str] | None" = None):
    from iai_mcp_native import rank as _rank_native

    n = len(surfaces)
    aaak = aaak or [""] * n
    ids = list(range(1, n + 1))
    matrix = np.zeros((n, _DIM), dtype=np.float32)
    idx = _rank_native.RankIndex(
        _DIM, 1, ids, matrix, [], surfaces, aaak,
        ["2024-01-01T00:00:00+00:00"] * n, [0.5] * n, ["episodic"] * n,
        [[] for _ in range(n)], [0] * n, [0.0] * n, [False] * n,
        [0.0] * n, ["en"] * n,
    )
    return idx, ids


def test_no_resident_raw_surface_column():
    surfaces = [
        "a distinct non-empty literal surface sentence about sourdough starters",
        "another distinct surface sentence entirely about something else",
    ]
    aaak = ["E:alice/T:capture", "E:bob/T:doc:notes.md"]
    idx, _ids = _build_index(surfaces, aaak)

    assert not hasattr(idx, "surface_text")
    assert not hasattr(idx, "surface_span")

    expected_aaak_bytes = sum(len(s.encode("utf-8")) for s in aaak)
    surface_bytes_would_have_been = sum(len(s.encode("utf-8")) for s in surfaces)
    assert expected_aaak_bytes != surface_bytes_would_have_been, (
        "fixture self-check: aaak and surface byte totals must differ, or "
        "this test cannot distinguish 'arena holds aaak only' from "
        "'arena holds aaak+surface'"
    )
    assert idx.resident_text_arena_len() == expected_aaak_bytes, (
        "the resident text arena must account for aaak bytes ONLY -- a "
        f"total of {idx.resident_text_arena_len()} does not match the "
        f"aaak-only expectation of {expected_aaak_bytes} (surface-only "
        f"total would have been {surface_bytes_would_have_been})"
    )


def test_no_resident_raw_surface_column_with_empty_aaak_is_zero():
    surfaces = ["surface one has real content", "surface two also has real content"]
    idx, _ids = _build_index(surfaces, aaak=["", ""])
    assert idx.resident_text_arena_len() == 0


def test_no_resident_token_strings_footprint_bounded_not_word_length_scaled():
    long_rare_tokens = [
        "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxrarewordone",
        "yyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyrarewordtwo",
        "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzrarewordthree",
    ]
    surfaces = [" ".join(long_rare_tokens)]
    idx, _ids = _build_index(surfaces)

    assert not hasattr(idx, "token_text")
    assert not hasattr(idx, "token_span")
    assert not hasattr(idx, "resident_token_strings")

    would_have_been_string_bytes = sum(len(t.encode("utf-8")) for t in long_rare_tokens)
    assert would_have_been_string_bytes > 100, (
        "fixture self-check: the engineered tokens must be long enough that "
        "a String-keyed resident representation's byte total clearly "
        "exceeds a fixed-width hashed-feature footprint, or this test "
        "cannot distinguish the two representations"
    )

    footprint = idx.resident_token_footprint_bytes()
    assert footprint < would_have_been_string_bytes, (
        "resident token footprint must be bounded by a fixed per-entry "
        f"width, not the raw word bytes -- {footprint} is not below the "
        f"would-have-been String total of {would_have_been_string_bytes}; "
        "a String-keyed token_freqs would exceed this bound for these "
        "engineered long rare tokens"
    )


def test_build_decrypt_fires_at_most_once_per_store_lifetime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from iai_mcp.store._rank_index import rank_index_for

    store, graph, _recs = _build_store_and_graph(tmp_path, n=6)
    handle = rank_index_for(store)

    calls = {"n": 0}
    orig_build = handle._build

    def _spy_build():
        calls["n"] += 1
        orig_build()

    monkeypatch.setattr(handle, "_build", _spy_build)

    for _ in range(4):
        handle.snapshot([])

    assert calls["n"] == 1, (
        "the whole-corpus decrypt build must fire at most once per store "
        f"lifetime -- got {calls['n']} calls; a per-recall re-trigger would "
        "re-pay the whole-corpus decrypt cost on every recall instead of once"
    )


def test_lexical_quality_preserved_under_hashing_ordering_not_byte_identity():
    idx, ids = _build_index(
        ["a marimba concert last night", "completely different subject entirely"],
    )
    cosine = np.array([0.5, 0.5], dtype=np.float32)
    t11 = np.array([False, False])
    t12 = np.array([False, False])
    winners, _coverage, _damp = idx.score(
        ids, cosine, np.array([0, 1], dtype=np.int64),
        np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64),
        t11, t12, False, "xylophone_quartz_marimba", 0, 0.0, 1.0,
        set(), {}, 0.0, 0.0, {}, {}, 0.0, 0.0, 0.02, 0.0, None, True, 0.0, 1.0, 100, 0,
    )
    by_id = {w[0]: w[1] for w in winners}
    assert by_id[ids[0]] > by_id[ids[1]], (
        "the record sharing a lexical token with the cue must still outrank "
        "the record with no shared token after hashing -- collisions are "
        "permitted, but the ordering they exist to preserve must not break"
    )


def _spy_t11_t12_flags(monkeypatch: pytest.MonkeyPatch, captured: dict):
    orig = pipeline._t11_t12_flags

    def spy(pool_ids, reachable_indices, records_cache, fts_hits, cue):
        captured["pool_ids"] = list(pool_ids)
        captured["reachable_indices"] = [int(i) for i in reachable_indices]
        captured["records_cache"] = records_cache
        captured["records_cache_keys"] = set(records_cache.keys())
        captured["fts_hits"] = set(fts_hits)
        captured["cue"] = cue
        return orig(pool_ids, reachable_indices, records_cache, fts_hits, cue)

    monkeypatch.setattr(pipeline, "_t11_t12_flags", spy)


def test_reachable_covered_by_records_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, graph, recs = _build_store_and_graph(tmp_path, n=12)
    embedder = _FakeEmbedder()
    captured: dict = {}
    _spy_t11_t12_flags(monkeypatch, captured)

    result = pipeline._recall_core(
        store=store, graph=graph, assignment=_flat_assignment(recs),
        rich_club=[], embedder=embedder,
        cue="rec0", session_id="s-cov", use_rust_scorer=True,
    )
    assert result is not None
    assert "reachable_indices" in captured, "the Rust scorer path must have run"

    reachable_ids = {captured["pool_ids"][i] for i in captured["reachable_indices"]}
    assert reachable_ids.issubset(captured["records_cache_keys"]), (
        "on a representative recall, every reachable pool_id must have a "
        "records_cache entry -- a scored pool_id with no entry gets a "
        "silently-false T11/T12 flag"
    )

    src = inspect.getsource(pipeline._recall_core)
    gap_scan_anchor = "rid for rid in pool_ids if rid not in records_cache"
    assert gap_scan_anchor in src, "pool-gap coverage scan not found -- scan pattern went stale"
    write_anchor = "records_cache[rid] = rec"
    assert write_anchor in src
    idx_gap_scan = src.find(gap_scan_anchor)
    idx_write = src.find(write_anchor, idx_gap_scan)
    assert idx_gap_scan != -1 and idx_write != -1
    assert 0 < idx_write - idx_gap_scan < 800, (
        "the records_cache[rid] = rec write must sit close to (in the same "
        "backfill block as) the pool-gap coverage scan -- if these drift "
        "apart, the scan could enumerate gaps without actually closing "
        "them, reopening the reachable-vs-records_cache coverage gap"
    )


def test_reachable_covered_under_store_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, graph, recs = _build_store_and_graph(tmp_path, n=12)
    embedder = _FakeEmbedder()

    extra_id = uuid4()
    from iai_mcp.types import EMBED_DIM
    extra_vec = [0.0] * EMBED_DIM
    extra_vec[1] = 1.0
    graph.add_node(extra_id, community_id=None, embedding=extra_vec)

    captured: dict = {}
    _spy_t11_t12_flags(monkeypatch, captured)

    def _raise(*_a, **_kw):
        raise ValueError("forced payload-build failure")

    monkeypatch.setattr(graph, "get_payload", _raise)

    result = pipeline._recall_core(
        store=store, graph=graph, assignment=_flat_assignment(recs),
        rich_club=[], embedder=embedder,
        cue="rec0", session_id="s-fallback", use_rust_scorer=True,
    )
    assert result is not None
    assert "reachable_indices" in captured

    assert extra_id in captured["pool_ids"], (
        "fixture self-check: the extra store-absent node must reach "
        "pool_ids via _collect_graph_pool's embedding-only admission"
    )
    assert extra_id not in captured["records_cache_keys"], (
        "fixture self-check: the extra store-absent node must NEVER reach "
        "records_cache under the forced store-fallback branch -- if this "
        "assertion fails, the fixture is not exercising the intended "
        "divergence and the check below proves nothing"
    )

    reachable_ids = {captured["pool_ids"][i] for i in captured["reachable_indices"]}
    if extra_id in reachable_ids:
        t11, t12 = _t11_t12_flags(
            captured["pool_ids"],
            np.array(captured["reachable_indices"], dtype=np.int64),
            captured["records_cache"],
            captured["fts_hits"], captured["cue"],
        )
        extra_pos = captured["pool_ids"].index(extra_id)
        assert not bool(t11[extra_pos])
        assert not bool(t12[extra_pos])


def test_verbatim_flag_survives_prefilter_union_not_postfilter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    store, graph, recs = _build_store_and_graph(tmp_path, n=6, semantic_indices=[5])
    target = recs[5]
    assert target.tier == "semantic", "fixture self-check: target must be non-episodic"

    target_vec = [0.0] * EMBED_DIM
    target_vec[5 % EMBED_DIM] = 1.0
    embedder = _FakeEmbedder(vec=target_vec)
    cue = "rec5"

    debug: dict = {}
    monkeypatch.setattr(pipeline, "_VERBATIM_FILTER_DEBUG", debug)
    captured: dict = {}
    _spy_t11_t12_flags(monkeypatch, captured)

    result = pipeline._recall_core(
        store=store, graph=graph, assignment=_flat_assignment(recs),
        rich_club=[], embedder=embedder,
        cue=cue, session_id="s-verbatim-divergence", use_rust_scorer=True,
        mode="verbatim",
    )
    assert result is not None
    assert "reachable_indices" in captured, "the Rust scorer path must have run"

    assert target.id in debug.get("pre_filter_reachable_ids", []), (
        "fixture self-check: record 5 must reach the pre-filter reachable "
        "union via the cosine frontier"
    )
    assert target.id not in debug.get("post_filter_reachable_ids", []), (
        "fixture self-check: a non-episodic-in-records_cache record must be "
        "dropped by Python's own verbatim/episodic narrowing, or this "
        "fixture exercises no divergence at all"
    )

    target_pos = captured["pool_ids"].index(target.id)
    t11, t12 = _t11_t12_flags(
        captured["pool_ids"],
        np.array(captured["reachable_indices"], dtype=np.int64),
        captured["records_cache"],
        captured["fts_hits"], captured["cue"],
    )
    assert bool(t11[target_pos]) or bool(t12[target_pos]), (
        "T11/T12 must fire for a candidate that survives the PRE-filter "
        "reachable union even though Python's own verbatim/episodic "
        "narrowing would have dropped it -- a False here means "
        "`_t11_t12_flags` was scoped to the narrower post-verbatim-filter "
        "set, silently dropping the x2.0/x3.0 boost"
    )


def test_t11_t12_flags_match_unchanged_functions():
    r1, r2, r3 = uuid4(), uuid4(), uuid4()
    records_cache = {
        r1: _rec_view(r1, "the quick brown fox jumps over the lazy dog"),
        r2: _rec_view(r2, "completely unrelated content about apples and oranges"),
        r3: _rec_view(r3, "quick"),
    }
    pool_ids = [r1, r2, r3]
    reachable = np.array([0, 1, 2], dtype=np.int64)
    cue = "the quick brown fox"
    cue_lower = cue.lower()
    fts_hits = {
        rid for rid, rec in records_cache.items()
        if rec.literal_surface and cue_lower in rec.literal_surface.lower()
    }

    t11, t12 = _t11_t12_flags(pool_ids, reachable, records_cache, fts_hits, cue)

    for i, rid in enumerate(pool_ids):
        rec = records_cache[rid]
        expected_t11 = bool(
            cue and rec.literal_surface
            and _trigram_jaccard(cue_lower, rec.literal_surface.lower()) > 0.3
        )
        expected_t12 = rid in fts_hits
        assert bool(t11[i]) == expected_t11, f"T11 mismatch for {rid}"
        assert bool(t12[i]) == expected_t12, f"T12 mismatch for {rid}"
    assert any(t11) and not all(t11)
    assert any(t12) and not all(t12)


def test_empty_surface_flag_parity():
    r1 = uuid4()
    records_cache = {r1: _rec_view(r1, "")}
    pool_ids = [r1]
    reachable = np.array([0], dtype=np.int64)
    cue = "any cue text at all"
    fts_hits: set = set()

    t11, t12 = _t11_t12_flags(pool_ids, reachable, records_cache, fts_hits, cue)
    assert not bool(t11[0]), "an empty surface must never fire T11"
    assert not bool(t12[0]), "an empty surface must never fire T12"


def test_verbatim_and_midword_fragment_flags_match():
    full = "Alice needs to feed her sourdough starter every twelve hours without fail"
    r_full, r_frag = uuid4(), uuid4()
    frag = full[: len(full) // 2]
    records_cache = {
        r_full: _rec_view(r_full, full),
        r_frag: _rec_view(r_frag, "an unrelated record the fragment cue must not match"),
    }
    pool_ids = [r_full, r_frag]
    reachable = np.array([0, 1], dtype=np.int64)

    for cue in (full, frag):
        cue_lower = cue.lower()
        fts_hits = {
            rid for rid, rec in records_cache.items()
            if rec.literal_surface and cue_lower in rec.literal_surface.lower()
        }
        t11, t12 = _t11_t12_flags(pool_ids, reachable, records_cache, fts_hits, cue)
        expected_t12_full = bool(cue and len(cue) >= 4 and cue_lower in full.lower())
        expected_t11_full = bool(
            cue and full and _trigram_jaccard(cue_lower, full.lower()) > 0.3
        )
        assert bool(t12[0]) == expected_t12_full, f"T12 mismatch on cue={cue!r}"
        assert bool(t11[0]) == expected_t11_full, f"T11 mismatch on cue={cue!r}"
        assert expected_t12_full is True, f"fixture must be a real substring for cue={cue!r}"


def test_t11_only_gate_flag_parity():
    r1 = uuid4()
    records_cache = {r1: _rec_view(r1, "abcdfeghij")}
    pool_ids = [r1]
    reachable = np.array([0], dtype=np.int64)
    cue = "abcdefghij"
    cue_lower = cue.lower()
    fts_hits = {
        rid for rid, rec in records_cache.items()
        if rec.literal_surface and cue_lower in rec.literal_surface.lower()
    }
    assert not fts_hits, "fixture self-check: the cue must NOT be a literal substring"

    t11, t12 = _t11_t12_flags(pool_ids, reachable, records_cache, fts_hits, cue)
    assert bool(t11[0]) is True, "trigram similarity must fire T11 despite no substring match"
    assert bool(t12[0]) is False, "T12 must stay False when the cue is not a literal substring"


def test_postings_bm25_unchanged_after_surface_removal():
    idx, ids = _build_index(
        ["a marimba concert last night", "completely different subject entirely"],
    )
    cosine = np.array([0.5, 0.5], dtype=np.float32)
    t11 = np.array([False, False])
    t12 = np.array([False, False])
    winners, _coverage, _damp = idx.score(
        ids, cosine, np.array([0, 1], dtype=np.int64),
        np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64),
        t11, t12, False, "xylophone_quartz_marimba", 0, 0.0, 1.0,
        set(), {}, 0.0, 0.0, {}, {}, 0.0, 0.0, 0.02, 0.0, None, True, 0.0, 1.0, 100, 0,
    )
    by_id = {w[0]: w[1] for w in winners}
    assert abs(by_id[ids[0]] - 1.55) < 1e-9, by_id[ids[0]]
    assert abs(by_id[ids[1]] - 0.55) < 1e-9, by_id[ids[1]]


def test_postings_bm25_reflects_upserted_surface_not_stale_bulk_build():
    idx, ids = _build_index(["initial content with no shared token"])
    idx.feed(
        "upsert", ids[0], vector=np.zeros(_DIM, dtype=np.float32),
        surface="now mentions marimba explicitly",
    )
    idx.snapshot(2, [])
    cosine = np.array([0.5], dtype=np.float32)
    t11 = np.array([False])
    t12 = np.array([False])
    winners, _coverage, _damp = idx.score(
        ids, cosine, np.array([0], dtype=np.int64),
        np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64),
        t11, t12, False, "xylophone_quartz_marimba", 0, 0.0, 1.0,
        set(), {}, 0.0, 0.0, {}, {}, 0.0, 0.0, 0.02, 0.0, None, True, 0.0, 1.0, 100, 0,
    )
    assert abs(winners[0][1] - 1.55) < 1e-9, (
        "postings re-sourced from the token representation must reflect "
        "the upserted surface, not the stale bulk-build one"
    )


def test_dedup_content_hash_no_collision():
    idx, ids = _build_index(["original content alpha unique token alphaword"])
    _gen = [1]

    def _postings(token: str) -> dict:
        _gen[0] += 1
        return idx.snapshot(_gen[0], [token])[4].get(token, {})

    assert _postings("alphaword") == {ids[0]: 1}
    assert _postings("betaword") == {}

    idx.feed(
        "upsert", ids[0], vector=np.zeros(_DIM, dtype=np.float32),
        surface="completely different content beta unique token betaword",
    )
    assert _postings("alphaword") == {}, (
        "a stale posting for the OLD surface's token means the dedup check "
        "wrongly skipped the recompute -- the staleness bug a hash "
        "collision would cause"
    )
    assert _postings("betaword") == {ids[0]: 1}

    idx.feed(
        "upsert", ids[0], vector=np.zeros(_DIM, dtype=np.float32),
        surface="completely different content beta unique token betaword",
    )
    assert _postings("betaword") == {ids[0]: 1}
    assert _postings("alphaword") == {}

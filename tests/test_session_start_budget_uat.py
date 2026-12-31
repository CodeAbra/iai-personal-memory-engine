from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from iai_mcp.community import CommunityAssignment
from iai_mcp.core import _seed_l0_identity
from iai_mcp.session import _approx_tokens, _compose_session_start_payload, format_payload_as_markdown
from iai_mcp.store import MemoryStore
from iai_mcp.types import EMBED_DIM, MemoryRecord


def _seed_alice_pinned(store: MemoryStore, n: int = 8) -> list[UUID]:
    now = datetime.now(timezone.utc)
    ids: list[UUID] = []
    for i in range(n):
        rid = uuid4()
        rec = MemoryRecord(
            id=rid,
            tier="semantic",
            literal_surface=f"alice pinned fact {i}: standard-mode session context.",
            aaak_index="",
            embedding=[0.1] * EMBED_DIM,
            community_id=None,
            centrality=0.5,
            detail_level=5,
            pinned=True,
            stability=0.0,
            difficulty=0.0,
            last_reviewed=None,
            never_decay=True,
            never_merge=False,
            provenance=[],
            created_at=now,
            updated_at=now,
            tags=[],
            language="en",
        )
        store.insert(rec)
        ids.append(rid)
    return ids


def _seed_proc_chunk(store: MemoryStore) -> UUID:
    now = datetime.now(timezone.utc)
    rid = uuid4()
    rec = MemoryRecord(
        id=rid,
        tier="procedural",
        literal_surface="procedural chunk should never surface as session-start text",
        aaak_index="",
        embedding=[0.2] * EMBED_DIM,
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
        tags=["chunk", "source:cofire"],
        language="en",
    )
    store.insert(rec)
    return rid


def _seed_pinned_semantic(store: MemoryStore) -> UUID:
    now = datetime.now(timezone.utc)
    rid = uuid4()
    rec = MemoryRecord(
        id=rid,
        tier="semantic",
        literal_surface="sensitivity mutant pinned fact: this record must move the token total.",
        aaak_index="",
        embedding=[0.3] * EMBED_DIM,
        community_id=None,
        centrality=0.5,
        detail_level=5,
        pinned=True,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=True,
        never_merge=False,
        provenance=[],
        created_at=now,
        updated_at=now,
        tags=[],
        language="en",
    )
    store.insert(rec)
    return rid


def _assignment_with_members(member_ids: list[UUID]) -> CommunityAssignment:
    cid = uuid4()
    return CommunityAssignment(
        node_to_community={m: cid for m in member_ids},
        community_centroids={cid: [0.1] * EMBED_DIM},
        modularity=0.5,
        backend="leiden-networkx",
        top_communities=[cid],
        mid_regions={cid: member_ids},
    )


def test_standard_payload_and_served_markdown_within_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path))
    (tmp_path / "config.json").write_text(
        json.dumps({"identity": {"name": "alice", "languages": "en", "role": "developer"}})
    )

    monkeypatch.setattr("iai_mcp.capture.read_pending_live_events", lambda *a, **k: [])

    store = MemoryStore(path=tmp_path / "store")
    _seed_l0_identity(store)
    seeded_ids = _seed_alice_pinned(store, n=8)

    assignment = _assignment_with_members(seeded_ids[:3])
    rich_club = seeded_ids[3:6]

    from iai_mcp.profile import default_state
    profile_state = {**default_state(), "wake_depth": "standard"}

    payload = _compose_session_start_payload(
        store, assignment, rich_club, session_id="uat-token-budget",
        profile_state=profile_state,
    )

    assert payload.wake_depth == "standard"
    assert payload.l0, "L0 identity segment must be non-empty on the standard branch"
    assert payload.l1, "L1 pinned-fact segment must be non-empty on the standard branch"
    assert len(payload.l2) >= 1, "at least one L2 community segment must be composed"
    assert payload.rich_club, "rich-club segment must be composed from the seeded ids"

    observed = payload.total_cached_tokens
    assert 0 < observed <= 3000, f"total_cached_tokens={observed} out of budget"
    floor = 100
    assert observed >= floor, (
        f"total_cached_tokens={observed} below floor={floor}; a segment "
        f"likely collapsed to empty"
    )

    served = format_payload_as_markdown(payload)
    served_tokens = _approx_tokens(served)
    assert 0 < served_tokens <= 3000, f"served_tokens={served_tokens} out of budget"
    assert served_tokens >= observed, (
        f"served markdown ({served_tokens} tok) should be >= the composed "
        f"sub-sum ({observed} tok) once scaffolding headers are added"
    )


def test_rich_club_admission_favors_recently_reinforced_with_warm_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path))
    (tmp_path / "config.json").write_text(
        json.dumps({"identity": {"name": "alice", "languages": "en", "role": "developer"}})
    )
    monkeypatch.setattr("iai_mcp.capture.read_pending_live_events", lambda *a, **k: [])

    store = MemoryStore(path=tmp_path / "store")
    _seed_l0_identity(store)
    now = datetime.now(timezone.utc)

    def _mk(rid: UUID, text: str, created_at: datetime) -> MemoryRecord:
        return MemoryRecord(
            id=rid,
            tier="semantic",
            literal_surface=text,
            aaak_index="",
            embedding=[0.1] * EMBED_DIM,
            community_id=None,
            centrality=0.5,
            detail_level=5,
            pinned=False,
            stability=0.0,
            difficulty=0.0,
            last_reviewed=None,
            never_decay=False,
            never_merge=False,
            provenance=[],
            created_at=created_at,
            updated_at=created_at,
            tags=[],
            language="en",
        )

    stale_id = uuid4()
    store.insert(_mk(stale_id, "STALE-CENTRAL: structurally central but stale.", now - timedelta(days=90)))
    fresh_id = uuid4()
    store.insert(_mk(fresh_id, "FRESH-REINFORCED: recently reinforced.", now))

    rich_club = [stale_id, fresh_id]
    assignment = _assignment_with_members([stale_id, fresh_id])

    from iai_mcp.profile import default_state
    profile_state = {**default_state(), "wake_depth": "standard"}

    payload = _compose_session_start_payload(
        store, assignment, rich_club, session_id="uat-decay-reorder",
        profile_state=profile_state,
    )

    assert "FRESH-REINFORCED" in payload.rich_club
    assert "STALE-CENTRAL" in payload.rich_club
    assert payload.rich_club.index("FRESH-REINFORCED") < payload.rich_club.index("STALE-CENTRAL"), (
        "recently-reinforced record must be admitted/ordered ahead of the "
        "structurally-central-but-stale one"
    )


def _isolated_standard_payload(tmp_path, monkeypatch, subdir: str, seed_extra=None):
    root = tmp_path / subdir
    root.mkdir()
    monkeypatch.setenv("IAI_MCP_STORE", str(root))
    (root / "config.json").write_text(
        json.dumps({"identity": {"name": "alice", "languages": "en", "role": "developer"}})
    )
    monkeypatch.setattr("iai_mcp.capture.read_pending_live_events", lambda *a, **k: [])

    store = MemoryStore(path=root / "store")
    _seed_l0_identity(store)
    seeded_ids = _seed_alice_pinned(store, n=8)
    if seed_extra is not None:
        seed_extra(store)

    assignment = _assignment_with_members(seeded_ids[:3])
    rich_club = seeded_ids[3:6]

    from iai_mcp.profile import default_state
    profile_state = {**default_state(), "wake_depth": "standard"}

    return _compose_session_start_payload(
        store, assignment, rich_club, session_id="uat-token-budget-proc",
        profile_state=profile_state,
    )


def test_procedural_chunk_never_grows_session_start_budget(tmp_path, monkeypatch):
    baseline_payload = _isolated_standard_payload(tmp_path, monkeypatch, "baseline")
    baseline_tokens = baseline_payload.total_cached_tokens

    with_chunk_payload = _isolated_standard_payload(
        tmp_path, monkeypatch, "with_chunk", seed_extra=_seed_proc_chunk,
    )
    assert with_chunk_payload.total_cached_tokens == baseline_tokens, (
        f"procedural chunk changed total_cached_tokens: baseline={baseline_tokens}, "
        f"with_chunk={with_chunk_payload.total_cached_tokens}"
    )

    chunk_surface = "procedural chunk should never surface as session-start text"
    for field_name in ("l0", "l1", "rich_club"):
        with_field = getattr(with_chunk_payload, field_name)
        base_field = getattr(baseline_payload, field_name)
        assert chunk_surface not in with_field, (
            f"procedural chunk leaked into payload.{field_name}"
        )
        assert set(with_field.splitlines()) == set(base_field.splitlines()), (
            f"payload.{field_name} content must be identical (as a line set) "
            f"with vs. without the procedural chunk"
        )
    assert all(chunk_surface not in s for s in with_chunk_payload.l2), (
        "procedural chunk leaked into payload.l2"
    )
    def _l2_body(segment: str) -> str:
        return segment.split("] ", 1)[-1]

    assert len(with_chunk_payload.l2) == len(baseline_payload.l2), (
        "payload.l2 community count must be identical with vs. without the "
        "procedural chunk"
    )
    assert {_l2_body(s) for s in with_chunk_payload.l2} == {
        _l2_body(s) for s in baseline_payload.l2
    }, "payload.l2 content must be identical with vs. without the procedural chunk"

    assert chunk_surface not in with_chunk_payload.recent_thread, (
        "procedural chunk leaked into payload.recent_thread"
    )

    sensitivity_payload = _isolated_standard_payload(
        tmp_path, monkeypatch, "sensitivity", seed_extra=_seed_pinned_semantic,
    )
    assert sensitivity_payload.total_cached_tokens != baseline_tokens, (
        f"sensitivity mutant failed to move total_cached_tokens: "
        f"baseline={baseline_tokens}, sensitivity={sensitivity_payload.total_cached_tokens}"
    )


def test_cmd_session_start_healthy_marker_stays_within_budget(tmp_path, monkeypatch, capsys):
    from iai_mcp import cli as cli_mod
    from iai_mcp.core import dispatch

    store = MemoryStore(path=tmp_path)
    _seed_l0_identity(store)
    _seed_alice_pinned(store, n=8)

    def _stub(method, params, **_kw):
        return {"jsonrpc": "2.0", "id": 1, "result": dispatch(store, method, params)}

    monkeypatch.setattr(cli_mod, "_send_jsonrpc_request", _stub)

    rc = cli_mod.cmd_session_start(argparse.Namespace(session_id="uat-budget-cli"))
    out = capsys.readouterr().out

    assert rc == 0
    assert out != "", "seeded store must produce a non-empty payload -- proves the driven branch is non-vacuous"
    assert "HEALTHY" in out
    assert _approx_tokens(out) <= 3000


def test_source_watermark_line_stays_within_token_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path))
    (tmp_path / "config.json").write_text(
        json.dumps({"identity": {"name": "alice", "languages": "en", "role": "developer"}})
    )
    monkeypatch.setattr("iai_mcp.capture.read_pending_live_events", lambda *a, **k: [])

    store = MemoryStore(path=tmp_path / "store")
    _seed_l0_identity(store)
    seeded_ids = _seed_alice_pinned(store, n=8)

    assignment = _assignment_with_members(seeded_ids[:3])
    rich_club = seeded_ids[3:6]

    from iai_mcp.profile import default_state
    profile_state = {**default_state(), "wake_depth": "standard"}

    payload = _compose_session_start_payload(
        store, assignment, rich_club, session_id="uat-watermark-budget",
        profile_state=profile_state,
    )
    assert payload.source_watermark, (
        "a store with real inserts must produce a non-empty source_watermark"
    )

    served = format_payload_as_markdown(payload)
    assert served.startswith("<!-- iai-mcp:source_watermark="), (
        f"watermark line must lead the rendered pack. served[:80]={served[:80]!r}"
    )
    assert _approx_tokens(served) <= 3000, (
        f"served_tokens={_approx_tokens(served)} out of budget with watermark line"
    )


def test_cmd_session_start_healthy_marker_survives_hook_char_cap_boundary(monkeypatch, capsys):
    from iai_mcp import cli as cli_mod
    from iai_mcp.cli._capture import _AVAILABILITY_MARKER_HEALTHY

    marker_suffix_len = len(f"\n\n{_AVAILABILITY_MARKER_HEALTHY}")
    payload = "x" * (10000 - marker_suffix_len + 5)
    assert len(payload) < 10000
    assert len(payload) + marker_suffix_len > 10000
    monkeypatch.setattr("iai_mcp.session.format_payload_as_markdown", lambda _result: payload)
    monkeypatch.setattr(cli_mod, "_send_jsonrpc_request", lambda *a, **k: {"result": {}})

    rc = cli_mod.cmd_session_start(argparse.Namespace(session_id="uat-boundary"))
    out = capsys.readouterr().out

    assert rc == 0
    assert "HEALTHY" in out
    assert len(out) <= 10000

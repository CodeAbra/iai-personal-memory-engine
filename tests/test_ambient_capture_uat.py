from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

from iai_mcp import core
from iai_mcp.capture import drain_deferred_captures, write_deferred_captures
from iai_mcp.embed import embedder_for_store
from iai_mcp.store import MemoryStore


def _write_transcript(path: Path, turns: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(t) for t in turns) + "\n")


def test_correction_survives_no_save_chit_chat_dropped(tmp_path, monkeypatch):
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))

    correction_text = "actually, use bge-small not e5, alice decided"
    chit_chat_text = "lol ok"

    transcript_path = tmp_path / "transcript.jsonl"
    _write_transcript(
        transcript_path,
        [
            {"type": "user", "message": {"role": "user", "content": correction_text}},
            {"type": "assistant", "message": {"role": "assistant", "content": chit_chat_text}},
        ],
    )

    out_path = write_deferred_captures(
        session_id="uat-ambient",
        transcript_path=transcript_path,
        cwd=str(tmp_path),
    )
    assert out_path.exists()

    store = MemoryStore(path=tmp_path / "store")
    counts = drain_deferred_captures(store)

    assert counts.get("events_inserted", 0) >= 1, counts
    assert counts.get("events_skipped_intentional", 0) >= 1, counts

    stored_ids = store.db.open_table("records").to_pandas()["id"].tolist()
    stored_surfaces = [store.get(UUID(rid)).literal_surface for rid in stored_ids]
    assert correction_text in stored_surfaces, (
        f"correction {correction_text!r} missing from store records: {stored_surfaces!r}"
    )
    assert chit_chat_text not in stored_surfaces, (
        f"chit-chat {chit_chat_text!r} leaked into store records: {stored_surfaces!r}"
    )

    store.db.reembed_pending_rows(embedder_for_store(store))

    response = core.dispatch(
        store,
        "memory_recall",
        {
            "cue": "what embedding model did alice decide to use",
            "session_id": "-",
            "budget_tokens": 2000,
        },
    )
    hits = response.get("hits", [])
    surfaces = [h.get("literal_surface") for h in hits]

    assert correction_text in surfaces, (
        f"correction {correction_text!r} did not surface via no-save ambient "
        f"capture; got surfaces={surfaces!r}"
    )

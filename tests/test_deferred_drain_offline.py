from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path

from tests._helpers import make_tmp_store, set_tmp_env

from iai_mcp.deferred_drain import (
    enumerate_backlog,
    plan_batches,
    run_deferred_drain,
)


def _write_backlog_file(path: Path, session_id: str, texts: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "cwd": "/tmp/work",
        "deferred_at": "2026-01-01T00:00:00+00:00",
        "session_id": session_id,
        "version": 1,
    }
    lines = [json.dumps(header)]
    for i, text in enumerate(texts):
        event = {
            "cue": text,
            "role": "user",
            "source_uuid": f"{session_id}-{i}",
            "text": text,
            "tier": "episodic",
            "ts": "2026-01-01T00:00:00+00:00",
        }
        lines.append(json.dumps(event))
    path.write_text("\n".join(lines) + "\n")
    return len(texts)


def _make_three_type_backlog(deferred_dir: Path) -> int:
    deferred_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    total += _write_backlog_file(
        deferred_dir / "plain.jsonl",
        "sess-plain",
        [
            "plainzzz alpha memory line one for drain",
            "plainzzz beta memory line two for drain",
        ],
    )
    total += _write_backlog_file(
        deferred_dir / "plain.crash-1.jsonl",
        "sess-crash",
        [
            "crashzzz gamma memory line one for drain",
            "crashzzz delta memory line two for drain",
        ],
    )
    quarantine_dir = deferred_dir / ".quarantine"
    total += _write_backlog_file(
        quarantine_dir / "20260101T000000Z-plain.jsonl",
        "sess-quar",
        [
            "quarzzz epsilon memory line one for drain",
            "quarzzz zeta memory line two for drain",
        ],
    )
    return total


def _all_files(deferred_dir: Path) -> set[Path]:
    return {p for p in deferred_dir.rglob("*") if p.is_file()}


def _surfaces(tmp_path: Path) -> list[str]:
    store = make_tmp_store(tmp_path)
    try:
        return [r.literal_surface for r in store.all_records()]
    finally:
        store.close()


def _spawn_dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_enumerate_includes_all_three_types(tmp_path):
    deferred_dir = tmp_path / "deferred-captures"
    _make_three_type_backlog(deferred_dir)

    _write_backlog_file(
        deferred_dir / "live.live.jsonl", "sess-live", ["live decoy line should be skipped"]
    )
    _write_backlog_file(
        deferred_dir / "plain.processing-99999.jsonl",
        "sess-proc",
        ["processing decoy line should be skipped"],
    )

    files = enumerate_backlog(deferred_dir)
    names = {p.name for p in files}

    assert "plain.jsonl" in names
    assert "plain.crash-1.jsonl" in names
    assert "20260101T000000Z-plain.jsonl" in names
    quarantine_paths = {p for p in files if p.parent.name == ".quarantine"}
    assert quarantine_paths, "quarantine file must be enumerated"

    assert "live.live.jsonl" not in names
    assert "plain.processing-99999.jsonl" not in names

    assert enumerate_backlog(deferred_dir) == files


def test_dry_run_mutates_nothing_and_reports_counts(tmp_path, monkeypatch):
    deferred_dir = tmp_path / "deferred-captures"
    total_events = _make_three_type_backlog(deferred_dir)
    before = _all_files(deferred_dir)

    set_tmp_env(monkeypatch, tmp_path)
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "hippo"))

    result = run_deferred_drain(
        deferred_dir=deferred_dir,
        store_root=tmp_path / "hippo",
        dry_run=True,
    )

    assert _all_files(deferred_dir) == before, "dry-run must remove nothing"
    assert result["dry_run"] is True
    assert result["events_seen"] == total_events
    assert result["inserted"] == 0
    assert result["batches"], "batch plan must be present in dry-run"
    assert result["total_bytes"] > 0
    assert make_tmp_store(tmp_path).active_records_count() == 0


def test_real_run_drains_all_three_types_zero_loss(tmp_path, monkeypatch):
    deferred_dir = tmp_path / "deferred-captures"
    total_events = _make_three_type_backlog(deferred_dir)

    set_tmp_env(monkeypatch, tmp_path)
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "hippo"))

    result = run_deferred_drain(
        deferred_dir=deferred_dir,
        store_root=tmp_path / "hippo",
        dry_run=False,
    )

    assert result["reconciled"] is True
    assert result["events_seen"] == total_events
    assert result["inserted"] == result["events_seen"]
    assert result["remaining_events"] == 0
    assert result["count_after"] == result["count_before"] + result["inserted"]

    surfaces = " ".join(_surfaces(tmp_path))
    assert "plainzzz" in surfaces
    assert "crashzzz" in surfaces
    assert "quarzzz" in surfaces


def test_reconciliation_authority_agrees(tmp_path, monkeypatch):
    deferred_dir = tmp_path / "deferred-captures"
    _make_three_type_backlog(deferred_dir)

    _write_backlog_file(deferred_dir / "headeronly.jsonl", "sess-empty", [])
    (deferred_dir / "blank.jsonl").write_text("")

    set_tmp_env(monkeypatch, tmp_path)
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "hippo"))

    result = run_deferred_drain(
        deferred_dir=deferred_dir,
        store_root=tmp_path / "hippo",
        dry_run=False,
    )

    assert result["events_seen"] == result["child_events_seen"]
    assert result["reconciled"] is True


def test_quarantine_files_are_consumed(tmp_path, monkeypatch):
    deferred_dir = tmp_path / "deferred-captures"
    quarantine_dir = deferred_dir / ".quarantine"
    events = _write_backlog_file(
        quarantine_dir / "20260101T000000Z-only.jsonl",
        "sess-quar-only",
        [
            "quaronly token one for the stranded sink",
            "quaronly token two for the stranded sink",
        ],
    )

    set_tmp_env(monkeypatch, tmp_path)
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "hippo"))

    result = run_deferred_drain(
        deferred_dir=deferred_dir,
        store_root=tmp_path / "hippo",
        dry_run=False,
    )

    assert result["events_seen"] == events
    assert result["inserted"] == result["events_seen"]
    assert "quaronly" in " ".join(_surfaces(tmp_path))


def test_rerun_is_idempotent(tmp_path, monkeypatch):
    deferred_dir = tmp_path / "deferred-captures"
    total_events = _make_three_type_backlog(deferred_dir)

    set_tmp_env(monkeypatch, tmp_path)
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "hippo"))

    first = run_deferred_drain(
        deferred_dir=deferred_dir,
        store_root=tmp_path / "hippo",
        dry_run=False,
    )
    assert first["inserted"] == total_events
    count_after_first = make_tmp_store(tmp_path).active_records_count()

    _make_three_type_backlog(deferred_dir)

    second = run_deferred_drain(
        deferred_dir=deferred_dir,
        store_root=tmp_path / "hippo",
        dry_run=False,
    )

    assert second["inserted"] == 0
    assert second["reinforced"] == 0
    assert second["skipped_existing"] == second["events_seen"]
    assert second["reconciled"] is True
    assert make_tmp_store(tmp_path).active_records_count() == count_after_first


def test_batches_are_byte_bounded(tmp_path):
    deferred_dir = tmp_path / "deferred-captures"
    deferred_dir.mkdir(parents=True, exist_ok=True)

    sizes = []
    for n in range(10):
        text = f"bytebound token {n} " + ("padding word " * 200)
        path = deferred_dir / f"small-{n}.jsonl"
        _write_backlog_file(path, f"sess-bb-{n}", [text])
        sizes.append(path.stat().st_size)

    big_text = "bytebound big " + ("padding word " * 4000)
    big = deferred_dir / "big.jsonl"
    _write_backlog_file(big, "sess-bb-big", [big_text])

    batch_bytes = max(sizes) * 2
    assert big.stat().st_size > batch_bytes, "big file must exceed batch_bytes"

    files = enumerate_backlog(deferred_dir)
    batches = plan_batches(files, batch_bytes)

    assert len(batches) > 1
    for batch in batches:
        if len(batch) > 1:
            assert sum(p.stat().st_size for p in batch) <= batch_bytes

    assert any(len(b) == 1 and b[0] == big for b in batches)

    flat = [p for b in batches for p in b]
    assert sorted(flat, key=str) == sorted(files, key=str)
    assert len(flat) == len(set(flat))


def test_large_corpus_spawns_distinct_child_processes(tmp_path, monkeypatch):
    deferred_dir = tmp_path / "deferred-captures"
    deferred_dir.mkdir(parents=True, exist_ok=True)

    sizes = []
    for n in range(6):
        text = f"isozzz token {n} for the per-batch isolation drain test"
        path = deferred_dir / f"iso-{n}.jsonl"
        _write_backlog_file(path, f"sess-iso-{n}", [text])
        sizes.append(path.stat().st_size)

    set_tmp_env(monkeypatch, tmp_path)
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "hippo"))

    batch_bytes = max(sizes) * 2
    result = run_deferred_drain(
        deferred_dir=deferred_dir,
        store_root=tmp_path / "hippo",
        batch_bytes=batch_bytes,
        dry_run=False,
    )

    assert len(result["batches"]) >= 2
    assert len(set(result["child_pids"])) >= 2, (
        "each byte-bounded batch must run in its own spawned child process"
    )
    assert result["reconciled"] is True
    assert result["remaining_events"] == 0


def test_live_daemon_forces_refusal_without_force(tmp_path, monkeypatch):
    set_tmp_env(monkeypatch, tmp_path)
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "hippo"))

    import iai_mcp.migrate._dead_pid_unlock as dpu
    import iai_mcp.deferred_drain as dd
    from iai_mcp.cli._maintenance import cmd_deferred_drain

    monkeypatch.setattr(dpu, "_read_live_daemon_pid", lambda: 12345)

    called = {"spawned": False}

    def _must_not_run(**kwargs):
        called["spawned"] = True
        raise AssertionError("must not spawn when a live daemon is detected")

    monkeypatch.setattr(dd, "run_deferred_drain", _must_not_run)

    import argparse

    ns = argparse.Namespace(
        dry_run=False,
        json=True,
        batch_bytes=100 * 1024 * 1024,
        force=False,
    )
    rc = cmd_deferred_drain(ns)
    assert rc != 0
    assert called["spawned"] is False, "no child must spawn under live-daemon refusal"

    def _stub_ok(**kwargs):
        return {
            "dry_run": False,
            "files_enumerated": 0,
            "events_seen": 0,
            "total_bytes": 0,
            "batches": [],
            "inserted": 0,
            "reinforced": 0,
            "skipped": 0,
            "count_before": 0,
            "count_after": 0,
            "remaining_events": 0,
            "child_events_seen": 0,
            "child_pids": [],
            "reconciled": True,
        }

    monkeypatch.setattr(dd, "run_deferred_drain", _stub_ok)
    ns.force = True
    assert cmd_deferred_drain(ns) == 0


def test_child_constructs_own_store_key_not_passed_as_value():
    import iai_mcp.deferred_drain_worker as w

    src = inspect.getsource(w)

    assert "MemoryStore(" in src, "child must construct its own store"
    assert "store_root" in src, "child receives a store-root path"

    for forbidden in ("crypto_key", "aes_key", ".crypto.key", "key_bytes"):
        assert forbidden not in src, f"key material must not appear in the worker: {forbidden}"

    tree = ast.parse(src)
    module_imports = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert all(
        isinstance(n, ast.ImportFrom) and n.module == "__future__"
        for n in module_imports
    ), f"unexpected module-level import: {module_imports}"


def test_stale_processing_marker_unlocked_preflight(tmp_path, monkeypatch):
    deferred_dir = tmp_path / "deferred-captures"
    deferred_dir.mkdir(parents=True, exist_ok=True)

    dead_pid = _spawn_dead_pid()
    _write_backlog_file(
        deferred_dir / f"stranded.processing-{dead_pid}.jsonl",
        "sess-stranded",
        [
            "strandedzzz token recovered by the dead-pid pre-flight",
            "strandedzzz token two recovered by pre-flight",
        ],
    )

    set_tmp_env(monkeypatch, tmp_path)
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "hippo"))

    result = run_deferred_drain(
        deferred_dir=deferred_dir,
        store_root=tmp_path / "hippo",
        dry_run=False,
    )

    assert result["inserted"] >= 2
    assert "strandedzzz" in " ".join(_surfaces(tmp_path))


def test_pre_embed_skip_does_not_embed_duplicate(tmp_path, monkeypatch):
    import iai_mcp.embed as embed_mod
    from iai_mcp.deferred_drain_worker import _drain_files

    store = make_tmp_store(tmp_path)

    dup_text = "duplicate already-present line that must not be re-embedded"
    new_text = "genuinely new line that must be embedded once and inserted"
    session_id = "sess-preembed"
    role = "user"
    ts = "2026-01-01T00:00:00+00:00"
    dup_uuid = f"{session_id}-0"

    from iai_mcp.capture import capture_turn

    seed = capture_turn(
        store,
        cue=dup_text,
        text=dup_text,
        tier="episodic",
        session_id=session_id,
        role=role,
        ts=ts,
        source_uuid=dup_uuid,
    )
    assert seed["status"] == "inserted"

    real_factory = embed_mod.embedder_for_store
    embedded: list[str] = []

    class _SpyEmbedder:
        def __init__(self, inner):
            self._inner = inner

        def embed(self, text):
            embedded.append(text)
            if dup_text in text:
                raise AssertionError(
                    "the already-present duplicate must never be embedded"
                )
            return self._inner.embed(text)

    monkeypatch.setattr(
        embed_mod,
        "embedder_for_store",
        lambda s: _SpyEmbedder(real_factory(s)),
    )

    backlog = tmp_path / "deferred-captures" / "preembed.jsonl"
    _write_backlog_file(backlog, session_id, [dup_text, new_text])

    try:
        tally = _drain_files(store, [str(backlog)])
    finally:
        store.close()

    assert tally["skipped_existing"] == 1
    assert tally["inserted"] == 1
    assert tally["reinforced"] == 0
    assert tally["events_seen"] == 2
    assert (
        tally["inserted"]
        + tally["reinforced"]
        + tally["skipped_existing"]
        + tally["skipped"]
        == tally["events_seen"]
    )

    assert any(new_text in t for t in embedded)
    assert not any(dup_text in t for t in embedded)

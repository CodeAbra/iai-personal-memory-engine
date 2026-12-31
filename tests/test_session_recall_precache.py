from __future__ import annotations

import datetime as _dt
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from iai_mcp.session import SESSION_START_CACHE_MAX_CHARS

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell hook")

HOOK_PATH = Path(__file__).resolve().parent.parent / "src" / "iai_mcp" / "_deploy" / "hooks" / "iai-mcp-session-recall.sh"
CACHE_REL = ".iai-mcp/.session-start-payload.cached.md"
WAKE_DEPTH_SIDECAR_REL = ".iai-mcp/.session-wake-depth"
SENTINEL = "SENTINEL_LIVE_PATH_OK"
UNAVAILABLE_MARKER = "[iai-mcp memory: UNAVAILABLE]"
_STALE_SUFFIX = "\n\n[iai-mcp memory: STALE]"
CACHE_HEAD_CAP = SESSION_START_CACHE_MAX_CHARS - len(_STALE_SUFFIX)

def _today_log_path(home: Path) -> Path:
    today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
    return home / ".iai-mcp" / "logs" / f"recall-{today}.log"

def _fresh_store(tmp_path, monkeypatch):
    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path / "iai"))
    monkeypatch.setenv("IAI_MCP_EMBED_DIM", "384")
    from iai_mcp.store import MemoryStore
    return MemoryStore()

def _make_stub_cli(dir_: Path, script: str) -> Path:
    cli = dir_ / "iai-mcp"
    cli.write_text(script)
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return cli

def _run_hook(home: Path, *, extra_env: dict[str, str] | None = None,
              stdin_payload: str = '{"session_id":"x","source":"startup","cwd":"/tmp","transcript_path":""}',
              timeout: float = 10.0):
    env = os.environ.copy()
    env["HOME"] = str(home)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(HOOK_PATH)],
        input=stdin_payload,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )

def _count_session_started_events(store) -> int:
    from iai_mcp.events import query_events
    rows = query_events(store, kind="session_started", limit=10000)
    return len(list(rows))

def test_daemon_writes_cache_on_rem_completion(tmp_path, monkeypatch):
    from iai_mcp import core, daemon as daemon_mod
    from iai_mcp import retrieve
    from iai_mcp.session import (
        _compose_session_start_payload,
        format_payload_as_markdown,
    )

    store = _fresh_store(tmp_path, monkeypatch)
    monkeypatch.setitem(core._profile_state, "wake_depth", "standard")

    from iai_mcp.core import _seed_l0_identity
    _seed_l0_identity(store)

    from datetime import datetime, timezone
    from uuid import uuid4
    from iai_mcp.types import EMBED_DIM, MemoryRecord
    _now = datetime.now(timezone.utc)
    for _i in range(3):
        store.insert(MemoryRecord(
            id=uuid4(),
            tier="semantic",
            literal_surface=f"Pinned fact {_i}: high-detail context.",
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
            created_at=_now,
            updated_at=_now,
            tags=[],
            language="en",
        ))

    events_before = _count_session_started_events(store)

    cache_path = tmp_path / "session-start-payload.cached.md"
    daemon_mod._write_session_start_cache(store, cache_path=cache_path)

    assert cache_path.exists(), "cache file was not created"
    content = cache_path.read_text(encoding="utf-8")
    assert content, "cache file is empty — wake_depth=standard should produce content"
    assert len(content) <= SESSION_START_CACHE_MAX_CHARS, (
        f"cache content exceeds the {SESSION_START_CACHE_MAX_CHARS}-char cap"
    )

    _g, asgn, rc = retrieve.build_runtime_graph(store)
    payload = _compose_session_start_payload(
        store, asgn, rc,
        session_id="precache",
        profile_state=dict(core._profile_state),
    )
    expected = format_payload_as_markdown(payload)[:SESSION_START_CACHE_MAX_CHARS]
    assert content == expected, "cache content does not match _compose_session_start_payload output"

    events_after = _count_session_started_events(store)
    assert events_after == events_before, (
        f"precache writer emitted {events_after - events_before} session_started "
        f"event(s); should be 0 (compose-vs-emit split is broken)"
    )

def test_precache_writer_composes_from_real_hydrated_wake_depth(tmp_path, monkeypatch):
    from iai_mcp import core, daemon as daemon_mod
    from iai_mcp import retrieve
    import iai_mcp.session as session_mod
    from iai_mcp.session import _compose_session_start_payload

    store = _fresh_store(tmp_path, monkeypatch)
    monkeypatch.setitem(core._profile_state, "wake_depth", "deep")

    from iai_mcp.core import _seed_l0_identity
    _seed_l0_identity(store)

    captured: dict = {}
    real_compose = session_mod._compose_session_start_payload

    def _capturing_compose(*args, **kwargs):
        result = real_compose(*args, **kwargs)
        captured["profile_state"] = kwargs.get("profile_state")
        captured["payload"] = result
        return result

    monkeypatch.setattr(session_mod, "_compose_session_start_payload", _capturing_compose)

    cache_path = tmp_path / "deep-cache.md"
    daemon_mod._write_session_start_cache(store, cache_path=cache_path)

    assert captured.get("profile_state") is not None, "writer never reached composition"
    assert captured["profile_state"].get("wake_depth") == "deep", (
        "writer composed with a hardcoded value instead of the store's real hydrated wake_depth"
    )
    payload_deep = captured["payload"]
    assert payload_deep.wake_depth == "deep"

    _g, assignment, rc = retrieve.build_runtime_graph(store)
    payload_standard = _compose_session_start_payload(
        store, assignment, rc,
        session_id="precache",
        profile_state={"wake_depth": "standard"},
    )
    assert payload_standard.wake_depth == "standard"
    assert payload_deep != payload_standard, (
        "a deep-tuned store must yield a payload distinct from the standard-tuned composition"
    )

def test_precache_clamps_tampered_wake_depth_to_minimal(tmp_path, monkeypatch):
    from iai_mcp import core, daemon as daemon_mod
    import iai_mcp.session as session_mod
    from iai_mcp.session import _compose_session_start_payload

    store = _fresh_store(tmp_path, monkeypatch)
    monkeypatch.setitem(core._profile_state, "wake_depth", "corrupted-depth")

    from iai_mcp.core import _seed_l0_identity
    _seed_l0_identity(store)

    captured: dict = {}
    real_compose = session_mod._compose_session_start_payload

    def _capturing_compose(*args, **kwargs):
        captured["profile_state"] = kwargs.get("profile_state")
        return real_compose(*args, **kwargs)

    monkeypatch.setattr(session_mod, "_compose_session_start_payload", _capturing_compose)

    cache_path = tmp_path / "tamper-cache.md"
    daemon_mod._write_session_start_cache(store, cache_path=cache_path)

    assert captured.get("profile_state") is not None
    assert captured["profile_state"].get("wake_depth") == "minimal", (
        "an out-of-enum wake_depth must clamp to minimal before reaching composition"
    )
    assert cache_path.exists(), "cache write must not crash on a tampered wake_depth"

def test_cache_file_mode_is_owner_only(tmp_path, monkeypatch):
    from iai_mcp import daemon as daemon_mod

    store = _fresh_store(tmp_path, monkeypatch)

    from iai_mcp.core import _seed_l0_identity
    _seed_l0_identity(store)

    from datetime import datetime, timezone
    from uuid import uuid4
    from iai_mcp.types import EMBED_DIM, MemoryRecord
    _now = datetime.now(timezone.utc)
    for _i in range(3):
        store.insert(MemoryRecord(
            id=uuid4(),
            tier="semantic",
            literal_surface=f"Pinned fact {_i}: high-detail context.",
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
            created_at=_now,
            updated_at=_now,
            tags=[],
            language="en",
        ))

    cache_path = tmp_path / "session-start-payload.cached.md"
    daemon_mod._write_session_start_cache(store, cache_path=cache_path)

    assert cache_path.exists(), "cache file was not created"
    assert oct(stat.S_IMODE(cache_path.stat().st_mode)) == "0o600", (
        f"cache file mode is not 0o600; got "
        f"{oct(stat.S_IMODE(cache_path.stat().st_mode))}"
    )

def test_precache_does_not_compress_payload(tmp_path, monkeypatch):
    from iai_mcp import daemon as daemon_mod

    store = _fresh_store(tmp_path, monkeypatch)

    from iai_mcp.core import _seed_l0_identity
    _seed_l0_identity(store)

    from datetime import datetime, timezone
    from uuid import uuid4
    from iai_mcp.types import EMBED_DIM, MemoryRecord
    _now = datetime.now(timezone.utc)
    for _i in range(3):
        store.insert(MemoryRecord(
            id=uuid4(),
            tier="semantic",
            literal_surface=f"Pinned fact {_i}: high-detail context.",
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
            created_at=_now,
            updated_at=_now,
            tags=[],
            language="en",
        ))

    cache_path = tmp_path / "c.md"
    daemon_mod._write_session_start_cache(store, cache_path=cache_path)

    assert cache_path.exists(), "cache file was not created by the precache writer"
    assert cache_path.read_text(encoding="utf-8"), "cache file is empty after precache write"

def test_format_payload_as_markdown_wake_depth_marker_both_shapes():
    from iai_mcp.session import format_payload_as_markdown, SessionStartPayload

    watermark = "2026-09-06T15:00:00.000000+00:00"

    payload_dc = SessionStartPayload(
        l0="identity content", wake_depth="deep", source_watermark=watermark,
    )
    rendered_dc = format_payload_as_markdown(payload_dc)
    lines_dc = rendered_dc.split("\n")
    assert lines_dc[0] == f"<!-- iai-mcp:source_watermark={watermark} -->"
    assert lines_dc[1] == "<!-- iai-mcp:wake_depth=deep -->"

    payload_dict = {
        "l0": "identity content",
        "wake_depth": "standard",
        "source_watermark": watermark,
    }
    rendered_dict = format_payload_as_markdown(payload_dict)
    lines_dict = rendered_dict.split("\n")
    assert lines_dict[0] == f"<!-- iai-mcp:source_watermark={watermark} -->"
    assert lines_dict[1] == "<!-- iai-mcp:wake_depth=standard -->"


def test_daemon_writes_wake_depth_sidecar_reflecting_current_depth(tmp_path, monkeypatch):
    from iai_mcp import core, daemon as daemon_mod

    store = _fresh_store(tmp_path, monkeypatch)
    monkeypatch.setitem(core._profile_state, "wake_depth", "deep")

    sidecar_path = tmp_path / "wake-depth.sidecar"
    daemon_mod._write_wake_depth_sidecar(store, sidecar_path=sidecar_path)

    assert sidecar_path.exists(), "sidecar was not created"
    assert sidecar_path.read_text(encoding="utf-8").strip() == "deep"
    assert oct(stat.S_IMODE(sidecar_path.stat().st_mode)) == "0o600", (
        f"sidecar mode is not 0o600; got "
        f"{oct(stat.S_IMODE(sidecar_path.stat().st_mode))}"
    )


def test_wake_depth_sidecar_diverges_from_stale_embedded_marker(tmp_path, monkeypatch):
    from iai_mcp import core, daemon as daemon_mod

    store = _fresh_store(tmp_path, monkeypatch)
    monkeypatch.setitem(core._profile_state, "wake_depth", "standard")

    from iai_mcp.core import _seed_l0_identity
    _seed_l0_identity(store)

    cache_path = tmp_path / "cache.md"
    daemon_mod._write_session_start_cache(store, cache_path=cache_path)
    cache_content = cache_path.read_text(encoding="utf-8")
    embedded_line = cache_content.split("\n")[1]
    assert embedded_line == "<!-- iai-mcp:wake_depth=standard -->"

    monkeypatch.setitem(core._profile_state, "wake_depth", "deep")
    sidecar_path = tmp_path / "wake-depth.sidecar"
    daemon_mod._write_wake_depth_sidecar(store, sidecar_path=sidecar_path)
    sidecar_value = sidecar_path.read_text(encoding="utf-8").strip()

    assert sidecar_value == "deep"
    assert sidecar_value != "standard", (
        "the compose-time embedded marker must differ from the live sidecar "
        "after an un-refreshed depth change"
    )


def test_hook_reads_cache_when_fresh(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp").mkdir()

    cache_content = "# L0 identity\nfresh-cache-content-marker"
    (home / CACHE_REL).write_text(cache_content)

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(stub_dir, "#!/usr/bin/env bash\necho CLI_SHOULD_NOT_BE_CALLED\nexit 0\n")
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == cache_content, (
        f"hook did not return cache verbatim. stdout={proc.stdout!r}"
    )
    assert "CLI_SHOULD_NOT_BE_CALLED" not in proc.stdout, (
        "hook called the CLI instead of reading the cache"
    )

    log_path = _today_log_path(home)
    assert log_path.exists(), f"hook log missing: {log_path}"
    log_text = log_path.read_text(encoding="utf-8")
    assert "cache-hit age=" in log_text, (
        f"expected 'cache-hit age=' marker in log; got:\n{log_text}"
    )

def test_hook_cache_at_exact_head_cap_not_truncated(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp").mkdir()

    prefix = "# L0 identity\n"
    cache_content = prefix + ("A" * (CACHE_HEAD_CAP - len(prefix)))
    assert len(cache_content) == CACHE_HEAD_CAP
    (home / CACHE_REL).write_text(cache_content)

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(stub_dir, "#!/usr/bin/env bash\necho CLI_SHOULD_NOT_BE_CALLED\nexit 0\n")
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == cache_content, (
        f"a cache at exactly cache_head_cap must serve byte-identical, no "
        f"truncation. got {len(proc.stdout)} bytes, expected {len(cache_content)}"
    )


def test_hook_cache_over_head_cap_is_truncated(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp").mkdir()

    prefix = "# L0 identity\n"
    over_size = CACHE_HEAD_CAP + 100
    cache_content = prefix + ("A" * (over_size - len(prefix)))
    assert len(cache_content) == over_size
    (home / CACHE_REL).write_text(cache_content)

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(stub_dir, "#!/usr/bin/env bash\necho CLI_SHOULD_NOT_BE_CALLED\nexit 0\n")
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home)
    assert proc.returncode == 0, proc.stderr
    assert len(proc.stdout) == CACHE_HEAD_CAP, (
        f"expected truncation to exactly {CACHE_HEAD_CAP} bytes, "
        f"got {len(proc.stdout)}"
    )
    assert proc.stdout == cache_content[:CACHE_HEAD_CAP]


def test_hook_falls_back_when_cache_absent(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp").mkdir()

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(stub_dir, f"#!/usr/bin/env bash\nprintf '%s' '{SENTINEL}'\nexit 0\n")
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home)
    assert proc.returncode == 0, proc.stderr
    assert SENTINEL in proc.stdout, (
        f"fallback CLI sentinel not in stdout. stdout={proc.stdout!r}"
    )

    log_path = _today_log_path(home)
    assert log_path.exists(), f"hook log missing: {log_path}"
    log_text = log_path.read_text(encoding="utf-8")
    assert "cache-miss absent" in log_text, (
        f"expected 'cache-miss absent' marker in log; got:\n{log_text}"
    )

def test_hook_serves_stale_cache(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp" / "hippo").mkdir(parents=True)

    cache_content = (
        "<!-- iai-mcp:source_watermark=2026-09-01T00:00:00.000000+00:00 -->\n\n"
        "# stale\nold content that must still be served"
    )
    stale_cache = home / CACHE_REL
    stale_cache.write_text(cache_content)
    (home / ".iai-mcp" / "hippo" / ".max-created-at").write_text(
        "2026-09-06T15:30:00.000000+00:00"
    )

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(stub_dir, "#!/usr/bin/env bash\necho CLI_SHOULD_NOT_BE_CALLED\nexit 0\n")
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{cache_content}\n\n[iai-mcp memory: STALE]", (
        f"hook did not serve the cache plus the STALE marker. stdout={proc.stdout!r}"
    )
    assert "CLI_SHOULD_NOT_BE_CALLED" not in proc.stdout, (
        "hook called the CLI instead of reading the stale cache"
    )

    log_path = _today_log_path(home)
    assert log_path.exists(), f"hook log missing: {log_path}"
    log_text = log_path.read_text(encoding="utf-8")
    assert "cache-hit age=" in log_text, (
        f"expected 'cache-hit age=' marker in log; got:\n{log_text}"
    )
    assert "stale=true" in log_text, (
        f"expected 'stale=true' detection signal in log; got:\n{log_text}"
    )


def test_hook_sub_hour_divergence_does_not_fire(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp" / "hippo").mkdir(parents=True)

    cache_content = (
        "<!-- iai-mcp:source_watermark=2026-09-06T15:05:00.000000+00:00 -->\n\n"
        "# fresh enough\nsame-hour content"
    )
    (home / CACHE_REL).write_text(cache_content)
    (home / ".iai-mcp" / "hippo" / ".max-created-at").write_text(
        "2026-09-06T15:59:59.999999+00:00"
    )

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(stub_dir, "#!/usr/bin/env bash\necho CLI_SHOULD_NOT_BE_CALLED\nexit 0\n")
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == cache_content, (
        f"a sub-hour divergence must serve the cache verbatim, no marker. "
        f"stdout={proc.stdout!r}"
    )

    log_text = _today_log_path(home).read_text(encoding="utf-8")
    assert "stale=false" in log_text, (
        f"expected 'stale=false' for a sub-hour divergence; got:\n{log_text}"
    )


def test_hook_honors_iai_mcp_store_for_live_sidecar(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp" / "hippo").mkdir(parents=True)

    cache_content = (
        "<!-- iai-mcp:source_watermark=2026-09-01T00:00:00.000000+00:00 -->\n\n"
        "# custom store\ncontent served from the custom-store deployment"
    )
    (home / CACHE_REL).write_text(cache_content)
    (home / ".iai-mcp" / "hippo" / ".max-created-at").write_text(
        "2026-09-01T00:30:00.000000+00:00"
    )

    custom_store = tmp_path / "custom-store"
    (custom_store / "hippo").mkdir(parents=True)
    (custom_store / "hippo" / ".max-created-at").write_text(
        "2026-09-06T15:30:00.000000+00:00"
    )

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(stub_dir, "#!/usr/bin/env bash\necho CLI_SHOULD_NOT_BE_CALLED\nexit 0\n")
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home, extra_env={"IAI_MCP_STORE": str(custom_store)})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{cache_content}\n\n[iai-mcp memory: STALE]", (
        f"hook must compare against the IAI_MCP_STORE sidecar, not the "
        f"default $HOME one. stdout={proc.stdout!r}"
    )


def test_hook_embedded_watermark_matches_real_store_insert(tmp_path, monkeypatch):
    store = _fresh_store(tmp_path, monkeypatch)

    from iai_mcp.core import _seed_l0_identity
    _seed_l0_identity(store)

    from datetime import datetime, timezone
    from uuid import uuid4
    from iai_mcp.types import EMBED_DIM, MemoryRecord
    now = datetime.now(timezone.utc)
    store.insert(MemoryRecord(
        id=uuid4(),
        tier="semantic",
        literal_surface="real insert stamps the sidecar",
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
    ))

    from iai_mcp import store_watermark
    sidecar_dir = getattr(store.db, "_hippo_dir", store.root / "hippo")
    sidecar_value = store_watermark.read(sidecar_dir)
    assert sidecar_value, "real insert must have stamped the sidecar"

    from iai_mcp import retrieve
    from iai_mcp.session import _compose_session_start_payload
    _g, asgn, rc = retrieve.build_runtime_graph(store)
    payload = _compose_session_start_payload(
        store, asgn, rc,
        session_id="discriminating",
        profile_state={"wake_depth": "standard"},
    )
    assert payload.source_watermark == sidecar_value, (
        f"pack watermark {payload.source_watermark!r} != sidecar {sidecar_value!r}"
    )


def test_hook_wake_depth_mismatch_falls_through_to_live_cli(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp" / "hippo").mkdir(parents=True)

    cache_content = (
        "<!-- iai-mcp:source_watermark=2026-09-06T15:30:00.000000+00:00 -->\n"
        "<!-- iai-mcp:wake_depth=minimal -->\n\n"
        "# content\nsome cached content"
    )
    (home / CACHE_REL).write_text(cache_content)
    (home / ".iai-mcp" / "hippo" / ".max-created-at").write_text(
        "2026-09-06T15:45:00.000000+00:00"
    )
    (home / WAKE_DEPTH_SIDECAR_REL).write_text("deep")

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(stub_dir, f"#!/usr/bin/env bash\nprintf '%s' '{SENTINEL}'\nexit 0\n")
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == SENTINEL, (
        f"hook did not fall through to the live CLI on a proven wake_depth "
        f"mismatch. stdout={proc.stdout!r}"
    )

    log_text = _today_log_path(home).read_text(encoding="utf-8")
    assert "wake_depth_stale=true" in log_text, (
        f"expected 'wake_depth_stale=true' detection signal in log; got:\n{log_text}"
    )


def test_hook_wake_depth_mismatch_serves_stale_cache_when_cli_unavailable(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp" / "hippo").mkdir(parents=True)

    cache_content = (
        "<!-- iai-mcp:source_watermark=2026-09-06T15:30:00.000000+00:00 -->\n"
        "<!-- iai-mcp:wake_depth=minimal -->\n\n"
        "# content\nsome cached content"
    )
    (home / CACHE_REL).write_text(cache_content)
    (home / ".iai-mcp" / "hippo" / ".max-created-at").write_text(
        "2026-09-06T15:45:00.000000+00:00"
    )
    (home / WAKE_DEPTH_SIDECAR_REL).write_text("deep")

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(
        stub_dir,
        f"#!/usr/bin/env bash\nprintf '%s' '{UNAVAILABLE_MARKER}'\nexit 0\n",
    )
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{cache_content}\n\n[iai-mcp memory: STALE]", (
        f"hook did not fall back to cache+STALE when the CLI was unavailable "
        f"after a wake_depth fall-through. stdout={proc.stdout!r}"
    )

    log_text = _today_log_path(home).read_text(encoding="utf-8")
    assert "wake-depth-fallthrough cli-unavailable served-stale-cache" in log_text, (
        f"expected fall-through-served-stale marker in log; got:\n{log_text}"
    )


def test_hook_wake_depth_mismatch_serves_stale_cache_when_cli_unresolvable(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp" / "hippo").mkdir(parents=True)

    cache_content = (
        "<!-- iai-mcp:source_watermark=2026-09-06T15:30:00.000000+00:00 -->\n"
        "<!-- iai-mcp:wake_depth=minimal -->\n\n"
        "# content\nsome cached content"
    )
    (home / CACHE_REL).write_text(cache_content)
    (home / ".iai-mcp" / "hippo" / ".max-created-at").write_text(
        "2026-09-06T15:45:00.000000+00:00"
    )
    (home / WAKE_DEPTH_SIDECAR_REL).write_text("deep")
    for _abs_candidate in ("/opt/homebrew/bin/iai-mcp", "/usr/local/bin/iai-mcp"):
        assert not os.access(_abs_candidate, os.X_OK), (
            f"test assumes {_abs_candidate} is not an executable iai-mcp on "
            "this host; the CLI-unresolvable path is not hermetically "
            "exercised here"
        )

    proc = _run_hook(
        home,
        extra_env={"PATH": "/usr/bin:/bin", "IAI_MCP_SESSION_RECALL_CLI": ""},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{cache_content}\n\n[iai-mcp memory: STALE]", (
        f"hook did not fall back to cache+STALE when the CLI binary was "
        f"unresolvable after a wake_depth fall-through. stdout={proc.stdout!r}"
    )
    assert proc.stdout != "", "session-start must never emit empty when a cached payload exists"

    log_text = _today_log_path(home).read_text(encoding="utf-8")
    assert "skipped: iai-mcp CLI not found, served-stale-cache" in log_text, (
        f"expected CLI-not-found-served-stale marker in log; got:\n{log_text}"
    )


def test_hook_wake_depth_unknown_sidecar_fails_open(tmp_path):
    assert HOOK_PATH.exists(), f"hook script missing: {HOOK_PATH}"
    home = tmp_path / "home"
    home.mkdir()
    (home / ".iai-mcp" / "hippo").mkdir(parents=True)

    cache_content = (
        "<!-- iai-mcp:source_watermark=2026-09-06T15:30:00.000000+00:00 -->\n"
        "<!-- iai-mcp:wake_depth=minimal -->\n\n"
        "# content\nsome cached content"
    )
    (home / CACHE_REL).write_text(cache_content)
    (home / ".iai-mcp" / "hippo" / ".max-created-at").write_text(
        "2026-09-06T15:45:00.000000+00:00"
    )

    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    _make_stub_cli(stub_dir, "#!/usr/bin/env bash\necho CLI_SHOULD_NOT_BE_CALLED\nexit 0\n")
    (home / ".iai-mcp" / ".cli-path").write_text(str(stub_dir / "iai-mcp"))

    proc = _run_hook(home)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == cache_content, (
        f"an unknown wake_depth sidecar must fail open and serve the cache "
        f"verbatim, no fall-through. stdout={proc.stdout!r}"
    )
    assert "CLI_SHOULD_NOT_BE_CALLED" not in proc.stdout, (
        "hook called the CLI instead of failing open on an unknown sidecar"
    )

    log_text = _today_log_path(home).read_text(encoding="utf-8")
    assert "wake_depth_stale=false" in log_text, (
        f"expected 'wake_depth_stale=false' for an unknown sidecar; got:\n{log_text}"
    )


def test_marker_vocabulary_matches_session_reserve_source():
    from iai_mcp.cli._capture import _AVAILABILITY_MARKER_HEALTHY
    from iai_mcp.session import SESSION_START_MARKER_HEALTHY, SESSION_START_MARKER_STALE

    assert SESSION_START_MARKER_HEALTHY == _AVAILABILITY_MARKER_HEALTHY, (
        "session.py's HEALTHY marker literal drifted from cli/_capture.py's"
    )

    hook_body = HOOK_PATH.read_text(encoding="utf-8")
    m = re.search(r'stale_marker="([^"]+)"', hook_body)
    assert m is not None, "hook script's stale_marker literal not found"
    assert m.group(1) == SESSION_START_MARKER_STALE, (
        "session.py's STALE marker literal drifted from the recall hook's"
    )

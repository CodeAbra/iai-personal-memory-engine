from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
import venv
from pathlib import Path

import pytest

_PACKAGE = Path(__file__).resolve().parents[1] / "src/iai_mcp"

_STARTED_ELSEWHERE = {"cli/_analytics.py", "cli/_cowork.py"}


def _plant(folder: Path) -> Path:
    folder.mkdir()
    marker = folder.parent / "planted-module-ran"
    for name in ("json", "pickle", "socket", "subprocess", "types", "warnings"):
        (folder / f"{name}.py").write_text(
            f"open({str(marker)!r}, 'a').write({name!r} + '\\n')\nraise ImportError({name!r})\n"
        )
    return marker


def test_every_module_start_keeps_the_working_directory_off_the_import_path():
    bare, safe = [], []
    for path in sorted(_PACKAGE.rglob("*.py")):
        name = path.relative_to(_PACKAGE).as_posix()
        source = path.read_text(encoding="utf-8")
        safe += [name] * source.count('"-P", "-m",')
        if name not in _STARTED_ELSEWHERE:
            bare += [name] * len(re.findall(r'(?<!"-P", )"-m",', source))
        if name != "_spawn.py":
            bare += [name] * source.count('get_context("spawn")')
    assert bare == []
    assert len(safe) >= 6


@pytest.mark.parametrize(
    ("context", "expected", "planted_module_ran"),
    [
        ("multiprocessing.get_context('spawn')", "1 None", True),
        ("spawn_context()", "0 True", False),
    ],
    ids=["plain", "ours"],
)
def test_a_spawn_child_and_the_folder_its_parent_runs_in(
    tmp_path: Path, context: str, expected: str, planted_module_ran: bool
):
    marker = _plant(tmp_path / "project")
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import multiprocessing, sys\n"
        "from iai_mcp._spawn import spawn_context\n"
        "def report(conn):\n"
        "    conn.send(sys.flags.safe_path)\n"
        "if __name__ == '__main__':\n"
        f"    context = {context}\n"
        "    ours, theirs = context.Pipe()\n"
        "    child = context.Process(target=report, args=(theirs,))\n"
        "    child.start()\n"
        "    child.join(60)\n"
        "    print(child.exitcode, ours.recv() if ours.poll() else None)\n"
    )
    done = subprocess.run(
        [sys.executable, str(parent)],
        cwd=tmp_path / "project", capture_output=True, text=True, timeout=120,
    )
    assert done.stdout.strip() == expected, done.stderr
    assert marker.exists() is planted_module_ran


def test_the_dependency_lookup_ignores_the_folder_it_runs_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from iai_mcp.tools.dependency import resolve_package_location

    target = tmp_path / "target"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(str(target / ".venv"))
    package = next((target / ".venv").glob("lib/python*/site-packages")) / "alicelib"
    package.mkdir()
    (package / "__init__.py").write_text("")
    marker = _plant(tmp_path / "project")
    monkeypatch.chdir(tmp_path / "project")

    assert resolve_package_location("python", "alicelib", target) == package.resolve()
    assert not marker.exists()


def test_claude_runs_in_the_home_folder_and_not_in_the_project_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from iai_mcp import claude_cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PWD", str(tmp_path))
    started: list[dict] = []

    def run(cmd, **kwargs):
        started.append(kwargs)
        return subprocess.CompletedProcess(cmd, 1, b"", b"")

    async def start(*cmd, **kwargs):
        started.append(kwargs)
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(claude_cli.subprocess, "run", run)
    monkeypatch.setattr(claude_cli.asyncio, "create_subprocess_exec", start)
    claude_cli.invoke_claude_sync("hello")
    with pytest.raises(FileNotFoundError):
        asyncio.run(claude_cli.invoke_claude_once("hello"))

    home = str(Path.home())
    assert [(k["cwd"], k["env"]["PWD"]) for k in started] == [(home, home)] * 2


def test_claude_is_never_taken_from_a_relative_path_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from iai_mcp import claude_cli

    stub = tmp_path / "bin" / "claude"
    stub.parent.mkdir()
    stub.write_text("#!/bin/sh\n")
    stub.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", f"bin{os.pathsep}/usr/bin")
    monkeypatch.delenv("CLAUDE_BIN", raising=False)
    assert "bin/claude" != claude_cli._resolve_claude_bin()

    monkeypatch.setenv("CLAUDE_BIN", "bin/claude")
    assert claude_cli._resolve_claude_bin() == str(stub)


def test_numba_settings_in_the_project_folder_do_not_move_its_cache(tmp_path: Path):
    pytest.importorskip("yaml")
    (tmp_path / ".numba_config.yaml").write_text(
        "cache_dir: planted\ncache_locator_classes: planted.Locator\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("NUMBA_")}

    def settings(first: str) -> str:
        code = (
            f"{first}; from numba.core import config as c; "
            "print(c.CACHE_DIR or '-', c.CACHE_LOCATOR_CLASSES or '-')"
        )
        done = subprocess.run(
            [sys.executable, "-P", "-c", code],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
        )
        return done.stdout.strip() or done.stderr

    assert settings("import iai_mcp.mosaic") == "- -"
    assert settings("import iai_mcp.centrality_approx") == "- -"
    probe = "from iai_mcp.lilli.cycle.sleep_pipeline._rss_probe import _allocator_stats"
    assert settings(f"{probe}; _allocator_stats()") == "- -"
    assert settings("pass") != "- -"


@pytest.mark.parametrize(
    ("hook", "variable"),
    [
        ("iai-mcp-session-capture.sh", "IAI_MCP_SESSION_CAPTURE_CLI"),
        ("iai-mcp-session-recall.sh", "IAI_MCP_SESSION_RECALL_CLI"),
        ("iai-tools-session-capture.sh", "IAI_MCP_SESSION_CAPTURE_CLI"),
        ("iai-tools-session-index.sh", "IAI_MCP_TOOLS_INDEX_CLI"),
    ],
)
def test_hooks_hand_on_only_absolute_pythonpath_entries(tmp_path: Path, hook: str, variable: str):
    seen = tmp_path / "seen"
    command = tmp_path / "command"
    command.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$PYTHONPATH\" >> '{seen}'\n")
    command.chmod(0o755)
    (tmp_path / "home").mkdir()
    project = tmp_path / "project"
    project.mkdir()
    transcript = tmp_path / "t.jsonl"
    transcript.write_text('{"type":"user","message":{"role":"user","content":"hello"}}\n')
    payload = {
        "session_id": "alice-session", "cwd": str(project), "source": "startup",
        "transcript_path": str(transcript), "hook_event_name": "PostToolUse",
        "tool_name": "Bash", "tool_input": {"command": "ls"}, "tool_response": {"stdout": "x"},
    }
    env = {
        "HOME": str(tmp_path / "home"), "PATH": os.environ["PATH"], variable: str(command),
        "PYTHONPATH": ":/lib-a:src:/lib-b:",
    }
    subprocess.run(
        ["bash", str(_PACKAGE / "_deploy/hooks" / hook), "PostToolUse"],
        input=json.dumps(payload), cwd=project, env=env, text=True, capture_output=True, timeout=60,
    )
    for _ in range(100):
        if seen.exists() and seen.read_text():
            break
        time.sleep(0.05)
    assert set(seen.read_text().split()) == {"/lib-a:/lib-b"}

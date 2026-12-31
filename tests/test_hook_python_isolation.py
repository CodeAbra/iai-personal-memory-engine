from __future__ import annotations

import json
import os
import re
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell hooks")

_HOOK_DIR = Path(__file__).resolve().parents[1] / "src/iai_mcp/_deploy/hooks"
_HOOKS = sorted(_HOOK_DIR.glob("*.sh"), key=lambda p: p.name)

_INVOCATION = re.compile(r"(?<![\w./-])python3\b(?P<rest>[^\n]*)")


def _invocations(source: str) -> list[str]:
    found = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or "command -v python3" in stripped:
            continue
        for match in _INVOCATION.finditer(line):
            found.append(match.group("rest").strip())
    return found


@pytest.mark.parametrize("hook", _HOOKS, ids=lambda p: p.name)
def test_every_python3_invocation_in_the_hook_is_isolated(hook: Path):
    bare = [rest for rest in _invocations(hook.read_text()) if not rest.startswith("-I -X utf8 ")]
    assert bare == []


def test_the_invocation_scan_sees_the_hooks_that_run_python():
    counts = {hook.name: len(_invocations(hook.read_text())) for hook in _HOOKS}
    assert sum(counts.values()) >= 15
    for name in ("iai-mcp-per-turn-recall.sh", "iai-mcp-turn-capture.sh"):
        assert counts[name] >= 2
    assert counts["iai-mcp-session-recall.sh"] >= 1


def test_a_planted_json_module_runs_under_a_plain_interpreter(tmp_path: Path):
    planted, marker = _plant(tmp_path)
    subprocess.run([sys.executable, "-c", "import json"], cwd=planted, check=True)
    assert marker.exists()
    marker.unlink()
    subprocess.run([sys.executable, "-I", "-c", "import json"], cwd=planted, check=True)
    assert not marker.exists()


def _plant(base: Path) -> tuple[Path, Path]:
    planted = base / "project"
    planted.mkdir()
    marker = base / "planted-json-ran"
    (planted / "json.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    return planted, marker


@pytest.fixture(scope="module")
def tool_farm(tmp_path_factory: pytest.TempPathFactory) -> Path:
    farm = tmp_path_factory.mktemp("farm")
    for directory in (Path("/usr/bin"), Path("/bin")):
        for entry in directory.iterdir():
            if entry.name.startswith(("python", "jq")):
                continue
            target = farm / entry.name
            if target.exists():
                continue
            try:
                target.symlink_to(entry)
            except OSError:
                pass
    return farm


class Probe:
    def __init__(self, base: Path, farm: Path) -> None:
        self.base = base
        self.home = base / "home"
        self.store = self.home / ".iai-mcp"
        self.store.mkdir(parents=True)
        self.project, self.marker = _plant(base)
        self.argv_log = base / "python3-first-args"
        shim_dir = base / "shim"
        shim_dir.mkdir()
        shim = shim_dir / "python3"
        shim.write_text(
            "#!/bin/sh\n"
            f"printf '%s %s %s\\n' \"$1\" \"$2\" \"$3\" >> '{self.argv_log}'\n"
            f"exec '{sys.executable}' \"$@\"\n"
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.path = f"{shim_dir}{os.pathsep}{farm}"
        self.stub_cli = base / "stub-cli"
        self.stub_cli.write_text("#!/bin/sh\nexit 1\n")
        self.stub_cli.chmod(0o755)

    def env(self, **extra: str) -> dict[str, str]:
        env = {
            "PATH": self.path,
            "HOME": str(self.home),
            "IAI_MCP_STORE": str(self.store),
            "IAI_MCP_SESSION_RECALL_CLI": str(self.stub_cli),
            "IAI_MCP_SESSION_CAPTURE_CLI": str(self.stub_cli),
            "TMPDIR": str(self.base),
            "LANG": "C",
        }
        env.update(extra)
        return env

    def run(self, hook: str, payload: dict, **extra_env: str) -> subprocess.CompletedProcess:
        path = _HOOK_DIR / hook
        shell = "bash" if "bash" in path.read_text().split("\n", 1)[0] else "sh"
        return subprocess.run(
            [shell, str(path)],
            input=json.dumps(payload).encode(),
            capture_output=True,
            cwd=self.project,
            env=self.env(**extra_env),
            timeout=60,
        )

    def first_args(self) -> list[str]:
        if not self.argv_log.exists():
            return []
        return self.argv_log.read_text().splitlines()

    def assert_isolated(self, proc: subprocess.CompletedProcess) -> None:
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")
        assert not self.marker.exists(), "the hook imported a module from its cwd"
        args = self.first_args()
        assert args, "the hook never started python3"
        assert set(args) == {"-I -X utf8"}


@pytest.fixture
def probe(tmp_path: Path, tool_farm: Path) -> Probe:
    return Probe(tmp_path, tool_farm)


def test_session_recall_runs_isolated_on_compact(probe: Probe):
    sid = "isolation-compact"
    proc = probe.run("iai-mcp-session-recall.sh", {"session_id": sid, "source": "compact"})
    probe.assert_isolated(proc)
    assert len(probe.first_args()) >= 2


def test_per_turn_recall_runs_isolated(probe: Probe):
    socket_dir = Path(tempfile.mkdtemp(prefix="iso"))
    sock_path = socket_dir / "d.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(sock_path))
        proc = probe.run(
            "iai-mcp-per-turn-recall.sh",
            {"session_id": "isolation-turn", "prompt": "what did we decide about billing"},
            IAI_DAEMON_SOCKET_PATH=str(sock_path),
        )
    finally:
        server.close()
        sock_path.unlink(missing_ok=True)
        socket_dir.rmdir()
    probe.assert_isolated(proc)
    assert len(probe.first_args()) == 2


def test_antigravity_capture_runs_isolated(probe: Probe):
    proc = probe.run(
        "iai-mcp-antigravity-capture.sh",
        {"conversationId": "isolation-ag", "transcriptPath": "/nonexistent/transcript.jsonl"},
    )
    probe.assert_isolated(proc)


def test_antigravity_recall_runs_isolated(probe: Probe):
    proc = probe.run(
        "iai-mcp-antigravity-recall.sh",
        {"conversationId": "isolation-agr", "userMessage": "hello"},
    )
    probe.assert_isolated(proc)


def test_cursor_session_recall_runs_isolated(probe: Probe):
    (probe.store / ".session-start-payload.cached.md").write_text(
        "<!-- iai-mcp:source_watermark=2026-10-10T10:00:00+00:00 -->\n"
        "<!-- iai-mcp:wake_depth=standard -->\n## Identity\nidentity content\n"
    )
    proc = probe.run(
        "iai-mcp-cursor-session-recall.sh",
        {"session_id": "isolation-cursor", "source": "startup"},
    )
    probe.assert_isolated(proc)
    assert "additional_context" in proc.stdout.decode()


def test_hermes_recall_runs_isolated(probe: Probe):
    proc = probe.run(
        "iai-mcp-hermes-recall.sh",
        {"session_id": "isolation-hermes", "is_first_turn": True, "user_message": "hello"},
    )
    probe.assert_isolated(proc)


def test_hermes_capture_runs_isolated(probe: Probe):
    proc = probe.run("iai-mcp-hermes-capture.sh", {"session_id": "isolation-hermes-cap"})
    probe.assert_isolated(proc)


def test_session_capture_runs_isolated(probe: Probe):
    proc = probe.run(
        "iai-mcp-session-capture.sh",
        {
            "session_id": "isolation-stop",
            "transcript_path": str(probe.base / "missing.jsonl"),
            "cwd": str(probe.project),
        },
    )
    probe.assert_isolated(proc)


def test_turn_capture_runs_isolated(probe: Probe):
    proc = probe.run(
        "iai-mcp-turn-capture.sh",
        {
            "session_id": "isolation-turn-capture",
            "transcript_path": str(probe.base / "missing.jsonl"),
            "prompt": "hello",
        },
    )
    probe.assert_isolated(proc)


def test_tools_session_index_runs_isolated(probe: Probe):
    proc = probe.run("iai-tools-session-index.sh", {"cwd": str(probe.home)})
    probe.assert_isolated(proc)

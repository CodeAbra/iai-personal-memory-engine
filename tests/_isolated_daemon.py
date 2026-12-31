from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

_SUN_PATH_MAX_BYTES = 104


class ProdPathGuardError(RuntimeError):
    pass


def _real_home() -> Path:
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except (KeyError, ImportError, AttributeError):
        return Path.home()


def _assert_not_prod_path(path: Path) -> None:
    resolved = path.resolve()
    real_prod_hippo = (_real_home() / ".iai-mcp" / "hippo").resolve()
    real_prod_sock = (_real_home() / ".iai-mcp" / ".daemon.sock").resolve()
    if resolved == real_prod_hippo or real_prod_hippo in resolved.parents:
        raise ProdPathGuardError(
            f"refusing to operate on the live prod store: {resolved}"
        )
    if resolved == real_prod_sock:
        raise ProdPathGuardError(
            f"refusing to operate on the live prod socket: {resolved}"
        )


@dataclass
class DaemonHandle:
    socket_path: Path
    proc: subprocess.Popen
    _socket_dir: Path
    _terminated: bool = field(default=False, init=False)

    def terminate(self, timeout: float = 10.0) -> None:
        if self._terminated:
            return
        self._terminated = True
        if self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGTERM)
                self.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    pass
        shutil.rmtree(self._socket_dir, ignore_errors=True)


def spawn_isolated_daemon(
    base: Path,
    driver: str,
    *,
    scratch_home: "Path | None" = None,
    extra_env: "dict[str, str] | None" = None,
) -> DaemonHandle:
    _assert_not_prod_path(base)
    if scratch_home is None:
        scratch_home = base.parent / "scratch-home"
    scratch_home.mkdir(parents=True, exist_ok=True)
    (scratch_home / ".iai-mcp").mkdir(parents=True, exist_ok=True)

    socket_dir = Path(tempfile.mkdtemp(prefix="iai-sock-"))
    socket_path = socket_dir / ".daemon.sock"
    assert len(str(socket_path).encode("utf-8")) < _SUN_PATH_MAX_BYTES, (
        f"socket path too long for sun_path ({socket_path}) -- "
        f"use a short, independently allocated temp dir"
    )

    env = os.environ.copy()
    _real_hf_home = os.environ.get("HF_HOME") or str(_real_home() / ".cache" / "huggingface")
    env.setdefault("HF_HOME", _real_hf_home)
    env.setdefault("IAI_MCP_EMBED_OFFLINE", "1")
    env["HOME"] = str(scratch_home)
    env["IAI_MCP_STORE"] = str(base)
    env["IAI_DAEMON_SOCKET_PATH"] = str(socket_path)
    env["LILLI_STORAGE_DRIVER"] = driver
    env["IAI_MCP_RECONSOLIDATION_TIER1"] = "0"
    if extra_env:
        env.update(extra_env)

    proc = subprocess.Popen(
        [sys.executable, "-X", "faulthandler", "-m", "iai_mcp.daemon"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return DaemonHandle(socket_path=socket_path, proc=proc, _socket_dir=socket_dir)


def await_socket(socket_path: Path, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if socket_path.exists():
            return
        time.sleep(0.1)
    raise TimeoutError(f"socket did not appear at {socket_path} within {timeout}s")


def raw_recall(socket_path: Path, cue: str, timeout_s: float = 30.0) -> dict:
    async def _runner() -> dict:
        reader, writer = await asyncio.wait_for(
            asyncio.open_unix_connection(str(socket_path)), timeout=timeout_s,
        )
        try:
            req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "memory_recall",
                "params": {"cue": cue, "session_id": "isolated-daemon-test"},
            }
            writer.write((json.dumps(req) + "\n").encode("utf-8"))
            await writer.drain()
            line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
            if not line:
                raise ConnectionError("daemon closed the connection with no response")
            return json.loads(line.decode("utf-8"))
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except OSError:
                pass

    return asyncio.run(_runner())

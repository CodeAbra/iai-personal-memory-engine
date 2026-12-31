from __future__ import annotations

import asyncio
import inspect
import os
import platform
import secrets
import socket
import subprocess
from pathlib import Path
from typing import Any

IS_WINDOWS: bool = platform.system() == "Windows"

_BASE_DIR: Path = Path.home() / ".iai-mcp"
SOCKET_PATH: Path = _BASE_DIR / ".daemon.sock"
PORT_FILE: Path = _BASE_DIR / ".daemon.port"
TOKEN_FILE: Path = _BASE_DIR / ".daemon.token"

_TOKEN_BYTES = 32


def _port_file_path() -> Path:
    env = os.environ.get("IAI_DAEMON_SOCKET_PATH")
    if env:
        return Path(f"{env}.port")
    return PORT_FILE


def _read_port() -> int | None:
    try:
        return int(_port_file_path().read_text(encoding="utf-8").strip())
    except (FileNotFoundError, ValueError, OSError):
        return None


def _write_port(port: int) -> None:
    path = _port_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(port), encoding="utf-8")


def _remove_port_file() -> None:
    try:
        _port_file_path().unlink()
    except (FileNotFoundError, OSError):
        pass


def restrict_file_to_current_user(path: Path) -> None:
    import logging

    if os.name != "nt":
        return

    username = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    if not username:
        logging.getLogger(__name__).warning(
            "ipc token ACL not tightened: USERNAME unset; relying on the "
            "profile directory's inherited ACL"
        )
        return
    try:
        proc = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{username}:F"],
            check=False,
            capture_output=True,
        )
        rc = proc.returncode
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "ipc token ACL not tightened (icacls unavailable: %s); relying "
            "on the profile directory's inherited ACL", exc,
        )
        return
    if rc != 0:
        logging.getLogger(__name__).warning(
            "ipc token ACL not tightened (icacls rc=%d); relying on the "
            "profile directory's inherited ACL",
            rc,
        )


def _token_file_path() -> Path:
    env = os.environ.get("IAI_DAEMON_SOCKET_PATH")
    if env:
        return Path(f"{env}.token")
    return TOKEN_FILE


def _generate_token() -> str:
    token = secrets.token_hex(_TOKEN_BYTES)
    path = _token_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    restrict_file_to_current_user(path)
    path.write_text(token, encoding="utf-8")
    return token


def _read_token() -> str | None:
    try:
        return _token_file_path().read_text(encoding="utf-8").strip()
    except (FileNotFoundError, OSError):
        return None


def _remove_token_file() -> None:
    try:
        _token_file_path().unlink()
    except (FileNotFoundError, OSError):
        pass


def _make_authenticated_handler(handler: Any, token: str) -> Any:
    async def _auth_handler(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=5.0)
        except (asyncio.TimeoutError, OSError):
            writer.close()
            return
        received = line.decode("utf-8", errors="replace").strip()
        if not secrets.compare_digest(received, token):
            writer.close()
            return
        await handler(reader, writer)

    return _auth_handler


async def _send_token_async(writer: asyncio.StreamWriter) -> None:
    token = _read_token()
    if token is None:
        raise FileNotFoundError(
            f"Daemon auth token not found: {_token_file_path()} missing."
        )
    writer.write((token + "\n").encode("utf-8"))
    await writer.drain()


def _send_token_sync(sock: socket.socket) -> None:
    token = _read_token()
    if token is None:
        raise FileNotFoundError(
            f"Daemon auth token not found: {_token_file_path()} missing."
        )
    sock.sendall((token + "\n").encode("utf-8"))


def ipc_address() -> str | tuple[str, int]:
    if not IS_WINDOWS:
        env = os.environ.get("IAI_DAEMON_SOCKET_PATH")
        return env if env else str(SOCKET_PATH)
    port = _read_port()
    if port is None:
        raise FileNotFoundError(
            "Daemon not running: ~/.iai-mcp/.daemon.port not found."
        )
    return ("127.0.0.1", port)


async def open_ipc_connection(
    addr: str | tuple[str, int] | None = None,
    *,
    timeout: float | None = None,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    coro: Any
    if IS_WINDOWS:
        port = _read_port()
        if port is None:
            raise FileNotFoundError(
                f"Daemon not running: {_port_file_path()} not found."
            )
        coro = asyncio.open_connection("127.0.0.1", port)
    else:
        if addr is None:
            env = os.environ.get("IAI_DAEMON_SOCKET_PATH")
            addr = env if env else str(SOCKET_PATH)
        coro = asyncio.open_unix_connection(str(addr))

    if timeout is not None:
        reader, writer = await asyncio.wait_for(coro, timeout=timeout)
    else:
        reader, writer = await coro

    if IS_WINDOWS:
        await _send_token_async(writer)

    return reader, writer


async def start_ipc_server(
    handler: Any,
    addr: str | Path | None = None,
    *,
    limit: int | None = None,
) -> tuple[asyncio.AbstractServer, str | tuple[str, int], bool]:
    if IS_WINDOWS:
        token = _generate_token()
        authenticated_handler = _make_authenticated_handler(handler, token)
        _kwargs: dict[str, Any] = {"limit": limit} if limit is not None else {}
        server = await asyncio.start_server(
            authenticated_handler, "127.0.0.1", 0, **_kwargs
        )
        port: int = server.sockets[0].getsockname()[1]
        _write_port(port)
        return server, ("127.0.0.1", port), True

    if addr is None:
        env = os.environ.get("IAI_DAEMON_SOCKET_PATH")
        path_str = env if env else str(SOCKET_PATH)
    else:
        path_str = str(addr)

    sig = inspect.signature(asyncio.start_unix_server)
    supports_cleanup = "cleanup_socket" in sig.parameters
    kwargs: dict[str, Any] = {"cleanup_socket": True} if supports_cleanup else {}

    if limit is not None:
        kwargs["limit"] = limit
    server = await asyncio.start_unix_server(handler, path=path_str, **kwargs)
    return server, path_str, not supports_cleanup


def cleanup_ipc_address(addr: str | Path | None = None) -> None:
    if IS_WINDOWS:
        return
    if addr is None:
        env = os.environ.get("IAI_DAEMON_SOCKET_PATH")
        path = Path(env) if env else SOCKET_PATH
    else:
        path = Path(addr)
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        try:
            path.unlink()
        except OSError:
            pass


def shutdown_ipc(addr: str | tuple[str, int] | None = None) -> None:
    if IS_WINDOWS:
        _remove_port_file()
        _remove_token_file()
        return
    if addr is None or isinstance(addr, tuple):
        env = os.environ.get("IAI_DAEMON_SOCKET_PATH")
        path = Path(env) if env else SOCKET_PATH
    else:
        path = Path(addr)
    try:
        path.unlink()
    except (FileNotFoundError, OSError):
        pass


def make_sync_ipc_socket(
    addr: str | Path | None = None,
) -> tuple[socket.socket, str | tuple[str, int]]:
    """On Windows the caller must also call ``send_sync_auth_token(sock)`` after ``connect()`` and before sending any application messages."""
    if IS_WINDOWS:
        port = _read_port()
        if port is None:
            raise FileNotFoundError(
                "Daemon not running: ~/.iai-mcp/.daemon.port not found."
            )
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        return s, ("127.0.0.1", port)

    if addr is not None:
        path = str(addr)
    else:
        env = os.environ.get("IAI_DAEMON_SOCKET_PATH")
        path = env if env else str(SOCKET_PATH)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    return s, path


def send_sync_auth_token(sock: socket.socket) -> None:
    if IS_WINDOWS:
        _send_token_sync(sock)

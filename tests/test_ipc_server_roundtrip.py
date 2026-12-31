from __future__ import annotations

import asyncio

import pytest

from iai_mcp import _ipc


def test_ipc_server_roundtrip_echoes_request(monkeypatch, short_socket):
    sock_path = str(short_socket)
    monkeypatch.setenv("IAI_DAEMON_SOCKET_PATH", sock_path)

    async def _echo_handler(reader, writer):
        line = await reader.readline()
        writer.write(line)
        await writer.drain()
        writer.close()

    async def scenario() -> bytes:
        server, actual_addr, _needs_cleanup = await _ipc.start_ipc_server(
            _echo_handler, sock_path
        )
        try:
            reader, writer = await _ipc.open_ipc_connection(sock_path, timeout=5)
            writer.write(b"ping\n")
            await writer.drain()
            reply = await asyncio.wait_for(reader.readline(), timeout=5)
            writer.close()
            return reply
        finally:
            server.close()
            await server.wait_closed()
            _ipc.shutdown_ipc(actual_addr)

    reply = asyncio.run(scenario())
    assert reply == b"ping\n"


def test_wrong_token_rejected_without_reaching_handler(monkeypatch, short_socket):
    if not _ipc.IS_WINDOWS:
        pytest.skip("token auth gate is Windows-only")

    sock_path = str(short_socket)
    monkeypatch.setenv("IAI_DAEMON_SOCKET_PATH", sock_path)

    served: list[str] = []

    async def _echo_handler(reader, writer):
        line = await reader.readline()
        served.append(line.decode().strip())
        writer.write(line)
        await writer.drain()
        writer.close()

    async def scenario() -> bytes:
        server, actual_addr, _needs_cleanup = await _ipc.start_ipc_server(
            _echo_handler, sock_path
        )
        try:
            host, port = actual_addr
            reader, writer = await asyncio.open_connection(host, port)
            wrong_token = "0" * 64
            writer.write((wrong_token + "\n").encode())
            writer.write(b"stealth\n")
            await writer.drain()
            data = await asyncio.wait_for(reader.read(), timeout=5)
            writer.close()
            return data
        finally:
            server.close()
            await server.wait_closed()
            _ipc.shutdown_ipc(actual_addr)

    rejected = asyncio.run(scenario())
    assert rejected == b""
    assert served == [], "handler must never run on a wrong-token connection"

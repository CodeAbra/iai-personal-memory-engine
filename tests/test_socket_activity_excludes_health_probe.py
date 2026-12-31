from __future__ import annotations

import asyncio
import json

import pytest


class _FakeReader:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = list(lines)

    def at_eof(self) -> bool:
        return not self._lines

    async def readline(self) -> bytes:
        if not self._lines:
            return b""
        return self._lines.pop(0)


class _FakeWriter:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.chunks.append(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def wait_closed(self) -> None:
        return None


def _make_server():
    from iai_mcp.socket_server import SocketServer

    state = {"fsm_state": "WAKE"}
    return SocketServer(store=None, idle_secs=99999, state=state)


def _run_one_line(srv, line: bytes) -> None:
    reader = _FakeReader([line])
    writer = _FakeWriter()
    asyncio.run(srv.handle(reader, writer))  # type: ignore[arg-type]


def test_status_probe_does_not_refresh_last_activity() -> None:
    srv = _make_server()
    srv.last_activity_ts = 1.0
    before = srv.last_activity_ts

    _run_one_line(srv, (json.dumps({"type": "status"}) + "\n").encode("utf-8"))

    assert srv.last_activity_ts == before, (
        "a {'type': 'status'} health probe refreshed last_activity_ts; the "
        "daemon's own liveness watchdog would therefore be counted as user "
        "activity and would starve the sleep pipeline's interrupt-check"
    )


def test_real_jsonrpc_request_still_refreshes_last_activity() -> None:
    srv = _make_server()
    srv.last_activity_ts = 1.0
    before = srv.last_activity_ts

    _run_one_line(
        srv,
        (
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "memory_recall",
                    "params": {"cue": "x"},
                }
            )
            + "\n"
        ).encode("utf-8"),
    )

    assert srv.last_activity_ts > before, (
        "a real JSON-RPC client request did not refresh last_activity_ts; an "
        "actively-working user could be interrupted by a sleep cycle"
    )


def test_interrupt_window_elapses_despite_periodic_status_probes() -> None:
    import time

    from iai_mcp.daemon import INTERRUPT_RECENT_ACTIVITY_WINDOW_SEC

    srv = _make_server()
    srv.last_activity_ts = time.monotonic() - (
        INTERRUPT_RECENT_ACTIVITY_WINDOW_SEC + 5.0
    )
    _run_one_line(srv, (json.dumps({"type": "status"}) + "\n").encode("utf-8"))

    def _interrupt_check() -> bool:
        if srv.active_connections > 0:
            return True
        elapsed = time.monotonic() - srv.last_activity_ts
        return elapsed < INTERRUPT_RECENT_ACTIVITY_WINDOW_SEC

    assert _interrupt_check() is False, (
        "interrupt-check reports recent activity after only a health probe; the "
        "sleep pipeline would defer forever on an idle daemon"
    )


def test_real_watchdog_probe_over_live_socket_does_not_block_interrupt_window() -> None:
    import shutil
    import tempfile
    import time
    from pathlib import Path

    from iai_mcp.daemon._watchdog import _probe_status_roundtrip
    from iai_mcp.socket_server import SocketServer

    sock_dir = Path(tempfile.mkdtemp(prefix="iai-wdprobe-"))
    sock_path = sock_dir / "d.sock"
    assert len(str(sock_path).encode("utf-8")) < 104, "socket path too long"

    window_sec = 0.4
    probe_period = 0.15
    total_probes = 8

    async def _drive() -> bool:
        srv = SocketServer(store=None, idle_secs=99999, state={"fsm_state": "WAKE"})
        server_task = asyncio.create_task(srv.serve(socket_path=sock_path))
        try:
            for _ in range(500):
                if sock_path.exists():
                    break
                await asyncio.sleep(0.01)
            assert sock_path.exists(), "socket never bound"

            srv.last_activity_ts = time.monotonic() - (window_sec + 1.0)

            def _interrupt_check() -> bool:
                if srv.active_connections > 0:
                    return True
                elapsed = time.monotonic() - srv.last_activity_ts
                return elapsed < window_sec

            cleared_while_probing = False
            for _ in range(total_probes):
                probe_ok = await _probe_status_roundtrip(
                    str(sock_path), read_timeout=5.0
                )
                assert probe_ok, "watchdog status probe did not get a response"
                await asyncio.sleep(probe_period)
                if not _interrupt_check():
                    cleared_while_probing = True

            return not cleared_while_probing
        finally:
            srv.shutdown_event.set()
            try:
                await asyncio.wait_for(server_task, timeout=5)
            except Exception:
                pass

    try:
        starved = asyncio.run(_drive())
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    assert starved is False, (
        "the interrupt-check NEVER cleared across continuous REAL watchdog "
        "status probes over the live socket; the sleep pipeline would be "
        "perpetually starved by the daemon's own liveness probe"
    )


def test_sleep_pipeline_completes_all_steps_under_continuous_watchdog_probes(
    tmp_path, monkeypatch,
) -> None:
    import shutil
    import tempfile
    import time
    from pathlib import Path

    from iai_mcp.daemon._watchdog import _probe_status_roundtrip
    from iai_mcp.lifecycle_event_log import LifecycleEventLog
    from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline, SleepStep
    from iai_mcp.socket_server import SocketServer

    sock_dir = Path(tempfile.mkdtemp(prefix="iai-wdpipe-"))
    sock_path = sock_dir / "d.sock"
    assert len(str(sock_path).encode("utf-8")) < 104, "socket path too long"

    state_path = tmp_path / "lifecycle_state.json"
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    pipeline = SleepPipeline(
        store=None,
        lifecycle_state_path=state_path,
        event_log=LifecycleEventLog(log_dir=log_dir),
        quarantine_ttl_hours=24.0,
    )

    completed: list[SleepStep] = []

    def _make_noop(step: SleepStep):
        def _noop(interrupt_check):
            if pipeline._check_interrupt(step, 0, interrupt_check):
                return False, {}
            completed.append(step)
            return True, {}

        return _noop

    for attr, step in (
        ("_step_schema_mine", SleepStep.SCHEMA_MINE),
        ("_step_knob_tune", SleepStep.KNOB_TUNE),
        ("_step_optimize_hippo", SleepStep.OPTIMIZE_HIPPO),
        ("_step_hippo_cleanup", SleepStep.HIPPO_CLEANUP),
        ("_step_dream_decay", SleepStep.DREAM_DECAY),
        ("_step_reserved", SleepStep.RESERVED),
        ("_step_cluster_replay", SleepStep.CLUSTER_REPLAY),
        ("_step_reconsolidation", SleepStep.RECONSOLIDATION),
        ("_step_user_model_update", SleepStep.USER_MODEL_UPDATE),
        ("_step_dmn_reflection", SleepStep.DMN_REFLECTION),
        ("_step_crisis_recluster", SleepStep.CRISIS_RECLUSTER),
        ("_step_cluster_summary", SleepStep.CLUSTER_SUMMARY),
        ("_step_recall_index_rebuild", SleepStep.RECALL_INDEX_REBUILD),
    ):
        monkeypatch.setattr(pipeline, attr, _make_noop(step))

    window_sec = 0.6

    async def _drive() -> None:
        srv = SocketServer(store=None, idle_secs=99999, state={"fsm_state": "WAKE"})
        server_task = asyncio.create_task(srv.serve(socket_path=sock_path))
        for _ in range(500):
            if sock_path.exists():
                break
            await asyncio.sleep(0.01)
        assert sock_path.exists(), "socket never bound"

        srv.last_activity_ts = time.monotonic() - (window_sec + 1.0)

        def _interrupt_check() -> bool:
            if srv.active_connections > 0:
                return True
            elapsed = time.monotonic() - srv.last_activity_ts
            return elapsed < window_sec

        try:
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline:
                probe_ok = await _probe_status_roundtrip(
                    str(sock_path), read_timeout=5.0
                )
                assert probe_ok, "watchdog status probe did not get a response"
                await asyncio.sleep(0.05)

                res = await asyncio.to_thread(pipeline.run, _interrupt_check)
                if not res.get("interrupted"):
                    break
        finally:
            srv.shutdown_event.set()
            try:
                await asyncio.wait_for(server_task, timeout=5)
            except Exception:
                pass

    try:
        asyncio.run(_drive())
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)

    expected_order = [
        SleepStep.SCHEMA_MINE,
        SleepStep.KNOB_TUNE,
        SleepStep.OPTIMIZE_HIPPO,
        SleepStep.HIPPO_CLEANUP,
        SleepStep.DREAM_DECAY,
        SleepStep.RESERVED,
        SleepStep.CLUSTER_REPLAY,
        SleepStep.RECONSOLIDATION,
        SleepStep.USER_MODEL_UPDATE,
        SleepStep.DMN_REFLECTION,
        SleepStep.CRISIS_RECLUSTER,
        SleepStep.CLUSTER_SUMMARY,
        SleepStep.RECALL_INDEX_REBUILD,
    ]
    assert completed == expected_order, (
        "the sleep pipeline did not run to completion under continuous watchdog "
        f"probing; completed steps: {[s.name for s in completed]} (the final "
        "RECALL_INDEX_REBUILD step re-persists the colindex sidecar and must be "
        "reached)"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

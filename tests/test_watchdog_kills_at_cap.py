from __future__ import annotations

import os
import signal
import threading
import time

import pytest

from iai_mcp import daemon
from iai_mcp.daemon import _watchdog as wd

HARD_CAP = 2_684_354_560
FLOOR = 1_610_612_736
DEBOUNCE_N = 3
GRACE = 600.0
MAX_RECOVERIES = 3
WINDOW = 600.0

RSS_LOW = 300 * 1024 * 1024
RSS_OVER_CAP = HARD_CAP + (512 * 1024 * 1024)

NORMAL = 1
WARN = 2


def _evaluate(
    probe_ok=True,
    rss=RSS_LOW,
    pressure=NORMAL,
    uptime=GRACE + 1.0,
    consecutive=0,
    recoveries=None,
    now_wall=1_000_000.0,
):
    return daemon._evaluate_watchdog(
        probe_ok,
        rss,
        pressure,
        uptime,
        consecutive,
        list(recoveries or []),
        now_wall,
        hard_cap=HARD_CAP,
        contributor_floor=FLOOR,
        debounce_n=DEBOUNCE_N,
        cold_start_grace_sec=GRACE,
        max_recoveries=MAX_RECOVERIES,
        recovery_window_sec=WINDOW,
    )


def test_over_cap_kills_on_first_sample_no_debounce():
    assert _evaluate(rss=RSS_OVER_CAP, consecutive=0) == ("kill", "leak")


def test_over_cap_kills_inside_cold_start_grace():
    assert _evaluate(rss=RSS_OVER_CAP, uptime=5.0, consecutive=0) == (
        "kill",
        "leak",
    )


def test_over_cap_kills_even_with_breaker_tripped():
    now = 1_000_000.0
    recent = [now - 10, now - 20, now - 30]
    assert _evaluate(
        rss=RSS_OVER_CAP, consecutive=0, recoveries=recent, now_wall=now
    ) == ("kill", "leak")


def test_over_cap_kills_even_when_probe_ok():
    assert _evaluate(probe_ok=True, rss=RSS_OVER_CAP, consecutive=0) == (
        "kill",
        "leak",
    )


def test_below_cap_pressure_path_still_debounced_and_graced():
    assert _evaluate(rss=FLOOR + 1, pressure=WARN, consecutive=0) == (
        "none",
        "debounce",
    )
    assert _evaluate(
        rss=FLOOR + 1, pressure=WARN, uptime=5.0, consecutive=DEBOUNCE_N
    ) == ("none", "healthy")


@pytest.fixture
def tick_env(tmp_path, monkeypatch):
    log_path = tmp_path / ".daemon-watchdog.log"
    sock_path = str(tmp_path / ".daemon.sock")

    fd = os.open(str(log_path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    monkeypatch.setattr(daemon, "_WATCHDOG_LOG_FD", fd)

    monkeypatch.setattr(daemon, "_daemon_started_monotonic", time.monotonic())

    kill_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        daemon.os, "kill", lambda pid, sig: kill_calls.append((pid, sig))
    )

    class _Ns:
        pass

    ns = _Ns()
    ns.log_path = log_path
    ns.sock_path = sock_path
    ns.kill_calls = kill_calls
    ns.fd = fd
    yield ns
    try:
        os.close(fd)
    except OSError:
        pass


def _probe(result: bool):
    async def _p(_sock, _timeout):
        return result

    return _p


def test_tick_over_cap_kills_on_first_tick_within_grace(tick_env):
    store = object()
    _interval, consec = daemon._watchdog_tick(
        store,
        tick_env.sock_path,
        tick_env.log_path,
        0,
        probe_fn=_probe(True),
        pressure_fn=lambda: NORMAL,
        rss_fn=lambda: daemon.WATCHDOG_RSS_HARD_CAP_BYTES + (512 * 1024 * 1024),
    )
    assert tick_env.kill_calls == [(os.getpid(), signal.SIGKILL)], (
        "an over-hard-cap sample must SIGKILL on the FIRST tick, even within "
        "the cold-start grace and with consecutive_failures == 0"
    )
    crumb = tick_env.log_path.read_text(encoding="utf-8")
    assert daemon.DAEMON_MEMORY_PRESSURE_KILL in crumb
    assert "reason=leak" in crumb


def test_watchdog_thread_kills_while_main_thread_blocked(tmp_path, monkeypatch):
    log_path = tmp_path / ".daemon-watchdog.log"
    sock_path = str(tmp_path / ".daemon.sock")

    fd = os.open(str(log_path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    monkeypatch.setattr(daemon, "_WATCHDOG_LOG_FD", fd)
    monkeypatch.setattr(daemon, "_daemon_started_monotonic", time.monotonic())
    monkeypatch.setattr(wd, "WATCHDOG_LIVENESS_POLL_SEC", 0.05)
    monkeypatch.setattr(wd, "WATCHDOG_WARN_POLL_SEC", 0.05)

    killed = threading.Event()
    kill_calls: list[tuple[int, int]] = []

    def _fake_kill(pid, sig):
        kill_calls.append((pid, sig))
        killed.set()

    monkeypatch.setattr(wd.os, "kill", _fake_kill)
    monkeypatch.setattr(wd, "_probe_status_roundtrip", _probe(True))
    monkeypatch.setattr(wd, "_vm_pressure_level", lambda: NORMAL)
    monkeypatch.setattr(
        wd,
        "_own_rss_bytes",
        lambda: wd.WATCHDOG_RSS_HARD_CAP_BYTES + (512 * 1024 * 1024),
    )
    monkeypatch.setattr(
        wd,
        "_phys_footprint_bytes",
        lambda: wd.WATCHDOG_RSS_HARD_CAP_BYTES + (512 * 1024 * 1024),
    )

    stop = threading.Event()
    wd_thread = threading.Thread(
        target=daemon._liveness_watchdog,
        args=(object(), stop, sock_path),
        name="test-liveness-watchdog",
        daemon=True,
    )
    wd_thread.start()

    fired_in_window = killed.wait(timeout=3.0)

    stop.set()
    try:
        os.close(fd)
    except OSError:
        pass

    assert fired_in_window, (
        "the dedicated watchdog thread did not kill within the window while "
        "the main thread was blocked — the backstop is starvable"
    )
    assert kill_calls and kill_calls[0] == (os.getpid(), signal.SIGKILL)


def _evaluate_legacy(
    probe_ok,
    rss,
    pressure_level,
    uptime_sec,
    consecutive_failures,
    recovery_timestamps,
    now_wall,
    *,
    hard_cap,
    contributor_floor,
    debounce_n,
    cold_start_grace_sec,
    max_recoveries,
    recovery_window_sec,
):
    recent = [t for t in recovery_timestamps if now_wall - t <= recovery_window_sec]
    breaker_tripped = len(recent) >= max_recoveries

    leak = rss is not None and rss > hard_cap
    pressure = pressure_level is not None and pressure_level >= 2
    big = rss is not None and rss > contributor_floor
    in_grace = uptime_sec < cold_start_grace_sec

    mem_trigger = (not in_grace) and (leak or (pressure and big))
    wedge_trigger = not probe_ok

    if not (mem_trigger or wedge_trigger):
        return ("none", "healthy")
    if consecutive_failures < debounce_n:
        return ("none", "debounce")
    if breaker_tripped:
        return ("needs_operator", "circuit_breaker")
    if wedge_trigger:
        return ("kill", "wedge")
    if leak:
        return ("kill", "leak")
    return ("kill", "memory")


def _legacy(rss, uptime, consecutive):
    return _evaluate_legacy(
        True,
        rss,
        NORMAL,
        uptime,
        consecutive,
        [],
        1_000_000.0,
        hard_cap=HARD_CAP,
        contributor_floor=FLOOR,
        debounce_n=DEBOUNCE_N,
        cold_start_grace_sec=GRACE,
        max_recoveries=MAX_RECOVERIES,
        recovery_window_sec=WINDOW,
    )


def test_revert_proof_legacy_path_misses_the_over_cap_window():
    assert _legacy(RSS_OVER_CAP, uptime=5.0, consecutive=0) == ("none", "healthy")
    assert _legacy(RSS_OVER_CAP, uptime=GRACE + 1.0, consecutive=0) == (
        "none",
        "debounce",
    )
    assert _legacy(RSS_OVER_CAP, uptime=GRACE + 1.0, consecutive=DEBOUNCE_N - 1) == (
        "none",
        "debounce",
    )
    assert _evaluate(rss=RSS_OVER_CAP, uptime=5.0, consecutive=0) == ("kill", "leak")
    assert _evaluate(rss=RSS_OVER_CAP, uptime=GRACE + 1.0, consecutive=0) == (
        "kill",
        "leak",
    )

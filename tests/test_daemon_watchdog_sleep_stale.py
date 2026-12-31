from __future__ import annotations

import logging
import os
import signal
import time
from datetime import datetime, timedelta, timezone

import pytest

from iai_mcp import daemon
from iai_mcp.lifecycle_state import LifecycleState

NOW = datetime(2026, 6, 19, 12, 0, 0, tzinfo=timezone.utc)


def _progress(
    started_at: datetime,
    attempt: int = 1,
    last_index: int = 1,
    last_error: str = "deferred:step=OPTIMIZE_HIPPO:chunk_idx=0",
) -> dict:
    return {
        "last_completed_index": last_index,
        "attempt": attempt,
        "last_error": last_error,
        "started_at": started_at.isoformat(),
    }


def _state(
    current_state: str,
    progress: dict | None,
    crisis_mode: bool = False,
) -> dict:
    return {
        "current_state": current_state,
        "since_ts": "2026-06-01T00:00:00+00:00",
        "last_activity_ts": "2026-06-19T11:59:00+00:00",
        "wrapper_event_seq": 0,
        "sleep_cycle_progress": progress,
        "quarantine": None,
        "shadow_run": False,
        "crisis_mode": crisis_mode,
    }


class TestPredicate:
    def test_wake_state_is_never_stale(self):
        state = _state(
            LifecycleState.WAKE.value,
            _progress(NOW - timedelta(days=10)),
        )
        is_stale, _ = daemon._check_sleep_cycle_staleness(state, NOW)
        assert is_stale is False

    def test_sleep_with_no_progress_is_not_stale(self):
        state = _state(LifecycleState.SLEEP.value, None)
        assert daemon._check_sleep_cycle_staleness(state, NOW)[0] is False

    def test_sleep_under_threshold_is_not_stale(self):
        state = _state(
            LifecycleState.SLEEP.value,
            _progress(NOW - timedelta(seconds=7199)),
        )
        assert daemon._check_sleep_cycle_staleness(state, NOW)[0] is False

    def test_sleep_just_over_threshold_is_stale(self):
        state = _state(
            LifecycleState.SLEEP.value,
            _progress(NOW - timedelta(seconds=7201)),
        )
        is_stale, ctx = daemon._check_sleep_cycle_staleness(state, NOW)
        assert is_stale is True
        assert ctx["sleep_stuck_sec"] == 7201
        assert ctx["last_completed_index"] == 1
        assert ctx["attempt"] == 1
        assert ctx["crisis_mode"] is False

    def test_attempt_gt_1_is_not_stale(self):
        state = _state(
            LifecycleState.SLEEP.value,
            _progress(NOW - timedelta(days=10), attempt=2),
        )
        assert daemon._check_sleep_cycle_staleness(state, NOW)[0] is False

    def test_attempt_0_step_body_hang_is_stale(self):
        state = _state(
            LifecycleState.SLEEP.value,
            _progress(NOW - timedelta(days=10), attempt=0),
        )
        is_stale, ctx = daemon._check_sleep_cycle_staleness(state, NOW)
        assert is_stale is True
        assert ctx["attempt"] == 0

    def test_attempt_negative_is_not_stale(self):
        state = _state(
            LifecycleState.SLEEP.value,
            _progress(NOW - timedelta(days=10), attempt=-1),
        )
        assert daemon._check_sleep_cycle_staleness(state, NOW)[0] is False

    def test_live_wedge_shape_matches_stale(self):
        state = _state(
            LifecycleState.SLEEP.value,
            _progress(
                datetime.fromisoformat("2026-06-09T23:42:45.360247+00:00"),
                attempt=1,
                last_index=1,
                last_error="deferred:step=OPTIMIZE_HIPPO:chunk_idx=0",
            ),
            crisis_mode=True,
        )
        is_stale, ctx = daemon._check_sleep_cycle_staleness(state, NOW)
        assert is_stale is True
        assert ctx["crisis_mode"] is True
        assert ctx["last_error"] == "deferred:step=OPTIMIZE_HIPPO:chunk_idx=0"
        assert ctx["sleep_stuck_sec"] > 7200

    def test_malformed_started_at_returns_false(self):
        state = _state(
            LifecycleState.SLEEP.value,
            {"attempt": 1, "started_at": "not-an-iso-string"},
        )
        assert daemon._check_sleep_cycle_staleness(state, NOW)[0] is False

    def test_missing_started_at_returns_false(self):
        state = _state(LifecycleState.SLEEP.value, {"attempt": 1})
        assert daemon._check_sleep_cycle_staleness(state, NOW)[0] is False

    def test_naive_started_at_treated_as_utc(self):
        naive_iso = (NOW - timedelta(days=10)).replace(tzinfo=None).isoformat()
        state = _state(
            LifecycleState.SLEEP.value,
            {"attempt": 1, "started_at": naive_iso},
        )
        assert daemon._check_sleep_cycle_staleness(state, NOW)[0] is True


class TestWatchdogTickEmits:
    @pytest.fixture
    def env(self, tmp_path, monkeypatch):
        log_path = tmp_path / ".daemon-watchdog.log"
        fd = os.open(
            str(log_path),
            os.O_WRONLY | os.O_APPEND | os.O_CREAT,
            0o600,
        )
        monkeypatch.setattr(daemon, "_WATCHDOG_LOG_FD", fd)
        monkeypatch.setattr(
            daemon, "_daemon_started_monotonic", time.monotonic() - 1200.0,
        )
        monkeypatch.setattr(daemon.os, "kill", lambda p, s: None)
        monkeypatch.setattr(daemon, "_last_sleep_stale_started_at", "")

        class _Ns:
            pass

        ns = _Ns()
        ns.tmp_path = tmp_path
        ns.log_path = log_path
        ns.sock_path = str(tmp_path / ".daemon.sock")
        ns.fd = fd
        yield ns
        try:
            os.close(fd)
        except OSError:
            pass

    def test_stale_state_emits_once(self, env, monkeypatch):
        stale_state = _state(
            LifecycleState.SLEEP.value,
            _progress(datetime.now(timezone.utc) - timedelta(days=10)),
            crisis_mode=True,
        )
        monkeypatch.setattr(
            "iai_mcp.lifecycle_state.load_state",
            lambda path=None: stale_state,
        )
        emitted: list = []
        monkeypatch.setattr(
            daemon,
            "write_event",
            lambda store, kind, data, **kw: emitted.append((kind, data, kw)) or "id",
        )

        async def _probe_ok(_sock, _t):
            return True

        for _ in range(5):
            daemon._watchdog_tick(
                object(),
                env.sock_path,
                env.log_path,
                0,
                probe_fn=_probe_ok,
                pressure_fn=lambda: 1,
                rss_fn=lambda: 300 * 1024 * 1024,
            )

        stale_emits = [e for e in emitted if e[0] == "daemon_sleep_cycle_stale"]
        assert len(stale_emits) == 1
        assert stale_emits[0][1]["crisis_mode"] is True
        assert stale_emits[0][2]["severity"] == "critical"

    def test_new_cycle_re_emits(self, env, monkeypatch):
        states = {
            "first": _state(
                LifecycleState.SLEEP.value,
                _progress(datetime.now(timezone.utc) - timedelta(days=10)),
            ),
            "second": _state(
                LifecycleState.SLEEP.value,
                _progress(datetime.now(timezone.utc) - timedelta(days=20)),
            ),
        }
        cycle = {"current": "first"}
        monkeypatch.setattr(
            "iai_mcp.lifecycle_state.load_state",
            lambda path=None: states[cycle["current"]],
        )
        emitted: list = []
        monkeypatch.setattr(
            daemon,
            "write_event",
            lambda store, kind, data, **kw: emitted.append((kind, data, kw)) or "id",
        )

        async def _probe_ok(_sock, _t):
            return True

        daemon._watchdog_tick(
            object(),
            env.sock_path,
            env.log_path,
            0,
            probe_fn=_probe_ok,
            pressure_fn=lambda: 1,
            rss_fn=lambda: 300 * 1024 * 1024,
        )
        cycle["current"] = "second"
        daemon._watchdog_tick(
            object(),
            env.sock_path,
            env.log_path,
            0,
            probe_fn=_probe_ok,
            pressure_fn=lambda: 1,
            rss_fn=lambda: 300 * 1024 * 1024,
        )

        stale_emits = [e for e in emitted if e[0] == "daemon_sleep_cycle_stale"]
        assert len(stale_emits) == 2
        assert (
            stale_emits[0][1]["sleep_cycle_started_at"]
            != stale_emits[1][1]["sleep_cycle_started_at"]
        )

    def test_durable_dedup_suppresses_emit_on_restart(self, env, monkeypatch):
        import iai_mcp.events as _events_mod

        started_at = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        stale_state = _state(
            LifecycleState.SLEEP.value,
            {
                "last_completed_index": 1,
                "attempt": 1,
                "last_error": "deferred:step=OPTIMIZE_HIPPO:chunk_idx=0",
                "started_at": started_at,
            },
        )
        monkeypatch.setattr(
            "iai_mcp.lifecycle_state.load_state",
            lambda path=None: stale_state,
        )
        prior_ledger = [
            {"data": {"sleep_cycle_started_at": started_at}, "kind": "daemon_sleep_cycle_stale"}
        ]
        monkeypatch.setattr(
            _events_mod, "query_events", lambda store, kind=None, limit=500: prior_ledger,
        )
        emitted: list = []
        monkeypatch.setattr(
            daemon,
            "write_event",
            lambda store, kind, data, **kw: emitted.append((kind, data, kw)) or "id",
        )

        async def _probe_ok(_sock, _t):
            return True

        daemon._watchdog_tick(
            object(),
            env.sock_path,
            env.log_path,
            0,
            probe_fn=_probe_ok,
            pressure_fn=lambda: 1,
            rss_fn=lambda: 300 * 1024 * 1024,
        )

        stale_emits = [e for e in emitted if e[0] == "daemon_sleep_cycle_stale"]
        assert stale_emits == [], "durable dedup must suppress re-emit on restart"

    def test_durable_dedup_primes_inprocess_fastpath(self, env, monkeypatch):
        import iai_mcp.events as _events_mod

        started_at = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        stale_state = _state(
            LifecycleState.SLEEP.value,
            {
                "last_completed_index": 1,
                "attempt": 0,
                "last_error": None,
                "started_at": started_at,
            },
        )
        monkeypatch.setattr(
            "iai_mcp.lifecycle_state.load_state",
            lambda path=None: stale_state,
        )
        prior_ledger = [
            {"data": {"sleep_cycle_started_at": started_at}, "kind": "daemon_sleep_cycle_stale"}
        ]
        ledger_reads: list = []

        def _counting_query(store, kind=None, limit=500):
            ledger_reads.append(1)
            return prior_ledger

        monkeypatch.setattr(_events_mod, "query_events", _counting_query)
        monkeypatch.setattr(
            daemon, "write_event", lambda *a, **kw: "id",
        )

        async def _probe_ok(_sock, _t):
            return True

        for _ in range(3):
            daemon._watchdog_tick(
                object(),
                env.sock_path,
                env.log_path,
                0,
                probe_fn=_probe_ok,
                pressure_fn=lambda: 1,
                rss_fn=lambda: 300 * 1024 * 1024,
            )

        assert len(ledger_reads) == 1, (
            f"expected 1 ledger read, got {len(ledger_reads)}"
        )

    def test_emit_failure_does_not_crash_tick(self, env, monkeypatch):
        stale_state = _state(
            LifecycleState.SLEEP.value,
            _progress(datetime.now(timezone.utc) - timedelta(days=10)),
        )
        monkeypatch.setattr(
            "iai_mcp.lifecycle_state.load_state",
            lambda path=None: stale_state,
        )

        def _boom(*a, **kw):
            raise RuntimeError("ledger down")

        monkeypatch.setattr(daemon, "write_event", _boom)

        async def _probe_ok(_sock, _t):
            return True

        daemon._watchdog_tick(
            object(),
            env.sock_path,
            env.log_path,
            0,
            probe_fn=_probe_ok,
            pressure_fn=lambda: 1,
            rss_fn=lambda: 300 * 1024 * 1024,
        )

    def test_corrupted_state_does_not_crash_tick(self, env, monkeypatch):
        def _bad_load(path=None):
            raise RuntimeError("state file decayed")

        monkeypatch.setattr(
            "iai_mcp.lifecycle_state.load_state", _bad_load,
        )

        async def _probe_ok(_sock, _t):
            return True

        daemon._watchdog_tick(
            object(),
            env.sock_path,
            env.log_path,
            0,
            probe_fn=_probe_ok,
            pressure_fn=lambda: 1,
            rss_fn=lambda: 300 * 1024 * 1024,
        )

    def test_kill_path_still_fires_when_socket_down(self, env, monkeypatch):
        stale_state = _state(
            LifecycleState.SLEEP.value,
            _progress(datetime.now(timezone.utc) - timedelta(days=10)),
        )
        monkeypatch.setattr(
            "iai_mcp.lifecycle_state.load_state",
            lambda path=None: stale_state,
        )
        kill_calls: list = []
        monkeypatch.setattr(
            daemon.os,
            "kill",
            lambda p, s: kill_calls.append((p, s)),
        )
        monkeypatch.setattr(
            daemon, "write_event", lambda *a, **kw: "id",
        )

        async def _probe_dead(_sock, _t):
            return False

        consec = 0
        for _ in range(3):
            _interval, consec = daemon._watchdog_tick(
                object(),
                env.sock_path,
                env.log_path,
                consec,
                probe_fn=_probe_dead,
                pressure_fn=lambda: 1,
                rss_fn=lambda: 300 * 1024 * 1024,
            )
        assert kill_calls == [(os.getpid(), signal.SIGKILL)]


def test_first_tick_on_stale_state_emits_without_attr_init(
    tmp_path, monkeypatch, caplog,
):
    log_path = tmp_path / ".daemon-watchdog.log"
    fd = os.open(
        str(log_path),
        os.O_WRONLY | os.O_APPEND | os.O_CREAT,
        0o600,
    )
    monkeypatch.setattr(daemon, "_WATCHDOG_LOG_FD", fd)
    monkeypatch.setattr(
        daemon, "_daemon_started_monotonic", time.monotonic() - 1200.0,
    )
    monkeypatch.setattr(daemon.os, "kill", lambda p, s: None)

    pkg = daemon
    sentinel = object()
    had_attr = hasattr(pkg, "_last_sleep_stale_started_at")
    prev = getattr(pkg, "_last_sleep_stale_started_at", sentinel)
    if had_attr:
        try:
            delattr(pkg, "_last_sleep_stale_started_at")
        except AttributeError:
            pass

    try:
        stale_state = _state(
            LifecycleState.SLEEP.value,
            _progress(datetime.now(timezone.utc) - timedelta(days=10)),
            crisis_mode=True,
        )
        monkeypatch.setattr(
            "iai_mcp.lifecycle_state.load_state",
            lambda path=None: stale_state,
        )
        emitted: list = []
        monkeypatch.setattr(
            daemon,
            "write_event",
            lambda store, kind, data, **kw: emitted.append((kind, data, kw)) or "id",
        )

        async def _probe_ok(_sock, _t):
            return True

        with caplog.at_level(logging.WARNING, logger="iai_mcp.daemon._watchdog"):
            daemon._watchdog_tick(
                object(),
                str(tmp_path / ".daemon.sock"),
                log_path,
                0,
                probe_fn=_probe_ok,
                pressure_fn=lambda: 1,
                rss_fn=lambda: 300 * 1024 * 1024,
            )

        stale_emits = [e for e in emitted if e[0] == "daemon_sleep_cycle_stale"]
        assert len(stale_emits) == 1
        attr_err_warnings = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and "AttributeError" in r.getMessage()
        ]
        assert attr_err_warnings == []
    finally:
        if had_attr and prev is not sentinel:
            setattr(pkg, "_last_sleep_stale_started_at", prev)
        try:
            os.close(fd)
        except OSError:
            pass

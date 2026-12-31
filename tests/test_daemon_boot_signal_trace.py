from __future__ import annotations

import os
import signal


def test_daemon_boot_window_signal_breadcrumb(monkeypatch, tmp_path):
    from iai_mcp.daemon import _install_boot_signal_trace

    watchdog_log = tmp_path / "watchdog.log"
    monkeypatch.setattr(
        "iai_mcp.daemon._watchdog._watchdog_log_path",
        lambda: watchdog_log,
    )

    registered: list[tuple[int, object]] = []

    def signal_recorder(sig, handler):
        registered.append((sig, handler))
        return None

    monkeypatch.setattr("signal.signal", signal_recorder)

    _install_boot_signal_trace()

    expected_sigs = {signal.SIGTERM, signal.SIGINT}
    if hasattr(signal, "SIGHUP"):
        expected_sigs.add(signal.SIGHUP)
    registered_sigs = {sig for sig, _handler in registered}
    assert registered_sigs == expected_sigs
    handlers = {handler for _sig, handler in registered}
    assert len(handlers) == 1, "all three signals must map to the same handler"
    trace = registered[0][1]

    from iai_mcp.daemon._watchdog import _watchdog_log_path

    assert str(_watchdog_log_path()).startswith(str(tmp_path))

    kill_calls: list[tuple[int, int]] = []
    log_snapshots: list[str] = []
    signal_state_at_kill: list[list[tuple[int, object]]] = []

    def kill_recorder(pid, sig):
        try:
            kill_calls.append((pid, sig))
            try:
                snapshot = watchdog_log.read_text()
            except OSError:
                snapshot = ""
            log_snapshots.append(snapshot)
            signal_state_at_kill.append(list(registered))
        except Exception:  # noqa: BLE001
            pass

    monkeypatch.setattr("os.kill", kill_recorder)

    trace(signal.SIGTERM, None)

    assert len(log_snapshots) == 1
    expected_line = (
        f"daemon_boot_window_signal signal={signal.SIGTERM} pid={os.getpid()}"
    )
    assert expected_line in log_snapshots[0]

    assert kill_calls == [(os.getpid(), signal.SIGTERM)]

    state_at_kill = signal_state_at_kill[0]
    assert len(state_at_kill) == len(expected_sigs) + 1
    assert state_at_kill[-1] == (signal.SIGTERM, signal.SIG_DFL)


def test_daemon_boot_window_signal_breadcrumb_without_sighup(monkeypatch, tmp_path):
    monkeypatch.delattr(signal, "SIGHUP", raising=False)

    from iai_mcp.daemon import _install_boot_signal_trace

    watchdog_log = tmp_path / "watchdog.log"
    monkeypatch.setattr(
        "iai_mcp.daemon._watchdog._watchdog_log_path",
        lambda: watchdog_log,
    )

    registered: list[int] = []

    def signal_recorder(sig, handler):
        registered.append(sig)
        return None

    monkeypatch.setattr("signal.signal", signal_recorder)

    _install_boot_signal_trace()

    assert set(registered) == {signal.SIGTERM, signal.SIGINT}

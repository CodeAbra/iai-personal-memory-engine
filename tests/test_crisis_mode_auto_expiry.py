from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from iai_mcp import daemon
from iai_mcp.lifecycle_state import (
    LifecycleState,
    default_state,
    load_state,
    save_state,
)


NOW = datetime(2026, 6, 19, 12, 0, 0, tzinfo=timezone.utc)
THRESHOLD_SEC = 259_200


def _state_with_crisis(
    crisis_mode: bool,
    since_ts: str | None,
    current_state: str = LifecycleState.SLEEP.value,
) -> dict:
    rec = default_state()
    rec["current_state"] = current_state
    rec["crisis_mode"] = crisis_mode
    if since_ts is not None:
        rec["crisis_mode_since_ts"] = since_ts
    return rec


class TestPredicate:

    def test_future_since_ts_returns_reanchor_not_forever_stuck(self):
        future_ts = (NOW + timedelta(hours=1)).isoformat()
        state = _state_with_crisis(True, future_ts)
        expired, ctx = daemon._check_crisis_mode_expiry(state, NOW)
        assert expired is False
        assert "backfilled_since_ts" in ctx
        assert ctx["backfilled_since_ts"] == NOW.isoformat()

    def test_future_since_ts_reanchor_then_expires_after_threshold(self):
        future_ts = (NOW + timedelta(hours=1)).isoformat()
        state = _state_with_crisis(True, future_ts)
        expired, ctx = daemon._check_crisis_mode_expiry(state, NOW)
        assert expired is False
        anchored_ts = ctx["backfilled_since_ts"]
        state["crisis_mode_since_ts"] = anchored_ts
        tick_just_before = NOW + timedelta(seconds=THRESHOLD_SEC - 1)
        expired2, _ = daemon._check_crisis_mode_expiry(state, tick_just_before)
        assert expired2 is False
        tick_just_after = NOW + timedelta(seconds=THRESHOLD_SEC + 1)
        expired3, ctx3 = daemon._check_crisis_mode_expiry(state, tick_just_after)
        assert expired3 is True
        assert ctx3["expired_after_sec"] == THRESHOLD_SEC + 1

    def test_legacy_load_no_since_ts_returns_backfill(self):
        state = _state_with_crisis(True, None)
        expired, ctx = daemon._check_crisis_mode_expiry(state, NOW)
        assert expired is False
        assert "backfilled_since_ts" in ctx
        assert ctx["backfilled_since_ts"] == NOW.isoformat()

    def test_expiry_fires_just_over_threshold(self):
        since = (NOW - timedelta(seconds=THRESHOLD_SEC + 1)).isoformat()
        state = _state_with_crisis(True, since)
        expired, ctx = daemon._check_crisis_mode_expiry(state, NOW)
        assert expired is True
        assert ctx["expired_after_sec"] == THRESHOLD_SEC + 1
        assert ctx["since_ts"] == since
        assert ctx["backfilled"] is False

    def test_expiry_does_not_fire_just_under_threshold(self):
        since = (NOW - timedelta(seconds=THRESHOLD_SEC - 1)).isoformat()
        state = _state_with_crisis(True, since)
        expired, ctx = daemon._check_crisis_mode_expiry(state, NOW)
        assert expired is False
        assert ctx == {}


class TestSetSiteStamps:

    def test_s2_set_crisis_mode_true_stamps_since_ts(self, tmp_path):
        from iai_mcp.s2_coordinator import S2Coordinator

        state_path = tmp_path / "lifecycle_state.json"
        legacy_path = tmp_path / "legacy_state.json"
        legacy_path.write_text(json.dumps({"state": "WAKE"}))
        save_state(default_state(), state_path)
        coord = S2Coordinator(
            store=None,
            state_path=state_path,
            legacy_path=legacy_path,
        )

        asyncio.run(coord.set_crisis_mode(True, reason="test_breach"))
        rec = load_state(state_path)
        assert rec["crisis_mode"] is True
        stamped = rec.get("crisis_mode_since_ts")
        assert stamped is not None
        parsed = datetime.fromisoformat(stamped)
        assert parsed.tzinfo is not None

    def test_s2_set_crisis_mode_false_clears_since_ts(self, tmp_path):
        from iai_mcp.s2_coordinator import S2Coordinator

        state_path = tmp_path / "lifecycle_state.json"
        legacy_path = tmp_path / "legacy_state.json"
        legacy_path.write_text(json.dumps({"state": "WAKE"}))
        seed = default_state()
        seed["crisis_mode"] = True
        seed["crisis_mode_since_ts"] = "2026-06-01T00:00:00+00:00"
        save_state(seed, state_path)
        coord = S2Coordinator(
            store=None,
            state_path=state_path,
            legacy_path=legacy_path,
        )

        asyncio.run(coord.set_crisis_mode(False, reason="test_clear"))
        rec_after = load_state(state_path)
        assert rec_after["crisis_mode"] is False
        assert rec_after.get("crisis_mode_since_ts") is None

    def test_last_resort_clear_nulls_since_ts(self, tmp_path):
        from iai_mcp.lifecycle_state import load_state as _ls, save_state as _ss
        from iai_mcp.lifecycle_state import default_state

        state_path = tmp_path / "lifecycle_state.json"
        seed = default_state()
        seed["crisis_mode"] = True
        seed["crisis_mode_since_ts"] = "2026-06-01T00:00:00+00:00"
        _ss(seed, state_path)

        rec = _ls(state_path)
        rec["crisis_mode"] = False
        rec["crisis_mode_since_ts"] = None
        _ss(rec, state_path)

        result = _ls(state_path)
        assert result["crisis_mode"] is False
        assert result.get("crisis_mode_since_ts") is None


class TestRecallGuardActivation:

    def test_recall_guard_reads_lifecycle_state_not_daemon_state(
        self, monkeypatch: pytest.MonkeyPatch,
    ):
        import iai_mcp.core as _core
        from iai_mcp.core import dispatch
        from iai_mcp.store import MemoryStore

        _core._CRISIS_STATE_CACHE.clear()

        monkeypatch.setattr(
            "iai_mcp.lifecycle_state.load_state",
            lambda *_a, **_kw: {
                "crisis_mode": True,
                "current_state": "SLEEP",
            },
        )

        store = MemoryStore()
        resp = dispatch(store, "memory_recall", {"cue": "test"})

        assert resp["_degraded"] is True
        assert resp["_reason"] == "daemon_consolidation_stuck"
        assert resp["hits"] == []

from __future__ import annotations

import numpy as np
import pytest

from iai_mcp.lilli.cycle.sleep_pipeline._memory_relief import _step_memory_relief

_TELEMETRY_KEYS = (
    "rss_before_mb",
    "rss_after_mb",
    "rss_delta_mb",
    "rss_signed_delta_mb",
    "zone_reclaimed_mb",
    "elapsed_ms",
)


def test_relief_after_allocate_and_free_does_not_raise_and_reports_nonnegative_delta() -> None:
    transient = np.ones(25_000_000, dtype=np.float64)
    transient[::4096] = 2.0
    assert float(transient.sum()) > 0.0
    del transient

    result = _step_memory_relief(label="test")

    assert isinstance(result, dict)
    assert result["rss_delta_mb"] >= 0.0
    assert result["zone_reclaimed_mb"] == 0.0


def test_relief_returns_six_key_numeric_telemetry_dict() -> None:
    result = _step_memory_relief()

    assert isinstance(result, dict)
    for key in _TELEMETRY_KEYS:
        assert key in result, f"missing telemetry key: {key}"
        assert isinstance(result[key], (int, float)), (
            f"telemetry key {key} not numeric: {type(result[key])}"
        )
    assert result["rss_delta_mb"] >= 0.0
    assert result["rss_signed_delta_mb"] <= result["rss_before_mb"] - result["rss_after_mb"] + 0.001
    assert result["zone_reclaimed_mb"] == 0.0


def test_relief_runs_clean_on_any_platform() -> None:
    result = _step_memory_relief(label="any_platform")

    assert isinstance(result, dict)
    for key in _TELEMETRY_KEYS:
        assert key in result
    assert result["zone_reclaimed_mb"] == 0.0
    assert result["rss_delta_mb"] >= 0.0


def test_signed_delta_is_negative_when_rss_grows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import iai_mcp.lilli.cycle.sleep_pipeline._memory_relief as _mod

    rss_readings = iter([500_000_000, 600_000_000])
    monkeypatch.setattr(_mod, "_current_rss_bytes", lambda: next(rss_readings))

    result = _step_memory_relief(label="rss_grew")

    assert result["rss_delta_mb"] == 0.0, (
        "rss_delta_mb must clamp to 0 when RSS grew (was "
        f"{result['rss_delta_mb']})"
    )
    assert result["rss_signed_delta_mb"] < 0.0, (
        "rss_signed_delta_mb must be negative when RSS grew "
        f"(got {result['rss_signed_delta_mb']})"
    )
    assert result["rss_signed_delta_mb"] == pytest.approx(-100.0, abs=0.01)

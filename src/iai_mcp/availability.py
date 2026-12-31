from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

OUTCOME_PASSED = "PASSED"
OUTCOME_FAILED = "FAILED"
OUTCOME_EXCLUDED_UNAVAILABLE = "EXCLUDED_UNAVAILABLE"

_UNAVAILABLE_SOURCE_VALUES = {"unavailable"}


def availability_from_source(source: "str | None") -> bool:
    if source is None:
        return True
    return source.strip().lower() not in _UNAVAILABLE_SOURCE_VALUES


def classify_session_outcome(available: bool, passed: "bool | None") -> str:
    if not available:
        return OUTCOME_EXCLUDED_UNAVAILABLE
    if passed is None:
        raise ValueError(
            "classify_session_outcome: available=True requires a bool passed, not None"
        )
    return OUTCOME_PASSED if passed else OUTCOME_FAILED


@dataclass(frozen=True)
class MeasurableSummary:
    measured: int
    passed: int
    failed: int
    excluded_unavailable: int


def summarize_measurable(outcomes: Iterable[str]) -> MeasurableSummary:
    passed = 0
    failed = 0
    excluded = 0
    for outcome in outcomes:
        if outcome == OUTCOME_PASSED:
            passed += 1
        elif outcome == OUTCOME_FAILED:
            failed += 1
        elif outcome == OUTCOME_EXCLUDED_UNAVAILABLE:
            excluded += 1
    return MeasurableSummary(
        measured=passed + failed,
        passed=passed,
        failed=failed,
        excluded_unavailable=excluded,
    )


def format_measurable_summary(summary: MeasurableSummary) -> str:
    return (
        f"{summary.passed}/{summary.measured} measurable passed, "
        f"{summary.excluded_unavailable} excluded: unavailable"
    )

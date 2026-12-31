from __future__ import annotations

import pytest

from tests._baseline_evidence_merge import (
    _IncompleteEvidenceError,
    _merge_and_validate_evidence,
)


def test_merge_and_validate_evidence_completeness_guard():
    existing = {
        "stdlib": {
            "reproduced": True, "shape": "ranking-order-bury", "miss_rate": 0.5,
            "recall_served_rank": 2, "unrelated_kept_key": "x",
        },
    }
    complete_new = {
        "lilli": {
            "reproduced": True, "shape": "ranking-floor-drop", "miss_rate": 0.5,
            "recall_served_rank": 1,
        },
    }
    merged = _merge_and_validate_evidence(existing, complete_new)
    assert merged["stdlib"]["unrelated_kept_key"] == "x"
    assert merged["lilli"]["reproduced"] is True

    incomplete_for_already_complete_driver = {
        "stdlib": {
            "tree_sha": "def456", "tree_clean": True, "driver": "stdlib",
            "reproduced": False, "shape": "no-served-bury",
        },
    }
    with pytest.raises(_IncompleteEvidenceError):
        _merge_and_validate_evidence(existing, incomplete_for_already_complete_driver)

    incomplete_for_fresh_driver = {"gpt-astra": {"tree_sha": "abc123", "driver": "gpt-astra"}}
    with pytest.raises(_IncompleteEvidenceError):
        _merge_and_validate_evidence(existing, incomplete_for_fresh_driver)


def test_merge_and_validate_evidence_custom_required_fields():
    custom_fields = ("driver", "improved")
    complete = {"lilli": {"driver": "lilli", "improved": True}}
    merged = _merge_and_validate_evidence({}, complete, required_fields=custom_fields)
    assert merged["lilli"]["improved"] is True

    incomplete = {"lilli": {"driver": "lilli"}}
    with pytest.raises(_IncompleteEvidenceError):
        _merge_and_validate_evidence({}, incomplete, required_fields=custom_fields)

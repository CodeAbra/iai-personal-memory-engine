from __future__ import annotations

import json

import pytest

from tests.test_baseline_foresight_admission import _get_admission_window_probe


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_directive_signalled_knowledge_admitted_where_unflagged_is_excluded(driver):
    unflagged = _get_admission_window_probe(driver)
    signalled = _get_admission_window_probe(driver, directive=True)
    print(json.dumps(
        {"driver": driver, "unflagged": unflagged, "signalled": signalled},
        indent=2, default=str,
    ))

    for label, result in (("unflagged", unflagged), ("signalled", signalled)):
        if result["outcome"] == "inconclusive":
            pytest.fail(f"[{driver}/{label}] INCONCLUSIVE construction: {result}")

    assert not unflagged["knowledge_served"], (
        f"[{driver}] the unflagged control must reproduce the sibling red "
        f"baseline (knowledge excluded): {unflagged}"
    )
    assert unflagged["distractor_served_count"] > 0, (
        f"[{driver}] unflagged control must be non-vacuous (chatter present "
        f"on the served pack): {unflagged}"
    )

    assert signalled["knowledge_served"], (
        f"[{driver}] admission delta not reached -- a directive-signalled "
        f"knowledge record must be admitted onto the served pack where the "
        f"identical unflagged construction excludes it entirely: {signalled}"
    )
    assert signalled["distractor_served_count"] > 0, (
        f"[{driver}] register-matched chatter must remain present alongside "
        f"the admitted knowledge record -- both-served (not "
        f"knowledge-displacing-chatter) is the reserve lane's own designed "
        f"shape: {signalled}"
    )

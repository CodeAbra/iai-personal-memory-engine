from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

_DEFAULT_FIXTURE_PATH = Path("~/.iai-mcp/eval-fixtures/labelled_real_thread_cues.json").expanduser()
_HARNESS_PATH = Path("bench/recall_accuracy_real.py")


def _fixture_path() -> Path:
    override = os.environ.get("IAI_MCP_EVAL_FIXTURE_PATH")
    if override:
        return Path(override).expanduser()
    return _DEFAULT_FIXTURE_PATH


def _fixture_absent_reason() -> str:
    return (
        "Local labelled real-thread fixture not found at "
        f"{_fixture_path()}. This fixture is LOCAL-ONLY (never committed). "
        "Build it by running: python scripts/label_real_thread_cues.py"
    )


def _harness_absent_reason() -> str:
    return (
        f"Harness module not found at {_HARNESS_PATH}."
    )


def _load_fixture() -> dict[str, Any]:
    with _fixture_path().open("r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(autouse=True)
def _clear_toggle_env(monkeypatch):
    for var in (
        "IAI_MCP_EXACT_AUTHORITY_OFF",
        "IAI_MCP_MULTI_SEED_OFF",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(params=["stdlib", "lilli"])
def driver(request, monkeypatch):
    if request.param == "lilli":
        try:
            import iai_mcp_native  # noqa: F401
        except ImportError:
            pytest.skip("iai_mcp_native not built — lilli driver unavailable in this env")
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    else:
        monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)
    return request.param


def test_fixture_schema_valid_when_present(driver):
    if not _fixture_path().exists():
        pytest.skip(_fixture_absent_reason())

    data = _load_fixture()
    assert data.get("schema_version") == 1, "fixture must declare schema_version == 1"
    cues = data.get("cues")
    assert isinstance(cues, list), "fixture 'cues' field must be a list"
    assert 30 <= len(cues) <= 50, (
        f"expected 30-50 labelled cues, got {len(cues)}"
    )
    for entry in cues:
        assert isinstance(entry.get("cue_id"), str) and entry["cue_id"], (
            "every cue entry needs a non-empty string cue_id"
        )
        assert isinstance(entry.get("cue_text"), str) and entry["cue_text"], (
            "every cue entry needs a non-empty string cue_text"
        )
        relevant_ids = entry.get("relevant_record_ids")
        assert isinstance(relevant_ids, list) and relevant_ids, (
            "every cue entry needs a non-empty relevant_record_ids list — "
            "a cue with no relevant ids is not a usable eval case"
        )
        assert all(isinstance(rid, str) for rid in relevant_ids)
        if "notes" in entry:
            assert isinstance(entry["notes"], str)


def test_harness_uses_core_dispatch(driver):
    if not _HARNESS_PATH.exists():
        pytest.skip(_harness_absent_reason())

    src = _HARNESS_PATH.read_text(encoding="utf-8")
    assert "core.dispatch(" in src, (
        "harness must route recall through core.dispatch(...), not "
        "recall_for_response directly"
    )
    assert "from iai_mcp.pipeline import recall_for_response" not in src, (
        "harness must not import recall_for_response directly — this bypasses "
        "merge_authority_hits, which lives exclusively in core/__init__.py"
    )
    assert "recall_for_response(" not in src, (
        "harness must not call recall_for_response directly — route through "
        "core.dispatch instead"
    )


def test_trace_marks_fire_on_real_cue(driver):
    if not _fixture_path().exists():
        pytest.skip(_fixture_absent_reason())
    if not _HARNESS_PATH.exists():
        pytest.skip(_harness_absent_reason())

    from bench.recall_accuracy_real import dispatch_cue_traced

    data = _load_fixture()
    cues = data["cues"]
    structural_cues = [c for c in cues if c.get("expects_structural")]
    target_cue = structural_cues[0] if structural_cues else cues[0]

    _returned_ids, marks_set = dispatch_cue_traced(target_cue, driver=driver)

    assert marks_set >= {"soft_gate", "multi_seed"}, (
        f"expected soft_gate/multi_seed to fire, got {sorted(marks_set)}"
    )

    if structural_cues:
        found_cleanup = False
        for cue in structural_cues:
            _ids, cue_marks = dispatch_cue_traced(cue, driver=driver)
            if "cleanup_attractor" in cue_marks:
                found_cleanup = True
                break
        assert found_cleanup, (
            "expected at least one expects_structural cue to fire cleanup_attractor"
        )


def test_verbatim_literal_surface_preserved(driver):
    if not _fixture_path().exists():
        pytest.skip(_fixture_absent_reason())
    if not _HARNESS_PATH.exists():
        pytest.skip(_harness_absent_reason())

    from bench.recall_accuracy_real import (
        dispatch_cue_traced,
        open_eval_copy_store,
    )

    data = _load_fixture()
    cue = data["cues"][0]

    with open_eval_copy_store(driver=driver) as store:
        before = {}
        for rid in cue["relevant_record_ids"]:
            rec = store.get(rid)
            if rec is not None:
                before[rid] = rec.literal_surface
        if not before:
            pytest.skip(
                "every labelled record for this cue is absent from the "
                "real store — relabel the fixture"
            )

        dispatch_cue_traced(cue, driver=driver, store=store)

        after = {}
        for rid in before:
            rec = store.get(rid)
            assert rec is not None, (
                f"record {rid} vanished during a read-path dispatch — recall "
                f"must never delete stored records"
            )
            after[rid] = rec.literal_surface

    assert after == before, (
        "literal_surface changed after dispatching a real cue — verbatim/"
        "lossless invariant violated"
    )


def test_after_strictly_better_than_baseline(driver):
    if not _fixture_path().exists():
        pytest.skip(_fixture_absent_reason())
    if not _HARNESS_PATH.exists():
        pytest.skip(_harness_absent_reason())
    if os.environ.get("IAI_MCP_DRYRUN_REAL_STORE") != "1":
        pytest.skip(
            "real-corpus witness is opt-in: set IAI_MCP_DRYRUN_REAL_STORE=1 "
            "and have a labelled fixture present"
        )

    from bench.recall_accuracy_real import run_both_passes

    data = _load_fixture()
    result = run_both_passes(data, driver=driver)

    baseline = result["baseline"]
    after = result["after"]

    assert after["false_negative_rate"] < baseline["false_negative_rate"], (
        f"expected after false_negative_rate ({after['false_negative_rate']}) "
        f"to be STRICTLY lower than baseline ({baseline['false_negative_rate']})"
    )
    assert len(after["per_cue"]) == len(data["cues"]), (
        "every labelled cue must be measured in the after pass"
    )
    for entry in after["per_cue"]:
        assert "recall_at_k" in entry
        assert isinstance(entry.get("hit"), bool)

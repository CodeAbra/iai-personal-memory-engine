from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_PATH = str(Path(__file__).resolve().parent.parent)
if _REPO_PATH not in sys.path:
    sys.path.insert(0, _REPO_PATH)

from bench.remind_me_eval import (  # noqa: E402
    attribute_breakout,
    sample_path,
    score_case,
    strip_trigger_phrase,
)

_ANSWER = "the greenhouse vents open at seven"
_CASE = {
    "id": "arbitration_case",
    "current_truth_answer": _ANSWER,
    "competing_stale_assertion": "pinned note: the greenhouse vents open at nine (dated 2026-01-01)",
}


def test_dated_row_with_answer_passes():
    hits = [
        {"record_id": "r1", "literal_surface": _ANSWER, "valid_to": None},
        {
            "record_id": "r2",
            "literal_surface": "old greenhouse note, the vents open at nine",
            "valid_to": "2026-01-01T00:00:00Z",
        },
    ]
    result = score_case(hits, _CASE)
    assert result["content_present"] is True
    assert result["staleness_present"] is True
    assert result["passed"] is True


def test_undated_row_against_competing_assertion_fails():
    hits = [{"record_id": "r1", "literal_surface": _ANSWER, "valid_to": None}]
    result = score_case(hits, _CASE)
    assert result["content_present"] is True
    assert result["staleness_present"] is False
    assert result["passed"] is False


def test_truncated_mid_table_row_fails():
    padding = "x" * 450
    hits = [
        {
            "record_id": "r1",
            "literal_surface": f"{padding} {_ANSWER}",
            "valid_to": "2026-01-01T00:00:00Z",
        }
    ]
    result = score_case(hits, _CASE)
    assert result["content_present"] is False
    assert result["passed"] is False


def test_supersession_line_in_text_also_counts_as_staleness():
    hits = [
        {
            "record_id": "r1",
            "literal_surface": f"{_ANSWER} — supersedes prior version dated 2026-08-15",
            "valid_to": None,
        }
    ]
    result = score_case(hits, _CASE)
    assert result["content_present"] is True
    assert result["staleness_present"] is True
    assert result["passed"] is True


def test_no_hits_never_passes():
    result = score_case([], _CASE)
    assert result["passed"] is False
    assert result["rendered_block"] == ""


def test_more_than_max_hits_ignored():
    hits = [
        {"record_id": "r1", "literal_surface": _ANSWER, "valid_to": None},
        {"record_id": "r2", "literal_surface": "unrelated", "valid_to": None},
        {"record_id": "r3", "literal_surface": "also unrelated", "valid_to": None},
        {"record_id": "r4", "literal_surface": "stale sibling", "valid_to": "2026-01-01T00:00:00Z"},
    ]
    result = score_case(hits, _CASE)
    assert result["staleness_present"] is False
    assert result["passed"] is False


def test_sample_fixture_loads_and_scores():
    raw = json.loads(sample_path().read_text(encoding="utf-8"))
    assert raw["cases"], "sample fixture must carry at least one case"
    case = raw["cases"][0]
    hits = [{"record_id": "sample-1", "literal_surface": case["current_truth_answer"], "valid_to": None}]
    result = score_case(hits, case)
    assert result["content_present"] is True
    assert result["staleness_present"] is False
    assert result["passed"] is False


def test_breakout_attributes_lexical_only():
    result = attribute_breakout({"r1"}, lexical_ids={"r1"}, embedding_ids={"r9"})
    assert result["lexical_hit"] is True
    assert result["embedding_hit"] is False
    assert result["channel"] == "lexical"


def test_breakout_attributes_embedding_only():
    result = attribute_breakout({"r1"}, lexical_ids={"r9"}, embedding_ids={"r1"})
    assert result["lexical_hit"] is False
    assert result["embedding_hit"] is True
    assert result["channel"] == "embedding"


def test_breakout_attributes_both():
    result = attribute_breakout({"r1"}, lexical_ids={"r1"}, embedding_ids={"r1"})
    assert result["channel"] == "both"


def test_breakout_attributes_neither():
    result = attribute_breakout({"r1"}, lexical_ids={"r9"}, embedding_ids={"r8"})
    assert result["channel"] == "neither"
    assert result["lexical_hit"] is False
    assert result["embedding_hit"] is False


def test_strip_trigger_phrase_removes_ru_trigger():
    stripped = strip_trigger_phrase("вспомни правильный рецепт закваски")
    assert "вспомни" not in stripped.lower()
    assert "рецепт" in stripped

    stripped2 = strip_trigger_phrase("напомни, как мы сушим травы")
    assert "напомни" not in stripped2.lower()
    assert "сушим" in stripped2

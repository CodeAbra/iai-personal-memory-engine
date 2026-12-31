from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from tests._hygiene_guard_support import own_detector_ranges

REPO_ROOT = Path(__file__).resolve().parents[1]

PLANNING_DIR_MARKER = re.compile(r"\.planning/")

MARKERS = (
    re.compile(r"phase[ _-]?\d", re.I),
    re.compile(r"\bplan \d{2}-\d{2}\b", re.I),
    re.compile(r"wave[ _-]?\d", re.I),
    re.compile(r"\bD-\d{2}\b"),
    re.compile(r"constitutional", re.I),
    PLANNING_DIR_MARKER,
    re.compile(r"\b(?:CONTEXT|ROADMAP|STATE)\.md\b"),
    re.compile(r"Co-Authored-By", re.I),
    re.compile(r"#\s*@internal\b"),
    re.compile(r"\b(?:SC|WR|MR|CR|HR|LR|HI|ME|MEM|OPS|TOK|REQ|LAT|REL|QUAL|VAL|GRAPH|LEIDEN"
               r"|ENGINE|IDX|RACC|DAEMON|CONSTRAINT|DEF|MEDIUM|LOW|HIGH)-\d+\b"),
    re.compile(r"\bD\d+(?:\.\d+)+-\d+\b"),
    re.compile(r"\bSC-?[a-z0-9]\b"),
    re.compile(r"\b(?:C{1,2}\d?-H\d|CC-[A-H]|OQ\d)\b|\bFIX[ -][A-Z]\b|\bGate [AB]\b"),
    re.compile(r"\bR\d (?:FAIL|violated|budget|acceptance|regression|test)\b|\bdef test_[crw]\d+_"),
    re.compile(r"\b(?:RED|GREEN) (?:on (?:current )?HEAD|today|reason|scaffold|test for|until|condition on)\b"),
    re.compile(r"\bon (?:current )?HEAD\b"),
    re.compile(r"\bTODO if\b|\blater (?:task|deliverable)\b"),
    re.compile(r"\b\d{2,3}(?:-\d{2})?-(?:PLAN|SUMMARY|VERIFICATION|RESEARCH|REVIEW|BASELINE)\.md\b"),
    re.compile(r"(?<![\w-])\d{2,3}(?:\.\d+)?-[A-Z]{3,}(?:-[A-Z]{3,})+\b|\bdeferred-items\.md\b|\bphase SUMMARY\b"),
    re.compile(r"\b(?:this|later|follow-up) plan(?:'s)?\b", re.I),
)

SCANNED_SUFFIXES = {
    ".py", ".pyi", ".sh", ".ts", ".rs", ".toml", ".json", ".yml", ".yaml", ".md",
}

DETECTORS = {
    "tests/test_no_dev_process_markers.py",
    "tests/test_release_hardening.py",
    "scripts/scrub_dev_paths.py",
    "tests/test_no_planning_codes_in_filenames.py",
    "tests/lilli/test_core.py",
    "CHANGELOG.md",
}

EXCLUDED_PREFIXES = (".planning/", "bench/results/")

SELF_REFERENTIAL_DETECTOR_FILES = frozenset({
    "tests/test_tools_ast_lane.py",
    "tests/test_tools_goto_def_find_refs.py",
    "tests/test_tools_literal_scan.py",
    "tests/test_tools_xref_reverse_query.py",
})

PRODUCT_VALUE_FIXTURES: dict[str, int] = {
    "tests/test_study_teach.py": 3,
}

KNOWN: dict[str, int] = {
    "CONTRIBUTING.md": 2,
}


def _tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return [
        line
        for line in out.stdout.splitlines()
        if Path(line).suffix in SCANNED_SUFFIXES
        and line not in DETECTORS
        and not line.startswith(EXCLUDED_PREFIXES)
    ]


def _hits(path: str) -> list[tuple[str, bool]]:
    try:
        text = (REPO_ROOT / path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    exempt = own_detector_ranges(text) if path in SELF_REFERENTIAL_DETECTOR_FILES else set()
    found: list[tuple[str, bool]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if lineno in exempt:
            continue
        for rx in MARKERS:
            if rx.search(line):
                found.append((f"{path}:{lineno}: {line.strip()[:100]}", rx is PLANNING_DIR_MARKER))
                break
    return found


def _planning_hit_count(hits: list[tuple[str, bool]]) -> int:
    return sum(1 for _, is_planning in hits if is_planning)


@pytest.fixture(scope="module")
def scan() -> dict[str, list[tuple[str, bool]]]:
    return {p: h for p in _tracked_files() if (h := _hits(p))}


def test_no_new_dev_process_markers(scan: dict[str, list[tuple[str, bool]]]) -> None:
    unexpected = []
    for path, hits in sorted(scan.items()):
        fixture_budget = PRODUCT_VALUE_FIXTURES.get(path, 0)
        remaining: list[str] = []
        spent = 0
        for text, is_planning in hits:
            if is_planning and spent < fixture_budget:
                spent += 1
                continue
            remaining.append(text)
        known_allowed = KNOWN.get(path, 0)
        if len(remaining) > known_allowed:
            unexpected.extend(remaining[known_allowed:] if known_allowed else remaining)
    assert not unexpected, (
        "development-process markers in shipped text — rewrite them functionally "
        "or drop them (planning codes, internal doc names and collaboration "
        "bookkeeping mean nothing to a reader outside this repo):\n  "
        + "\n  ".join(unexpected)
    )


def test_known_list_only_shrinks(scan: dict[str, list[tuple[str, bool]]]) -> None:
    stale = {
        path: (allowed, len(scan.get(path, [])))
        for path, allowed in KNOWN.items()
        if len(scan.get(path, [])) < allowed
    }
    stale.update({
        path: (allowed, _planning_hit_count(scan.get(path, [])))
        for path, allowed in PRODUCT_VALUE_FIXTURES.items()
        if _planning_hit_count(scan.get(path, [])) < allowed
    })
    assert not stale, (
        "these files are cleaner than KNOWN/PRODUCT_VALUE_FIXTURES claims — lower "
        "the numbers so the ratchet keeps holding (path: recorded -> actual): "
        + ", ".join(f"{p}: {a} -> {n}" for p, (a, n) in sorted(stale.items()))
    )

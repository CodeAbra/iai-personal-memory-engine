from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parent.parent
_THIS_FILE = Path(__file__).name


def _parse_failed_or_errored_nodeids(pytest_stdout: str) -> set[str]:
    nodeids: set[str] = set()
    for raw in pytest_stdout.splitlines():
        line = raw.strip()
        for label in ("FAILED ", "ERROR "):
            if line.startswith(label):
                rest = line[len(label):].strip()
                nodeid = rest.split(" - ", 1)[0].strip()
                if nodeid:
                    nodeids.add(nodeid)
                break
    return nodeids


def _assert_no_new_regressions(stdlib_set: set[str], lilli_set: set[str]) -> None:
    new = lilli_set - stdlib_set
    if new:
        raise AssertionError(
            "the lilli driver introduced NEW failures/errors not present under "
            "stdlib (delta < 0):\n"
            + "\n".join(f"  {nid}" for nid in sorted(new))
        )


def test_parser_harvests_both_failed_and_errored():
    out = (
        "=== short test summary info ===\n"
        "FAILED tests/test_a.py::test_one - AssertionError: nope\n"
        "ERROR tests/test_b.py::test_two - ImportError: missing engine\n"
        "PASSED tests/test_c.py::test_three\n"
    )
    got = _parse_failed_or_errored_nodeids(out)
    assert got == {
        "tests/test_a.py::test_one",
        "tests/test_b.py::test_two",
    }


def test_subset_passes_when_lilli_within_stdlib():
    stdlib = {"tests/test_a.py::test_flaky", "tests/test_b.py::test_other"}
    lilli = {"tests/test_a.py::test_flaky"}
    _assert_no_new_regressions(stdlib, lilli)


def test_subset_fails_on_lilli_only_failure_and_names_it():
    stdlib = {"tests/test_a.py::test_flaky"}
    lilli = {"tests/test_a.py::test_flaky", "tests/test_new.py::test_regression"}
    with pytest.raises(AssertionError) as exc:
        _assert_no_new_regressions(stdlib, lilli)
    assert "tests/test_new.py::test_regression" in str(exc.value)


def test_subset_fails_on_lilli_only_error_and_names_it():
    stdlib_out = "FAILED tests/test_a.py::test_flaky - AssertionError\n"
    lilli_out = (
        "FAILED tests/test_a.py::test_flaky - AssertionError\n"
        "ERROR tests/test_engine.py::test_loads - ImportError: lilli engine\n"
    )
    stdlib_set = _parse_failed_or_errored_nodeids(stdlib_out)
    lilli_set = _parse_failed_or_errored_nodeids(lilli_out)
    with pytest.raises(AssertionError) as exc:
        _assert_no_new_regressions(stdlib_set, lilli_set)
    assert "tests/test_engine.py::test_loads" in str(exc.value)


def test_fail_or_error_under_both_is_not_a_regression():
    stdlib_out = "ERROR tests/test_flaky.py::test_x - TimeoutError\n"
    lilli_out = "FAILED tests/test_flaky.py::test_x - AssertionError\n"
    stdlib_set = _parse_failed_or_errored_nodeids(stdlib_out)
    lilli_set = _parse_failed_or_errored_nodeids(lilli_out)
    _assert_no_new_regressions(stdlib_set, lilli_set)


_FULL_SUITE_ENABLED = bool(os.environ.get("IAI_MCP_FULL_SUITE_DELTA"))


def _run_full_suite(*, lilli: bool) -> set[str]:
    env = dict(os.environ)
    if lilli:
        env["LILLI_STORAGE_DRIVER"] = "lilli"
        env["IAI_MCP_HD_BACKEND"] = "rust"
    else:
        env.pop("LILLI_STORAGE_DRIVER", None)
    proc = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "tests",
            "-q", "-p", "no:cacheprovider", "--tb=no", "-rfE",
            "--deselect", str(Path("tests") / _THIS_FILE),
        ],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    return _parse_failed_or_errored_nodeids(proc.stdout)


@pytest.mark.skipif(
    not _FULL_SUITE_ENABLED,
    reason=(
        "full-suite delta gate is opt-in: set IAI_MCP_FULL_SUITE_DELTA (heavy; "
        "run it on demand in a single process)"
    ),
)
def test_lilli_suite_introduces_no_new_failures_or_errors():
    stdlib_set = _run_full_suite(lilli=False)
    lilli_set = _run_full_suite(lilli=True)
    print(f"\n[delta-gate] stdlib failed/errored: {len(stdlib_set)}")
    print(f"[delta-gate] lilli  failed/errored: {len(lilli_set)}")
    _assert_no_new_regressions(stdlib_set, lilli_set)
    print("[delta-gate] PASS: lilli failure/error set is a subset of stdlib")

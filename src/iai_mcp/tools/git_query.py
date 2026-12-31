from __future__ import annotations

import argparse
import json
import sys
from typing import Any

_BOUND_CLAUSE = "to bound this query"

_REDACTED_LINE = "[redacted: secret-shaped content]"


class GitQueryError(Exception):
    pass

def _reject_leading_dash(value: "str | None", *, shape: str, label: str) -> None:
    if value is not None and value.startswith("-"):
        raise GitQueryError(f"git-{shape}: {label} value must not start with '-': {value!r}")


def _build_log_argv(args: argparse.Namespace) -> "list[str]":
    since = getattr(args, "since", None)
    until = getattr(args, "until", None)
    author = getattr(args, "author", None)
    rev_range = getattr(args, "rev_range", None)
    path = getattr(args, "path", None)
    repo = getattr(args, "repo", None)

    if not (since or until or rev_range or path):
        raise GitQueryError(
            f"git-log: supply --since/--until, a revision range, or --path, {_BOUND_CLAUSE}"
        )

    _reject_leading_dash(rev_range, shape="log", label="revision")
    _reject_leading_dash(path, shape="log", label="path")
    _reject_leading_dash(repo, shape="log", label="--repo")

    argv: "list[str]" = []
    if repo:
        argv.extend(["-C", repo])
    argv.append("log")
    if since:
        argv.append(f"--since={since}")
    if until:
        argv.append(f"--until={until}")
    if author:
        argv.append(f"--author={author}")
    if rev_range:
        argv.append(rev_range)
    if path:
        argv.extend(["--", path])
    return argv


def _scrub_secrets(text: str) -> str:
    if not text:
        return text

    from iai_mcp.tools.secret_gate import contains_secret_shaped_content

    scrubbed: "list[str]" = []
    for line in text.splitlines(keepends=True):
        if contains_secret_shaped_content(line):
            newline = "\n" if line.endswith("\n") else ""
            scrubbed.append(_REDACTED_LINE + newline)
        else:
            scrubbed.append(line)
    return "".join(scrubbed)


def _redact_secret_shaped_tail(text: str) -> str:
    if not text:
        return text

    from iai_mcp.tools.secret_gate import secret_shaped_tail_start

    start = secret_shaped_tail_start(text)
    return text[:start] + _REDACTED_LINE if start is not None else text


def _flatten_git_result(result: "dict[str, Any]") -> "dict[str, Any]":
    tail = result.get("bounded_tail") or {}
    truncated = tail.get("truncated", False)
    stdout = _redact_secret_shaped_tail(_scrub_secrets(tail.get("stdout", "")))
    stderr = _redact_secret_shaped_tail(_scrub_secrets(tail.get("stderr", "")))
    return {
        "run_id": result.get("run_id"),
        "state": result.get("state"),
        "stdout": stdout,
        "stderr": stderr,
        "truncated": truncated,
        "elided_bytes": tail.get("elided_bytes", 0),
    }


def _build_blame_argv(args: argparse.Namespace) -> "list[str]":
    file = getattr(args, "file", None)
    repo = getattr(args, "repo", None)
    start_line = getattr(args, "start_line", None)
    end_line = getattr(args, "end_line", None)

    if not file:
        raise GitQueryError(f"git-blame: supply a file, {_BOUND_CLAUSE}")

    _reject_leading_dash(file, shape="blame", label="file")
    _reject_leading_dash(repo, shape="blame", label="--repo")

    argv: "list[str]" = []
    if repo:
        argv.extend(["-C", repo])
    argv.append("blame")
    if start_line is not None or end_line is not None:
        lo = "" if start_line is None else str(start_line)
        hi = "" if end_line is None else str(end_line)
        argv.append(f"-L{lo},{hi}")
    argv.extend(["--", file])
    return argv


def _build_diff_argv(args: argparse.Namespace) -> "list[str]":
    rev_a = getattr(args, "rev_a", None)
    rev_b = getattr(args, "rev_b", None)
    path = getattr(args, "path", None)
    repo = getattr(args, "repo", None)

    if not (rev_a or rev_b or path):
        raise GitQueryError(
            f"git-diff: supply a revision range, two revisions, or --path, {_BOUND_CLAUSE}"
        )

    _reject_leading_dash(rev_a, shape="diff", label="revision")
    _reject_leading_dash(rev_b, shape="diff", label="revision")
    _reject_leading_dash(path, shape="diff", label="path")
    _reject_leading_dash(repo, shape="diff", label="--repo")

    argv: "list[str]" = []
    if repo:
        argv.extend(["-C", repo])
    argv.append("diff")
    if rev_a:
        argv.append(rev_a)
    if rev_b:
        argv.append(rev_b)
    if path:
        argv.extend(["--", path])
    return argv


def _run_and_render_git(argv: "list[str]") -> "dict[str, Any]":
    from iai_mcp.tools.exec_cli import run_and_render

    result = run_and_render("git", argv)
    return _flatten_git_result(result)


def _dispatch_git_query(build_argv: "Any", args: argparse.Namespace) -> int:
    try:
        argv = build_argv(args)
    except GitQueryError as e:
        print(str(e), file=sys.stderr)
        return 1

    result = _run_and_render_git(argv)

    if getattr(args, "json", False):
        print(json.dumps(result))
        return 0

    sys.stdout.write(result["stdout"])
    sys.stderr.write(result["stderr"])
    print(f"run_id: {result['run_id']} state: {result['state']}")
    return 0


def cmd_git_log(args: argparse.Namespace) -> int:
    return _dispatch_git_query(_build_log_argv, args)


def cmd_git_blame(args: argparse.Namespace) -> int:
    return _dispatch_git_query(_build_blame_argv, args)


def cmd_git_diff(args: argparse.Namespace) -> int:
    return _dispatch_git_query(_build_diff_argv, args)

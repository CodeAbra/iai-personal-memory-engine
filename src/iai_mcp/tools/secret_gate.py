from __future__ import annotations

import re
from pathlib import Path

_TRIGGER_PATTERN = re.compile(
    r"(?i:token|secret|password|api_key|private[ _]key|bearer)"
    r"|AKIA[0-9A-Z]{16}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|sntryu_[A-Za-z0-9]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|sk_live_[A-Za-z0-9]{16,}"
    r"|sk_test_[A-Za-z0-9]{16,}"
    r"|AIza[0-9A-Za-z_\-]{35}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"
)


def contains_secret_shaped_content(text: str) -> bool:
    return _TRIGGER_PATTERN.search(text) is not None


_TAIL_FRAGMENT_PATTERN = re.compile(
    r"AKIA[0-9A-Z]{0,16}\Z"
    r"|ghp_[A-Za-z0-9]*\Z"
    r"|github_pat_[A-Za-z0-9_]*\Z"
    r"|sntryu_[A-Za-z0-9]*\Z"
    r"|xox[baprs]-[A-Za-z0-9-]*\Z"
    r"|sk_live_[A-Za-z0-9]*\Z"
    r"|sk_test_[A-Za-z0-9]*\Z"
    r"|AIza[0-9A-Za-z_\-]{0,35}\Z"
    r"|-----BEGIN [A-Z ]*\Z"
    r"|eyJ[A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]*){0,2}\Z"
)

_TAIL_FRAGMENT_WINDOW = 256


def secret_shaped_tail_start(text: str) -> "int | None":
    if not text:
        return None
    window_start = max(0, len(text) - _TAIL_FRAGMENT_WINDOW)
    match = _TAIL_FRAGMENT_PATTERN.search(text, window_start)
    return match.start() if match else None


def file_has_secret_shaped_content(path: "str | Path") -> bool:
    try:
        text = Path(path).read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return True
    return contains_secret_shaped_content(text)


def gate_paths_for_command_output(paths: "list[str]") -> "tuple[list[str], list[str]]":
    passing: "list[str]" = []
    refused: "list[str]" = []
    for p in paths:
        if file_has_secret_shaped_content(p):
            refused.append(p)
        else:
            passing.append(p)
    return passing, refused

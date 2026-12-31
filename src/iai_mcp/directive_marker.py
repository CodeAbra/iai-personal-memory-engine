from __future__ import annotations

import re

_MARKER_PREFIX = re.compile(r"^\s*standing directive\s*:", re.IGNORECASE)
_REMOVE_MARKER_PREFIX = re.compile(r"^\s*remove directive\s*:\s*(\S+)", re.IGNORECASE)


def is_directive_marker(text: "str | None") -> bool:
    if not isinstance(text, str):
        return False
    if not text.strip():
        return False
    return _MARKER_PREFIX.match(text) is not None


def parse_directive_remove_marker(text: "str | None") -> "str | None":
    if not isinstance(text, str):
        return None
    if not text.strip():
        return None
    match = _REMOVE_MARKER_PREFIX.match(text)
    if match is None:
        return None
    return match.group(1)

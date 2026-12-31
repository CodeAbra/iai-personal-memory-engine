from __future__ import annotations

import re

DIRECTIVE_TEXT_SCAN_CAP = 2000


_FROM_NOW_ON = re.compile(r"\bfrom now on\b", re.IGNORECASE)
_ACROSS_ALL_SESSIONS = re.compile(r"\bacross all sessions\b", re.IGNORECASE)
_SAVE_FOR_ALL_SESSIONS = re.compile(r"\bsave this for all sessions\b", re.IGNORECASE)

_DIRECTIVE_VERBS = (
    "reply|answer|respond|use|call|address|treat|assume|include|write|speak|say"
    "|remember|capture|ask|check|confirm|avoid|follow|keep|start|stay|run|apply"
    "|prefer|choose|route|store|save|skip|delete|share|translate|format|ignore"
    "|trust|verify|validate|retry|notify|mention|hide|encrypt|decrypt|backup"
    "|escalate|forget|retain|discard|set|make|default|refer|log|block|allow"
    "|deny|grant|revoke|disclose|reveal|redact|expose|wait|merge"
)
_ALWAYS_NEVER_POLICY = re.compile(
    rf"\b(?:always|never)\s+(?:{_DIRECTIVE_VERBS})\b", re.IGNORECASE
)

_PATTERNS: "list[re.Pattern]" = [
    _FROM_NOW_ON,
    _ACROSS_ALL_SESSIONS,
    _SAVE_FOR_ALL_SESSIONS,
    _ALWAYS_NEVER_POLICY,
]


def classify_is_directive(text: str) -> bool:
    if not isinstance(text, str):
        return False
    scanned = text[:DIRECTIVE_TEXT_SCAN_CAP]
    if not scanned.strip():
        return False
    return any(pattern.search(scanned) for pattern in _PATTERNS)

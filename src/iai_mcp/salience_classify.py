from __future__ import annotations

from iai_mcp.types import SALIENCE_LEVEL_ENUM

_WEIGHT_DIRECTIVE = 1.0
_WEIGHT_FACT = 1.0
_WEIGHT_ENTITY_TAGS = 0.5
_NOTABLE_THRESHOLD = 1.0


def classify_salience(
    *, directive: bool, entity_tags: "list[str]", epistemic_status: str,
) -> str:
    score = 0.0
    if directive:
        score += _WEIGHT_DIRECTIVE
    if epistemic_status == "fact":
        score += _WEIGHT_FACT
    if entity_tags:
        score += _WEIGHT_ENTITY_TAGS
    level = "notable" if score >= _NOTABLE_THRESHOLD else "unflagged"
    return level if level in SALIENCE_LEVEL_ENUM else "unflagged"

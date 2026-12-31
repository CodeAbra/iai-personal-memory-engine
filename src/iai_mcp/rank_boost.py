from __future__ import annotations

from iai_mcp.types import SALIENCE_LEVEL_RANK

TIER_KNOWLEDGE_BOOST_DEFAULT = 1.05

SALIENCE_BOOST_STEP_DEFAULT = 0.05

SEMANTIC_VALUE_LIFT_DEFAULT = 0.5


def has_doc_tag(tags: "object") -> bool:
    return any(isinstance(t, str) and t.startswith("doc:") for t in (tags or ()))


def tier_multiplier(
    *,
    tier: "str | None",
    tags: "object",
    tier_boost: float,
    literal_preservation_strong: bool = True,
    salience_level: "str | None" = None,
    semantic_lift: float = SEMANTIC_VALUE_LIFT_DEFAULT,
) -> float:
    result = 1.0
    if has_doc_tag(tags) or (tier == "semantic" and not literal_preservation_strong):
        result = tier_boost
    if semantic_lift and tier == "semantic" and salience_level not in (None, "unflagged"):
        result += semantic_lift
    return result


def salience_multiplier(*, salience_level: "str | None", salience_step: float) -> float:
    rank = SALIENCE_LEVEL_RANK.get(salience_level or "unflagged", 0)
    if rank <= 0 or salience_step == 0.0:
        return 1.0
    return 1.0 + rank * salience_step


def boosted_score(
    cos: float,
    *,
    tier: "str | None",
    tags: "object",
    salience_level: "str | None",
    tier_boost: float = TIER_KNOWLEDGE_BOOST_DEFAULT,
    salience_step: float = SALIENCE_BOOST_STEP_DEFAULT,
    literal_preservation_strong: bool = True,
    semantic_lift: float = SEMANTIC_VALUE_LIFT_DEFAULT,
) -> float:
    score = cos
    score *= tier_multiplier(
        tier=tier, tags=tags, tier_boost=tier_boost,
        literal_preservation_strong=literal_preservation_strong,
        salience_level=salience_level, semantic_lift=semantic_lift,
    )
    score *= salience_multiplier(salience_level=salience_level, salience_step=salience_step)
    return score

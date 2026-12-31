from __future__ import annotations

from math import ceil
from uuid import UUID

from iai_mcp.graph import MemoryGraph


def rich_club_nodes(
    graph: MemoryGraph,
    percent: float = 0.10,
    centrality: "dict[UUID, float] | None" = None,
) -> list[UUID]:
    if graph.node_count() == 0:
        return []
    if centrality is None:
        centrality = graph.centrality()
    if not centrality:
        return []

    from iai_mcp.pipeline import _age_penalty, _payload_created_at

    def _decayed_score(node_id: UUID, value: float) -> float:
        created_at = _payload_created_at(graph.get_payload(node_id).get("created_at", ""))
        return value * (1.0 - _age_penalty(created_at))

    k = max(1, ceil(len(centrality) * percent))
    ranked = sorted(
        centrality.items(), key=lambda kv: _decayed_score(kv[0], kv[1]), reverse=True
    )
    return [node_id for node_id, _ in ranked[:k]]

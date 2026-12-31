from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SRC_PATH = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)
_REPO_PATH = str(Path(__file__).resolve().parent.parent)
if _REPO_PATH not in sys.path:
    sys.path.insert(0, _REPO_PATH)

SOURCE_ANN = "ann"
SOURCE_EXACT_AUTHORITY = "exact_authority"
SOURCE_TWO_HOP = "two_hop"
SOURCE_RICH_CLUB = "rich_club"
ALL_SOURCES = (SOURCE_ANN, SOURCE_EXACT_AUTHORITY, SOURCE_TWO_HOP, SOURCE_RICH_CLUB)

CAUSE_DISCOVERY_EXCLUDED = "discovery_excluded"
CAUSE_SPREAD_DID_NOT_REACH = "spread_did_not_reach"
CAUSE_RANK_BUDGET_DROPPED = "rank_budget_dropped"
CAUSE_LEXICAL_COLD_OR_IDF_GATED = "lexical_cold_or_idf_gated"
ALL_CAUSES = (
    CAUSE_DISCOVERY_EXCLUDED,
    CAUSE_SPREAD_DID_NOT_REACH,
    CAUSE_RANK_BUDGET_DROPPED,
    CAUSE_LEXICAL_COLD_OR_IDF_GATED,
)


@dataclass
class DiscoveryMembership:
    raw_sources: "dict[str, set]"
    post_cap_ids: set
    response: dict = field(default_factory=dict)

    def sources_for(self, record_id: Any) -> "set[str]":
        return {source for source, ids in self.raw_sources.items() if record_id in ids}

    def survived(self, record_id: Any) -> bool:
        return record_id in self.post_cap_ids

    def gold_membership(
        self, gold_id: Any, *, spread_edge_missing: bool = False,
    ) -> "GoldMembership":
        sources = self.sources_for(gold_id)
        in_pool = gold_id in self.post_cap_ids
        capped_out = bool(sources) and not in_pool
        return GoldMembership(
            gold_id=gold_id,
            in_post_cap_pool=in_pool,
            returned_by_sources=frozenset(sources),
            capped_out=capped_out,
            spread_edge_missing=spread_edge_missing and not capped_out,
        )


@dataclass(frozen=True)
class GoldMembership:
    gold_id: Any
    in_post_cap_pool: bool
    returned_by_sources: "frozenset[str]" = frozenset()
    capped_out: bool = False
    spread_edge_missing: bool = False


def _patch_instance_attr(obj: Any, name: str, new_value: Any):
    had_instance_attr = name in obj.__dict__
    original = getattr(obj, name)
    setattr(obj, name, new_value)

    def _restore() -> None:
        if had_instance_attr:
            setattr(obj, name, original)
        else:
            delattr(obj, name)

    return original, _restore


def capture_discovery_membership(store: Any, params: dict) -> DiscoveryMembership:
    from iai_mcp import core
    from iai_mcp import graph as graph_mod
    from iai_mcp import runtime_graph_cache as rgc

    raw: "dict[str, set]" = {source: set() for source in ALL_SOURCES}

    original_query_similar, restore_query_similar = _patch_instance_attr(
        store, "query_similar", None,
    )

    def _query_similar(*args, **kwargs):
        result = original_query_similar(*args, **kwargs)
        for rec, _score in result:
            raw[SOURCE_ANN].add(rec.id)
        return result

    store.query_similar = _query_similar

    original_exact_top_k, restore_exact_top_k = _patch_instance_attr(
        store, "exact_top_k", None,
    )

    def _exact_top_k(*args, **kwargs):
        result = original_exact_top_k(*args, **kwargs)
        for rid, _score in result:
            raw[SOURCE_EXACT_AUTHORITY].add(rid)
        return result

    store.exact_top_k = _exact_top_k

    original_incident_edges = core._incident_edges_warm

    def _incident_edges_warm(active_store, ids, top_k=5):
        result = original_incident_edges(active_store, ids, top_k=top_k)
        for _src, neighbors in result.items():
            for nbr, _et, _wt in neighbors:
                raw[SOURCE_TWO_HOP].add(nbr)
        return result

    original_load_structural = rgc.load_recall_structural

    def _load_recall_structural(*args, **kwargs):
        result = original_load_structural(*args, **kwargs)
        _assignment, rc, *_rest = result
        for rid in (rc or []):
            raw[SOURCE_RICH_CLUB].add(rid)
        return result

    created_graphs: list = []
    add_node_calls: "dict[int, set]" = {}

    original_graph_init = graph_mod.MemoryGraph.__init__
    original_add_node = graph_mod.MemoryGraph.add_node

    def _graph_init(self, *a, **kw):
        original_graph_init(self, *a, **kw)
        created_graphs.append(self)

    def _add_node(self, node_id, *a, **kw):
        add_node_calls.setdefault(id(self), set()).add(node_id)
        return original_add_node(self, node_id, *a, **kw)

    core._incident_edges_warm = _incident_edges_warm
    rgc.load_recall_structural = _load_recall_structural
    graph_mod.MemoryGraph.__init__ = _graph_init
    graph_mod.MemoryGraph.add_node = _add_node
    try:
        response = core.dispatch(store, "memory_recall", params)
    finally:
        restore_query_similar()
        restore_exact_top_k()
        core._incident_edges_warm = original_incident_edges
        rgc.load_recall_structural = original_load_structural
        graph_mod.MemoryGraph.__init__ = original_graph_init
        graph_mod.MemoryGraph.add_node = original_add_node

    builder_graph = getattr(store, "_rank_builder_graph", None)
    pool_candidates = [g for g in created_graphs if g is not builder_graph]
    if len(pool_candidates) != 1:
        raise RuntimeError(
            "expected exactly one non-resident MemoryGraph construction "
            f"during dispatch, got {len(pool_candidates)} -- the post-cap "
            "pool capture assumption no longer holds"
        )
    post_cap_ids = add_node_calls.get(id(pool_candidates[0]), set())

    return DiscoveryMembership(raw_sources=raw, post_cap_ids=post_cap_ids, response=response)


def classify_miss_cause(
    membership: GoldMembership, rank_context: dict, lexical_context: dict,
) -> str:
    if membership.in_post_cap_pool:
        if rank_context.get("in_budget_topk", False):
            raise ValueError(
                "gold id was served (in the pool and within budget) -- not "
                "a miss, there is no cause to classify"
            )
        return CAUSE_RANK_BUDGET_DROPPED

    if membership.capped_out:
        return CAUSE_DISCOVERY_EXCLUDED

    if membership.spread_edge_missing:
        return CAUSE_SPREAD_DID_NOT_REACH

    if lexical_context.get("lexical_only_rescue", False) and not lexical_context.get(
        "lexical_contributed", False,
    ):
        return CAUSE_LEXICAL_COLD_OR_IDF_GATED

    return CAUSE_DISCOVERY_EXCLUDED

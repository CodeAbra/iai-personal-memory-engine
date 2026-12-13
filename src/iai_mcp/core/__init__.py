from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time as _time
import traceback
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from iai_mcp.exceptions import IAIMCPError, RetrievalError, EmbeddingError, StoreError, NativeError

from iai_mcp import profile, retrieve

logger = logging.getLogger(__name__)
from iai_mcp.aaak import enforce_english_raw, generate_aaak_index
from iai_mcp.concurrency import SOCKET_PATH
from iai_mcp.daemon_state import get_pending_digest, load_state
from iai_mcp.native_guard import _require_native
from iai_mcp.store import MemoryStore
from iai_mcp.types import EMBED_DIM, MemoryRecord


class UnknownMethodError(Exception):
    pass


def _passes_mode_filter(record: MemoryRecord, cue_mode: str) -> bool:
    """True when *record* is eligible to surface under *cue_mode*.

    Verbatim recall excludes non-episodic records (schema/pattern surfaces) —
    the same predicate `retrieve.recall` applies to its baseline candidates.
    Any tier that guarantees a record's presence (e.g. the exact-similarity
    authority) must still respect this exclusion: presence of a real memory is
    never license to resurrect a record class the active mode deliberately
    filters out. Procedural records are excluded unconditionally, regardless
    of cue_mode.
    """
    if record.tier == "procedural":
        return False
    if cue_mode != "verbatim":
        return True
    return record.tier == "episodic" and not any(
        t.startswith("pattern:") for t in (record.tags or [])
    )


from cachetools import TTLCache as _CoreTTLCache

_CORE_WARM_LRU: _CoreTTLCache = _CoreTTLCache(maxsize=50, ttl=300)
_CORE_CASCADE_FIRED_PER_SESSION: set[str] = set()

# Crisis-state is cached for 1 s so the recall hot path does at most one
# filesystem read per TTL window, not one per call. A 1 s TTL still reflects
# any crisis flip (S2 tick cadence is 30 s) well within the safety margin.
_CRISIS_STATE_CACHE: _CoreTTLCache = _CoreTTLCache(maxsize=1, ttl=1)


_profile_state: dict[str, Any] = profile.default_state()

_posterior_state: dict[str, Any] = {}

#: Boot-cached expiry of a re-exposure probe opened by the nightly tuner --
#: one comparison on the display path, no per-turn store hit. None means no
#: probe is active. Loaded once at hydration, re-loaded on the next daemon
#: boot after the nightly step writes a fresh `task_support_probe` event.
_task_support_probe_active_until: "datetime | None" = None

_arousal_state: object | None = None

# Suppresses the recall_dispatched telemetry event and the arousal update
# for the memory_recall call a claim_check dispatch makes internally --
# scoped to this call only via a contextvar (never a params key, which the
# schema-parity extractor would force advertising). Defined in a leaf
# module so pipeline/retrieve/events can gate on it without importing core.
from iai_mcp.recall_suppression import recall_suppressed as _claim_check_active

#: Bounds how long a later recall WAITS to share an in-flight embedder
#: build -- not the build itself. A recall that wins a free lock becomes
#: the sole builder and pays the full build cost.
_BOOT_WINDOW_EMBED_BUILD_TIMEOUT_SEC = 0.44


class _EmbedderBuildNotReadyDegrade(Exception):
    """Internal signal: the boot-window bounded wait elapsed with no shared
    embedder build ready. Never crosses the recall dispatcher -- caught
    locally and routed to the existing zero-cue degrade path."""


def _embedder_ready_bounded(store) -> bool:
    """True when a full-quality embedder build is available within
    `_BOOT_WINDOW_EMBED_BUILD_TIMEOUT_SEC`. False ONLY on a bounded-wait
    timeout (`_EmbedderBuildNotReady`) -- an identity/config refusal
    propagates, never becomes a False. The embedder cache is monotonic once
    built, so a True result cannot go stale before the immediately-following
    recall."""
    from iai_mcp.embed import try_embedder_for_store

    return (
        try_embedder_for_store(
            store, build_timeout=_BOOT_WINDOW_EMBED_BUILD_TIMEOUT_SEC,
        )
        is not None
    )


def _fallback_recall(
    store, params: dict, *, embedder_ready: bool, cue_mode: str, budget_tokens: int,
):
    """The single dispatch shared by every degraded/fallback recall site: a
    caller opts out of `retrieve.recall`'s own unbounded re-embed fallback
    ONLY when it has already proven (or assumed) no embedder is ready --
    never blindly, so re-embed quality is preserved whenever one is."""
    cue_embedding = params.get("cue_embedding") or [0.0] * EMBED_DIM
    return retrieve.recall(
        store=store,
        cue_embedding=cue_embedding,
        cue_text=params["cue"],
        session_id=params.get("session_id", "unknown"),
        budget_tokens=budget_tokens,
        mode=cue_mode,
        allow_cue_reembed=embedder_ready,
    )

_last_injection_embedding: list[float] | None = None
_last_injection_ids: list[str] = []

_profile_lock: threading.RLock = threading.RLock()

#: Snapshot cache for the deep topology surface. The deep compute walks the
#: full graph (clustering + APSL + sigma baselines + community detection);
#: serving it per-call let a status poller stack unbounded multi-minute
#: dispatches and starve the daemon for hours. At most ONE deep compute runs
#: at a time (non-blocking acquire = single-flight); concurrent and TTL-fresh
#: callers are served from the cache.
_TOPOLOGY_SNAPSHOT_TTL_S: float = 900.0
_topology_cache: dict[str, Any] | None = None
_topology_cache_at: float = 0.0
#: The cache is process-global; a multi-store process (tests, CLI, brain
#: view) must never serve one store's snapshot for another.
_topology_cache_key: str | None = None
_topology_state_lock: threading.Lock = threading.Lock()
_topology_inflight: threading.Lock = threading.Lock()

#: Server-side debounce for the per-turn refresh RPC, keyed on the
#: caller-supplied session_id. The daemon is one long-lived process, so a
#: module-level dict persists across requests; a bare dict write is atomic
#: under the GIL, no lock needed. OrderedDict + move_to_end on every write
#: keeps FIFO order so eviction is O(1) popitem, no iteration. Capped so a
#: caller cannot grow it unbounded by rotating session ids.
_SESSION_REFRESH_LAST_RENDER: OrderedDict[str, float] = OrderedDict()
_SESSION_REFRESH_DEBOUNCE_S: float = 30.0
_SESSION_REFRESH_MAX_ENTRIES: int = 512


def _reset_session_refresh_debounce() -> None:
    _SESSION_REFRESH_LAST_RENDER.clear()


def _topology_store_key(store: "MemoryStore") -> str:
    root = getattr(store, "root", None)
    return str(root) if root else f"id:{id(store)}"

LIVE_KNOBS: dict[str, Any] = _profile_state
DEFERRED_KNOBS: frozenset[str] = frozenset(profile.DEFERRED_KNOB_NAMES)
assert len(DEFERRED_KNOBS) == 0, "all 9 autistic-kernel knobs live"

#: Store roots already hydrated in this process -- hydration reads the
#: store's durable profile blob at most once per root, not once per call.
_profile_hydrated_stores: set[str] = set()


def ensure_profile_hydrated(store: "MemoryStore") -> dict:
    """Hydrate ``_profile_state`` / ``_posterior_state`` from *store* the
    first time this process sees that store root; a no-op on every call
    after. Shared by the daemon boot sequence and the lazy dispatch path so
    neither double-reads the blob. Never raises -- a hydration failure is
    logged and the live state is left as it was.
    """
    key = _topology_store_key(store)
    with _profile_lock:
        if key in _profile_hydrated_stores:
            return {"hydrated": False, "already_hydrated": True}
        _profile_hydrated_stores.add(key)
    try:
        from iai_mcp.lilli.profile.persistence import hydrate_profile

        result = hydrate_profile(store, _profile_state, _posterior_state)
    except Exception:  # noqa: BLE001 -- hydration must never break a caller
        logger.debug("profile hydration failed for store %s", key, exc_info=True)
        result = {"hydrated": False, "error": True}
    try:
        _load_task_support_probe_cache(store)
    except Exception:  # noqa: BLE001 -- probe cache load must never break a caller
        logger.debug("task_support_probe_cache_load_failed for store %s", key, exc_info=True)
    try:
        from iai_mcp.lilli.profile.community_names import load_community_names

        set_community_names(load_community_names(store).get("reverse_index", {}))
    except Exception:  # noqa: BLE001 -- community-name hydration must never break a caller
        logger.debug("community_names_cache_load_failed for store %s", key, exc_info=True)
    return result


def task_support_probe_active(now: "datetime | None" = None) -> bool:
    """True while a nightly-opened re-exposure probe window is still open."""
    if _task_support_probe_active_until is None:
        return False
    now = now or datetime.now(timezone.utc)
    return now < _task_support_probe_active_until


def set_task_support_probe_active_until(value: "datetime | None") -> None:
    """Set the boot-cached probe expiry. The nightly scheduler calls this
    on open so the SAME process sees the probe without waiting for a restart."""
    global _task_support_probe_active_until
    _task_support_probe_active_until = value


#: Boot-cached community_names reverse index (community_id -> topic name).
#: Loaded from the persisted map by `ensure_profile_hydrated` on the first
#: dispatch after a restart, then kept current by the nightly
#: COMMUNITY_NAMING step. Empty only when no naming cycle has ever run for
#: this store.
_community_names_cache: "dict[str, str]" = {}


def get_community_names() -> "dict[str, str]":
    """The live process dict, not a copy -- a per-recall consumer pays one
    dict lookup, never an O(communities) copy."""
    return _community_names_cache


def set_community_names(reverse_index: "dict[str, str]") -> None:
    global _community_names_cache
    _community_names_cache = dict(reverse_index or {})


def _load_task_support_probe_cache(store: "MemoryStore") -> None:
    from iai_mcp.events import query_events

    rows = query_events(store, kind="task_support_probe", limit=1)
    if not rows:
        set_task_support_probe_active_until(None)
        return
    raw = (rows[0].get("data") or {}).get("active_until")
    if not raw:
        set_task_support_probe_active_until(None)
        return
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        set_task_support_probe_active_until(None)
        return
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    set_task_support_probe_active_until(dt)


def _crisis_degraded_last_resort() -> dict:
    # Fresh dict with a fresh ``hits`` list per call, so no two responses ever
    # alias the same list object.
    return {
        "hits": [],
        "_degraded": True,
        "_reason": "daemon_consolidation_stuck",
    }


def _crisis_degraded_recall(store: MemoryStore, params: dict) -> dict:
    """Serve recall through the bypass-safe tier while consolidation is
    stuck in crisis_mode.

    Consolidation health must never zero recall: this tier reads only
    consolidation-independent structures (raw ANN similarity plus the
    exact-cosine authority), never runtime_graph_cache, community
    assignments, or any other consolidation-maintained structure. Hits are
    empty ONLY when the data genuinely has no match or this tier itself
    fails -- never as an unconditional policy choice.
    """
    from iai_mcp.embed import EmbedderConfigError, EmbedIdentityMismatch
    try:
        from iai_mcp.cue_router import _classify_cue
        from iai_mcp.embed import embed_query, embedder_for_store
        from iai_mcp.pipeline import K_CANDIDATES
        from iai_mcp.core._serializers import _hit_to_json
        from iai_mcp.core._serving_filter import is_excludable_noise
        from iai_mcp.types import MemoryHit

        cue_mode, _cue_intent, _triggered_pattern = _classify_cue(params.get("cue", ""))

        embedder = embedder_for_store(store)
        from iai_mcp.embed import _valid_cue_vec
        _cue_vec = _valid_cue_vec(params.get("cue_embedding"), store.embed_dim)
        if _cue_vec is None:
            _cue_vec = embed_query(embedder, params["cue"])

        _ann_pairs = store.query_similar(_cue_vec, k=K_CANDIDATES)
        _candidate_recs: dict = {_r.id: _r for _r, _s in _ann_pairs}
        _ann_scores: dict = {_r.id: float(_s) for _r, _s in _ann_pairs}

        _authority_pairs: list = []
        _live_auth_ids: set = set()
        if os.environ.get("IAI_MCP_EXACT_AUTHORITY_OFF") != "1":
            try:
                # build_if_cold=False: a cold matrix kicks a background build
                # and this recall proceeds authority-degraded — index
                # maintenance never sits on the awake recall path.
                _authority_pairs = store.exact_top_k(
                    _cue_vec, k=10, build_if_cold=False,
                )
                if _authority_pairs:
                    _auth_id_strs = [str(_rid) for _rid, _s in _authority_pairs]
                    with store.db.ro_conn() as _conn:
                        _live_rows = _conn.execute(
                            "SELECT id FROM records WHERE id IN (%s)"
                            " AND tombstoned_at IS NULL"
                            % ",".join("?" * len(_auth_id_strs)),
                            _auth_id_strs,
                        ).fetchall()
                    _live_auth_ids = {str(_row[0]) for _row in _live_rows}
                    _authority_pairs = [
                        (_rid, _s)
                        for _rid, _s in _authority_pairs
                        if str(_rid) in _live_auth_ids
                    ]
                _auth_new = [
                    _rid for _rid, _s in _authority_pairs
                    if _rid not in _candidate_recs
                ]
                if _auth_new:
                    for _arid, _arec in store.get_batch(_auth_new).items():
                        _candidate_recs[_arid] = _arec
            except Exception as _ea_exc:  # noqa: BLE001 -- a broken authority
                # must never break the degraded tier.
                logger.debug("crisis_degraded_authority_failed: %s", _ea_exc)
                _authority_pairs = []
                _live_auth_ids = set()

        # Merge: authority hits head-ranked first (deduped by id, in
        # authority score order), then ANN pairs by score descending. The
        # mode filter applies to every candidate -- authority presence is
        # never license to resurrect a mode-excluded record class.
        _ordered_ids: list = []
        _seen_ids: set = set()
        for _rid, _score in _authority_pairs:
            if _rid in _seen_ids or _rid not in _candidate_recs:
                continue
            _seen_ids.add(_rid)
            _ordered_ids.append((_rid, float(_score)))
        _ann_sorted = sorted(_ann_pairs, key=lambda _pair: _pair[1], reverse=True)
        for _rec, _score in _ann_sorted:
            if _rec.id in _seen_ids:
                continue
            _seen_ids.add(_rec.id)
            _ordered_ids.append((_rec.id, float(_score)))

        _hits_json: list = []
        for _rid, _score in _ordered_ids:
            if len(_hits_json) >= 10:
                break
            _rec = _candidate_recs.get(_rid)
            if _rec is None:
                continue
            try:
                if not _passes_mode_filter(_rec, cue_mode):
                    continue
                if is_excludable_noise(_rec):
                    continue
            except Exception as _filter_exc:  # noqa: BLE001 -- fail toward leak: a
                # broken predicate must serve the candidate, never empty this tier.
                logger.debug("crisis_degraded_filter_failed: %s", _filter_exc)
            # Per-hit build + serialize: one hit that fails to assemble or
            # serialize is skipped, never collapsing the whole response to
            # the last-resort empty.
            try:
                _session_id = None
                if _rec.provenance:
                    _session_id = _rec.provenance[0].get("session_id")
                _captured_at = _rec.created_at.isoformat() if _rec.created_at else None
                _hit = MemoryHit(
                    record_id=_rid,
                    score=_score,
                    reason="crisis_degraded_direct",
                    literal_surface=_rec.literal_surface or "",
                    adjacent_suggestions=[],
                    session_id=_session_id,
                    captured_at=_captured_at,
                    epistemic_status=_rec.epistemic_status,
                    salience_level=_rec.salience_level,
                )
                _hits_json.append(_hit_to_json(_hit))
            except Exception as _hit_exc:  # noqa: BLE001 -- skip the bad hit,
                # keep the rest of the degraded response.
                logger.debug("crisis_degraded_hit_skipped: %s", _hit_exc)
                continue

        return {
            "hits": _hits_json,
            "anti_hits": [],
            "activation_trace": [],
            "budget_used": 0,
            "cue_mode": cue_mode,
            "_degraded": True,
            "_reason": "daemon_consolidation_stuck",
        }
    except (EmbedderConfigError, EmbedIdentityMismatch):
        # An embedder-selection refusal is misconfiguration, not a broken
        # tier — serving an empty answer would hide it behind a shrug.
        raise
    except Exception as exc:  # noqa: BLE001 -- a broken degraded tier must
        # never escape as an exception; last-resort empty response only.
        logger.warning("crisis_degraded_recall_failed: %s", exc)
        return _crisis_degraded_last_resort()


def _incident_edges_warm(
    store: "MemoryStore", ids: list, top_k: "int | None" = 5,
) -> dict:
    """Incident edges served from the in-process warm graph's RAM adjacency.

    The store implementation runs `src IN (...) OR dst IN (...)` over the
    whole edges table per recall hop — an engine scan the warm graph already
    holds in memory. Edge weights lag until the next bundle refresh, the same
    bounded staleness the bundle's centrality carries. Falls back to the
    store when no warm bundle exists (cold boot, tests without a build).
    Ordering and shape mirror store.incident_edges exactly.
    """
    from iai_mcp.store._store import _is_canonical_uuid_str

    memo = getattr(store, "_warm_graph_bundle", None)
    graph = memo[0][0] if memo is not None else None
    adj = getattr(graph, "_adj", None) if graph is not None else None
    if not adj:
        return store.incident_edges(ids, top_k=top_k)
    result: dict = {}
    for rid in ids:
        nbrs = adj.get(str(rid))
        if not nbrs:
            result[rid] = []
            continue
        try:
            items = list(nbrs.items())
        except RuntimeError:  # concurrent sync-hook mutation — one re-snapshot
            items = list(nbrs.items())
        # str-keyed rows first (skip a UUID() construction per neighbor);
        # canonical labels sort identically raw vs str(UUID(label)) — every
        # _adj key is str(UUID_obj) by construction, so the raw-label sort
        # matches the canonicalized sort exactly for every reachable key.
        str_rows = [
            (nbr_label, str(attrs.get("edge_type", "hebbian")), float(attrs.get("weight", 1.0)))
            for nbr_label, attrs in items
            if _is_canonical_uuid_str(nbr_label)
        ]
        str_rows.sort(key=lambda t: (-t[2], t[0], t[1]))
        survivors = str_rows[:top_k] if top_k is not None else str_rows
        result[rid] = [(UUID(label), et, wt) for (label, et, wt) in survivors]
    return result


class _ResidentHitView:
    """Reconstructs the shape the hydrate block expects from a cached
    `_ResidentFields` entry plus the embedding row `published_view()`
    resolves for it -- used ONLY for ids the resident-cache split below
    already proved were hydrated by a prior call, so literal_surface is
    never decrypted a second time for the same id."""

    __slots__ = (
        "id", "embedding", "literal_surface", "aaak_index", "created_at",
        "stability", "tier", "tags", "language", "community_id",
        "centrality", "valence", "salience_level",
    )

    def __init__(self, node_id: UUID, fields, embedding) -> None:
        self.id = node_id
        # An ndarray row from published_view(), never a list and never
        # None -- callers using the `_rec.embedding or []` idiom raise on
        # array truthiness; the ephemeral-graph build below branches on
        # `is not None` instead.
        self.embedding = embedding
        self.literal_surface = fields.literal_surface
        self.aaak_index = fields.aaak_index
        self.created_at = fields.created_at
        self.stability = fields.stability
        self.tier = fields.tier
        self.tags = list(fields.tags)
        self.language = fields.language
        self.community_id = fields.community_id
        self.centrality = fields.centrality
        self.valence = fields.valence
        self.salience_level = fields.salience_level


def _resident_split(handle, ids: list) -> "tuple[list, list]":
    """Bulk membership split against the handle's resident-candidate cache:
    ids already hydrated by a prior call skip a fresh decrypt; ids never
    seen (or since evicted by a write) still fetch through
    store.get_batch exactly as before."""
    resident: list = []
    miss: list = []
    for _rid in ids:
        if handle.resident.get(_rid) is not None:
            resident.append(_rid)
        else:
            miss.append(_rid)
    return resident, miss


def _resident_hit_views(handle, resident_ids: list) -> "tuple[dict, list]":
    """Resolve resident-hit candidate views for `resident_ids` against the
    handle's resident-candidate cache, sourcing embeddings and pending
    flags from `hit_view_source()`'s single-lock (matrix, slot_map,
    pending) triple -- called only when there are resident hits to
    resolve, avoiding an unnecessary export on a miss-only batch, and
    guaranteed aligned to one committed buffer even under a concurrent
    `snapshot()`. An id present in the cache but absent from the
    published slot_map (fed this call, not yet drained) is returned in
    `miss`, as is any id whose cache entry was evicted between the split
    and this resolve, and as is any id the pending flag marks
    `embedding_pending` -- that slot's matrix row is `_build()`'s
    fabricated `np.zeros(dim)` fill, never a real embedding, so a
    pending id is always routed to a store re-fetch instead of being
    served a zero vector as though it were scored content."""
    views: dict = {}
    miss: list = []
    if not resident_ids:
        return views, miss
    matrix, slot_map, pending_flags = handle.hit_view_source()
    for node_id in resident_ids:
        fields = handle.resident.get(node_id)
        slot = slot_map.get(node_id.int) if fields is not None else None
        if fields is None or slot is None or pending_flags.get(node_id.int, False):
            miss.append(node_id)
            continue
        views[node_id] = _ResidentHitView(node_id, fields, matrix[slot])
    return views, miss


def _resident_feed(handle, fetched: dict) -> None:
    """Populate the resident-candidate cache from freshly hydrated rank-view
    records and forward the same records to the Rust index's pending
    queue -- the only place new content enters either structure, so a
    later residency check never sees an id the index handle was not also
    fed."""
    for _rid, _rec in fetched.items():
        handle.resident.put(_rec)
        try:
            handle.feed("upsert", _rec)
        except Exception as exc:  # noqa: BLE001 -- index feed isolation, never break recall
            logger.debug("rank_resident_feed_failed id=%s: %s", _rid, exc)


def dispatch(store: MemoryStore, method: str, params: dict) -> dict:
    global _last_injection_embedding, _last_injection_ids, _arousal_state
    global _topology_cache, _topology_cache_at, _topology_cache_key
    ensure_profile_hydrated(store)
    if method == "memory_recall":
        _recall_t0 = _time.perf_counter()
        # Stamp the foreground-activity beacon so polite background loops
        # (the deferred-capture drain and friends) yield the shared writer
        # connection and the GIL to this live read.
        try:
            from iai_mcp.concurrency import foreground_touch as _fg_touch
            _fg_touch()
        except Exception:  # noqa: BLE001 -- the beacon is advisory
            pass
        # Opt-in phase trace (IAI_MCP_RECALL_TRACE=1): cumulative
        # milliseconds-since-dispatch at each recall phase boundary, returned
        # as `_recall_trace_ms` so an operator can attribute a slow recall to
        # its exact phase without a profiler attached.
        _trace_spans: "list | None" = (
            [] if os.environ.get("IAI_MCP_RECALL_TRACE") == "1" else None
        )

        def _trace_mark(_name: str) -> None:
            if _trace_spans is not None:
                _trace_spans.append(
                    (_name, round((_time.perf_counter() - _recall_t0) * 1000.0, 1))
                )

        # crisis_mode honest-degrade: when consolidation is stuck (the
        # scheduler is looping a deferred step and cannot advance), the warm
        # recall path serves stale schema-dominated results. Honour the
        # always-available invariant by serving recall through the
        # bypass-safe tier (ANN + exact-cosine authority, both
        # consolidation-independent) rather than an unconditional empty
        # response -- consolidation health must never zero recall. The
        # client is still told via `_degraded` to prefer bank-recall for a
        # non-degraded answer.
        # The dispatch stays OUTSIDE the guard's try: the broad except is
        # for a failing crisis-state read only, and folding the tier call
        # into it would swallow the tier's own fail-loud refusals.
        _crisis_active = False
        try:
            _crisis_state = _CRISIS_STATE_CACHE.get("crisis")
            if _crisis_state is None:
                from iai_mcp.lifecycle_state import load_state as _ls_load_cm
                _crisis_state = _ls_load_cm()
                _CRISIS_STATE_CACHE["crisis"] = _crisis_state
            _crisis_active = bool(_crisis_state.get("crisis_mode", False))
        except Exception as exc:  # noqa: BLE001 -- never let the guard crash recall
            logger.debug("crisis_mode load_state failed; serving warm path: %s", exc)
        _trace_mark("crisis_load")
        if _crisis_active:
            logger.warning(
                "memory_recall served degraded under crisis_mode; "
                "client should fall back to bank-recall"
            )
            return _crisis_degraded_recall(store, params)
        from iai_mcp.cue_router import _classify_cue
        cue_mode, _cue_intent, _triggered_pattern = _classify_cue(params.get("cue", ""))

        knobs_applied: dict[str, str] = {}
        _wake_depth_value = (_profile_state or {}).get("wake_depth", "minimal")
        if _wake_depth_value not in ("minimal", "standard", "deep"):
            _wake_depth_value = "minimal"
        knobs_applied["MCP-12"] = (
            f"session.py:assemble_session_start:wake_depth={_wake_depth_value}"
        )

        _arousal_budget_tokens: int = 1500
        _arousal_retrieval_params = None
        _arousal_diag: dict | None = None
        try:
            from iai_mcp.arousal_budget import (
                ArousalState as _ArousalState,
                compute_retrieval_params as _compute_retrieval_params,
                update_arousal as _update_arousal,
            )
            global _arousal_state
            if _arousal_state is None:
                _arousal_state = _ArousalState()
            _arousal_retrieval_params = _compute_retrieval_params(_arousal_state)
            _arousal_budget_tokens = _arousal_retrieval_params.budget_tokens
            _arousal_diag = {
                "level": _arousal_state.level,
                "mode": _arousal_retrieval_params.mode,
            }
        except Exception as exc:  # noqa: BLE001 -- graceful degradation
            logger.debug("arousal_budget_init_failed: %s", exc)
            _arousal_budget_tokens = 1500
            _arousal_diag = None
        _trace_mark("prelude")

        _cortex_fallback = False
        _embedder_build_degraded = False
        _structural_source: str = ""
        _authority_pairs: list = []
        # Set True only when merge_authority_hits actually folds at least one
        # authority hit into the response -- never merely because seeding
        # found candidates (the merge can still no-op on an empty
        # _auth_hits, throw, or never run at all on the cortex-fallback
        # path).
        _exact_authority_used = False
        # Reused by the pask_teachback membership guard and the trajectory-
        # coupling embedding reuse below -- pre-declared here (not just
        # inside the recall try block) because both run unconditionally,
        # including on the records_count==0 path, the cortex-fallback path,
        # and any exception before the recall try block reaches its own
        # assignment. None on every one of those paths means "no candidate-
        # set data available", which correctly forces each site's own-query/
        # get_batch fallback.
        _all_cand_ids: "list | None" = None
        _candidate_recs: "dict | None" = None
        _contr_edges: "dict | None" = None
        # Emptiness gate via the corpus-count cache (O(1) warm): a raw
        # count_rows on the lilli engine re-scans every leaf page, and this
        # gate sits on a per-call read path.
        records_count = store.active_records_count()
        _trace_mark("count")
        if records_count == 0:
            cue_embedding = params.get("cue_embedding") or [0.0] * EMBED_DIM
            resp = retrieve.recall(
                store=store,
                cue_embedding=cue_embedding,
                cue_text=params["cue"],
                session_id=params.get("session_id", "unknown"),
                budget_tokens=params.get("budget_tokens") or _arousal_budget_tokens,
                mode=cue_mode,
            )
        else:
            from iai_mcp.embed import (
                EmbedderConfigError,
                EmbedIdentityMismatch,
                embed_query,
                try_embedder_for_store,
            )
            from iai_mcp.pipeline import _crossing_consolidation_off, recall_for_response
            # State detection and the recall dispatch keep separate guards:
            # folding the dispatch into the detection except would swallow
            # the tier's fail-loud refusals (the crisis guard had the same
            # bug).
            _daemon_sleeping = False
            try:
                from iai_mcp.daemon_state import load_state as _ds_load
                _ds = _ds_load()
                _daemon_sleeping = (
                    _ds.get("current_state", "WAKE") in ("SLEEP", "DREAMING")
                )
            except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
                logger.debug("cqrs_sleep_detection_failed: %s", exc)
            _trace_mark("daemon_state")
            if _daemon_sleeping:
                try:
                    # Bounded acquire; an identity/config refusal propagates
                    # through this call, caught by the except clause below.
                    resp = _fallback_recall(
                        store, params,
                        embedder_ready=_embedder_ready_bounded(store),
                        cue_mode=cue_mode,
                        budget_tokens=params.get("budget_tokens") or _arousal_budget_tokens,
                    )
                    _cortex_fallback = True
                except (EmbedderConfigError, EmbedIdentityMismatch):
                    raise
                except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
                    logger.debug("cqrs_sleep_recall_failed; warm path: %s", exc)
            if not _cortex_fallback:
                try:
                    from iai_mcp import runtime_graph_cache as _rgc
                    from iai_mcp.graph import MemoryGraph
                    from iai_mcp.pipeline import K_CANDIDATES

                    embedder = try_embedder_for_store(
                        store, build_timeout=_BOOT_WINDOW_EMBED_BUILD_TIMEOUT_SEC,
                    )
                    _trace_mark("embed_acquire")
                    if embedder is None:
                        # BUILD-NOT-READY within the bound: never block a
                        # boot-window recall on a cold construction --
                        # EmbedIdentityMismatch/config errors still raised
                        # through try_embedder_for_store above, unswallowed.
                        raise _EmbedderBuildNotReadyDegrade()

                    # Stage profile flag read here (rather than at its
                    # original hydrate-block site below) so the structural
                    # load immediately below can be timed too.
                    _stage_profile_on = os.environ.get("IAI_MCP_STAGE_PROFILE") == "1"
                    _structural_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    assignment, rc, _cached_max_degree, _structural_source, _cached_node_degrees = _rgc.load_recall_structural(store)
                    _structural_ms = (
                        (_time.perf_counter() - _structural_t0) * 1000.0
                        if _stage_profile_on else 0.0
                    )
                    _trace_mark("structural")

                    _encode_ms: "float | None" = None
                    _encode_t0 = _time.perf_counter()
                    # One cue vector drives ANN selection, the exact-cosine
                    # authority AND the pipeline rank: a valid supplied
                    # cue_embedding replaces the server-side embed end-to-end
                    # (tool-schema contract) -- never just one stage, which
                    # would select candidates by one vector and rank by
                    # another.
                    from iai_mcp.embed import _valid_cue_vec
                    _cue_vec = _valid_cue_vec(
                        params.get("cue_embedding"), store.embed_dim,
                    )
                    if _cue_vec is not None:
                        _encode_ms = 0.0
                        _trace_mark("encode")
                    else:
                        try:
                            _cue_vec = embed_query(embedder, params["cue"])
                            _encode_ms = (_time.perf_counter() - _encode_t0) * 1000.0
                            _trace_mark("encode")
                        except Exception as _emb_exc:
                            try:
                                from iai_mcp.events import write_event, TELEMETRY_EMBED_NATIVE_FAILURE
                                write_event(
                                    store,
                                    TELEMETRY_EMBED_NATIVE_FAILURE,
                                    {"op_type": "recall_cue", "error": str(_emb_exc)},
                                    severity="critical",
                                    buffered=True,
                                )
                            except Exception:  # noqa: BLE001
                                pass
                            raise NativeError(f"recall cue encode failed: {_emb_exc}") from _emb_exc

                    # hydrate/fetch stage bucket (IAI_MCP_STAGE_PROFILE=1):
                    # splits the ANN-seed decode from the get_batch decodes
                    # below so the owner can see which fetch dominates.
                    # (_stage_profile_on read earlier, at the structural-load
                    # site, so that stage can be timed too.)
                    _hydrate_ann_ms = 0.0
                    _hydrate_getbatch_ms = 0.0

                    _hydrate_ann_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    _ann_substage_timings: "dict | None" = {} if _stage_profile_on else None
                    _ann_pairs = store.query_similar(
                        _cue_vec, k=K_CANDIDATES, decode="rank",
                        substage_timings=_ann_substage_timings,
                    )
                    if _stage_profile_on:
                        _hydrate_ann_ms += (_time.perf_counter() - _hydrate_ann_t0) * 1000.0
                    _candidate_recs: dict = {_r.id: _r for _r, _s in _ann_pairs}
                    _trace_mark("ann")

                    # ann substage split (IAI_MCP_STAGE_PROFILE=1 only): the
                    # native scan, the chunked SQL vec_label resolution and
                    # the per-row rank-view decode, plus rows fetched vs
                    # served -- the over-decode ratio (query_similar
                    # over-fetches by over_fetch_factor then trims to k).
                    if _ann_substage_timings:
                        _ann_scan_ms = float(_ann_substage_timings.get("escalation_knn_query_ms", 0.0) or 0.0)
                        _ann_inlist_ms = float(_ann_substage_timings.get("escalation_inlist_fetch_ms", 0.0) or 0.0)
                        _ann_decode_ms = float(_ann_substage_timings.get("escalation_decode_ms", 0.0) or 0.0)
                        _ann_rows_fetched = float(_ann_substage_timings.get("rows_fetched", 0.0) or 0.0)
                        _ann_rows_served = float(_ann_substage_timings.get("rows_served", 0.0) or 0.0)
                    else:
                        _ann_scan_ms = _ann_inlist_ms = _ann_decode_ms = 0.0
                        _ann_rows_fetched = _ann_rows_served = 0.0

                    # Persistent, store-resident rank index handle -- one
                    # per store, never rebuilt per call. Fed here from the
                    # ANN hydrate; the hop/rich-club stages below both feed
                    # it further and read its bounded resident-candidate
                    # cache to skip a redundant decrypt for an id a prior
                    # call already hydrated.
                    from iai_mcp.store._rank_index import rank_index_for
                    _rank_handle = rank_index_for(store)
                    _resident_feed(_rank_handle, _candidate_recs)

                    # Exact-similarity authority: a bounded exact-cosine scan
                    # that backstops the fast (approximate) index above. The
                    # scan is ~0.5 ms measured, always-on, and its ids are
                    # seeded into the candidate set now so hop-1/hop-2 spread
                    # can follow associative threads from guaranteed-correct
                    # memories. The merge that makes the authority hits
                    # unconditionally head-ranked happens later, after the
                    # graph pipeline returns.
                    _authority_pairs: list = []
                    _live_auth_ids: set = set()
                    _authority_block_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    _hgb_before_authority = _hydrate_getbatch_ms
                    if os.environ.get("IAI_MCP_EXACT_AUTHORITY_OFF") != "1":
                        try:
                            # build_if_cold=False: a cold matrix kicks a
                            # background build and this recall proceeds
                            # authority-degraded — index maintenance never
                            # sits on the awake recall path.
                            _authority_pairs = store.exact_top_k(
                                _cue_vec, k=10, build_if_cold=False,
                            )
                            _trace_mark("auth_topk")
                            if _authority_pairs:
                                # Liveness re-check against live SQL. Neither
                                # by-id resolution nor the resolved record
                                # object can prove liveness on their own: the
                                # store's get/get_batch apply no tombstone
                                # filter, and the record type carries no
                                # tombstone field to inspect. Only a plaintext
                                # id-set SQL query can prove which of these ids
                                # are still live, so a stale matrix (or an
                                # ever-missed invalidate seam) can never
                                # surface an erased record here.
                                _auth_id_strs = [str(_rid) for _rid, _s in _authority_pairs]
                                if _crossing_consolidation_off():
                                    with store.db.ro_conn() as _conn:
                                        _live_rows = _conn.execute(
                                            "SELECT id FROM records WHERE id IN (%s)"
                                            " AND tombstoned_at IS NULL"
                                            % ",".join("?" * len(_auth_id_strs)),
                                            _auth_id_strs,
                                        ).fetchall()
                                    _live_auth_ids = {str(_row[0]) for _row in _live_rows}
                                    _authority_pairs = [
                                        (_rid, _s)
                                        for _rid, _s in _authority_pairs
                                        if str(_rid) in _live_auth_ids
                                    ]
                                    _trace_mark("auth_liveness")
                                    _auth_new = [
                                        _rid for _rid, _s in _authority_pairs
                                        if _rid not in _candidate_recs
                                    ]
                                    if _auth_new:
                                        _hgb_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                                        for _arid, _arec in store.get_batch(_auth_new, decode="rank").items():
                                            _candidate_recs[_arid] = _arec
                                        if _stage_profile_on:
                                            _hydrate_getbatch_ms += (_time.perf_counter() - _hgb_t0) * 1000.0
                                else:
                                    # Liveness SELECT and get_batch share ONE
                                    # ro_conn() scope; conn=_conn below must
                                    # reference this same open connection.
                                    with store.db.ro_conn() as _conn:
                                        _live_rows = _conn.execute(
                                            "SELECT id FROM records WHERE id IN (%s)"
                                            " AND tombstoned_at IS NULL"
                                            % ",".join("?" * len(_auth_id_strs)),
                                            _auth_id_strs,
                                        ).fetchall()
                                        _live_auth_ids = {str(_row[0]) for _row in _live_rows}
                                        _authority_pairs = [
                                            (_rid, _s)
                                            for _rid, _s in _authority_pairs
                                            if str(_rid) in _live_auth_ids
                                        ]
                                        _trace_mark("auth_liveness")
                                        _auth_new = [
                                            _rid for _rid, _s in _authority_pairs
                                            if _rid not in _candidate_recs
                                        ]
                                        if _auth_new:
                                            _hgb_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                                            for _arid, _arec in store.get_batch(
                                                _auth_new, decode="rank", conn=_conn,
                                            ).items():
                                                _candidate_recs[_arid] = _arec
                                            if _stage_profile_on:
                                                _hydrate_getbatch_ms += (_time.perf_counter() - _hgb_t0) * 1000.0
                            else:
                                _trace_mark("auth_liveness")
                        except Exception as _ea_exc:  # noqa: BLE001 -- a broken
                            # authority must never break recall.
                            logger.debug("exact_authority_seed_failed: %s", _ea_exc)
                            _authority_pairs = []
                            _live_auth_ids = set()

                    if _stage_profile_on:
                        # exact_top_k + the liveness SELECT + list
                        # comprehensions only -- the nested get_batch calls
                        # above already accrue into _hydrate_getbatch_ms via
                        # their own _hgb_t0 timers, so that delta is
                        # subtracted out here to avoid double-counting.
                        _authority_scan_ms = (
                            (_time.perf_counter() - _authority_block_t0) * 1000.0
                            - (_hydrate_getbatch_ms - _hgb_before_authority)
                        )
                    else:
                        _authority_scan_ms = 0.0
                    _trace_mark("authority")
                    _hop1_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    _hop1_edges = _incident_edges_warm(store, list(_candidate_recs.keys()), top_k=5)
                    _hop1_edges_ms = (
                        (_time.perf_counter() - _hop1_t0) * 1000.0 if _stage_profile_on else 0.0
                    )
                    _trace_mark("hop1_edges")
                    _hop1_new_ids = list({
                        _nbr
                        for _nbr_list in _hop1_edges.values()
                        for (_nbr, _et, _wt) in _nbr_list
                        if _nbr not in _candidate_recs
                    })
                    if _hop1_new_ids:
                        _hop1_resident, _hop1_miss = _resident_split(_rank_handle, _hop1_new_ids)
                        _hop1_hits, _hop1_slot_miss = _resident_hit_views(_rank_handle, _hop1_resident)
                        _hop1_all_miss = _hop1_miss + _hop1_slot_miss
                        _hop1_fetched: dict = {}
                        if _hop1_all_miss:
                            _hgb_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                            _hop1_fetched = store.get_batch(_hop1_all_miss, decode="rank")
                            _resident_feed(_rank_handle, _hop1_fetched)
                            if _stage_profile_on:
                                _hydrate_getbatch_ms += (_time.perf_counter() - _hgb_t0) * 1000.0
                        # Insertion order: resident ids (cache hit or
                        # slot-miss refetch) before miss ids.
                        for _hrid in _hop1_resident:
                            if _hrid in _hop1_hits:
                                _candidate_recs[_hrid] = _hop1_hits[_hrid]
                            elif _hrid in _hop1_fetched:
                                _candidate_recs[_hrid] = _hop1_fetched[_hrid]
                        for _hrid in _hop1_miss:
                            if _hrid in _hop1_fetched:
                                _candidate_recs[_hrid] = _hop1_fetched[_hrid]
                    _trace_mark("hop1_fetch")

                    _hop2_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    _hop2_edges = _incident_edges_warm(store, _hop1_new_ids, top_k=5) if _hop1_new_ids else {}
                    _hop2_edges_ms = (
                        (_time.perf_counter() - _hop2_t0) * 1000.0 if _stage_profile_on else 0.0
                    )
                    _trace_mark("hop2_edges")
                    _hop2_new_ids = list({
                        _nbr
                        for _nbr_list in _hop2_edges.values()
                        for (_nbr, _et, _wt) in _nbr_list
                        if _nbr not in _candidate_recs
                    })
                    if _hop2_new_ids:
                        _hop2_resident, _hop2_miss = _resident_split(_rank_handle, _hop2_new_ids)
                        _hop2_hits, _hop2_slot_miss = _resident_hit_views(_rank_handle, _hop2_resident)
                        _hop2_all_miss = _hop2_miss + _hop2_slot_miss
                        _hop2_fetched: dict = {}
                        if _hop2_all_miss:
                            _hgb_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                            _hop2_fetched = store.get_batch(_hop2_all_miss, decode="rank")
                            _resident_feed(_rank_handle, _hop2_fetched)
                            if _stage_profile_on:
                                _hydrate_getbatch_ms += (_time.perf_counter() - _hgb_t0) * 1000.0
                        # Insertion order: resident ids (cache hit or
                        # slot-miss refetch) before miss ids.
                        for _hrid2 in _hop2_resident:
                            if _hrid2 in _hop2_hits:
                                _candidate_recs[_hrid2] = _hop2_hits[_hrid2]
                            elif _hrid2 in _hop2_fetched:
                                _candidate_recs[_hrid2] = _hop2_fetched[_hrid2]
                        for _hrid2 in _hop2_miss:
                            if _hrid2 in _hop2_fetched:
                                _candidate_recs[_hrid2] = _hop2_fetched[_hrid2]
                    _trace_mark("hop2_fetch")

                    _RC_CAP = 50
                    _rc_cap = (rc or [])[:_RC_CAP]
                    _rc_new_ids = [_rid for _rid in _rc_cap if _rid not in _candidate_recs]
                    _rc_resident: list = []
                    _rc_hits: dict = {}
                    _rc_miss: list = []
                    if _rc_new_ids:
                        _rc_resident, _rc_miss = _resident_split(_rank_handle, _rc_new_ids)
                        _rc_hits, _rc_slot_miss = _resident_hit_views(_rank_handle, _rc_resident)
                        _rc_miss = _rc_miss + _rc_slot_miss
                    _rc_fetched: dict = {}
                    if _rc_miss:
                        _hgb_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                        _rc_fetched = store.get_batch(_rc_miss, decode="rank")
                        _resident_feed(_rank_handle, _rc_fetched)
                        if _stage_profile_on:
                            _hydrate_getbatch_ms += (_time.perf_counter() - _hgb_t0) * 1000.0
                    # Insertion order: resident ids (cache hit or
                    # slot-miss refetch) before miss ids.
                    for _rcrid in _rc_resident:
                        if _rcrid in _rc_hits:
                            _candidate_recs[_rcrid] = _rc_hits[_rcrid]
                        elif _rcrid in _rc_fetched:
                            _candidate_recs[_rcrid] = _rc_fetched[_rcrid]
                    for _rcrid in _rc_miss:
                        if _rcrid not in _rc_resident and _rcrid in _rc_fetched:
                            _candidate_recs[_rcrid] = _rc_fetched[_rcrid]

                    # Repeat-seen candidate-id overlap (IAI_MCP_STAGE_PROFILE=1
                    # only): the fraction of this call's candidate ids already
                    # resident from the store's prior call -- the exact
                    # quantity fetch-avoidance would monetize. Read-only
                    # against _candidate_recs; the prior-ids attribute is
                    # REPLACED each call (bounded to one generation), never
                    # accumulated.
                    _candidate_overlap_fraction: "float | None" = None
                    if _stage_profile_on:
                        _prior_candidate_ids = getattr(store, "_layer1_prior_candidate_ids", None)
                        _current_candidate_ids = set(_candidate_recs.keys())
                        if _prior_candidate_ids:
                            _candidate_overlap_fraction = (
                                len(_current_candidate_ids & _prior_candidate_ids)
                                / len(_current_candidate_ids)
                                if _current_candidate_ids else 0.0
                            )
                        else:
                            _candidate_overlap_fraction = 0.0
                        try:
                            store._layer1_prior_candidate_ids = _current_candidate_ids
                        except AttributeError:
                            pass

                    # Persistent Rust index snapshot: the handle is one per
                    # store, never rebuilt per call, so a second (and every
                    # later) recall never re-triggers the full Python-side
                    # rebuild in _RankIndexHandle._build -- only the Rust
                    # engine's own generation-tagged drain of whatever this
                    # call's _resident_feed calls queued.
                    _hops_snapshot_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    try:
                        _rank_handle.snapshot()
                    except Exception as exc:  # noqa: BLE001 -- a broken index snapshot degrades to Python-only scoring, never breaks recall
                        logger.debug("rank_index_snapshot_failed: %s", exc)
                    _hops_snapshot_ms = (
                        (_time.perf_counter() - _hops_snapshot_t0) * 1000.0
                        if _stage_profile_on else 0.0
                    )

                    _trace_mark("hops")
                    _ge_populate_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    graph = MemoryGraph()
                    for _rec in _candidate_recs.values():
                        # A resident hit's `.embedding` is an ndarray
                        # (published_view()'s matrix row); the `or []` idiom
                        # raises on multi-element array truthiness, so the
                        # empty case is checked with `is not None` instead.
                        _rec_embedding = (
                            _rec.embedding if _rec.embedding is not None else []
                        )
                        graph.add_node(
                            _rec.id,
                            community_id=getattr(_rec, "community_id", None),
                            embedding=_rec_embedding,
                        )
                        graph.set_node_payload(_rec.id, {
                            "embedding": _rec_embedding,
                            "surface": _rec.literal_surface or "",
                            "centrality": float(getattr(_rec, "centrality", 0.0) or 0.0),
                            "tier": _rec.tier or "episodic",
                            "tags": list(_rec.tags or []),
                            "language": _rec.language or "en",
                            "aaak_index": str(getattr(_rec, "aaak_index", "") or ""),
                            "created_at": str(getattr(_rec, "created_at", "") or ""),
                            "stability": float(getattr(_rec, "stability", 0.5) or 0.5),
                            "valence": float(getattr(_rec, "valence", 0.0) or 0.0),
                        })
                    for _qid, _nbr_list in _hop1_edges.items():
                        for (_nbr, _et, _wt) in _nbr_list:
                            if _nbr in _candidate_recs:
                                try:
                                    graph.add_edge(_qid, _nbr, weight=_wt, edge_type=_et)
                                except Exception:  # noqa: BLE001 — edge add fail-safe
                                    pass
                    for _qid2, _nbr_list2 in _hop2_edges.items():
                        for (_nbr2, _et2, _wt2) in _nbr_list2:
                            if _nbr2 in _candidate_recs:
                                try:
                                    graph.add_edge(_qid2, _nbr2, weight=_wt2, edge_type=_et2)
                                except Exception:  # noqa: BLE001 — edge add fail-safe
                                    pass
                    _ge_populate_ms = (
                        (_time.perf_counter() - _ge_populate_t0) * 1000.0
                        if _stage_profile_on else 0.0
                    )

                    # The hebbian degree-map traversal and the contradicts
                    # traversal both run over the identical final candidate
                    # set, differing only in which edge type they keep. Fetch
                    # both types in one call and split the result in Python —
                    # halves the edge-materialization volume on this pass
                    # without changing either consumer's edge set.
                    _HEBB_TRAVERSAL_CAP = 50
                    _all_cand_ids = list(_candidate_recs.keys())
                    _paired_edges: "dict | None" = None
                    _paired_fetch_failed = False
                    _ge_incident_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    try:
                        _paired_edges = store.incident_edges(
                            _all_cand_ids,
                            edge_types=["hebbian", "contradicts"],
                            top_k=None,
                            neighbor_keys_as_str=True,
                        )
                    except Exception as _pf_exc:  # noqa: BLE001 — degrade gracefully
                        logger.debug("layer1_paired_edge_fetch_failed: %s", _pf_exc)
                        _paired_fetch_failed = True
                    _ge_incident_ms = (
                        (_time.perf_counter() - _ge_incident_t0) * 1000.0
                        if _stage_profile_on else 0.0
                    )
                    _ge_split_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    _ge_contr_fetch_ms = 0.0

                    # Single inline bucketed pass over the fetched paired
                    # edges — the hebbian and contradicts consumers below
                    # each read their own pre-split dict instead of two
                    # separate comprehensions re-scanning the same result.
                    _hebb_split: dict = {}
                    _contr_edges: dict = {}
                    if not _paired_fetch_failed:
                        for _q, _lst in _paired_edges.items():
                            _h_bucket: list = []
                            _c_bucket: list = []
                            for _t in _lst:
                                if _t[1] == "hebbian":
                                    _h_bucket.append(_t)
                                elif _t[1] == "contradicts":
                                    _c_bucket.append(_t)
                            _hebb_split[_q] = _h_bucket
                            _contr_edges[_q] = _c_bucket

                    try:
                        if _paired_fetch_failed:
                            raise RuntimeError("paired edge fetch unavailable")
                        # Per-node edge budget for the hebbian traversal — bounds
                        # the fan-out for latency without clamping the ranking degree.
                        # A hub with true degree > _HEBB_TRAVERSAL_CAP returns a
                        # capped edge list here but its REAL degree still feeds
                        # deg_norm (read from the cached per-node map below).
                        #
                        # Warm path: bound the traversal (cheap) and read the true
                        # per-node degree from the cached map so an over-cap hub
                        # keeps its real degree (deg_norm numerator unchanged vs
                        # the unbounded pass).
                        #
                        # Cold path (empty cache — e.g. immediately after a cache
                        # version bump, before the daemon rebuilds): the map is
                        # unavailable, so len(traversal) IS the ranking degree.
                        # A bounded traversal would flatten every hub with true
                        # degree >= the cap to the same value and corrupt hub
                        # ranking on the first recall. Keep the degree-count
                        # split UNBOUNDED on the cold path so len() is the true
                        # degree; the bound is a warm-path-only latency
                        # optimization and pays off only when the map exists.
                        if _cached_node_degrees:
                            _global_edges_hebb = {
                                _q: sorted(_lst, key=lambda _t: (-_t[2], str(_t[0]), _t[1]))[:_HEBB_TRAVERSAL_CAP]
                                for _q, _lst in _hebb_split.items()
                            }
                            graph._global_degree = {
                                str(_cid): _cached_node_degrees.get(_cid, len(_nbrs))
                                for _cid, _nbrs in _global_edges_hebb.items()
                            }
                        else:
                            _global_edges_hebb = _hebb_split  # cold path: true unbounded degree count
                            # Hebbian-only ON PURPOSE: a node whose only edge
                            # is contradicts must not gain rank from it — on a
                            # small candidate set that degree alone lifts an
                            # irrelevant contradicted record into hits, which
                            # both pollutes recall and starves the anti-hit
                            # channel (it only flags non-hits).
                            graph._global_degree = {
                                str(_cid): len(_nbrs)
                                for _cid, _nbrs in _global_edges_hebb.items()
                            }
                        if _cached_max_degree > 0:
                            graph._max_degree = int(_cached_max_degree)
                        else:
                            _local_max = max(graph._global_degree.values(), default=0)
                            if _local_max > 0:
                                graph._max_degree = _local_max
                    except Exception as _gd_exc:  # noqa: BLE001 — degrade gracefully
                        logger.debug("layer1_global_degree_failed: %s", _gd_exc)

                    _tv_outgoing_l1: dict[str, list[str]] = {}
                    _tv_ts_l1: dict = {}
                    try:
                        if _paired_fetch_failed:
                            raise RuntimeError("paired edge fetch unavailable")
                        for _rec in _candidate_recs.values():
                            _ca = getattr(_rec, "created_at", None)
                            if _ca is not None:
                                _tv_ts_l1[str(_rec.id)] = _ca
                        # String-neighbour mode: _tv_outgoing_l1 needs str keys
                        # and str values; the candidate-presence check is done
                        # against the string form of candidate ids so no UUID
                        # is constructed from the neighbour string.
                        _cand_str_set = {str(_k) for _k in _candidate_recs}
                        _contr_dst_ids = []
                        for _src_id, _edges in _contr_edges.items():
                            for (_dst_s, _et, _wt) in _edges:
                                _src_s = str(_src_id)
                                _tv_outgoing_l1.setdefault(_src_s, []).append(_dst_s)
                                if _dst_s not in _cand_str_set:
                                    try:
                                        _contr_dst_ids.append(UUID(_dst_s))
                                    except (ValueError, AttributeError):
                                        pass
                        if _contr_dst_ids:
                            _ge_contr_fetch_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                            # rank decode: this fetch only ever reads .id and
                            # .created_at below — two fewer AES fields decrypted
                            # per record than the default full decode.
                            _contr_recs = store.get_batch(_contr_dst_ids, decode="rank")
                            if _stage_profile_on:
                                _ge_contr_fetch_ms += (_time.perf_counter() - _ge_contr_fetch_t0) * 1000.0
                            for _cr in _contr_recs.values():
                                _ca = getattr(_cr, "created_at", None)
                                if _ca is not None:
                                    _tv_ts_l1[str(_cr.id)] = _ca
                    except Exception as _tv_exc:  # noqa: BLE001 — degrade gracefully
                        logger.debug("layer1_tv_build_failed: %s", _tv_exc)
                        _tv_outgoing_l1, _tv_ts_l1 = {}, {}
                    _ge_split_ms = (
                        (_time.perf_counter() - _ge_split_t0) * 1000.0 - _ge_contr_fetch_ms
                        if _stage_profile_on else 0.0
                    )

                    _trace_mark("graph_edges")
                    from iai_mcp import retrieval_weight_cache as _rwc
                    _retrieval_weights = _rwc.load(store)
                    resp = recall_for_response(
                        store=store,
                        graph=graph,
                        assignment=assignment,
                        rich_club=rc,
                        embedder=embedder,
                        cue=params["cue"],
                        session_id=params.get("session_id", "unknown"),
                        budget_tokens=params.get("budget_tokens") or _arousal_budget_tokens,
                        profile_state=_profile_state,
                        mode=cue_mode,
                        knobs_applied=knobs_applied,
                        arousal_state=_arousal_diag,
                        tv_maps=(_tv_outgoing_l1, _tv_ts_l1) if _tv_ts_l1 else None,
                        trace_mark=_trace_mark,
                        cue_embedding=_cue_vec,
                        hydrate_stage_timings=(
                            {
                                "hydrate_ann": _hydrate_ann_ms,
                                "hydrate_getbatch": _hydrate_getbatch_ms,
                                "candidate_overlap_fraction": _candidate_overlap_fraction,
                                "structural": _structural_ms,
                                "authority_scan": _authority_scan_ms,
                                "hop1_edges": _hop1_edges_ms,
                                "hop2_edges": _hop2_edges_ms,
                                "ann_scan": _ann_scan_ms,
                                "ann_inlist": _ann_inlist_ms,
                                "ann_decode": _ann_decode_ms,
                                "ann_rows_fetched": _ann_rows_fetched,
                                "ann_rows_served": _ann_rows_served,
                                "ge_populate": _ge_populate_ms,
                                "ge_incident": _ge_incident_ms,
                                "ge_split": _ge_split_ms,
                                "ge_contr_fetch": _ge_contr_fetch_ms,
                                "hops_snapshot": _hops_snapshot_ms,
                            }
                            if _stage_profile_on else None
                        ),
                        # Live recall dispatch requests the hybrid Rust
                        # scorer; the pre-Rust Python reference stays the
                        # function-level default for every other caller
                        # (direct pipeline callers, tests, CLI/fallback
                        # entry points) and for a structural_weight>0.0
                        # override, so byte-for-byte behavior there is
                        # untouched. IAI_MCP_RECALL_RUST_SCORER_OFF forces
                        # the reference path even here.
                        use_rust_scorer=True,
                        retrieval_weights=_retrieval_weights,
                    )
                    resp.ann_path_used = True
                    _trace_mark("pipeline")

                    # Winner-feature read off the resident Rust index: a
                    # bulk cross-check that the salience-level rank the
                    # scoring pass used for each served hit matches what
                    # the resident index independently carries for that
                    # id -- a real, runtime-observable read of the index
                    # (not inferred from code shape), counted on the store
                    # so a test can assert it actually ran. A mismatch is
                    # logged, never fatal: this tracer proves reachability,
                    # it does not yet make the index authoritative over the
                    # scoring pass for this field.
                    if resp.hits:
                        try:
                            from iai_mcp.types import SALIENCE_LEVEL_RANK as _SALIENCE_LEVEL_RANK
                            _resident_salience = _rank_handle.salience_levels()
                            store._rank_resident_feature_reads = (
                                getattr(store, "_rank_resident_feature_reads", 0) + 1
                            )
                            for _hit in resp.hits:
                                _resident_rank = _resident_salience.get(_hit.record_id.int)
                                if _resident_rank is None:
                                    continue
                                _scored_rank = _SALIENCE_LEVEL_RANK.get(_hit.salience_level, 0)
                                if _resident_rank != _scored_rank:
                                    logger.debug(
                                        "rank_index_winner_feature_mismatch id=%s "
                                        "resident=%s scored=%s",
                                        _hit.record_id, _resident_rank, _scored_rank,
                                    )
                        except Exception as exc:  # noqa: BLE001 -- a broken cross-check must never break recall
                            logger.debug("rank_index_winner_feature_read_failed: %s", exc)

                    # Authority merge: union the exact-similarity hits found
                    # above (head, exact-cos order) with the graph pipeline's
                    # associative hits (tail, existing rank order) and re-pack
                    # the token budget over the union. Authority hits ARE
                    # final hits, so each one gets its real decrypted surface
                    # here rather than any deferred/candidate-only surface.
                    if _authority_pairs:
                        try:
                            from iai_mcp.pipeline import merge_authority_hits
                            from iai_mcp.types import MemoryHit

                            _auth_new_ids = [
                                _rid for _rid, _s in _authority_pairs
                                if str(_rid) in _live_auth_ids
                            ]
                            _auth_full_recs = (
                                store.get_batch(_auth_new_ids) if _auth_new_ids else {}
                            )
                            _auth_hits = []
                            for _rid, _acos in _authority_pairs:
                                if str(_rid) not in _live_auth_ids:
                                    # not proven live by the id-set liveness
                                    # query -- must never surface as a hit
                                    continue
                                _arec = _auth_full_recs.get(_rid)
                                if _arec is None:
                                    # unresolvable (bounded index staleness);
                                    # never fabricate a hit for it
                                    continue
                                if not _passes_mode_filter(_arec, cue_mode):
                                    # The authority guarantees presence of real
                                    # memories, never resurrection of a record
                                    # class the active recall mode deliberately
                                    # excludes (e.g. schema/meta records under a
                                    # verbatim cue).
                                    continue
                                _auth_hits.append(MemoryHit(
                                    record_id=_rid,
                                    score=float(_acos),
                                    reason="exact-cosine",
                                    literal_surface=_arec.literal_surface or "",
                                    adjacent_suggestions=[],
                                    session_id=(_arec.provenance or [{}])[0].get("session_id"),
                                    captured_at=(
                                        _arec.created_at.isoformat()
                                        if _arec.created_at else None
                                    ),
                                    community_id=getattr(_arec, "community_id", None),
                                    epistemic_status=_arec.epistemic_status,
                                    salience_level=_arec.salience_level,
                                ))
                            if _auth_hits:
                                # This authority merge is unconditional by design: exact_top_k
                                # (k=10, build_if_cold=False) is measured ~0.5ms, so there is no
                                # latency case for gating it. The confidence signal drives ONLY
                                # the pre-rank widen in pipeline.py (see the conf_escalate
                                # branch in _recall_core), never this merge.
                                _auth_budget = params.get("budget_tokens") or _arousal_budget_tokens
                                resp.hits, resp.budget_used = merge_authority_hits(
                                    resp.hits, _auth_hits, _auth_budget,
                                )
                                _exact_authority_used = True

                                # The authority guarantees INCLUSION in the
                                # response (no false negatives), never a frozen
                                # ORDER: temporal-validity downweight (fresh
                                # outranks stale/contradicted) is a correctness
                                # signal and must still apply across the merged
                                # union, including the authority head. Apply it
                                # here -- the freshly-built authority hits never
                                # went through it -- then re-sort by score.
                                # Sorting only ever reorders; merge_authority_hits
                                # already fixed which hits are present and the
                                # token budget, so no hit can be dropped here.
                                from iai_mcp.retrieve import (
                                    apply_stale_downweight as _apply_stale_downweight,
                                    derive_temporal_validity as _derive_temporal_validity,
                                )
                                _derive_temporal_validity(
                                    None, resp.hits,
                                    outgoing=_tv_outgoing_l1, ts_by_id=_tv_ts_l1,
                                )
                                _apply_stale_downweight(
                                    resp.hits, cue_intent=_cue_intent,
                                )
                                from iai_mcp.retrieve import (
                                    sort_served_hits as _sort_served_hits,
                                )
                                _sort_served_hits(resp.hits)
                        except Exception as _em_exc:  # noqa: BLE001 -- a broken
                            # merge must never break recall; degrade to the
                            # pipeline-only hits already computed above.
                            logger.debug("exact_authority_merge_failed: %s", _em_exc)

                    _trace_mark("merge")
                    try:
                        from iai_mcp.events import emit_best_effort, TELEMETRY_RECALL_SOURCE
                        _du_data = {"source": "daemon"}
                        if _encode_ms is not None:
                            _du_data["encode_ms"] = round(_encode_ms, 2)
                        emit_best_effort(
                            store,
                            TELEMETRY_RECALL_SOURCE,
                            _du_data,
                            severity="info",
                            session_id=params.get("session_id", "unknown"),
                        )
                    except Exception:  # noqa: BLE001 -- telemetry must never break recall
                        pass
                except NativeError:
                    raise
                except (EmbedderConfigError, EmbedIdentityMismatch):
                    # An embedder-selection refusal (foreign vector space,
                    # misconfigured model, mismatched vector identity) must
                    # surface — degrading to a zero cue vector would
                    # silently serve garbage recall.
                    raise
                except _EmbedderBuildNotReadyDegrade:
                    # Correctness backstop, not an SLA path: the boot-window
                    # embedder build was not ready within the bound -- Hippo
                    # still answers, degraded, rather than blocking.
                    logger.warning(
                        "recall_embedder_build_not_ready; degrading boot-window "
                        "recall within %.2fs bound",
                        _BOOT_WINDOW_EMBED_BUILD_TIMEOUT_SEC,
                    )
                    try:
                        if not _claim_check_active.get():
                            _update_arousal(_arousal_state, "error")
                    except Exception:  # noqa: BLE001 -- arousal update fail-safe
                        pass
                    # The bounded acquire ABOVE (embed_acquire) already proved
                    # no embedder is available within the bound -- do not
                    # re-acquire here, that would waste a second full bound on
                    # an already-degraded path. A re-embed fallback would
                    # re-enter the same unbounded construction wait, turning
                    # this "bounded" backstop into an unbounded one that
                    # tracks whatever the concurrent build costs.
                    resp = _fallback_recall(
                        store, params,
                        embedder_ready=False,
                        cue_mode=cue_mode,
                        budget_tokens=params.get("budget_tokens") or _arousal_budget_tokens,
                    )
                    _embedder_build_degraded = True
                except Exception as exc:  # noqa: BLE001 -- soft availability fallback
                    logger.warning("recall_pipeline_fallback: %s", exc)
                    try:
                        if not _claim_check_active.get():
                            _update_arousal(_arousal_state, "error")
                    except Exception:  # noqa: BLE001 -- arousal update fail-safe
                        pass
                    # Bounded acquire; an identity/config refusal from this
                    # acquire propagates out of this handler, not re-caught.
                    resp = _fallback_recall(
                        store, params,
                        embedder_ready=_embedder_ready_bounded(store),
                        cue_mode=cue_mode,
                        budget_tokens=params.get("budget_tokens") or _arousal_budget_tokens,
                    )
        try:
            from iai_mcp.core._serving_filter import exclude_serving_noise
            resp.hits = exclude_serving_noise(store, resp.hits)
            resp.anti_hits = exclude_serving_noise(store, resp.anti_hits)
        except Exception as exc:  # noqa: BLE001 -- a filter bug must never
            # break recall; degrade to unfiltered hits.
            logger.debug("serving_noise_filter_failed: %s", exc)

        try:
            if not _claim_check_active.get():
                # Must read resp.hits AFTER the noise filter above -- an
                # all-noise match set must report a miss, not a success.
                _arousal_event = "recall_success" if resp.hits else "recall_failed"
                _update_arousal(_arousal_state, _arousal_event)
        except Exception:  # noqa: BLE001 -- arousal update fail-safe
            pass

        response = {
            "hits": [_hit_to_json(h) for h in resp.hits],
            "anti_hits": [_hit_to_json(h) for h in resp.anti_hits],
            "activation_trace": [str(x) for x in resp.activation_trace],
            "budget_used": resp.budget_used,
            "cue_mode": resp.cue_mode,
            "patterns_observed": list(resp.patterns_observed or []),
            "hints": list(resp.hints or []),
            "_knobs_applied": knobs_applied,
            "ann_path_used": getattr(resp, "ann_path_used", False),
            "exact_authority_used": _exact_authority_used,
        }
        if _cortex_fallback:
            response["_source"] = "cortex-fallback"
        if not _cortex_fallback and _structural_source == "cold_degrade":
            response["_source"] = "cold-structural-degrade"
        if _embedder_build_degraded:
            response["_source"] = "embedder-build-degrade"
        # Additive: distinguishes a full-quality structural read (normal,
        # overlay) from a fast degraded one (last_good, cold_degrade) that
        # the _source markers above do not fully cover -- last_good carries
        # no _source of its own (full hits, degraded rank) and would
        # otherwise be indistinguishable from a real full-quality answer.
        if _structural_source:
            response["_structural_source"] = _structural_source
        if _trace_spans is not None:
            _trace_mark("respond")
            response["_recall_trace_ms"] = list(_trace_spans)
        if resp.stage_timings:
            response["_stage_timings"] = dict(resp.stage_timings)
        try:
            _recall_ms = (_time.perf_counter() - _recall_t0) * 1000
            response["_recall_latency_ms"] = round(_recall_ms, 1)
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            logger.debug("recall_latency_measure_failed: %s", exc)
        # Every agent-initiated search leaves a countable trace with its
        # payload weight — the denominator of the anticipation economy.
        try:
            if not _claim_check_active.get():
                from iai_mcp.events import write_event as _we
                _hits_list = response.get("hits") or []
                _resp_chars = sum(
                    len(str(h.get("literal_surface") or "")) for h in _hits_list
                ) + 200 * max(len(_hits_list), 1)
                _we(
                    store,
                    "recall_dispatched",
                    {"hits": len(_hits_list), "resp_chars": int(_resp_chars)},
                    severity="info",
                    session_id=params.get("session_id", "-"),
                    buffered=True,
                )
        except Exception as exc:  # noqa: BLE001 -- telemetry MUST NOT break recall
            logger.debug("recall_dispatched_emit_failed: %s", exc)
        try:
            from iai_mcp.curiosity import get_pending_questions_cached
            _qs = get_pending_questions_cached(store, limit=2)
            if _qs:
                response["curiosity_signals"] = _qs
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            logger.debug("curiosity_signals_failed: %s", exc)
        try:
            if not _claim_check_active.get():
                _reinforce_ids = [hit.record_id for hit in resp.hits]
                store.queue_reinforce(_reinforce_ids)
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            logger.debug("labile_write_failed: %s", exc)
        try:
            if not _claim_check_active.get():
                from iai_mcp.retrieve import (
                    WAKE_COACTIVATION_MIN_SCORE,
                    potentiate_coactivation,
                )
                _wire_ids = [
                    hit.record_id
                    for hit in resp.hits
                    if float(getattr(hit, "score", 0.0) or 0.0)
                    >= WAKE_COACTIVATION_MIN_SCORE
                ]
                potentiate_coactivation(store, _wire_ids)
        except Exception as exc:  # noqa: BLE001 -- plasticity MUST NOT break recall
            logger.debug("coactivation_potentiate_failed: %s", exc)
        _inject_sleep_suggestion(
            response,
            cue=params.get("cue", ""),
            language=params.get("language", "en"),
        )
        if not _claim_check_active.get():
            _inject_overnight_digest(response, store=store)
        if not _claim_check_active.get():
            _first_turn_recall_hook(response, params=params, store=store)
        try:
            from iai_mcp.response_decorator import apply_profile
            apply_profile(
                response, _profile_state,
                probe_active=task_support_probe_active(),
            )
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            logger.debug("apply_profile_failed: %s", exc)
        try:
            from iai_mcp.daemon_config import _load_pask_config
            from iai_mcp.events import write_event
            from iai_mcp.pask_teachback import verify_hit_set
            from iai_mcp.pipeline import _crossing_consolidation_off
            pask_cfg = _load_pask_config()
            if pask_cfg.enabled:
                hit_ids = [
                    h.record_id if hasattr(h, "record_id") else h.get("record_id")
                    for h in resp.hits
                ]
                hit_ids = [h for h in hit_ids if h is not None]
                if _crossing_consolidation_off():
                    teachback = verify_hit_set(store, hit_ids)
                else:
                    # Reuse _paired_edges' already-fetched contradicts subset
                    # -- ONLY when every hit_id is a member of
                    # _all_cand_ids, the frozen candidate set _paired_edges
                    # was fetched against. pipeline.py builds its own
                    # candidate pool independently of this dispatch-level
                    # fetch (lex-fusion ids, multi-seed-widened ids) -- a
                    # served hit can therefore be sourced outside
                    # _all_cand_ids, in which case the guard falls back to
                    # verify_hit_set's own exact query so no served-hit
                    # contradiction is dropped.
                    _contradicts_arg = None
                    if (
                        _all_cand_ids is not None
                        and _contr_edges is not None
                        and set(hit_ids) <= set(_all_cand_ids)
                    ):
                        _contradicts_arg = _contr_edges
                    teachback = verify_hit_set(
                        store, hit_ids, contradicts_edges=_contradicts_arg,
                    )
                response["pask_teachback"] = teachback
                try:
                    if not _claim_check_active.get():
                        write_event(
                            store,
                            "pask_teachback_pass",
                            {
                                "hit_count": teachback["hit_count"],
                                "has_contradictions": teachback["has_contradictions"],
                                "contradiction_count": len(teachback["contradiction_pairs"]),
                                "dry_run_mode": pask_cfg.dry_run,
                            },
                            severity="info",
                            buffered=True,
                        )
                except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
                    logger.debug("pask_teachback_event_failed: %s", exc)
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            logger.debug("pask_teachback_failed: %s", exc)
        try:
            if resp.hits and not _claim_check_active.get():
                import numpy as _np
                from iai_mcp.pipeline import _crossing_consolidation_off
                embeddings = [h.embedding for h in resp.hits if hasattr(h, "embedding") and h.embedding]
                if not embeddings:
                    _top_hits = resp.hits[:5]
                    if _crossing_consolidation_off():
                        _emb_cache = {}
                        _emb_batch = store.get_batch([h.record_id for h in _top_hits])
                        for h in _top_hits:
                            rec = _emb_batch.get(h.record_id)
                            if rec and rec.embedding:
                                _emb_cache[h.record_id] = rec.embedding
                        embeddings = list(_emb_cache.values())
                    else:
                        # Each top-5 hit's embedding is already
                        # resident (plaintext, pre-rank) in _candidate_recs
                        # moments earlier in this same dispatch --
                        # get_batch is called only for ids ABSENT from it
                        # (escalation-sourced hits). Iterates in _top_hits
                        # order (skipping misses) so np.mean below sees the
                        # identical float32 summation order as the legacy
                        # unconditional get_batch, not just the same set.
                        _emb_cache = {}
                        _miss_ids = []
                        for h in _top_hits:
                            _cand = (
                                _candidate_recs.get(h.record_id)
                                if _candidate_recs is not None else None
                            )
                            # A resident hit's `.embedding` is an ndarray --
                            # `and` truthiness on it raises, so emptiness is
                            # checked with `len()` under an explicit
                            # `is not None` guard instead.
                            _cand_embedding = (
                                getattr(_cand, "embedding", None)
                                if _cand is not None else None
                            )
                            if _cand_embedding is not None and len(_cand_embedding) > 0:
                                _emb_cache[h.record_id] = _cand_embedding
                            else:
                                _miss_ids.append(h.record_id)
                        if _miss_ids:
                            _emb_batch = store.get_batch(_miss_ids)
                            for _mid in _miss_ids:
                                rec = _emb_batch.get(_mid)
                                if rec and rec.embedding:
                                    _emb_cache[_mid] = rec.embedding
                        embeddings = [
                            _emb_cache[h.record_id] for h in _top_hits
                            if h.record_id in _emb_cache
                        ]
                if embeddings:
                    _last_injection_embedding = _np.mean(embeddings, axis=0).tolist()
                    _last_injection_ids = [str(h.record_id) for h in resp.hits[:5]]
                else:
                    _last_injection_embedding = None
                    _last_injection_ids = []
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            logger.debug("trajectory_coupling_store_failed: %s", exc)
            _last_injection_embedding = None
            _last_injection_ids = []
        if _claim_check_active.get():
            _last_injection_embedding = None
            _last_injection_ids = []
        return response

    if method == "claim_check":
        from iai_mcp.claim_check import synthesize_verdict

        claim = params.get("cue", "")
        sub_params = {
            "cue": claim,
            "session_id": params.get("session_id", "-"),
            "budget_tokens": params.get("budget_tokens"),
        }
        _guard_token = _claim_check_active.set(True)
        try:
            recall = dispatch(store, "memory_recall", sub_params)
        finally:
            _claim_check_active.reset(_guard_token)
        verdict = synthesize_verdict(recall, now=datetime.now(timezone.utc))
        return {
            "hits": recall.get("hits", []),
            "anti_hits": recall.get("anti_hits", []),
            "verdict": verdict,
            "verdict_reason": verdict.get("reason", ""),
            "_source": "claim_check",
        }

    if method == "brain_view":
        # Server side of the dashboard relay: while the daemon is alive it is
        # the single writer, so the view's verbs run HERE against the live
        # store and the HTTP process stays a thin client.
        from iai_mcp.brainview import BRAIN_VIEW_VERBS, view_for_store

        verb = str(params.get("verb") or "")
        if verb not in BRAIN_VIEW_VERBS:
            return {"status": "error", "reason": f"unknown brain verb {verb!r}"}
        kwargs = params.get("kwargs")
        if not isinstance(kwargs, dict):
            kwargs = {}
        return getattr(view_for_store(store), verb)(**kwargs)

    if method == "memory_search":
        # Scoped hybrid search: a lexical (identifier-exact) lane beside the
        # semantic one. This is the agent-facing replacement for an external
        # code-index tool — framed as hints, never as ground truth.
        query = str(params.get("query") or "").strip()
        if not query:
            return {"hits": [], "frame": "empty query"}
        try:
            k = max(1, min(int(params.get("k") or 8), 24))
        except (TypeError, ValueError):
            # A raw socket client can send any JSON type; a bad k must not
            # raise out of dispatch.
            k = 8

        # Reciprocal-rank fusion: BM25 and cosine live on incomparable
        # scales, so any score-first sort degrades hybrid to lexical-first
        # (k lexical matches evict EVERY semantic hit however strong).
        # 1/(60+rank) per lane sums naturally, so a record both lanes agree
        # on still rises to the top.
        merged: dict = {}
        try:
            for lex_rank, (rec, score) in enumerate(store.lexical_search(query, k=k)):
                merged[str(rec.id)] = {
                    "record_id": str(rec.id),
                    "surface": (rec.literal_surface or "")[:500],
                    "tier": rec.tier,
                    "lane": "lexical",
                    "score": float(score),
                    "_rrf": 1.0 / (60.0 + lex_rank),
                }
        except Exception as exc:  # noqa: BLE001 -- one lane failing must not blank the other
            logger.debug("memory_search lexical lane failed: %s", exc)
        try:
            from iai_mcp.embed import embed_query, embedder_for_store

            vec = embed_query(embedder_for_store(store), query[:512])
            for sem_rank, (rec, cos) in enumerate(store.query_similar(list(vec), k=k)):
                rid = str(rec.id)
                if rid in merged:
                    merged[rid]["lane"] = "both"
                    merged[rid]["cos"] = round(float(cos), 3)
                    merged[rid]["_rrf"] += 1.0 / (60.0 + sem_rank)
                else:
                    merged[rid] = {
                        "record_id": rid,
                        "surface": (rec.literal_surface or "")[:500],
                        "tier": rec.tier,
                        "lane": "semantic",
                        "cos": round(float(cos), 3),
                        "_rrf": 1.0 / (60.0 + sem_rank),
                    }
        except Exception as exc:  # noqa: BLE001
            logger.debug("memory_search semantic lane failed: %s", exc)

        hits = sorted(
            merged.values(),
            key=lambda h: (
                -(h.get("_rrf") or 0.0),
                -(h.get("score") or 0.0),
                -(h.get("cos") or 0.0),
                h["record_id"],
            ),
        )[:k]
        for h in hits:
            h.pop("_rrf", None)
        return {
            "hits": hits,
            "frame": (
                "hints, not ground truth — verify against sources; "
                "truncated surfaces recoverable via memory_recall"
            ),
        }

    if method == "memory_recall_structural":
        from iai_mcp import tem
        from iai_mcp.hebbian_structure import structural_similarity
        from iai_mcp.types import STRUCTURE_HV_BYTES

        structure_query: dict = params.get("structure_query") or {}
        budget_tokens = int(params.get("budget_tokens", 2000))
        max_records = int(params.get("max_records", 5000))
        if max_records < 1:
            max_records = 5000
        if max_records > 50_000:
            max_records = 50_000

        if structure_query:
            query_pairs = [
                (str(role), tem.filler_hv(str(value)))
                for role, value in structure_query.items()
            ]
            query_hv = tem.pack_pairs(query_pairs)
        else:
            query_hv = bytes(STRUCTURE_HV_BYTES)

        # The cap is pushed into the ITERATION, never applied after a
        # full-table materialization — all_records() would hold the whole
        # corpus in memory just to slice it.
        import itertools as _it

        records = list(_it.islice(
            store.iter_records(where="tombstoned_at IS NULL"), max_records,
        ))
        scored: list[tuple[float, "object"]] = []
        for rec in records:
            if not rec.structure_hv:
                continue
            sim = structural_similarity(query_hv, rec.structure_hv)
            scored.append((sim, rec))
        scored.sort(key=lambda x: x[0], reverse=True)

        hits_out: list[dict] = []
        budget_used = 0
        for sim, rec in scored:
            tokens = max(1, len(rec.literal_surface) // 4)
            if budget_used + tokens > budget_tokens and hits_out:
                break
            hits_out.append({
                "record_id": str(rec.id),
                "score": float(sim),
                "reason": f"structural similarity {sim:.3f} (D=10000 BSC Hamming)",
                "literal_surface": rec.literal_surface,
                "adjacent_suggestions": [],
            })
            budget_used += tokens

        return {
            "hits": hits_out,
            "anti_hits": [],
            "activation_trace": [],
            "budget_used": budget_used,
            "structural_query_size": len(structure_query),
        }

    if method == "memory_reinforce":
        ids = [UUID(x) for x in params["ids"]]
        session_id = params.get("session_id", "-")
        upd = retrieve.reinforce_edges(store, ids)
        try:
            retrieve.emit_retrieval_reinforced(store, session_id=session_id, ids=ids)
        except Exception as exc:  # noqa: BLE001 -- reinforce must not fail on telemetry
            logger.warning("retrieval_reinforced event write failed: %s", exc)
        return {
            "edges_boosted": upd.edges_boosted,
            "new_weights": upd.new_weights,
        }

    if method == "memory_contradict":
        cue_embedding = params.get("cue_embedding") or [0.0] * EMBED_DIM
        rec = retrieve.contradict(
            store, UUID(params["id"]), params["new_fact"], cue_embedding,
            epistemic_status=params.get("epistemic_status", "unknown"),
        )
        return {
            "original_id": str(rec.original_id),
            "new_record_id": str(rec.new_record_id),
            "edge_type": rec.edge_type,
            "ts": rec.ts.isoformat(),
        }

    if method == "memory_capture":
        from iai_mcp.capture import capture_turn
        if _last_injection_embedding:
            try:
                import numpy as _np
                from iai_mcp.embed import embedder_for_store
                from iai_mcp.events import write_event
                _emb = embedder_for_store(store)
                _cap_vec = _emb.embed(params["text"])
                _inj_vec = _np.asarray(_last_injection_embedding, dtype=_np.float32)
                _cap_arr = _np.asarray(_cap_vec, dtype=_np.float32)
                _n1 = float(_np.linalg.norm(_inj_vec))
                _n2 = float(_np.linalg.norm(_cap_arr))
                _coupling = float(_np.dot(_inj_vec, _cap_arr) / (_n1 * _n2)) if _n1 > 0 and _n2 > 0 else 0.0
                write_event(
                    store,
                    kind="trajectory_coupling",
                    data={
                        "coupling_score": round(_coupling, 4),
                        "injected_ids": _last_injection_ids[:5],
                        "direction": "toward" if _coupling > 0.3 else "neutral",
                    },
                    severity="info",
                    session_id=params.get("session_id", "-"),
                )
            except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
                logger.debug("trajectory_coupling_measure_failed: %s", exc)
            _last_injection_embedding = None
            _last_injection_ids = []
        # memory_capture is reachable by an unsupervised assistant call: this
        # RPC path must never mint a directive, so no caller-supplied value
        # (any params key) is ever forwarded to capture_turn's `directive`
        # kwarg -- only the explicit `iai capture --directive` command
        # (direct-store write) and the typed-marker human-transcript-drain
        # path may set one.
        result = capture_turn(
            store,
            cue=params.get("cue", ""),
            text=params["text"],
            tier=params.get("tier", "episodic"),
            session_id=params.get("session_id", "-"),
            role=params.get("role", "user"),
            live_turn=True,
            # never_merge and directive rows still land their own row.
            near_dup_gate=True,
            epistemic_status=params.get("epistemic_status", "unknown"),
            salience_level=params.get("salience_level", "unflagged"),
        )
        _next_action_raw = params.get("next_action")
        _focus_raw = params.get("focus")
        _goal_raw = params.get("goal")
        _next_action_param = _next_action_raw if isinstance(_next_action_raw, str) else None
        _focus_param = _focus_raw if isinstance(_focus_raw, str) else None
        _goal_param = _goal_raw if isinstance(_goal_raw, str) else None
        if (
            _next_action_param is not None
            or _focus_param is not None
            or _goal_param is not None
        ):
            from iai_mcp._continuity_update import continuity_update

            continuity_update(
                next_action=_next_action_param,
                focus=_focus_param,
                goal=_goal_param,
                session_id=params.get("session_id"),
                store=store,
            )
        _agent_id_raw = params.get("agent_id")
        _agent_role_raw = params.get("agent_role")
        _agent_artifact_raw = params.get("agent_expected_artifact")
        _agent_complete_id_raw = params.get("agent_complete_id")
        _agent_model_raw = params.get("agent_model")
        _agent_id_param = _agent_id_raw if isinstance(_agent_id_raw, str) else None
        _agent_role_param = _agent_role_raw if isinstance(_agent_role_raw, str) else None
        _agent_artifact_param = _agent_artifact_raw if isinstance(_agent_artifact_raw, str) else None
        _agent_complete_id_param = (
            _agent_complete_id_raw if isinstance(_agent_complete_id_raw, str) else None
        )
        _agent_model_param = _agent_model_raw if isinstance(_agent_model_raw, str) else None
        # Spawn requires all three fields together -- a partial set is a no-op, never a
        # partial registry entry.
        if _agent_id_param and _agent_role_param and _agent_artifact_param:
            from iai_mcp import daemon_state, session
            daemon_state.register_running_agent(
                agent_id=_agent_id_param,
                role=_agent_role_param,
                expected_artifact=_agent_artifact_param,
                agent_model=_agent_model_param,
            )
            session.write_continuity_cache(store)
        if _agent_complete_id_param:
            from iai_mcp import daemon_state, session
            daemon_state.complete_running_agent(_agent_complete_id_param)
            session.write_continuity_cache(store)
        try:
            from iai_mcp.store import flush_record_buffer
            flush_record_buffer(store)
        except Exception:  # noqa: BLE001
            pass
        return result

    if method == "memory_consolidate":
        from iai_mcp.guard import BudgetLedger, RateLimitLedger
        from iai_mcp.sleep import SleepConfig, run_heavy_consolidation

        cfg = SleepConfig()
        budget = BudgetLedger(store)
        rate = RateLimitLedger(store)
        result = run_heavy_consolidation(
            store,
            session_id=params.get("session_id", "-"),
            config=cfg,
            budget=budget,
            rate=rate,
            has_api_key=False,
        )
        return {
            "mode": result["mode"],
            "tier": result["tier"],
            "summaries_created": int(result["summaries_created"]),
            "decay_result": dict(result["decay_result"]),
            "schema_candidates": list(result["schema_candidates"]),
        }

    if method == "s5_propose":
        from iai_mcp.s5 import propose_invariant_update

        verdict, pid = propose_invariant_update(
            store,
            UUID(params["anchor_id"]),
            params["new_fact"],
            params.get("session_id", "-"),
        )
        return {
            "verdict": verdict,
            "proposal_id": str(pid) if pid is not None else None,
        }

    if method == "curiosity_pending":
        from iai_mcp.curiosity import pending_questions

        qs = pending_questions(store, params.get("session_id"))
        return {
            "questions": [
                {
                    "id": str(q.id),
                    "text": q.text,
                    "tier": q.tier,
                    "entropy": q.entropy,
                    "triggered_by_record_ids": [str(t) for t in q.triggered_by_record_ids],
                }
                for q in qs
            ],
            "count": len(qs),
        }

    if method == "schema_list":
        return _schema_list_dispatch(store, params)

    if method == "events_query":
        return _events_query_dispatch(store, params)

    if method == "memory_temporal_recall":
        from iai_mcp.events import flush_event_buffer, query_events
        from iai_mcp.embed import embed_query, embedder_for_store
        from iai_mcp.store._store import _normalize_ts_for_compare

        try:
            flush_event_buffer(store)
        except Exception as exc:  # noqa: BLE001 -- best-effort flush; never abort the read
            logger.debug("temporal_recall_flush_skipped err=%s", str(exc)[:80])

        cue = params.get("cue") or ""
        as_of_raw = params.get("as_of")
        changed_since_raw = params.get("changed_since")
        limit = int(params.get("limit", 10) or 10)

        as_of_norm: str | None = None
        if as_of_raw is not None and as_of_raw != "":
            try:
                as_of_norm = _normalize_ts_for_compare(as_of_raw)
            except ValueError as exc:
                return {"error": f"as_of must be ISO-8601, got {as_of_raw!r}: {exc}"}

        changed_since_norm: str | None = None
        if changed_since_raw is not None and changed_since_raw != "":
            try:
                changed_since_norm = _normalize_ts_for_compare(changed_since_raw)
            except ValueError as exc:
                return {
                    "error": (
                        f"changed_since must be ISO-8601, got {changed_since_raw!r}: {exc}"
                    )
                }

        record_hits: list[tuple[Any, float]] = []
        if as_of_norm is not None or cue:
            cue_vec: list[float] | None = None
            if cue:
                embedder = embedder_for_store(store)
                cue_vec = embed_query(embedder, cue)
            record_hits = store.query_similar_temporal(
                vec=cue_vec, as_of=as_of_norm, k=limit,
            )

        hits_out: list[dict] = []
        for record, score in record_hits:
            hits_out.append({
                "id": str(record.id) if record.id is not None else None,
                "literal_surface": record.literal_surface or "",
                "tier": record.tier,
                "score": float(score),
                "created_at": (
                    record.created_at.isoformat() if record.created_at else None
                ),
                "updated_at": (
                    record.updated_at.isoformat() if record.updated_at else None
                ),
                "tags": list(record.tags or []),
                "language": record.language or "en",
            })

        events_out: list[dict] = []
        if changed_since_norm is not None:
            ledger_events = query_events(
                store,
                kind=None,
                since=changed_since_norm,
                since_exclusive=True,
                limit=limit,
            )
            for ev in ledger_events:
                ts = ev.get("ts")
                ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
                events_out.append({
                    "id": str(ev.get("id")),
                    "kind": ev.get("kind"),
                    "severity": ev.get("severity"),
                    "domain": ev.get("domain"),
                    "ts": ts_str,
                    "data": ev.get("data", {}),
                    "session_id": ev.get("session_id"),
                    "source_ids": ev.get("source_ids", []),
                })

        result: dict[str, Any] = {
            "hits": hits_out,
            "changed_since_events": events_out,
        }
        # Unscoped queries omit the field entirely: the MCP output schema
        # types _scope as string, and an explicit null fails validation.
        if as_of_norm is not None or changed_since_norm is not None:
            result["_scope"] = "committed_by_time_t"
        return result

    if method == "audit_query":
        from iai_mcp.s5 import AUDIT_EVENT_KINDS, audit_identity_events

        since_raw = params.get("since")
        since_dt = None
        if since_raw:
            try:
                since_dt = datetime.fromisoformat(
                    str(since_raw).replace("Z", "+00:00"),
                )
                if since_dt.tzinfo is None:
                    since_dt = since_dt.replace(tzinfo=timezone.utc)
            except ValueError:
                return {"error": f"since must be ISO-8601, got {since_raw!r}"}

        kinds_param = params.get("kinds")
        kinds = (
            tuple(kinds_param) if isinstance(kinds_param, (list, tuple))
            else AUDIT_EVENT_KINDS
        )
        events = audit_identity_events(store, since=since_dt, kinds=kinds)
        out_events: list[dict] = []
        for e in events:
            ts = e.get("ts")
            ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
            out_events.append({
                "id": str(e.get("id")),
                "kind": e.get("kind"),
                "severity": e.get("severity"),
                "ts": ts_str,
                "data": e.get("data", {}),
                "session_id": e.get("session_id"),
            })
        return {"events": out_events, "count": len(out_events)}

    if method == "detect_drift":
        from iai_mcp.s5 import detect_drift_anomaly

        cycles = int(params.get("cycles", params.get("window_sessions", 5)) or 5)
        alerts, _c, _p = detect_drift_anomaly(store, cycles=cycles)
        return {"alerts": alerts, "count": len(alerts)}

    if method == "shield_check":
        from iai_mcp.shield import ShieldTier, evaluate_injection_risk

        text = params.get("text", "") or ""
        tier_name = str(params.get("tier", "hard_block")).lower()
        try:
            tier = ShieldTier(tier_name)
        except ValueError:
            return {"error": f"unknown shield tier {tier_name!r}"}
        verdict = evaluate_injection_risk(
            text, tier, target_language=params.get("language"),
        )
        return {
            "tier": verdict.tier.value,
            "detected": verdict.detected,
            "matched_patterns": list(verdict.matched_patterns),
            "severity": verdict.severity,
            "action": verdict.action,
            "reason": verdict.reason,
            "confidence": verdict.confidence,
            "language": verdict.language,
        }

    if method == "status_light":
        # Liveness + headline numbers with ZERO graph work: the awake path
        # must answer instantly, so this surface reads only the O(1) corpus
        # count and whatever topology snapshot the cache already holds.
        records_count = store.active_records_count()
        topo_key = _topology_store_key(store)
        with _topology_state_lock:
            cached_snapshot = (
                _topology_cache if _topology_cache_key == topo_key else None
            )
        return {
            "N": records_count,
            "regime": (cached_snapshot or {}).get("regime", "unknown"),
            "sigma": (cached_snapshot or {}).get("sigma"),
            "topology_cached": cached_snapshot is not None,
        }

    if method == "topology":
        from iai_mcp import sigma as sigma_mod
        from iai_mcp.events import write_event

        # Emptiness gate via the corpus-count cache (O(1) warm): a raw
        # count_rows on the lilli engine re-scans every leaf page, and this
        # gate sits on a per-call read path.
        records_count = store.active_records_count()
        if records_count == 0:
            return {
                "N": 0, "C": 0.0, "L": 0.0, "sigma": None,
                "community_count": 0, "rich_club_ratio": 0.0,
                "regime": "insufficient_data",
            }
        now = _time.monotonic()
        topo_key = _topology_store_key(store)
        with _topology_state_lock:
            cached_snapshot = (
                _topology_cache if _topology_cache_key == topo_key else None
            )
            cache_fresh = (
                cached_snapshot is not None
                and (now - _topology_cache_at) < _TOPOLOGY_SNAPSHOT_TTL_S
            )
        if cache_fresh:
            return dict(cached_snapshot)
        if not _topology_inflight.acquire(blocking=False):
            # A deep compute is already running; never stack another one.
            # Serve the stale snapshot when there is one; otherwise answer
            # with an honest shape-stable placeholder.
            if cached_snapshot is not None:
                return dict(cached_snapshot)
            return {
                "N": records_count, "C": 0.0, "L": 0.0, "sigma": None,
                "community_count": 0, "rich_club_ratio": 0.0,
                "regime": "computing",
            }
        try:
            graph_bundle = retrieve.build_runtime_graph(store)
            if isinstance(graph_bundle, tuple):
                graph = graph_bundle[0]
                # The bundle already carries the community assignment; passing
                # it through skips a full in-process re-detection per snapshot.
                # A degraded bundle assignment (no centroids) would report a
                # zero community count — fall back to detection instead.
                bundle_assignment = (
                    graph_bundle[1] if len(graph_bundle) > 1 else None
                )
                if not getattr(bundle_assignment, "community_centroids", None):
                    bundle_assignment = None
            else:
                graph, bundle_assignment = graph_bundle, None
            snapshot = sigma_mod.compute_topology_snapshot(
                graph, assignment=bundle_assignment
            )
            with _topology_state_lock:
                _topology_cache = dict(snapshot)
                _topology_cache_at = _time.monotonic()
                _topology_cache_key = topo_key
            return snapshot
        except Exception as exc:
            write_event(
                store,
                "topology_native_failed",
                {"error_type": type(exc).__name__, "error": str(exc)},
            )
            raise
        finally:
            _topology_inflight.release()

    if method == "profile_get":
        return profile.profile_get(params.get("knob"), _profile_state)

    if method == "profile_set":
        with _profile_lock:
            return profile.profile_set(
                params["knob"], params["value"], _profile_state, store=store,
            )

    if method == "session_start_payload":
        from iai_mcp.session import assemble_session_start, SessionStartPayload
        sid = params.get("session_id", "-")
        # Emptiness gate via the corpus-count cache (O(1) warm): a raw
        # count_rows on the lilli engine re-scans every leaf page, and this
        # gate sits on a per-call read path.
        records_count = store.active_records_count()
        if records_count == 0:
            empty = SessionStartPayload(
                l0="",
                l1="",
                l2=[],
                rich_club="",
                total_cached_tokens=0,
                total_dynamic_tokens=1000,
            )
            return _payload_to_json(empty)
        _graph, assignment, rc = retrieve.build_runtime_graph(store)
        payload = assemble_session_start(
            store, assignment, rc,
            session_id=sid,
            profile_state=_profile_state,
        )

        try:
            from iai_mcp.user_model import (
                UserModelPrefetcher,
                load as _user_model_load,
            )
            from iai_mcp.daemon_config import _load_user_model_config
            _user_model_cfg = _load_user_model_config()
            _user_model = _user_model_load()
            _prefetched_ids = UserModelPrefetcher().prefetch(
                store, _user_model, top_k=_user_model_cfg.prefetch_top_k,
            )
            if _prefetched_ids:
                from iai_mcp.session import user_model_segment
                _seg = user_model_segment(store, _prefetched_ids)
                if _seg:
                    payload.l2 = [_seg] + list(payload.l2)
                    _cap = max(1, _user_model_cfg.prefetch_top_k)
                    if len(payload.l2) > _cap:
                        payload.l2 = payload.l2[:_cap]
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            import logging
            logging.getLogger(__name__).warning(
                "user_model_prefetch_failed",
                extra={
                    "err_type": type(exc).__name__,
                    "err": str(exc)[:120],
                },
            )

        return _payload_to_json(payload)

    if method == "session_refresh_if_stale":
        from iai_mcp.capture import (
            drain_active_live_captures,
            drain_deferred_captures,
            drain_left_pending,
        )
        from iai_mcp.session import max_record_created_at, render_session_delta

        caller_watermark = params.get("watermark") or ""
        refreshing_session_id = params.get("session_id", "-")

        # caught_up: every promotion step ran to completion, so new_max_ts covers
        # everything captured so far and the caller may advance its watermark.
        # Any skipped/partial/failed step fails closed — an advanced watermark
        # would hide the still-pending turns from every later delta.
        caught_up = True
        try:
            if drain_left_pending(drain_deferred_captures(store)):
                caught_up = False
        except Exception as _drain_exc:  # noqa: BLE001
            logger.warning(
                "session_refresh_drain_failed",
                extra={"err": str(_drain_exc)[:120]},
            )
            return {"rendered": "", "new_max_ts": "", "caught_up": False}

        try:
            _live_counts = drain_active_live_captures(
                store, exclude_session_id=refreshing_session_id
            )
            if drain_left_pending(_live_counts):
                caught_up = False
        except Exception as _live_drain_exc:  # noqa: BLE001
            caught_up = False
            logger.warning(
                "session_refresh_live_drain_failed",
                extra={"err": str(_live_drain_exc)[:120]},
            )

        try:
            from iai_mcp.store import flush_record_buffer
            flush_record_buffer(store)
        except Exception as _flush_exc:  # noqa: BLE001
            caught_up = False
            logger.warning(
                "session_refresh_flush_failed",
                extra={"err": str(_flush_exc)[:120]},
            )

        new_max_ts = max_record_created_at(store)

        def _norm(ts: str) -> str:
            try:
                from datetime import datetime, timezone as _tz
                dt = datetime.fromisoformat(ts.replace("Z", "+00:00").replace(" ", "T"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=_tz.utc)
                return dt.astimezone(_tz.utc).isoformat()
            except (TypeError, ValueError):
                return ts

        _new_max_norm = _norm(new_max_ts) if new_max_ts else ""
        _wm_norm = _norm(caller_watermark) if caller_watermark else ""

        if not new_max_ts or (caller_watermark and _new_max_norm <= _wm_norm):
            return {"rendered": "", "new_max_ts": new_max_ts or "", "caught_up": caught_up}

        now_monotonic = _time.monotonic()
        last_render = _SESSION_REFRESH_LAST_RENDER.get(refreshing_session_id, 0.0)
        if now_monotonic - last_render < _SESSION_REFRESH_DEBOUNCE_S:
            # Suppressed, not caught up: the caller must keep its watermark so
            # the delta renders on the next prompt past the window.
            return {"rendered": "", "new_max_ts": new_max_ts, "caught_up": False}

        rendered = render_session_delta(
            store, caller_watermark, session_id=refreshing_session_id,
        )
        if rendered:
            _SESSION_REFRESH_LAST_RENDER[refreshing_session_id] = now_monotonic
            _SESSION_REFRESH_LAST_RENDER.move_to_end(refreshing_session_id)
            if len(_SESSION_REFRESH_LAST_RENDER) > _SESSION_REFRESH_MAX_ENTRIES:
                _SESSION_REFRESH_LAST_RENDER.popitem(last=False)
        return {"rendered": rendered, "new_max_ts": new_max_ts, "caught_up": caught_up}

    if method == "episodes_recent":
        from iai_mcp.capture import read_pending_live_events
        n = max(0, min(int(params.get("n", 10)), 1000))
        session_id = params.get("session_id")
        pending = read_pending_live_events(session_id=session_id)
        records = store.recent_user_turns(n, session_id=session_id, pending_live_events=pending)
        turns = []
        for r in records:
            if r.id is None:
                su = getattr(r, "_pending_source_uuid", None)
                idem = getattr(r, "_pending_idem_tag", "")
                if su:
                    rid = f"pending:{su}"
                else:
                    idem_hex = idem[5:] if idem.startswith("idem:") else idem
                    rid = f"pending:{idem_hex}" if idem_hex else f"pending:unknown"
            else:
                rid = str(r.id)
            turns.append({
                "record_id": rid,
                "literal_surface": r.literal_surface,
                "session_id": (r.provenance or [{}])[0].get("session_id"),
                "captured_at": (
                    r.created_at.isoformat() if r.created_at else None
                ),
            })
        return {"turns": turns, "count": len(turns)}

    if method == "drain_permanent_failed":
        from iai_mcp.capture import drain_permanent_failed_files
        from pathlib import Path as _Path

        dry_run = bool(params.get("dry_run", False))
        try:
            deferred_dir = _Path(store.root) / ".deferred-captures"
        except Exception:  # noqa: BLE001 -- deferred_dir=None triggers default resolution
            deferred_dir = None
        result = drain_permanent_failed_files(store, deferred_dir=deferred_dir, dry_run=dry_run)
        return result

    if method == "rss_stats":
        return _rss_stats_snapshot()

    raise UnknownMethodError(method)


def _rss_stats_snapshot() -> dict:
    """Return the daemon's process-local resident-set + allocator snapshot."""
    try:
        from iai_mcp.lilli.cycle.sleep_pipeline._rss_probe import (
            capture_step_snapshot,
        )

        return capture_step_snapshot(include_vmmap=True)
    except Exception:  # noqa: BLE001 -- the read method must always return a dict
        return {
            "rss_kib": None,
            "vmmap_region_count": None,
            "vm_allocate_kib": None,
            "numba_nrt_alloc_count": -1,
            "numba_nrt_free_count": -1,
        }


async def _send_to_daemon(
    message: dict,
    *,
    timeout: float = 30.0,
    socket_path=None,
) -> dict:
    path_used = socket_path if socket_path is not None else SOCKET_PATH
    try:
        from iai_mcp._ipc import open_ipc_connection
        reader, writer = await open_ipc_connection(str(path_used))
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        return {"ok": False, "reason": "daemon_not_running", "error": str(exc)}

    try:
        writer.write((json.dumps(message) + "\n").encode("utf-8"))
        await writer.drain()
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        except asyncio.TimeoutError:
            return {"ok": False, "reason": "timeout"}
        if not line:
            return {"ok": False, "reason": "empty_response"}
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            return {"ok": False, "reason": "invalid_json", "error": str(exc)}
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            logger.debug("socket_writer_close_failed: %s", exc)


def _inject_sleep_suggestion(
    response: dict,
    *,
    cue: str,
    language: str,
) -> None:
    try:
        from iai_mcp.bedtime import detect_wind_down
        from iai_mcp.daemon_state import load_state

        state = load_state()
        now = datetime.now(timezone.utc)
        # System-local tz: the presence stamps and the consolidation gate
        # bucket in system local time — the wind-down consumer must read
        # the same clock or the gate drifts from the data.
        tz = datetime.now().astimezone().tzinfo
        suggestion = detect_wind_down(cue, language, state, now, tz)
        if suggestion:
            response["sleep_suggestion"] = suggestion
    except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
        logger.debug("sleep_suggestion_failed: %s", exc)


_EMPTY_OVERNIGHT_DIGEST: dict = {
    "rem_cycles_completed": 0,
    "episodes_processed": 0,
    "schemas_induced_tier0": 0,
    "claude_call_used": False,
    "quota_used_pct": 0.0,
    "main_insight_text": None,
    "sigma_observed": None,
    "s5_drift_alerts": [],
    "daemon_uptime_hours": 0,
    "timed_out_cycles": 0,
}


def _inject_overnight_digest(response: dict, store: MemoryStore | None = None) -> None:
    try:
        from iai_mcp.daemon_state import load_state as _load_state
        from iai_mcp.daemon_state import get_pending_digest as _get_pending_digest
        state = _load_state()
        now = datetime.now(timezone.utc)
        digest = _get_pending_digest(state, now)
        if not digest:
            response["overnight_digest"] = dict(_EMPTY_OVERNIGHT_DIGEST)
            return
        response["overnight_digest"] = {
            "rem_cycles_completed": digest.get("rem_cycles_completed", 0),
            "episodes_processed": digest.get("episodes_processed", 0),
            "schemas_induced_tier0": digest.get("schemas_induced_tier0", 0),
            "claude_call_used": digest.get("claude_call_used", False),
            "quota_used_pct": digest.get("quota_used_pct", 0.0),
            "main_insight_text": digest.get("main_insight_text"),
            "sigma_observed": digest.get("sigma_observed"),
            "s5_drift_alerts": digest.get("s5_drift_alerts", []),
            "daemon_uptime_hours": digest.get("daemon_uptime_hours", 0),
            "timed_out_cycles": digest.get("timed_out_cycles", 0),
        }
    except Exception as exc:  # noqa: BLE001 -- hot path must never break
        response["overnight_digest"] = dict(_EMPTY_OVERNIGHT_DIGEST)
        if store is not None:
            try:
                from iai_mcp.events import write_event
                write_event(
                    store,
                    "digest_inject_error",
                    {"error": str(exc)[:500]},
                    severity="warning",
                )
            except Exception as exc2:  # noqa: BLE001 -- MCP boundary fail-safe
                logger.debug("digest_inject_error_event_failed: %s", exc2)


def _first_turn_recall_hook(
    response: dict,
    *,
    params: dict,
    store: MemoryStore,
) -> None:
    try:
        from iai_mcp.daemon_state import consume_first_turn, load_state
        state = load_state()
        session_id = params.get("session_id", "unknown")
        if not consume_first_turn(state, session_id):
            return
        raw_cue = params.get("cue", "")
        cue = str(raw_cue)[:2000] if raw_cue is not None else ""
        if not cue:
            return
        warm_hit_ids: list = []
        try:
            from iai_mcp.hippea_cascade import snapshot_warm_ids
            warm_hit_ids = snapshot_warm_ids()
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            logger.debug("snapshot_warm_ids_failed: %s", exc)
            warm_hit_ids = []

        warm_lru_source = "daemon" if warm_hit_ids else "none"
        from iai_mcp.runtime_graph_cache import preload_ready as _preload_ready
        if (
            not warm_hit_ids
            and str(session_id) not in _CORE_CASCADE_FIRED_PER_SESSION
            and _preload_ready.is_set()
        ):
            try:
                from iai_mcp.hippea_cascade import compute_core_side_warm_snapshot
                from iai_mcp import retrieve as _retrieve
                _graph, assignment, _rc = _retrieve.build_runtime_graph(store)
                warm_ids = compute_core_side_warm_snapshot(
                    store, assignment, top_k=3, max_records=50,
                )
                try:
                    _warm_batch = store.get_batch(list(warm_ids))
                except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
                    logger.debug("warm_lru_store_get_batch_failed: %s", exc)
                    _warm_batch = {}
                for rid in warm_ids:
                    rec = _warm_batch.get(rid)
                    if rec is not None:
                        _CORE_WARM_LRU[rid] = rec
                _CORE_CASCADE_FIRED_PER_SESSION.add(str(session_id))
                if _CORE_WARM_LRU:
                    warm_hit_ids = list(_CORE_WARM_LRU.keys())
                    warm_lru_source = "core_fallback"
            except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
                logger.debug("core_cascade_failed: %s", exc)

        cue_embedding = params.get("cue_embedding") or [0.0] * EMBED_DIM
        result = retrieve.recall(
            store=store,
            cue_embedding=cue_embedding,
            cue_text=cue,
            session_id=str(session_id),
            budget_tokens=400,
            k_hits=5,
            k_anti=2,
            mode="concept",
        )
        response["first_turn_recall"] = {
            "hits": [_hit_to_json(h) for h in result.hits],
            "budget_tokens": 400,
            "budget_used": result.budget_used,
            "warm_lru_size": len(warm_hit_ids),
            "warm_lru_source": warm_lru_source,
        }
        try:
            from iai_mcp.events import write_event
            write_event(
                store,
                "first_turn_recall",
                {"session_id": str(session_id), "cue_len": len(cue)},
                severity="info",
            )
        except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
            logger.debug("first_turn_recall_event_failed: %s", exc)
    except Exception as exc:  # noqa: BLE001 -- MCP boundary fail-safe
        logger.debug("first_turn_recall_hook_failed: %s", exc)


def main() -> None:
    _require_native()

    store = MemoryStore()
    _seed_l0_identity(store)

    try:
        from iai_mcp.tz import load_user_tz
        tz = load_user_tz()
        sys.stderr.write(f"iai-mcp: timezone={tz.key}\n")
        sys.stderr.flush()
    except Exception as e:  # noqa: BLE001 pragma: no cover -- boot diagnostics must not break
        sys.stderr.write(f"iai-mcp: timezone detection failed: {e}\n")
        sys.stderr.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            req_id = req.get("id") if isinstance(req, dict) else None
            method = req.get("method")
            params = req.get("params") or {}
            if not method:
                raise ValueError("missing method")
            result = dispatch(store, method, params)
            sys.stdout.write(
                json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\n"
            )
        except Exception as e:  # noqa: BLE001 -- MCP boundary fail-safe
            err = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32000,
                    "message": str(e),
                    "trace": traceback.format_exc() if sys.flags.dev_mode else None,
                },
            }
            sys.stdout.write(json.dumps(err) + "\n")
        sys.stdout.flush()


from iai_mcp.core._serializers import _hit_to_json, _payload_to_json  # noqa: E402
from iai_mcp.core._query_dispatch import (  # noqa: E402
    _schema_list_dispatch,
    _events_query_dispatch,
    EVENTS_QUERY_WHITELIST,
)
from iai_mcp.core._identity import (  # noqa: E402
    _load_l0_identity_seed,
    _seed_l0_identity,
    L0_ID,
    _DEFAULT_L0_SEED,
)

__all__ = [
    "dispatch",
    "main",
    "UnknownMethodError",
    "_profile_state",
    "LIVE_KNOBS",
    "DEFERRED_KNOBS",
    "SOCKET_PATH",
    "get_pending_digest",
    "load_state",
    "L0_ID",
    "_seed_l0_identity",
    "_load_l0_identity_seed",
    "EVENTS_QUERY_WHITELIST",
    "_inject_overnight_digest",
    "_inject_sleep_suggestion",
    "_first_turn_recall_hook",
    "_send_to_daemon",
    "_hit_to_json",
    "_payload_to_json",
    "_schema_list_dispatch",
    "_events_query_dispatch",
    "_DEFAULT_L0_SEED",
]


if __name__ == "__main__":
    main()

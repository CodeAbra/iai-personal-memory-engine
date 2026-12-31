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

_CRISIS_STATE_CACHE: _CoreTTLCache = _CoreTTLCache(maxsize=1, ttl=1)


_profile_state: dict[str, Any] = profile.default_state()

_posterior_state: dict[str, Any] = {}

_task_support_probe_active_until: "datetime | None" = None

_arousal_state: object | None = None

from iai_mcp.recall_suppression import recall_suppressed as _claim_check_active

_BOOT_WINDOW_EMBED_BUILD_TIMEOUT_SEC = 0.44


class _EmbedderBuildNotReadyDegrade(Exception):
    pass

def _embedder_ready_bounded(store) -> bool:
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

_TOPOLOGY_SNAPSHOT_TTL_S: float = 900.0
_topology_cache: dict[str, Any] | None = None
_topology_cache_at: float = 0.0
# The cache is process-global; a multi-store process (tests, CLI, brain view) must never serve
# one store's snapshot for another.
_topology_cache_key: str | None = None
_topology_state_lock: threading.Lock = threading.Lock()
_topology_inflight: threading.Lock = threading.Lock()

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

_profile_hydrated_stores: set[str] = set()


def ensure_profile_hydrated(store: "MemoryStore") -> dict:
    key = _topology_store_key(store)
    with _profile_lock:
        if key in _profile_hydrated_stores:
            return {"hydrated": False, "already_hydrated": True}
        _profile_hydrated_stores.add(key)
    try:
        from iai_mcp.lilli.profile.persistence import hydrate_profile

        result = hydrate_profile(store, _profile_state, _posterior_state)
    except Exception:  # noqa: BLE001
        logger.debug("profile hydration failed for store %s", key, exc_info=True)
        result = {"hydrated": False, "error": True}
    try:
        _load_task_support_probe_cache(store)
    except Exception:  # noqa: BLE001
        logger.debug("task_support_probe_cache_load_failed for store %s", key, exc_info=True)
    try:
        from iai_mcp.lilli.profile.community_names import load_community_names

        set_community_names(load_community_names(store).get("reverse_index", {}))
    except Exception:  # noqa: BLE001
        logger.debug("community_names_cache_load_failed for store %s", key, exc_info=True)
    return result


def task_support_probe_active(now: "datetime | None" = None) -> bool:
    if _task_support_probe_active_until is None:
        return False
    now = now or datetime.now(timezone.utc)
    return now < _task_support_probe_active_until


def set_task_support_probe_active_until(value: "datetime | None") -> None:
    global _task_support_probe_active_until
    _task_support_probe_active_until = value


_community_names_cache: "dict[str, str]" = {}


def get_community_names() -> "dict[str, str]":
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
    return {
        "hits": [],
        "_degraded": True,
        "_reason": "daemon_consolidation_stuck",
    }


def _crisis_degraded_recall(store: MemoryStore, params: dict) -> dict:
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
            except Exception as _ea_exc:  # noqa: BLE001
                logger.debug("crisis_degraded_authority_failed: %s", _ea_exc)
                _authority_pairs = []
                _live_auth_ids = set()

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
            except Exception as _filter_exc:  # noqa: BLE001
                logger.debug("crisis_degraded_filter_failed: %s", _filter_exc)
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
            except Exception as _hit_exc:  # noqa: BLE001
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
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("crisis_degraded_recall_failed: %s", exc)
        return _crisis_degraded_last_resort()


def _incident_edges_warm(
    store: "MemoryStore", ids: list, top_k: "int | None" = 5,
) -> dict:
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
        except RuntimeError:
            items = list(nbrs.items())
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
    __slots__ = (
        "id", "embedding", "literal_surface", "aaak_index", "created_at",
        "stability", "tier", "tags", "language", "community_id",
        "centrality", "valence", "salience_level",
    )

    def __init__(self, node_id: UUID, fields, embedding) -> None:
        self.id = node_id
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
    resident: list = []
    miss: list = []
    for _rid in ids:
        if handle.resident.get(_rid) is not None:
            resident.append(_rid)
        else:
            miss.append(_rid)
    return resident, miss


def _resident_hit_views(handle, resident_ids: list) -> "tuple[dict, list]":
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
    for _rid, _rec in fetched.items():
        handle.resident.put(_rec)
        try:
            handle.feed("upsert", _rec)
        except Exception as exc:  # noqa: BLE001
            logger.debug("rank_resident_feed_failed id=%s: %s", _rid, exc)


def dispatch(store: MemoryStore, method: str, params: dict) -> dict:
    global _last_injection_embedding, _last_injection_ids, _arousal_state
    global _topology_cache, _topology_cache_at, _topology_cache_key
    ensure_profile_hydrated(store)
    if method == "memory_recall":
        _recall_t0 = _time.perf_counter()
        try:
            from iai_mcp.concurrency import foreground_touch as _fg_touch
            _fg_touch()
        except Exception:  # noqa: BLE001
            pass
        _trace_spans: "list | None" = (
            [] if os.environ.get("IAI_MCP_RECALL_TRACE") == "1" else None
        )

        def _trace_mark(_name: str) -> None:
            if _trace_spans is not None:
                _trace_spans.append(
                    (_name, round((_time.perf_counter() - _recall_t0) * 1000.0, 1))
                )

        _crisis_active = False
        try:
            _crisis_state = _CRISIS_STATE_CACHE.get("crisis")
            if _crisis_state is None:
                from iai_mcp.lifecycle_state import load_state as _ls_load_cm
                _crisis_state = _ls_load_cm()
                _CRISIS_STATE_CACHE["crisis"] = _crisis_state
            _crisis_active = bool(_crisis_state.get("crisis_mode", False))
        except Exception as exc:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
            logger.debug("arousal_budget_init_failed: %s", exc)
            _arousal_budget_tokens = 1500
            _arousal_diag = None
        _trace_mark("prelude")

        _cortex_fallback = False
        _embedder_build_degraded = False
        _structural_source: str = ""
        _authority_pairs: list = []
        _exact_authority_used = False
        _all_cand_ids: "list | None" = None
        _candidate_recs: "dict | None" = None
        _contr_edges: "dict | None" = None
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
            _daemon_sleeping = False
            try:
                from iai_mcp.daemon_state import load_state as _ds_load
                _ds = _ds_load()
                _daemon_sleeping = (
                    _ds.get("current_state", "WAKE") in ("SLEEP", "DREAMING")
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("cqrs_sleep_detection_failed: %s", exc)
            _trace_mark("daemon_state")
            if _daemon_sleeping:
                try:
                    resp = _fallback_recall(
                        store, params,
                        embedder_ready=_embedder_ready_bounded(store),
                        cue_mode=cue_mode,
                        budget_tokens=params.get("budget_tokens") or _arousal_budget_tokens,
                    )
                    _cortex_fallback = True
                except (EmbedderConfigError, EmbedIdentityMismatch):
                    raise
                except Exception as exc:  # noqa: BLE001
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
                        raise _EmbedderBuildNotReadyDegrade()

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

                    if _ann_substage_timings:
                        _ann_scan_ms = float(_ann_substage_timings.get("escalation_knn_query_ms", 0.0) or 0.0)
                        _ann_inlist_ms = float(_ann_substage_timings.get("escalation_inlist_fetch_ms", 0.0) or 0.0)
                        _ann_decode_ms = float(_ann_substage_timings.get("escalation_decode_ms", 0.0) or 0.0)
                        _ann_rows_fetched = float(_ann_substage_timings.get("rows_fetched", 0.0) or 0.0)
                        _ann_rows_served = float(_ann_substage_timings.get("rows_served", 0.0) or 0.0)
                    else:
                        _ann_scan_ms = _ann_inlist_ms = _ann_decode_ms = 0.0
                        _ann_rows_fetched = _ann_rows_served = 0.0

                    from iai_mcp.store._rank_index import rank_index_for
                    _rank_handle = rank_index_for(store)
                    _resident_feed(_rank_handle, _candidate_recs)

                    _authority_pairs: list = []
                    _live_auth_ids: set = set()
                    _authority_block_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    _hgb_before_authority = _hydrate_getbatch_ms
                    if os.environ.get("IAI_MCP_EXACT_AUTHORITY_OFF") != "1":
                        try:
                            _authority_pairs = store.exact_top_k(
                                _cue_vec, k=10, build_if_cold=False,
                            )
                            _trace_mark("auth_topk")
                            if _authority_pairs:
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
                        except Exception as _ea_exc:  # noqa: BLE001
                            logger.debug("exact_authority_seed_failed: %s", _ea_exc)
                            _authority_pairs = []
                            _live_auth_ids = set()

                    if _stage_profile_on:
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
                            _hop1_fetched = store.get_batch(
                                _hop1_all_miss, decode="rank", live_only=True,
                            )
                            _resident_feed(_rank_handle, _hop1_fetched)
                            if _stage_profile_on:
                                _hydrate_getbatch_ms += (_time.perf_counter() - _hgb_t0) * 1000.0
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
                            _hop2_fetched = store.get_batch(
                                _hop2_all_miss, decode="rank", live_only=True,
                            )
                            _resident_feed(_rank_handle, _hop2_fetched)
                            if _stage_profile_on:
                                _hydrate_getbatch_ms += (_time.perf_counter() - _hgb_t0) * 1000.0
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
                        _rc_fetched = store.get_batch(
                            _rc_miss, decode="rank", live_only=True,
                        )
                        _resident_feed(_rank_handle, _rc_fetched)
                        if _stage_profile_on:
                            _hydrate_getbatch_ms += (_time.perf_counter() - _hgb_t0) * 1000.0
                    for _rcrid in _rc_resident:
                        if _rcrid in _rc_hits:
                            _candidate_recs[_rcrid] = _rc_hits[_rcrid]
                        elif _rcrid in _rc_fetched:
                            _candidate_recs[_rcrid] = _rc_fetched[_rcrid]
                    for _rcrid in _rc_miss:
                        if _rcrid not in _rc_resident and _rcrid in _rc_fetched:
                            _candidate_recs[_rcrid] = _rc_fetched[_rcrid]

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

                    _hops_snapshot_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    try:
                        _rank_handle.snapshot()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("rank_index_snapshot_failed: %s", exc)
                    _hops_snapshot_ms = (
                        (_time.perf_counter() - _hops_snapshot_t0) * 1000.0
                        if _stage_profile_on else 0.0
                    )

                    _trace_mark("hops")
                    _ge_populate_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    graph = MemoryGraph()
                    for _rec in _candidate_recs.values():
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
                                except Exception:  # noqa: BLE001
                                    pass
                    for _qid2, _nbr_list2 in _hop2_edges.items():
                        for (_nbr2, _et2, _wt2) in _nbr_list2:
                            if _nbr2 in _candidate_recs:
                                try:
                                    graph.add_edge(_qid2, _nbr2, weight=_wt2, edge_type=_et2)
                                except Exception:  # noqa: BLE001
                                    pass
                    _ge_populate_ms = (
                        (_time.perf_counter() - _ge_populate_t0) * 1000.0
                        if _stage_profile_on else 0.0
                    )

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
                    except Exception as _pf_exc:  # noqa: BLE001
                        logger.debug("layer1_paired_edge_fetch_failed: %s", _pf_exc)
                        _paired_fetch_failed = True
                    _ge_incident_ms = (
                        (_time.perf_counter() - _ge_incident_t0) * 1000.0
                        if _stage_profile_on else 0.0
                    )
                    _ge_split_t0 = _time.perf_counter() if _stage_profile_on else 0.0
                    _ge_contr_fetch_ms = 0.0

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
                            _global_edges_hebb = _hebb_split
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
                    except Exception as _gd_exc:  # noqa: BLE001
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
                            _contr_recs = store.get_batch(_contr_dst_ids, decode="rank")
                            if _stage_profile_on:
                                _ge_contr_fetch_ms += (_time.perf_counter() - _ge_contr_fetch_t0) * 1000.0
                            for _cr in _contr_recs.values():
                                _ca = getattr(_cr, "created_at", None)
                                if _ca is not None:
                                    _tv_ts_l1[str(_cr.id)] = _ca
                    except Exception as _tv_exc:  # noqa: BLE001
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
                        use_rust_scorer=True,
                        retrieval_weights=_retrieval_weights,
                    )
                    resp.ann_path_used = True
                    _trace_mark("pipeline")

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
                        except Exception as exc:  # noqa: BLE001
                            logger.debug("rank_index_winner_feature_read_failed: %s", exc)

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
                                    continue
                                _arec = _auth_full_recs.get(_rid)
                                if _arec is None:
                                    continue
                                if not _passes_mode_filter(_arec, cue_mode):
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
                                _auth_budget = params.get("budget_tokens") or _arousal_budget_tokens
                                resp.hits, resp.budget_used = merge_authority_hits(
                                    resp.hits, _auth_hits, _auth_budget,
                                )
                                _exact_authority_used = True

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
                        except Exception as _em_exc:  # noqa: BLE001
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
                    except Exception:  # noqa: BLE001
                        pass
                except NativeError:
                    raise
                except (EmbedderConfigError, EmbedIdentityMismatch):
                    raise
                except _EmbedderBuildNotReadyDegrade:
                    logger.warning(
                        "recall_embedder_build_not_ready; degrading boot-window "
                        "recall within %.2fs bound",
                        _BOOT_WINDOW_EMBED_BUILD_TIMEOUT_SEC,
                    )
                    try:
                        if not _claim_check_active.get():
                            _update_arousal(_arousal_state, "error")
                    except Exception:  # noqa: BLE001
                        pass
                    resp = _fallback_recall(
                        store, params,
                        embedder_ready=False,
                        cue_mode=cue_mode,
                        budget_tokens=params.get("budget_tokens") or _arousal_budget_tokens,
                    )
                    _embedder_build_degraded = True
                except Exception as exc:  # noqa: BLE001
                    logger.warning("recall_pipeline_fallback: %s", exc)
                    try:
                        if not _claim_check_active.get():
                            _update_arousal(_arousal_state, "error")
                    except Exception:  # noqa: BLE001
                        pass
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
        except Exception as exc:  # noqa: BLE001
            logger.debug("serving_noise_filter_failed: %s", exc)

        try:
            if not _claim_check_active.get():
                _arousal_event = "recall_success" if resp.hits else "recall_failed"
                _update_arousal(_arousal_state, _arousal_event)
        except Exception:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
            logger.debug("recall_latency_measure_failed: %s", exc)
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
        except Exception as exc:  # noqa: BLE001
            logger.debug("recall_dispatched_emit_failed: %s", exc)
        try:
            from iai_mcp.curiosity import get_pending_questions_cached
            _qs = get_pending_questions_cached(store, limit=2)
            if _qs:
                response["curiosity_signals"] = _qs
        except Exception as exc:  # noqa: BLE001
            logger.debug("curiosity_signals_failed: %s", exc)
        try:
            if not _claim_check_active.get():
                _reinforce_ids = [hit.record_id for hit in resp.hits]
                store.queue_reinforce(_reinforce_ids)
        except Exception as exc:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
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
                except Exception as exc:  # noqa: BLE001
                    logger.debug("pask_teachback_event_failed: %s", exc)
        except Exception as exc:  # noqa: BLE001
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
                        _emb_cache = {}
                        _miss_ids = []
                        for h in _top_hits:
                            _cand = (
                                _candidate_recs.get(h.record_id)
                                if _candidate_recs is not None else None
                            )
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
        except Exception as exc:  # noqa: BLE001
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
        from iai_mcp.brainview import BRAIN_VIEW_VERBS, view_for_store

        verb = str(params.get("verb") or "")
        if verb not in BRAIN_VIEW_VERBS:
            return {"status": "error", "reason": f"unknown brain verb {verb!r}"}
        kwargs = params.get("kwargs")
        if not isinstance(kwargs, dict):
            kwargs = {}
        return getattr(view_for_store(store), verb)(**kwargs)

    if method == "memory_search":
        query = str(params.get("query") or "").strip()
        if not query:
            return {"hits": [], "frame": "empty query"}
        try:
            k = max(1, min(int(params.get("k") or 8), 24))
        except (TypeError, ValueError):
            # A raw socket client can send any JSON type; a bad k must not raise out
            # of dispatch.
            k = 8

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
        except Exception as exc:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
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
            except Exception as exc:  # noqa: BLE001
                logger.debug("trajectory_coupling_measure_failed: %s", exc)
            _last_injection_embedding = None
            _last_injection_ids = []
        result = capture_turn(
            store,
            cue=params.get("cue", ""),
            text=params["text"],
            tier=params.get("tier", "episodic"),
            session_id=params.get("session_id", "-"),
            role=params.get("role", "user"),
            live_turn=True,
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
        except Exception as exc:  # noqa: BLE001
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
                _existing = set(payload.l2)
                _new = [
                    rid for rid in _prefetched_ids if rid not in _existing
                ]
                payload.l2 = _new + list(payload.l2)
                _cap = len(_existing) + _user_model_cfg.prefetch_top_k
                if len(payload.l2) > _cap:
                    payload.l2 = payload.l2[:_cap]
        except Exception as exc:  # noqa: BLE001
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
            # Suppressed, not caught up: the caller must keep its watermark so the
            # delta renders on the next prompt past the window.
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
        except Exception:  # noqa: BLE001
            deferred_dir = None
        result = drain_permanent_failed_files(store, deferred_dir=deferred_dir, dry_run=dry_run)
        return result

    if method == "rss_stats":
        return _rss_stats_snapshot()

    raise UnknownMethodError(method)


def _rss_stats_snapshot() -> dict:
    try:
        from iai_mcp.lilli.cycle.sleep_pipeline._rss_probe import (
            capture_step_snapshot,
        )

        return capture_step_snapshot(include_vmmap=True)
    except Exception:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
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
        tz = datetime.now().astimezone().tzinfo
        suggestion = detect_wind_down(cue, language, state, now, tz)
        if suggestion:
            response["sleep_suggestion"] = suggestion
    except Exception as exc:  # noqa: BLE001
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
    except Exception as exc:  # noqa: BLE001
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
            except Exception as exc2:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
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
                except Exception as exc:  # noqa: BLE001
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
            except Exception as exc:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
            logger.debug("first_turn_recall_event_failed: %s", exc)
    except Exception as exc:  # noqa: BLE001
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
    except Exception as e:  # noqa: BLE001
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
        except Exception as e:  # noqa: BLE001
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

from __future__ import annotations

import logging
import math
import os
from iai_mcp import errors
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from itertools import combinations
from uuid import UUID, uuid4

from iai_mcp.aaak import enforce_english_raw, generate_aaak_index
from iai_mcp.events import query_events, write_event
from iai_mcp.recall_suppression import recall_suppressed
from iai_mcp.store import MemoryStore, RECORDS_TABLE, _uuid_literal, flush_record_buffer
from iai_mcp.types import (
    EMBED_DIM,
    EPISTEMIC_STATUS_ENUM,
    SALIENCE_LEVEL_RANK,
    EdgeUpdate,
    MemoryHit,
    MemoryRecord,
    RecallResponse,
    ReconsolidationReceipt,
)


log = logging.getLogger(__name__)

_GRAPH_DECRYPT_WARN_LAST: dict[str, float] = {}
_GRAPH_DECRYPT_WARN_INTERVAL_SEC = 300.0




STALE_DOWNWEIGHT_FACTOR: float = 0.5

_STALE_REASON_SUFFIX: str = " · stale"


_DRIFT_DEFAULT_ABS: int = 500
_DRIFT_DEFAULT_FRAC: float = 0.05


_GRAPH_STREAM_CHUNK_ROWS_DEFAULT: int = 256


def _graph_stream_chunk_rows() -> int:
    raw = os.environ.get("IAI_MCP_RGC_STREAM_CHUNK_ROWS")
    if raw is None:
        return _GRAPH_STREAM_CHUNK_ROWS_DEFAULT
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        return _GRAPH_STREAM_CHUNK_ROWS_DEFAULT
    return parsed if parsed > 0 else _GRAPH_STREAM_CHUNK_ROWS_DEFAULT


def _yield_to_event_loop() -> None:
    try:
        from iai_mcp.concurrency import foreground_backoff

        foreground_backoff(max_wait_s=0.5)
    except Exception:  # noqa: BLE001
        pass
    time.sleep(0)


def _payload_embedding(payload: dict) -> list:
    emb = payload.get("embedding")
    return [] if emb is None else list(emb)


def _drift_tolerance(cached_count: int) -> int:
    abs_floor = _DRIFT_DEFAULT_ABS
    raw_abs = os.environ.get("IAI_MCP_RGC_DRIFT_ABS")
    if raw_abs is not None:
        try:
            parsed_abs = int(raw_abs)
            if parsed_abs >= 0:
                abs_floor = parsed_abs
        except (TypeError, ValueError):
            pass

    frac = _DRIFT_DEFAULT_FRAC
    raw_frac = os.environ.get("IAI_MCP_RGC_DRIFT_FRAC")
    if raw_frac is not None:
        try:
            parsed_frac = float(raw_frac)
            if parsed_frac >= 0.0:
                frac = parsed_frac
        except (TypeError, ValueError):
            pass

    proportional = math.ceil(frac * max(0, int(cached_count)))
    return max(abs_floor, proportional)


def _within_drift_tolerance(cached_count: int, records_count: int) -> bool:
    return abs(int(records_count) - int(cached_count)) <= _drift_tolerance(
        int(cached_count)
    )


def recall(
    store: MemoryStore,
    cue_embedding: list[float],
    cue_text: str,
    session_id: str,
    budget_tokens: int = 1500,
    k_hits: int = 5,
    k_anti: int = 3,
    mode: str = "verbatim",
    *,
    allow_cue_reembed: bool = True,
) -> RecallResponse:
    from iai_mcp.embed import _valid_cue_vec

    _dim = getattr(store, "embed_dim", None) or len(cue_embedding or [])
    _vec = _valid_cue_vec(cue_embedding, _dim)
    if _vec is not None:
        cue_embedding = _vec
    elif cue_text and allow_cue_reembed:
        from iai_mcp.embed import EmbedderConfigError, EmbedIdentityMismatch
        try:
            from iai_mcp.embed import embed_query, embedder_for_store
            cue_embedding = list(embed_query(embedder_for_store(store), cue_text))
        except (EmbedderConfigError, EmbedIdentityMismatch):
            raise
        except Exception as exc:  # noqa: BLE001
            log.warning("recall cue re-embed failed, using caller vector: %s", exc)

    raw = store.query_similar(cue_embedding, k=k_hits + k_anti)

    raw = [(rec, score) for rec, score in raw if rec.tier != "procedural"]

    if mode == "verbatim":
        raw = [
            (rec, score) for rec, score in raw
            if rec.tier == "episodic"
            and not any(t.startswith("pattern:") for t in (rec.tags or []))
        ]

    hits: list[MemoryHit] = []
    provenance_pending: list[tuple[UUID, dict]] = []
    now_iso = datetime.now(timezone.utc).isoformat()
    for record, score in raw[:k_hits]:
        _prov = (record.provenance or [{}])[0]
        hits.append(
            MemoryHit(
                record_id=record.id,
                score=float(score),
                reason=f"cosine {score:.3f}",
                literal_surface=record.literal_surface,
                adjacent_suggestions=[],
                session_id=_prov.get("session_id"),
                captured_at=record.created_at.isoformat() if record.created_at else None,
                community_id=getattr(record, "community_id", None),
                epistemic_status=record.epistemic_status,
                salience_level=record.salience_level,
            )
        )
        provenance_pending.append((
            record.id,
            {
                "ts": now_iso,
                "cue": cue_text,
                "session_id": session_id,
            },
        ))

    if provenance_pending and not recall_suppressed.get():
        try:
            store.queue_provenance_batch(provenance_pending)
        except (OSError, ValueError, RuntimeError) as exc:
            log.warning("provenance_batch write failed: %s", exc)

    anti_hits: list[MemoryHit] = []
    hit_ids = {h.record_id for h in hits}
    tail = raw[-k_anti:] if len(raw) >= k_anti else []
    for record, score in reversed(tail):
        if record.id in hit_ids:
            continue
        anti_hits.append(
            MemoryHit(
                record_id=record.id,
                score=float(score),
                reason="low-similarity baseline anti-hit",
                literal_surface=record.literal_surface,
                adjacent_suggestions=[],
                epistemic_status=record.epistemic_status,
                salience_level=record.salience_level,
            )
        )

    derive_temporal_validity(store, hits)
    derive_temporal_validity(store, anti_hits)
    apply_stale_downweight(hits)
    apply_stale_downweight(anti_hits)
    sort_served_hits(hits)

    try:
        from iai_mcp.s4 import on_read_check
        s4_hints = on_read_check(store, hits, session_id=session_id)
    except (OSError, ValueError, RuntimeError) as exc:
        log.warning("s4 on_read_check failed: %s", exc)
        s4_hints = []

    response = RecallResponse(
        hits=hits,
        anti_hits=anti_hits,
        activation_trace=[h.record_id for h in hits],
        budget_used=sum(len(h.literal_surface) for h in hits) // 4,
        hints=s4_hints,
        cue_mode=mode,
        patterns_observed=[],
    )

    try:
        write_event(
            store,
            kind="retrieval_used",
            data={
                "hit_ids": [str(h.record_id) for h in hits],
                "query": cue_text,
                "used": len(hits) > 0,
                "budget_used": response.budget_used,
                "path": "baseline_recall",
            },
            severity="info",
            session_id=session_id,
            buffered=True,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        log.warning("retrieval_used event write failed: %s", exc)

    return response


def reinforce_edges(
    store: MemoryStore, ids: list[UUID], delta: float = 0.1
) -> EdgeUpdate:
    pairs: list[tuple[UUID, UUID]] = list(combinations(ids, 2))
    new_weights = store.boost_edges(pairs, delta=delta)
    new_weights_str = {f"{a}|{b}": float(w) for (a, b), w in new_weights.items()}
    return EdgeUpdate(
        edges_boosted=len(pairs),
        pairs=pairs,
        new_weights=new_weights_str,
    )


def emit_retrieval_reinforced(
    store: MemoryStore, *, session_id: str, ids: list[UUID],
) -> UUID:
    return write_event(
        store,
        kind="retrieval_reinforced",
        data={
            "session_id": session_id,
            "reinforced_ids": [str(i) for i in ids],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        severity="info",
        session_id=session_id,
        buffered=True,
    )


WAKE_COACTIVATION_DELTA: float = 0.1
WAKE_COACTIVATION_MAX_HITS: int = 5
WAKE_COACTIVATION_MIN_SCORE: float = 0.5


def potentiate_coactivation(
    store: MemoryStore,
    ids: "list[UUID]",
    delta: float = WAKE_COACTIVATION_DELTA,
) -> int:
    import os

    if os.environ.get("IAI_MCP_WAKE_COACTIVATION", "1") == "0":
        return 0
    uniq: list[UUID] = []
    seen: set[UUID] = set()
    for rid in ids:
        if rid not in seen:
            seen.add(rid)
            uniq.append(rid)
    uniq = uniq[:WAKE_COACTIVATION_MAX_HITS]
    if len(uniq) < 2:
        return 0
    pairs = [(a, b) for a, b in combinations(uniq, 2) if a != b]
    if not pairs:
        return 0
    store.queue_coactivation(pairs, delta)
    return len(pairs)


def contradict(
    store: MemoryStore,
    original_id: UUID,
    new_fact: str,
    new_embedding: list[float],
    epistemic_status: str = "unknown",
) -> ReconsolidationReceipt:
    flush_record_buffer(store)
    if epistemic_status not in EPISTEMIC_STATUS_ENUM:
        epistemic_status = "unknown"
    original = store.get(original_id)
    if original is None:
        raise ValueError(f"unknown record {original_id}")
    if new_fact and (not new_embedding or not any(new_embedding)):
        from iai_mcp.embed import embedder_for_store
        new_embedding = list(embedder_for_store(store).embed(new_fact))
    target_dim = store.embed_dim
    if len(new_embedding) != target_dim:
        raise ValueError(
            f"new_embedding must be {target_dim}d, got {len(new_embedding)}"
        )
    now = datetime.now(timezone.utc)
    new_rec = MemoryRecord(
        id=uuid4(),
        tier=original.tier,
        literal_surface=new_fact,
        aaak_index="",
        embedding=list(new_embedding),
        community_id=original.community_id,
        centrality=0.0,
        detail_level=original.detail_level,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=(original.detail_level >= 3),
        never_merge=False,
        provenance=[{"ts": now.isoformat(), "cue": "contradict", "session_id": "-"}],
        created_at=now,
        updated_at=now,
        tags=["contradict"],
        language=getattr(original, "language", "en") or "en",
        epistemic_status=epistemic_status,
    )
    enforce_english_raw(new_rec)
    new_rec.aaak_index = generate_aaak_index(new_rec)
    store.insert(new_rec)
    if new_rec.id == original_id:
        raise ValueError(
            "corrector text deduplicated into the contradicted record itself; "
            "rephrase the correction so it is distinguishable"
        )
    store.add_contradicts_edge(original_id, new_rec.id)
    if original.directive:
        store.db.open_table(RECORDS_TABLE).update(
            where=f"id = '{_uuid_literal(original_id)}'",
            values={"directive": False},
        )
        try:
            from iai_mcp.directive_cache import write_directives_cache
            write_directives_cache(store)
        except Exception:  # noqa: BLE001
            log.debug("directive_cache_write_failed", exc_info=True)
    invalidate_temporal_validity_cache(store)

    try:
        from iai_mcp.s4 import monotropic_proactive_check
        monotropic_proactive_check(store, new_rec, {}, session_id="-")
    except (OSError, ValueError, RuntimeError) as exc:
        log.warning("monotropic_proactive_check failed: %s", exc)

    return ReconsolidationReceipt(
        original_id=original_id,
        new_record_id=new_rec.id,
        edge_type="contradicts",
        ts=now,
    )


def _parse_created_ts(v: object) -> datetime:
    if isinstance(v, datetime):
        return v if v.tzinfo is not None else v.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(v))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


import weakref as _weakref

_tv_cache: "_weakref.WeakKeyDictionary" = _weakref.WeakKeyDictionary()
_tv_cache_dirty: "_weakref.WeakKeyDictionary" = _weakref.WeakKeyDictionary()


def invalidate_temporal_validity_cache(store: "MemoryStore") -> None:
    try:
        _tv_cache_dirty[store] = True
    except TypeError:
        pass


def build_temporal_validity_maps(
    store: MemoryStore,
) -> tuple[dict[str, list[str]], dict[str, datetime]] | None:
    try:
        if not _tv_cache_dirty.get(store, True) and store in _tv_cache:
            return _tv_cache[store]
    except TypeError:
        pass

    outgoing: dict[str, list[str]] = {}
    involved: set[str] = set()
    try:
        with store.db.ro_conn() as conn:
            rows = conn.execute(
                "SELECT src, dst FROM edges WHERE edge_type = 'contradicts'"
            ).fetchall()
        for row in rows:
            src_s, dst_s = str(row[0]), str(row[1])
            outgoing.setdefault(src_s, []).append(dst_s)
            involved.add(src_s)
            involved.add(dst_s)
    except (OSError, ValueError, RuntimeError, errors.Error) as exc:
        log.warning("build_temporal_validity_maps edges read failed: %s", exc)
        return None

    ts_by_id: dict[str, datetime] = {}
    try:
        ids = sorted(involved)
        with store.db.ro_conn() as conn:
            for start in range(0, len(ids), 400):
                window = ids[start:start + 400]
                placeholders = ", ".join("?" for _ in window)
                for row in conn.execute(
                    "SELECT id, created_at FROM records"  # nosemgrep: sql-injection
                    f" WHERE id IN ({placeholders})",
                    tuple(window),
                ).fetchall():
                    try:
                        ts_by_id[str(row[0])] = _parse_created_ts(row[1])
                    except (TypeError, ValueError):
                        continue
    except (OSError, ValueError, RuntimeError, errors.Error) as exc:
        log.warning("build_temporal_validity_maps records read failed: %s", exc)
        return None
    _result_full: tuple[dict[str, list[str]], dict[str, datetime]] = (outgoing, ts_by_id)
    try:
        _tv_cache[store] = _result_full
        _tv_cache_dirty[store] = False
    except TypeError:
        pass
    return _result_full


def derive_temporal_validity(
    store: MemoryStore | None,
    hits: list[MemoryHit],
    records_cache: dict[UUID, MemoryRecord] | None = None,
    *,
    outgoing: dict[str, list[str]] | None = None,
    ts_by_id: dict[str, datetime] | None = None,
) -> list[MemoryHit]:
    if not hits:
        return hits

    if outgoing is None or ts_by_id is None:
        if store is None:
            return hits
        built = build_temporal_validity_maps(store)
        if built is None:
            return hits
        outgoing, ts_by_id = built

    missing = [
        str(h.record_id) for h in hits if str(h.record_id) not in ts_by_id
    ]
    if missing and store is not None:
        try:
            filled = dict(ts_by_id)
            with store.db.ro_conn() as conn:
                placeholders = ", ".join("?" for _ in missing)
                for row in conn.execute(
                    "SELECT id, created_at FROM records"  # nosemgrep: sql-injection
                    f" WHERE id IN ({placeholders})",
                    tuple(missing),
                ).fetchall():
                    try:
                        filled[str(row[0])] = _parse_created_ts(row[1])
                    except (TypeError, ValueError):
                        continue
            ts_by_id = filled
        except Exception as exc:  # noqa: BLE001
            log.debug("temporal validity hit-timestamp fill failed: %s", exc)

    def _created_at(rid: UUID) -> datetime | None:
        return ts_by_id.get(str(rid))

    for hit in hits:
        src_ts = _created_at(hit.record_id)
        if src_ts is None:
            continue
        hit.valid_from = src_ts
        candidates = outgoing.get(str(hit.record_id), [])
        if not candidates:
            continue
        oldest_newer: datetime | None = None
        for dst_str in candidates:
            try:
                dst_id = UUID(dst_str)
            except (TypeError, ValueError):
                continue
            dst_ts = _created_at(dst_id)
            if dst_ts is None:
                continue
            if dst_ts <= src_ts:
                continue
            if oldest_newer is None or dst_ts < oldest_newer:
                oldest_newer = dst_ts
        if oldest_newer is not None:
            hit.valid_to = oldest_newer
    return hits


def sort_served_hits(hits: list[MemoryHit]) -> list[MemoryHit]:
    hits.sort(key=lambda h: (-h.score, str(h.record_id)))
    return hits


def apply_stale_downweight(
    hits: list[MemoryHit],
    now: datetime | None = None,
    *,
    cue_intent: str | None = None,
) -> list[MemoryHit]:
    if cue_intent == "historical_verbatim":
        return hits
    now_value = now or datetime.now(timezone.utc)
    for hit in hits:
        if hit.valid_to is None or hit.valid_to >= now_value:
            continue
        if not getattr(hit, "_stale_downweighted", False):
            hit.score *= STALE_DOWNWEIGHT_FACTOR
            hit._stale_downweighted = True
        if not hit.reason.endswith(_STALE_REASON_SUFFIX):
            hit.reason = f"{hit.reason}{_STALE_REASON_SUFFIX}"
    return hits


_SUPERSEDE_CAP_EPSILON = 1e-4
SUPERSEDE_CAP_WINDOW = 10


def apply_supersede_cap(
    hits: list[MemoryHit],
    outgoing: dict[str, list[str]] | None,
    now: datetime | None = None,
    *,
    cue_intent: str | None = None,
    window: int = SUPERSEDE_CAP_WINDOW,
) -> list[MemoryHit]:
    """A corrector that is irrelevant to the cue (ranked far below everything) must not drag a legitimately matching hit under the noise floor; the dual-route anti-hit channel still flags that contradiction."""
    if cue_intent == "historical_verbatim" or not outgoing or not hits:
        return hits
    now_value = now or datetime.now(timezone.utc)
    by_id = {str(h.record_id): h for h in hits}
    for _ in range(len(hits)):
        top_ids = {
            str(h.record_id)
            for h in sorted(hits, key=lambda h: (-h.score, str(h.record_id)))[:window]
        }
        changed = False
        for src_s, dsts in outgoing.items():
            src_hit = by_id.get(src_s)
            if src_hit is None:
                continue
            if src_hit.valid_to is None or src_hit.valid_to >= now_value:
                continue
            best: float | None = None
            for dst_s in dsts or []:
                if str(dst_s) not in top_ids:
                    continue
                dst_hit = by_id.get(str(dst_s))
                if dst_hit is not None and (best is None or dst_hit.score > best):
                    best = dst_hit.score
            if best is not None and src_hit.score >= best:
                src_hit.score = best - _SUPERSEDE_CAP_EPSILON
                if not src_hit.reason.endswith(" | capped-below-superseder"):
                    src_hit.reason += " | capped-below-superseder"
                changed = True
        if not changed:
            break
    return hits


def _make_graph_sync_hook(graph, store=None):
    def _hook(op: str, record) -> None:
        nid = record.id
        nid_str = str(nid)
        if op in ("insert", "update"):
            payload = {
                "embedding": list(record.embedding),
                "surface": record.literal_surface,
                "centrality": float(record.centrality),
                "tier": record.tier,
                "pinned": bool(record.pinned),
                "tags": list(getattr(record, "tags", []) or []),
                "language": str(getattr(record, "language", "en") or "en"),
                "aaak_index": str(getattr(record, "aaak_index", "") or ""),
                "created_at": (
                    record.created_at.isoformat()
                    if getattr(record, "created_at", None) else ""
                ),
                "stability": float(getattr(record, "stability", 0.5) or 0.5),
                "salience_level": SALIENCE_LEVEL_RANK.get(
                    getattr(record, "salience_level", "unflagged"), 0
                ),
                "valence": float(getattr(record, "valence", 0.0) or 0.0),
            }
            if nid_str not in graph._node_payload:
                graph.add_node(
                    nid,
                    community_id=None,
                    embedding=payload["embedding"],
                )
            graph.set_node_payload(nid, payload)
            try:
                from iai_mcp import runtime_graph_cache as _rgc
                _rgc.increment_dirty_counter()
            except Exception:  # noqa: BLE001
                pass
            if store is not None:
                try:
                    from iai_mcp.store._rank_index import rank_index_for
                    _rank_handle = rank_index_for(store)
                    _rank_handle.feed(op, record)
                    _rank_handle.resident.evict(record.id)
                    _rank_handle.maybe_fold()
                except Exception as exc:  # noqa: BLE001
                    log.debug("rank_index_feed_failed op=%s: %s", op, exc)
        elif op == "delete":
            graph.remove_node(nid)
            try:
                from iai_mcp import runtime_graph_cache as _rgc
                _rgc.increment_dirty_counter()
            except Exception:  # noqa: BLE001
                pass
            if store is not None:
                try:
                    from iai_mcp.store._rank_index import rank_index_for
                    _rank_handle = rank_index_for(store)
                    _rank_handle.feed(op, record)
                    _rank_handle.resident.evict(record.id)
                    _rank_handle.maybe_fold()
                except Exception as exc:  # noqa: BLE001
                    log.debug("rank_index_feed_failed op=%s: %s", op, exc)
    return _hook


def _detect_communities_isolated(store: MemoryStore, graph, *, with_centrality: bool = False):
    from iai_mcp import runtime_graph_cache

    try:
        result = runtime_graph_cache.compute_assignment_in_child(
            graph, prior_mode="seeded", with_centrality=with_centrality
        )
        if with_centrality:
            assignment, centrality_map = result
            return assignment, centrality_map
        return result
    except (
        runtime_graph_cache.WorkerCrashedError,
        runtime_graph_cache.WorkerTimeoutError,
        BrokenPipeError,
        EOFError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        log.warning(
            "community detection child failed; "
            "falling back to in-process detection: %s",
            exc,
        )
        from iai_mcp.community import detect_communities

        assignment = detect_communities(graph, prior=None, prior_mode="seeded")
        if with_centrality:
            return assignment, None
        return assignment


_BACKGROUND_STORE_WORK_GATE = threading.BoundedSemaphore(1)

_BACKGROUND_GATE_MAX_WAIT_SEC_DEFAULT = 5.0
_BACKGROUND_GATE_MAX_RETRIES_DEFAULT = 3
_BACKGROUND_GATE_BACKOFF_BASE_SEC_DEFAULT = 0.5


@contextmanager
def background_store_work(
    name: str,
    *,
    max_wait_s: float = _BACKGROUND_GATE_MAX_WAIT_SEC_DEFAULT,
    max_retries: int = _BACKGROUND_GATE_MAX_RETRIES_DEFAULT,
    backoff_base_s: float = _BACKGROUND_GATE_BACKOFF_BASE_SEC_DEFAULT,
):
    """Yields False when the gate stayed busy: the caller must SKIP its heavy body and retry on its next cadence."""
    acquired = False
    gate_broken = False
    waited_total = 0.0
    try:
        for attempt in range(max_retries + 1):
            try:
                acquired = _BACKGROUND_STORE_WORK_GATE.acquire(timeout=max_wait_s)
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "background_store_work gate acquire raised for %s "
                    "(attempt %d): %s -- running without the gate",
                    name, attempt, exc,
                )
                acquired = False
                gate_broken = True
                break
            if acquired:
                break
            if attempt < max_retries:
                backoff_s = backoff_base_s * (attempt + 1)
                log.debug(
                    "background_store_work gate busy for %s (attempt %d), "
                    "backing off %.2fs", name, attempt, backoff_s,
                )
                time.sleep(backoff_s)
                waited_total += max_wait_s + backoff_s
        if not acquired and not gate_broken:
            log.warning(
                "background_store_work gate not acquired for %s after %d "
                "retries (~%.1fs waited) -- deferring to the next cycle",
                name, max_retries, waited_total,
            )
        elif acquired:
            log.debug("background_store_work gate acquired for %s", name)
        yield acquired or gate_broken
    finally:
        if acquired:
            _BACKGROUND_STORE_WORK_GATE.release()


_RUNTIME_GRAPH_REBUILD_LOCK = threading.Lock()


def _runtime_graph_rebuild_needed(store: MemoryStore) -> bool:
    from iai_mcp import runtime_graph_cache

    results = runtime_graph_cache.try_load_cache_results(store)
    if results is None:
        return True
    cached_centrality, payload_record_count = results
    if not cached_centrality:
        return True
    if not any(value != 0.0 for value in cached_centrality.values()):
        return True
    if not _within_drift_tolerance(
        payload_record_count, store.active_records_count()
    ):
        return True
    return False


def _rgc_disk_mtime_ns(store: MemoryStore) -> "int | None":
    from iai_mcp import runtime_graph_cache

    try:
        return runtime_graph_cache._cache_path(store).stat().st_mtime_ns
    except (OSError, AttributeError):
        return None


def _warm_graph_bundle_if_valid(store: MemoryStore):
    from iai_mcp import runtime_graph_cache

    memo = getattr(store, "_warm_graph_bundle", None)
    if memo is None:
        return None
    bundle, cache_key, mtime_ns, dirty_at_build, built_mono = memo
    if mtime_ns != _rgc_disk_mtime_ns(store):
        return None
    if cache_key != runtime_graph_cache._cache_key(store):
        return None
    dirty_delta = runtime_graph_cache.get_dirty_counter() - dirty_at_build
    if dirty_delta > runtime_graph_cache._fuse_dirty_threshold(store):
        return None
    if (time.monotonic() - built_mono) > runtime_graph_cache._FUSE_MAX_AGE_SECONDS:
        return None
    return bundle


def _memoize_graph_bundle(store: MemoryStore, bundle) -> None:
    from iai_mcp import runtime_graph_cache

    try:
        store._warm_graph_bundle = (
            bundle,
            runtime_graph_cache._cache_key(store),
            _rgc_disk_mtime_ns(store),
            runtime_graph_cache.get_dirty_counter(),
            time.monotonic(),
        )
    except (AttributeError, OSError, RuntimeError) as exc:
        log.warning("warm graph bundle memoization failed: %s", exc)


_REFRESH_COOLDOWN_SECONDS: float = 120.0


def _refresh_cooldown_s() -> float:
    import os

    raw = os.environ.get("IAI_MCP_GRAPH_REFRESH_COOLDOWN_S")
    if raw is None:
        return _REFRESH_COOLDOWN_SECONDS
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return _REFRESH_COOLDOWN_SECONDS
    return val if val >= 0 else _REFRESH_COOLDOWN_SECONDS


def _refresh_graph_bundle_async(store: MemoryStore) -> "threading.Thread | None":
    now_mono = time.monotonic()
    last = getattr(store, "_graph_refresh_last_mono", 0.0)
    if now_mono - last < _refresh_cooldown_s():
        return None
    latch = getattr(store, "_graph_refresh_inflight", None)
    if latch is None:
        latch = threading.Lock()
        store._graph_refresh_inflight = latch
    if not latch.acquire(blocking=False):
        return None
    store._graph_refresh_last_mono = now_mono

    def _refresh() -> None:
        try:
            with store.count_memo(), _RUNTIME_GRAPH_REBUILD_LOCK:
                if _warm_graph_bundle_if_valid(store) is None:
                    _memoize_graph_bundle(store, _build_runtime_graph_impl(store))
        except Exception:  # noqa: BLE001
            log.warning("background graph refresh failed", exc_info=True)
        finally:
            latch.release()

    t = threading.Thread(target=_refresh, name="graph-bundle-refresh", daemon=True)
    store._graph_refresh_thread = t
    t.start()
    return t


def _flush_buffered_edges_for_build(store: MemoryStore) -> None:
    try:
        from iai_mcp.store import flush_edge_buffer
        flush_edge_buffer(store)
    except Exception as exc:  # noqa: BLE001
        log.debug("edge-buffer flush before graph build failed: %s", exc)


def _replay_runtime_edge(graph, row: dict) -> None:
    src = UUID(row["src"])
    dst = UUID(row["dst"])
    if not graph.has_node(src) or not graph.has_node(dst):
        return
    graph.add_edge(
        src,
        dst,
        weight=float(row["weight"]),
        edge_type=row["edge_type"],
    )


def _shed_reconstruct_is_expensive(store: MemoryStore) -> bool:
    from iai_mcp import runtime_graph_cache

    cached = runtime_graph_cache.try_load(store)
    if cached is None:
        return True
    _, _, cached_node_payload, _, _ = cached
    if not cached_node_payload:
        return True
    return not _within_drift_tolerance(
        len(cached_node_payload), store.active_records_count()
    )


def build_runtime_graph(store: MemoryStore):
    with store.count_memo():
        warm = _warm_graph_bundle_if_valid(store)
        if warm is not None:
            return warm

        memo = getattr(store, "_warm_graph_bundle", None)
        if memo is not None and _rgc_disk_mtime_ns(store) is not None:
            from iai_mcp import runtime_graph_cache
            if (time.monotonic() - memo[4]) <= runtime_graph_cache._FUSE_MAX_AGE_SECONDS:
                _refresh_graph_bundle_async(store)
                return memo[0]

        # Cheap small-corpus reconstruct stays lock-free (warm recall must not block on
        # a peer's rebuild).
        if not _runtime_graph_rebuild_needed(store):
            if _shed_reconstruct_is_expensive(store):
                with _RUNTIME_GRAPH_REBUILD_LOCK:
                    warm = _warm_graph_bundle_if_valid(store)
                    if warm is not None:
                        return warm
                    bundle = _build_runtime_graph_impl(store)
                    _memoize_graph_bundle(store, bundle)
                    return bundle
            bundle = _build_runtime_graph_impl(store)
            _memoize_graph_bundle(store, bundle)
            return bundle

        with _RUNTIME_GRAPH_REBUILD_LOCK:
            warm = _warm_graph_bundle_if_valid(store)
            if warm is not None:
                return warm
            bundle = _build_runtime_graph_impl(store)
            _memoize_graph_bundle(store, bundle)
            return bundle


def _build_runtime_graph_impl(store: MemoryStore):
    from iai_mcp.graph import MemoryGraph
    from iai_mcp.richclub import rich_club_nodes
    from iai_mcp import runtime_graph_cache

    graph = MemoryGraph()

    cached = runtime_graph_cache.try_load(store)
    assignment = None
    rich_club = None
    cached_node_payload: dict[str, dict] | None = None
    cached_max_degree: int = 0
    if cached is not None:
        assignment, rich_club, cached_node_payload, cached_max_degree, _ = cached

    cache_results = runtime_graph_cache.try_load_cache_results(store)
    cached_centrality: dict | None = None
    cached_payload_record_count = 0
    if cache_results is not None:
        cached_centrality, cached_payload_record_count = cache_results

    records_count = store.active_records_count()
    cache_results_fresh = (
        assignment is not None
        and cached_centrality is not None
        and len(cached_centrality) > 0
        and _within_drift_tolerance(cached_payload_record_count, records_count)
    )

    use_cached_payload = (
        cached_node_payload is not None
        and len(cached_node_payload) > 0
        and _within_drift_tolerance(len(cached_node_payload), records_count)
    )

    if use_cached_payload:
        for nid, payload in cached_node_payload.items():
            graph.add_node(
                UUID(nid),
                community_id=None,
                embedding=_payload_embedding(payload),
            )
            graph.set_node_payload(nid, {
                "embedding": _payload_embedding(payload),
                "surface": payload.get("surface", ""),
                "centrality": float(payload.get("centrality") or 0.0),
                "tier": payload.get("tier", "episodic"),
                "pinned": bool(payload.get("pinned", False)),
                "tags": list(payload.get("tags") or []),
                "language": str(payload.get("language", "en") or "en"),
                "aaak_index": str(payload.get("aaak_index", "") or ""),
                "created_at": str(payload.get("created_at", "") or ""),
                "stability": float(payload.get("stability", 0.5) or 0.5),
                "valence": float(payload.get("valence") or 0.0),
            })
    else:
        decrypt_fail_events = 0
        decrypt_fail_unique: set[str] = set()
        stream_cols = [
            "id",
            "embedding",
            "community_id",
            "embedding_pending",
            "literal_surface",
            "tier",
            "centrality",
            "pinned",
            "tags_json",
            "language",
            "aaak_index",
            "created_at",
            "stability",
            "valence",
        ]
        active_where = (
            "tombstoned_at IS NULL AND COALESCE(embedding_pending, 0) = 0"
        )
        _chunk_rows = _graph_stream_chunk_rows()
        _rows_since_yield = 0
        for row in store.iter_record_columns(
            stream_cols, batch_size=1024, where=active_where
        ):
            _rows_since_yield += 1
            if _rows_since_yield >= _chunk_rows:
                _yield_to_event_loop()
                _rows_since_yield = 0
            if int(row.get("embedding_pending") or 0) != 0:
                continue
            rid = UUID(row["id"])
            _comm_raw = row.get("community_id")
            community_id = UUID(_comm_raw) if _comm_raw else None
            _emb_raw = row.get("embedding")
            embedding = (
                list(_emb_raw)
                if _emb_raw is not None
                else [0.0] * EMBED_DIM
            )
            literal_raw = row.get("literal_surface") or ""
            try:
                from iai_mcp.crypto import is_encrypted
                if is_encrypted(literal_raw):
                    literal_raw = store._decrypt_for_record(rid, literal_raw)
            except Exception:  # noqa: BLE001
                rid_s = str(rid)
                decrypt_fail_events += 1
                decrypt_fail_unique.add(rid_s)
                now_m = time.monotonic()
                last_m = _GRAPH_DECRYPT_WARN_LAST.get(rid_s, 0.0)
                if now_m - last_m >= _GRAPH_DECRYPT_WARN_INTERVAL_SEC:
                    _GRAPH_DECRYPT_WARN_LAST[rid_s] = now_m
                    log.warning(
                        "graph_build_decrypt_failed",
                        extra={"record_id": rid_s},
                    )
                continue

            tier = row.get("tier") or "episodic"
            centrality = float(row.get("centrality") or 0.0)
            pinned = bool(row.get("pinned") or False)
            tags_raw = row.get("tags_json") or "[]"
            try:
                import json as _json
                tags_list = _json.loads(tags_raw) if isinstance(tags_raw, str) else list(tags_raw)
                if not isinstance(tags_list, list):
                    tags_list = []
            except (ValueError, TypeError):
                tags_list = []
            language = str(row.get("language") or "en")

            graph.add_node(
                rid,
                community_id=community_id,
                embedding=embedding,
            )
            _rank_fields = {
                "aaak_index": str(row.get("aaak_index") or ""),
                "created_at": str(row.get("created_at") or ""),
                "stability": float(row.get("stability") or 0.5),
                "valence": float(row.get("valence") or 0.0),
            }
            graph.set_node_payload(rid, {
                "embedding": list(embedding),
                "surface": str(literal_raw),
                "centrality": centrality,
                "tier": str(tier),
                "pinned": pinned,
                "tags": list(tags_list),
                "language": language,
                **_rank_fields,
            })

        if decrypt_fail_events > 0:
            log.warning(
                "graph_build_decrypt_failed_summary",
                extra={
                    "unique_records": len(decrypt_fail_unique),
                    "total_skip_events": decrypt_fail_events,
                },
            )

    _flush_buffered_edges_for_build(store)
    edges_query = (
        store.db.open_table("edges")
        .search()
        .select(["src", "dst", "weight", "edge_type"])
    )
    _edge_chunk_rows = _graph_stream_chunk_rows()
    _edge_rows_since_yield = 0
    for batch in edges_query.to_batches(batch_size=2048):
        for row in batch.to_pylist():
            _edge_rows_since_yield += 1
            if _edge_rows_since_yield >= _edge_chunk_rows:
                _yield_to_event_loop()
                _edge_rows_since_yield = 0
            _replay_runtime_edge(graph, row)

    try:
        deg_values = [d for _, d in graph.degrees()]
        max_degree = max(deg_values) if deg_values else 0
    except (ValueError, RuntimeError, AttributeError):
        max_degree = cached_max_degree
    if max_degree == 0 and cached_max_degree > 0:
        max_degree = cached_max_degree
    graph._max_degree = int(max_degree)

    def _apply_centrality_map(centrality_map) -> None:
        for rid, cval in centrality_map.items():
            nid_str = str(rid)
            if nid_str in graph._node_payload:
                graph.set_node_centrality(rid, float(cval))

    child_centrality = None
    recompute_rich_club = False
    if assignment is None:
        assignment, child_centrality = _detect_communities_isolated(
            store, graph, with_centrality=True
        )
        recompute_rich_club = True

    resolved_centrality: dict = {}
    if cache_results_fresh and cached_centrality is not None:
        _apply_centrality_map(cached_centrality)
        resolved_centrality = dict(cached_centrality)
        needs_centrality = False
    else:
        needs_centrality = True
        if use_cached_payload and cached_node_payload is not None:
            any_nonzero = any(
                float(p.get("centrality") or 0.0) != 0.0
                for p in cached_node_payload.values()
            )
            needs_centrality = not any_nonzero
            if not needs_centrality:
                resolved_centrality = {
                    UUID(nid): float(p.get("centrality") or 0.0)
                    for nid, p in cached_node_payload.items()
                }
    centrality_degraded = False
    if needs_centrality:
        if child_centrality is not None:
            _apply_centrality_map(child_centrality)
            resolved_centrality = dict(child_centrality)
        else:
            try:
                centrality_map = runtime_graph_cache.compute_centrality_in_child(
                    graph
                )
                _apply_centrality_map(centrality_map)
                resolved_centrality = dict(centrality_map)
            except (
                runtime_graph_cache.WorkerCrashedError,
                runtime_graph_cache.WorkerTimeoutError,
                BrokenPipeError,
                EOFError,
                OSError,
                RuntimeError,
                ValueError,
            ) as exc:
                last_good = runtime_graph_cache.load_last_good_centrality(store)
                if last_good:
                    log.warning(
                        "centrality child failed; serving last-good cached "
                        "centrality (%d nodes), will retry next cycle: %s",
                        len(last_good),
                        exc,
                    )
                    _apply_centrality_map(last_good)
                    resolved_centrality = dict(last_good)
                else:
                    log.warning(
                        "centrality child failed and no cached centrality is "
                        "available; serving neutral centrality (cosine-led "
                        "seeds), will retry next cycle: %s",
                        exc,
                    )
                    resolved_centrality = {}
                    for nid in graph.iter_nodes():
                        graph.set_node_centrality(nid, 0.0)
                        resolved_centrality[nid] = 0.0
                centrality_degraded = True

    if recompute_rich_club:
        rich_club = rich_club_nodes(
            graph, percent=0.10, centrality=resolved_centrality
        )

    if not centrality_degraded and (cached_node_payload is None or needs_centrality):
        runtime_graph_cache.save(
            store, assignment, rich_club,
            node_payload=graph._node_payload,
            max_degree=int(getattr(graph, "_max_degree", 0) or 0),
        )

    try:
        store.register_graph_sync_hook(_make_graph_sync_hook(graph, store))
    except (AttributeError, TypeError, RuntimeError) as exc:
        log.warning("graph_sync_hook registration failed: %s", exc)

    if not hasattr(graph, "_max_degree"):
        graph._max_degree = 0

    graph._centrality_resolved = True

    return graph, assignment, rich_club


def _parse_record_timestamp(raw: Any) -> "datetime | None":
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if hasattr(raw, "to_pydatetime"):
        dt = raw.to_pydatetime()
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def build_runtime_graph_incremental(store: MemoryStore):
    from iai_mcp import runtime_graph_cache
    from iai_mcp.graph import MemoryGraph

    with store.count_memo():
        cached = runtime_graph_cache.try_load(store)
        if cached is None:
            return build_runtime_graph(store)

        assignment, rich_club, cached_node_payload, cached_max_degree, _node_degrees = cached
        cache_results = runtime_graph_cache.try_load_cache_results(store)
        if cache_results is None:
            return build_runtime_graph(store)
        cached_centrality, cached_payload_record_count = cache_results

        if not cached_node_payload:
            return build_runtime_graph(store)

        records_count = store.active_records_count()
        if not _within_drift_tolerance(cached_payload_record_count, records_count):
            return build_runtime_graph(store)

        cache_saved_at: "datetime | None" = None
        try:
            raw_cache_data = runtime_graph_cache._load_and_decrypt_cache(store)
            if raw_cache_data is not None:
                cache_saved_at = _parse_record_timestamp(raw_cache_data.get("saved_at"))
        except Exception:  # noqa: BLE001
            cache_saved_at = None

        graph = MemoryGraph()
        for nid, payload in cached_node_payload.items():
            graph.add_node(
                UUID(nid),
                community_id=None,
                embedding=_payload_embedding(payload),
            )
            graph.set_node_payload(nid, {
                "embedding": _payload_embedding(payload),
                "surface": payload.get("surface", ""),
                "centrality": float(payload.get("centrality") or 0.0),
                "tier": payload.get("tier", "episodic"),
                "pinned": bool(payload.get("pinned", False)),
                "tags": list(payload.get("tags") or []),
                "language": str(payload.get("language", "en") or "en"),
                "aaak_index": str(payload.get("aaak_index", "") or ""),
                "created_at": str(payload.get("created_at", "") or ""),
                "stability": float(payload.get("stability", 0.5) or 0.5),
                "valence": float(payload.get("valence") or 0.0),
            })
        node_payload_for_cache = dict(cached_node_payload)
        cached_ids = set(node_payload_for_cache.keys())

        stream_cols = [
            "id",
            "embedding",
            "community_id",
            "embedding_pending",
            "literal_surface",
            "tier",
            "centrality",
            "pinned",
            "tags_json",
            "language",
            "aaak_index",
            "created_at",
            "stability",
            "valence",
            "updated_at",
            "tombstoned_at",
        ]
        chunk_rows = _graph_stream_chunk_rows()
        rows_since_yield = 0
        seen_active_ids: set[str] = set()
        decrypt_fail_events = 0
        for row in store.iter_record_columns(stream_cols, batch_size=1024):
            rows_since_yield += 1
            if rows_since_yield >= chunk_rows:
                _yield_to_event_loop()
                rows_since_yield = 0

            rid_s = str(row["id"])
            tombstoned = row.get("tombstoned_at") is not None
            pending = int(row.get("embedding_pending") or 0) != 0

            if tombstoned or pending:
                if rid_s in node_payload_for_cache:
                    graph.remove_node(rid_s)
                    node_payload_for_cache.pop(rid_s, None)
                continue

            seen_active_ids.add(rid_s)

            row_updated_at = _parse_record_timestamp(row.get("updated_at"))
            is_new = rid_s not in cached_ids
            is_changed = (
                is_new
                or cache_saved_at is None
                or row_updated_at is None
                or row_updated_at > cache_saved_at
            )
            if not is_changed:
                continue

            rid = UUID(rid_s)
            _comm_raw = row.get("community_id")
            community_id = UUID(_comm_raw) if _comm_raw else None
            _emb_raw = row.get("embedding")
            embedding = (
                list(_emb_raw) if _emb_raw is not None else [0.0] * EMBED_DIM
            )
            literal_raw = row.get("literal_surface") or ""
            try:
                from iai_mcp.crypto import is_encrypted
                if is_encrypted(literal_raw):
                    literal_raw = store._decrypt_for_record(rid, literal_raw)
            except Exception:  # noqa: BLE001
                decrypt_fail_events += 1
                continue

            tier = row.get("tier") or "episodic"
            centrality = float(row.get("centrality") or 0.0)
            pinned = bool(row.get("pinned") or False)
            tags_raw = row.get("tags_json") or "[]"
            try:
                import json as _json
                tags_list = (
                    _json.loads(tags_raw)
                    if isinstance(tags_raw, str)
                    else list(tags_raw)
                )
                if not isinstance(tags_list, list):
                    tags_list = []
            except (ValueError, TypeError):
                tags_list = []
            language = str(row.get("language") or "en")

            payload = {
                "embedding": list(embedding),
                "surface": str(literal_raw),
                "centrality": centrality,
                "tier": str(tier),
                "pinned": pinned,
                "tags": list(tags_list),
                "language": language,
                "aaak_index": str(row.get("aaak_index") or ""),
                "created_at": str(row.get("created_at") or ""),
                "stability": float(row.get("stability") or 0.5),
                "valence": float(row.get("valence") or 0.0),
            }
            graph.add_node(rid, community_id=community_id, embedding=embedding)
            graph.set_node_payload(rid, payload)
            node_payload_for_cache[rid_s] = payload

        if decrypt_fail_events > 0:
            log.warning(
                "graph_build_incremental_decrypt_failed_summary",
                extra={"total_skip_events": decrypt_fail_events},
            )

        for stale_id in cached_ids - seen_active_ids:
            if stale_id in node_payload_for_cache:
                graph.remove_node(stale_id)
                node_payload_for_cache.pop(stale_id, None)

        _flush_buffered_edges_for_build(store)
        edges_query = (
            store.db.open_table("edges")
            .search()
            .select(["src", "dst", "weight", "edge_type"])
        )
        edge_rows_since_yield = 0
        edge_chunk_rows = _graph_stream_chunk_rows()
        for batch in edges_query.to_batches(batch_size=2048):
            for row in batch.to_pylist():
                edge_rows_since_yield += 1
                if edge_rows_since_yield >= edge_chunk_rows:
                    _yield_to_event_loop()
                    edge_rows_since_yield = 0
                _replay_runtime_edge(graph, row)

        try:
            deg_values = [d for _, d in graph.degrees()]
            max_degree = max(deg_values) if deg_values else 0
        except (ValueError, RuntimeError, AttributeError):
            max_degree = cached_max_degree
        if max_degree == 0 and cached_max_degree > 0:
            max_degree = cached_max_degree
        graph._max_degree = int(max_degree)

        resolved_centrality: dict = {}
        for nid_s in node_payload_for_cache:
            try:
                nid = UUID(nid_s)
            except (ValueError, TypeError):
                continue
            cval = float(cached_centrality.get(nid, 0.0)) if cached_centrality else 0.0
            graph.set_node_centrality(nid, cval)
            resolved_centrality[nid] = cval
            node_payload_for_cache[nid_s]["centrality"] = cval

        graph._centrality_resolved = True

        runtime_graph_cache.save(
            store, assignment, rich_club,
            node_payload=node_payload_for_cache,
            max_degree=int(getattr(graph, "_max_degree", 0) or 0),
        )

        try:
            store.register_graph_sync_hook(_make_graph_sync_hook(graph, store))
        except (AttributeError, TypeError, RuntimeError) as exc:
            log.warning("graph_sync_hook registration failed: %s", exc)

        return graph, assignment, rich_club

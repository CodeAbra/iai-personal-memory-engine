"""The awake recall path must never import this module."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import timezone
from pathlib import Path
from typing import Any

import numpy as np

from iai_mcp.model_attribution import normalize_model

logger = logging.getLogger(__name__)

WORKING_TIER_MAX_SLOTS: int = 5

WORKING_TIER_PARK_SLOTS: int = 4

WORKING_TIER_IDLE_CLOSE_SEC: float = 3600

WORKING_TIER_MAX_GOAL_CHARS: int = 512

WORKING_TIER_GOAL_DRIFT_COS_THRESHOLD: float = 0.5

WORKING_TIER_GOAL_DRIFT_RUN_MIN: int = 3

WORKING_TIER_GOAL_DRIFT_COOLDOWN_MIN: int = 5

_WORKING_TIER_ROLES: tuple[str, ...] = ("GOAL", "SUBGOAL", "HYPOTHESIS", "RESULT", "FOCUS")

_CONSOLIDATION_CUE: str = "working-tier consolidation"


@dataclass
class WorkingSetEntry:
    goal: str
    open_subgoals: list[str] = field(default_factory=list)
    closed_subgoals: list[str] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    focus: str = ""
    raw_sensory: list[str] = field(default_factory=list)
    session_id: str = "-"
    last_turn_ts: float = 0.0
    next_action: str = ""
    raw_sensory_models: list[str | None] = field(
        default_factory=list,
        kw_only=True,
    )
    goal_embedding: list[float] | None = field(default=None, kw_only=True)
    goal_drift_run: int = field(default=0, kw_only=True)
    goal_drift_cooldown: int = field(default=0, kw_only=True)

_lock = threading.Lock()
_FOCAL: WorkingSetEntry | None = None
_PARKED: "OrderedDict[str, WorkingSetEntry]" = OrderedDict()
_HIDDEN: set[str] = set()


WORKING_TIER_CACHE_ENV = "IAI_MCP_WORKING_TIER_CACHE"

_LEGACY_SNAPSHOT_NAME = ".working-tier.cached.md"

_legacy_swept = False


def _sanitize_session_id(session_id: str) -> str:
    sid = "".join(ch for ch in (session_id or "-") if ch.isalnum() or ch in "-_")[:64]
    return sid or "-"


def _cache_path(store: Any = None, session_id: str = "-") -> Path:
    env = os.environ.get(WORKING_TIER_CACHE_ENV)
    if env:
        return Path(env)
    root = getattr(store, "root", None)
    base = Path(root) if root is not None else Path.home() / ".iai-mcp"
    return base / f".working-tier.{_sanitize_session_id(session_id)}.cached.md"


def working_tier_cache_paths(base: "Path | str") -> list[Path]:
    try:
        return sorted(Path(base).glob(".working-tier.*.cached.md"))
    except OSError:
        return []


def _record_model(record: Any) -> str | None:
    try:
        for entry in getattr(record, "provenance", None) or []:
            value = entry.get("model") if isinstance(entry, dict) else None
            model = normalize_model(value)
            if model:
                return model
    except Exception:  # noqa: BLE001
        pass
    return None


def _repair_raw_sensory_models(entry: WorkingSetEntry) -> list[str | None]:
    models = getattr(entry, "raw_sensory_models", None)
    if not isinstance(models, list):
        models = []
        entry.raw_sensory_models = models
    while len(entry.raw_sensory) > WORKING_TIER_MAX_SLOTS:
        del entry.raw_sensory[0]
    while len(models) > len(entry.raw_sensory):
        del models[0]
    if len(models) < len(entry.raw_sensory):
        models[:0] = [None] * (len(entry.raw_sensory) - len(models))
    for index, model in enumerate(models):
        models[index] = normalize_model(model)
    return models


def _append_raw_sensory(
    entry: WorkingSetEntry,
    text: str,
    model: object = None,
) -> None:
    sidecar_was_malformed = not isinstance(
        getattr(entry, "raw_sensory_models", None), list
    )
    models = _repair_raw_sensory_models(entry)
    if text in entry.raw_sensory:
        index = entry.raw_sensory.index(text)
        normalized_model = normalize_model(model)
        if (
            not sidecar_was_malformed
            and models[index] is None
            and normalized_model is not None
        ):
            models[index] = normalized_model
        return
    entry.raw_sensory.append(text)
    models.append(normalize_model(model))
    while len(entry.raw_sensory) > WORKING_TIER_MAX_SLOTS:
        del entry.raw_sensory[0]
        del models[0]


def _render_snapshot(entry: WorkingSetEntry) -> str:
    lines = [
        "# Working tier — active task",
        f"session: {entry.session_id}",
        f"goal: {entry.goal}",
        f"next action: {entry.next_action or '(none)'}",
    ]
    if entry.open_subgoals:
        lines.append("open subgoals:")
        lines += [f"- {s}" for s in entry.open_subgoals]
    if entry.hypotheses:
        lines.append("hypotheses:")
        lines += [f"- {h}" for h in entry.hypotheses]
    if entry.results:
        lines.append("results:")
        lines += [f"- {r}" for r in entry.results]
    if entry.focus:
        lines.append(f"focus: {entry.focus}")
    if entry.raw_sensory:
        lines.append("recent turns:")
        models = _repair_raw_sensory_models(entry)
        lines += [
            f"- {'[model:' + model + '] ' if model else ''}{text}"
            for text, model in zip(entry.raw_sensory, models)
        ]
    return "\n".join(lines) + "\n"


def _sweep_legacy_snapshot(base: Path) -> None:
    global _legacy_swept
    if _legacy_swept:
        return
    _legacy_swept = True
    try:
        (base / _LEGACY_SNAPSHOT_NAME).unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        logger.debug("working_tier legacy snapshot sweep failed: %s", exc)


def _write_snapshot(store: Any, entry: WorkingSetEntry) -> None:
    try:
        path = _cache_path(store, entry.session_id)
        with _lock:
            text = _render_snapshot(entry)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not os.environ.get(WORKING_TIER_CACHE_ENV):
            _sweep_legacy_snapshot(path.parent)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001
        logger.debug("working_tier snapshot persist failed: %s", exc)


def _persist_entry(store: Any, entry: WorkingSetEntry, *, allow_downgrade: bool = False) -> None:
    _write_snapshot(store, entry)

    try:
        from iai_mcp import session

        session.write_continuity_cache(
            store, allow_downgrade=allow_downgrade, session_id=entry.session_id,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("working_tier continuity cache refresh failed: %s", exc)


def _remove_snapshot(store: Any, session_id: str) -> None:
    """A closed task must not stay readable as active."""
    try:
        _cache_path(store, session_id).unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        logger.debug("working_tier snapshot removal failed: %s", exc)


def _reset() -> None:
    global _FOCAL
    with _lock:
        _FOCAL = None
        _PARKED.clear()
        _HIDDEN.clear()


def _as_captured(text: str) -> str:
    from iai_mcp.capture import MAX_CAPTURE_LEN

    return text.strip()[:MAX_CAPTURE_LEN].strip()


def _drop_text_locked(entry: WorkingSetEntry, text: str) -> None:
    """Caller must hold _lock."""
    for name in ("goal", "focus", "next_action"):
        if getattr(entry, name) == text[:WORKING_TIER_MAX_GOAL_CHARS]:
            setattr(entry, name, "")
    models = _repair_raw_sensory_models(entry)
    for index in reversed(range(len(entry.raw_sensory))):
        if _as_captured(entry.raw_sensory[index]) == text:
            del entry.raw_sensory[index]
            del models[index]


def _snapshot_holds(path: Path, text: str) -> bool:
    flat = " ".join(text[:WORKING_TIER_MAX_GOAL_CHARS].split())
    try:
        held = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return bool(flat) and flat in " ".join(held.split())


def hide_text(store: Any, text: str) -> None:
    from iai_mcp import session

    text = _as_captured(text)
    with _lock:
        _HIDDEN.add(text)
        entries = [e for e in (*_PARKED.values(), _FOCAL) if e is not None]
        for entry in entries:
            _drop_text_locked(entry, text)
    session.drop_from_continuity_cache(store, text[:WORKING_TIER_MAX_GOAL_CHARS])
    tasks = {_cache_path(store, e.session_id): e for e in entries}
    for path in {_cache_path(store), *working_tier_cache_paths(store.root)}:
        if not _snapshot_holds(path, text):
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("%s still holds a hidden record: %s", path, exc)
        if path in tasks:
            _write_snapshot(store, tasks[path])


def unhide_text(text: str) -> None:
    with _lock:
        _HIDDEN.discard(_as_captured(text))


def _bounded_append(items: list[str], value: str, *, max_slots: int, allow_evict: bool) -> None:
    items.append(value)
    if len(items) > max_slots:
        if allow_evict:
            del items[0]
        else:
            raise ValueError(
                f"working tier slot overflow: {len(items)} > {max_slots}; "
                "durable results must be consolidated via close_task, not dropped"
            )


def _record_session_id(record: Any) -> str:
    provenance = getattr(record, "provenance", None) or []
    if provenance:
        try:
            return provenance[0].get("session_id", "-") or "-"
        except Exception:  # noqa: BLE001
            return "-"
    return "-"


def _park_focal_locked() -> tuple[WorkingSetEntry, list[str], list[WorkingSetEntry]]:
    """Caller must hold _lock and guarantee _FOCAL is not None."""
    global _FOCAL
    entry = _FOCAL
    assert entry is not None
    durables = list(entry.results) + list(entry.closed_subgoals)
    entry.results.clear()
    entry.closed_subgoals.clear()
    _PARKED[entry.session_id] = entry
    _PARKED.move_to_end(entry.session_id)
    _FOCAL = None
    evicted: list[WorkingSetEntry] = []
    while len(_PARKED) > WORKING_TIER_PARK_SLOTS:
        _, old = _PARKED.popitem(last=False)
        evicted.append(old)
    return entry, durables, evicted


def open_task(goal: str, *, session_id: str = "-") -> WorkingSetEntry:
    global _FOCAL
    stale: WorkingSetEntry | None = None
    evicted: list[WorkingSetEntry] = []
    with _lock:
        prior = _FOCAL
        if prior is not None:
            if prior.session_id == session_id:
                stale = prior
                _FOCAL = None
            else:
                _PARKED[prior.session_id] = prior
                _PARKED.move_to_end(prior.session_id)
                _FOCAL = None
                while len(_PARKED) > WORKING_TIER_PARK_SLOTS:
                    _, old = _PARKED.popitem(last=False)
                    evicted.append(old)
        prior_parked = _PARKED.pop(session_id, None)
        if prior_parked is not None:
            evicted.append(prior_parked)
        entry = WorkingSetEntry(goal=goal.strip(), session_id=session_id, last_turn_ts=time.time())
        _FOCAL = entry

    # Consolidation may re-enter store.insert() -> _feed_working -> update_from_record,
    # which must be able to acquire _lock again — never call _consolidate while holding it
    # (lock is not re-entrant).
    if stale is not None:
        _consolidate_detached(stale, store=None)
    for old in evicted:
        _consolidate_detached(old, store=None)
        _remove_snapshot(None, old.session_id)

    return entry


def update_task(
    *,
    goal: str | None = None,
    sub_goal: str | None = None,
    hypothesis: str | None = None,
    result: str | None = None,
    focus: str | None = None,
    close_sub_goal: str | None = None,
    next_action: str | None = None,
    session_id: str | None = None,
    store: Any = None,
    explicit_clear: bool = False,
) -> WorkingSetEntry | None:
    with _lock:
        entry = _select_entry_locked(session_id)
        if entry is None:
            return None
        if goal is not None and goal.strip():
            new_goal = goal.strip()[:WORKING_TIER_MAX_GOAL_CHARS]
            if new_goal != entry.goal:
                entry.goal_embedding = None
                entry.goal_drift_run = 0
                entry.goal_drift_cooldown = 0
            entry.goal = new_goal
        if sub_goal is not None:
            _bounded_append(
                entry.open_subgoals, sub_goal.strip(),
                max_slots=WORKING_TIER_MAX_SLOTS, allow_evict=True,
            )
        if hypothesis is not None:
            _bounded_append(
                entry.hypotheses, hypothesis.strip(),
                max_slots=WORKING_TIER_MAX_SLOTS, allow_evict=True,
            )
        if result is not None:
            _bounded_append(
                entry.results, result.strip(),
                max_slots=WORKING_TIER_MAX_SLOTS, allow_evict=False,
            )
        if focus is not None:
            entry.focus = focus.strip()[:WORKING_TIER_MAX_GOAL_CHARS]
        if next_action is not None:
            entry.next_action = next_action.strip()[:WORKING_TIER_MAX_GOAL_CHARS]
        if close_sub_goal is not None:
            marker = close_sub_goal.strip()
            if marker in entry.open_subgoals:
                entry.open_subgoals.remove(marker)
            _bounded_append(
                entry.closed_subgoals, marker,
                max_slots=WORKING_TIER_MAX_SLOTS, allow_evict=False,
            )

    # _persist_entry acquires _lock itself -- must run after release above, never inside the
    # with-block (the lock is not re-entrant).
    if store is not None:
        _persist_entry(store, entry, allow_downgrade=explicit_clear)
    return entry


def _select_entry_locked(session_id: str | None) -> WorkingSetEntry | None:
    """Caller must hold _lock. session_id=None means the focal task; a named session sees ONLY its own task (focal or parked) — reading never switches focus and never surfaces another session's task."""
    if session_id is None:
        return _FOCAL
    if _FOCAL is not None and _FOCAL.session_id == session_id:
        return _FOCAL
    return _PARKED.get(session_id)


def read_task(
    *, session_id: str | None = None, fold_sensory: bool = True,
) -> WorkingSetEntry | None:
    # _fold_sensory_tail never re-enters _lock (the sensory tier does not call back into the
    # working tier), so holding the lock across it cannot deadlock.
    with _lock:
        entry = _select_entry_locked(session_id)
        if entry is None:
            return None
        if not fold_sensory:
            return entry
        try:
            _fold_sensory_tail(entry, entry.session_id)
        except Exception as exc:  # noqa: BLE001
            logger.debug("working_tier read_task sensory fold failed: %s", exc)
        return entry


def _fold_sensory_tail(entry: WorkingSetEntry, session_id: str) -> None:
    from iai_mcp.sensory import sensory_pending

    pending = sensory_pending(session_id=session_id)
    for item in pending:
        text = None
        model = None
        if isinstance(item, dict):
            text = item.get("text") or item.get("literal_surface")
            model = item.get("model")
        elif isinstance(item, str):
            text = item
        if text and _as_captured(text) not in _HIDDEN:
            _append_raw_sensory(entry, text, model)


def populate_from_sensory(session_id: str) -> WorkingSetEntry | None:
    with _lock:
        entry = _FOCAL
        if entry is None:
            return None
        _fold_sensory_tail(entry, session_id)
        return entry


def _turn_ts(record: Any) -> float:
    created_at = getattr(record, "created_at", None)
    if created_at is None:
        return time.time()
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return created_at.timestamp()


def _literal_surface_of(record: Any) -> str:
    text = getattr(record, "literal_surface", None)
    return text if isinstance(text, str) else ""


def _cosine_distance(a: list[float], b: list[float]) -> float:
    av = np.asarray(a, dtype=np.float32)
    bv = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(av))
    nb = float(np.linalg.norm(bv))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return 1.0 - float(np.dot(av, bv) / (na * nb))


def _goal_embedding(store: Any, goal: str) -> list[float] | None:
    if getattr(store, "db", None) is None:
        return None
    try:
        from iai_mcp.embed import embedder_for_store

        embedder = embedder_for_store(store)
        return embedder.embed(goal)
    except Exception as exc:  # noqa: BLE001
        logger.debug("working_tier goal embedding failed: %s", exc)
        return None


def _is_own_consolidation_write(record: Any) -> bool:
    """Such a write must not re-enter the working tier's feed — otherwise closing a task would immediately reopen one seeded with the just-closed content."""
    provenance = getattr(record, "provenance", None) or []
    if not provenance:
        return False
    try:
        return provenance[0].get("cue") == _CONSOLIDATION_CUE
    except Exception:  # noqa: BLE001
        return False


_DURABLE_PROVENANCE: dict[str, bool] = {"working_tier_durable": True}


def _consolidate_durables(texts: list[str], store: Any) -> tuple[list[str], list[str]]:
    from iai_mcp import capture

    consolidated: list[str] = []
    undelivered: list[str] = []
    for durable_text in texts:
        try:
            outcome = capture.capture_turn(
                store,
                cue=_CONSOLIDATION_CUE,
                text=durable_text,
                tier="episodic",
                role="assistant",
                provenance_extra=_DURABLE_PROVENANCE,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "working_tier consolidation failed for a durable result: %s", exc
            )
            undelivered.append(durable_text)
            continue
        if outcome.get("status") in ("inserted", "reinforced"):
            record_id = outcome.get("record_id")
            if record_id:
                consolidated.append(record_id)
        else:
            undelivered.append(durable_text)
    return consolidated, undelivered


def _consolidate_detached(entry: WorkingSetEntry, *, store: Any) -> dict[str, Any]:
    if store is None:
        if entry.results:
            logger.debug(
                "working_tier consolidation skipped (no store available); "
                "%d result(s) not persisted", len(entry.results),
            )
        return {
            "status": "closed",
            "consolidated": [],
            "undelivered": list(entry.results) + list(entry.closed_subgoals),
            "reason": "no_store",
        }

    consolidated, undelivered = _consolidate_durables(
        list(entry.results) + list(entry.closed_subgoals), store
    )

    if undelivered:
        logger.warning(
            "working_tier consolidation: %d durable result(s) undelivered",
            len(undelivered),
        )
        return {
            "status": "partial",
            "consolidated": consolidated,
            "undelivered": undelivered,
        }
    return {"status": "closed", "consolidated": consolidated}


def _refresh_continuity_cache_on_close(store: Any) -> None:
    if getattr(store, "root", None) is None:
        return
    try:
        from iai_mcp import session

        session.write_continuity_cache(store, allow_downgrade=True)
    except Exception as exc:  # noqa: BLE001
        logger.debug("working_tier close_task continuity cache refresh failed: %s", exc)


def close_task(store: Any = None) -> dict[str, Any]:
    global _FOCAL
    with _lock:
        entries: list[WorkingSetEntry] = []
        if _FOCAL is not None:
            entries.append(_FOCAL)
        entries.extend(_PARKED.values())
        _FOCAL = None
        _PARKED.clear()

    if not entries:
        _remove_snapshot(store, "-")
        _refresh_continuity_cache_on_close(store)
        return {"status": "no_active_task", "consolidated": []}

    consolidated: list[str] = []
    undelivered: list[str] = []
    for entry in entries:
        outcome = _consolidate_detached(entry, store=store)
        consolidated.extend(outcome.get("consolidated") or [])
        undelivered.extend(outcome.get("undelivered") or [])
        _remove_snapshot(store, entry.session_id)

    _refresh_continuity_cache_on_close(store)

    if store is None:
        result: dict[str, Any] = {
            "status": "closed",
            "consolidated": consolidated,
            "undelivered": undelivered,
            "reason": "no_store",
        }
        return result
    if undelivered:
        return {
            "status": "partial",
            "consolidated": consolidated,
            "undelivered": undelivered,
        }
    return {"status": "closed", "consolidated": consolidated}


def _open_fresh_entry_locked(record: Any) -> WorkingSetEntry:
    """Caller must hold _lock."""
    global _FOCAL
    now = _turn_ts(record)
    goal = _literal_surface_of(record).strip()[:WORKING_TIER_MAX_GOAL_CHARS]
    entry = WorkingSetEntry(
        goal=goal, session_id=_record_session_id(record), last_turn_ts=now
    )
    _FOCAL = entry
    return entry


def update_from_record(record: Any, *, store: Any = None) -> None:
    try:
        if _is_own_consolidation_write(record):
            return

        now = _turn_ts(record)
        if (time.time() - now) > WORKING_TIER_IDLE_CLOSE_SEC:
            return

        sid = _record_session_id(record)
        closed: list[WorkingSetEntry] = []
        parked: WorkingSetEntry | None = None
        parked_durables: list[str] = []

        with _lock:
            global _FOCAL
            entry = _FOCAL
            if entry is not None and (now - entry.last_turn_ts) > WORKING_TIER_IDLE_CLOSE_SEC:
                closed.append(entry)
                _FOCAL = None
                entry = None
            for key in [
                k for k, e in _PARKED.items()
                if (now - e.last_turn_ts) > WORKING_TIER_IDLE_CLOSE_SEC
            ]:
                closed.append(_PARKED.pop(key))

            if entry is not None and entry.session_id != sid:
                parked, parked_durables, evicted = _park_focal_locked()
                closed.extend(evicted)
                restored = _PARKED.pop(sid, None)
                if restored is not None:
                    _FOCAL = restored
                entry = _FOCAL

            if entry is None:
                entry = _open_fresh_entry_locked(record)

            text = _literal_surface_of(record)
            if text:
                if not entry.goal:
                    entry.goal = text.strip()[:WORKING_TIER_MAX_GOAL_CHARS]
                    entry.goal_embedding = None
                    entry.goal_drift_run = 0
                    entry.goal_drift_cooldown = 0
                _append_raw_sensory(entry, text, _record_model(record))
            entry.last_turn_ts = max(entry.last_turn_ts, now)

            # Drift decision: PURE ARITHMETIC ONLY -- no embed call while _lock is
            # held (the embedder transitively takes the store's own locks; _lock is
            # not reentrant).
            entry.goal_drift_cooldown += 1
            should_refresh = False
            record_embedding = getattr(record, "embedding", None)
            if record_embedding is not None and entry.goal_embedding is not None:
                distance = _cosine_distance(record_embedding, entry.goal_embedding)
                if distance > WORKING_TIER_GOAL_DRIFT_COS_THRESHOLD:
                    entry.goal_drift_run += 1
                else:
                    entry.goal_drift_run = 0
                should_refresh = (
                    bool(text)
                    and distance > WORKING_TIER_GOAL_DRIFT_COS_THRESHOLD
                    and entry.goal_drift_run >= WORKING_TIER_GOAL_DRIFT_RUN_MIN
                    and entry.goal_drift_cooldown >= WORKING_TIER_GOAL_DRIFT_COOLDOWN_MIN
                )
            if should_refresh:
                entry.goal_drift_run = 0
                entry.goal_drift_cooldown = 0
                entry.goal_embedding = None

        # Consolidation may re-enter store.insert() -> _feed_working ->
        # update_from_record, which must acquire _lock again — never call _consolidate
        # while holding it (lock is not re-entrant).
        for old in closed:
            _consolidate_detached(old, store=store)
            _remove_snapshot(store, old.session_id)
        if parked is not None:
            undelivered = parked_durables
            if store is not None and parked_durables:
                _, undelivered = _consolidate_durables(parked_durables, store)
            if undelivered:
                with _lock:
                    parked.results.extend(undelivered)
            _persist_entry(store, parked)

        if should_refresh:
            update_task(goal=text, session_id=sid, store=store)
        else:
            _persist_entry(store, entry)

        # _goal_embedding must never run while _lock is held (non-reentrant;
        # transitively takes the store's own locks).
        if (
            record_embedding is not None
            and getattr(store, "db", None) is not None
            and entry.goal_embedding is None
        ):
            goal_snapshot = entry.goal
            vector = _goal_embedding(store, goal_snapshot)
            if vector is not None:
                with _lock:
                    if entry.goal_embedding is None and entry.goal == goal_snapshot:
                        entry.goal_embedding = vector
    except Exception as exc:  # noqa: BLE001
        logger.debug("working_tier update_from_record failed: %s", exc)


def encode_structure(entry: WorkingSetEntry) -> bytes:
    from iai_mcp.lilli.errors import BundleCapacityError
    from iai_mcp.lilli.tiers import bsc

    goal_role, subgoal_role, hypothesis_role, result_role, focus_role = _WORKING_TIER_ROLES

    pairs: list[tuple[str, bytes]] = []
    if entry.goal:
        pairs.append((goal_role, bsc.filler_hv(entry.goal)))
    for sub_goal in entry.open_subgoals:
        pairs.append((subgoal_role, bsc.filler_hv(sub_goal)))
    for hypothesis in entry.hypotheses:
        pairs.append((hypothesis_role, bsc.filler_hv(hypothesis)))
    for result_text in entry.results:
        pairs.append((result_role, bsc.filler_hv(result_text)))
    if entry.focus:
        pairs.append((focus_role, bsc.filler_hv(entry.focus)))

    try:
        return bsc.bundle(pairs)
    except BundleCapacityError:
        logger.debug("working_tier encode_structure: structure-HV unavailable this turn")
        return b""


__all__ = [
    "WorkingSetEntry",
    "open_task",
    "update_task",
    "read_task",
    "close_task",
    "populate_from_sensory",
    "update_from_record",
    "hide_text",
    "unhide_text",
    "encode_structure",
    "working_tier_cache_paths",
    "WORKING_TIER_MAX_SLOTS",
    "WORKING_TIER_PARK_SLOTS",
    "WORKING_TIER_IDLE_CLOSE_SEC",
    "WORKING_TIER_MAX_GOAL_CHARS",
    "WORKING_TIER_GOAL_DRIFT_COS_THRESHOLD",
    "WORKING_TIER_GOAL_DRIFT_RUN_MIN",
    "WORKING_TIER_GOAL_DRIFT_COOLDOWN_MIN",
]

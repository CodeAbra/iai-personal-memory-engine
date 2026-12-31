from __future__ import annotations


def _drain_files(store, paths) -> dict:  # noqa: ANN001
    import json
    from pathlib import Path

    from iai_mcp.capture import (
        MAX_CAPTURE_LEN,
        MIN_CAPTURE_LEN,
        SpoolKeyUnavailable,
        _decode_spool_line,
        _idem_tag,
        _is_episodic_conversational,
        _resolve_ts,
        capture_turn,
    )

    import logging

    log = logging.getLogger(__name__)

    def _maybe_retire_from_remove_marker(text: str) -> None:
        # A no-op on an unresolvable id is deliberate -- a bad remove marker must never
        # abort the drain.
        try:
            is_blob = False
            try:
                from iai_mcp.migrate._blob_quarantine import _MARKER_GUARD_PREFIXES
                head = (text or "").lstrip()
                is_blob = any(head.startswith(p) for p in _MARKER_GUARD_PREFIXES)
            except Exception as exc:  # noqa: BLE001
                log.debug("directive_remove_marker_blob_guard_import_failed: %s", exc)
            if is_blob:
                return
            from iai_mcp.directive_marker import parse_directive_remove_marker
            token = parse_directive_remove_marker(text)
            if not token:
                return
            from iai_mcp.directive_ops import (
                ResolveOutcome,
                resolve_directive_short_id,
                retire_directive,
            )
            result = resolve_directive_short_id(store, token)
            if result.outcome != ResolveOutcome.LIVE:
                log.debug(
                    "directive_remove_marker_no_op outcome=%s token=%s",
                    result.outcome, token,
                )
                return
            retire_directive(store, result.record_id)
        except Exception as exc:  # noqa: BLE001
            log.debug("directive_remove_marker_failed: %s", exc)

    inserted = 0
    reinforced = 0
    skipped = 0
    skipped_existing = 0
    events_seen = 0
    seen_this_run: set[str] = set()

    for p in paths:
        fpath = Path(p)
        try:
            with fpath.open("r", encoding="utf-8") as fh:
                lines = [ln for ln in fh if ln.strip()]
        except OSError:
            continue
        if not lines:
            fpath.unlink(missing_ok=True)
            continue

        try:
            header = json.loads(_decode_spool_line(lines[0]))
        except SpoolKeyUnavailable:
            continue
        except (ValueError, TypeError):
            continue
        session_id = header.get("session_id", "-")

        key_deferred = False
        for ln in lines[1:]:
            events_seen += 1
            try:
                ev = json.loads(_decode_spool_line(ln))
            except SpoolKeyUnavailable:
                key_deferred = True
                break
            except (ValueError, TypeError):
                skipped += 1
                continue

            tier = ev.get("tier", "episodic")
            role = ev.get("role", "user")

            if _is_episodic_conversational(tier, role):
                norm_text = (ev.get("text", "") or "").strip()
                if MIN_CAPTURE_LEN <= len(norm_text):
                    if len(norm_text) > MAX_CAPTURE_LEN:
                        norm_text = norm_text[:MAX_CAPTURE_LEN]
                    ts_iso = _resolve_ts(ev.get("ts")).isoformat()
                    tag = _idem_tag(
                        session_id,
                        role,
                        ts_iso,
                        norm_text,
                        source_uuid=ev.get("source_uuid"),
                    )
                    if tag in seen_this_run or store.find_record_by_tag(tag) is not None:
                        skipped_existing += 1
                        seen_this_run.add(tag)
                        continue
                    seen_this_run.add(tag)

            result = capture_turn(
                store,
                cue=ev.get("cue", ev.get("text", "")),
                text=ev.get("text", ""),
                tier=tier,
                session_id=session_id,
                role=role,
                ts=ev.get("ts"),
                source_uuid=ev.get("source_uuid"),
                directive_marker_allowed=True,
            )
            status = result.get("status")
            if status == "inserted":
                inserted += 1
                if role == "user":
                    _maybe_retire_from_remove_marker(ev.get("text", ""))
            elif status == "reinforced":
                reinforced += 1
            else:
                skipped += 1

        if key_deferred:
            continue
        fpath.unlink(missing_ok=True)

    return {
        "inserted": inserted,
        "reinforced": reinforced,
        "skipped": skipped,
        "skipped_existing": skipped_existing,
        "events_seen": events_seen,
    }


def _worker_entry(conn) -> None:  # noqa: ANN001
    import os
    import sys
    from pathlib import Path

    try:
        kind, payload = conn.recv()
        if kind != "files":
            conn.send(("error", f"expected 'files', got {kind!r}"))
            return
    except (BrokenPipeError, EOFError):
        return

    from iai_mcp.store import MemoryStore

    store_root = payload["store_root"]
    paths = payload["paths"]

    store = None
    try:
        store = MemoryStore(path=Path(store_root))
        tally = _drain_files(store, paths)
        tally["pid"] = os.getpid()
        conn.send(("done", tally))
    except Exception as exc:  # noqa: BLE001
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc!s}"[:500]))
        except (BrokenPipeError, OSError):
            pass
        sys.exit(1)
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass

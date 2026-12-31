from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from iai_mcp.capture import _PROCESSING_MARKER_RE, _pid_is_alive

log = logging.getLogger(__name__)


class _Sentinel:
    pass


_NOT_GIVEN = _Sentinel()


_LIVE_PID_UNKNOWN = object()


def _read_live_daemon_pid() -> int | None:
    try:
        from iai_mcp.daemon_state import load_state
        state = load_state() or {}
    except Exception:  # noqa: BLE001
        return None
    pid = state.get("daemon_pid")
    if not isinstance(pid, int) or pid < 1 or pid > 2**31 - 1:
        return None
    if not _pid_is_alive(pid):
        return None
    return pid


def _atomic_claim_target(
    src: Path,
    bare_target: Path,
    *,
    deferred_dir: Path,
    stripped: str,
    unlock_pid: int,
) -> tuple[Path | None, bool]:
    stem = stripped.removesuffix(".jsonl")
    collision_safe = False

    for attempt in range(64):
        if attempt == 0 and not bare_target.exists():
            cand = bare_target
        else:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            cand = deferred_dir / f"{stem}.recovered-{ts}-{unlock_pid}-{attempt}.jsonl"
            collision_safe = True

        try:
            os.link(src, cand)
        except FileExistsError:
            continue
        except FileNotFoundError:
            return (None, collision_safe)
        except OSError as exc:
            log.warning(
                "dead-pid-unlock: link %s -> %s failed: %s",
                src.name,
                cand.name,
                exc,
            )
            return (None, collision_safe)

        try:
            os.unlink(src)
        except FileNotFoundError:
            pass
        return (cand, collision_safe)

    log.warning(
        "dead-pid-unlock: could not reserve any target name for %s after 64 attempts",
        src.name,
    )
    return (None, collision_safe)


def _unlock_one(
    src: Path,
    deferred_dir: Path,
    *,
    unlock_pid: int,
    dry_run: bool,
) -> tuple[Path | None, bool]:
    stripped = _PROCESSING_MARKER_RE.sub(".jsonl", src.name)
    if stripped == src.name:
        return (None, False)
    bare_target = deferred_dir / stripped

    if dry_run:
        collision_safe = bare_target.exists()
        return (bare_target, collision_safe)

    return _atomic_claim_target(
        src,
        bare_target,
        deferred_dir=deferred_dir,
        stripped=stripped,
        unlock_pid=unlock_pid,
    )


def migrate_unlock_dead_pid_processing_files(
    *,
    deferred_dir: Path | None = None,
    live_daemon_pid: int | None | _Sentinel = _NOT_GIVEN,
    dry_run: bool = False,
) -> dict:
    if deferred_dir is None:
        deferred_dir = Path.home() / ".iai-mcp" / ".deferred-captures"
    deferred_dir = Path(deferred_dir)

    if isinstance(live_daemon_pid, _Sentinel):
        live_daemon_pid = _read_live_daemon_pid()

    result: dict = {
        "files_scanned": 0,
        "files_unlocked": 0,
        "skipped_live_current_daemon": 0,
        "skipped_live_unknown": 0,
        "skipped_unparseable": 0,
        "collision_safe_renames": 0,
        "live_daemon_pid": live_daemon_pid,
        "dry_run": dry_run,
    }
    if not deferred_dir.exists():
        return result

    unlock_pid = os.getpid()

    for entry in sorted(deferred_dir.iterdir()):
        if not entry.is_file():
            continue
        m = _PROCESSING_MARKER_RE.search(entry.name)
        if not m:
            continue
        result["files_scanned"] += 1
        try:
            owner_pid = int(m.group(1))
        except (TypeError, ValueError):
            result["skipped_unparseable"] += 1
            continue

        owner_alive = _pid_is_alive(owner_pid)

        if live_daemon_pid is not None:
            if owner_pid == live_daemon_pid:
                result["skipped_live_current_daemon"] += 1
                continue
        else:
            if owner_alive:
                result["skipped_live_unknown"] += 1
                continue

        target, collision_safe = _unlock_one(
            entry,
            deferred_dir,
            unlock_pid=unlock_pid,
            dry_run=dry_run,
        )
        if target is not None:
            result["files_unlocked"] += 1
            if collision_safe:
                result["collision_safe_renames"] += 1
            if not dry_run:
                log.info(
                    "dead-pid-unlock: %s -> %s",
                    entry.name,
                    target.name,
                )

    return result

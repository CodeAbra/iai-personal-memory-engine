from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

_ORPHAN_PATTERNS = ("lancedb", "lancedb-orphan-*", "lance")


@dataclass(frozen=True)
class SnapshotInfo:
    path: Path
    mtime: float
    size_bytes: int


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for entry in path.rglob("*"):
        if not entry.is_file():
            continue
        try:
            total += entry.stat().st_size
        except OSError:
            continue
    return total


def _live_hippo_dir(store_root: Path) -> Path:
    return Path(store_root) / "hippo"


def _is_live_store(candidate: Path, live_dir: Path) -> bool:
    try:
        return candidate.samefile(live_dir)
    except (FileNotFoundError, OSError):
        return candidate.resolve() == live_dir.resolve()


def _probe_store_lock(store_root: Path) -> str | None:
    db_path = Path(store_root) / "hippo" / "brain.sqlite3"
    if not db_path.exists():
        return None

    from iai_mcp.hippo import AccessMode, ConsolidationPendingError, HippoLockHeldError
    from iai_mcp.store import MemoryStore

    store = None
    try:
        store = MemoryStore(
            path=store_root, access_mode=AccessMode.SHARED, read_only=True
        )
    except (HippoLockHeldError, ConsolidationPendingError) as exc:
        return str(getattr(exc, "holding_pid", "locked"))
    except Exception as exc:  # noqa: BLE001
        return f"probe failed: {type(exc).__name__}"
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass
    return None


def list_snapshots(store_root: Path) -> list[SnapshotInfo]:
    out: list[SnapshotInfo] = []
    for p in Path(store_root).glob("hippo-pre-*"):
        if not p.is_dir():
            continue
        out.append(SnapshotInfo(path=p, mtime=p.stat().st_mtime, size_bytes=_dir_size_bytes(p)))
    return sorted(out, key=lambda s: s.mtime, reverse=True)


def list_orphans(store_root: Path) -> list[Path]:
    store_root = Path(store_root)
    out: list[Path] = []
    for pattern in _ORPHAN_PATTERNS:
        out.extend(p for p in store_root.glob(pattern) if p.is_dir())
    return out


def prune_snapshots(
    store_root: Path,
    *,
    keep: int = 3,
    apply: bool = False,
    prune_orphans: bool = True,
) -> dict:
    store_root = Path(store_root)
    if store_root.name.startswith("hippo-pre-"):
        raise ValueError(f"refusing snapshot-shaped store root: {store_root}")
    if store_root.name == "hippo":
        raise ValueError(f"refusing hippo-shaped store root: {store_root}")

    mode = "apply" if apply else "dry-run"
    prune_key = "pruned" if apply else "planned_prune"
    orphan_key = "orphans_removed" if apply else "planned_orphan_removal"

    holder = _probe_store_lock(store_root)
    if holder is not None:
        return {
            "mode": mode,
            "store_root": str(store_root),
            "locked": True,
            "holder": holder,
            "snapshots_found": 0,
            "kept": [],
            prune_key: [],
            "orphans_found": [],
            orphan_key: [],
            "sizes": {},
            "reclaimed_bytes": 0,
            "errors": [],
        }

    live_dir = _live_hippo_dir(store_root)
    keep = max(keep, 1)

    snapshots = [
        s for s in list_snapshots(store_root) if not _is_live_store(s.path, live_dir)
    ]
    to_keep = snapshots[:keep]
    to_prune = snapshots[keep:]
    orphans = list_orphans(store_root) if prune_orphans else []

    sizes = {s.path.name: s.size_bytes for s in snapshots}
    sizes.update({o.name: _dir_size_bytes(o) for o in orphans})

    pruned: list[str] = []
    orphans_acted: list[str] = []
    errors: list[str] = []
    reclaimed_bytes = 0

    if apply:
        for s in to_prune:
            try:
                shutil.rmtree(s.path)
                pruned.append(s.path.name)
                reclaimed_bytes += sizes.get(s.path.name, 0)
            except OSError as exc:
                errors.append(f"{s.path.name}: {exc}")
        for o in orphans:
            try:
                shutil.rmtree(o)
                orphans_acted.append(o.name)
                reclaimed_bytes += sizes.get(o.name, 0)
            except OSError as exc:
                errors.append(f"{o.name}: {exc}")
    else:
        pruned = [s.path.name for s in to_prune]
        orphans_acted = [o.name for o in orphans]

    return {
        "mode": mode,
        "store_root": str(store_root),
        "locked": False,
        "snapshots_found": len(snapshots),
        "kept": [s.path.name for s in to_keep],
        prune_key: pruned,
        "orphans_found": [o.name for o in orphans],
        orphan_key: orphans_acted,
        "sizes": sizes,
        "reclaimed_bytes": reclaimed_bytes,
        "errors": errors,
    }

from __future__ import annotations

import math
import os
import sys
import shutil
from iai_mcp import _sqlite_stdlib
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from iai_mcp.crypto import decrypt_field


_ALL_TABLES: tuple[str, ...] = (
    "records",
    "edges",
    "events",
    "budget_ledger",
    "ratelimit_ledger",
    "_hippo_meta",
)

_ENCRYPTED_RECORD_COLUMNS: tuple[str, ...] = (
    "literal_surface",
    "provenance_json",
    "profile_modulation_gain_json",
)
_ENCRYPTED_EVENTS_COLUMNS: tuple[str, ...] = ("data_json",)

_RECORD_BYTE_COLUMNS: tuple[str, ...] = (
    "literal_surface",
    "provenance_json",
    "profile_modulation_gain_json",
    "embedding",
)

_CODEC_COLUMNS: tuple[str, ...] = ("hv_tier", "structure_hv_payload")

_SCORE_TOL = 1e-4


@dataclass
class DimensionResult:
    ok: bool
    reason: str
    counts: dict[str, int] = field(default_factory=dict)


@dataclass
class VerifyReport:
    ok: bool
    dimensions: dict[str, DimensionResult]
    sampled_n: int


def _dst_db_path(dst_root: str | Path) -> Path:
    return Path(dst_root) / "hippo" / "brain.sqlite3"


def _open_ro(db_path: str | Path) -> Any:
    conn = _sqlite_stdlib.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = _sqlite_stdlib.Row
    return conn


def _table_columns(conn: Any, table: str) -> list[str]:
    return [r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _count(conn: Any, table: str) -> int:
    row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
    return int(row["n"]) if row is not None else 0


_SCAN_BATCH = 1000


def _fetch_row(conn: Any, table: str, rid: str) -> Optional[Any]:
    return conn.execute(f"SELECT * FROM {table} WHERE id = ?", (rid,)).fetchone()


def _bulk_map_by_id(
    conn,
    table: str,
    columns: tuple[str, ...],
) -> dict[str, dict]:
    proj = ("id",) + tuple(c for c in columns if c != "id")
    col_list = ", ".join(proj)
    cur = conn.execute(f"SELECT {col_list} FROM {table} ORDER BY id")
    out: dict[str, dict] = {}
    while True:
        rows = cur.fetchmany(_SCAN_BATCH)
        if not rows:
            break
        for r in rows:
            out[r["id"]] = {c: r[c] for c in proj}
    return out


def _all_ids_ordered(conn, table: str) -> list[str]:
    cur = conn.execute(f"SELECT id FROM {table} ORDER BY id")
    ids: list[str] = []
    while True:
        rows = cur.fetchmany(_SCAN_BATCH)
        if not rows:
            break
        ids.extend(r["id"] for r in rows)
    return ids


def _as_bytes(value) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    if isinstance(value, (memoryview, bytearray)):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8")
    return str(value).encode("utf-8")


def _verify_counts(
    src: Any, dst: Any
) -> DimensionResult:
    counts: dict[str, int] = {}
    for table in _ALL_TABLES:
        src_cols = _table_columns(src, table)
        dst_cols = _table_columns(dst, table)
        if not src_cols or not dst_cols:
            if bool(src_cols) != bool(dst_cols):
                return DimensionResult(
                    ok=False,
                    reason=f"{table}: present on one store only",
                    counts=counts,
                )
            continue
        sn = _count(src, table)
        dn = _count(dst, table)
        counts[f"{table}.src"] = sn
        counts[f"{table}.dst"] = dn
        if sn != dn:
            delta = dn - sn
            return DimensionResult(
                ok=False,
                reason=f"{table}: src={sn} dst={dn} ({delta:+d})",
                counts=counts,
            )
    return DimensionResult(ok=True, reason="all table counts match", counts=counts)


def _co_scan_bytes(
    src,
    dst,
    table: str,
    columns: tuple[str, ...],
) -> Optional[DimensionResult]:
    dst_map = _bulk_map_by_id(dst, table, columns)
    seen = 0
    cur = src.execute(
        f"SELECT id, {', '.join(columns)} FROM {table} ORDER BY id"
    )
    while True:
        rows = cur.fetchmany(_SCAN_BATCH)
        if not rows:
            break
        for s_row in rows:
            rid = s_row["id"]
            d_row = dst_map.pop(rid, None)
            if d_row is None:
                return DimensionResult(
                    ok=False, reason=f"{table} id={rid} missing on dst"
                )
            seen += 1
            for col in columns:
                sb = _as_bytes(s_row[col])
                db = _as_bytes(d_row[col])
                if sb != db:
                    byte_at = next(
                        (i for i in range(min(len(sb), len(db))) if sb[i] != db[i]),
                        min(len(sb), len(db)),
                    )
                    return DimensionResult(
                        ok=False,
                        reason=(
                            f"{table} id={rid} {col} byte mismatch at byte {byte_at} "
                            f"(src {len(sb)}B / dst {len(db)}B)"
                        ),
                    )
    if dst_map:
        surplus = next(iter(dst_map))
        return DimensionResult(
            ok=False, reason=f"{table} id={surplus} present on dst only"
        )
    return None


def _verify_bytes(
    src: Any,
    dst,
) -> tuple[DimensionResult, list[str]]:
    record_ids = _all_ids_ordered(src, "records")

    rec_fail = _co_scan_bytes(src, dst, "records", _RECORD_BYTE_COLUMNS)
    if rec_fail is not None:
        return rec_fail, record_ids

    ev_fail = _co_scan_bytes(src, dst, "events", _ENCRYPTED_EVENTS_COLUMNS)
    if ev_fail is not None:
        return ev_fail, record_ids

    n_events = _count(src, "events")
    return (
        DimensionResult(
            ok=True,
            reason=f"{len(record_ids)} records + {n_events} events byte-equal",
            counts={"records_checked": len(record_ids), "events_checked": n_events},
        ),
        record_ids,
    )


def _verify_decrypt(
    src: Any,
    dst,
    crypto_key: bytes,
) -> DimensionResult:
    dst_map = _bulk_map_by_id(dst, "records", _ENCRYPTED_RECORD_COLUMNS)
    checked = 0
    cur = src.execute(
        f"SELECT id, {', '.join(_ENCRYPTED_RECORD_COLUMNS)} "
        f"FROM records ORDER BY id"
    )
    while True:
        rows = cur.fetchmany(_SCAN_BATCH)
        if not rows:
            break
        for s_row in rows:
            rid = s_row["id"]
            d_row = dst_map.get(rid)
            if d_row is None:
                return DimensionResult(
                    ok=False, reason=f"id={rid} missing on dst during decrypt parity"
                )
            ad = rid.lower().encode("ascii")
            for col in _ENCRYPTED_RECORD_COLUMNS:
                s_ct = s_row[col]
                d_ct = d_row[col]
                if not isinstance(s_ct, str) or not s_ct.startswith("iai:enc:"):
                    if _as_bytes(s_ct) != _as_bytes(d_ct):
                        return DimensionResult(
                            ok=False,
                            reason=f"id={rid} {col} plaintext mismatch",
                        )
                    continue
                try:
                    s_pt = decrypt_field(s_ct, crypto_key, associated_data=ad)
                    d_pt = decrypt_field(d_ct, crypto_key, associated_data=ad)
                except Exception as exc:  # noqa: BLE001
                    return DimensionResult(
                        ok=False,
                        reason=f"id={rid} {col} decrypt failed: {exc}",
                    )
                if s_pt != d_pt:
                    return DimensionResult(
                        ok=False,
                        reason=f"id={rid} {col} decrypts differently",
                    )
                checked += 1
    return DimensionResult(
        ok=True,
        reason=f"decrypt parity over {checked} encrypted cells",
        counts={"cells_checked": checked},
    )


def _decode_embedding(blob) -> list[float]:
    return np.frombuffer(_as_bytes(blob), dtype=np.float32).tolist()


def _open_memory_store(root: str | Path, *, lilli: bool, saved_env: dict):
    from iai_mcp.store import MemoryStore

    if "IAI_MCP_STORE" not in saved_env:
        saved_env["IAI_MCP_STORE"] = os.environ.get("IAI_MCP_STORE")
    if "LILLI_STORAGE_DRIVER" not in saved_env:
        saved_env["LILLI_STORAGE_DRIVER"] = os.environ.get("LILLI_STORAGE_DRIVER")

    os.environ["IAI_MCP_STORE"] = str(root)
    if lilli:
        os.environ["LILLI_STORAGE_DRIVER"] = "lilli"
    else:
        os.environ.pop("LILLI_STORAGE_DRIVER", None)

    return MemoryStore(root)


def _restore_env(saved_env: dict) -> None:
    for key, prior in saved_env.items():
        if prior is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prior


def _plant_keys_for_recall(
    crypto_key: bytes, roots: list[str | Path | None]
) -> list[Path]:
    from iai_mcp.crypto import _KEY_FILE_NAME, KEY_BYTES

    if len(crypto_key) != KEY_BYTES:
        return []

    created: list[Path] = []
    for root in roots:
        if root is None:
            continue
        path = Path(root) / _KEY_FILE_NAME
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            os.write(fd, crypto_key)
        finally:
            os.close(fd)
        if not hasattr(os, "fchmod"):
            _restrict_windows_acl(path)
        created.append(path)
    return created


def _restrict_windows_acl(path: Path) -> None:
    import subprocess

    user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    try:
        subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except Exception as exc:  # noqa: BLE001
        print(
            f"WARNING: could not restrict ACL on key file {path}: {exc} — "
            "the file may be readable by other accounts",
            file=sys.stderr,
        )


def _unplant_keys(created: list[Path]) -> None:
    for path in created:
        try:
            path.unlink()
        except OSError:
            pass


def _snapshot_store_root(src_root: str | Path) -> Path:
    src_hippo = Path(src_root) / "hippo"
    snap_root = Path(tempfile.mkdtemp(prefix="iai-verify-src-")) / "src"
    snap_hippo = snap_root / "hippo"
    snap_hippo.mkdir(parents=True, exist_ok=True)
    for entry in src_hippo.iterdir():
        if entry.is_file():
            shutil.copy2(entry, snap_hippo / entry.name)
    return snap_root


def _hit_ids(hits) -> set[str]:
    return {str(rec.id) for rec, _ in hits}


def _scores_by_id(hits) -> dict[str, float]:
    return {str(rec.id): float(score) for rec, score in hits}


def _verify_recall(
    src_db_path: str | Path,
    src_root: str | Path,
    dst_root: str | Path,
    src_is_lilli: bool,
    sample: list[str],
    *,
    k: int,
) -> DimensionResult:
    src_conn = _open_ro(src_db_path)
    try:
        probe_ids = sample[:: max(1, len(sample) // 5)][:5] if sample else []
        cues: list[list[float]] = []
        for rid in probe_ids:
            row = _fetch_row(src_conn, "records", rid)
            if row is None:
                continue
            cues.append(_decode_embedding(row["embedding"]))
    finally:
        src_conn.close()

    if not cues:
        return DimensionResult(
            ok=False, reason="no probe cues available (empty records sample)"
        )

    saved_env: dict = {}
    try:
        dst = _open_memory_store(dst_root, lilli=True, saved_env=saved_env)
        try:
            try:
                dst_hits = [dst.query_similar(cue, k) for cue in cues]
            except Exception as exc:  # noqa: BLE001
                return DimensionResult(
                    ok=False,
                    reason=f"dst recall raised {type(exc).__name__}: {exc}",
                )
        finally:
            dst.db.close()
        src = _open_memory_store(src_root, lilli=src_is_lilli, saved_env=saved_env)
        try:
            src_hits = [src.query_similar(cue, k) for cue in cues]
        finally:
            src.db.close()
    finally:
        _restore_env(saved_env)

    for i, (sh, dh) in enumerate(zip(src_hits, dst_hits)):
        s_ids = _hit_ids(sh)
        d_ids = _hit_ids(dh)
        if not d_ids:
            return DimensionResult(
                ok=False,
                reason=(
                    f"probe {i}: dst recall=0 (empty/stale ANN index) "
                    f"while src returned {len(s_ids)} hits"
                ),
            )
        if s_ids != d_ids:
            return DimensionResult(
                ok=False,
                reason=(
                    f"probe {i}: recall hit-set diverged: "
                    f"src\\dst={sorted(s_ids - d_ids)[:3]} "
                    f"dst\\src={sorted(d_ids - s_ids)[:3]}"
                ),
            )
        s_scores = _scores_by_id(sh)
        d_scores = _scores_by_id(dh)
        for rid in s_ids:
            if not math.isclose(
                s_scores[rid], d_scores[rid], abs_tol=_SCORE_TOL
            ):
                return DimensionResult(
                    ok=False,
                    reason=(
                        f"probe {i}: score mismatch for id={rid} "
                        f"src={s_scores[rid]:.6f} dst={d_scores[rid]:.6f}"
                    ),
                )
    return DimensionResult(
        ok=True,
        reason=f"recall hit-id + score parity over {len(cues)} probes",
        counts={"probes": len(cues)},
    )


def _verify_temporal(
    src_db_path: str | Path,
    src_root: str | Path,
    dst_root: str | Path,
    src_is_lilli: bool,
    sample: list[str],
    *,
    k: int,
) -> DimensionResult:
    src_conn = _open_ro(src_db_path)
    try:
        probe_ids = sample[:: max(1, len(sample) // 3)][:3] if sample else []
        probes: list[tuple[list[float], str]] = []
        for rid in probe_ids:
            row = _fetch_row(src_conn, "records", rid)
            if row is None:
                continue
            as_of = row["created_at"]
            if not as_of:
                continue
            probes.append((_decode_embedding(row["embedding"]), str(as_of)))
    finally:
        src_conn.close()

    if not probes:
        return DimensionResult(
            ok=True, reason="no datable probe cues (temporal dimension skipped)"
        )

    saved_env: dict = {}
    try:
        dst = _open_memory_store(dst_root, lilli=True, saved_env=saved_env)
        try:
            try:
                dst_hits = [
                    dst.query_similar_temporal(cue, as_of=as_of, k=k)
                    for cue, as_of in probes
                ]
            except Exception as exc:  # noqa: BLE001
                return DimensionResult(
                    ok=False,
                    reason=f"dst temporal recall raised {type(exc).__name__}: {exc}",
                )
        finally:
            dst.db.close()
        src = _open_memory_store(src_root, lilli=src_is_lilli, saved_env=saved_env)
        try:
            src_hits = [
                src.query_similar_temporal(cue, as_of=as_of, k=k)
                for cue, as_of in probes
            ]
        finally:
            src.db.close()
    finally:
        _restore_env(saved_env)

    for i, (sh, dh) in enumerate(zip(src_hits, dst_hits)):
        s_ids = _hit_ids(sh)
        d_ids = _hit_ids(dh)
        if s_ids != d_ids:
            return DimensionResult(
                ok=False,
                reason=(
                    f"temporal probe {i}: hit-set diverged: "
                    f"src\\dst={sorted(s_ids - d_ids)[:3]} "
                    f"dst\\src={sorted(d_ids - s_ids)[:3]}"
                ),
            )
    return DimensionResult(
        ok=True,
        reason=f"temporal-recall parity over {len(probes)} probes",
        counts={"probes": len(probes)},
    )


def _verify_codec(
    src: Any,
    dst,
) -> DimensionResult:
    fail = _co_scan_bytes(src, dst, "records", _CODEC_COLUMNS)
    if fail is not None:
        return DimensionResult(
            ok=False, reason=fail.reason.replace("byte mismatch", "codec metadata mismatch")
        )
    n_records = _count(src, "records")
    return DimensionResult(
        ok=True,
        reason=f"V5 codec metadata round-trip over {n_records} records",
        counts={"records_checked": n_records},
    )


def verify_store_equality(
    src_db_path: str | Path,
    dst_root: str | Path,
    crypto_key: bytes,
    *,
    sample_n: int = 1000,
    k: int = 10,
    src_root: str | Path | None = None,
    src_is_lilli: bool = False,
) -> VerifyReport:
    src_db_path = Path(src_db_path)
    if src_root is None:
        src_root = src_db_path.parent.parent

    dimensions: dict[str, DimensionResult] = {}
    sample: list[str] = []

    src_snap_root = _snapshot_store_root(src_root)
    src_snap_db = src_snap_root / "hippo" / "brain.sqlite3"
    try:
        src = _open_ro(src_snap_db)
        saved_table_env: dict = {}
        try:
            from iai_mcp.hippo import HippoDB

            saved_table_env["IAI_MCP_STORE"] = os.environ.get("IAI_MCP_STORE")
            saved_table_env["LILLI_STORAGE_DRIVER"] = os.environ.get("LILLI_STORAGE_DRIVER")
            os.environ["IAI_MCP_STORE"] = str(dst_root)
            os.environ["LILLI_STORAGE_DRIVER"] = "lilli"
            dst_db = HippoDB(dst_root)
            try:
                with dst_db._conn_lock:
                    dst = dst_db._conn
                    dimensions["A_counts"] = _verify_counts(src, dst)
                    bytes_result, sample = _verify_bytes(src, dst)
                    dimensions["B_bytes"] = bytes_result
                    dimensions["C_decrypt"] = _verify_decrypt(src, dst, crypto_key)
                    dimensions["F_codec"] = _verify_codec(src, dst)
            finally:
                dst_db.close()
        finally:
            src.close()
            _restore_env(saved_table_env)

        planted = _plant_keys_for_recall(crypto_key, [src_snap_root, dst_root])
        try:
            dimensions["D_recall"] = _verify_recall(
                src_snap_db, src_snap_root, dst_root, src_is_lilli, sample, k=k
            )
            dimensions["E_temporal"] = _verify_temporal(
                src_snap_db, src_snap_root, dst_root, src_is_lilli, sample, k=k
            )
        finally:
            _unplant_keys(planted)
    finally:
        shutil.rmtree(src_snap_root.parent, ignore_errors=True)

    ok = all(d.ok for d in dimensions.values())
    return VerifyReport(ok=ok, dimensions=dimensions, sampled_n=len(sample))

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.rss_rca.corpus import build_corpus  # noqa: E402

_BYTES_PER_GIB = 1024.0 ** 3
_BYTES_PER_MIB = 1024.0 ** 2


_AUDITED_FS_EVENTS = frozenset({"open", "os.open", "os.mkdir", "os.rename", "os.remove"})

_WRITE_MODE_CHARS = frozenset("wax+")
_OS_OPEN_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _open_event_is_write(args: tuple[Any, ...]) -> bool:
    mode = args[1] if len(args) > 1 else None
    if isinstance(mode, str):
        return any(c in mode for c in _WRITE_MODE_CHARS)
    flags = args[2] if len(args) > 2 else None
    if isinstance(flags, int):
        return bool(flags & _OS_OPEN_WRITE_FLAGS)
    return True


def _resolve_dir_fd(dir_fd: Any) -> str | None:
    if dir_fd is None or dir_fd is False or not isinstance(dir_fd, int):
        return None
    if sys.platform != "darwin":
        return None
    try:
        import fcntl
        buf = fcntl.fcntl(dir_fd, fcntl.F_GETPATH, b"\0" * 1024)
        return buf.split(b"\0", 1)[0].decode("utf-8", "surrogateescape")
    except OSError:
        return None


def _paths_for_audit_event(event: str, args: tuple[Any, ...]) -> list[str]:
    if event == "os.mkdir":
        items: list[tuple[Any, Any]] = [(args[0], args[2] if len(args) > 2 else None)]
    elif event == "os.remove":
        items = [(args[0], args[1] if len(args) > 1 else None)]
    elif event == "os.rename":
        items = [
            (args[0], args[2] if len(args) > 2 else None),
            (args[1], args[3] if len(args) > 3 else None),
        ]
    else:
        items = [(args[0] if args else None, None)]

    paths: list[str] = []
    for raw, dir_fd in items:
        if raw is None or isinstance(raw, int):
            continue
        try:
            p = (
                raw.decode("utf-8", "surrogateescape")
                if isinstance(raw, bytes) else os.fspath(raw)
            )
        except TypeError:
            continue
        if not os.path.isabs(p):
            base = _resolve_dir_fd(dir_fd)
            if base is not None:
                p = os.path.join(base, p)
        paths.append(p)
    return paths


def _path_is_allowlisted(path: str, allowlist_roots: tuple[str, ...]) -> bool:
    real_path = os.path.realpath(path)
    return any(
        real_path == root or real_path.startswith(root.rstrip(os.sep) + os.sep)
        for root in allowlist_roots
        if root
    )


def _build_allowlist_roots(tmp_root: Path, out_dir: Path | None) -> tuple[str, ...]:
    roots = [tmp_root, Path(sys.prefix), Path(sys.base_prefix), Path("/dev")]
    hf_cache = os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE")
    if hf_cache:
        roots.append(Path(hf_cache))
    if out_dir is not None:
        roots.append(out_dir)
    return tuple(os.path.realpath(r) for r in roots)


def _install_audit_hook(
    allowlist_roots: tuple[str, ...], violations: list[tuple[str, str]],
) -> None:
    def _hook(event: str, args: tuple[Any, ...]) -> None:
        if event not in _AUDITED_FS_EVENTS:
            return
        if event in ("open", "os.open") and not _open_event_is_write(args):
            return
        for path in _paths_for_audit_event(event, args):
            if not _path_is_allowlisted(path, allowlist_roots):
                violations.append((event, path))

    sys.addaudithook(_hook)


_RUSAGE_INFO_V2: int = 2


def _phys_footprint_bytes(pid: int | None = None) -> int | None:
    if sys.platform != "darwin":
        return None
    try:
        import ctypes

        class _RUsageInfoV2(ctypes.Structure):
            _fields_ = [
                ("ri_uuid", ctypes.c_uint8 * 16),
                ("ri_user_time", ctypes.c_uint64),
                ("ri_system_time", ctypes.c_uint64),
                ("ri_pkg_idle_wkups", ctypes.c_uint64),
                ("ri_interrupt_wkups", ctypes.c_uint64),
                ("ri_pageins", ctypes.c_uint64),
                ("ri_wired_size", ctypes.c_uint64),
                ("ri_resident_size", ctypes.c_uint64),
                ("ri_phys_footprint", ctypes.c_uint64),
                ("ri_proc_start_abstime", ctypes.c_uint64),
                ("ri_proc_exit_abstime", ctypes.c_uint64),
                ("ri_child_user_time", ctypes.c_uint64),
                ("ri_child_system_time", ctypes.c_uint64),
                ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
                ("ri_child_interrupt_wkups", ctypes.c_uint64),
                ("ri_child_pageins", ctypes.c_uint64),
                ("ri_child_elapsed_abstime", ctypes.c_uint64),
                ("ri_diskio_bytesread", ctypes.c_uint64),
                ("ri_diskio_byteswritten", ctypes.c_uint64),
            ]

        libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        info = _RUsageInfoV2()
        target = os.getpid() if pid is None else int(pid)
        rc = libsystem.proc_pid_rusage(
            target, _RUSAGE_INFO_V2, ctypes.byref(info),
        )
        if rc != 0:
            return None
        footprint = int(info.ri_phys_footprint)
        if footprint <= 0:
            return None
        return footprint
    except Exception:  # noqa: BLE001
        return None


def _own_rss_bytes() -> int:
    try:
        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001
        return 0


def _live_children() -> list[psutil.Process]:
    try:
        return list(psutil.Process().children(recursive=True))
    except Exception:  # noqa: BLE001
        return []


def sample_aggregate(phase: str) -> dict[str, Any]:
    parent_rss = _own_rss_bytes()
    parent_phys = _phys_footprint_bytes()

    children_rss = 0
    children_phys = 0
    children_phys_readable = True
    n_children = 0
    for child in _live_children():
        n_children += 1
        try:
            children_rss += int(child.memory_info().rss)
        except Exception:  # noqa: BLE001
            continue
        cphys = _phys_footprint_bytes(child.pid)
        if cphys is None:
            children_phys_readable = False
        else:
            children_phys += cphys

    total_rss = parent_rss + children_rss
    if parent_phys is not None and children_phys_readable:
        total_phys: int | None = parent_phys + children_phys
    else:
        total_phys = None

    if total_phys is not None:
        phantom_delta = max(0, total_rss - total_phys)
        phantom_frac = (phantom_delta / total_rss) if total_rss > 0 else 0.0
    else:
        phantom_delta = None
        phantom_frac = None

    return {
        "phase": phase,
        "ts": datetime.now(timezone.utc).isoformat(),
        "n_children": n_children,
        "parent_rss": parent_rss,
        "parent_phys": parent_phys,
        "children_rss": children_rss,
        "children_phys": children_phys if children_phys_readable else None,
        "total_rss": total_rss,
        "total_phys": total_phys,
        "phantom_delta": phantom_delta,
        "phantom_frac": phantom_frac,
    }


_RESULT_SENTINEL = "PHYS_FOOTPRINT_RESULT_JSON "


class _PeakSampler:
    def __init__(
        self,
        interval: float = 0.25,
        out_fh: Any | None = None,
        out_lock: threading.Lock | None = None,
    ) -> None:
        self._interval = float(interval)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._phase = "boot"
        self._peak_rss = 0
        self._peak_sample: dict[str, Any] | None = None
        self._phase_peaks: dict[str, dict[str, Any]] = {}
        self._out_fh = out_fh
        self._out_lock = out_lock
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                phase = self._phase
            try:
                s = sample_aggregate(phase)
                if s["total_rss"] > self._peak_rss:
                    self._peak_rss = s["total_rss"]
                    self._peak_sample = s
                    if self._out_fh is not None and self._out_lock is not None:
                        row = dict(s)
                        row["kind"] = "continuous-peak"
                        with self._out_lock:
                            self._out_fh.write(json.dumps(row) + "\n")
                            self._out_fh.flush()
                existing = self._phase_peaks.get(phase)
                if existing is None or s["total_rss"] > existing["total_rss"]:
                    self._phase_peaks[phase] = s
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self._interval)

    def peak(self) -> dict[str, Any] | None:
        return self._peak_sample

    def peak_for_phase(self, phase: str) -> dict[str, Any] | None:
        return self._phase_peaks.get(phase)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def _stage_deferred_batch(home_root: Path, n_events: int) -> Path:
    deferred_dir = home_root / ".iai-mcp" / ".deferred-captures"
    deferred_dir.mkdir(parents=True, exist_ok=True)
    session = "phys-footprint-harness"
    fpath = deferred_dir / f"{session}-{int(time.time())}.jsonl"
    header = {
        "version": 1,
        "deferred_at": datetime.now(timezone.utc).isoformat(),
        "session_id": session,
        "cwd": str(home_root),
    }
    with fpath.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(header) + "\n")
        for i in range(n_events):
            ev = {
                "text": (
                    f"deferred capture {i}: a synthetic sentence with enough "
                    f"length to clear the drain gate and exercise reembed"
                ),
                "cue": f"cue-{i}",
                "tier": "episodic",
                "role": "user",
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            fh.write(json.dumps(ev) + "\n")
    return fpath


_CLUSTER_SIZE = 10


def _build_synthetic_edges(store: Any, n_records: int, edge_factor: float, seed: int) -> int:
    ids = _read_record_ids(store)
    if not ids:
        return 0

    n = len(ids)
    target = int(round(edge_factor * n_records))
    pairs: list[tuple[Any, Any]] = []
    for start in range(0, n, _CLUSTER_SIZE):
        cluster = ids[start:start + _CLUSTER_SIZE]
        c = len(cluster)
        if c < 2:
            continue
        for i in range(c):
            pairs.append((cluster[i], cluster[(i + 1) % c]))
        extra = max(0, int(round((edge_factor - 1.0) * c)))
        for k in range(extra):
            i = k % c
            j = (i + 2) % c
            if i != j:
                pairs.append((cluster[i], cluster[j]))
        if len(pairs) >= target:
            break

    pairs = pairs[:target] if len(pairs) > target else pairs
    inserted = 0
    batch = 2000
    for s in range(0, len(pairs), batch):
        chunk = pairs[s:s + batch]
        store.boost_edges(chunk, delta=0.1, edge_type="hebbian")
        inserted += len(chunk)
    return inserted


def _read_record_ids(store: Any) -> list[Any]:
    from uuid import UUID

    ids: list[Any] = []
    try:
        lock = getattr(store.db, "_conn_lock", None)
        if lock is not None:
            with lock:
                rows = store.db._conn.execute(
                    "SELECT id FROM records ORDER BY rowid"
                ).fetchall()
        else:
            rows = store.db._conn.execute(
                "SELECT id FROM records ORDER BY rowid"
            ).fetchall()
        for row in rows:
            raw = row[0] if hasattr(row, "__getitem__") else row["id"]
            try:
                ids.append(UUID(str(raw)))
            except (ValueError, TypeError):
                ids.append(raw)
    except Exception:  # noqa: BLE001
        return []
    return ids


def run_boot_sequence_arm(
    store: Any, peak_sampler: "_PeakSampler | None" = None,
) -> tuple[dict[str, Any], Any, Any, list]:
    from iai_mcp import retrieve, runtime_graph_cache

    if peak_sampler is not None:
        peak_sampler.set_phase("during-boot-sequence")
    rgc_result = runtime_graph_cache._rebuild_and_save_rgc(store)
    graph, assignment, rich_club = retrieve.build_runtime_graph(store)
    return rgc_result, graph, assignment, rich_club


_FIRST_RECALL_CUE = "alice daily routine recall probe"
_FIRST_RECALL_SESSION = "phys-footprint-harness-first-recall"


def run_first_recall_arm(
    store: Any,
    graph: Any,
    assignment: Any,
    rich_club: list,
    embedder: Any,
    peak_sampler: "_PeakSampler | None" = None,
) -> dict[str, Any]:
    import iai_mcp.pipeline as _pipeline

    if peak_sampler is not None:
        peak_sampler.set_phase("during-first-recall")

    _pipeline._last_recall_latency_ms = None
    t0 = time.perf_counter()
    response = _pipeline.recall_for_response(
        store=store,
        graph=graph,
        assignment=assignment,
        rich_club=rich_club,
        embedder=embedder,
        cue=_FIRST_RECALL_CUE,
        session_id=_FIRST_RECALL_SESSION,
        budget_tokens=1500,
        mode="concept",
    )
    wall_ms = (time.perf_counter() - t0) * 1000
    reported_ms = _pipeline._last_recall_latency_ms
    return {
        "response_hit_count": len(response.hits),
        "wall_ms": wall_ms,
        "reported_latency_ms": reported_ms,
        "degraded_early_return": reported_ms is None,
    }


_DISPATCH_SETTLED_SESSION = "phys-footprint-harness-dispatch-settled"
_DISPATCH_SETTLED_K = 32
_DISPATCH_SETTLED_SEED = 20260918


def run_dispatch_settled_arm(
    store: Any,
    dim: int,
    peak_sampler: "_PeakSampler | None" = None,
    k: int = _DISPATCH_SETTLED_K,
) -> dict[str, Any]:
    import numpy as _np

    from iai_mcp import core as _core

    if peak_sampler is not None:
        peak_sampler.set_phase("during-dispatch-settled")

    rng = _np.random.default_rng(_DISPATCH_SETTLED_SEED)
    dispatch_err: str | None = None
    hit_counts: list[int] = []
    for i in range(k):
        vec = rng.standard_normal(dim).astype(_np.float32)
        norm = float(_np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        try:
            resp = _core.dispatch(store, "memory_recall", {
                "cue": f"dispatch-settled probe {i}",
                "session_id": _DISPATCH_SETTLED_SESSION,
                "budget_tokens": 1500,
                "cue_embedding": vec.tolist(),
            })
            hit_counts.append(len(resp.get("hits", [])))
        except Exception as exc:  # noqa: BLE001
            dispatch_err = repr(exc)

    resident_count: int | None = None
    resident_source: str | None = None
    builder_graph = getattr(store, "_rank_builder_graph", None)
    if builder_graph is not None:
        try:
            resident_count = int(builder_graph.node_count())
            resident_source = "_rank_builder_graph"
        except Exception:  # noqa: BLE001
            resident_count = None
    else:
        handle = getattr(store, "_rank_index_handle", None)
        resident = getattr(handle, "resident", None) if handle is not None else None
        if resident is not None:
            try:
                resident_count = len(resident)
                resident_source = "_rank_index_handle.resident"
            except Exception:  # noqa: BLE001
                resident_count = None

    return {
        "k": k,
        "dispatch_err": dispatch_err,
        "hit_counts": hit_counts,
        "resident_count": resident_count,
        "resident_source": resident_source,
    }


def run_instance_count_probe(n: int) -> dict[str, Any]:
    from iai_mcp.graph import MemoryGraph
    from iai_mcp.store._rank_index import _RankIndexHandle

    corpus_shaped_graphs = 0
    handle_count = 0
    rank_index_count = 0
    threshold = 0.5 * n
    for obj in gc.get_objects():
        try:
            if isinstance(obj, MemoryGraph):
                if obj.node_count() >= threshold:
                    corpus_shaped_graphs += 1
            elif isinstance(obj, _RankIndexHandle):
                handle_count += 1
                if obj._index is not None:
                    rank_index_count += 1
        except ReferenceError:  # noqa: BLE001
            continue
    return {
        "corpus_shaped_memory_graph_instances": corpus_shaped_graphs,
        "rank_index_handle_instances": handle_count,
        "rank_index_instances": rank_index_count,
    }


_REDIRECTED_ENV_KEYS = (
    "HOME", "IAI_MCP_STORE", "IAI_MCP_USER_MODEL_PATH",
    "IAI_MCP_CRYPTO_PASSPHRASE", "PYTHON_KEYRING_BACKEND", "NUMBA_CACHE_DIR",
    "HF_HOME", "IAI_MCP_EMBED_OFFLINE",
)


def _real_home() -> Path:
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except (KeyError, ImportError, AttributeError):
        return Path.home()


def _redirect_env(tmp_root: Path) -> dict[str, str | None]:
    prev_env = {k: os.environ.get(k) for k in _REDIRECTED_ENV_KEYS}
    real_hf_home = os.environ.get("HF_HOME") or str(
        _real_home() / ".cache" / "huggingface"
    )
    os.environ["HOME"] = str(tmp_root)
    os.environ["IAI_MCP_STORE"] = str(tmp_root / ".iai-mcp" / "hippo")
    os.environ["IAI_MCP_USER_MODEL_PATH"] = str(
        tmp_root / ".iai-mcp" / "user_model.json"
    )
    if not prev_env["IAI_MCP_CRYPTO_PASSPHRASE"]:
        os.environ["IAI_MCP_CRYPTO_PASSPHRASE"] = (
            "iai-mcp-phys-footprint-harness-deterministic-2026"
        )
    os.environ["PYTHON_KEYRING_BACKEND"] = "keyring.backends.fail.Keyring"
    os.environ["NUMBA_CACHE_DIR"] = str(tmp_root / "numba-cache")
    os.environ["HF_HOME"] = real_hf_home
    os.environ["IAI_MCP_EMBED_OFFLINE"] = "1"
    sys.dont_write_bytecode = True
    return prev_env


def _restore_env(prev_env: dict[str, str | None]) -> None:
    for k, v in prev_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


_DEFAULT_FIXTURE_CACHE_ROOT_NAME = "iai-phys-fp-fixtures"


def _default_fixture_cache_root() -> Path:
    return Path.home() / ".cache" / _DEFAULT_FIXTURE_CACHE_ROOT_NAME


def _engine_generation() -> str:
    import hashlib

    try:
        import iai_mcp_native

        so_path = Path(iai_mcp_native.__file__)
        return hashlib.sha256(so_path.read_bytes()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return "unknown"


def _fixture_cache_dir(
    cache_root: Path, n: int, seed: int, edge_factor: float,
) -> Path:
    key = f"n{n}-seed{seed}-ef{edge_factor}"
    return cache_root / _engine_generation() / key


def _checkpoint_wal(store: Any) -> None:
    lock = getattr(store.db, "_conn_lock", None)
    if lock is not None:
        with lock:
            store.db._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    else:
        store.db._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


_EMPTY_WAL_HEADER_MAX_BYTES = 32


def _assert_no_wal_shm_sidecar(store_path: Path) -> None:
    offenders = sorted(
        f"{p}({p.stat().st_size}b)"
        for p in store_path.rglob("*")
        if (p.name.endswith("-wal") or p.name.endswith("-shm"))
        and p.stat().st_size > _EMPTY_WAL_HEADER_MAX_BYTES
    )
    if offenders:
        raise RuntimeError(
            "BUILD POSTCONDITION VIOLATION: -wal/-shm sidecar(s) carry "
            f"uncheckpointed data after store.close(): {offenders}"
        )


def _build_corpus_step(store: Any, *, n: int, seed: int, eff_dim: int) -> int:
    from iai_mcp.store._buffers import flush_record_buffer

    inserted = build_corpus(
        store, n=n, seed=seed, dim=eff_dim,
        varied_tags=True, with_hv_payload=True,
    )
    flush_record_buffer(store)
    return inserted


def _build_edges_step(store: Any, *, n: int, edge_factor: float, seed: int) -> int:
    from iai_mcp.store._buffers import flush_edge_buffer

    edges = _build_synthetic_edges(store, n, edge_factor, seed)
    flush_edge_buffer(store)
    return edges


def _warm_embedder_step(store: Any) -> tuple[Any, Any]:
    from iai_mcp.embed import embedder_for_store

    warm = embedder_for_store(store)
    prime_vec = warm.embed("alice daily routine warm-up prime encode")
    return warm, prime_vec


def _build_fixture_store(
    *, n: int, seed: int, edge_factor: float, cache_dir: Path,
) -> None:
    tmp_root = Path(os.path.realpath(tempfile.mkdtemp(prefix="iai-phys-fp-build-")))
    prev_env = _redirect_env(tmp_root)
    (tmp_root / ".iai-mcp").mkdir(parents=True, exist_ok=True)

    store = None
    try:
        from iai_mcp.store import MemoryStore

        store_path = Path(os.environ["IAI_MCP_STORE"])
        store_path.mkdir(parents=True, exist_ok=True)
        store = MemoryStore(path=store_path)
        eff_dim = int(store.embed_dim)

        _build_corpus_step(store, n=n, seed=seed, eff_dim=eff_dim)
        _build_edges_step(store, n=n, edge_factor=edge_factor, seed=seed)
        _warm_embedder_step(store)

        store.close()
        store = None

        _reopened = MemoryStore(path=store_path)
        try:
            _checkpoint_wal(_reopened)
        finally:
            _reopened.close()

        _assert_no_wal_shm_sidecar(store_path)

        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        shutil.copytree(store_path, cache_dir)
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass
        gc.collect()
        _restore_env(prev_env)
        shutil.rmtree(tmp_root, ignore_errors=True)


def _worker_run(
    *,
    n: int,
    seed: int,
    edge_factor: float,
    deferred_events: int,
    out_jsonl: Path | None,
    sleep_budget_sec: float,
    boot_sequence_only: bool = False,
    fixture_cache_dir: Path | None = None,
) -> dict[str, Any]:
    tmp_root = Path(os.path.realpath(tempfile.mkdtemp(prefix="iai-phys-fp-")))
    prev_env = _redirect_env(tmp_root)
    (tmp_root / ".iai-mcp").mkdir(parents=True, exist_ok=True)

    _violations: list[tuple[str, str]] = []
    _out_dir_for_allowlist = out_jsonl.parent if out_jsonl is not None else None
    _install_audit_hook(
        _build_allowlist_roots(tmp_root, _out_dir_for_allowlist), _violations,
    )

    phases: list[dict[str, Any]] = []
    out_fh = out_jsonl.open("w", encoding="utf-8") if out_jsonl is not None else None
    out_lock = threading.Lock()
    peak_sampler = _PeakSampler(
        interval=0.25, out_fh=out_fh, out_lock=out_lock,
    )
    peak_sampler.start()

    def record(label: str) -> dict[str, Any]:
        peak_sampler.set_phase(label)
        s = sample_aggregate(label)
        phases.append(s)
        if out_fh is not None:
            with out_lock:
                out_fh.write(json.dumps(s) + "\n")
                out_fh.flush()
        return s

    store = None
    remote_stub_originals: dict[str, object] = {}
    try:
        from iai_mcp.store import MemoryStore
        from iai_mcp.capture import drain_deferred_captures
        from iai_mcp.lifecycle_event_log import LifecycleEventLog
        from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline
        from iai_mcp.lilli.cycle.sleep_pipeline._memory_relief import (
            _step_memory_relief,
        )

        import iai_mcp.claude_cli as _cc

        def _boom(*_a: object, **_kw: object) -> dict:
            raise RuntimeError("remote subprocess blocked in phys-footprint harness")

        remote_stub_originals["cc_invoke_claude_sync"] = _cc.invoke_claude_sync
        remote_stub_originals["cc_invoke_claude_once"] = _cc.invoke_claude_once
        _cc.invoke_claude_sync = _boom  # type: ignore[assignment]
        _cc.invoke_claude_once = _boom  # type: ignore[assignment]
        try:
            import iai_mcp.reconsolidation_critic as _rc

            def _no_critic(_pool: object, **_kw: object) -> dict:
                return {}

            remote_stub_originals["rc_evaluate_batch_reconsolidation"] = (
                _rc.evaluate_batch_reconsolidation
            )
            _rc.evaluate_batch_reconsolidation = _no_critic  # type: ignore[assignment]
        except Exception:  # noqa: BLE001
            pass

        record("boot")

        store_path = Path(os.environ["IAI_MCP_STORE"])
        if fixture_cache_dir is not None:
            store_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(fixture_cache_dir, store_path)
            store = MemoryStore(path=store_path)
            eff_dim = int(store.embed_dim)
            inserted = n
            edges = int(round(edge_factor * n))
            corpus_sec = 0.0
            edges_sec = 0.0
            s_corpus = record("after-corpus")
            record("after-edges")
        else:
            store_path.mkdir(parents=True, exist_ok=True)
            store = MemoryStore(path=store_path)
            eff_dim = int(store.embed_dim)

            t0 = time.perf_counter()
            inserted = _build_corpus_step(store, n=n, seed=seed, eff_dim=eff_dim)
            corpus_sec = time.perf_counter() - t0
            s_corpus = record("after-corpus")

            t0 = time.perf_counter()
            edges = _build_edges_step(store, n=n, edge_factor=edge_factor, seed=seed)
            edges_sec = time.perf_counter() - t0
            record("after-edges")

        import iai_mcp.embed as _embed_mod

        t0 = time.perf_counter()
        warm, prime_vec = _warm_embedder_step(store)

        import numpy as _np

        _prime = list(_np.asarray(prime_vec, dtype=_np.float32))

        class _HeldEmbedder:
            def __init__(self, inner: object) -> None:
                self._inner = inner

            def embed(self, _text: object) -> list:
                return list(_prime)

            def __getattr__(self, name: str) -> object:
                return getattr(self._inner, name)

        held = _HeldEmbedder(warm)

        def _held(_store: object, **_kwargs: object) -> object:
            return held

        _embed_mod.embedder_for_store = _held  # type: ignore[assignment]
        warm_sec = time.perf_counter() - t0
        s_warm_baseline = record("after-warm-embedder")

        t0 = time.perf_counter()
        graph = assignment = rich_club = None
        try:
            _rgc_result, graph, assignment, rich_club = run_boot_sequence_arm(
                store, peak_sampler,
            )
        except Exception as exc:  # noqa: BLE001
            graph_err = repr(exc)
        else:
            graph_err = None
        graph_sec = time.perf_counter() - t0
        s_boot = record("after-boot-sequence")

        boot_seq_phase_peak = peak_sampler.peak_for_phase("during-boot-sequence")
        baseline_total_rss = s_warm_baseline["total_rss"]
        boot_sequence_peak_total_rss = (
            boot_seq_phase_peak["total_rss"] if boot_seq_phase_peak is not None
            else s_boot["total_rss"]
        )
        boot_sequence_delta_bytes = boot_sequence_peak_total_rss - baseline_total_rss

        t0 = time.perf_counter()
        if graph is not None:
            try:
                fr = run_first_recall_arm(
                    store, graph, assignment, rich_club, held,
                    peak_sampler=peak_sampler,
                )
                first_recall_err = None
            except Exception as exc:  # noqa: BLE001
                first_recall_err = repr(exc)
                fr = {
                    "response_hit_count": 0, "wall_ms": None,
                    "reported_latency_ms": None, "degraded_early_return": True,
                }
        else:
            first_recall_err = f"skipped: boot_sequence_arm failed: {graph_err}"
            fr = {
                "response_hit_count": 0, "wall_ms": None,
                "reported_latency_ms": None, "degraded_early_return": True,
            }
        first_recall_sec = time.perf_counter() - t0
        s_after_first_recall = record("after-first-recall")

        first_recall_phase_peak = peak_sampler.peak_for_phase("during-first-recall")
        first_recall_peak_total_rss = (
            first_recall_phase_peak["total_rss"] if first_recall_phase_peak is not None
            else s_after_first_recall["total_rss"]
        )
        first_recall_delta_bytes = (
            s_after_first_recall["total_rss"] - s_boot["total_rss"]
        )

        t0 = time.perf_counter()
        try:
            dispatch_settled = run_dispatch_settled_arm(
                store, eff_dim, peak_sampler=peak_sampler,
            )
        except Exception as exc:  # noqa: BLE001
            dispatch_settled = {
                "k": 0, "dispatch_err": repr(exc), "hit_counts": [],
                "resident_count": None, "resident_source": None,
            }
        dispatch_settled_sec = time.perf_counter() - t0
        s_after_dispatch_settled = record("after-dispatch-settled")

        dispatch_settled_phase_peak = peak_sampler.peak_for_phase("during-dispatch-settled")
        dispatch_settled_peak_total_rss = (
            dispatch_settled_phase_peak["total_rss"] if dispatch_settled_phase_peak is not None
            else s_after_dispatch_settled["total_rss"]
        )
        settled_dispatch_delta_bytes = (
            s_after_dispatch_settled["total_rss"] - s_after_first_recall["total_rss"]
        )
        settled_dispatch_delta_mib_per_1k = (
            (settled_dispatch_delta_bytes / (1024 * 1024)) / (n / 1000.0)
            if n else 0.0
        )

        try:
            instance_counts = run_instance_count_probe(n)
        except Exception as exc:  # noqa: BLE001
            instance_counts = {"error": repr(exc)}

        if boot_sequence_only:
            completed = []
            sleep_err = None
            sleep_interrupted = False
            sleep_sec = 0.0
            drain_counts = {"skipped": "boot_sequence_only"}
            drain_sec = 0.0
        else:
            sleep_log_dir = tmp_root / ".iai-mcp" / "logs"
            sleep_log_dir.mkdir(parents=True, exist_ok=True)
            event_log = LifecycleEventLog(log_dir=sleep_log_dir)
            pipeline = SleepPipeline(
                store=store,
                lifecycle_state_path=tmp_root / ".iai-mcp" / "lifecycle_state.json",
                event_log=event_log,
            )
            peak_sampler.set_phase("during-sleep-cycle")
            t0 = time.perf_counter()
            sleep_deadline = t0 + float(sleep_budget_sec)

            def _interrupt() -> bool:
                return time.perf_counter() >= sleep_deadline

            try:
                sleep_result = pipeline.force_run(interrupt_check=_interrupt)
                completed = [
                    getattr(s, "name", str(s))
                    for s in sleep_result.get("completed_steps", [])
                ]
                sleep_err = sleep_result.get("error")
                sleep_interrupted = bool(sleep_result.get("interrupted", False))
            except Exception as exc:  # noqa: BLE001
                completed = []
                sleep_err = repr(exc)
                sleep_interrupted = False
            sleep_sec = time.perf_counter() - t0
            record("after-sleep-cycle")

            staged = _stage_deferred_batch(tmp_root, deferred_events)
            peak_sampler.set_phase("during-drain")
            t0 = time.perf_counter()
            try:
                drain_counts = drain_deferred_captures(store)
            except Exception as exc:  # noqa: BLE001
                drain_counts = {"error": repr(exc)}
            drain_sec = time.perf_counter() - t0
            record("after-drain")

        relief = _step_memory_relief("post-measurement")
        gc.collect()
        s_relief = record("after-memory-relief")

        boundary_peak = max(phases, key=lambda p: p["total_rss"])
        cont_peak = peak_sampler.peak()
        if cont_peak is not None and cont_peak["total_rss"] > boundary_peak["total_rss"]:
            top = cont_peak
        else:
            top = boundary_peak
        peak_rss = top["total_rss"]
        peak_phys = top["total_phys"]
        peak_rss_phase = top["phase"]

        result: dict[str, Any] = {
            "ok": True,
            "n": n,
            "dim": eff_dim,
            "inserted_records": inserted,
            "inserted_edges": edges,
            "edge_factor_actual": round(edges / n, 4) if n else 0.0,
            "deferred_events": deferred_events,
            "graph_err": graph_err,
            "sleep_completed_steps": completed,
            "sleep_interrupted": sleep_interrupted,
            "sleep_err": str(sleep_err) if sleep_err else None,
            "drain_counts": drain_counts,
            "durations_sec": {
                "corpus": round(corpus_sec, 2),
                "edges": round(edges_sec, 2),
                "warm_embedder": round(warm_sec, 2),
                "boot_sequence": round(graph_sec, 2),
                "first_recall": round(first_recall_sec, 2),
                "dispatch_settled": round(dispatch_settled_sec, 2),
                "sleep_cycle": round(sleep_sec, 2),
                "drain": round(drain_sec, 2),
            },
            "memory_relief": relief,
            "phases": phases,
            "continuous_peak": cont_peak,
            "peak_rss": peak_rss,
            "peak_rss_phase": peak_rss_phase,
            "peak_phys": peak_phys,
            "peak_phantom_delta": (
                max(0, peak_rss - peak_phys) if peak_phys is not None else None
            ),
            "peak_phantom_frac": (
                (max(0, peak_rss - peak_phys) / peak_rss)
                if (peak_phys is not None and peak_rss > 0)
                else None
            ),
            "post_relief_rss": s_relief["total_rss"],
            "post_relief_phys": s_relief["total_phys"],
            "baseline_total_rss": baseline_total_rss,
            "boot_sequence_peak_total_rss": boot_sequence_peak_total_rss,
            "boot_sequence_delta_bytes": boot_sequence_delta_bytes,
            "first_recall_wall_ms": fr.get("wall_ms"),
            "first_recall_reported_latency_ms": fr.get("reported_latency_ms"),
            "first_recall_degraded_early_return": fr.get("degraded_early_return"),
            "first_recall_hit_count": fr.get("response_hit_count"),
            "first_recall_delta_bytes": first_recall_delta_bytes,
            "first_recall_peak_total_rss": first_recall_peak_total_rss,
            "first_recall_err": first_recall_err,
            "dispatch_settled_k": dispatch_settled.get("k"),
            "dispatch_settled_hit_counts": dispatch_settled.get("hit_counts"),
            "dispatch_settled_err": dispatch_settled.get("dispatch_err"),
            "dispatch_settled_resident_count": dispatch_settled.get("resident_count"),
            "dispatch_settled_resident_source": dispatch_settled.get("resident_source"),
            "dispatch_settled_peak_total_rss": dispatch_settled_peak_total_rss,
            "settled_dispatch_delta_bytes": settled_dispatch_delta_bytes,
            "settled_dispatch_delta_mib_per_1k": settled_dispatch_delta_mib_per_1k,
            "instance_counts": instance_counts,
        }
        return result

    finally:
        try:
            peak_sampler.stop()
        except Exception:  # noqa: BLE001
            pass
        if out_fh is not None:
            try:
                out_fh.close()
            except Exception:  # noqa: BLE001
                pass
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass
        gc.collect()
        if remote_stub_originals:
            try:
                import iai_mcp.claude_cli as _cc_restore

                if "cc_invoke_claude_sync" in remote_stub_originals:
                    _cc_restore.invoke_claude_sync = (  # type: ignore[assignment]
                        remote_stub_originals["cc_invoke_claude_sync"]
                    )
                if "cc_invoke_claude_once" in remote_stub_originals:
                    _cc_restore.invoke_claude_once = (  # type: ignore[assignment]
                        remote_stub_originals["cc_invoke_claude_once"]
                    )
                if "rc_evaluate_batch_reconsolidation" in remote_stub_originals:
                    import iai_mcp.reconsolidation_critic as _rc_restore

                    _rc_restore.evaluate_batch_reconsolidation = (  # type: ignore[assignment]
                        remote_stub_originals["rc_evaluate_batch_reconsolidation"]
                    )
            except Exception:  # noqa: BLE001
                pass
        _restore_env(prev_env)
        shutil.rmtree(tmp_root, ignore_errors=True)
        if _violations:
            detail = "; ".join(f"{event}:{path}" for event, path in _violations[:20])
            raise RuntimeError(
                f"HERMETICITY VIOLATION: {len(_violations)} filesystem write(s) "
                f"outside the worker's allowlist. First violations: {detail}"
            )


def _fmt_gib(b: int | None) -> str:
    if b is None:
        return "    n/a"
    return f"{b / _BYTES_PER_GIB:6.3f}"


def _fmt_mib(b: int | None) -> str:
    if b is None:
        return "   n/a"
    return f"{b / _BYTES_PER_MIB:6.0f}"


def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "  n/a"
    return f"{x * 100:4.1f}%"


def _run_capped_worker(
    *,
    n: int,
    seed: int,
    edge_factor: float,
    deferred_events: int,
    cap_gib: float,
    sample_interval: float,
    sleep_budget_sec: float,
    out_dir: Path,
    boot_sequence_only: bool = False,
    fixture_cache_dir: Path | None = None,
    out_jsonl_name: str | None = None,
) -> dict[str, Any]:
    out_jsonl = out_dir / (out_jsonl_name or f"phases-n{n}.jsonl")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--n", str(n),
        "--seed", str(seed),
        "--edge-factor", str(edge_factor),
        "--deferred-events", str(deferred_events),
        "--sleep-budget-sec", str(sleep_budget_sec),
        "--worker-out", str(out_jsonl),
    ]
    if boot_sequence_only:
        cmd.append("--boot-sequence-only")
    if fixture_cache_dir is not None:
        cmd.extend(["--fixture-cache-dir", str(fixture_cache_dir)])
    cap_bytes = cap_gib * _BYTES_PER_GIB

    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    peak_worker_rss = 0
    aborted = False
    abort_reason = ""
    try:
        ps_proc = psutil.Process(proc.pid)
    except Exception:  # noqa: BLE001
        ps_proc = None

    while True:
        ret = proc.poll()
        if ret is not None:
            break
        subtree_rss = 0
        if ps_proc is not None:
            try:
                subtree_rss = int(ps_proc.memory_info().rss)
                for ch in ps_proc.children(recursive=True):
                    try:
                        subtree_rss += int(ch.memory_info().rss)
                    except Exception:  # noqa: BLE001
                        continue
            except Exception:  # noqa: BLE001
                subtree_rss = 0
        peak_worker_rss = max(peak_worker_rss, subtree_rss)
        if subtree_rss > cap_bytes:
            aborted = True
            abort_reason = (
                f"worker subtree RSS {subtree_rss / _BYTES_PER_GIB:.3f} GiB "
                f"exceeded cap {cap_gib:.3f} GiB at N={n}"
            )
            _kill_tree(proc, ps_proc)
            break
        time.sleep(sample_interval)

    stdout, stderr = proc.communicate(timeout=60)

    if aborted:
        return {
            "ok": False,
            "aborted": True,
            "n": n,
            "reason": abort_reason,
            "peak_worker_rss": peak_worker_rss,
            "stderr_tail": (stderr or "")[-2000:],
        }

    if proc.returncode != 0:
        return {
            "ok": False,
            "aborted": False,
            "n": n,
            "error": f"worker exited with code {proc.returncode}",
            "peak_worker_rss": peak_worker_rss,
            "stderr_tail": (stderr or "")[-2000:],
        }

    result: dict[str, Any] | None = None
    for line in (stdout or "").splitlines():
        if line.startswith(_RESULT_SENTINEL):
            try:
                result = json.loads(line[len(_RESULT_SENTINEL):])
            except json.JSONDecodeError:
                result = None
            break
    if result is None:
        return {
            "ok": False,
            "aborted": False,
            "n": n,
            "error": "worker produced no parseable result line",
            "peak_worker_rss": peak_worker_rss,
            "stdout_tail": (stdout or "")[-2000:],
            "stderr_tail": (stderr or "")[-2000:],
        }
    result["peak_worker_rss_observed_by_parent"] = peak_worker_rss
    return result


def _kill_tree(proc: subprocess.Popen, ps_proc: "psutil.Process | None") -> None:
    procs: list[psutil.Process] = []
    if ps_proc is not None:
        try:
            procs = ps_proc.children(recursive=True)
        except Exception:  # noqa: BLE001
            procs = []
        procs.append(ps_proc)
    for p in procs:
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    gone, alive = psutil.wait_procs(procs, timeout=5) if procs else ([], [])
    for p in alive:
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass
    try:
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def _print_phase_table(result: dict[str, Any]) -> None:
    n = result.get("n")
    print(f"\n=== N={n} per-phase aggregate (RSS / phys_footprint, GiB) ===")
    print(
        f"{'phase':<26} {'RSS':>7} {'phys':>7} {'phantom':>8} "
        f"{'chld#':>5} {'chRSS(MiB)':>11} {'totRSS':>7} {'totPhys':>7}"
    )
    for p in result.get("phases", []):
        phantom = p.get("phantom_delta")
        print(
            f"{p['phase']:<26} "
            f"{_fmt_gib(p['parent_rss'])} "
            f"{_fmt_gib(p['parent_phys'])} "
            f"{_fmt_gib(phantom)} "
            f"{p['n_children']:>5} "
            f"{_fmt_mib(p['children_rss']):>11} "
            f"{_fmt_gib(p['total_rss'])} "
            f"{_fmt_gib(p['total_phys'])}"
        )


def _print_summary(results: list[dict[str, Any]]) -> None:
    print("\n=== SUMMARY (per scale) ===")
    print(
        f"{'N':>7} {'peakRSS':>8} {'peakPhys':>8} {'phantomGiB':>11} "
        f"{'phantom%':>9} {'postReliefPhys':>15} {'status':>10}"
    )
    for r in results:
        n = r.get("n")
        if not r.get("ok"):
            status = "ABORTED" if r.get("aborted") else "ERROR"
            print(f"{n:>7} {'-':>8} {'-':>8} {'-':>11} {'-':>9} {'-':>15} {status:>10}")
            continue
        print(
            f"{n:>7} "
            f"{_fmt_gib(r.get('peak_rss'))} "
            f"{_fmt_gib(r.get('peak_phys'))} "
            f"{_fmt_gib(r.get('peak_phantom_delta'))} "
            f"{_fmt_pct(r.get('peak_phantom_frac')):>9} "
            f"{_fmt_gib(r.get('post_relief_phys')):>15} "
            f"{'OK':>10}"
        )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="phys_footprint_harness",
        description=(
            "Hermetic phys_footprint vs RSS phantom-memory harness. Builds an "
            "N-record synthetic warm working set in a tmp store and measures, "
            "at each heavy warm phase, how much of RSS is phantom (reusable "
            "pages phys_footprint/jetsam exclude). Runs each scale in a capped "
            "subprocess."
        ),
    )
    parser.add_argument(
        "--n", type=int, nargs="+", default=[30000],
        help="record count(s) to seed; multiple values run sequentially",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--edge-factor", type=float, default=1.3,
        help="edges = round(edge_factor * N) (default 1.3)",
    )
    parser.add_argument(
        "--deferred-events", type=int, default=250,
        help="deferred-capture events staged for the drain (default 250)",
    )
    parser.add_argument(
        "--cap-gib", type=float, default=4.5,
        help="hard RSS cap (GiB) — worker killed if its subtree exceeds it",
    )
    parser.add_argument(
        "--sample-interval", type=float, default=1.0,
        help="seconds between worker RSS samples in the parent (default 1.0)",
    )
    parser.add_argument(
        "--sleep-budget-sec", type=float, default=180.0,
        help=(
            "wall-clock budget for the in-process sleep cycle (default 180); "
            "the cycle is interrupted after this so the slow late REM steps do "
            "not grind for tens of minutes — the memory peak is reached earlier"
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="directory for per-scale phase jsonl + summary json (optional)",
    )
    parser.add_argument(
        "--boot-sequence-only", action="store_true",
        help=(
            "skip the sleep-cycle and drain phases (irrelevant to the "
            "boot-sequence delta, which is scoped to the boot-sequence phase "
            "only) so a scale sweep completes in a small fraction of the time"
        ),
    )
    parser.add_argument(
        "--build-fixture", action="store_true",
        help=(
            "build a cached fixture store per --n/--seed/--edge-factor and "
            "exit (no measurement) -- the two-process split's BUILD half"
        ),
    )
    parser.add_argument(
        "--use-fixture", action="store_true",
        help=(
            "measure against a cached fixture (built via --build-fixture) "
            "instead of building a fresh corpus per trial -- the "
            "two-process split's MEASURE half; implies --boot-sequence-only"
        ),
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help="override the default fixture cache root (~/.cache/iai-phys-fp-fixtures)",
    )
    parser.add_argument(
        "--trials", type=int, default=3,
        help="fresh-copy measurement trials per scale under --use-fixture (default 3)",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--fixture-cache-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker:
        n = args.n[0]
        try:
            result = _worker_run(
                n=n,
                seed=args.seed,
                edge_factor=args.edge_factor,
                deferred_events=args.deferred_events,
                out_jsonl=args.worker_out,
                sleep_budget_sec=args.sleep_budget_sec,
                boot_sequence_only=args.boot_sequence_only,
                fixture_cache_dir=args.fixture_cache_dir,
            )
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "n": n, "error": repr(exc)}
        sys.stdout.write(_RESULT_SENTINEL + json.dumps(result, default=str) + "\n")
        sys.stdout.flush()
        return 0 if result.get("ok") else 1

    if args.build_fixture:
        cache_root = args.cache_dir or _default_fixture_cache_root()
        for n in args.n:
            cache_dir = _fixture_cache_dir(cache_root, n, args.seed, args.edge_factor)
            print(f"[fixture] building n={n} seed={args.seed} edge_factor={args.edge_factor} -> {cache_dir}")
            _build_fixture_store(
                n=n, seed=args.seed, edge_factor=args.edge_factor, cache_dir=cache_dir,
            )
            print(f"[fixture] built {cache_dir}")
        return 0

    out_dir = (args.out or Path(tempfile.mkdtemp(prefix="iai-phys-fp-out-"))).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"phys_footprint harness — scales={args.n} cap={args.cap_gib} GiB "
        f"edge_factor={args.edge_factor} out={out_dir}"
    )

    cache_root = args.cache_dir or _default_fixture_cache_root()
    results: list[dict[str, Any]] = []
    for n in args.n:
        fixture_cache_dir: Path | None = None
        trial_count = 1
        if args.use_fixture:
            fixture_cache_dir = _fixture_cache_dir(cache_root, n, args.seed, args.edge_factor)
            if not fixture_cache_dir.exists():
                print(
                    f"[scale N={n}] ERROR: no cached fixture at {fixture_cache_dir} "
                    "-- run --build-fixture first"
                )
                results.append({
                    "ok": False, "n": n,
                    "error": f"missing fixture at {fixture_cache_dir}",
                })
                continue
            trial_count = max(1, args.trials)

        for trial in range(trial_count):
            label = f"N={n}" if not args.use_fixture else f"N={n} trial {trial + 1}/{trial_count}"
            out_jsonl_name = (
                f"phases-n{n}.jsonl" if not args.use_fixture
                else f"phases-n{n}-trial{trial}.jsonl"
            )
            print(f"\n[scale {label}] spawning capped worker ...")
            t0 = time.perf_counter()
            result = _run_capped_worker(
                n=n,
                seed=args.seed,
                edge_factor=args.edge_factor,
                deferred_events=args.deferred_events,
                cap_gib=args.cap_gib,
                sample_interval=args.sample_interval,
                sleep_budget_sec=args.sleep_budget_sec,
                out_dir=out_dir,
                boot_sequence_only=args.boot_sequence_only or args.use_fixture,
                fixture_cache_dir=fixture_cache_dir,
                out_jsonl_name=out_jsonl_name,
            )
            result["wall_sec"] = round(time.perf_counter() - t0, 1)
            if args.use_fixture:
                result["trial"] = trial
            results.append(result)
            if result.get("ok"):
                _print_phase_table(result)
                print(
                    f"[scale {label}] peak_rss={_fmt_gib(result.get('peak_rss'))} GiB "
                    f"peak_phys={_fmt_gib(result.get('peak_phys'))} GiB "
                    f"phantom_frac={_fmt_pct(result.get('peak_phantom_frac'))} "
                    f"({result['wall_sec']}s)"
                )
            else:
                if result.get("aborted"):
                    print(f"[scale {label}] ABORTED: {result.get('reason')}")
                    print(f"[scale {label}] stopping the scale sweep at the cap; "
                          "reporting trend from completed scales.")
                    _persist_results(out_dir, results)
                    _print_summary(results)
                    return 0
                print(f"[scale {label}] ERROR: {result.get('error')}")
                if result.get("stderr_tail"):
                    print("---- worker stderr tail ----")
                    print(result["stderr_tail"])

    _persist_results(out_dir, results)
    _print_summary(results)
    return 0


def _persist_results(out_dir: Path, results: list[dict[str, Any]]) -> None:
    summary_path = out_dir / "summary.json"
    try:
        summary_path.write_text(
            json.dumps(results, indent=2, default=str), encoding="utf-8"
        )
        print(f"\nresults written to {summary_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"failed to write summary: {exc!r}")


_MARGINAL_CEILINGS: dict[str, float | None] = {
    "first_recall_delta_mib_per_1k": 14.0,
    "first_recall_peak_mib_per_1k": 40.0,
    "boot_sequence_delta_mib_per_1k": 25.0,
    "first_recall_latency_ms": 2100.0,
}

_MARGINAL_COST_BYTE_METRICS: tuple[tuple[str, str], ...] = (
    ("first_recall_delta_bytes", "first_recall_delta_mib_per_1k"),
    ("first_recall_peak_total_rss", "first_recall_peak_mib_per_1k"),
    ("boot_sequence_delta_bytes", "boot_sequence_delta_mib_per_1k"),
)


def assert_bounded_marginal_cost(
    results: list[dict[str, Any]], ceilings: dict[str, float | None],
) -> None:
    required = tuple(ceilings_key for _metric, ceilings_key in _MARGINAL_COST_BYTE_METRICS)
    required += ("first_recall_latency_ms",)
    missing = [k for k in required if ceilings.get(k) is None]
    if missing:
        raise RuntimeError(
            f"UNPINNED MARGINAL-COST CEILING(S): {missing} -- the gate "
            "cannot vacuously pass with an unset ceiling; pin from a "
            "measured baseline sweep first."
        )

    ok_results = sorted((r for r in results if r.get("ok")), key=lambda r: r["n"])
    if len(ok_results) < 2:
        raise RuntimeError(
            f"at least 2 successful scales are required to compute a "
            f"marginal cost; got {len(ok_results)}."
        )

    failures: list[str] = []
    for low, high in zip(ok_results, ok_results[1:]):
        delta_n_k = (high["n"] - low["n"]) / 1000.0
        if delta_n_k <= 0:
            raise RuntimeError(
                f"non-increasing scale pair (N={low['n']}, N={high['n']}) -- "
                "results must be strictly increasing in N."
            )
        for metric_key, ceiling_key in _MARGINAL_COST_BYTE_METRICS:
            lo_val = low.get(metric_key)
            hi_val = high.get(metric_key)
            if lo_val is None or hi_val is None:
                failures.append(
                    f"{metric_key} missing at N={low['n']} or N={high['n']}"
                )
                continue
            marginal_mib = (hi_val - lo_val) / _BYTES_PER_MIB / delta_n_k
            ceiling = ceilings[ceiling_key]
            if marginal_mib > ceiling:
                failures.append(
                    f"{metric_key} marginal {marginal_mib:.2f} MiB/1k > "
                    f"ceiling {ceiling:.2f} MiB/1k (N={low['n']}->N={high['n']})"
                )

    largest = ok_results[-1]
    wall_ms = largest.get("first_recall_wall_ms")
    latency_ceiling = ceilings["first_recall_latency_ms"]
    if wall_ms is None:
        failures.append(f"first_recall_wall_ms missing at N={largest['n']}")
    elif wall_ms > latency_ceiling:
        failures.append(
            f"first_recall_wall_ms {wall_ms:.1f}ms > ceiling "
            f"{latency_ceiling:.1f}ms at N={largest['n']}"
        )

    if failures:
        raise AssertionError(
            "BOUNDED MARGINAL COST VIOLATION(S):\n" + "\n".join(failures)
        )


if __name__ == "__main__":
    sys.exit(_main())

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import psutil


_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_PATH = str(_REPO_ROOT / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)
_REPO_ROOT_STR = str(_REPO_ROOT)
if _REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, _REPO_ROOT_STR)


_VOLATILE_PREFIXES: tuple[str, ...] = (
    "wrappers/",
    "logs/",
    ".capture-state/",
    ".deferred-captures/",
    ".daemon.sock",
    ".daemon-state",
    ".daemon-watchdog.log",
    ".session-start-payload",
    ".heartbeat",
    "wake.signal",
    ".wake.signal",
    ".locked",
    ".lock",
)


def _real_store_signature() -> object:
    real = Path.home() / ".iai-mcp"
    if not real.exists():
        return None
    sig: dict[str, tuple[int, int]] = {}
    for p in real.rglob("*"):
        try:
            rel = str(p.relative_to(real))
        except ValueError:
            continue
        if any(
            rel.startswith(v) or rel == v.rstrip("/")
            for v in _VOLATILE_PREFIXES
        ):
            continue
        if not p.is_file():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        sig[rel] = (st.st_size, st.st_mtime_ns)
    return sig


def _install_remote_stubs() -> dict[str, object]:
    def _boom(*_a: object, **_kw: object) -> dict:
        raise RuntimeError(
            "remote subprocess call attempted inside the RSS attribution "
            "harness (must never happen — harness is local-only)"
        )

    import iai_mcp.claude_cli as cc

    originals: dict[str, object] = {
        "cc_invoke_claude_sync": cc.invoke_claude_sync,
        "cc_invoke_claude_once": cc.invoke_claude_once,
    }
    cc.invoke_claude_sync = _boom  # type: ignore[assignment]
    cc.invoke_claude_once = _boom  # type: ignore[assignment]

    import iai_mcp.reconsolidation_critic as rc

    def _no_critic(_pool: object, **_kw: object) -> dict:
        return {}

    originals["rc_evaluate_batch_reconsolidation"] = (
        rc.evaluate_batch_reconsolidation
    )
    rc.evaluate_batch_reconsolidation = _no_critic  # type: ignore[assignment]
    return originals


def _restore_remote_stubs(originals: dict[str, object]) -> None:
    if not originals:
        return
    import iai_mcp.claude_cli as cc

    if "cc_invoke_claude_sync" in originals:
        cc.invoke_claude_sync = originals["cc_invoke_claude_sync"]  # type: ignore[assignment]
    if "cc_invoke_claude_once" in originals:
        cc.invoke_claude_once = originals["cc_invoke_claude_once"]  # type: ignore[assignment]

    if "rc_evaluate_batch_reconsolidation" in originals:
        import iai_mcp.reconsolidation_critic as rc

        rc.evaluate_batch_reconsolidation = (  # type: ignore[assignment]
            originals["rc_evaluate_batch_reconsolidation"]
        )


def _ru_maxrss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(r)
    return int(r) * 1024


class _Sampler:
    def __init__(
        self,
        out_fh: io.TextIOBase,
        out_lock: threading.Lock,
        interval_sec: float = 5.0,
    ) -> None:
        self._fh = out_fh
        self._lock = out_lock
        self._interval = float(interval_sec)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._proc = psutil.Process()
        self._cycle_idx = -1
        self._step_label = "boot"
        self._samples: list[dict[str, Any]] = []

    def set_cycle(self, cycle_idx: int, step_label: str) -> None:
        self._cycle_idx = int(cycle_idx)
        self._step_label = str(step_label)

    def emit_marker(self, cycle_idx: int, step_label: str, rss_bytes: int) -> None:
        pa_pool_bytes = 0
        pa_pool_max = 0
        try:
            from iai_mcp.hippo import _schema as _pa
            _mp = _pa.default_memory_pool()
            pa_pool_bytes = int(_mp.bytes_allocated())
            pa_pool_max = int(_mp.max_memory())
        except Exception:
            pass
        try:
            mi = self._proc.memory_full_info()
            uss = int(getattr(mi, "uss", 0) or 0)
            pss = int(getattr(mi, "pss", 0) or 0)
        except Exception:
            uss = 0
            pss = 0
        row = {
            "kind": "sample",
            "t": time.monotonic(),
            "rss_bytes": int(rss_bytes),
            "uss_bytes": uss,
            "pss_bytes": pss,
            "pa_pool_bytes": pa_pool_bytes,
            "pa_pool_max": pa_pool_max,
            "cycle_idx": int(cycle_idx),
            "step": str(step_label),
        }
        self._samples.append(row)
        with self._lock:
            self._fh.write(json.dumps(row) + "\n")
            self._fh.flush()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                mi = self._proc.memory_full_info()
                pa_pool_bytes = 0
                pa_pool_max = 0
                try:
                    from iai_mcp.hippo import _schema as _pa
                    _mp = _pa.default_memory_pool()
                    pa_pool_bytes = int(_mp.bytes_allocated())
                    pa_pool_max = int(_mp.max_memory())
                except Exception:
                    pass
                row = {
                    "kind": "sample",
                    "t": time.monotonic(),
                    "rss_bytes": int(mi.rss),
                    "uss_bytes": int(getattr(mi, "uss", 0) or 0),
                    "pss_bytes": int(getattr(mi, "pss", 0) or 0),
                    "pa_pool_bytes": pa_pool_bytes,
                    "pa_pool_max": pa_pool_max,
                    "cycle_idx": self._cycle_idx,
                    "step": self._step_label,
                }
                self._samples.append(row)
                with self._lock:
                    self._fh.write(json.dumps(row) + "\n")
                    self._fh.flush()
            except Exception:
                pass
            self._stop.wait(self._interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def _dump_vmmap(pid: int, out_path: Path) -> str | None:
    if sys.platform != "darwin":
        out_path.write_text(
            "# vmmap not available on non-darwin; "
            "/proc/$pid/smaps is the Linux equivalent and is not "
            "collected here\n",
            encoding="utf-8",
        )
        return None
    try:
        result = subprocess.run(
            ["/usr/bin/vmmap", "-resident", str(pid)],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        text = result.stdout or ""
        out_path.write_text(text, encoding="utf-8")
        return text
    except (subprocess.TimeoutExpired, OSError):
        out_path.write_text(
            "# vmmap dump failed (timeout or OSError)\n",
            encoding="utf-8",
        )
        return None


def _capture_per_cycle_state(store: Any, pid: int, cycle_idx: int) -> dict[str, Any]:
    proc = psutil.Process(pid)
    mi = proc.memory_full_info()

    state: dict[str, Any] = {
        "cycle": int(cycle_idx),
        "ts": time.monotonic(),
        "uss_bytes": int(getattr(mi, "uss", 0) or 0),
        "rss_bytes": int(mi.rss),
        "pss_bytes": int(getattr(mi, "pss", 0) or 0),
        "ru_maxrss_bytes": _ru_maxrss_bytes(),
    }

    try:
        active = store.db._hnsw
        state["hnsw_active_count"] = int(active.get_current_count())
        state["hnsw_active_capacity"] = int(active.get_max_elements())
    except Exception:
        state["hnsw_active_count"] = None
        state["hnsw_active_capacity"] = None

    try:
        standby = getattr(store.db, "_hnsw_standby", None)
        if standby is not None:
            state["hnsw_standby_count"] = int(standby.get_current_count())
            state["hnsw_standby_capacity"] = int(standby.get_max_elements())
        else:
            state["hnsw_standby_count"] = None
            state["hnsw_standby_capacity"] = None
    except Exception:
        state["hnsw_standby_count"] = None
        state["hnsw_standby_capacity"] = None

    try:
        lock = getattr(store.db, "_conn_lock", None)
        if lock is not None:
            with lock:
                state["sqlite_page_count"] = int(
                    store.db._conn.execute("PRAGMA page_count").fetchone()[0]
                )
                state["sqlite_page_size"] = int(
                    store.db._conn.execute("PRAGMA page_size").fetchone()[0]
                )
                state["sqlite_cache_size_pages"] = int(
                    store.db._conn.execute("PRAGMA cache_size").fetchone()[0]
                )
        else:
            state["sqlite_page_count"] = None
            state["sqlite_page_size"] = None
            state["sqlite_cache_size_pages"] = None
    except Exception:
        state["sqlite_page_count"] = None
        state["sqlite_page_size"] = None
        state["sqlite_cache_size_pages"] = None

    try:
        objs = gc.get_objects()
        state["gc_objects_total"] = len(objs)
        state["embedder_instances"] = sum(
            1 for o in objs if type(o).__name__ == "Embedder"
        )
    except Exception:
        state["gc_objects_total"] = None
        state["embedder_instances"] = None

    return state


def _stage_deferred_batch(
    home_root: Path,
    cycle_idx: int,
    n_events: int = 250,
) -> Path:
    deferred_dir = home_root / ".iai-mcp" / ".deferred-captures"
    deferred_dir.mkdir(parents=True, exist_ok=True)
    session = f"rss-rca-cycle-{cycle_idx}"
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
                    f"deferred capture {i} cycle {cycle_idx}: a synthetic "
                    f"sentence with enough length to clear the drain gate"
                ),
                "cue": f"cue-{cycle_idx}-{i}",
                "tier": "episodic",
                "role": "user",
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            fh.write(json.dumps(ev) + "\n")
    return fpath


def _take_snapshot_with_numpy() -> tuple[
    "tracemalloc.Snapshot", "tracemalloc.Snapshot",
]:
    snap = tracemalloc.take_snapshot()
    try:
        np_domain = np.lib.tracemalloc_domain  # type: ignore[attr-defined]
        np_filter = [tracemalloc.Filter(True, "*", domain=np_domain)]
        snap_np = snap.filter_traces(np_filter)
    except (AttributeError, ImportError):
        snap_np = snap
    return snap, snap_np


def _write_topn_to_file(
    snap: "tracemalloc.Snapshot",
    out_path: Path,
    *,
    top: int = 30,
) -> None:
    stats = snap.statistics("lineno")[:top]
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write(f"# tracemalloc top {top} (lineno key)\n")
        for stat in stats:
            try:
                frame = stat.traceback[0]
                fh.write(
                    f"{stat.size / 1024.0:+.1f} KiB "
                    f"{frame.filename}:{frame.lineno} "
                    f"count={stat.count}\n"
                )
            except IndexError:
                fh.write(
                    f"{stat.size / 1024.0:+.1f} KiB "
                    f"<no-frame> count={stat.count}\n"
                )


def _write_diff_to_file(
    diff: "list[tracemalloc.StatisticDiff]",
    out_path: Path,
    *,
    top: int = 30,
    label: str = "diff",
) -> None:
    sorted_diff = sorted(
        diff, key=lambda s: s.size_diff, reverse=True,
    )[:top]
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n# {label} (top {top} by size_diff)\n")
        for stat in sorted_diff:
            try:
                frame = stat.traceback[0]
                fh.write(
                    f"{stat.size_diff / 1024.0:+.1f} KiB "
                    f"{frame.filename}:{frame.lineno} "
                    f"count_diff={stat.count_diff}\n"
                )
            except IndexError:
                fh.write(
                    f"{stat.size_diff / 1024.0:+.1f} KiB "
                    f"<no-frame> count_diff={stat.count_diff}\n"
                )


def run(
    *,
    n: int,
    cycles: int,
    out: Path,
    dim: int | None = None,
    seed: int = 42,
    deferred_events_per_cycle: int = 250,
    sleep_budget_sec: float | None = None,
    gc_mode: str = "off",
) -> Path:
    if n <= 0 or cycles <= 0:
        raise ValueError("--n and --cycles must be positive integers")
    if gc_mode not in ("off", "disable", "freeze", "both"):
        raise ValueError(
            f"gc_mode must be one of off/disable/freeze/both, got {gc_mode!r}"
        )

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    real_sig_before = _real_store_signature()

    tmp_root = Path(tempfile.mkdtemp(prefix="iai-rss-rca-"))
    prev_home = os.environ.get("HOME")
    prev_store = os.environ.get("IAI_MCP_STORE")
    prev_user_model = os.environ.get("IAI_MCP_USER_MODEL_PATH")
    prev_passphrase = os.environ.get("IAI_MCP_CRYPTO_PASSPHRASE")
    prev_embed_dim = os.environ.get("IAI_MCP_EMBED_DIM")
    prev_keyring = os.environ.get("PYTHON_KEYRING_BACKEND")

    os.environ["HOME"] = str(tmp_root)
    os.environ["IAI_MCP_STORE"] = str(tmp_root / ".iai-mcp" / "hippo")
    os.environ["IAI_MCP_USER_MODEL_PATH"] = str(
        tmp_root / ".iai-mcp" / "user_model.json"
    )
    if not prev_passphrase:
        os.environ["IAI_MCP_CRYPTO_PASSPHRASE"] = (
            "iai-mcp-rss-rca-harness-deterministic-2026"
        )
    if dim is not None:
        os.environ["IAI_MCP_EMBED_DIM"] = str(int(dim))
    os.environ["PYTHON_KEYRING_BACKEND"] = "keyring.backends.fail.Keyring"

    (tmp_root / ".iai-mcp").mkdir(parents=True, exist_ok=True)

    from iai_mcp import runtime_graph_cache
    from iai_mcp.capture import drain_deferred_captures
    from iai_mcp.lifecycle_event_log import LifecycleEventLog
    from iai_mcp.lilli.cycle.sleep_pipeline import SleepPipeline
    from iai_mcp.lilli.cycle.sleep_pipeline._memory_relief import (
        _step_memory_relief,
    )
    from iai_mcp.store import MemoryStore

    log_path = out / "rca-log.jsonl"
    log_fh = log_path.open("w", encoding="utf-8")
    log_lock = threading.Lock()

    store = None
    embedder = None
    sampler: _Sampler | None = None
    pid = os.getpid()
    findings_path = out / "RCA-FINDINGS.md"
    _remote_stub_originals: dict[str, object] = {}

    try:
        _remote_stub_originals = _install_remote_stubs()

        store_path = Path(os.environ["IAI_MCP_STORE"])
        store_path.mkdir(parents=True, exist_ok=True)
        store = MemoryStore(path=store_path)
        eff_dim = int(store.embed_dim)

        warmup_t0 = time.perf_counter()
        from iai_mcp.embed import Embedder
        embedder = Embedder()
        embedder.embed("alice daily routine warm-up prime encode")
        warmup_duration = time.perf_counter() - warmup_t0

        from tests.rss_rca.corpus import build_corpus
        from tests.rss_rca.surfaces import classify_all, render_findings_md

        corpus_t0 = time.perf_counter()
        inserted = build_corpus(
            store, n=n, seed=seed, dim=eff_dim, varied_tags=True,
            with_hv_payload=True,
        )
        corpus_duration = time.perf_counter() - corpus_t0
        with log_lock:
            log_fh.write(json.dumps({
                "kind": "corpus_built",
                "inserted": inserted,
                "duration_sec": round(corpus_duration, 3),
            }) + "\n")
            log_fh.flush()

        import gc as _gc_for_taming
        from iai_mcp.daemon import _apply_gc_taming

        def _no_gc_hook() -> None:
            return None

        if gc_mode != "off":
            _apply_gc_taming(
                True,
                disable=(
                    _gc_for_taming.disable
                    if gc_mode in ("disable", "both") else _no_gc_hook
                ),
                freeze=(
                    _gc_for_taming.freeze
                    if gc_mode in ("freeze", "both") else _no_gc_hook
                ),
            )
            with log_lock:
                log_fh.write(
                    json.dumps({"kind": "gc_taming_applied", "gc_mode": gc_mode})
                    + "\n"
                )
                log_fh.flush()

        sleep_log_dir = tmp_root / ".iai-mcp" / "logs"
        sleep_log_dir.mkdir(parents=True, exist_ok=True)
        event_log = LifecycleEventLog(log_dir=sleep_log_dir)

        tracemalloc.start(25)

        sampler = _Sampler(log_fh, log_lock, interval_sec=5.0)
        sampler.start()

        prior_state: dict[str, Any] | None = None
        all_rows_by_cycle: list[list[dict[str, Any]]] = []
        settled_footprint_rows: list[dict[str, Any]] = []

        for cycle_idx in range(cycles):
            sampler.set_cycle(cycle_idx, "pre-drain")

            snap_pre, snap_pre_np = _take_snapshot_with_numpy()

            sampler.set_cycle(cycle_idx, "drain")
            staged = _stage_deferred_batch(
                tmp_root, cycle_idx, n_events=deferred_events_per_cycle,
            )
            try:
                drain_counts = drain_deferred_captures(store)
            except Exception as exc:
                drain_counts = {"error": repr(exc)}
            snap_post_drain, snap_post_drain_np = _take_snapshot_with_numpy()
            state_post_drain = _capture_per_cycle_state(
                store, pid, cycle_idx,
            )
            state_post_drain["phase"] = "post-drain"
            state_post_drain["drain_counts"] = drain_counts
            state_post_drain["staged_file"] = str(staged)

            sampler.set_cycle(cycle_idx, "sleep")
            pipeline = SleepPipeline(
                store=store,
                lifecycle_state_path=tmp_root / ".iai-mcp" / "lifecycle_state.json",
                event_log=event_log,
            )
            sleep_t0 = time.perf_counter()
            if sleep_budget_sec is not None:
                sleep_deadline = sleep_t0 + float(sleep_budget_sec)

                def _sleep_interrupt(_deadline: float = sleep_deadline) -> bool:
                    return time.perf_counter() >= _deadline

                result = pipeline.force_run(interrupt_check=_sleep_interrupt)
            else:
                result = pipeline.run()
            sleep_duration = time.perf_counter() - sleep_t0
            snap_post_sleep, snap_post_sleep_np = _take_snapshot_with_numpy()
            state_post_sleep = _capture_per_cycle_state(
                store, pid, cycle_idx,
            )
            state_post_sleep["phase"] = "post-sleep"
            try:
                completed = [
                    getattr(s, "name", str(s))
                    for s in result.get("completed_steps", [])
                ]
            except Exception:
                completed = []
            state_post_sleep["completed_steps"] = completed
            state_post_sleep["sleep_duration_sec"] = round(sleep_duration, 3)

            if sleep_budget_sec is not None:
                forced_result = runtime_graph_cache._rebuild_and_save_rgc(
                    store, force=True,
                )
                recall_index_rebuilt = bool(forced_result.get("rebuilt"))
            else:
                recall_index_rebuilt = "RECALL_INDEX_REBUILD" in completed

            settle = _step_memory_relief(f"post-cycle-{cycle_idx}")
            settled_rss = (
                int(psutil.Process(pid).memory_info().rss)
                or int(round(settle.get("rss_after_mb", 0.0) * 1e6))
            )
            sampler.emit_marker(cycle_idx, "post-cycle-settled", settled_rss)
            from tests.rss_rca.phys_footprint_harness import _phys_footprint_bytes
            settled_phys = _phys_footprint_bytes(pid)
            settled_footprint_rows.append({
                "cycle": int(cycle_idx),
                "settled_rss": settled_rss,
                "settled_phys": settled_phys,
                "completed_steps": list(completed),
                "recall_index_rebuilt": recall_index_rebuilt,
            })

            diff_py_drain = snap_post_drain.compare_to(snap_pre, "lineno")
            diff_np_drain = snap_post_drain_np.compare_to(
                snap_pre_np, "lineno",
            )
            diff_py_sleep = snap_post_sleep.compare_to(
                snap_post_drain, "lineno",
            )
            diff_np_sleep = snap_post_sleep_np.compare_to(
                snap_post_drain_np, "lineno",
            )
            diff_py_total = snap_post_sleep.compare_to(snap_pre, "lineno")
            diff_np_total = snap_post_sleep_np.compare_to(
                snap_pre_np, "lineno",
            )

            top_path = out / f"tracemalloc-top-cycle-{cycle_idx}.txt"
            diff_path = out / f"tracemalloc-diff-cycle-{cycle_idx}.txt"
            _write_topn_to_file(snap_post_sleep, top_path, top=30)
            diff_path.write_text(
                "# tracemalloc diffs for this cycle\n", encoding="utf-8",
            )
            _write_diff_to_file(
                diff_py_drain, diff_path, top=30, label="post-drain vs pre",
            )
            _write_diff_to_file(
                diff_py_sleep, diff_path, top=30,
                label="post-sleep vs post-drain",
            )
            _write_diff_to_file(
                diff_py_total, diff_path, top=30, label="post-sleep vs pre",
            )

            vmmap_path = out / f"vmmap-cycle-{cycle_idx}.txt"
            vmmap_text = _dump_vmmap(pid, vmmap_path)

            rows = classify_all(
                diff_py_total,
                diff_np_total,
                vmmap_text,
                state_post_sleep,
                prior_state,
                cycle_idx=cycle_idx,
            )
            all_rows_by_cycle.append(rows)

            with log_lock:
                log_fh.write(json.dumps({
                    "kind": "cycle",
                    "cycle": cycle_idx,
                    "state_post_drain": state_post_drain,
                    "state_post_sleep": state_post_sleep,
                    "surface_rows": [
                        {
                            "id": r["id"],
                            "name": r["name"],
                            "classification": r["classification"],
                            "kb_per_cycle": r["kb_per_cycle"],
                            "evidence": r["evidence"],
                        }
                        for r in rows
                    ],
                }, default=str) + "\n")
                log_fh.flush()

            prior_state = state_post_sleep

            gc.collect()

        if all_rows_by_cycle:
            final_rows = all_rows_by_cycle[-1]
        else:
            final_rows = []

        run_metadata = {
            "iso_ts": datetime.now(timezone.utc).isoformat(),
            "n_records": int(n),
            "dim": int(eff_dim),
            "cycles": int(cycles),
            "pid": int(pid),
            "warmup_duration_sec": float(warmup_duration),
        }
        md_body = render_findings_md(final_rows, run_metadata)
        findings_path.write_text(md_body, encoding="utf-8")

        footprint_sidecar_path = out / "settled-footprint.json"
        footprint_sidecar_path.write_text(
            json.dumps(settled_footprint_rows, indent=2), encoding="utf-8",
        )

        return findings_path

    finally:
        if sampler is not None:
            try:
                sampler.stop()
            except Exception:
                pass

        if tracemalloc.is_tracing():
            try:
                tracemalloc.stop()
            except Exception:
                pass

        try:
            log_fh.close()
        except Exception:
            pass

        if store is not None:
            try:
                store.close()
            except Exception:
                pass

        embedder = None
        gc.collect()

        _restore_remote_stubs(_remote_stub_originals)

        def _restore_env(name: str, prev: str | None) -> None:
            if prev is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = prev

        _restore_env("HOME", prev_home)
        _restore_env("IAI_MCP_STORE", prev_store)
        _restore_env("IAI_MCP_USER_MODEL_PATH", prev_user_model)
        _restore_env("IAI_MCP_CRYPTO_PASSPHRASE", prev_passphrase)
        _restore_env("IAI_MCP_EMBED_DIM", prev_embed_dim)
        _restore_env("PYTHON_KEYRING_BACKEND", prev_keyring)

        shutil.rmtree(tmp_root, ignore_errors=True)

        real_sig_after = _real_store_signature()
        if real_sig_before != real_sig_after:
            before = (
                real_sig_before if isinstance(real_sig_before, dict) else {}
            )
            after = (
                real_sig_after if isinstance(real_sig_after, dict) else {}
            )
            added = sorted(set(after) - set(before))
            removed = sorted(set(before) - set(after))
            modified = sorted(
                k for k in set(before) & set(after) if before[k] != after[k]
            )
            raise RuntimeError(
                "HERMETICITY VIOLATION: ~/.iai-mcp changed during the bench. "
                f"added={added!r} removed={removed!r} modified={modified!r}. "
                "The bench must never touch the real user store."
            )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rss_rca_harness",
        description=(
            "Hermetic multi-cycle RSS attribution harness. Drives N "
            "synthetic records through repeated in-process WAKE→drain→SLEEP "
            "cycles, attributes per-cycle growth to the 9 candidate "
            "surfaces, and writes RCA-FINDINGS.md."
        ),
    )
    parser.add_argument(
        "--n", type=int, required=True,
        help="record count to seed",
    )
    parser.add_argument(
        "--cycles", type=int, default=3,
        help="sleep cycles to drive (default 3)",
    )
    parser.add_argument(
        "--out", type=Path, required=True,
        help=(
            "output directory (RCA-FINDINGS.md + rca-log.jsonl + "
            "vmmap-cycle-N.txt + tracemalloc-{top,diff}-cycle-N.txt)"
        ),
    )
    parser.add_argument(
        "--dim", type=int, default=None,
        help="embedding dimension (default: store.embed_dim)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed (default 42)",
    )
    parser.add_argument(
        "--deferred-events-per-cycle", type=int, default=250,
        help="number of deferred-capture events staged before each cycle",
    )
    parser.add_argument(
        "--gc-mode", choices=("off", "disable", "freeze", "both"), default="off",
        help=(
            "apply the daemon's boot-time GC-taming helper right after the "
            "corpus is built, before the cycle loop: off (default), "
            "disable-only, freeze-only, or both (the production shape)"
        ),
    )
    parser.add_argument(
        "--sleep-budget-sec", type=float, default=None,
        help=(
            "bound each cycle's sleep pass with a deadline instead of the "
            "unbounded pipeline.run() (see run()'s own docstring)"
        ),
    )
    args = parser.parse_args(argv)

    if args.n <= 0 or args.cycles <= 0:
        parser.error("--n and --cycles must be positive integers")

    out = args.out.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    if out == repo_root:
        parser.error(
            f"--out must be a subdirectory of the repo root ({repo_root}), "
            "not the repo root itself"
        )
    tmp_prefixes = ("/tmp/", "/private/tmp/", "/var/folders/")
    is_tmp = any(str(out).startswith(p) for p in tmp_prefixes)
    if repo_root not in out.parents and not is_tmp:
        parser.error(
            f"--out must be under the repo root ({repo_root}) "
            "or a tmp directory (/tmp/, /private/tmp/, /var/folders/)"
        )
    out.mkdir(parents=True, exist_ok=True)

    findings = run(
        n=args.n,
        cycles=args.cycles,
        out=out,
        dim=args.dim,
        seed=args.seed,
        deferred_events_per_cycle=args.deferred_events_per_cycle,
        sleep_budget_sec=args.sleep_budget_sec,
        gc_mode=args.gc_mode,
    )
    print(f"RCA-FINDINGS.md written to {findings}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())

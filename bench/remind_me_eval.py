from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_SRC_PATH = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)
_REPO_PATH = str(Path(__file__).resolve().parent.parent)
if _REPO_PATH not in sys.path:
    sys.path.insert(0, _REPO_PATH)

from bench.recall_accuracy_real import (  # noqa: E402
    _copy_real_store,
    _open_copy_store_shared,
)

_DEFAULT_FIXTURE_PATH = Path(
    "~/.iai-mcp/eval-fixtures/labelled_remind_me_cues.json"
).expanduser()

_MAX_HITS = 3
_MAX_CHARS = 400
_SESSION_ID_HARNESS = "harness-remind-me"
_SUN_PATH_MAX_BYTES = 104
_SOCKET_READ_LIMIT_BYTES = 16 * 1024 * 1024

_STALENESS_RE = re.compile(
    r"⚠|superseded|supersedes prior version dated|valid.to\s*[:=]",
    re.IGNORECASE,
)

_RU_TRIGGER_RE = re.compile(
    r"\b(вспомни(?:ть)?|напомни(?:ть)?)\b[,:]?\s*", re.IGNORECASE,
)


def fixture_path() -> Path:
    env_val = os.environ.get("IAI_MCP_REMIND_ME_FIXTURE_PATH")
    if env_val:
        return Path(env_val).expanduser()
    return _DEFAULT_FIXTURE_PATH


def sample_path() -> Path:
    return Path(__file__).resolve().parent / "fixtures" / "remind_me_sample.json"


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def score_case(
    hits: "list[dict]",
    case: dict,
    *,
    max_hits: int = _MAX_HITS,
    max_chars: int = _MAX_CHARS,
) -> dict:
    answer_norm = _norm(case.get("current_truth_answer", ""))
    content_present = False
    staleness_present = False
    rendered_lines: "list[str]" = []
    for h in (hits or [])[:max_hits]:
        surface = (h.get("literal_surface") or h.get("text") or "")[:max_chars]
        if not surface:
            continue
        rendered_lines.append(f"- {surface}")
        if answer_norm and answer_norm in _norm(surface):
            content_present = True
        if h.get("valid_to"):
            staleness_present = True
        if _STALENESS_RE.search(surface):
            staleness_present = True
    passed = content_present and staleness_present
    return {
        "case_id": case.get("id"),
        "content_present": content_present,
        "staleness_present": staleness_present,
        "passed": passed,
        "rendered_block": "\n".join(rendered_lines),
    }


def render_socket_block_raw(hits: "list[dict]") -> str:
    lines = []
    for h in (hits or [])[:3]:
        text = (h.get("literal_surface") or h.get("text") or "")[:400]
        if text:
            lines.append(f"- {text}")
    if not lines:
        return ""
    return "<iai-mcp-recall>\n" + "\n".join(lines) + "\n</iai-mcp-recall>"


def run_offline_pack_pass(store: Any, case: dict) -> dict:
    from iai_mcp import core, foresight
    from iai_mcp.embed import embed_query, embedder_for_store

    embedder = embedder_for_store(store)
    cue_vec = list(embed_query(embedder, case["trigger_text"][:512]))

    session_id = case.get("session_id") or _SESSION_ID_HARNESS
    report = foresight.refresh_pack(
        store, cue_text=case["trigger_text"], cue_embedding=cue_vec, session_id=session_id,
    )
    pack_file = foresight.pack_path(store, session_id)
    pack_text_raw = pack_file.read_text(encoding="utf-8") if pack_file.exists() else ""
    rendered_pack_block = (
        "<iai-mcp-foresight>\n" + pack_text_raw[:6144] + "\n</iai-mcp-foresight>"
        if pack_text_raw
        else ""
    )

    response = core.dispatch(
        store,
        "memory_recall",
        {
            "cue": case["trigger_text"],
            "session_id": f"{session_id}-scoring",
            "budget_tokens": 2000,
        },
    )
    hits = response.get("hits", [])
    score = score_case(hits, case)

    return {
        "path": "offline_pack",
        "refresh_pack_report": {
            k: report.get(k)
            for k in ("packed", "superseded", "exact_authority", "written", "packed_ids")
        },
        "rendered_pack_block": rendered_pack_block,
        "hits_used_for_scoring": [h.get("record_id") for h in hits[:_MAX_HITS]],
        "score": score,
    }


def _spawn_daemon_for_copy(copy_root: Path) -> "tuple[subprocess.Popen, Path, Path]":
    scratch_home = copy_root.parent / "scratch-home"
    scratch_home.mkdir(parents=True, exist_ok=True)
    (scratch_home / ".iai-mcp").mkdir(parents=True, exist_ok=True)
    socket_dir = Path(tempfile.mkdtemp(prefix="iai-remind-me-sock-"))
    socket_path = socket_dir / ".daemon.sock"
    assert len(str(socket_path).encode("utf-8")) < _SUN_PATH_MAX_BYTES, (
        f"socket path too long for sun_path ({socket_path})"
    )

    env = os.environ.copy()
    env["HOME"] = str(scratch_home)
    env["IAI_MCP_STORE"] = str(copy_root)
    env["IAI_DAEMON_SOCKET_PATH"] = str(socket_path)
    env["LILLI_STORAGE_DRIVER"] = "lilli"
    env["IAI_MCP_RECONSOLIDATION_TIER1"] = "0"
    proc = subprocess.Popen(
        [sys.executable, "-m", "iai_mcp.daemon"], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return proc, socket_path, socket_dir


def _await_socket(socket_path: Path, timeout: float = 30.0) -> float:
    t0 = time.monotonic()
    deadline = t0 + timeout
    while time.monotonic() < deadline:
        if socket_path.exists():
            return time.monotonic() - t0
        time.sleep(0.05)
    raise TimeoutError(f"socket did not appear at {socket_path} within {timeout}s")


def _recall_over_socket(socket_path: Path, cue: str, *, hit_limit: int = 3, timeout: float = 30.0) -> dict:
    async def _runner() -> dict:
        reader, writer = await asyncio.wait_for(
            asyncio.open_unix_connection(str(socket_path), limit=_SOCKET_READ_LIMIT_BYTES),
            timeout=timeout,
        )
        try:
            req = {
                "jsonrpc": "2.0", "id": 1, "method": "memory_recall",
                "params": {"cue": cue, "limit": hit_limit, "session_id": _SESSION_ID_HARNESS},
            }
            writer.write((json.dumps(req) + "\n").encode("utf-8"))
            await writer.drain()
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not line:
                raise ConnectionError("daemon closed the connection with no response")
            return json.loads(line.decode("utf-8"))
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except OSError:
                pass

    return asyncio.run(_runner())


def _teardown_daemon(proc: subprocess.Popen, socket_dir: Path) -> None:
    if proc.poll() is None:
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15.0)
    shutil.rmtree(socket_dir, ignore_errors=True)


def run_live_socket_pass(copy_root: Path, case: dict) -> dict:
    proc, socket_path, socket_dir = _spawn_daemon_for_copy(copy_root)
    try:
        socket_up_sec = _await_socket(socket_path)
        t0 = time.perf_counter()
        resp = _recall_over_socket(socket_path, case["trigger_text"], hit_limit=_MAX_HITS)
        recall_ms = (time.perf_counter() - t0) * 1000.0
        hits = (resp.get("result") or {}).get("hits") or []
        rendered_block = render_socket_block_raw(hits)
        score = score_case(hits, case)
        return {
            "path": "live_socket",
            "socket_up_sec": socket_up_sec,
            "recall_ms": recall_ms,
            "rendered_recall_block": rendered_block,
            "hits_used_for_scoring": [h.get("record_id") for h in hits[:_MAX_HITS]],
            "score": score,
        }
    finally:
        _teardown_daemon(proc, socket_dir)


def measure_per_turn_overhead(copy_root: Path, cue: str, *, warm_n: int = 5) -> dict:
    proc, socket_path, socket_dir = _spawn_daemon_for_copy(copy_root)
    try:
        socket_up_sec = _await_socket(socket_path)
        _recall_over_socket(socket_path, cue, hit_limit=3)
        warm_ms: "list[float]" = []
        for _ in range(warm_n):
            t0 = time.perf_counter()
            _recall_over_socket(socket_path, cue, hit_limit=3)
            warm_ms.append((time.perf_counter() - t0) * 1000.0)
        return {
            "socket_up_sec": socket_up_sec,
            "warm_round_trip_ms": warm_ms,
            "warm_round_trip_mean_ms": (sum(warm_ms) / len(warm_ms)) if warm_ms else None,
        }
    finally:
        _teardown_daemon(proc, socket_dir)


def strip_trigger_phrase(text: str) -> str:
    return _RU_TRIGGER_RE.sub("", text).strip()


def attribute_breakout(
    relevant: "set[str]",
    lexical_ids: "set[str]",
    embedding_ids: "set[str]",
    *,
    case_id: "str | None" = None,
    stripped_cue: str = "",
) -> dict:
    lexical_hit = bool(relevant & lexical_ids)
    embedding_hit = bool(relevant & embedding_ids)
    if lexical_hit and embedding_hit:
        channel = "both"
    elif lexical_hit:
        channel = "lexical"
    elif embedding_hit:
        channel = "embedding"
    else:
        channel = "neither"
    return {
        "case_id": case_id,
        "stripped_cue": stripped_cue,
        "lexical_hit": lexical_hit,
        "embedding_hit": embedding_hit,
        "channel": channel,
    }


def breakout_case(store: Any, case: dict, *, k: int = 8) -> dict:
    from iai_mcp.embed import embed_query, embedder_for_store

    stripped_cue = strip_trigger_phrase(case["trigger_text"])
    relevant = {str(r) for r in (case.get("current_truth_record_ids") or [])}

    lexical_ids: "set[str]" = set()
    try:
        lex_hits = store.lexical_query_warm(stripped_cue, k=k)
        lexical_ids = {str(rid) for rid, _score in lex_hits}
    except Exception:  # noqa: BLE001
        lexical_ids = set()

    embedder = embedder_for_store(store)
    cue_vec = list(embed_query(embedder, stripped_cue[:512]))
    try:
        ann_hits = store.exact_top_k(cue_vec, k=k, build_if_cold=True)
        embedding_ids = {str(rid) for rid, _cos in ann_hits}
    except Exception:  # noqa: BLE001
        embedding_ids = set()

    return attribute_breakout(
        relevant, lexical_ids, embedding_ids,
        case_id=case.get("id"), stripped_cue=stripped_cue,
    )


def draft_fixture() -> dict:
    return json.loads(sample_path().read_text(encoding="utf-8"))


def _validate_fixture_dict(raw: dict) -> "list[dict]":
    if "cases" not in raw or not isinstance(raw["cases"], list):
        raise ValueError("fixture missing 'cases' array")
    cases = raw["cases"]
    for entry in cases:
        for required_key in ("id", "class", "trigger_text", "current_truth_answer"):
            if required_key not in entry:
                raise ValueError(f"fixture case missing required key {required_key!r}: {entry}")
    return cases


def load_or_draft_fixture(*, regenerate: bool = False) -> dict:
    fpath = fixture_path()
    if regenerate or not fpath.exists():
        fixture = draft_fixture()
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(json.dumps(fixture, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[remind_me_eval] wrote fixture ({len(fixture['cases'])} cases) to {fpath}", flush=True)
    else:
        fixture = json.loads(fpath.read_text(encoding="utf-8"))
    _validate_fixture_dict(fixture)
    return fixture


def run_before_measurement(*, regenerate: bool = False) -> dict:
    fixture = load_or_draft_fixture(regenerate=regenerate)
    case = fixture["cases"][0]

    with tempfile.TemporaryDirectory(prefix="iai-mcp-remind-me-") as td:
        copy_root = _copy_real_store(Path(td) / "copy")
        store = _open_copy_store_shared(copy_root)
        try:
            offline_result = run_offline_pack_pass(store, case)
        finally:
            store.close()

        live_result = run_live_socket_pass(copy_root, case)
        overhead = measure_per_turn_overhead(copy_root, case["trigger_text"])

    return {
        "case": case,
        "offline_pack": offline_result,
        "live_socket": live_result,
        "per_turn_overhead": overhead,
    }


def run_breakout(*, regenerate: bool = False) -> dict:
    fixture = load_or_draft_fixture(regenerate=regenerate)
    case = fixture["cases"][0]

    with tempfile.TemporaryDirectory(prefix="iai-mcp-remind-me-breakout-") as td:
        copy_root = _copy_real_store(Path(td) / "copy")
        store = _open_copy_store_shared(copy_root)
        try:
            try:
                store.lexical_search("_remind_me_eval_warmup_", k=1)
            except Exception as exc:  # noqa: BLE001
                print(f"[remind_me_eval] lexical warm-up skipped: {exc}", flush=True)
            breakout = breakout_case(store, case)
        finally:
            store.close()

    return {"case_id": case["id"], "breakout": breakout}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dual-path (offline pack + live socket) evaluation of remind-me recall reliability.",
    )
    parser.add_argument("--regenerate", action="store_true", help="rewrite the local draft fixture")
    parser.add_argument("--before", action="store_true", help="measure recall on both paths (the default)")
    parser.add_argument("--breakout", action="store_true", help="split the result by lexical and embedding matches")
    args = parser.parse_args()

    if args.before or not args.breakout:
        result = run_before_measurement(regenerate=args.regenerate)
        print(json.dumps(result, indent=2, default=str, ensure_ascii=False))
    if args.breakout:
        result = run_breakout(regenerate=args.regenerate)
        print(json.dumps(result, indent=2, default=str, ensure_ascii=False))

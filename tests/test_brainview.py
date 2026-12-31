from __future__ import annotations

import json
import os
import threading
import urllib.request
from pathlib import Path
from uuid import UUID

import pytest

from iai_mcp import working_tier
from iai_mcp.brainview import BrainView, make_server
from iai_mcp.capture import MAX_CAPTURE_LEN, capture_turn, write_deferred_event
from iai_mcp.core import dispatch
from iai_mcp.session import render_live_state_segment
from iai_mcp.store import MemoryStore, flush_edge_buffer, flush_record_buffer


def _select_driver(driver: str, monkeypatch) -> None:
    if driver == "lilli":
        try:
            import iai_mcp_native  # noqa: F401, PLC0415
        except ImportError:
            pytest.skip("iai_mcp_native not built")
        monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    else:
        monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)


@pytest.fixture
def served(tmp_path):
    store = MemoryStore(path=tmp_path)
    server = make_server(store, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield store, port
    server.shutdown()


def _get(port: int, path: str):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
        return r.status, r.read()


def _post(port: int, path: str, payload: dict, timeout: float = 30) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _seed(store: MemoryStore, text: str, session: str = "s") -> str:
    result = capture_turn(
        store, cue="", text=text, tier="episodic", session_id=session, role="user",
    )
    assert result["status"] == "inserted", result
    flush_record_buffer(store)
    return result["record_id"]


def _open_on(driver: str, tmp_path, monkeypatch) -> MemoryStore:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", driver)
    store = MemoryStore(path=tmp_path)
    assert store.db.storage_driver == driver
    return store


def _recalled(store: MemoryStore, cue: str) -> set:
    response = dispatch(
        store, "memory_recall",
        {"cue": cue, "session_id": "s1", "budget_tokens": 4000},
    )
    return {hit["record_id"] for hit in response["hits"]}


def _searched(store: MemoryStore, query: str) -> set:
    response = dispatch(store, "memory_search", {"query": query, "k": 24})
    return {hit["record_id"] for hit in response["hits"]}


def _row_state(store: MemoryStore, rid: str) -> tuple:
    with store.db._conn_lock:
        row = store.db._conn.execute(
            "SELECT tombstoned_at, live FROM records WHERE id = ?", [rid],
        ).fetchone()
    return None if row is None else (row["tombstoned_at"], row["live"])


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_page_and_overview(driver, tmp_path, monkeypatch):
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    _seed(store, "The brain watches itself think.")
    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, body = _get(port, "/")
        assert status == 200 and b"the brain will study it" in body
        status, body = _get(port, "/api/overview")
        overview = json.loads(body)
        assert status == 200
        assert overview["counts"]["episodic"] == 1
        assert "lifecycle" in overview
    finally:
        server.shutdown()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_overview_reports_knowledge_coverage(driver, tmp_path, monkeypatch):
    from uuid import UUID

    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    covered = _seed(store, "The hippocampus binds episodes together during sleep.")
    _seed(store, "A stray uncondensed moment about coral reefs.")

    summary = capture_turn(
        store, cue="", text="Knowledge: sleep binds episodes into durable schemas.",
        tier="semantic", session_id="system", role="assistant",
    )
    assert summary["status"] == "inserted", summary
    flush_record_buffer(store)
    store.boost_edges(
        [(UUID(summary["record_id"]), UUID(covered))],
        edge_type="consolidated_from",
        delta=1.0,
    )

    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        _status, body = _get(port, "/api/overview")
        counts = json.loads(body)["counts"]
        assert counts["episodic"] == 2 and counts["semantic"] == 1, counts
        assert abs(counts["coverage"] - 0.5) < 1e-6, (
            f"one of two episodic records is consolidated: {counts}"
        )
    finally:
        server.shutdown()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_graph_serves_verbatim_decrypted_surfaces(driver, tmp_path, monkeypatch):
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    text = "Ultrastability requires an essential-variable monitor."
    _seed(store, text)
    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        _status, body = _get(port, "/api/graph")
        graph = json.loads(body)
        assert graph["nodes"], "seeded record must appear in the graph"
        node = graph["nodes"][0]
        assert node["surface"] == text, "surface must be verbatim, decrypted"
        assert node["tier"] == "episodic"
        assert "pinned" in node and "centrality" in node
    finally:
        server.shutdown()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_capture_goes_through_dedup_gated_spine(driver, tmp_path, monkeypatch):
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        first = _post(port, "/api/capture", {"text": "Variety absorbs variety."})
        assert first["status"] == "inserted", first
        again = _post(port, "/api/capture", {"text": "Variety absorbs variety."})
        assert again["status"] == "reinforced", (
            f"[{driver}] identical note must reinforce, not duplicate: {again}"
        )
        assert again["record_id"] == first["record_id"]
        with store.db._conn_lock:
            row = store.db._conn.execute("SELECT COUNT(*) FROM records").fetchone()
        assert int(row[0]) == 1, f"[{driver}] duplicate row stored"
    finally:
        server.shutdown()


@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_forget_hides_at_once_and_never_deletes(
    driver, linked, tmp_path, monkeypatch,
):
    store = _open_on(driver, tmp_path, monkeypatch)
    text = "An obsolete fact about where alice stores the spare boathouse key."
    other_text = "Alice orders the rye loaf from the bakery every Friday morning."
    rid = _seed(store, text)
    other = _seed(store, other_text)
    if linked:
        store.boost_edges([(UUID(rid), UUID(other))], delta=1.0)
        flush_edge_buffer(store)
    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert rid in _recalled(store, text)
        assert rid in _searched(store, text)

        result = _post(port, "/api/forget", {"id": rid})

        assert rid not in _recalled(store, text), f"[{driver}] still recalled"
        assert result["status"] == "hidden", result
        assert rid not in _searched(store, text), f"[{driver}] still searchable"
        assert rid not in _recalled(store, other_text)
        assert other in _recalled(store, other_text)
        assert other in _searched(store, other_text)

        rec = store.get(UUID(rid))
        assert rec is not None, f"[{driver}] hiding must NEVER delete the record"
        assert rec.literal_surface == text
        assert float(rec.centrality or 0.0) == 0.0
        assert rec.never_decay is False
        stamp, live = _row_state(store, rid)
        assert (str(stamp)[10], live) == ("T", 0)
        assert any(
            p.get("cue") == "user-forget-hint" for p in (rec.provenance or [])
        ), "the click must be traceable in provenance"
    finally:
        server.shutdown()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_forget_hint_refuses_pinned(driver, tmp_path, monkeypatch):
    store = _open_on(driver, tmp_path, monkeypatch)
    rid = _seed(store, "A pinned foundational fact.")
    from iai_mcp.store import RECORDS_TABLE

    store.db.open_table(RECORDS_TABLE).update(
        where=f"id = '{rid}'", values={"pinned": True},
    )
    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = _post(port, "/api/forget", {"id": rid})
        assert result["status"] == "refused", result
        rec = store.get(UUID(rid))
        assert rec is not None and rec.pinned
        assert _row_state(store, rid) == (None, 1)
    finally:
        server.shutdown()


def test_no_delete_surface_exists(served):
    import urllib.error

    _store, port = served
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/delete",
        data=b"{}",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            payload = json.loads(r.read())
        assert payload["status"] == "error", "no delete endpoint may exist"
    except urllib.error.HTTPError as exc:
        assert exc.code == 404, "no delete endpoint may exist"
    source = open("src/iai_mcp/brainview.py", encoding="utf-8").read()
    assert "DELETE FROM" not in source, "brainview must never issue a SQL DELETE"

@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_teach_endpoint_studies_uploaded_file(driver, tmp_path, monkeypatch):
    import base64

    _select_driver(driver, monkeypatch)
    monkeypatch.setenv("IAI_MCP_PATSEP_LINK_THRESHOLD", "0.45")
    store = MemoryStore(path=tmp_path)
    _seed(store, "The hippocampus consolidates memories during sleep.")
    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        content = base64.b64encode(
            b"Sleep consolidation strengthens hippocampal memory traces overnight. "
            b"The hippocampus replays recent experiences while the cortex extracts "
            b"patterns. Deep sleep stages are when the brain prunes weak synaptic "
            b"connections. Memory retrieval works best after consolidation completes."
        ).decode("ascii")
        report = _post(
            port, "/api/teach",
            {"filename": "notes.md", "content_b64": content},
        )
        assert report["status"] == "studied", report
        assert report["inserted"] >= 1
        assert report["edges_formed"] >= 1, (
            f"[{driver}] an uploaded file must weave into existing memory: {report}"
        )
        bad = _post(port, "/api/teach", {"filename": "x.exe", "content_b64": content})
        assert bad["status"] == "error"
    finally:
        server.shutdown()


def test_page_teaches_by_file_not_by_text(served):
    _store, port = served
    _status, body = _get(port, "/")
    assert b"the brain will study it" in body
    assert b'type="file"' in body
    assert b"captext" not in body, "free-text capture input must not exist"

@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_search_finds_memory_semantically(driver, tmp_path, monkeypatch):
    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    rid = _seed(store, "Ashby's law of requisite variety governs control.")
    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        res = _post(port, "/api/search", {"q": "variety and control"})
        assert res["hits"], f"[{driver}] semantic search found nothing"
        top = res["hits"][0]
        assert top["id"] == rid
        assert top["cos"] > 0.4
        assert "surface" in top and "tier" in top
        assert _post(port, "/api/search", {"q": ""}) == {"hits": []}
    finally:
        server.shutdown()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_rescue_brings_a_hidden_record_back(driver, tmp_path, monkeypatch):
    store = _open_on(driver, tmp_path, monkeypatch)
    text = "A memory the user first hid, then changed their mind about."
    rid = _seed(store, text)
    server = make_server(store, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert rid in _recalled(store, text)
        _post(port, "/api/forget", {"id": rid})
        _status, body = _get(port, "/api/graph")
        ghosts = [n for n in json.loads(body)["nodes"] if n.get("ghost")]
        assert ghosts and ghosts[0]["id"] == rid, (
            f"[{driver}] a hidden memory must be visible as a ghost"
        )
        store.db._rebuild_index_from_sqlite()
        assert rid not in _recalled(store, text)

        assert _post(port, "/api/rescue", {"id": rid})["status"] == "rescued"
        rec = store.get(UUID(rid))
        assert rec is not None
        assert rec.last_reviewed is not None, "rescue must stamp a fresh review"
        assert float(rec.centrality) == 1.0
        stamp, live = _row_state(store, rid)
        assert stamp is None, f"[{driver}] rescue must un-hide"
        assert live == 1
        assert any(
            p.get("cue") == "user-rescue" for p in (rec.provenance or [])
        ), "rescue must be traceable in provenance"
        assert rid in _recalled(store, text), f"[{driver}] not recalled again"
    finally:
        server.shutdown()


def test_daemon_action_is_bypass_safe(served):
    _store, port = served
    res = _post(port, "/api/daemon", {"action": "sleep"})
    assert res["status"] == "daemon_down", res
    res = _post(port, "/api/daemon", {"action": "nonsense"})
    assert res["status"] == "error"


class _FakeProc:
    def __init__(self, returncode: int = 0, stderr: str = "", stdout: str = ""):
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout


def _lifecycle_view(tmp_path):
    from iai_mcp.brainview import BrainView

    store = MemoryStore(path=tmp_path)
    return BrainView(store)


def test_daemon_lifecycle_start_uses_service_manager(tmp_path, monkeypatch):
    import subprocess

    view = _lifecycle_view(tmp_path)
    seen: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        return _FakeProc(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    for action in ("start", "restart"):
        res = view.daemon_action(action)
        assert res == {"status": "ok", "action": action}, res
    assert len(seen) == 2
    import platform

    if platform.system() == "Darwin":
        assert all(cmd[0] == "launchctl" and "kickstart" in cmd for cmd in seen)
    elif platform.system() == "Linux":
        assert all(cmd[:2] == ["systemctl", "--user"] for cmd in seen)


def test_daemon_lifecycle_stop_tolerates_already_stopped(tmp_path, monkeypatch):
    import subprocess

    view = _lifecycle_view(tmp_path)
    monkeypatch.setattr(
        subprocess, "run",
        lambda cmd, **kw: _FakeProc(3, stderr="Could not signal: No such process"),
    )
    res = view.daemon_action("stop")
    assert res["status"] == "ok" and res.get("note") == "already stopped", res


def test_daemon_lifecycle_reports_manager_failure(tmp_path, monkeypatch):
    import subprocess

    view = _lifecycle_view(tmp_path)
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **kw: _FakeProc(1, stderr="permission denied"),
    )
    res = view.daemon_action("restart")
    assert res["status"] == "error" and "permission denied" in res["reason"], res


def test_daemon_lifecycle_missing_manager_binary_is_soft_error(tmp_path, monkeypatch):
    import subprocess

    view = _lifecycle_view(tmp_path)

    def raise_missing(cmd, **kw):
        raise FileNotFoundError("launchctl not found")

    monkeypatch.setattr(subprocess, "run", raise_missing)
    res = view.daemon_action("start")
    assert res["status"] == "error" and "not found" in res["reason"], res


def test_dashboard_page_ships_daemon_power_controls(served):
    _store, port = served
    status, body = _get(port, "/")
    assert status == 200
    page = body.decode("utf-8")
    assert "btn-power" in page and "btn-stop" in page
    assert "wake the subconscious" in page


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_shared_stores_coexist_in_process(driver, tmp_path, monkeypatch):
    from iai_mcp.hippo import AccessMode

    _select_driver(driver, monkeypatch)
    first = MemoryStore(
        path=tmp_path, access_mode=AccessMode.SHARED, persist_index=False,
    )
    _seed(first, "Two shared holders read the same hippocampus.")
    second = MemoryStore(
        path=tmp_path, access_mode=AccessMode.SHARED, persist_index=False,
    )
    server = make_server(second, port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, body = _get(port, "/api/overview")
        overview = json.loads(body)
        assert status == 200
        assert overview["counts"]["episodic"] == 1
    finally:
        server.shutdown()
        second.close()
        first.close()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_only_persisting_handle_writes_hnsw(driver, tmp_path, monkeypatch):
    from iai_mcp.hippo import AccessMode

    _select_driver(driver, monkeypatch)
    shared_root = tmp_path / "shared"
    store = MemoryStore(
        path=shared_root, access_mode=AccessMode.SHARED, persist_index=False,
    )
    _seed(store, "A non-persisting handle must never write the index.")
    hnsw_path = store.db._hnsw_path
    store.db._save_index_atomic()
    assert not hnsw_path.exists(), "gated handle wrote the hnsw file"
    store.close()
    assert not hnsw_path.exists(), "close() bypassed the persist gate"

    excl_root = tmp_path / "exclusive"
    persisting = MemoryStore(path=excl_root)
    _seed(persisting, "The persisting handle owns the on-disk index.")
    hnsw_path_excl = persisting.db._hnsw_path
    persisting.db._save_index_atomic()
    assert hnsw_path_excl.exists(), "persisting handle must write the hnsw file"
    persisting.close()
    mtime_after_owner = hnsw_path_excl.stat().st_mtime_ns

    reader_root = tmp_path / "reader"
    reader = MemoryStore(
        path=reader_root, access_mode=AccessMode.SHARED, persist_index=False,
    )
    _seed(reader, "A non-persisting reader on its own path must stay gated too.")
    reader_hnsw_path = reader.db._hnsw_path
    reader.db._save_index_atomic()
    assert not reader_hnsw_path.exists(), "gated handle wrote the hnsw file"
    reader.close()
    assert hnsw_path_excl.stat().st_mtime_ns == mtime_after_owner, (
        "an unrelated non-persisting handle rewrote the owner's hnsw file"
    )


_CHILD_SHARED_HOLDER = """
import sys
from pathlib import Path

from iai_mcp.hippo import AccessMode, HippoDB

db = HippoDB(Path(sys.argv[1]), access_mode=AccessMode.SHARED)
print("ready", flush=True)
sys.stdin.readline()
db.close()
"""


def test_cross_process_shared_coexists_exclusive_conflicts(tmp_path, monkeypatch):
    import os as _os
    import subprocess
    import sys as _sys

    from iai_mcp.hippo import AccessMode, HippoLockHeldError

    monkeypatch.delenv("IAI_MCP_STORE", raising=False)
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    child_env = dict(_os.environ)
    child = subprocess.Popen(  # noqa: S603
        [_sys.executable, "-c", _CHILD_SHARED_HOLDER, str(tmp_path)],
        env=child_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        line = child.stdout.readline()
        assert line.strip() == "ready", f"child holder failed to open: {line!r}"

        store = MemoryStore(
            path=tmp_path, access_mode=AccessMode.SHARED, persist_index=False,
        )
        store.close()

        with pytest.raises(HippoLockHeldError):
            MemoryStore(path=tmp_path)
    finally:
        try:
            child.stdin.close()
        except OSError:
            pass
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=10)


def _fake_daemon_socket(sock_path, response_result):
    import socket as _socket
    import threading as _threading

    srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(2)
    srv.settimeout(0.2)
    stop = _threading.Event()

    def loop():
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                continue
            try:
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                req = json.loads(buf or b"{}")
                resp = {"jsonrpc": "2.0", "id": req.get("id"),
                        "result": response_result(req)}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            finally:
                conn.close()
        srv.close()

    t = _threading.Thread(target=loop, daemon=True)
    t.start()
    return t, stop.set


def test_view_relays_to_live_daemon_socket():
    import shutil
    import tempfile

    from iai_mcp.brainview import BrainView

    root = Path(tempfile.mkdtemp(prefix="bv", dir="/tmp"))
    seen = []

    def answer(req):
        seen.append(req)
        return {"counts": {"episodic": 42}, "relayed": True}

    _t, stop = _fake_daemon_socket(root / ".daemon.sock", answer)
    try:
        view = BrainView(store_root=root)
        out = view.overview()
        assert out.get("relayed") is True and out["counts"]["episodic"] == 42
        assert view.store is None, "relay mode must not open a direct store"
        assert seen and seen[0]["method"] == "brain_view"
        assert seen[0]["params"]["verb"] == "overview"
    finally:
        stop()
        shutil.rmtree(root, ignore_errors=True)


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_view_reads_daemon_free_without_holding_the_writer(driver, tmp_path, monkeypatch):
    from iai_mcp.brainview import BrainView

    _select_driver(driver, monkeypatch)
    seed_store = MemoryStore(path=tmp_path)
    _seed(seed_store, "Direct fallback still answers from the hippocampus.")
    seed_store.close()

    view = BrainView(store_root=tmp_path)
    out = view.overview()
    assert out["counts"]["episodic"] == 1
    assert view.store is None, "a read must not open the writable store"


def test_stale_socket_cooldown_then_direct(tmp_path):
    import shutil
    import socket as _socket
    import tempfile

    from iai_mcp.brainview import BrainView

    short = Path(tempfile.mkdtemp(prefix="bv", dir="/tmp"))
    tmp_path = short
    sock_path = tmp_path / ".daemon.sock"
    holder = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    holder.bind(str(sock_path))
    holder.close()

    seed_store = MemoryStore(path=tmp_path)
    _seed(seed_store, "Cooldown flips a dead relay to direct service.")
    seed_store.close()

    view = BrainView(store_root=tmp_path)
    first = view.overview()
    assert first["counts"]["episodic"] == 1, (
        f"dead relay must fall through to the RO snapshot, got {first}"
    )
    assert view.store is None, "the RO fallback must not open a direct store"
    second = view.overview()
    assert second["counts"]["episodic"] == 1, (
        "post-cooldown reads keep serving off the RO snapshot"
    )
    assert view.store is None, "reads never hold the writer"
    shutil.rmtree(short, ignore_errors=True)


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_core_brain_view_verb_serves_daemon_side(driver, tmp_path, monkeypatch):
    from iai_mcp.core import dispatch

    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    _seed(store, "Server-side view answers over the daemon's own store.")
    out = dispatch(store, "brain_view", {"verb": "overview", "kwargs": {}})
    assert out["counts"]["episodic"] == 1
    bad = dispatch(store, "brain_view", {"verb": "shutdown", "kwargs": {}})
    assert bad["status"] == "error" and "unknown brain verb" in bad["reason"]
    from iai_mcp.brainview import view_for_store

    assert view_for_store(store)._pinned_direct is True
    store.close()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_ro_snapshot_fallback_serves_reads_when_writer_fenced(
    driver, tmp_path, monkeypatch
):
    from iai_mcp.brainview import BrainView

    _select_driver(driver, monkeypatch)
    seed_store = MemoryStore(path=tmp_path)
    _seed(seed_store, "The observable brain keeps observing itself.")
    seed_store.close()

    view = BrainView(store_root=tmp_path)
    def refuse_open():
        raise RuntimeError("writable open fenced for the test")

    monkeypatch.setattr(view, "_open_direct", refuse_open)

    out = view.overview()
    assert out["counts"]["episodic"] == 1, out
    graph = view.graph()
    assert graph["nodes"], "RO fallback must serve nodes"
    assert graph["nodes"][0]["surface"] == (
        "The observable brain keeps observing itself."
    ), "RO fallback must serve DECRYPTED verbatim surfaces"
    eco = view.economy()
    assert "packs_served" in eco and "agent_searches" in eco
    ev = view.events()
    assert isinstance(ev, list)
    res = view.capture("must not be silently swallowed")
    assert res.get("status") == "memory_busy", res


def test_socket_observation_does_not_reset_activity(tmp_path):
    import asyncio

    from iai_mcp.socket_server import SocketServer

    store = MemoryStore(path=tmp_path)
    server = SocketServer(store)

    class _R:
        def __init__(self, lines):
            self._lines = list(lines)
        def at_eof(self):
            return not self._lines
        async def readline(self):
            return self._lines.pop(0) if self._lines else b""

    class _W:
        def __init__(self):
            self.out = b""
        def write(self, b):
            self.out += b
        async def drain(self):
            return None
        def close(self):
            return None
        async def wait_closed(self):
            return None

    def run(req_obj):
        server.last_activity_ts = 1000.0
        r = _R([(json.dumps(req_obj) + "\n").encode()])
        w = _W()
        asyncio.run(server.handle(r, w))
        return server.last_activity_ts

    ts_after_read = run({
        "jsonrpc": "2.0", "id": 1, "method": "brain_view",
        "params": {"verb": "overview", "kwargs": {}},
    })
    assert ts_after_read == 1000.0, "observation must not reset activity"

    ts_after_browse = run({
        "jsonrpc": "2.0", "id": 3, "method": "brain_view",
        "params": {"verb": "browse", "kwargs": {}},
    })
    assert ts_after_browse == 1000.0, "browse poll must not reset activity"

    ts_after_write = run({
        "jsonrpc": "2.0", "id": 2, "method": "brain_view",
        "params": {"verb": "capture", "kwargs": {"text": "real user work"}},
    })
    assert ts_after_write != 1000.0, "a write IS user work and must reset it"
    store.close()


def test_idle_view_releases_the_writer(tmp_path, monkeypatch):
    import time as _time

    from iai_mcp.brainview import BrainView

    monkeypatch.setattr(BrainView, "_IDLE_RELEASE_S", 0.3)
    seed = MemoryStore(path=tmp_path)
    _seed(seed, "Politeness is holding the lock only while serving.")
    seed.close()

    view = BrainView(store_root=tmp_path)
    out = view.overview()
    assert out["counts"]["episodic"] == 1
    assert view.store is None, (
        "reads must NEVER open the writable store — a polling dashboard "
        "would block a rebooting daemon forever"
    )
    res = view.capture("a write verb briefly holds the writer")
    assert res.get("status") in ("inserted", "reinforced"), res
    assert view.store is not None
    deadline = _time.time() + 30
    while view.store is not None and _time.time() < deadline:
        _time.sleep(0.5)
    assert view.store is None, "idle janitor must release the writer after writes stop"
    again = view.overview()
    assert again["counts"]["episodic"] == 2


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_browse_folders_reflect_the_brains_own_groupings(driver, tmp_path, monkeypatch):
    from iai_mcp.brainview import BrainView
    from iai_mcp.store import RECORDS_TABLE

    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    rid = _seed(store, "Ashby's law: only variety absorbs variety.", session="s-one")
    _seed(store, "Groceries: rye bread and tomatoes.", session="s-two")
    store.db.open_table(RECORDS_TABLE).update(
        where=f"id = '{rid}'", values={"pinned": True},
    )
    view = BrainView(store)

    tree = view.browse()["folders"]
    today = next(b for b in tree["time"] if b["key"] == "today")
    assert today["n"] == 2, tree["time"]
    assert next(sp for sp in tree["special"] if sp["key"] == "pinned")["n"] == 1
    assert {sf["key"] for sf in tree["sessions"]} == {"s-one", "s-two"}

    items = view.browse({"kind": "time", "key": "today"})["items"]
    assert len(items) == 2
    assert any("variety absorbs variety" in it["surface"] for it in items), (
        "folder contents must carry decrypted verbatim surfaces"
    )

    pinned_items = view.browse({"kind": "special", "key": "pinned"})["items"]
    assert [it["id"] for it in pinned_items] == [rid]

    sess = view.browse({"kind": "session", "key": "s-two"})["items"]
    assert len(sess) == 1 and "Groceries" in sess[0]["surface"]


@pytest.mark.parametrize("driver", ["stdlib"])
def test_browse_teaching_folder_lists_studied_document(driver, tmp_path, monkeypatch):
    from iai_mcp.brainview import BrainView
    from iai_mcp.study import study_document

    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    doc = tmp_path / "cybernetics-notes.md"
    doc.write_text(
        "Feedback loops regulate essential variables.\n\n"
        "Homeostats adapt by changing their own structure.\n",
        encoding="utf-8",
    )
    report = study_document(store, path=doc, session_id="study")
    assert report.get("inserted", 0) + report.get("reinforced", 0) > 0, report
    from iai_mcp.store import flush_record_buffer

    flush_record_buffer(store)
    view = BrainView(store)
    tree = view.browse()["folders"]
    assert tree["teachings"], "a studied document must appear as a folder"
    key = tree["teachings"][0]["key"]
    assert key.startswith("doc:")
    items = view.browse({"kind": "teaching", "key": key})["items"]
    assert any("Feedback loops" in it["surface"] for it in items)


def test_browse_page_ships_explorer(served):
    _store, port = served
    _status, body = _get(port, "/")
    page = body.decode("utf-8")
    assert "foldtree" in page and "openFolder" in page
    _status, body = _get(port, "/api/browse")
    tree = json.loads(body)
    assert "folders" in tree


def test_foreign_origin_and_host_are_rejected(served):
    import urllib.error

    _store, port = served

    def req(path, method="POST", headers=None, data=b"{}"):
        r = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}", data=data if method == "POST" else None,
            headers={"Content-Type": "application/json", **(headers or {})},
            method=method,
        )
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    code, body = req("/api/forget", headers={"Origin": "https://evil.example"})
    assert code == 403 and body["reason"] == "forbidden origin"
    code, _ = req("/api/overview", method="GET",
                  headers={"Host": "attacker.example"})
    assert code == 403

def test_http_hardening_content_length_and_methods(served):
    import http.client

    _store, port = served
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest("POST", "/api/capture")
    conn.putheader("Content-Length", "-1")
    conn.putheader("Content-Type", "application/json")
    conn.endheaders()
    conn.send(b"")
    r = conn.getresponse()
    assert r.status == 400
    body = json.loads(r.read())
    assert body["status"] == "error"
    conn.close()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("DELETE", "/api/forget", body=b"{}")
    r = conn.getresponse()
    assert r.status == 405
    assert "application/json" in r.getheader("Content-Type", "")
    conn.close()


def test_browse_rejects_non_dict_folder(served):
    _store, port = served
    res = _post(port, "/api/browse", {"folder": "not-a-dict"})
    assert res["status"] == "error" and "object" in res["reason"], res


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_teach_accepts_code_suffix_and_wrapped_base64(driver, tmp_path, monkeypatch):
    import base64 as _b64

    from iai_mcp.brainview import BrainView

    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    view = BrainView(store)
    body = b"def homeostat():\n    return 'regulates essential variables'\n"
    wrapped = _b64.encodebytes(body).decode("ascii")
    res = view.teach("regulator.py", wrapped)
    assert res.get("status") == "studied", res


def test_ro_read_fresh_install_returns_empty_shell(tmp_path):
    from iai_mcp.brainview import BrainView

    fresh = tmp_path / "never-booted"
    view = BrainView(store_root=fresh)
    ov = view.overview()
    assert ov.get("counts", {}).get("episodic") == 0, ov
    assert view.graph()["nodes"] == []
    assert "folders" in view.browse()


def test_janitor_never_closes_store_mid_write(tmp_path, monkeypatch):
    import threading
    import time as _time

    from iai_mcp.brainview import BrainView

    monkeypatch.setattr(BrainView, "_IDLE_RELEASE_S", 0.2)
    seed = MemoryStore(path=tmp_path)
    _seed(seed, "A store the janitor must not yank mid-write.")
    seed.close()

    view = BrainView(store_root=tmp_path)
    view.overview()

    observed_none = {"hit": False}

    def slow_capture_direct(text):
        _time.sleep(1.0)
        if view.store is None:
            observed_none["hit"] = True
        return {"status": "ok"}

    monkeypatch.setattr(view, "capture_direct", slow_capture_direct)
    monkeypatch.setattr(view, "_relay_alive", lambda ignore_cooldown=False: False)

    done = threading.Event()

    def run():
        view._call("capture", {"text": "x"})
        done.set()

    threading.Thread(target=run, daemon=True).start()
    assert done.wait(5.0), "capture did not finish"
    assert not observed_none["hit"], "janitor closed the store mid-write"


def test_daemon_action_uses_control_protocol(tmp_path, monkeypatch):
    import shutil
    import socket as _socket
    import tempfile
    import threading

    from iai_mcp.brainview import BrainView

    root = tempfile.mkdtemp(prefix="bv", dir="/tmp")
    sock_path = f"{root}/.daemon.sock"
    seen = {}
    srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    srv.bind(sock_path); srv.listen(1); srv.settimeout(5)

    def serve():
        try:
            conn, _ = srv.accept()
            buf = b""
            while not buf.endswith(b"\n"):
                c = conn.recv(4096)
                if not c:
                    break
                buf += c
            seen["req"] = json.loads(buf)
            conn.sendall(b'{"ok": true, "reason": "rem_queued"}\n')
            conn.close()
        except OSError:
            pass

    t = threading.Thread(target=serve, daemon=True); t.start()
    try:
        view = BrainView(store_root=root)
        res = view.daemon_action("consolidate")
        t.join(3)
        assert seen["req"]["type"] == "force_rem", seen["req"]
        assert "method" not in seen["req"], "control msg must not be JSON-RPC"
        assert res["status"] == "ok", res
    finally:
        srv.close()
        shutil.rmtree(root, ignore_errors=True)


def test_consolidate_button_in_page(served):
    _store, port = served
    _status, body = _get(port, "/")
    page = body.decode("utf-8")
    assert "btn-consolidate" in page and "sort memories now" in page


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_pin_toggle_protects_and_releases(driver, tmp_path, monkeypatch):
    from iai_mcp.brainview import BrainView

    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    rid = _seed(store, "A fact worth protecting forever.")
    view = BrainView(store)

    res = view.pin(rid, True)
    assert res["status"] == "pinned", res
    rec = store.get(UUID(rid))
    assert rec.pinned and rec.never_merge
    assert any(p.get("cue") == "user-pin" for p in rec.provenance or [])
    refused = view.forget_hint(rid)
    assert refused["status"] == "refused", "pin must block the forget hint"

    res = view.pin(rid, False)
    assert res["status"] == "unpinned", res
    rec = store.get(UUID(rid))
    assert not rec.pinned and not rec.never_merge


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_surface_returns_full_decrypted_text(driver, tmp_path, monkeypatch):
    from iai_mcp.brainview import BrainView

    _select_driver(driver, monkeypatch)
    store = MemoryStore(path=tmp_path)
    long_text = "Verbatim recall is guaranteed. " * 30
    rid = _seed(store, long_text.strip())
    view = BrainView(store)
    res = view.surface(rid)
    assert res["surface"] == long_text.strip(), "full text, not the excerpt"


def test_pin_copy_buttons_in_page(served):
    _store, port = served
    _status, body = _get(port, "/")
    page = body.decode("utf-8")
    assert "btn-pin" in page and "btn-copy" in page
    assert "/api/pin" in page and "/api/surface" in page


def _hidden_folder(view: BrainView) -> tuple:
    [entry] = [
        e for e in view.browse()["folders"]["special"] if e["key"] == "hidden"
    ]
    listed = view.browse({"kind": "special", "key": "hidden"})["items"]
    return entry["n"], [item["id"] for item in listed]


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_hidden_folder_counts_and_lists_a_hidden_record(
    driver, tmp_path, monkeypatch, caplog,
):
    store = _open_on(driver, tmp_path, monkeypatch)
    rid = _seed(store, "alice keeps the allotment key in the green tin")
    _seed(store, "alice waters the tomatoes before breakfast")
    view = BrainView(store)
    assert _hidden_folder(view) == (0, [])

    assert view.forget_hint(rid)["status"] == "hidden"

    assert _hidden_folder(view) == (1, [rid])
    assert "not removed" not in caplog.text, "an absent prompt file is no fault"


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_failing_index_sync_still_answers_the_click(
    driver, tmp_path, monkeypatch, caplog,
):
    store = _open_on(driver, tmp_path, monkeypatch)
    rid = _seed(store, "alice returns the library books on Thursday")
    view = BrainView(store)

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("index unavailable")

    pack = store.root / ".next-turn-pack.cached.md"
    pack.write_text("alice returns the library books", encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(store, "invalidate_exact_index", unavailable)
        assert view.forget_hint(rid)["status"] == "hidden"
    stamp, live = _row_state(store, rid)
    assert stamp is not None and live == 0
    assert not pack.exists(), "a failed index sync kept the prepared text"
    assert "recall index sync failed" in caplog.text

    caplog.clear()
    with monkeypatch.context() as patch:
        patch.setattr(store.db, "_rebuild_index_from_sqlite", unavailable)
        assert view.rescue(rid)["status"] == "rescued"
    assert _row_state(store, rid) == (None, 1)
    assert "recall index sync failed" in caplog.text


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_hidden_directive_leaves_the_prompt_cache_until_brought_back(
    driver, tmp_path, monkeypatch,
):
    store = _open_on(driver, tmp_path, monkeypatch)
    cache = store.root / ".directives.cached.md"
    ordinary = _seed(store, "alice parks the bicycle behind the shed")
    view = BrainView(store)
    assert view.forget_hint(ordinary)["status"] == "hidden"
    assert view.rescue(ordinary)["status"] == "rescued"
    assert not cache.exists(), "a record that is no directive rewrote the cache"

    result = capture_turn(
        store, cue="", text="standing directive: alice wants answers in metric units",
        tier="episodic", session_id="s", role="user", directive_marker_allowed=True,
    )
    flush_record_buffer(store)
    rid = result["record_id"]
    assert "metric units" in cache.read_text(encoding="utf-8")

    assert view.forget_hint(rid)["status"] == "hidden"
    assert "metric units" not in cache.read_text(encoding="utf-8")

    assert view.rescue(rid)["status"] == "rescued"
    assert "metric units" in cache.read_text(encoding="utf-8")


def _prepared_prompts(store: MemoryStore, tmp_path, monkeypatch) -> tuple:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    (home / ".iai-mcp").mkdir(parents=True, exist_ok=True)
    quoting = [
        home / ".iai-mcp" / ".session-start-payload.cached.md",
        store.root / ".next-turn-pack.cached.md",
        store.root / ".next-turn-pack.alice-chat.cached.md",
    ]
    served = [
        store.root / ".next-turn-pack.state.json",
        store.root / ".next-turn-pack.alice-chat.state.json",
    ]
    return quoting, served


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_hide_removes_the_prepared_prompt_texts(driver, tmp_path, monkeypatch):
    store = _open_on(driver, tmp_path, monkeypatch)
    rid = _seed(store, "alice stores the spare fuse in the blue drawer")
    pinned = _seed(store, "alice feeds the neighbour's cat on Sundays")
    quoting, served = _prepared_prompts(store, tmp_path, monkeypatch)

    def write_all() -> None:
        for path in quoting + served:
            path.write_text("alice stores the spare fuse", encoding="utf-8")

    view = BrainView(store)
    view.pin(pinned)
    write_all()
    assert view.forget_hint(pinned)["status"] == "refused"
    assert all(path.is_file() for path in quoting)

    assert view.forget_hint(rid)["status"] == "hidden"
    assert [path.exists() for path in quoting] == [False] * len(quoting)
    assert all(path.is_file() for path in served)

    write_all()
    assert view.rescue(rid)["status"] == "rescued"
    assert all(path.is_file() for path in quoting + served)


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_prompt_text_that_cannot_be_removed_does_not_fail_the_hide(
    driver, tmp_path, monkeypatch,
):
    store = _open_on(driver, tmp_path, monkeypatch)
    rid = _seed(store, "alice sharpens the shears every spring")
    quoting, _served = _prepared_prompts(store, tmp_path, monkeypatch)
    payload, *packs = quoting
    payload.mkdir()
    packs[0].mkdir()
    packs[1].write_text("alice sharpens the shears", encoding="utf-8")

    assert BrainView(store).forget_hint(rid)["status"] == "hidden"

    assert not packs[1].exists()


LAMP = "alice hid the spare lantern\r\nbehind the blue door"
OIL = "alice asks which oil the lantern burns"
KITE = "alice repairs the red kite on the pier"
LONG = LAMP + ", then trims the wick" * 40
CONTINUITY = ".session-continuity.cached.md"


def _quoting(store: MemoryStore, text: str) -> set:
    flat = " ".join(text.split())
    return {
        path.name
        for pattern in (".working-tier.*.cached.md", CONTINUITY)
        for path in store.root.glob(pattern)
        if path.is_file()
        and flat in " ".join(path.read_text(encoding="utf-8", errors="replace").split())
    }


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_hidden_text_leaves_the_live_task(driver, tmp_path, monkeypatch):
    store = _open_on(driver, tmp_path, monkeypatch)
    rid = _seed(store, LAMP, session="harbour")
    _seed(store, OIL, session="harbour")
    working_tier.update_task(
        focus=LAMP, next_action=LAMP, session_id="harbour", store=store,
    )
    entry = working_tier.read_task(session_id="harbour")
    assert entry.goal_embedding is not None and entry.goal_drift_cooldown > 0
    entry.goal_drift_run = 2
    assert _quoting(store, LAMP) == {".working-tier.harbour.cached.md", CONTINUITY}
    when_prompts_go = []
    monkeypatch.setattr(
        "iai_mcp.brainview._drop_prepared_prompts",
        lambda opened: when_prompts_go.append(_quoting(opened, LAMP)),
    )

    assert BrainView(store).forget_hint(rid)["status"] == "hidden"

    assert when_prompts_go == [set()], "a session start prepared now would quote it"
    assert _quoting(store, LAMP) == set()
    assert _quoting(store, OIL) == {".working-tier.harbour.cached.md"}
    assert render_live_state_segment() == ""

    measured = []
    monkeypatch.setattr(
        working_tier, "_goal_embedding",
        lambda _store, goal: measured.append(goal) or [1.0] * store.embed_dim,
    )
    later = KITE + " and checks every knot" * 40
    _seed(store, later, session="harbour")
    goal = later[:working_tier.WORKING_TIER_MAX_GOAL_CHARS]
    assert entry.goal == goal, "the next turn seeds the goal the hide left blank"
    assert measured == [goal], "the drift gate still measures against the hidden goal"
    assert (entry.goal_drift_run, entry.goal_drift_cooldown) == (0, 1)
    assert entry.raw_sensory == [OIL, later]
    assert _quoting(store, LAMP) == set()


@pytest.mark.parametrize("held_as", ["goal", "turn", "evicted turn"])
@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_hidden_text_leaves_a_task_that_holds_it_once(
    driver, tmp_path, monkeypatch, held_as,
):
    store = _open_on(driver, tmp_path, monkeypatch)
    order = (LONG, OIL) if held_as == "goal" else (OIL, LONG)
    rids = {text: _seed(store, text, session="harbour") for text in order}
    entry = working_tier.read_task(session_id="harbour")
    if held_as != "turn":
        at = entry.raw_sensory.index(LONG)
        del entry.raw_sensory[at], entry.raw_sensory_models[at]
    if held_as == "goal":
        working_tier._persist_entry(store, entry)
    assert ".working-tier.harbour.cached.md" in _quoting(store, LAMP)

    assert BrainView(store).forget_hint(rids[LONG])["status"] == "hidden"

    assert _quoting(store, LAMP) == set()
    assert entry.raw_sensory == [OIL]


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_hidden_text_leaves_a_task_waiting_for_its_chat(driver, tmp_path, monkeypatch):
    store = _open_on(driver, tmp_path, monkeypatch)
    rid = _seed(store, LAMP, session="harbour")
    working_tier.update_task(
        focus="lantern repair", next_action="buy the oil",
        session_id="harbour", store=store,
    )
    _seed(store, KITE, session="attic")
    _seed(store, f"alice reads aloud: {LAMP}", session="pier")
    harbour = {".working-tier.harbour.cached.md", CONTINUITY}
    assert _quoting(store, f"goal: {LAMP}") == harbour
    attic = store.root / ".working-tier.attic.cached.md"
    untouched = attic.stat().st_mtime_ns

    assert BrainView(store).forget_hint(rid)["status"] == "hidden"

    assert _quoting(store, LAMP) == {".working-tier.pier.cached.md"}, (
        "only another memory still quotes it"
    )
    assert _quoting(store, "focus: lantern repair") == harbour
    assert _quoting(store, "next action: buy the oil") == harbour
    assert attic.stat().st_mtime_ns == untouched


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_hidden_text_leaves_the_live_state_with_its_chat(driver, tmp_path, monkeypatch):
    store = _open_on(driver, tmp_path, monkeypatch)
    _seed(store, KITE, session="harbour")
    rid = _seed(store, LAMP, session="harbour")
    working_tier.update_task(focus=LAMP, session_id="harbour", store=store)
    _seed(store, OIL, session="pier")
    assert CONTINUITY in _quoting(store, f"goal: {KITE} focus: {LAMP}")

    assert BrainView(store).forget_hint(rid)["status"] == "hidden"

    assert _quoting(store, LAMP) == set()
    assert CONTINUITY in _quoting(store, f"goal: {KITE}")
    assert _quoting(store, OIL) == {".working-tier.pier.cached.md"}
    owner = (store.root / ".session-continuity.state.json").read_text(encoding="utf-8")
    assert json.loads(owner) == {"session_id": "harbour"}


@pytest.mark.parametrize(
    "shared_file, continuity_is", [(False, "whole"), (True, "missing"), (False, "torn")],
)
@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_hidden_text_leaves_the_files_of_a_stopped_service(
    driver, tmp_path, monkeypatch, caplog, shared_file, continuity_is,
):
    store = _open_on(driver, tmp_path, monkeypatch)
    snapshot = store.root / ".working-tier.harbour.cached.md"
    if shared_file:
        snapshot = tmp_path / "one-file-for-every-chat.md"
        monkeypatch.setenv(working_tier.WORKING_TIER_CACHE_ENV, str(snapshot))
    rid = _seed(store, LAMP, session="harbour")
    assert "spare lantern" in snapshot.read_text(encoding="utf-8")
    working_tier._reset()
    kept = store.root / ".working-tier.pier.cached.md"
    kept.write_text(f"goal: {KITE}\n", encoding="utf-8")
    (store.root / ".working-tier.odd.cached.md").mkdir()
    torn = store.root / ".working-tier.torn.cached.md"
    torn.write_bytes(b"goal: \xff\n- " + LAMP.encode())
    continuity = store.root / CONTINUITY
    if continuity_is == "missing":
        continuity.unlink()
    elif continuity_is == "torn":
        continuity.write_bytes(b"goal: \xff\n" + continuity.read_bytes())
    else:
        os.utime(continuity, (1_700_000_000, 1_700_000_000))

    assert BrainView(store).forget_hint(rid)["status"] == "hidden"

    assert not snapshot.exists() and not torn.exists()
    assert _quoting(store, LAMP) == set()
    assert "continuity file not cleaned" not in caplog.text
    if continuity_is == "whole":
        assert continuity.stat().st_mtime == 1_700_000_000, "stale lines look fresh"
        inode = continuity.stat().st_ino
        working_tier.hide_text(store, " ")
        assert continuity.stat().st_ino == inode, "rewritten with nothing to drop"
    working_tier.hide_text(store, " ")
    assert kept.is_file()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_turn_still_in_the_spool_does_not_bring_hidden_text_back(
    driver, tmp_path, monkeypatch,
):
    store = _open_on(driver, tmp_path, monkeypatch)
    typed = "\n  " + LONG + ", then trims it again" * 400 + "  \n"
    stored = typed.strip()[:MAX_CAPTURE_LEN]
    assert len(typed.strip()) > MAX_CAPTURE_LEN
    rid = _seed(store, typed, session="harbour")
    _seed(store, OIL, session="harbour")
    _seed(store, LONG, session="harbour")
    write_deferred_event("harbour", "user", typed)
    entry = working_tier.read_task(session_id="harbour")
    assert entry.raw_sensory == [stored, OIL, LONG, typed]
    assert CONTINUITY in _quoting(store, LAMP)
    view = BrainView(store)

    assert view.forget_hint(rid)["status"] == "hidden"
    assert entry.goal == ""
    assert CONTINUITY not in _quoting(store, LAMP)
    left = [OIL, LONG]
    assert working_tier.read_task(session_id="harbour").raw_sensory == left

    assert view.rescue(rid)["status"] == "rescued"
    assert working_tier.read_task(session_id="harbour").raw_sensory == [*left, typed]
    entry.raw_sensory_models[:] = ["model-of-oil", "model-of-long", "model-of-typed"]
    assert view.forget_hint(rid)["status"] == "hidden"
    assert entry.raw_sensory_models == ["model-of-oil", "model-of-long"]
    working_tier._reset()
    assert working_tier._HIDDEN == set()


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_hidden_text_that_stays_in_a_file_does_not_fail_the_hide(
    driver, tmp_path, monkeypatch, caplog,
):
    store = _open_on(driver, tmp_path, monkeypatch)
    rid = _seed(store, LAMP, session="harbour")
    working_tier._reset()

    def refused(*_args, **_kwargs):
        raise PermissionError("read-only")

    with monkeypatch.context() as patch:
        patch.setattr("iai_mcp.session._replace_private", refused)
        patch.setattr(Path, "unlink", refused)
        assert BrainView(store).forget_hint(rid)["status"] == "hidden"

    assert "continuity file not cleaned" in caplog.text
    assert ".working-tier.harbour.cached.md still holds" in caplog.text


def test_page_handles_hidden_records(served):
    _store, port = served
    status, body = _get(port, "/")
    page = body.decode("utf-8")
    assert status == 200
    assert 'r.status === "hidden"' in page
    assert 'r.status === "rescued"' in page
    assert 'hidden_records_restored: "brought hidden memories back"' in page
    assert (
        'queued_for_forgetting: "the background service is an older version that '
        'still erases — restart it: iai-mcp daemon restart"'
    ) in page
    assert 'pBtn.style.display = n.ghost ? "none" : "";' in page
    assert "erased for good" not in page

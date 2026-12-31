#!/bin/sh

set -u
# Spool files must never be world-readable.
umask 077
input=$(cat 2>/dev/null || true)

_payload_tmp=$(mktemp 2>/dev/null || echo "/tmp/iai-mcp-turn-payload-$$.tmp")
_extract_tmp=""
# Registered before either tmp file is populated so every exit path below (including the early
# guards) cleans up: a plaintext prompt copy must never be orphaned in TMPDIR.
trap 'rm -f "$_payload_tmp" "$_extract_tmp" 2>/dev/null || true' EXIT
printf '%s' "$input" > "$_payload_tmp" 2>/dev/null || true

_extract_tmp=$(mktemp 2>/dev/null || echo "/tmp/iai-mcp-turn-extract-$$.tmp")
if command -v jq >/dev/null 2>&1; then
  printf '%s' "$input" | jq -r '(.session_id // "") + "\t" + (.transcript_path // "") + "\t" + (.prompt_id // "")' >"$_extract_tmp" 2>/dev/null
else
  printf '%s' "$input" | python3 -I -X utf8 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    print((d.get('session_id') or '') + '\t' + (d.get('transcript_path') or '') + '\t' + (d.get('prompt_id') or ''))
except Exception:
    print('\t\t')
" >"$_extract_tmp" 2>/dev/null
fi
_TAB=$(printf '\t')
IFS="$_TAB" read -r session_id transcript_path prompt_id < "$_extract_tmp"

mkdir -p "$HOME/.iai-mcp/logs" 2>/dev/null || true
log="$HOME/.iai-mcp/logs/turn-capture-$(date -u +%Y-%m-%d).log"
ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
channel="settings"
[ -n "${CLAUDE_PLUGIN_ROOT:-}" ] && channel="plugin"

if [ -z "$session_id" ] || [ -z "$transcript_path" ]; then
  echo "$ts skipped: missing session_id or transcript_path channel=$channel" >> "$log" 2>/dev/null
  exit 0
fi

case "$session_id" in
  *[!A-Za-z0-9._-]*)
    echo "$ts skipped: invalid session_id channel=$channel" >> "$log" 2>/dev/null
    exit 0
    ;;
esac

PY_SCRIPT='
import fcntl
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

MAX_TURNS = 100_000

session_id = sys.argv[1]
if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", session_id):
    print("skipped: invalid session_id", file=sys.stderr)
    sys.exit(0)
stdin_path = Path(sys.argv[2]).expanduser()
home = Path(os.environ.get("HOME", str(Path.home())))


def _resolve_claude_root(home: Path):
    shared = home / ".claude"
    raw = os.environ.get("CLAUDE_CONFIG_DIR", "")
    if not raw:
        return shared, False
    candidate = Path(raw)
    if candidate == shared:
        return shared, False
    if not candidate.is_absolute():
        return shared, True
    if not re.fullmatch(r"[A-Za-z0-9._/ -]+", raw):
        return shared, True
    if ".." in candidate.parts:
        return shared, True
    if not candidate.is_dir():
        return shared, True
    return candidate, False


def _scan_canonical(claude_root: Path, session_id: str):
    projects_dir = claude_root / "projects"
    if not projects_dir.is_dir():
        return None
    target = f"{session_id}.jsonl"
    for project_dir in projects_dir.iterdir():
        candidate = project_dir / target
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None

claude_root, _config_dir_refused = _resolve_claude_root(home)
if _config_dir_refused:
    try:
        _cfg_channel = "plugin" if os.environ.get("CLAUDE_PLUGIN_ROOT") else "settings"
        _cfg_log_dir = home / ".iai-mcp" / "logs"
        _cfg_log_dir.mkdir(parents=True, exist_ok=True)
        _cfg_log_path = _cfg_log_dir / f"turn-capture-{datetime.now(timezone.utc):%Y-%m-%d}.log"
        with open(_cfg_log_path, "a") as _cfg_lf:
            _cfg_lf.write(
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                + f" config-dir-refused channel={_cfg_channel}\n"
            )
    except Exception:
        pass

canonical = _scan_canonical(claude_root, session_id)
if canonical is not None:
    transcript_path = canonical
elif stdin_path.exists() and stdin_path.stat().st_size > 0:
    transcript_path = stdin_path
else:
    transcript_path = None

deferred_dir = home / ".iai-mcp" / ".deferred-captures"
state_dir = home / ".iai-mcp" / ".capture-state"
deferred_dir.mkdir(parents=True, exist_ok=True)
state_dir.mkdir(parents=True, exist_ok=True)
live = deferred_dir / f"{session_id}.live.jsonl"
offset = state_dir / f"{session_id}.offset"
turnstate = state_dir / f"{session_id}.turnstate.json"

_lock_fd = os.open(
    str(state_dir / f"{session_id}.capture.lock"),
    os.O_WRONLY | os.O_CREAT, 0o600,
)
try:
    fcntl.flock(_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    sys.exit(0)

snap_offset = -1
pending_tools = []
snap_fp = ""
if turnstate.exists():
    try:
        _snap = json.loads(turnstate.read_text())
        if isinstance(_snap, dict):
            snap_offset = int(_snap.get("offset", 0))
            _loaded = _snap.get("pending")
            if isinstance(_loaded, list):
                pending_tools = [
                    n for n in _loaded[:256] if isinstance(n, str) and n
                ]
            _loaded_fp = _snap.get("fp")
            if isinstance(_loaded_fp, str):
                snap_fp = _loaded_fp
    except Exception:
        snap_offset = -1
        pending_tools = []
        snap_fp = ""

legacy = 0
if offset.exists():
    try:
        legacy = int(offset.read_text().strip() or "0")
    except ValueError:
        legacy = 0

if snap_offset >= legacy:
    prev = max(snap_offset, 0)
else:
    prev = legacy
    pending_tools = []

if transcript_path is not None:
    with transcript_path.open(encoding="utf-8") as fh:
        lines = fh.readlines()
    total = len(lines)
    with transcript_path.open("rb") as fh_raw:
        _first_raw = fh_raw.readline()
    stream_fp = hashlib.sha256(_first_raw).hexdigest()[:16] if _first_raw else ""
    if (snap_fp and stream_fp and snap_fp != stream_fp) or prev > total:
        prev = 0
        pending_tools = []
else:
    lines = []
    total = 0
    stream_fp = snap_fp

cwd = os.getcwd()
emitted = 0
consumed = 0

_NOISE_STARTSWITH = (
    "<command-message>",
    "<command-name>",
    "<command-args>",
    "<local-command-caveat>",
    "<local-command-stdout>",
    "<local-command-stderr>",
    "Base directory for this skill:",
    "<task-notification>",
    "<system-reminder>",
    "Below is one record from a developer",
)
_NOISE_EQUALS = ("[Request interrupted by user]",)

def _is_noise(text):
    for prefix in _NOISE_STARTSWITH:
        if text.startswith(prefix):
            return True
    for exact in _NOISE_EQUALS:
        if text == exact:
            return True
    return False

def _clean_tool_name(value):
    if not isinstance(value, str):
        return None
    name = "".join(
        ch for ch in value if ch.isprintable() and ch not in ",[]"
    ).strip()
    return name[:80].strip() or None

def parse_line(raw):
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if obj.get("type") == "response_item":
        # Codex rollout lines. function_call carries the tool name; function_call_output
        # is plumbing and must not reach the caller.
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            return None
        ptype = payload.get("type")
        if ptype == "function_call":
            name = _clean_tool_name(payload.get("name"))
            return ("assistant", "", None, obj.get("timestamp"),
                    [name] if name else [])
        if ptype != "message":
            return None
        cdx_role = payload.get("role", "")
        if cdx_role not in {"user", "assistant"}:
            return None
        content = payload.get("content", [])
        if isinstance(content, list):
            parts = [
                b.get("text", "")
                for b in content
                if isinstance(b, dict) and isinstance(b.get("text"), str)
            ]
            cdx_text = "\n".join(p for p in parts if p).strip()
        else:
            cdx_text = str(content or "").strip()
        if cdx_text.lstrip().startswith("<environment_context>") or _is_noise(cdx_text):
            cdx_text = ""
        cdx_uuid = payload.get("id") or obj.get("uuid") or None
        if not cdx_text:
            if cdx_role == "user":
                return "user", "", cdx_uuid, obj.get("timestamp"), []
            return None
        return cdx_role, cdx_text, cdx_uuid, obj.get("timestamp"), []
    if "step_index" in obj and "source" in obj:
        src, typ = obj.get("source"), obj.get("type")
        if src == "USER_EXPLICIT" and typ != "USER_INPUT":
            return "user", "", None, obj.get("created_at"), []
        if src == "USER_EXPLICIT":
            agy_role = "user"
        elif src == "MODEL" and typ == "PLANNER_RESPONSE":
            agy_role = "assistant"
        else:
            return None
        agy_tools = []
        if agy_role == "assistant":
            calls = obj.get("tool_calls")
            if isinstance(calls, list):
                agy_tools = [
                    n for n in (
                        _clean_tool_name(c.get("name"))
                        for c in calls if isinstance(c, dict)
                    ) if n
                ]
        agy_text = str(obj.get("content") or "").strip()
        if _is_noise(agy_text):
            agy_text = ""
        if not agy_text:
            if agy_role == "user":
                return "user", "", None, obj.get("created_at"), []
            if agy_tools:
                return "assistant", "", None, obj.get("created_at"), agy_tools
            return None
        return agy_role, agy_text, None, obj.get("created_at"), agy_tools
    msg = obj.get("message") if isinstance(obj.get("message"), dict) else obj
    role = obj.get("type") or msg.get("role") or obj.get("role", "")
    if role not in {"user", "assistant"}:
        return None
    content = msg.get("content", "")
    tools = []
    if isinstance(content, list):
        parts = [
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        text = "\n".join(parts).strip()
        if role == "assistant":
            tools = [
                n for n in (
                    _clean_tool_name(b.get("name"))
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "tool_use"
                    and b.get("name")
                ) if n
            ]
    else:
        text = str(content).strip()
    src_uuid = ((obj.get("promptId") if role == "user" else None) or obj.get("uuid")) or None
    src_ts = obj.get("timestamp") or None
    if not text:
        # A text-less user entry is a tool RESULT, not a conversational boundary — it
        # must not reach the caller at all.
        if role == "assistant" and tools:
            return role, "", src_uuid, src_ts, tools
        return None
    if obj.get("isMeta") is True or _is_noise(text):
        if role == "assistant" and tools:
            return role, "", src_uuid, src_ts, tools
        if role == "user":
            return role, "", src_uuid, src_ts, []
        return None
    return role, text, src_uuid, src_ts, tools


def _tools_trailer(names):
    seen = []
    for n in names:
        if n and n not in seen:
            seen.append(n)
    if not seen:
        return ""
    extra = f" +{len(seen) - 8}" if len(seen) > 8 else ""
    return "\n[tools: " + ", ".join(seen[:8]) + extra + "]"

try:
    _raw_prompt_id = sys.argv[4] if len(sys.argv) > 4 else ""
    if _raw_prompt_id and re.fullmatch(r"[A-Za-z0-9._-]{1,128}", _raw_prompt_id):
        _immediate_prompt_id = _raw_prompt_id
    else:
        _immediate_prompt_id = ""
    _immediate_prompt_text = ""
    if _immediate_prompt_id and len(sys.argv) > 3 and sys.argv[3]:
        try:
            _payload_obj = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
            if isinstance(_payload_obj, dict):
                _immediate_prompt_text = str(_payload_obj.get("prompt") or "")
        except Exception:
            _immediate_prompt_text = ""
    if (
        _immediate_prompt_id
        and _immediate_prompt_text
        and not os.environ.get("IAI_MCP_IMMEDIATE_PROMPT_DISABLED")
        and not _immediate_prompt_text.lstrip().startswith("/")
        and not _is_noise(_immediate_prompt_text)
        and len(_immediate_prompt_text) >= 12
    ):
        _need_header_immediate = (not live.exists()) or live.stat().st_size == 0
        with live.open("a") as _out_immediate:
            if _need_header_immediate:
                _header_immediate = {
                    "version": 1,
                    "deferred_at": datetime.now(timezone.utc).isoformat(),
                    "session_id": session_id,
                    "cwd": cwd,
                }
                _out_immediate.write(json.dumps(_header_immediate, ensure_ascii=False) + "\n")
            _event_immediate = {
                "text": _immediate_prompt_text,
                "cue": f"session {session_id} turn",
                "tier": "episodic",
                "role": "user",
                "ts": datetime.now(timezone.utc).isoformat(),
                "source_uuid": _immediate_prompt_id,
            }
            _out_immediate.write(json.dumps(_event_immediate, ensure_ascii=False) + "\n")
except Exception:
    pass

if total > prev:
    need_header = (not live.exists()) or live.stat().st_size == 0
    with live.open("a") as out:
        if need_header:
            header = {
                "version": 1,
                "deferred_at": datetime.now(timezone.utc).isoformat(),
                "session_id": session_id,
                "cwd": cwd,
            }
            out.write(json.dumps(header, ensure_ascii=False) + "\n")
        for raw in lines[prev:]:
            if emitted >= MAX_TURNS:
                break
            consumed += 1
            parsed = parse_line(raw)
            if parsed is None:
                continue
            role, text, src_uuid, src_ts, tools = parsed
            if role == "assistant" and not text:
                pending_tools.extend(tools)
                continue
            if role == "user" and not text:
                # Conversational user boundary with no recordable text (a noise
                # line, not a tool result): mechanics of the previous response
                # must not leak across it.
                pending_tools = []
                continue
            if role == "assistant":
                # The floor guards the BARE text: a trailer must never turn an
                # otherwise-skipped stub into a record (mirror of
                # capture.MIN_CAPTURE_LEN — keep the two in lockstep).
                if len(text) >= 12:
                    text = text + _tools_trailer(pending_tools + tools)
                    pending_tools = []
                else:
                    pending_tools.extend(tools)
            else:
                # A user turn closes the previous response; tool names that
                # never met a text turn must not leak across the boundary.
                pending_tools = []
            event = {
                "text": text,
                "cue": f"session {session_id} turn",
                "tier": "episodic",
                "role": role,
                "ts": src_ts if src_ts else datetime.now(timezone.utc).isoformat(),
            }
            if src_uuid:
                event["source_uuid"] = src_uuid
            out.write(json.dumps(event, ensure_ascii=False) + "\n")
            emitted += 1

new_offset = prev + consumed
tmp_s = state_dir / f"{session_id}.turnstate.json.tmp{os.getpid()}"
with open(tmp_s, "w") as _f:
    _f.write(json.dumps(
        {"offset": new_offset, "pending": pending_tools[:256], "fp": stream_fp}
    ))
    _f.flush()
    os.fsync(_f.fileno())
os.replace(tmp_s, turnstate)

try:
    (state_dir / f"{session_id}.pending-tools").unlink()
except OSError:
    pass

tmp = state_dir / f"{session_id}.offset.tmp{os.getpid()}"
with open(tmp, "w") as _f:
    _f.write(str(new_offset))
    _f.flush()
    os.fsync(_f.fileno())
os.replace(tmp, offset)
_dfd = os.open(str(state_dir), os.O_RDONLY)
try:
    os.fsync(_dfd)
finally:
    os.close(_dfd)
# Capture state is published — the freshness gate below must not run inside the capture critical
# section.
os.close(_lock_fd)

if os.environ.get("IAI_MCP_TURN_INJECT_DISABLED"):
    sys.exit(0)
try:
    def _gate_get_max_created_at():
        # The hook must never open the store file itself — its on-disk engine format is
        # not a hook contract.
        try:
            raw = (home / ".iai-mcp" / "hippo" / ".max-created-at").read_text(
                encoding="utf-8"
            ).strip()
            return raw or None
        except OSError:
            return None

    def _gate_utc_iso(ts):
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            return dt.isoformat()
        except (TypeError, ValueError):
            return ts

    def _gate_read_watermark(sid):
        p = home / ".iai-mcp" / ".capture-state" / f"{sid}.watermark"
        try:
            if not p.exists():
                return None
            return p.read_text().strip() or None
        except OSError:
            return None

    def _gate_write_watermark(sid, ts):
        d = home / ".iai-mcp" / ".capture-state"
        d.mkdir(parents=True, exist_ok=True)
        tmp_wm = d / f"{sid}.watermark.tmp{os.getpid()}"
        tmp_wm.write_text(_gate_utc_iso(ts))
        os.replace(tmp_wm, d / f"{sid}.watermark")

    def _gate_get_other_live_size(sid):
        try:
            dd = home / ".iai-mcp" / ".deferred-captures"
            if not dd.exists():
                return 0
            own = f"{sid}.live.jsonl"
            total_sz = 0
            for entry in dd.iterdir():
                if not entry.is_file():
                    continue
                if not entry.name.endswith(".live.jsonl"):
                    continue
                if entry.name == own:
                    continue
                try:
                    total_sz += entry.stat().st_size
                except OSError:
                    pass
            return total_sz
        except Exception:
            return 0

    def _gate_read_fingerprint(sid):
        p = home / ".iai-mcp" / ".capture-state" / f"{sid}.live-fingerprint"
        try:
            if not p.exists():
                return None
            raw = p.read_text().strip()
            if not raw:
                return None
            return int(raw)
        except (OSError, ValueError):
            return None

    def _gate_write_fingerprint(sid, total_sz):
        d = home / ".iai-mcp" / ".capture-state"
        d.mkdir(parents=True, exist_ok=True)
        tmp_fp = d / f"{sid}.live-fingerprint.tmp{os.getpid()}"
        tmp_fp.write_text(str(total_sz))
        os.replace(tmp_fp, d / f"{sid}.live-fingerprint")

    current = _gate_get_max_created_at()
    if current is not None:
        wm = _gate_read_watermark(session_id)
        live_size = _gate_get_other_live_size(session_id)

        if wm is None:
            _gate_write_watermark(session_id, current)
            _gate_write_fingerprint(session_id, live_size)
        else:
            store_advanced = _gate_utc_iso(current) > _gate_utc_iso(wm)
            fp = _gate_read_fingerprint(session_id)
            if fp is None:
                _gate_write_fingerprint(session_id, live_size)
                fp = live_size
            live_grew = live_size > fp

            if store_advanced or live_grew:
                env_store = os.environ.get("IAI_MCP_STORE")
                is_custom = False
                if env_store:
                    try:
                        is_custom = (
                            Path(env_store).expanduser().resolve()
                            != (home / ".iai-mcp").resolve()
                        )
                    except Exception:
                        is_custom = False

                sock_env = os.environ.get("IAI_DAEMON_SOCKET_PATH")
                if not sock_env and is_custom:
                    pass
                else:
                    sock_path = sock_env or str(home / ".iai-mcp" / ".daemon.sock")

                    import socket as _sock
                    import sys as _sys
                    import time as _time

                    _cooldown = home / ".iai-mcp" / ".capture-state" / f"{session_id}.refresh-cooldown"
                    _COOLDOWN_SEC = 600
                    _skip_rpc = False
                    try:
                        if (_time.time() - _cooldown.stat().st_mtime) < _COOLDOWN_SEC:
                            _skip_rpc = True
                    except OSError:
                        pass
                    if _skip_rpc:
                        raise SystemExit(0)

                    _MAX_REPLY = 2 * 1024 * 1024
                    _replied = False
                    _conn = None
                    try:
                        _conn = _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM)
                        _conn.settimeout(3.0)
                        _conn.connect(sock_path)
                        req_bytes = (
                            json.dumps({
                                "jsonrpc": "2.0",
                                "id": 1,
                                "method": "session_refresh_if_stale",
                                "params": {"watermark": wm, "session_id": session_id},
                            }) + "\n"
                        ).encode("utf-8")
                        _conn.sendall(req_bytes)

                        buf = b""
                        while len(buf) < _MAX_REPLY:
                            try:
                                chunk = _conn.recv(16384)
                            except Exception:
                                break
                            if not chunk:
                                break
                            buf += chunk
                            if b"\n" in buf:
                                break

                        nl_pos = buf.find(b"\n")
                        frame = buf[:nl_pos] if nl_pos >= 0 else buf
                        if frame:
                            _replied = True
                            try:
                                resp_obj = json.loads(frame.decode("utf-8"))
                                result_obj = resp_obj.get("result") or {}
                                rendered = result_obj.get("rendered") or ""
                                new_max_ts = result_obj.get("new_max_ts") or ""
                                caught_up = result_obj.get("caught_up") is True
                                if rendered:
                                    payload = {
                                        "hookSpecificOutput": {
                                            "hookEventName": "UserPromptSubmit",
                                            "additionalContext": rendered,
                                        }
                                    }
                                    _sys.stdout.write(
                                        json.dumps(payload, ensure_ascii=False)
                                    )
                                if caught_up and new_max_ts:
                                    if _gate_utc_iso(new_max_ts) > _gate_utc_iso(wm):
                                        _gate_write_watermark(session_id, new_max_ts)
                                    _gate_write_fingerprint(session_id, live_size)
                            except Exception:
                                pass
                    except Exception:
                        pass
                    finally:
                        if _conn is not None:
                            try:
                                _conn.close()
                            except Exception:
                                pass
                        try:
                            if _replied:
                                _cooldown.unlink(missing_ok=True)
                            else:
                                _cooldown.parent.mkdir(parents=True, exist_ok=True)
                                _cooldown.touch()
                        except OSError:
                            pass
except Exception:
    pass
'

if command -v timeout >/dev/null 2>&1; then
  timeout 5 python3 -I -X utf8 -c "$PY_SCRIPT" "$session_id" "$transcript_path" "$_payload_tmp" "$prompt_id" 2>/dev/null
elif command -v gtimeout >/dev/null 2>&1; then
  gtimeout 5 python3 -I -X utf8 -c "$PY_SCRIPT" "$session_id" "$transcript_path" "$_payload_tmp" "$prompt_id" 2>/dev/null
else
  python3 -I -X utf8 -c "$PY_SCRIPT" "$session_id" "$transcript_path" "$_payload_tmp" "$prompt_id" 2>/dev/null
fi
rc=$?

echo "$ts session=$session_id rc=$rc channel=$channel" >> "$log" 2>/dev/null

exit 0

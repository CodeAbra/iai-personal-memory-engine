#!/bin/sh

set -u

if [ -n "${PYTHONPATH:-}" ]; then
  PYTHONPATH=$(printf '%s\n' "$PYTHONPATH" | LC_ALL=C tr ':' '\n' | LC_ALL=C sed -n '/^\//p' | paste -s -d: -)
fi
input=$(cat 2>/dev/null || true)

extract() {
  key=$1
  if command -v jq >/dev/null 2>&1; then
    printf '%s' "$input" | jq -r ".${key} // empty" 2>/dev/null
  else
    printf '%s' "$input" | python3 -I -X utf8 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    print(d.get('${key}', '') or '')
except Exception:
    print('')
" 2>/dev/null
  fi
}

session_id=$(extract "session_id")
transcript_path=$(extract "transcript_path")
cwd=$(extract "cwd")

mkdir -p "$HOME/.iai-mcp/logs" 2>/dev/null || true
log="$HOME/.iai-mcp/logs/capture-$(date -u +%Y-%m-%d).log"
ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
channel="settings"
[ -n "${CLAUDE_PLUGIN_ROOT:-}" ] && channel="plugin"

STOP_HOOK_FAILURE_MARKER_MAX_LINES=2000

write_hook_failure_marker() {
  marker_dir="$HOME/.iai-mcp/.capture-state"
  mkdir -p "$marker_dir" 2>/dev/null || true
  marker_file="$marker_dir/.stop-hook-failures.jsonl"
  safe_session_id="$session_id"
  case "$safe_session_id" in
    ""|*[!A-Za-z0-9._-]*) safe_session_id="invalid" ;;
  esac
  printf '{"ts":"%s","session_id":"%s","rc":"%s","channel":"%s"}\n' \
    "$ts" "$safe_session_id" "$1" "$channel" \
    >> "$marker_file" 2>/dev/null || true
  line_count=$(wc -l < "$marker_file" 2>/dev/null | tr -d ' ')
  line_count=${line_count:-0}
  if [ "$line_count" -gt "$STOP_HOOK_FAILURE_MARKER_MAX_LINES" ] 2>/dev/null; then
    tail -n "$STOP_HOOK_FAILURE_MARKER_MAX_LINES" "$marker_file" \
      > "$marker_file.tmp$$" 2>/dev/null \
      && mv "$marker_file.tmp$$" "$marker_file" 2>/dev/null
    rm -f "$marker_file.tmp$$" 2>/dev/null
  fi
}

claude_root="$HOME/.claude"
claude_config_dir="${CLAUDE_CONFIG_DIR:-}"
if [ -n "$claude_config_dir" ] && [ "$claude_config_dir" != "$claude_root" ]; then
  config_dir_ok=1
  case "$claude_config_dir" in
    /*) : ;;
    *) config_dir_ok=0 ;;
  esac
  case "$claude_config_dir" in
    *[!A-Za-z0-9._/\ -]*) config_dir_ok=0 ;;
  esac
  case "/$claude_config_dir/" in
    */../*) config_dir_ok=0 ;;
  esac
  if [ "$config_dir_ok" -eq 1 ] && [ -d "$claude_config_dir" ]; then
    claude_root="$claude_config_dir"
  else
    echo "$ts config-dir-refused channel=$channel" >> "$log" 2>/dev/null
  fi
fi

if [ -z "$transcript_path" ] && [ -n "$session_id" ]; then
  projects_dir="$claude_root/projects"
  if [ -d "$projects_dir" ]; then
    for d in "$projects_dir"/*/; do
      candidate="${d}${session_id}.jsonl"
      if [ -f "$candidate" ]; then
        transcript_path="$candidate"
        break
      fi
    done
  fi
fi

{
  echo "---"
  echo "$ts session=$session_id cwd=$cwd transcript=$transcript_path channel=$channel"
} >> "$log" 2>/dev/null

if [ -z "$transcript_path" ] || [ ! -f "$transcript_path" ]; then
  echo "$ts skipped: no transcript found channel=$channel" >> "$log" 2>/dev/null
  exit 0
fi

cli_cache="$HOME/.iai-mcp/.cli-path"
iai_cli=""
if [ -n "${IAI_MCP_SESSION_CAPTURE_CLI:-}" ] && [ -x "$IAI_MCP_SESSION_CAPTURE_CLI" ]; then
  iai_cli="$IAI_MCP_SESSION_CAPTURE_CLI"
fi
if [ -z "$iai_cli" ] && [ -f "$cli_cache" ]; then
  cached=$(cat "$cli_cache" 2>/dev/null || true)
  [ -x "$cached" ] && iai_cli="$cached"
fi
if [ -z "$iai_cli" ]; then
  resolved=$(command -v iai-mcp 2>/dev/null || true)
  if [ -n "$resolved" ] && [ -x "$resolved" ]; then
    iai_cli="$resolved"
    printf '%s' "$iai_cli" > "$cli_cache" 2>/dev/null || true
  fi
fi
if [ -z "$iai_cli" ]; then
  for candidate in \
    "$HOME/.pyenv/shims/iai-mcp" \
    "$HOME/.local/bin/iai-mcp" \
    "$HOME/.local/pipx/venvs/iai-mcp/bin/iai-mcp" \
    "/opt/homebrew/bin/iai-mcp" \
    "$HOME/IAI-MCP/.venv/bin/iai-mcp" \
    "/usr/local/bin/iai-mcp"
  do
    if [ -x "$candidate" ]; then
      iai_cli="$candidate"
      printf '%s' "$iai_cli" > "$cli_cache" 2>/dev/null || true
      break
    fi
  done
fi

if [ -z "$iai_cli" ]; then
  echo "$ts skipped: iai-mcp CLI not found channel=$channel" >> "$log" 2>/dev/null
  write_hook_failure_marker "cli-not-found"
  exit 0
fi

if command -v timeout >/dev/null 2>&1; then
  result=$(timeout 30 "$iai_cli" capture-turn-deferred \
    --session-id "$session_id" \
    --transcript-path "$transcript_path" \
    --max-turns-per-call 1000 2>&1)
elif command -v gtimeout >/dev/null 2>&1; then
  result=$(gtimeout 30 "$iai_cli" capture-turn-deferred \
    --session-id "$session_id" \
    --transcript-path "$transcript_path" \
    --max-turns-per-call 1000 2>&1)
else
  result=$("$iai_cli" capture-turn-deferred \
    --session-id "$session_id" \
    --transcript-path "$transcript_path" \
    --max-turns-per-call 1000 2>&1)
fi
rc=$?

if [ -n "$session_id" ]; then
  live_file="$HOME/.iai-mcp/.deferred-captures/${session_id}.live.jsonl"
  if [ -f "$live_file" ]; then
    mv "$live_file" "$HOME/.iai-mcp/.deferred-captures/${session_id}.live-$(date +%s)-$$.jsonl" 2>/dev/null || true
  fi
fi

{
  echo "$ts rc=$rc channel=$channel result=$result"
} >> "$log" 2>/dev/null

[ "$rc" != "0" ] && write_hook_failure_marker "$rc"

exit 0

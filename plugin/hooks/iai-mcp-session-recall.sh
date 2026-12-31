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
source_evt=$(extract "source")

# Sanitizer + store-root resolution MUST stay byte-identical to the consumer's
# (iai-mcp-per-turn-recall.sh) -- hand-synced, no shared lib.
marker_root="${IAI_MCP_STORE:-${IAI_MCP_ROOT:-$HOME/.iai-mcp}}"
sid_safe=$(printf '%s' "$session_id" | tr -cd 'A-Za-z0-9_-' | cut -c1-64)
if [ "$source_evt" = "clear" ] && [ -n "$sid_safe" ]; then
  mkdir -p "$marker_root" 2>/dev/null || true
  : > "$marker_root/.session-clear-continuation.$sid_safe" 2>/dev/null || true
  chmod 600 "$marker_root/.session-clear-continuation.$sid_safe" 2>/dev/null || true
fi

# Mirrors daemon_state.RUNNING_AGENT_TTL_HOURS (6h = 21600s); hardcoded, never shelled out to
# python -- keep this value in sync by hand.
RUNNING_AGENT_TTL_SEC="${IAI_MCP_RUNNING_AGENT_TTL_SEC:-21600}"

emit_continuity_agent_block() {
  cont_path="$HOME/.iai-mcp/.session-continuity.cached.md"
  [ -f "$cont_path" ] || return 0
  cont_mtime=$(stat -c %Y "$cont_path" 2>/dev/null || stat -f %m "$cont_path" 2>/dev/null || echo 0)
  [ "$cont_mtime" -gt 0 ] || return 0
  cont_age=$(( $(date +%s) - cont_mtime ))
  [ "$cont_age" -le "$RUNNING_AGENT_TTL_SEC" ] || return 0
  cont_block=$(sed -n '/<iai-mcp-agent-registry>/,/<\/iai-mcp-agent-registry>/p' "$cont_path" | sed '1d;$d')
  [ -n "$cont_block" ] || return 0
  printf '\n<iai-mcp-agent-registry>\n%s\n</iai-mcp-agent-registry>\n' "$cont_block"
}

mkdir -p "$HOME/.iai-mcp/logs" 2>/dev/null || true
log="$HOME/.iai-mcp/logs/recall-$(date -u +%Y-%m-%d).log"
ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
channel="settings"
[ -n "${CLAUDE_PLUGIN_ROOT:-}" ] && channel="plugin"
{
  echo "---"
  echo "$ts session=$session_id source=$source_evt channel=$channel"
} >> "$log" 2>/dev/null

stale_marker="[iai-mcp memory: STALE]"
stale_suffix=$(printf '\n\n%s' "$stale_marker")
cache_head_cap=$((10000 - ${#stale_suffix}))
unavailable_marker="[iai-mcp memory: UNAVAILABLE]"

store_root="${IAI_MCP_STORE:-$HOME/.iai-mcp}"
live_watermark_path="$store_root/hippo/.max-created-at"

wake_depth_sidecar_path="$HOME/.iai-mcp/.session-wake-depth"

cache_path="$HOME/.iai-mcp/.session-start-payload.cached.md"
stale_cache_fallback=""
if [ -s "$cache_path" ]; then
  cache_mtime=$(stat -c %Y "$cache_path" 2>/dev/null || stat -f %m "$cache_path" 2>/dev/null || echo 0)
  if [ "$cache_mtime" -eq 0 ]; then
    echo "$ts cache-error stat-failed channel=$channel" >> "$log" 2>/dev/null
  else
    now_epoch=$(date +%s)
    age=$(( now_epoch - cache_mtime ))
    cache_out=$(head -c "$cache_head_cap" "$cache_path" 2>/dev/null || true)
    if [ -n "$cache_out" ]; then
      embedded_wm=$(printf '%s\n' "$cache_out" | sed -n '1{/^<!-- iai-mcp:source_watermark=.* -->$/{s/^<!-- iai-mcp:source_watermark=\(.*\) -->$/\1/p;};}')
      live_wm=""
      [ -f "$live_watermark_path" ] && live_wm=$(cat "$live_watermark_path" 2>/dev/null || true)
      is_stale=false
      if [ -n "$embedded_wm" ] && [ -n "$live_wm" ]; then
        embedded_prefix=$(printf '%s' "$embedded_wm" | cut -c1-13)
        live_prefix=$(printf '%s' "$live_wm" | cut -c1-13)
        [ "$embedded_prefix" != "$live_prefix" ] && is_stale=true
      fi
      embedded_wd=$(printf '%s\n' "$cache_out" | sed -n '2{/^<!-- iai-mcp:wake_depth=.* -->$/{s/^<!-- iai-mcp:wake_depth=\(.*\) -->$/\1/p;};}')
      live_wd=""
      [ -f "$wake_depth_sidecar_path" ] && live_wd=$(cat "$wake_depth_sidecar_path" 2>/dev/null || true)
      wake_depth_stale=false
      if [ -n "$embedded_wd" ] && [ -n "$live_wd" ] && [ "$embedded_wd" != "$live_wd" ]; then
        wake_depth_stale=true
      fi
      if [ "$wake_depth_stale" = true ]; then
        stale_cache_fallback=$(printf '%s%s' "$cache_out" "$stale_suffix")
        echo "$ts cache-hit age=${age}s bytes=${#cache_out} stale=$is_stale wake_depth_stale=true channel=$channel" >> "$log" 2>/dev/null
      else
        if [ "$is_stale" = true ]; then
          printf '%s%s' "$cache_out" "$stale_suffix"
        else
          printf '%s' "$cache_out"
        fi
        emit_continuity_agent_block
        echo "$ts cache-hit age=${age}s bytes=${#cache_out} stale=$is_stale wake_depth_stale=false channel=$channel" >> "$log" 2>/dev/null
        exit 0
      fi
    else
      echo "$ts cache-miss empty (file existed but read returned 0 bytes) channel=$channel" >> "$log" 2>/dev/null
    fi
  fi
elif [ -e "$cache_path" ]; then
  echo "$ts cache-miss empty (zero-byte file) channel=$channel" >> "$log" 2>/dev/null
else
  echo "$ts cache-miss absent channel=$channel" >> "$log" 2>/dev/null
fi

cli_cache="$HOME/.iai-mcp/.cli-path"
iai_cli=""
if [ -n "${IAI_MCP_SESSION_RECALL_CLI:-}" ] && [ -x "$IAI_MCP_SESSION_RECALL_CLI" ]; then
  iai_cli="$IAI_MCP_SESSION_RECALL_CLI"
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
  if [ -n "$stale_cache_fallback" ]; then
    printf '%s' "$stale_cache_fallback"
    emit_continuity_agent_block
    echo "$ts skipped: iai-mcp CLI not found, served-stale-cache channel=$channel" >> "$log" 2>/dev/null
  else
    echo "$ts skipped: iai-mcp CLI not found channel=$channel" >> "$log" 2>/dev/null
  fi
  exit 0
fi

hook_timeout="${IAI_MCP_RECALL_HOOK_TIMEOUT:-10}"
if command -v timeout >/dev/null 2>&1; then
  out=$(timeout "$hook_timeout" "$iai_cli" session-start --session-id "$session_id" 2>>"$log")
  rc=$?
elif command -v gtimeout >/dev/null 2>&1; then
  out=$(gtimeout "$hook_timeout" "$iai_cli" session-start --session-id "$session_id" 2>>"$log")
  rc=$?
else
  tmp_out=$(mktemp 2>/dev/null || echo "/tmp/iai-mcp-recall-$$.out")
  "$iai_cli" session-start --session-id "$session_id" >"$tmp_out" 2>>"$log" &
  cli_pid=$!
  killed=0
  i=0
  max_iter=$((hook_timeout * 10))
  while [ "$i" -lt "$max_iter" ]; do
    if ! kill -0 "$cli_pid" 2>/dev/null; then break; fi
    sleep 0.1
    i=$((i + 1))
  done
  if kill -0 "$cli_pid" 2>/dev/null; then
    kill -TERM "$cli_pid" 2>/dev/null
    sleep 0.2
    kill -KILL "$cli_pid" 2>/dev/null
    killed=1
  fi
  wait "$cli_pid" 2>/dev/null
  rc=$?
  if [ "$killed" -eq 1 ]; then
    rc=124
    out=""
  else
    out=$(cat "$tmp_out" 2>/dev/null || true)
  fi
  rm -f "$tmp_out" 2>/dev/null || true
fi

if [ -n "$stale_cache_fallback" ] && { [ "$rc" -ne 0 ] || [ -z "$out" ] || [ "$out" = "$unavailable_marker" ]; }; then
  printf '%s' "$stale_cache_fallback"
  echo "$ts wake-depth-fallthrough cli-unavailable served-stale-cache channel=$channel" >> "$log" 2>/dev/null
elif [ "$rc" -eq 0 ]; then
  printf '%s' "$out"
fi
emit_continuity_agent_block
{
  echo "$ts rc=$rc bytes=${#out} channel=$channel"
} >> "$log" 2>/dev/null
exit 0

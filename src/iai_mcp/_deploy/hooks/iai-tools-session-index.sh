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

dir_mtime() {
  m=""
  if command -v stat >/dev/null 2>&1; then
    m=$(stat -f %m "$1" 2>/dev/null || stat -c %Y "$1" 2>/dev/null || true)
    case "$m" in ''|*[!0-9]*) m="" ;; esac
  fi
  if [ -z "$m" ]; then
    m=$(python3 -I -X utf8 -c "
import os, sys
try:
    print(int(os.stat(sys.argv[1]).st_mtime))
except Exception:
    pass
" "$1" 2>/dev/null || true)
    case "$m" in ''|*[!0-9]*) m="" ;; esac
  fi
  printf '%s' "$m"
}

project_dir=$(extract "cwd")
[ -n "$project_dir" ] || project_dir="$PWD"
[ -d "$project_dir" ] || exit 0

mkdir -p "$HOME/.iai-mcp/logs" 2>/dev/null || true
log="$HOME/.iai-mcp/logs/tools-index-$(date -u +%Y-%m-%d).log"
ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)

[ "$project_dir" = "$HOME" ] && { echo "$ts skipped: home dir not indexed dir=$project_dir" >> "$log" 2>/dev/null; exit 0; }

hook_timeout="${IAI_MCP_TOOLS_INDEX_HOOK_TIMEOUT:-20}"

watermark_dir="$HOME/.iai-mcp/tools/.watermarks"
mkdir -p "$watermark_dir" 2>/dev/null || true
path_hash=$(printf '%s' "$project_dir" | cksum | cut -d' ' -f1)
watermark_file="$watermark_dir/$path_hash"

signature=""
if command -v git >/dev/null 2>&1 && git -C "$project_dir" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  head_sha=$(git -C "$project_dir" rev-parse HEAD 2>/dev/null || true)
  dirty_hash=$(git -C "$project_dir" status --porcelain 2>/dev/null | cksum | cut -d' ' -f1)
  signature="git:${head_sha}:${dirty_hash}"
else
  signature="nogit:$(
    {
      find "$project_dir" -maxdepth 1 2>/dev/null | sort
      find "$project_dir" -maxdepth 1 -type f 2>/dev/null | sort | xargs -I{} cksum "{}" 2>/dev/null
    } | cksum | cut -d' ' -f1
  )"
fi

lock_dir="$watermark_file.lock"
lock_age_limit=$((hook_timeout * 2))
have_lock=0
if mkdir "$lock_dir" 2>/dev/null; then
  have_lock=1
elif [ -d "$lock_dir" ]; then
  lock_mtime=$(dir_mtime "$lock_dir")
  now_ts_lock=$(date -u +%s)
  if [ -n "$lock_mtime" ] && [ $((now_ts_lock - lock_mtime)) -gt "$lock_age_limit" ]; then
    steal_tmp="$lock_dir.stale.$$"
    rm -rf "$steal_tmp" 2>/dev/null || true
    if mv "$lock_dir" "$steal_tmp" 2>/dev/null; then
      rm -rf "$steal_tmp" 2>/dev/null || true
      mkdir "$lock_dir" 2>/dev/null && have_lock=1
    fi
  fi
fi
if [ "$have_lock" -ne 1 ]; then
  echo "$ts skipped: lock held by concurrent session dir=$project_dir" >> "$log" 2>/dev/null
  exit 0
fi
nonce="$$-$(date -u +%s%N 2>/dev/null || date -u +%s)"
trap 'owner=$(cat "$lock_dir/owner" 2>/dev/null || true); if [ "$owner" = "$nonce" ]; then rm -rf "$lock_dir" 2>/dev/null || true; fi' EXIT INT TERM
printf '%s' "$nonce" > "$lock_dir/owner" 2>/dev/null || true
owner_check=$(cat "$lock_dir/owner" 2>/dev/null || true)
if [ "$owner_check" != "$nonce" ]; then
  if [ -z "$owner_check" ]; then
    rm -rf "$lock_dir" 2>/dev/null || true
  fi
  echo "$ts skipped: lock unstampable dir=$project_dir" >> "$log" 2>/dev/null
  exit 0
fi

if [ -n "$signature" ] && [ -f "$watermark_file" ]; then
  prior=$(cat "$watermark_file" 2>/dev/null || true)
  if [ "$prior" = "$signature" ]; then
    echo "$ts skipped: unchanged (freshness gate) dir=$project_dir" >> "$log" 2>/dev/null
    exit 0
  fi
fi

attempt_file="$watermark_dir/$path_hash.attempted"
attempt_ts_file="$watermark_dir/$path_hash.attempted-ts"
backoff_seconds="${IAI_MCP_TOOLS_INDEX_BACKOFF_SECONDS:-3600}"
if [ -n "$signature" ] && [ -f "$attempt_file" ]; then
  attempt_sig=$(cat "$attempt_file" 2>/dev/null || true)
  if [ "$attempt_sig" = "$signature" ]; then
    attempt_ts=$(cat "$attempt_ts_file" 2>/dev/null || true)
    case "$attempt_ts" in ''|*[!0-9]*) attempt_ts=0 ;; esac
    now_ts=$(date -u +%s)
    elapsed=$((now_ts - attempt_ts))
    if [ "$elapsed" -lt "$backoff_seconds" ]; then
      echo "$ts skipped: backoff after prior timeout (${elapsed}s<${backoff_seconds}s) dir=$project_dir" >> "$log" 2>/dev/null
      exit 0
    fi
  fi
fi

cli_cache="$HOME/.iai-mcp/.tools-cli-path"
tools_cli=""
if [ -n "${IAI_MCP_TOOLS_INDEX_CLI:-}" ] && [ -x "$IAI_MCP_TOOLS_INDEX_CLI" ]; then
  tools_cli="$IAI_MCP_TOOLS_INDEX_CLI"
fi
if [ -z "$tools_cli" ] && [ -f "$cli_cache" ]; then
  cached=$(cat "$cli_cache" 2>/dev/null || true)
  [ -x "$cached" ] && tools_cli="$cached"
fi
if [ -z "$tools_cli" ]; then
  resolved=$(command -v iai-tools 2>/dev/null || true)
  if [ -n "$resolved" ] && [ -x "$resolved" ]; then
    tools_cli="$resolved"
    printf '%s' "$tools_cli" > "$cli_cache" 2>/dev/null || true
  fi
fi
if [ -z "$tools_cli" ]; then
  for candidate in \
    "$HOME/.pyenv/shims/iai-tools" \
    "$HOME/.local/bin/iai-tools" \
    "$HOME/.local/pipx/venvs/iai-mcp/bin/iai-tools" \
    "/opt/homebrew/bin/iai-tools" \
    "/usr/local/bin/iai-tools"
  do
    if [ -x "$candidate" ]; then
      tools_cli="$candidate"
      printf '%s' "$tools_cli" > "$cli_cache" 2>/dev/null || true
      break
    fi
  done
fi
if [ -z "$tools_cli" ]; then
  echo "$ts skipped: iai-tools CLI not found dir=$project_dir" >> "$log" 2>/dev/null
  exit 0
fi

set -- "$tools_cli" index "$project_dir"
if command -v timeout >/dev/null 2>&1; then
  timeout "$hook_timeout" "$@" >>"$log" 2>>"$log"
  rc=$?
elif command -v gtimeout >/dev/null 2>&1; then
  gtimeout "$hook_timeout" "$@" >>"$log" 2>>"$log"
  rc=$?
else
  "$@" >>"$log" 2>>"$log" &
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
  [ "$killed" -eq 1 ] && rc=124
fi

if [ "$rc" -eq 0 ] && [ -n "$signature" ]; then
  printf '%s' "$signature" > "$watermark_file" 2>/dev/null || true
  rm -f "$attempt_file" "$attempt_ts_file" 2>/dev/null || true
elif [ "$rc" -ne 0 ] && [ -n "$signature" ]; then
  printf '%s' "$signature" > "$attempt_file" 2>/dev/null || true
  date -u +%s > "$attempt_ts_file" 2>/dev/null || true
fi
echo "$ts rc=$rc dir=$project_dir" >> "$log" 2>/dev/null
exit 0

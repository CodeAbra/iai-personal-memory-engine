#!/bin/sh

set -u

if [ -n "${PYTHONPATH:-}" ]; then
  PYTHONPATH=$(printf '%s\n' "$PYTHONPATH" | LC_ALL=C tr ':' '\n' | LC_ALL=C sed -n '/^\//p' | paste -s -d: -)
fi

source_hook="${1:-}"
input=$(cat 2>/dev/null || true)

[ -n "$source_hook" ] || exit 0

cli_cache="$HOME/.iai-mcp/.tools-cli-path"
tools_cli=""
if [ -n "${IAI_MCP_SESSION_CAPTURE_CLI:-}" ] && [ -x "$IAI_MCP_SESSION_CAPTURE_CLI" ]; then
  tools_cli="$IAI_MCP_SESSION_CAPTURE_CLI"
fi
if [ -z "$tools_cli" ] && [ -f "$cli_cache" ]; then
  cached=$(cat "$cli_cache" 2>/dev/null || true)
  [ -x "$cached" ] && tools_cli="$cached"
fi
if [ -z "$tools_cli" ]; then
  resolved=$(command -v iai-tools 2>/dev/null || true)
  if [ -n "$resolved" ] && [ -x "$resolved" ]; then
    tools_cli="$resolved"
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
      break
    fi
  done
fi
[ -n "$tools_cli" ] || exit 0

hook_timeout="${IAI_MCP_SESSION_CAPTURE_HOOK_TIMEOUT:-5}"

set -- "$tools_cli" capture --source-hook "$source_hook"
if command -v timeout >/dev/null 2>&1; then
  printf '%s' "$input" | timeout "$hook_timeout" "$@" >/dev/null 2>&1
elif command -v gtimeout >/dev/null 2>&1; then
  printf '%s' "$input" | gtimeout "$hook_timeout" "$@" >/dev/null 2>&1
else
  printf '%s' "$input" | "$@" >/dev/null 2>&1 &
  cli_pid=$!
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
  fi
  wait "$cli_pid" 2>/dev/null
fi

exit 0

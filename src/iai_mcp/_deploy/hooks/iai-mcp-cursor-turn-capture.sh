#!/usr/bin/env bash
set -u
here="$(cd "$(dirname "$0")" 2>/dev/null && pwd)"
core="$here/iai-mcp-turn-capture.sh"
if [ -z "$here" ] || [ ! -f "$core" ]; then
  cat >/dev/null 2>&1 || true
  exit 0
fi
IAI_MCP_TURN_INJECT_DISABLED=1 bash "$core" >/dev/null 2>&1 || true
exit 0

#!/usr/bin/env bash
# Fail-safe: any error degrades to empty stdout + exit 0 — a hook must never break a session.
set -u
input=$(cat 2>/dev/null || true)
core="$(cd "$(dirname "$0")" 2>/dev/null && pwd)/iai-mcp-session-recall.sh"
[ -f "$core" ] || exit 0
out=$(printf '%s' "$input" | bash "$core" 2>/dev/null || true)
[ -n "$out" ] || exit 0
printf '%s' "$out" | python3 -I -X utf8 -c '
import json, sys
text = sys.stdin.read()
if text.strip():
    print(json.dumps({"additional_context": text}))
' 2>/dev/null || true
exit 0

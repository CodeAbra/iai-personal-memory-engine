#!/usr/bin/env bash
# Fail-open by design: any internal error in this script (jq missing, malformed payload) must
# NOT silently block the world -- we exit 0 with no output and the tool call proceeds normally.

input=$(cat 2>/dev/null || true)

tool=$(printf '%s' "$input" | jq -r '.tool_name // ""' 2>/dev/null || echo "")

emit_deny() {
  local reason="$1"
  jq -n --arg r "$reason" '{
    hookSpecificOutput: {
      hookEventName: "PreToolUse",
      permissionDecision: "deny",
      permissionDecisionReason: $r
    }
  }' 2>/dev/null
  exit 0
}

# Unresolvable -> empty string, caller must fail open (no rewrite).
resolve_tools_cli() {
  local cli=""
  if [ -n "${IAI_TOOLS_RUN_CLI:-}" ] && [ -x "${IAI_TOOLS_RUN_CLI:-}" ]; then
    printf '%s' "$IAI_TOOLS_RUN_CLI"
    return 0
  fi
  local cache="$HOME/.iai-mcp/.tools-cli-path"
  if [ -f "$cache" ]; then
    local cached
    cached=$(cat "$cache" 2>/dev/null || true)
    if [ -n "$cached" ] && [ -x "$cached" ]; then
      printf '%s' "$cached"
      return 0
    fi
  fi
  local resolved
  resolved=$(command -v iai-tools 2>/dev/null || true)
  if [ -n "$resolved" ] && [ -x "$resolved" ]; then
    printf '%s' "$resolved"
    return 0
  fi
  local candidate
  for candidate in \
    "$HOME/.pyenv/shims/iai-tools" \
    "$HOME/.local/bin/iai-tools" \
    "$HOME/.local/pipx/venvs/iai-mcp/bin/iai-tools" \
    "/opt/homebrew/bin/iai-tools" \
    "/usr/local/bin/iai-tools"
  do
    if [ -x "$candidate" ]; then
      printf '%s' "$candidate"
      return 0
    fi
  done
  printf ''
}

# Must never block or fail the rewrite: every failure is swallowed.
append_savings_log() {
  local cmd_class="$1"
  local root="${IAI_TOOLS_ROOT:-$HOME/.iai-tools}"
  mkdir -p "$root" 2>/dev/null || true
  local line
  line=$(jq -nc --arg ts "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --arg cls "$cmd_class" \
    '{ts: $ts, cmd_class: $cls}' 2>/dev/null)
  if [ -n "$line" ]; then
    printf '%s\n' "$line" >> "$root/tools-savings.jsonl" 2>/dev/null || true
  fi
}

emit_redirect() {
  local original="$1" cli="$2"
  jq -n --arg cmd "$cli run -- $original" '{
    hookSpecificOutput: {
      hookEventName: "PreToolUse",
      permissionDecision: "allow",
      updatedInput: { command: $cmd }
    }
  }' 2>/dev/null
}

case "$tool" in
  Grep|Glob)
    emit_deny "BLOCKED (iai-tools-enforce): $tool forbidden -- use mcp__iai-tools__code_search / mcp__iai-tools__execute instead"
    ;;
  Bash)
    cmd=$(printf '%s' "$input" | jq -r '.tool_input.command // ""' 2>/dev/null || echo "")

    sep=$'[;|&(`\n]'
    cmdpos="(^|${sep})[[:space:]]*"
    rtkpos="${cmdpos}rtk[[:space:]]+"

    if [[ "$cmd" =~ ${cmdpos}(grep|rg|ripgrep|find|fd)([[:space:]]|$) ]] \
       || [[ "$cmd" =~ ${rtkpos}(grep|rg|ripgrep|find|fd)([[:space:]]|$) ]]; then
      emit_deny "BLOCKED (iai-tools-enforce): grep/rg/ripgrep/find/fd in Bash forbidden -- use mcp__iai-tools__code_search / mcp__iai-tools__execute instead"
    fi

    if { [[ "$cmd" =~ ${cmdpos}(cat|head|tail)([[:space:]]|$) ]] \
         || [[ "$cmd" =~ ${rtkpos}(cat|head|tail)([[:space:]]|$) ]]; } \
       && [[ "$cmd" != *">"* ]]; then
      emit_deny "BLOCKED (iai-tools-enforce): bulk cat/head/tail floods context -- use the Read tool for a single known file, or mcp__iai-tools__execute for command output"
    fi

    if [[ "$cmd" =~ ${rtkpos}read([[:space:]]|$) ]] \
       && [[ "$cmd" != *">"* ]]; then
      emit_deny "BLOCKED (iai-tools-enforce): bulk cat/head/tail floods context -- use the Read tool for a single known file, or mcp__iai-tools__execute for command output"
    fi

    if [[ "$cmd" =~ ${cmdpos}gh[[:space:]]+(pr|issue|repo|run|release)[[:space:]]+(view|list|show|diff|log)([[:space:]]|$) ]] \
       || [[ "$cmd" =~ ${rtkpos}gh[[:space:]]+(pr|issue|repo|run|release)[[:space:]]+(view|list|show|diff|log)([[:space:]]|$) ]]; then
      emit_deny "BLOCKED (iai-tools-enforce): raw gh read floods context -- use mcp__iai-tools__execute or mcp__iai-tools__batch_execute to keep the output bounded"
    fi
    if { [[ "$cmd" =~ ${cmdpos}gh[[:space:]]+api([[:space:]]|$) ]] \
         || [[ "$cmd" =~ ${rtkpos}gh[[:space:]]+api([[:space:]]|$) ]]; } \
       && ! [[ "$cmd" =~ (^|[[:space:]])(-X|--method)([[:space:]]|$) ]]; then
      emit_deny "BLOCKED (iai-tools-enforce): raw gh read floods context -- use mcp__iai-tools__execute or mcp__iai-tools__batch_execute to keep the output bounded"
    fi

    noisy_pattern='(curl|wget|gradle|gradlew|\.\/gradlew|mvn|mvnw|\.\/mvnw|sbt)'
    if [[ "$cmd" =~ ${cmdpos}${noisy_pattern}([[:space:]]|$) ]] \
       || [[ "$cmd" =~ ${rtkpos}${noisy_pattern}([[:space:]]|$) ]]; then
      noisy_class="${BASH_REMATCH[2]:-noisy}"
      version_probe=0
      [[ "$cmd" =~ (^|[[:space:]])--version([[:space:]]|$) ]] && version_probe=1

      if [ "$version_probe" -eq 0 ] \
         && [[ "$cmd" != *'|'* ]] && [[ "$cmd" != *'>'* ]] && [[ "$cmd" != *'<'* ]] \
         && [[ "$cmd" != *'&&'* ]] && [[ "$cmd" != *';'* ]] && [[ "$cmd" != *'`'* ]] \
         && [[ "$cmd" != *'('* ]] && [[ "$cmd" != *$'\n'* ]]; then
        redirect_cmd="$cmd"
        [[ "$cmd" =~ ^[[:space:]]*rtk[[:space:]]+(.*)$ ]] && redirect_cmd="${BASH_REMATCH[1]}"
        tools_cli=$(resolve_tools_cli)
        if [ -n "$tools_cli" ]; then
          emit_redirect "$redirect_cmd" "$tools_cli"
          append_savings_log "$noisy_class"
          exit 0
        fi
      fi
    fi
    ;;
esac

exit 0

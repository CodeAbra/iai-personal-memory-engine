#!/usr/bin/env bash

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '   \033[0;32m✓\033[0m %s\n' "$*"; }
warn() { printf '   \033[0;33m!\033[0m %s\n' "$*"; }

PURGE_STATE=0
PURGE_DATA=0
for arg in "$@"; do
    case "${arg}" in
        --purge-state) PURGE_STATE=1 ;;
        --purge-data)  PURGE_DATA=1 ;;
        -h|--help)
            sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            warn "unknown flag '${arg}' (ignored — expected --purge-state, --purge-data, --help)"
            ;;
    esac
done

step "iai-mcp uninstall"
if [[ "${PURGE_DATA}" == "1" ]]; then
    warn "--purge-data deletes the pre-Hippo store ~/.iai-mcp/lancedb; memories in ~/.iai-mcp/hippo are kept"
fi

LA_PATH="${HOME}/Library/LaunchAgents/com.iai-mcp.daemon.plist"

step "launchctl unload"
if [[ "$(uname)" != "Darwin" ]]; then
    warn "non-Darwin OS — skipping launchctl unload"
elif [[ "${DRY_RUN:-0}" == "1" ]]; then
    ok "DRY_RUN=1 — skipping launchctl unload (test mode)"
else
    if [ -f "${LA_PATH}" ]; then
        if launchctl unload -w "${LA_PATH}" 2>/dev/null; then
            ok "LaunchAgent unloaded"
        else
            ok "LaunchAgent was not registered (already clean)"
        fi
    else
        ok "no LaunchAgent plist at ${LA_PATH} (already clean)"
    fi
fi

step "remove plist"
if [[ "$(uname)" != "Darwin" ]]; then
    warn "non-Darwin OS — skipping plist removal"
elif [[ "${DRY_RUN:-0}" == "1" ]]; then
    ok "DRY_RUN=1 — skipping rm of ${LA_PATH} (test mode)"
else
    rm -f "${LA_PATH}"
    ok "${LA_PATH} removed (or never existed)"
fi

step "kill lingering daemon"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    ok "DRY_RUN=1 — skipping pgrep + kill (test mode)"
else
    pids="$(pgrep -f "iai_mcp\.daemon" 2>/dev/null || true)"
    if [[ -n "${pids}" ]]; then
        warn "found pids: ${pids}"
        for pid in ${pids}; do
            if ps -p "${pid}" -o command= 2>/dev/null | grep -q "iai_mcp.daemon"; then
                kill -TERM "${pid}" 2>/dev/null || true
            fi
        done
        sleep 3
        for pid in ${pids}; do
            if kill -0 "${pid}" 2>/dev/null; then
                warn "pid ${pid} still alive — sending SIGKILL"
                kill -KILL "${pid}" 2>/dev/null || true
            fi
        done
        ok "lingering daemon(s) terminated"
    else
        ok "no lingering iai_mcp.daemon processes"
    fi
fi

if [[ "${PURGE_STATE}" == "1" ]]; then
    step "--purge-state: remove ~/.iai-mcp/.daemon.sock + .daemon-state.json + .lock"
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        ok "DRY_RUN=1 — skipping rm of state files (test mode)"
    else
        rm -f "${HOME}/.iai-mcp/.daemon.sock" \
              "${HOME}/.iai-mcp/.daemon-state.json" \
              "${HOME}/.iai-mcp/.lock"
        ok "state files removed (or never existed)"
    fi
fi

if [[ "${PURGE_DATA}" == "1" ]]; then
    step "--purge-data: remove ~/.iai-mcp/lancedb + runtime_graph_cache.json"
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        ok "DRY_RUN=1 — skipping rm of data files (test mode)"
    else
        confirmed=0
        if [ -t 0 ]; then
            printf "   \033[0;33m!\033[0m really delete ~/.iai-mcp/lancedb? [y/N] "
            read -r REPLY || REPLY=N
            if [[ "${REPLY}" =~ ^[Yy]$ ]]; then
                confirmed=1
            fi
        else
            warn "non-interactive stdin — skipping --purge-data confirmation (no deletion)"
        fi
        if [[ "${confirmed}" == "1" ]]; then
            rm -rf "${HOME}/.iai-mcp/lancedb" \
                   "${HOME}/.iai-mcp/runtime_graph_cache.json"
            ok "data files removed"
        else
            ok "user declined — data preserved"
        fi
    fi
fi

step "verify"
if [[ "$(uname)" != "Darwin" ]]; then
    warn "non-Darwin OS — skipping launchctl verify"
elif [[ "${DRY_RUN:-0}" == "1" ]]; then
    ok "DRY_RUN=1 — skipping launchctl list verify (test mode)"
else
    if launchctl list 2>/dev/null | grep -q "com.iai-mcp.daemon"; then
        warn "com.iai-mcp.daemon still appears in launchctl list — manual cleanup may be needed"
    else
        ok "com.iai-mcp.daemon no longer in launchctl list"
    fi
fi

step "done"
ok "iai-mcp uninstalled — re-run scripts/install.sh to restore."
exit 0

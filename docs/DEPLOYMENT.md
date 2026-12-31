# Deployment guide

This guide is for running iai-memory from a source checkout on macOS or Linux:
building it, running the background engine as a service, connecting your
assistant, and fixing common problems. If you installed the package from PyPI,
the [Quick start](../README.md#quick-start) is all you need. For how the engine
works, see the [technical reference](REFERENCE.md).

## Requirements

- **Operating system:** macOS or Linux, including WSL2. Windows support is beta
  and not covered here.
- **Python** 3.11 or 3.12, **Node.js** 18 or newer, and a **Rust** toolchain.
- **Memory:** 8 GB or more. The engine uses about 800 MB with 10,000 records and
  about 1.3 GB while it consolidates at night.
- **Disk:** about 130 MB for the embedding model in `~/.cache/huggingface/`, plus
  the store in `~/.iai-mcp/`, which grows by about 10 MB per 1,000 records.

## Install

```bash
git clone https://github.com/CodeAbra/iai-personal-memory-engine.git
cd iai-personal-memory-engine
bash scripts/install.sh
```

The script can be run again at any time. It:

1. creates `.venv` if it is missing;
2. installs the package into it in editable mode, which compiles the Rust engine;
3. builds the MCP wrapper in `mcp-wrapper/dist/`;
4. links `~/.local/bin/iai-mcp` to the virtual environment, so the command works
   from any folder;
5. creates the encryption key if there is none, and registers the engine as a
   login service: launchd on macOS, a systemd user unit on Linux.

[`scripts/bootstrap.sh`](../scripts/bootstrap.sh) does all of this from nothing
and also installs the capture hooks and registers the MCP server.

After pulling changes, run `bash scripts/update.sh`. To rebuild only the Rust
engine, run `iai-mcp build-native`.

### Encryption key

The text of your memories is encrypted with AES-256-GCM. The key is stored in
`~/.iai-mcp/.crypto.key`. Back it up together with the store: records cannot be
read without it.

`IAI_MCP_CRYPTO_PASSPHRASE` is used only while there is no key file. To key a new
store by a passphrase, set the variable before the first install, and keep it set
for every process that opens the store, including the launchd or systemd unit:
the installer does not copy it there. `iai-mcp crypto init` always writes a random
key, never one derived from the passphrase.

### Managing the engine

```bash
iai-mcp daemon status               # state, uptime and version
iai-mcp daemon logs --tail 20       # recent log lines
iai-mcp daemon install              # register the login service
iai-mcp daemon start
iai-mcp daemon stop
iai-mcp daemon restart
iai-mcp daemon force-rem            # run a consolidation cycle now
iai-mcp daemon stats                # session-start token statistics
iai-mcp crypto status               # where the key is and whether its permissions are safe
iai-mcp doctor                      # full health check
```

## Connect your assistant

### MCP server

For Claude Code:

```bash
claude mcp add --scope user iai-mcp \
  -e IAI_MCP_PYTHON="$(pwd)/.venv/bin/python" \
  -- node "$(pwd)/mcp-wrapper/dist/index.js"
```

Other hosts need the same command and variable in their own MCP configuration.
Restart the host and ask it to list its MCP tools: you should see the
[15 iai-memory tools](REFERENCE.md#mcp-tools).

### Capture hooks

```bash
iai-mcp capture-hooks install       # add --target codex, cursor, … for other hosts
iai-mcp capture-hooks status
iai-mcp capture-hooks uninstall     # leaves your memories in place
```

For Claude Code this adds three hooks to `~/.claude/settings.json`, and memory
then works without being asked for:

- `SessionStart` adds a prepared slice of memory before your first prompt;
- `UserPromptSubmit` appends each turn to a buffer on disk;
- `Stop` hands the buffer over to the engine.

### Optional: iai-tools

`iai-tools` is a separate code index, session-event store and command executor.
It is off by default and turned on per machine:

```bash
iai-mcp capture-hooks install --with-tools   # add --target codex for Codex
```

This registers the `iai-tools` MCP server and adds five hooks. One of them is a
`PreToolUse` hook that blocks Grep, Glob, and shell `grep`/`rg`/`find`/`fd`/`cat`/
`head`/`tail`/`gh` reads and points the agent at the iai-tools search and executor
instead. The flag needs the MCP server and the executor built from a source
checkout (`cd mcp-wrapper && npm ci && npm run build`, then
`cargo build --release -p iai_mcp_tools_core --bins`, or set
`IAI_TOOLS_EXECD_BIN`). Until both are present, install refuses the flag and
changes nothing. `iai-mcp capture-hooks uninstall` removes iai-tools together with
the memory hooks.

## Verify

```bash
iai-mcp daemon status
iai-mcp doctor
```

Every `doctor` row should read PASS or WARN. On a server without a display, run
`iai-mcp doctor --headless`; on Linux this is detected automatically.

## Troubleshooting

### The engine does not start

```bash
iai-mcp daemon status            # is it down, or just not answering?
iai-mcp daemon logs --tail 50
iai-mcp doctor
```

- **A lock file is left over from a crash.** The engine recognizes a lock whose
  process is gone and takes it over. If that fails, delete `~/.iai-mcp/.locked` and
  run `iai-mcp daemon start`.
- **`HippoLockHeldError`.** One process at a time can open the store for writing.
  This is expected when you run a command that opens the store while the engine is
  running; stop the engine first with `iai-mcp daemon stop`.
- **The store file keeps growing.** The engine compacts the store during its sleep
  cycle. To do it by hand, stop the engine and run
  `iai-mcp maintenance compact-hippo --apply`.

### `CryptoKeyError`

```bash
iai-mcp crypto status
```

If the key file is missing or damaged, put the copy from your backup back and run
`iai-mcp daemon start`. A store keyed by a passphrase has no key file: set
`IAI_MCP_CRYPTO_PASSPHRASE` where the engine runs instead.

**Warning:** do not run `iai-mcp crypto init` on a store that already holds
memories. It writes a new random key, and records encrypted with the old one stay
unreadable until the old key is back.

### `daemon doctor reports FAIL` in the MCP log

The MCP server runs `iai-mcp doctor` when it starts and prints this line if a check
fails. Recall keeps working: it reads the store directly, or falls back to the
offline copy of recent and important memories. Consolidation is paused until the
engine is healthy again.

## Uninstall

```bash
iai-mcp capture-hooks uninstall           # remove the hooks first
bash scripts/uninstall.sh                 # stop the engine and remove the macOS service
bash scripts/uninstall.sh --purge-state   # also remove the socket, state and lock files
```

On Linux, remove the systemd unit with `iai-mcp daemon uninstall`. Your memories in
`~/.iai-mcp/` stay. `--purge-data` removes only the store format used before Hippo
(`~/.iai-mcp/lancedb`) and the graph cache, not your memories. To delete the
memories and the encryption key, uninstall first and then delete `~/.iai-mcp/`
yourself.

## Good to know

- **One engine per store.** Do not run two engines against the same `~/.iai-mcp/`.
- **The engine runs the checkout it was installed from.** Changes in another clone
  or git worktree have no effect until you install from there.
- **A running engine keeps the code it started with.** Restart it after an update;
  `scripts/update.sh` does that for you.

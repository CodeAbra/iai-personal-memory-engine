# iai-memory

**Keeps every conversation word-for-word and gives your AI agent the right
context on every turn.**

iai-memory is a local server that speaks the MCP protocol and gives Claude, and
any other MCP-compatible agent, a long-term memory. It captures every turn of
every session verbatim, organizes those captures over time, and serves a small
slice of relevant memory back at the start of each new conversation and turn.

There is no API key, no account and no telemetry. The engine, the store and the
embeddings run on your machine, and the text of your memories is encrypted at
rest with AES-256-GCM.

## Install

```bash
python3.12 -m pip install -U iai-pme
```

**Claude Code.** Run inside a session, then restart it:

```text
/plugin marketplace add CodeAbra/iai-personal-memory-engine
/plugin install iai-memory@iai-pme
```

**Codex, Cursor, Antigravity, Hermes, OpenClaw:**

```bash
iai-mcp crypto init
iai-mcp daemon install
iai-mcp capture-hooks install --target codex
```

Replace `codex` with the name of your host, or use `all`. Any other
MCP-over-stdio client can use the tools.

Check the installation:

```bash
iai-mcp doctor
```

## Requirements

- Python 3.11 or 3.12, and Node.js 18+ for the MCP server
- Prebuilt wheels: macOS on Apple silicon, Linux on x86-64, Windows on x86-64
  (beta). On other platforms pip builds from source, which also needs Rust.

## What you get

- **Verbatim memory.** What was said is stored as it was said and never
  rewritten. A correction creates a new record and links it to the old one.
- **Contradictions in view.** Recall returns the matching records and, next to
  them, the ones that contradict or replace them.
- **Consolidation while idle.** Related episodes are grouped into summaries and
  useful paths are reinforced. Memories are never deleted.
- **Fifteen MCP tools and a dashboard.** `iai brain` opens the local dashboard,
  and `iai recall`, `iai search` and `iai upload` work from the terminal.

## What leaves your machine

Beyond the model calls your assistant already makes, the engine goes online in
three places, each with an off switch: a nightly consolidation call through your
own Claude login (`IAI_MCP_REM_DISABLED=1`), a daily check for a new release
(`IAI_MCP_VERSION_CHECK=0`), and the first download of the embedding model
(`IAI_MCP_EMBED_OFFLINE=1`).

## Links

- [Documentation](https://github.com/CodeAbra/iai-personal-memory-engine#readme)
- [Technical reference](https://github.com/CodeAbra/iai-personal-memory-engine/blob/main/docs/REFERENCE.md)
- [Benchmarks](https://github.com/CodeAbra/iai-personal-memory-engine/blob/main/BENCHMARKS.md)
- [Changelog](https://github.com/CodeAbra/iai-personal-memory-engine/blob/main/CHANGELOG.md)
- [Security policy](https://github.com/CodeAbra/iai-personal-memory-engine/blob/main/SECURITY.md)

MIT licensed.

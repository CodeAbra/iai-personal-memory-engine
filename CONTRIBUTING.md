# Contributing to iai-mcp

Thanks for considering a contribution. This project is small and opinionated. Read this before opening a large PR.

## Scope

iai-mcp is a local memory layer for MCP-over-stdio hosts. Contributions that fit the scope:

- Bug fixes in capture, recall, consolidation, daemon lifecycle, or the MCP wrapper.
- New benchmarks, or improvements to existing ones.
- Documentation fixes and clarifications.
- Platform support. macOS, Linux, and Windows all run the daemon; fixes and
  coverage for any of them are welcome.
- Compatibility with additional MCP-over-stdio hosts (with evidence it was tested end to end).

Contributions outside scope (will likely be declined):

- Cloud sync, remote storage, or any network-exposed surface beyond the existing local socket (a loopback port on Windows).
- Major architectural rewrites without prior discussion in an issue.
- Replacing the three-tier memory model (episodic / semantic / procedural).
- Telemetry of any kind.

If you're not sure, open an issue first to discuss before writing code.

## Development setup

```bash
git clone https://github.com/CodeAbra/iai-personal-memory-engine.git
cd iai-personal-memory-engine
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The storage, vector, and graph engines are Rust; `pip install -e` builds them on
a fresh checkout. After editing anything under `rust/` or `crates/`, rebuild
explicitly: reinstalling can silently keep the previously built extension.

```bash
python setup.py build_ext --inplace
```

Build the TypeScript MCP wrapper:

```bash
cd mcp-wrapper
npm install
npm run build
cd ..
```

## Tests

```bash
pytest
```

CI runs this subset with the native storage engine:

```bash
LILLI_STORAGE_DRIVER=lilli pytest -m "not perf and not slow and not live"
```

A few daemon tests depend on timing. If one fails, run it again on its own before looking for a cause.

For changes to a specific area, the relevant test files:

- Capture: `tests/test_capture_*`
- Recall: `tests/test_recall_*`
- Consolidation: `tests/test_consolidation_*`, `tests/test_sleep_*`
- Daemon lifecycle: `tests/test_daemon_*`, `tests/test_fsm_*`
- MCP wrapper: `mcp-wrapper/test/`

## Lint

```bash
ruff check <the files you changed>
```

A pull request should add no new findings to the files it changes.

## Benchmarks

If your change touches retrieval, capture, or consolidation, include before and after numbers from the relevant benchmark in the PR description:

```bash
python -m bench.contradiction_longitudinal --scale honest --n-slices 0 1
python -m bench.personal_fact_drift --scale honest
python -m bench.neural_map
python -m bench.longmemeval_blind
```

[`BENCHMARKS.md`](BENCHMARKS.md) lists what each one measures. Do not tune to a benchmark: the LongMemEval-S run is blind on purpose.

## Commit style

- Imperative mood: `Fix X`, `Add Y`, not `Fixed X` or `Adding Y`.
- One logical change per commit.
- Keep messages short. One-line subject, body only when motivation is non-obvious.
- Credit only people. Use an assistant if it helps you, but strip what it adds to
  the message before you commit: no `Co-Authored-By:` line naming a tool or
  model, and no "generated / refined / written by" note in the body. You are the
  author of what you submit, and the history should read that way.

Check a message before pushing:

```bash
git log -1 --format='%B' | grep -iE 'co-authored-by|generated (with|by)|refined by'
```

Anything it prints does not belong in the commit. Amend it out.

## Pull requests

- Small PRs land faster than large ones.
- Reference the issue your PR addresses.
- Include test coverage for changed behaviour, or explain in the PR description why it isn't applicable.
- For retrieval, capture, or consolidation changes, include benchmark reruns.

The PR template will prompt for the relevant items.

## Reporting issues that involve security

Do not open a public issue for anything that looks like a security defect. See [SECURITY.md](SECURITY.md) for the private reporting flow.

## Code of conduct

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

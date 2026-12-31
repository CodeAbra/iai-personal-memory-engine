from __future__ import annotations

import os
import sys


def main(argv: list[str] | None = None) -> int:
    from iai_mcp.cli._capture import _build_iai_mcp_server_entry

    try:
        entry = _build_iai_mcp_server_entry()
    except FileNotFoundError as exc:
        print(f"iai-mcp-server: {exc}", file=sys.stderr)
        return 1

    env = {**os.environ, **entry["env"]}
    os.execvpe(entry["command"], [entry["command"], *entry["args"]], env)

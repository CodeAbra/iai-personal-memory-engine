from __future__ import annotations

import re
from pathlib import Path

import pytest

_BUNDLE = (
    Path(__file__).resolve().parents[1]
    / "mcp-wrapper" / "dist-bundle" / "index.js"
)

_BARE_IMPORT_RE = re.compile(
    r"""^\s*(?:import|export)[^;\n]{0,200}?from\s*["']@modelcontextprotocol/""",
    re.MULTILINE,
)


def test_bundle_has_no_bare_sdk_imports() -> None:
    if not _BUNDLE.exists():
        pytest.skip("dist-bundle not built in this checkout (npm run bundle)")
    text = _BUNDLE.read_text(encoding="utf-8", errors="replace")
    assert not _BARE_IMPORT_RE.search(text), (
        "the bundle still imports @modelcontextprotocol/* by bare specifier — "
        "it is not self-contained and will not run from a wheel install"
    )
    assert _BUNDLE.stat().st_size > 100_000, (
        f"bundle suspiciously small ({_BUNDLE.stat().st_size} bytes) — "
        "esbuild likely failed to inline dependencies"
    )

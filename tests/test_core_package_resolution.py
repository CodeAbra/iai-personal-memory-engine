from __future__ import annotations

import os

import iai_mcp.core


def test_iai_mcp_core_resolves_to_the_package_not_the_flat_module():
    resolved = os.path.normpath(iai_mcp.core.__file__)
    assert resolved.endswith(os.path.join("core", "__init__.py")), (
        f"iai_mcp.core resolved to {resolved!r}, expected the core/ package's "
        f"__init__.py — a future edit aimed at the flat core.py module would "
        f"silently miss the live recall dispatch path"
    )

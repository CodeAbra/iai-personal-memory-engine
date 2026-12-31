from __future__ import annotations

import os

_BACKEND_ENV: str = "IAI_MCP_HD_BACKEND"
_RUST: str = "rust"
_PYTHON: str = "python"

_native_ok: bool | None = None


def _native_available() -> bool:
    global _native_ok
    if _native_ok is None:
        try:
            from iai_mcp_native import hd as _hd  # noqa: F401

            _native_ok = True
        except Exception:  # noqa: BLE001
            _native_ok = False
    return _native_ok


def backend() -> str:
    raw = os.environ.get(_BACKEND_ENV)
    if raw is None:
        return _RUST if _native_available() else _PYTHON
    value = raw.strip().lower()
    return _RUST if value == _RUST else _PYTHON


def use_rust() -> bool:
    return backend() == _RUST


def native():
    try:
        from iai_mcp_native import hd as _hd
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"{_BACKEND_ENV}={_RUST} requires the native hypervector module, "
            "but iai_mcp_native.hd is not available. Rebuild the extension "
            "(iai-mcp build-native) or unset the variable to use the "
            "pure-Python path."
        ) from exc
    return _hd

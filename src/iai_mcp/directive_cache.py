from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

log = logging.getLogger(__name__)

DIRECTIVES_CACHE_PATH = Path.home() / ".iai-mcp" / ".directives.cached.md"


def write_directives_cache(store, *, cache_path: Path | None = None) -> None:
    try:
        if cache_path is None:
            store_root = getattr(store, "root", None)
            cache_path = (
                Path(store_root) / ".directives.cached.md"
                if store_root is not None
                else DIRECTIVES_CACHE_PATH
            )
        from iai_mcp.session import render_directive_segment
        from iai_mcp.store import flush_record_buffer

        try:
            flush_record_buffer(store)
        except Exception as exc:  # noqa: BLE001
            log.debug("directive_cache_flush_failed: %s", exc)

        rendered = render_directive_segment(store)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Writer-unique tmp: concurrent captures/contradicts must never interleave their
        # writes through a shared tmp name.
        tmp_path = cache_path.with_suffix(
            f"{cache_path.suffix}.tmp{os.getpid()}.{threading.get_ident()}"
        )
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(rendered)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, cache_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    except Exception as exc:  # noqa: BLE001
        log.warning("directive cache write failed: %s", exc, exc_info=True)


__all__ = ["DIRECTIVES_CACHE_PATH", "write_directives_cache"]

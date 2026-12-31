from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from iai_mcp.store import MemoryStore


@contextmanager
def throwaway_store(path: Path | str | None = None) -> Iterator[MemoryStore]:
    from iai_mcp.store import MemoryStore

    previous = os.environ.get("IAI_MCP_STORE")
    with tempfile.TemporaryDirectory(prefix="iai-bench-") as scratch:
        root = Path(scratch if path is None else path)
        os.environ["IAI_MCP_STORE"] = str(root)
        try:
            with MemoryStore(path=root) as store:
                yield store
        finally:
            if previous is None:
                os.environ.pop("IAI_MCP_STORE", None)
            else:
                os.environ["IAI_MCP_STORE"] = previous

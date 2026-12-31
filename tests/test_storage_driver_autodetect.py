from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from iai_mcp.hippo._db import DEFAULT_STORAGE_DRIVER, _resolve_effective_driver
from iai_mcp.lillibrain.constants import DB_MAGIC


def _write_magic(path: Path, magic: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(magic + b"\x00" * 64)


def test_resolve_driver_prefers_ondisk_lilli_over_unset_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "hippo" / "brain.sqlite3"
    _write_magic(db, DB_MAGIC)
    monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)
    assert _resolve_effective_driver(str(db)) == "lilli"


def test_resolve_driver_prefers_ondisk_stdlib_over_lilli_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "hippo" / "brain.sqlite3"
    _write_magic(db, b"SQLite format 3\x00")
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    assert _resolve_effective_driver(str(db)) == "stdlib"


def test_resolve_driver_honours_env_for_absent_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "hippo" / "brain.sqlite3"
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    assert _resolve_effective_driver(str(db)) == "stdlib"
    monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)
    assert _resolve_effective_driver(str(db)) == "lilli"


def test_resolve_driver_defers_to_env_on_unknown_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "hippo" / "brain.sqlite3"
    _write_magic(db, b"NOTADBFILE\x00")
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    assert _resolve_effective_driver(str(db)) == "lilli"


def test_resolve_driver_rejects_six_byte_sqlite_prefix_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "hippo" / "brain.sqlite3"
    _write_magic(db, b"SQLite\x00CORRUPTxx")
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    assert _resolve_effective_driver(str(db)) == "lilli"


@pytest.mark.skipif(
    os.environ.get("LILLI_STORAGE_DRIVER", DEFAULT_STORAGE_DRIVER).lower() != "lilli",
    reason="engine-written store requires the lilli driver at write time",
)
def test_lilli_store_reopens_when_env_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from iai_mcp.store import MemoryStore, flush_record_buffer
    from iai_mcp.types import EMBED_DIM, MemoryRecord

    store_root = tmp_path / ".iai-mcp"
    store_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("IAI_MCP_STORE", str(store_root))

    surface = "the migrated store must reopen when the client shell has no driver env"
    rid = uuid.uuid4()

    writer = MemoryStore(store_root)
    try:
        vec = np.random.RandomState(seed=13).randn(EMBED_DIM).tolist()
        writer.insert(
            MemoryRecord(
                id=rid,
                tier="episodic",
                literal_surface=surface,
                aaak_index="",
                embedding=vec,
                community_id=None,
                centrality=0.0,
                detail_level=1,
                pinned=False,
                stability=0.0,
                difficulty=0.0,
                last_reviewed=None,
                never_decay=False,
                never_merge=False,
                provenance=[{"session_id": "s", "role": "user"}],
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
                tags=["role:user"],
                language="en",
            )
        )
        flush_record_buffer(writer)
    finally:
        writer.close()

    db_path = store_root / "hippo" / "brain.sqlite3"
    assert db_path.read_bytes()[: len(DB_MAGIC)] == DB_MAGIC

    monkeypatch.delenv("LILLI_STORAGE_DRIVER", raising=False)
    assert _resolve_effective_driver(str(db_path)) == "lilli"

    reader = MemoryStore(store_root)
    try:
        assert reader.db._storage_driver == "lilli"
        got = reader.get(rid)
        assert got is not None
        assert got.literal_surface == surface
    finally:
        reader.close()

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from test_semantic_degraded_path import _make_normal_record  # noqa: E402

from iai_mcp.types import EMBED_DIM  # noqa: E402


class _DeterministicEmbedder:
    def embed(self, text: str) -> list[float]:
        seed = abs(hash(text)) % (2**32)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(EMBED_DIM).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        return v.tolist()


def _insert_pending(store, surface: str) -> str:
    pid = str(uuid.uuid4())
    store.db.insert_pending_row(
        record_id=pid,
        tier="episodic",
        literal_surface=surface,
        tags_json=json.dumps(["role:user"]),
        provenance_json=json.dumps([]),
        created_at=datetime.now(timezone.utc).isoformat(),
        updated_at=datetime.now(timezone.utc).isoformat(),
    )
    return pid


def test_pending_lifecycle_freshness_travels_by_unlink_not_key(hermetic_store: Path) -> None:
    from iai_mcp import runtime_graph_cache as rgc
    from iai_mcp.runtime_graph_cache import _cache_key
    from iai_mcp.store import MemoryStore, flush_record_buffer

    store = MemoryStore(hermetic_store)
    try:
        store.insert(_make_normal_record("alice baseline embedded row", seed=7))
        flush_record_buffer(store)

        key_no_pending = _cache_key(store)

        _insert_pending(store, "pending probe surface carrying real text")
        assert _cache_key(store) == key_no_pending, (
            "an ambient capture landing as pending must not re-key the bundle"
        )

        rgc._cache_path(store).parent.mkdir(parents=True, exist_ok=True)
        rgc._cache_path(store).write_text("{}", encoding="utf-8")

        result = store.db.pending_embeddings_wake_sequence(
            embedder=_DeterministicEmbedder()
        )
        assert result.get("action") == "wake_sequence", result
        assert result.get("reembed_count") == 1, result

        assert not rgc._cache_path(store).exists(), (
            "the wake sequence must unlink the warm-graph cache after a flip"
        )
    finally:
        store.close()


def test_ordinary_insert_within_window_keeps_key_stable(
    hermetic_store: Path,
) -> None:
    from iai_mcp.runtime_graph_cache import _cache_key
    from iai_mcp.store import MemoryStore, flush_record_buffer

    store = MemoryStore(hermetic_store)
    try:
        store.insert(_make_normal_record("alice first row", seed=1))
        flush_record_buffer(store)
        key_a = _cache_key(store)

        store.insert(
            _make_normal_record("bob second row within the same window", seed=2)
        )
        flush_record_buffer(store)
        key_b = _cache_key(store)

        assert key_b == key_a
    finally:
        store.close()


def test_cache_key_parity_triple_still_addressable(hermetic_store: Path) -> None:
    from iai_mcp import runtime_graph_cache as rgc
    from iai_mcp.runtime_graph_cache import _cache_key, _parity_components
    from iai_mcp.store import MemoryStore

    store = MemoryStore(hermetic_store)
    try:
        key = _cache_key(store)
        assert len(key) >= 3
        assert tuple(key[-3:]) == tuple(_parity_components(store))
        assert key[-1] == rgc.CACHE_VERSION
    finally:
        store.close()

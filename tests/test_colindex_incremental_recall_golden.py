from __future__ import annotations

import importlib
import os
from uuid import UUID

import pytest

from _recall_helpers import _deterministic_vec, _populate_store


def _topk_signature(store, cue_vec):
    from uuid import UUID
    from iai_mcp.retrieve import recall

    gold_ids = {str(UUID(int=i)) for i in (1, 2, 3, 4, 5)}
    resp = recall(
        store,
        cue_embedding=cue_vec,
        cue_text="reference gold",
        session_id="golden-sess",
        k_hits=5,
        k_anti=3,
    )
    sig = []
    for h in resp.hits:
        rid = str(h.record_id)
        marker = rid if rid in gold_ids else "<filler>"
        sig.append((marker, round(h.score, 6)))
    return sig


def _run_one_driver(driver: str, tmp_path):
    os.environ["LILLI_STORAGE_DRIVER"] = driver
    import iai_mcp.store as _store_mod

    importlib.reload(_store_mod)
    from iai_mcp.store import MemoryStore

    path = tmp_path / f"golden-{driver}"
    path.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(path=path)
    cue_vec = _deterministic_vec()
    _populate_store(store, cue_vec)

    before = _topk_signature(store, cue_vec)

    from datetime import datetime, timezone

    store.append_provenance_batch(
        [(UUID(int=1), {"ts": datetime.now(timezone.utc).isoformat(), "cue": "x"})]
    )

    after = _topk_signature(store, cue_vec)
    store.close()
    return before, after


@pytest.mark.parametrize("driver", ["stdlib", "lilli"])
def test_inter_recall_write_does_not_change_topk(driver, tmp_path):
    before, after = _run_one_driver(driver, tmp_path)
    assert before, "the gold corpus must yield a non-empty top-k"
    assert before == after, (
        f"driver={driver}: a write between recalls changed the top-k\n"
        f"before={before}\nafter ={after}"
    )


def test_topk_byte_identical_across_drivers(tmp_path):
    std_before, std_after = _run_one_driver("stdlib", tmp_path)
    lil_before, lil_after = _run_one_driver("lilli", tmp_path)
    assert std_before == lil_before, (
        f"pre-write top-k diverged across drivers\n"
        f"stdlib={std_before}\nlilli ={lil_before}"
    )
    assert std_after == lil_after, (
        f"post-write top-k diverged across drivers\n"
        f"stdlib={std_after}\nlilli ={lil_after}"
    )

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Iterable, Sequence
from uuid import uuid4

import numpy as np

if TYPE_CHECKING:
    from iai_mcp.store import MemoryStore
    from iai_mcp.types import MemoryRecord


_TAG_LATTICE: tuple[tuple[str, ...], ...] = (
    ("bench",),
    ("bench", "preference"),
    ("bench", "fact"),
    ("bench", "routine"),
    ("bench", "todo"),
    ("bench", "preference", "fact"),
    ("bench", "routine", "todo"),
)


_ROLE_LATTICE: tuple[str, ...] = (
    "subject",
    "predicate",
    "object",
    "time",
    "place",
    "mood",
)


def _build_structure_hv_payload(i: int, dim: int) -> tuple[str, bytes]:
    from iai_mcp.lilli.tiers.bsc import bundle, filler_hv

    pairs: list[tuple[str, bytes]] = []
    for k, role in enumerate(_ROLE_LATTICE[:3]):
        value = f"filler-{role}-{(i * 7 + k * 13) % 211}"
        pairs.append((role, filler_hv(value)))
    payload = bundle(pairs)
    return "bsc", payload


def make_record(
    i: int,
    rng: np.random.Generator,
    dim: int,
    *,
    varied_tags: bool = True,
    with_hv_payload: bool = True,
) -> "MemoryRecord":
    from iai_mcp.types import MemoryRecord

    now = datetime.now(timezone.utc)
    vec = rng.standard_normal(dim)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm

    if varied_tags:
        tags = list(_TAG_LATTICE[i % len(_TAG_LATTICE)])
    else:
        tags = ["bench", "rss-peak"]

    if with_hv_payload:
        hv_tier, structure_hv_payload = _build_structure_hv_payload(i, dim)
    else:
        hv_tier = "bsc"
        structure_hv_payload = b""

    return MemoryRecord(
        id=uuid4(),
        tier="episodic",
        literal_surface=(
            f"alice daily routine note {i}: she logged a habit and a plan"
        ),
        aaak_index="",
        embedding=vec.tolist(),
        community_id=None,
        centrality=0.0,
        detail_level=2,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[],
        created_at=now,
        updated_at=now,
        tags=tags,
        language="en",
        hv_tier=hv_tier,
        structure_hv_payload=structure_hv_payload,
    )


def build_corpus(
    store: "MemoryStore",
    n: int,
    *,
    seed: int = 42,
    dim: int | None = None,
    varied_tags: bool = True,
    with_hv_payload: bool = True,
) -> int:
    eff_dim = int(dim) if dim is not None else int(store.embed_dim)
    rng = np.random.default_rng(seed)
    inserted = 0
    for i in range(n):
        rec = make_record(
            i, rng, eff_dim,
            varied_tags=varied_tags,
            with_hv_payload=with_hv_payload,
        )
        store.insert(rec)
        inserted += 1
    return inserted


__all__: Sequence[str] = (
    "make_record",
    "build_corpus",
)

from __future__ import annotations

import csv
from pathlib import Path

from bench import contradiction_longitudinal as bench


def _make_pr(
    probe_id: str, seed: int, route: str = "", cue_hash: str = "", *, hit: bool = True
) -> "bench.ProbeResult":
    return bench.ProbeResult(
        probe_id=probe_id,
        seed=seed,
        n_slice=0,
        condition="post_flip",
        topic="launch_date",
        pipeline_rank=1 if hit else -1,
        cosine_rank=1 if hit else -1,
        pipeline_hit_at_k=hit,
        cosine_hit_at_k=hit,
        pipeline_top1_text="top1",
        arousal_route=route,
        arousal_cue_hash=cue_hash,
    )


def test_route_fields_default_to_empty() -> None:
    result = _make_pr("p-001", 13)
    assert result.arousal_route == ""
    assert result.arousal_cue_hash == ""


def test_csv_writer_emits_route_columns(tmp_path: Path) -> None:
    results = [
        _make_pr("probe-a", 13, "arousal_real", "aaaaaaaa"),
        _make_pr("probe-b", 13, "arousal_shadow", "bbbbbbbb"),
        _make_pr("probe-c", 42, "arousal_real", "cccccccc"),
        _make_pr("probe-d", 42, "arousal_shadow", "dddddddd", hit=False),
    ]
    summary = {
        "gates": {
            "overall_pass": True,
            "cross_seed_robust": True,
            "per_cell": {},
        },
        "cross_seed": {},
        "per_cell": [],
    }
    run_id = "test-route-csv"
    bench.write_outputs(
        output_dir=tmp_path,
        run_id=run_id,
        summary=summary,
        all_results=results,
        env={"iai_mcp_version": "0.0.0"},
        duration_seconds=0.0,
    )

    csv_path = tmp_path / f"contradiction_longitudinal_{run_id}.csv"
    with csv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert [
        (row["probe_id"], row["arousal_route"], row["arousal_cue_hash"])
        for row in rows
    ] == [
        (r.probe_id, r.arousal_route, r.arousal_cue_hash) for r in results
    ]
    assert [row["pipeline_hit_at_k"] for row in rows] == ["1", "1", "1", "0"]

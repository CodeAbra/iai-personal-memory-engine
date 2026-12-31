from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from bench.adapters.longmemeval import DATASET_ID, PINNED_REVISION
from bench.adapters.longmemeval_cleaned import (
    CLEANED_DATASET_ID,
    CLEANED_FILENAME,
    CLEANED_REVISION,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLISHED = REPO_ROOT / "bench" / "results" / "longmemeval_s.json"
METRICS = ("r_at_5_retrieve", "r_at_10_retrieve", "r_at_5_pipeline", "r_at_10_pipeline")

QUESTIONS = {
    "e47becba": "single-session-user",
    "0a995998": "multi-session",
    "8a2466db": "single-session-preference",
    "gpt4_59149c77": "temporal-reasoning",
    "6a1eabeb": "knowledge-update",
    "7161e7e2": "single-session-assistant",
    "10d9b85a": "multi-session",
    "184da446": "knowledge-update",
}


def _cached(repo_id: str, filename: str, repo_type: str, revision: str | None = None) -> bool:
    if importlib.util.find_spec("huggingface_hub") is None:
        return False
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(repo_id, filename, revision=revision, repo_type=repo_type)
    return isinstance(path, str)


HAS_CLEANED = _cached(CLEANED_DATASET_ID, CLEANED_FILENAME, "dataset", CLEANED_REVISION)
HAS_RAW = _cached(DATASET_ID, "longmemeval_s", "dataset", PINNED_REVISION)
HAS_EMBEDDER = _cached("BAAI/bge-small-en-v1.5", "config.json", "model")


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-m", "bench.longmemeval_blind", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert proc.returncode == 0, (
        f"stdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}"
    )
    return proc


def test_help_names_the_defaults() -> None:
    text = re.sub(r"\s+", " ", _run("--help").stdout)
    assert "{session,turn}" in text
    assert "'session' (default)" in text
    assert "{cleaned,raw}" in text
    assert "'cleaned' (default)" in text
    assert "--qid-include" in text


@pytest.mark.skipif(
    not (HAS_CLEANED and HAS_RAW),
    reason="both LongMemEval-S variants must be in the local Hugging Face cache",
)
@pytest.mark.parametrize("dataset", ["cleaned", "raw"])
@pytest.mark.parametrize("granularity", ["session", "turn"])
def test_every_granularity_and_dataset_runs(
    tmp_path: Path, granularity: str, dataset: str
) -> None:
    out = tmp_path / "report.json"
    _run(
        "--granularity", granularity,
        "--dataset", dataset,
        "--qid-include", "no-such-question",
        "--out", str(out),
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["granularity"] == granularity
    assert report["dataset_choice"] == dataset
    assert report["n_rows"] == 0


@pytest.mark.bench
@pytest.mark.skipif(
    not (HAS_CLEANED and HAS_EMBEDDER),
    reason="LongMemEval-S (cleaned) and bge-small-en-v1.5 must be in the local "
    "Hugging Face cache",
)
def test_published_rows_reproduce(tmp_path: Path) -> None:
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    out = tmp_path / "report.json"
    _run("--qid-include", ",".join(QUESTIONS), "--out", str(out))
    report = json.loads(out.read_text(encoding="utf-8"))

    for key in ("dataset_id", "revision", "granularity", "embedder_model_key", "embedder_hf_id"):
        assert report[key] == published[key], key

    expected = {r["question_id"]: r for r in published["per_row"]}
    rows = {r["question_id"]: r for r in report["per_row"]}
    assert {qid: row["question_type"] for qid, row in rows.items()} == QUESTIONS
    for qid, row in rows.items():
        assert {m: row[m] for m in METRICS} == {m: expected[qid][m] for m in METRICS}, qid

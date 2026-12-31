from __future__ import annotations

import struct
import sys
import threading
import warnings

import numpy as np
import pytest

from iai_mcp.store._exact_index import ExactCosineIndex

EMBED_DIM = 384
_TOP_K_TIE_TOL = 1e-6


def _vec_to_blob(vec: np.ndarray) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec.astype(np.float32).tolist())


def _random_rows(n: int, seed: int, dim: int = EMBED_DIM) -> list[tuple[str, bytes]]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        v = rng.random(dim).astype(np.float32)
        rows.append((f"id-{i}", _vec_to_blob(v)))
    return rows


def _decode_matrix(rows: list[tuple[str, bytes]], dim: int = EMBED_DIM) -> np.ndarray:
    return np.stack(
        [np.frombuffer(blob, dtype=np.float32) for _, blob in rows]
    ).reshape(len(rows), dim)


def _normalize_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    safe = np.where(norms == 0, 1.0, norms)
    out = m / safe
    out[norms.squeeze(-1) == 0] = 0.0
    return out.astype(np.float32)


def _brute_force_top_k(
    rows: list[tuple[str, bytes]], cue: np.ndarray, k: int
) -> list[tuple[str, float]]:
    ids = [rid for rid, _ in rows]
    m = _decode_matrix(rows)
    m_norm = _normalize_rows(m)
    cue_norm = cue.astype(np.float32)
    cue_norm_len = np.linalg.norm(cue_norm)
    if cue_norm_len != 0:
        cue_norm = cue_norm / cue_norm_len
    sims = m_norm @ cue_norm
    order = np.argsort(-sims, kind="stable")
    order = order[:k]
    return [(ids[i], float(sims[i])) for i in order]


def _random_cue(seed: int, dim: int = EMBED_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(dim).astype(np.float32)


def _assert_top_k_tie_tolerant(
    expected: list[tuple[str, float]],
    got: list[tuple[str, float]],
    *,
    k: int,
    cue_seed: int,
    tol: float = _TOP_K_TIE_TOL,
) -> None:
    assert len(got) == len(expected), (
        f"k={k} cue_seed={cue_seed}: length mismatch "
        f"expected={len(expected)} got={len(got)}"
    )
    n = len(expected)

    for i in range(n):
        exp_score = expected[i][1]
        got_score = got[i][1]
        assert abs(exp_score - got_score) < tol, (
            f"k={k} cue_seed={cue_seed}: score mismatch at position {i} "
            f"expected={exp_score} got={got_score}"
        )

    expected_ids = sorted(rid for rid, _ in expected)
    got_ids = sorted(rid for rid, _ in got)
    assert got_ids == expected_ids, (
        f"k={k} cue_seed={cue_seed}: top-k id membership diverged from "
        f"reference expected={expected_ids} got={got_ids}"
    )

    start = 0
    while start < n:
        end = start
        while end + 1 < n and abs(expected[end + 1][1] - expected[end][1]) < tol:
            end += 1
        expected_group = sorted(rid for rid, _ in expected[start : end + 1])
        got_group = sorted(rid for rid, _ in got[start : end + 1])
        assert got_group == expected_group, (
            f"k={k} cue_seed={cue_seed}: id set mismatch over tie-group "
            f"positions {start}-{end} expected={expected_group} "
            f"got={got_group}"
        )
        start = end + 1


def test_build_top_k_matches_brute_force_reference():
    rows = _random_rows(500, seed=1)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)

    assert idx.is_warm

    for k in (1, 5, 10, 200):
        for cue_seed in range(50):
            cue = _random_cue(seed=10_000 + cue_seed)
            expected = _brute_force_top_k(rows, cue, k)
            got = idx.top_k(cue, k)
            assert got is not None
            _assert_top_k_tie_tolerant(expected, got, k=k, cue_seed=cue_seed)


def test_top_k_boundary_tie_matches_stable_argsort_reference_exactly():
    rng = np.random.default_rng(500)
    base = rng.random(EMBED_DIM).astype(np.float32)
    blob = _vec_to_blob(base)

    rows: list[tuple[str, bytes]] = []
    for i in range(6):
        rows.append((f"distinct-{i}", _vec_to_blob(rng.random(EMBED_DIM).astype(np.float32))))
    for i in range(12):
        rows.append((f"tied-{i}", blob))
    for i in range(6, 12):
        rows.append((f"distinct-{i}", _vec_to_blob(rng.random(EMBED_DIM).astype(np.float32))))

    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)

    cue = _random_cue(seed=501)
    k = 10

    expected = _brute_force_top_k(rows, cue, k)

    for _ in range(25):
        got = idx.top_k(cue, k)
        assert got is not None
        assert got == expected, (
            f"boundary-tie top_k result diverged from the stable-argsort "
            f"reference: expected={expected} got={got}"
        )

    zero_rows: list[tuple[str, bytes]] = [
        (f"zero-{i}", _vec_to_blob(np.zeros(EMBED_DIM, dtype=np.float32)))
        for i in range(12)
    ]
    zero_rows += [
        (f"pos-{i}", _vec_to_blob(rng.random(EMBED_DIM).astype(np.float32)))
        for i in range(3)
    ]
    zidx = ExactCosineIndex(embed_dim=EMBED_DIM)
    zidx.build(zero_rows)
    zcue = _random_cue(seed=502)
    zexpected = _brute_force_top_k(zero_rows, zcue, 8)
    for _ in range(25):
        zgot = zidx.top_k(zcue, 8)
        assert zgot == zexpected


def test_top_k_descending_order():
    rows = _random_rows(200, seed=2)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)

    cue = _random_cue(seed=99)
    got = idx.top_k(cue, 50)
    assert got is not None
    scores = [s for _, s in got]
    assert scores == sorted(scores, reverse=True), (
        f"top_k result not in descending order: {scores}"
    )


def test_top_k_k_greater_than_n_returns_all_rows():
    rows = _random_rows(3, seed=3)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)

    cue = _random_cue(seed=7)
    got = idx.top_k(cue, 10)
    assert got is not None
    assert len(got) == 3
    scores = [s for _, s in got]
    assert scores == sorted(scores, reverse=True)


def test_cold_index_is_warm_false():
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    assert idx.is_warm is False


def test_cold_index_top_k_returns_none():
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    cue = _random_cue(seed=1)
    assert idx.top_k(cue, 10) is None


def test_cold_index_upsert_is_noop():
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    assert len(idx) == 0

    vec = _random_cue(seed=5)
    idx.upsert("some-id", vec)

    assert len(idx) == 0
    assert idx.is_warm is False
    assert idx.top_k(vec, 1) is None


def test_invalidate_marks_cold_and_subsequent_build_restores():
    rows = _random_rows(50, seed=4)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)
    assert idx.is_warm

    idx.invalidate()
    assert idx.is_warm is False
    cue = _random_cue(seed=11)
    assert idx.top_k(cue, 5) is None

    idx.build(rows)
    assert idx.is_warm
    expected = _brute_force_top_k(rows, cue, 5)
    got = idx.top_k(cue, 5)
    assert got is not None
    assert [i for i, _ in got] == [i for i, _ in expected]


def test_upsert_new_rows_matches_fresh_rebuild():
    base_rows = _random_rows(100, seed=20)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(base_rows)

    new_rows = []
    rng = np.random.default_rng(21)
    for i in range(30):
        v = rng.random(EMBED_DIM).astype(np.float32)
        rid = f"new-id-{i}"
        new_rows.append((rid, _vec_to_blob(v)))
        idx.upsert(rid, v)

    combined_rows = base_rows + new_rows

    fresh = ExactCosineIndex(embed_dim=EMBED_DIM)
    fresh.build(combined_rows)

    for cue_seed in range(10):
        cue = _random_cue(seed=30_000 + cue_seed)
        expected = fresh.top_k(cue, 20)
        got = idx.top_k(cue, 20)
        assert got == expected, (
            f"cue_seed={cue_seed}: upsert-new result diverges from fresh rebuild\n"
            f"  expected={expected}\n  got={got}"
        )


def test_upsert_replace_existing_id_overwrites_vector():
    rows = _random_rows(10, seed=40)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)
    before_len = len(idx)

    target_id, old_blob = rows[3]
    old_vec = np.frombuffer(old_blob, dtype=np.float32)

    new_vec = _random_cue(seed=999)
    idx.upsert(target_id, new_vec)

    assert len(idx) == before_len

    old_top = idx.top_k(old_vec, 1)
    assert old_top is not None
    top_id, top_score = old_top[0]
    if top_id == target_id:
        assert top_score < 0.999, (
            "old vector still scores ~1.0 against the replaced id "
            f"(score={top_score}) — upsert did not overwrite in place"
        )

    new_top = idx.top_k(new_vec, 1)
    assert new_top is not None
    new_top_id, new_top_score = new_top[0]
    assert new_top_id == target_id
    assert new_top_score > 0.999, (
        f"new vector does not score ~1.0 against the replaced id "
        f"(score={new_top_score})"
    )


def test_capacity_growth_all_rows_answered_exactly():
    base_rows = _random_rows(4, seed=50)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(base_rows)

    rng = np.random.default_rng(51)
    grown_rows = list(base_rows)
    for i in range(100):
        v = rng.random(EMBED_DIM).astype(np.float32)
        rid = f"grown-{i}"
        grown_rows.append((rid, _vec_to_blob(v)))
        idx.upsert(rid, v)

    assert len(idx) == 104

    fresh = ExactCosineIndex(embed_dim=EMBED_DIM)
    fresh.build(grown_rows)

    cue = _random_cue(seed=52)
    expected = fresh.top_k(cue, 104)
    got = idx.top_k(cue, 104)
    assert got == expected


def test_zero_norm_row_accepted_and_never_raises_or_outranks():
    rows = _random_rows(20, seed=60)
    zero_vec = np.zeros(EMBED_DIM, dtype=np.float32)
    rows.append(("zero-id", _vec_to_blob(zero_vec)))

    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)

    cue = _random_cue(seed=61)
    got = idx.top_k(cue, len(rows))
    assert got is not None

    zero_score = dict(got)["zero-id"]
    assert zero_score == 0.0

    scores_by_id = dict(got)
    positive_scores = [s for rid, s in scores_by_id.items() if rid != "zero-id" and s > 0]
    if positive_scores:
        zero_rank = [rid for rid, _ in got].index("zero-id")
        best_positive_rank = min(
            [rid for rid, _ in got].index(rid)
            for rid in scores_by_id
            if rid != "zero-id" and scores_by_id[rid] > 0
        )
        assert zero_rank > best_positive_rank, (
            "zero-norm row ranked above a positive-cos row"
        )

    idx.upsert("zero-id-2", zero_vec)
    got2 = idx.top_k(cue, len(idx))
    assert got2 is not None
    assert dict(got2)["zero-id-2"] == 0.0


def test_nonfinite_row_build_coerced_to_zeros_and_counted():
    clean_rows = _random_rows(20, seed=80)
    nan_row = ("nan-id", _vec_to_blob(np.full(EMBED_DIM, np.nan, dtype=np.float32)))
    inf_row = ("inf-id", _vec_to_blob(np.full(EMBED_DIM, np.inf, dtype=np.float32)))
    rows = clean_rows + [nan_row, inf_row]

    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)
    assert idx.coerced_row_total == 2

    cue = _random_cue(seed=81)
    got = idx.top_k(cue, len(rows))
    assert got is not None
    scores = dict(got)
    assert scores["nan-id"] == 0.0
    assert scores["inf-id"] == 0.0

    order_ids = [rid for rid, _ in got]
    positive_ids = [rid for rid in order_ids if rid not in ("nan-id", "inf-id") and scores[rid] > 0]
    if positive_ids:
        best_positive_rank = min(order_ids.index(rid) for rid in positive_ids)
        assert order_ids.index("nan-id") > best_positive_rank
        assert order_ids.index("inf-id") > best_positive_rank

    clean_idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    clean_idx.build(clean_rows)
    clean_scores = dict(clean_idx.top_k(cue, len(clean_rows)))
    for rid, score in clean_scores.items():
        assert scores[rid] == score


def test_nonfinite_row_upsert_coerced_and_counted():
    rows = _random_rows(20, seed=82)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)
    before = idx.coerced_row_total

    nan_vec = np.full(EMBED_DIM, np.nan, dtype=np.float32)
    idx.upsert("nan-upsert-id", nan_vec)

    assert idx.coerced_row_total == before + 1

    cue = _random_cue(seed=83)
    got = idx.top_k(cue, len(idx))
    assert got is not None
    scores = dict(got)
    assert scores["nan-upsert-id"] == 0.0

    clean_idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    clean_idx.build(rows)
    clean_scores = dict(clean_idx.top_k(cue, len(rows)))
    for rid, score in clean_scores.items():
        assert scores[rid] == score


def test_nonfinite_cue_fully_coerced_no_nan_scores():
    rows = _random_rows(30, seed=84)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)
    before = idx.coerced_cue_total

    nan_cue = np.full(EMBED_DIM, np.nan, dtype=np.float32)
    for _ in range(3):
        got = idx.top_k(nan_cue, 10)
        assert got is not None
        scores = [s for _, s in got]
        assert not any(np.isnan(s) for s in scores)
        assert all(s == 0.0 for s in scores)

    assert idx.coerced_cue_total == before + 3


def test_partial_nonfinite_cue_keeps_finite_direction():
    rows = _random_rows(30, seed=85)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)

    rng = np.random.default_rng(86)
    cue = rng.random(EMBED_DIM).astype(np.float32)
    cue[:10] = np.nan
    cue[10:15] = np.inf

    got = idx.top_k(cue, 10)
    assert got is not None
    scores = [s for _, s in got]
    assert not any(np.isnan(s) for s in scores)
    assert any(s != 0.0 for s in scores), (
        "partial-nonfinite cue produced an all-zero ranking"
    )

    coerced_cue = cue.copy()
    coerced_cue[:15] = 0.0
    expected = _brute_force_top_k(rows, coerced_cue, 10)
    assert [i for i, _ in got] == [i for i, _ in expected]


def _first_float32_value_with_nonzero_norm(dim: int) -> float:
    for exponent in range(-46, -9):
        candidate = 10.0**exponent
        vec = np.zeros(dim, dtype=np.float32)
        vec[0] = candidate
        if float(np.linalg.norm(vec)) != 0.0:
            return candidate
    raise AssertionError("no nonzero-norm value found in the probed exponent range")


def test_near_zero_nonzero_norm_row_matmul_reproduction_attempt():
    tiny = _first_float32_value_with_nonzero_norm(EMBED_DIM)
    degenerate = np.zeros(EMBED_DIM, dtype=np.float32)
    degenerate[0] = tiny
    assert float(np.linalg.norm(degenerate)) != 0.0, "row must clear the exact-zero-norm guard"

    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build([("degenerate-id", _vec_to_blob(degenerate))])

    cue = _random_cue(seed=90)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = idx.top_k(cue, 1)
    assert got is not None
    assert np.isfinite(got[0][1])


def test_rebuild_then_query_matmul_reproduction_attempt():
    tiny = _first_float32_value_with_nonzero_norm(EMBED_DIM)
    degenerate = np.zeros(EMBED_DIM, dtype=np.float32)
    degenerate[0] = tiny
    clean_rows = _random_rows(20, seed=91)

    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    cue = _random_cue(seed=92)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        idx.build(clean_rows + [("degenerate-id", _vec_to_blob(degenerate))])
        got = idx.top_k(cue, len(clean_rows) + 1)
    assert got is not None
    assert all(np.isfinite(score) for _, score in got)


def test_healthy_normalization_bit_identical():
    from iai_mcp.store._exact_index import _normalize_row

    rng = np.random.default_rng(87)
    vecs = [rng.standard_normal(EMBED_DIM).astype(np.float32) for _ in range(300)]

    for v in vecs:
        unit, coerced = _normalize_row(v)
        assert coerced is False
        norm = float(np.linalg.norm(v))
        ref = (
            np.zeros_like(v, dtype=np.float32)
            if norm == 0.0
            else (v / norm).astype(np.float32)
        )
        assert unit.tobytes() == ref.tobytes()

    rows = [(f"healthy-{i}", _vec_to_blob(v)) for i, v in enumerate(vecs)]
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(rows)
    idx.top_k(vecs[0], 5)
    idx.upsert("healthy-extra", vecs[1])

    assert idx.coerced_cue_total == 0
    assert idx.coerced_row_total == 0


def test_build_upsert_bit_identical_same_vector():
    v = _random_cue(seed=88)

    built_idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    built_idx.build([("same-id", _vec_to_blob(v))])

    upsert_idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    upsert_idx.build([("seed-id", _vec_to_blob(_random_cue(seed=89)))])
    upsert_idx.upsert("same-id", v)

    built_row = built_idx._m[built_idx._id_to_row["same-id"]]
    upsert_row = upsert_idx._m[upsert_idx._id_to_row["same-id"]]
    assert built_row.tobytes() == upsert_row.tobytes()


def test_thread_safety_writer_upsert_reader_top_k():
    base_rows = _random_rows(50, seed=70)
    idx = ExactCosineIndex(embed_dim=EMBED_DIM)
    idx.build(base_rows)

    errors: list[BaseException] = []
    stop = threading.Event()

    def _writer():
        try:
            rng = np.random.default_rng(71)
            for i in range(200):
                v = rng.random(EMBED_DIM).astype(np.float32)
                idx.upsert(f"writer-{i}", v)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            stop.set()

    def _reader():
        try:
            cue = _random_cue(seed=72)
            while not stop.is_set():
                got = idx.top_k(cue, 20)
                if got is None:
                    continue
                scores = [s for _, s in got]
                assert scores == sorted(scores, reverse=True), (
                    f"reader observed non-descending scores: {scores}"
                )
                ids = [i for i, _ in got]
                assert len(ids) == len(set(ids)), (
                    f"reader observed duplicate ids: {ids}"
                )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    writer_thread = threading.Thread(target=_writer)
    reader_thread = threading.Thread(target=_reader)
    writer_thread.start()
    reader_thread.start()
    writer_thread.join(timeout=30)
    stop.set()
    reader_thread.join(timeout=30)

    assert not errors, f"thread-safety test raised: {errors}"
    assert len(idx) == 250


def test_module_imports_no_hippo_or_store_machinery():
    import ast
    import iai_mcp.store._exact_index as mod

    src = ast.parse(open(mod.__file__).read())
    imported_names: set[str] = set()
    for node in ast.walk(src):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.add(node.module.split(".")[0])

    forbidden = {"hippo", "sqlite3", "hnswlib"}
    for name in imported_names:
        assert "hippo" not in name.lower(), f"module imports hippo-adjacent name: {name}"
        assert name not in forbidden, f"module imports forbidden dependency: {name}"

    for name in imported_names:
        assert "crypto" not in name.lower(), f"module imports crypto machinery: {name}"

    allowed_stdlib = {
        "__future__",
        "threading",
        "typing",
        "struct",
        "dataclasses",
        "math",
    }
    for name in imported_names:
        assert name == "numpy" or name in allowed_stdlib, (
            f"module imports unexpected dependency: {name} "
            "(only numpy + stdlib are permitted)"
        )


def test_module_import_does_not_pull_in_hippo_subprocess():
    import subprocess

    code = (
        "import sys\n"
        "import importlib.util\n"
        "import iai_mcp.store as _store_pkg\n"
        "before = set(sys.modules)\n"
        "spec = importlib.util.spec_from_file_location(\n"
        "    '_exact_index_standalone',\n"
        "    _store_pkg.__path__[0] + '/_exact_index.py',\n"
        ")\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "after = set(sys.modules) - before\n"
        "bad = [m for m in after if 'hippo' in m.lower()]\n"
        "assert not bad, f'hippo module(s) newly loaded by the module body: {bad}'\n"
        "assert 'sqlite3' not in after, 'sqlite3 newly loaded by the module body'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"subprocess import check failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    )
    assert "OK" in result.stdout


def test_tie_tolerant_comparison_accepts_intra_tie_flip_and_rejects_real_errors():
    expected = [
        ("a", 0.90),
        ("b", 0.70),
        ("c", 0.50000000),
        ("d", 0.49999995),
        ("e", 0.30),
    ]

    intra_tie_flip = [
        ("a", 0.90),
        ("b", 0.70),
        ("d", 0.49999995),
        ("c", 0.50000000),
        ("e", 0.30),
    ]
    _assert_top_k_tie_tolerant(expected, intra_tie_flip, k=5, cue_seed=0)

    real_rank_error = [
        ("e", 0.30),
        ("b", 0.70),
        ("c", 0.50000000),
        ("d", 0.49999995),
        ("a", 0.90),
    ]
    with pytest.raises(AssertionError):
        _assert_top_k_tie_tolerant(expected, real_rank_error, k=5, cue_seed=0)

    membership_error = [
        ("a", 0.90),
        ("b", 0.70),
        ("z", 0.50000000),
        ("d", 0.49999995),
        ("e", 0.30),
    ]
    with pytest.raises(AssertionError):
        _assert_top_k_tie_tolerant(expected, membership_error, k=5, cue_seed=0)

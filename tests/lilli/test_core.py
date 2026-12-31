from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from iai_mcp.lilli.core.seed import hv_from_seed, seed_from_str
from iai_mcp.lilli.core.projection import P, P_SHA256_HASH, project
from iai_mcp.lilli.core.similarity import cosine_packed, hamming, jaccard


def test_seed_from_str_deterministic() -> None:
    s1 = seed_from_str("a", "b")
    s2 = seed_from_str("a", "b")
    assert s1 == s2


def test_seed_from_str_cross_process_stable() -> None:
    cmd = [
        sys.executable,
        "-c",
        "from iai_mcp.lilli.core.seed import seed_from_str; print(seed_from_str('iai', 'mcp'))",
    ]
    r1 = subprocess.run(cmd, capture_output=True, text=True, check=True)
    r2 = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert r1.stdout.strip() == r2.stdout.strip()
    assert r1.stdout.strip() != ""


def test_hv_from_seed_length_4096() -> None:
    assert len(hv_from_seed(0, 4096)) == 512


def test_hv_from_seed_length_10000() -> None:
    assert len(hv_from_seed(0, 10000)) == 1250


def test_hv_from_seed_length_2048() -> None:
    assert len(hv_from_seed(0, 2048)) == 256


def test_hv_from_seed_deterministic() -> None:
    hv1 = hv_from_seed(42, 4096)
    hv2 = hv_from_seed(42, 4096)
    assert hv1 == hv2


def test_hv_from_seed_rejects_zero_D() -> None:
    with pytest.raises(ValueError):
        hv_from_seed(0, 0)


def test_projection_matrix_is_locked() -> None:
    assert P.shape == (384, 10000)
    assert P.dtype.name == "float32"


def test_projection_matrix_cross_process_stable() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "from iai_mcp.lilli.core.projection import P; "
            "import hashlib; "
            "print(hashlib.sha256(P.tobytes()).hexdigest())"
        ),
    ]
    r1 = subprocess.run(cmd, capture_output=True, text=True, check=True)
    r2 = subprocess.run(cmd, capture_output=True, text=True, check=True)
    h1 = r1.stdout.strip()
    h2 = r2.stdout.strip()
    assert h1 == h2, f"P hash mismatch across processes: {h1} vs {h2}"
    assert len(h1) == 64, f"Expected 64-hex digest, got len={len(h1)}"


def test_projection_matrix_full_sha256_locked() -> None:
    actual = hashlib.sha256(P.tobytes()).hexdigest()
    assert P_SHA256_HASH != "BOOTSTRAP_PENDING", (
        "P_SHA256_HASH is still BOOTSTRAP_PENDING -- bootstrap procedure was not completed"
    )
    assert len(P_SHA256_HASH) == 64, (
        f"P_SHA256_HASH must be a 64-hex-char string, got len={len(P_SHA256_HASH)}"
    )
    assert actual == P_SHA256_HASH, (
        f"P matrix has drifted: "
        f"expected {P_SHA256_HASH}, got {actual}"
    )


def test_projection_dot_product() -> None:
    emb = np.zeros(384, dtype=np.float32)
    result = project(emb)
    assert result.shape == (10000,)
    assert result.dtype.name == "float32"
    np.testing.assert_array_equal(result, np.zeros(10000, dtype=np.float32))


def test_projection_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError):
        project(np.zeros(383, dtype=np.float32))


def test_similarity_hamming_identical() -> None:
    assert hamming(b"\x00" * 125, b"\x00" * 125) == 0.0


def test_similarity_hamming_opposite() -> None:
    assert hamming(b"\xff" * 125, b"\x00" * 125) == 1.0


def test_similarity_cosine_packed_identical() -> None:
    buf = np.random.default_rng(7).integers(0, 256, size=1250, dtype=np.uint8).tobytes()
    result = cosine_packed(buf, buf)
    assert abs(result - 1.0) < 1e-6, f"Expected ~1.0, got {result}"


def test_similarity_jaccard_basic() -> None:
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5


def test_similarity_jaccard_empty() -> None:
    assert jaccard(set(), set()) == 0.0


def test_lilli_package_no_forbidden_tokens() -> None:
    import re

    _PLAIN_TOKENS = [
        "LILLIHD-",
        "D-TEM",
        "CONN-",
        "MEM-0",
    ]
    _PATTERNS = re.compile(
        r"\bPlan\s+\d+\b|\bPhase\s+\d+\b|\bD-\d+\b"
    )
    lilli_root = (
        pathlib.Path(__file__).parent.parent.parent / "src" / "iai_mcp" / "lilli"
    )
    assert lilli_root.is_dir(), f"lilli/ package directory not found: {lilli_root}"
    violations: list[str] = []
    for py_file in lilli_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for token in _PLAIN_TOKENS:
            if token in text:
                violations.append(f"{py_file}: plain token {token!r}")
        if _PATTERNS.search(text):
            for lineno, line in enumerate(text.splitlines(), start=1):
                if _PATTERNS.search(line):
                    violations.append(f"{py_file}:{lineno}: {line.rstrip()!r}")
    assert not violations, (
        "Forbidden tokens found in lilli/ source:\n"
        + "\n".join(violations)
    )

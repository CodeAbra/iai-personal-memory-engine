from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("LILLI_FSYNC_MODE", "fast")


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


_FORBIDDEN = [
    "aes",
    "gcm",
    "cipher",
    "encrypt",
    "decrypt",
    "crypto",
    "nonce",
    "openssl",
    "aead",
    "key_material",
    "keymaterial",
    "aes_key",
    "ring",
    "chacha",
    "poly1305",
]


def _word_pattern() -> re.Pattern:
    alternation = "|".join(re.escape(tok) for tok in _FORBIDDEN)
    return re.compile(rf"\b({alternation})\b", re.IGNORECASE)


def test_engine_source_has_no_crypto_symbol() -> None:
    src = _repo_root() / "crates" / "lilliengine" / "src"
    assert src.is_dir(), f"expected the engine source dir at {src}"

    files = sorted(src.rglob("*.rs"))
    assert files, "expected at least one .rs source under crates/lilliengine/src/"

    pattern = _word_pattern()
    hits: list[str] = []
    for file in files:
        text = file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = pattern.search(line)
            if m:
                hits.append(f"{file}:{lineno}: forbidden crypto token {m.group(1)!r} -> {line.strip()}")

    assert not hits, (
        "the SQL engine must carry no cryptographic surface (control by absence); found:\n"
        + "\n".join(hits)
    )


def _native_available() -> bool:
    try:
        from iai_mcp_native import engine  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(
    not _native_available(),
    reason="iai_mcp_native.engine submodule not installed (build the native wheel)",
)
def test_count_star_fast_path_through_engine(tmp_path) -> None:
    from iai_mcp_native import engine

    conn = engine.Connection.open(str(tmp_path / "count.db"), 384)
    assert isinstance(conn, engine.Connection)
    conn.execute("CREATE TABLE t (id TEXT NOT NULL, n INTEGER)")
    total = 4000
    conn.execute("BEGIN")
    for i in range(total):
        conn.execute("INSERT INTO t (id, n) VALUES (?, ?)", (f"id-{i}", i))
    conn.execute("COMMIT")

    got = conn.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    assert got == total
    assert isinstance(got, int)

from __future__ import annotations

import re

import tiktoken

_CL100K = None


def _encoder():
    global _CL100K
    if _CL100K is None:
        _CL100K = tiktoken.get_encoding("cl100k_base")
    return _CL100K


_SENTENCE_BOUNDARY = re.compile(r"\.\s+")


def chunk_text(
    text: str, *, target_tokens: int = 256, overlap: int = 48
) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    enc = _encoder()
    token_ids = enc.encode(text)
    if not token_ids:
        return []
    chunks: list[str] = []
    base_stride = max(1, target_tokens - overlap)
    i = 0
    while i < len(token_ids):
        window = token_ids[i : i + target_tokens]
        chunk_str = enc.decode(window).strip()
        snapped = False
        snapped_consumed = base_stride
        if len(window) >= target_tokens:
            m = list(_SENTENCE_BOUNDARY.finditer(chunk_str))
            if m and m[-1].end() >= len(chunk_str) // 2:
                chunk_str = chunk_str[: m[-1].end()].rstrip()
                snapped_consumed = len(enc.encode(chunk_str))
                snapped = True
        if chunk_str:
            chunks.append(chunk_str)
        if snapped:
            step = min(base_stride, max(1, snapped_consumed - overlap))
        else:
            step = base_stride
        i += step

    MIN = 12
    if len(chunks) >= 2 and len(chunks[-1]) < MIN:
        chunks[-2] = (chunks[-2] + " " + chunks[-1]).strip()
        chunks.pop()
    if len(chunks) == 1 and len(chunks[0]) < MIN:
        return []
    return chunks

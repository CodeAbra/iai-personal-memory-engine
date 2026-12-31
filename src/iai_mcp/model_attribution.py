from __future__ import annotations

MODEL_LABEL_MAX_CHARS = 80


def normalize_model(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = "".join(
        char for char in value if char.isalnum() or char in " ._:/+-"
    )
    normalized = " ".join(normalized.split())
    return normalized[:MODEL_LABEL_MAX_CHARS] or None

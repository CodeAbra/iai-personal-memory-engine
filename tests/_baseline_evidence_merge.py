from __future__ import annotations

_REQUIRED_EVIDENCE_FIELDS = ("reproduced", "shape", "miss_rate", "recall_served_rank")


class _IncompleteEvidenceError(Exception):
    pass


def _merge_and_validate_evidence(
    existing: dict, new: dict, required_fields: tuple = _REQUIRED_EVIDENCE_FIELDS,
) -> dict:
    merged = dict(existing)
    incomplete: dict = {}
    for driver, fields in new.items():
        merged[driver] = {**merged.get(driver, {}), **fields}
        missing = [f for f in required_fields if f not in fields]
        if missing:
            incomplete[driver] = missing
    if incomplete:
        raise _IncompleteEvidenceError(f"incomplete field set written this run for {incomplete}")
    return merged

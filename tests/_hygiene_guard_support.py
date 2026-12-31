from __future__ import annotations

import ast


def own_detector_ranges(text: str) -> set[int]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    lines = text.splitlines()
    ranges: set[int] = set()
    for node in ast.walk(tree):
        value = getattr(node, "value", None)
        if not isinstance(value, ast.Call):
            continue
        func = value.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr == "compile"
            and isinstance(func.value, ast.Name)
            and func.value.id == "re"
        ):
            continue
        start, end = node.lineno, getattr(node, "end_lineno", node.lineno)
        cursor = start - 1
        if cursor >= 1 and not lines[cursor - 1].strip():
            cursor -= 1
        while cursor >= 1 and lines[cursor - 1].lstrip().startswith("#"):
            cursor -= 1
        ranges.update(range(cursor + 1, end + 1))
    return ranges

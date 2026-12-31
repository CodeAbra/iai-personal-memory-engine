from __future__ import annotations

import ast


def unreadable_fact(path: str) -> dict:
    return {
        "path": path,
        "parse_ok": False,
        "defs": [],
        "refs": [],
        "calls": [],
        "imports": [],
    }


def extract_facts(path: str, source: str) -> dict:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return unreadable_fact(path)

    defs: list[dict] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.append({"name": node.name, "line": node.lineno, "kind": "function"})
        elif isinstance(node, ast.ClassDef):
            defs.append({"name": node.name, "line": node.lineno, "kind": "class"})

    calls: list[dict] = []
    call_func_ids: "set[int]" = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.append({"name": node.func.id, "line": node.lineno})
            call_func_ids.add(id(node.func))

    refs: list[dict] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and id(node) not in call_func_ids
        ):
            refs.append({"name": node.id, "line": node.lineno})

    imports: list[dict] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(
                    {
                        "name": alias.asname or alias.name,
                        "module": None,
                        "line": node.lineno,
                        "wildcard": False,
                    }
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    imports.append(
                        {"name": None, "module": node.module, "line": node.lineno, "wildcard": True}
                    )
                else:
                    imports.append(
                        {
                            "name": alias.asname or alias.name,
                            "module": node.module,
                            "line": node.lineno,
                            "wildcard": False,
                        }
                    )

    return {
        "path": path,
        "parse_ok": True,
        "defs": defs,
        "refs": refs,
        "calls": calls,
        "imports": imports,
    }

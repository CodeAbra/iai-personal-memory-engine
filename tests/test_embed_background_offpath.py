from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src" / "iai_mcp"

FORBIDDEN_MODULES = ("iai_mcp_native", "iai_mcp.tools.embed_worker")

ENTRYPOINTS = [
    (SRC / "tools" / "__init__.py", "index_paths"),
    (SRC / "tools" / "__init__.py", "index_symbols"),
    (SRC / "tools" / "__init__.py", "index_xref"),
    (SRC / "tools" / "__init__.py", "index_both"),
    (SRC / "tools" / "__init__.py", "index_all"),
    (SRC / "tools_cli.py", "_cmd_index"),
    (SRC / "cli" / "_tools.py", "cmd_tools_index"),
]


def _module_file(dotted: str) -> "Path | None":
    if dotted.split(".")[0] != "iai_mcp":
        return None
    rel = Path(*dotted.split("."))
    candidate_pkg = REPO / "src" / rel / "__init__.py"
    if candidate_pkg.exists():
        return candidate_pkg
    candidate_mod = (REPO / "src" / rel).with_suffix(".py")
    if candidate_mod.exists():
        return candidate_mod
    return None


def _imported_module_names(tree: ast.AST) -> "set[str]":
    names: "set[str]" = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module)
    return names


def _module_level_imports(tree: ast.Module) -> "set[str]":
    names: "set[str]" = set()

    def walk_body(body: "list[ast.stmt]") -> None:
        for node in body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    names.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    names.add(node.module)
            elif isinstance(node, (ast.If, ast.Try)):
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(node, attr, None)
                    if sub:
                        walk_body(sub)
                if isinstance(node, ast.Try):
                    for handler in node.handlers:
                        walk_body(handler.body)

    walk_body(tree.body)
    return names


def _find_function(tree: ast.Module, name: str) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"function {name!r} not found")


def _is_forbidden(name: str, forbidden: str) -> bool:
    return name == forbidden or name.startswith(f"{forbidden}.")


def _reachable_modules(start_names: "set[str]") -> "set[str]":
    visited: "set[str]" = set()
    queue = list(start_names)
    while queue:
        name = queue.pop()
        if name in visited:
            continue
        visited.add(name)
        mod_file = _module_file(name)
        if mod_file is None:
            continue
        tree = ast.parse(mod_file.read_text(encoding="utf-8"), filename=str(mod_file))
        for imported in _module_level_imports(tree):
            if imported not in visited:
                queue.append(imported)
    return visited


def test_index_hot_path_never_reaches_embed_worker_or_brain_embedder() -> None:
    for path, func_name in ENTRYPOINTS:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        func_node = _find_function(tree, func_name)
        direct_imports = _imported_module_names(func_node)

        for forbidden in FORBIDDEN_MODULES:
            hit = {n for n in direct_imports if _is_forbidden(n, forbidden)}
            assert not hit, (
                f"{path.relative_to(REPO)}::{func_name} directly imports {forbidden}: {hit}"
            )

        reachable = _reachable_modules(direct_imports)
        for forbidden in FORBIDDEN_MODULES:
            hit = {n for n in reachable if _is_forbidden(n, forbidden)}
            assert not hit, (
                f"{path.relative_to(REPO)}::{func_name} transitively reaches {forbidden} "
                f"via: {sorted(reachable)}"
            )


def test_index_all_does_not_publish_the_vector_lane() -> None:
    path = SRC / "tools" / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    func_node = _find_function(tree, "index_all")

    call_attrs = {
        node.func.attr
        for node in ast.walk(func_node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    forbidden_calls = {"index_vectors", "search_vector"}
    hit = call_attrs & forbidden_calls
    assert not hit, f"index_all must not call vector-lane natives, found: {hit}"


def test_warm_latency_sampling_emits_median_and_p95(tmp_path: Path) -> None:
    from iai_mcp.tools.embed_worker import _percentiles, warm_latency

    known = [50.0, 10.0, 30.0, 40.0, 20.0]
    pct = _percentiles(known)
    assert pct["median"] == 30.0
    assert pct["p95"] == 50.0

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    n_files = 5
    paths = []
    for i in range(n_files):
        p = corpus / f"file_{i}.py"
        p.write_text(f"def f_{i}(): return {i}\n")
        paths.append(str(p))

    call_count = {"n": 0}

    def stub_encode(text: str) -> "list[float]":
        call_count["n"] += 1
        return [0.0, 1.0, 0.0]

    result = warm_latency(paths, encode=stub_encode)

    assert call_count["n"] == n_files + 1, (
        "expected one discarded cold call plus one timed call per sampled file"
    )
    assert result["n"] == n_files
    assert result["floor"] is True
    assert "median_ms" in result and "p95_ms" in result
    assert isinstance(result["median_ms"], float)
    assert isinstance(result["p95_ms"], float)
    assert result["median_ms"] >= 0.0
    assert result["p95_ms"] >= result["median_ms"] - 1e-9


@pytest.mark.perf
def test_warm_latency_real_corpus_floor() -> None:
    from iai_mcp.tools.embed_worker import warm_latency

    sample = sorted(SRC.rglob("*.py"))[:50]
    result = warm_latency([str(p) for p in sample])
    assert result["floor"] is True
    assert result["n"] == len(sample)

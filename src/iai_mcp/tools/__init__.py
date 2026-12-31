from __future__ import annotations

from pathlib import Path

_DEFAULT_IAI_ROOT = Path.home() / ".iai-mcp"

COMMAND_OUTPUT_STORE_DIRNAME = "tools-output"


def default_store_root() -> Path:
    return _DEFAULT_IAI_ROOT / "tools"


def default_command_output_store_root() -> Path:
    """Deliberately a SEPARATE root from `default_store_root()` -- command output must never contaminate source-code BM25 term statistics."""
    return _DEFAULT_IAI_ROOT / COMMAND_OUTPUT_STORE_DIRNAME


def is_command_output_store_root(root: Path) -> bool:
    return root.name == COMMAND_OUTPUT_STORE_DIRNAME


DEPENDENCY_STORE_DIRNAME = "tools-deps"


def default_dependency_store_root() -> Path:
    return _DEFAULT_IAI_ROOT / DEPENDENCY_STORE_DIRNAME


class DependencySegmentError(ValueError):
    pass

def validate_dependency_segment(value: str, *, label: str) -> None:
    if not value:
        raise DependencySegmentError(f"dependency {label} must not be empty")
    if value.startswith("-"):
        raise DependencySegmentError(f"dependency {label} must not start with '-': {value!r}")
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts or len(candidate.parts) != 1:
        raise DependencySegmentError(
            f"dependency {label} is not a single safe path segment: {value!r}"
        )


def dependency_store_root_for(
    ecosystem: str, package: str, *, root: "Path | None" = None
) -> Path:
    validate_dependency_segment(ecosystem, label="ecosystem")
    validate_dependency_segment(package, label="package")
    base = root or default_dependency_store_root()
    return base / ecosystem / package


def index_paths(paths: list[str], *, store_root: "Path | None" = None) -> int:
    import iai_mcp_tools_core as _native

    root = store_root or default_store_root()
    root.mkdir(parents=True, exist_ok=True)
    if is_command_output_store_root(root):
        from iai_mcp.tools import secret_gate

        paths, _refused = secret_gate.gate_paths_for_command_output(paths)
    decodable: list[str] = []
    for p in paths:
        path = Path(p).resolve()
        try:
            path.read_bytes().decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        decodable.append(str(path))
    _native.index_paths(str(root), decodable)
    return len(decodable)


def search(
    query: str, *, k: int = 10, store_root: "Path | None" = None
) -> list[tuple[str, float]]:
    import iai_mcp_tools_core as _native

    root = store_root or default_store_root()
    return _native.search(str(root), query, k)


def manifest_scope(store_root: "Path | None" = None) -> dict:
    import iai_mcp_tools_core as _native

    root = store_root or default_store_root()
    n_files, generation = _native.manifest_stats(str(root))
    return {"n_files": n_files, "generation": generation}


def search_with_scope(
    query: str, *, k: int = 10, store_root: "Path | None" = None
) -> "tuple[list[tuple[str, float]], dict]":
    import iai_mcp_tools_core as _native

    root = store_root or default_store_root()
    hits, n_files, generation = _native.search_with_scope(str(root), query, k)
    return hits, {"n_files": n_files, "generation": generation}


SNIPPET_LINE_CAP = 10
SNIPPET_TOTAL_BYTE_BUDGET = 24 * 1024


def _resolve_snippet_read_path(
    hit_path: str, abs_paths: "dict[str, str] | None" = None
) -> str:
    p = Path(hit_path)
    if p.is_absolute():
        return str(p)
    if abs_paths is not None:
        resolved = abs_paths.get(hit_path)
        if resolved is not None:
            return resolved
    raise RuntimeError(f"no absolute path recorded for normalized hit path {hit_path!r}")


def attach_snippets(
    hits: list[tuple[str, float]],
    query: str,
    *,
    line_cap: int = SNIPPET_LINE_CAP,
    total_byte_budget: int = SNIPPET_TOTAL_BYTE_BUDGET,
    abs_paths: "dict[str, str] | None" = None,
) -> list[dict]:
    import iai_mcp_tools_core as _native

    out: list[dict] = []
    used_bytes = 0
    budget_exhausted = False
    for path, score in hits:
        try:
            read_path = _resolve_snippet_read_path(path, abs_paths=abs_paths)
            line_start, line_end, snippet, elided_lines = _native.extract_snippet(
                read_path, query, line_cap
            )
        except RuntimeError:
            line_start, line_end, snippet, elided_lines = 0, 0, "", 0

        window_lines = (line_end - line_start + 1) if line_end > 0 else 0
        if not budget_exhausted:
            snippet_bytes = len(snippet.encode("utf-8"))
            if used_bytes + snippet_bytes > total_byte_budget:
                budget_exhausted = True
            else:
                used_bytes += snippet_bytes
        budget_elided_lines = 0
        if budget_exhausted:
            snippet = ""
            budget_elided_lines = window_lines

        out.append(
            {
                "path": path,
                "score": score,
                "line_start": line_start,
                "line_end": line_end,
                "snippet": snippet,
                "elided_lines": elided_lines,
                "budget_elided_lines": budget_elided_lines,
            }
        )
    return out


def search_with_snippets(
    query: str,
    *,
    k: int = 10,
    line_cap: int = SNIPPET_LINE_CAP,
    store_root: "Path | None" = None,
) -> list[dict]:
    hits = search(query, k=k, store_root=store_root)
    return attach_snippets(hits, query, line_cap=line_cap)


def search_with_snippets_and_scope(
    query: str,
    *,
    k: int = 10,
    line_cap: int = SNIPPET_LINE_CAP,
    store_root: "Path | None" = None,
) -> "tuple[list[dict], dict]":
    hits, scope = search_with_scope(query, k=k, store_root=store_root)
    return attach_snippets(hits, query, line_cap=line_cap), scope


def search_literal(literal: str, *, store_root: "Path | None" = None) -> tuple:
    import iai_mcp_tools_core as _native

    root = store_root or default_store_root()
    return _native.scan_literal(str(root), literal)


def default_symbol_store_root() -> Path:
    return default_store_root() / "symbols"


def index_symbols(paths: list[str], *, store_root: "Path | None" = None) -> int:
    import iai_mcp_tools_core as _native

    root = store_root or default_symbol_store_root()
    root.mkdir(parents=True, exist_ok=True)
    decodable: list[str] = []
    for p in paths:
        path = Path(p).resolve()
        try:
            path.read_bytes().decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        decodable.append(str(path))
    _native.index_symbols(str(root), decodable)
    return len(decodable)


def search_symbol(
    query: str, *, k: int = 10, store_root: "Path | None" = None
) -> list[tuple[str, float]]:
    import iai_mcp_tools_core as _native

    root = store_root or default_symbol_store_root()
    return _native.search_symbol(str(root), query, k)


def symbol_manifest_scope(store_root: "Path | None" = None) -> dict:
    import iai_mcp_tools_core as _native

    root = store_root or default_symbol_store_root()
    n_files, generation = _native.symbol_manifest_stats(str(root))
    return {"n_files": n_files, "generation": generation}


def search_symbol_with_scope(
    query: str, *, k: int = 10, store_root: "Path | None" = None
) -> "tuple[list[tuple[str, float]], dict]":
    import iai_mcp_tools_core as _native

    root = store_root or default_symbol_store_root()
    hits, n_files, generation = _native.search_symbol_with_scope(str(root), query, k)
    return hits, {"n_files": n_files, "generation": generation}


def default_xref_store_root() -> Path:
    return default_store_root() / "xref"


def index_xref(paths: list[str], *, store_root: "Path | None" = None) -> int:
    import iai_mcp_tools_core as _native

    root = store_root or default_xref_store_root()
    root.mkdir(parents=True, exist_ok=True)
    decodable: list[str] = []
    for p in paths:
        path = Path(p).resolve()
        try:
            path.read_bytes().decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        decodable.append(str(path))
    _native.index_xref(str(root), decodable)
    return len(decodable)


def search_xref(
    query: str,
    *,
    k: int = 10,
    store_root: "Path | None" = None,
    xref_store_root: "Path | None" = None,
) -> list[tuple[str, float]]:
    import iai_mcp_tools_core as _native

    root = store_root or default_store_root()
    xref_root = xref_store_root or default_xref_store_root()
    return _native.search_xref(str(root), str(xref_root), query, k)


def importers_for_symbol(
    name: str,
    *,
    def_path: "str | None" = None,
    k: int = 200,
    xref_store_root: "Path | None" = None,
) -> "tuple[list[tuple[str, str]], list[str], bool, bool]":
    """Callers MUST derive "no importers" status from `has_resolved`, never from `hits` being empty -- `hits` reflects the `k`-bounded page, `has_resolved` reflects ground truth."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    import iai_mcp_tools_core as _native

    xref_root = xref_store_root or default_xref_store_root()
    rows = _native.definitions_for_reference(str(xref_root), name)

    def_path_normalized = str(Path(def_path).resolve()) if def_path is not None else None
    resolved_all = [
        (from_path, kind)
        for (from_path, to_path, kind) in rows
        if to_path is not None and (def_path_normalized is None or to_path == def_path_normalized)
    ]
    unresolved_all = [from_path for (from_path, to_path, _kind) in rows if to_path is None]

    hits = resolved_all[:k]
    unresolved = unresolved_all[:k]
    truncated = len(resolved_all) > k or len(unresolved_all) > k
    return hits, unresolved, truncated, bool(resolved_all)


def default_ast_store_root() -> Path:
    return default_store_root() / "ast"


_PYTHON_SUFFIX = ".py"


def goto_definition(
    name: str,
    *,
    from_path: str,
    ast_store_root: "Path | None" = None,
) -> dict:
    if not Path(from_path).suffix == _PYTHON_SUFFIX:
        return {
            "query": name,
            "lane": "goto-def",
            "from_path": from_path,
            "hits": [],
            "status": "unsupported_language",
        }

    import iai_mcp_tools_core as _native

    root = ast_store_root or default_ast_store_root()
    from_path_resolved = str(Path(from_path).resolve())
    status, def_path, line = _native.goto_definition(str(root), name, from_path_resolved)

    hits = [{"path": def_path, "line": line}] if status == "resolved" else []
    return {
        "query": name,
        "lane": "goto-def",
        "from_path": from_path,
        "hits": hits,
        "status": status,
    }


def find_references(
    name: str,
    *,
    def_path: str,
    k: int = 200,
    ast_store_root: "Path | None" = None,
) -> dict:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    if not Path(def_path).suffix == _PYTHON_SUFFIX:
        return {
            "query": name,
            "lane": "references",
            "def_path": def_path,
            "hits": [],
            "status": "unsupported_language",
        }

    import iai_mcp_tools_core as _native

    root = ast_store_root or default_ast_store_root()
    def_path_resolved = str(Path(def_path).resolve())
    status, rows = _native.find_references(str(root), name, def_path_resolved)

    if status != "hits":
        return {
            "query": name,
            "lane": "references",
            "def_path": def_path,
            "hits": [],
            "status": status,
        }

    resolved_all = [(path, row_status) for (path, row_status) in rows if row_status == "resolved"]
    unresolved_all = [(path, row_status) for (path, row_status) in rows if row_status == "unresolved"]
    truncated = len(resolved_all) > k or len(unresolved_all) > k

    hits = [
        {"path": path, "status": row_status}
        for (path, row_status) in resolved_all[:k] + unresolved_all[:k]
    ]

    payload = {
        "query": name,
        "lane": "references",
        "def_path": def_path,
        "hits": hits,
        "status": "hits",
    }
    if truncated:
        payload["truncated"] = True
    return payload


def index_both(
    paths: list[str],
    *,
    store_root: "Path | None" = None,
    symbol_store_root: "Path | None" = None,
) -> int:
    import iai_mcp_tools_core as _native

    root = store_root or default_store_root()
    symbol_root = symbol_store_root or default_symbol_store_root()
    root.mkdir(parents=True, exist_ok=True)
    symbol_root.mkdir(parents=True, exist_ok=True)
    decodable: list[str] = []
    for p in paths:
        path = Path(p).resolve()
        try:
            path.read_bytes().decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        decodable.append(str(path))
    _native.index_both(str(root), str(symbol_root), decodable)
    return len(decodable)


def default_vector_store_root() -> Path:
    return default_store_root() / "vectors"


def _find_repo_root(start: Path) -> "Path | None":
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _normalize_hit_path(path: str, *, abs_paths: "dict[str, str] | None" = None) -> str:
    p = Path(path)
    if not p.is_absolute():
        return str(p)
    root = _find_repo_root(p)
    if root is None:
        return str(p)
    try:
        rel = str(p.relative_to(root))
    except ValueError:
        return str(p)
    if abs_paths is not None:
        abs_paths[rel] = str(p)
    return rel


def search_vector(
    query_vector: list[float],
    k: int = 10,
    *,
    store_root: "Path | None" = None,
    abs_paths: "dict[str, str] | None" = None,
) -> list[tuple[str, float]]:
    import iai_mcp_tools_core as _native

    root = store_root or default_vector_store_root()
    hits = _native.search_vector(str(root), query_vector, k)
    return [(_normalize_hit_path(path, abs_paths=abs_paths), score) for path, score in hits]


def _dedup_preserve_order(paths: list[str]) -> list[str]:
    seen: "set[str]" = set()
    out: "list[str]" = []
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def _xref_derived_lane(base_lane: "list[str]", xref_all: "list[str]") -> "list[str]":
    base_set = set(base_lane)
    seen: "set[str]" = set()
    derived: "list[str]" = []
    for p in xref_all:
        if p in base_set or p in seen:
            continue
        seen.add(p)
        derived.append(p)
    return derived


EMBED_WORKER_QUERY_TIMEOUT_SECONDS = 120


class EmbedWorkerError(RuntimeError):
    pass

def _embed_query_via_subprocess(text: str) -> "list[float]":
    import json
    import subprocess
    import sys

    try:
        proc = subprocess.run(
            [sys.executable, "-P", "-m", "iai_mcp.tools.embed_worker", "query", text],
            capture_output=True,
            text=True,
            timeout=EMBED_WORKER_QUERY_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as e:
        raise EmbedWorkerError(
            f"embed worker query timed out after {EMBED_WORKER_QUERY_TIMEOUT_SECONDS}s"
        ) from e

    if proc.returncode != 0:
        raise EmbedWorkerError(proc.stderr.strip() or "embed worker failed")

    lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    if not lines:
        raise EmbedWorkerError("embed worker produced no output")
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as e:
        raise EmbedWorkerError(f"embed worker output is not valid JSON: {e}") from e


def search_fused_detailed(
    query: str,
    k: int = 10,
    weak_threshold: "float | None" = None,
    *,
    store_root: "Path | None" = None,
    symbol_store_root: "Path | None" = None,
    xref_store_root: "Path | None" = None,
    vector_store_root: "Path | None" = None,
) -> dict:
    import iai_mcp_tools_core as _native

    root = store_root or default_store_root()
    symbol_root = symbol_store_root or default_symbol_store_root()
    xref_root = xref_store_root or default_xref_store_root()
    vector_root = vector_store_root or default_vector_store_root()

    whole_hits = _native.search(str(root), query, k)
    symbol_hits = _native.search_symbol(str(symbol_root), query, k)
    xref_hits = _native.search_xref(str(root), str(xref_root), query, k)

    abs_paths: "dict[str, str]" = {}
    whole_lane = _dedup_preserve_order(
        [_normalize_hit_path(p, abs_paths=abs_paths) for p, _ in whole_hits]
    )
    symbol_lane = _dedup_preserve_order(
        [_normalize_hit_path(p, abs_paths=abs_paths) for p, _ in symbol_hits]
    )
    xref_all = [_normalize_hit_path(p, abs_paths=abs_paths) for p, _ in xref_hits]
    xref_lane = _xref_derived_lane(whole_lane, xref_all)

    base_lanes = [whole_lane, symbol_lane, xref_lane]
    base_fused = _native.rrf_merge(base_lanes)

    if not _native.gate_is_weak(base_fused, weak_threshold):
        return {
            "hits": base_fused[:k],
            "vector_lane": "not_attempted",
            "reason": None,
            "abs_paths": abs_paths,
        }

    vector_lane_state = "ok"
    reason: "str | None" = None
    vector_hits: "list[tuple[str, float]]" = []
    try:
        query_vector = _embed_query_via_subprocess(query)
        vector_hits = search_vector(query_vector, k=k, store_root=vector_root, abs_paths=abs_paths)
    except RuntimeError as e:
        import sys

        vector_lane_state = "degraded"
        reason = "embed_unavailable" if isinstance(e, EmbedWorkerError) else "index_dimension_mismatch"
        print(
            f"search_fused: vector lane unavailable, continuing without it: {e}",
            file=sys.stderr,
        )
        vector_hits = []

    vector_lane = _dedup_preserve_order([p for p, _ in vector_hits])
    fused = _native.rrf_merge([*base_lanes, vector_lane])
    return {
        "hits": fused[:k],
        "vector_lane": vector_lane_state,
        "reason": reason,
        "abs_paths": abs_paths,
    }


def search_fused(
    query: str,
    k: int = 10,
    weak_threshold: "float | None" = None,
    *,
    store_root: "Path | None" = None,
    symbol_store_root: "Path | None" = None,
    xref_store_root: "Path | None" = None,
    vector_store_root: "Path | None" = None,
) -> list[tuple[str, float]]:
    result = search_fused_detailed(
        query,
        k,
        weak_threshold,
        store_root=store_root,
        symbol_store_root=symbol_store_root,
        xref_store_root=xref_store_root,
        vector_store_root=vector_store_root,
    )
    return result["hits"][:k]


def index_all(
    paths: list[str],
    *,
    store_root: "Path | None" = None,
    symbol_store_root: "Path | None" = None,
    xref_store_root: "Path | None" = None,
    ast_store_root: "Path | None" = None,
) -> int:
    import json
    import sys

    import iai_mcp_tools_core as _native

    root = store_root or default_store_root()
    symbol_root = symbol_store_root or default_symbol_store_root()
    xref_root = xref_store_root or default_xref_store_root()
    ast_root = ast_store_root or default_ast_store_root()
    root.mkdir(parents=True, exist_ok=True)
    symbol_root.mkdir(parents=True, exist_ok=True)
    xref_root.mkdir(parents=True, exist_ok=True)
    if is_command_output_store_root(root):
        from iai_mcp.tools import secret_gate

        paths, _refused = secret_gate.gate_paths_for_command_output(paths)
    decodable: list[str] = []
    for p in paths:
        path = Path(p).resolve()
        try:
            path.read_bytes().decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        decodable.append(str(path))
    _native.index_all(str(root), str(symbol_root), str(xref_root), decodable)

    if not is_command_output_store_root(root):
        from iai_mcp.tools import ast_facts

        py_files = [p for p in decodable if p.endswith(".py")]
        if py_files:
            ast_root.mkdir(parents=True, exist_ok=True)
            stale_py_files = _native.stale_paths(str(ast_root), py_files)
            if stale_py_files:
                files_facts: list[dict] = []
                for p in stale_py_files:
                    try:
                        source = Path(p).read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError) as err:
                        print(
                            f"iai_mcp: could not re-read {p} for AST facts ({err}); "
                            "recording it as parse-failed for this batch",
                            file=sys.stderr,
                        )
                        files_facts.append(ast_facts.unreadable_fact(p))
                        continue
                    files_facts.append(ast_facts.extract_facts(p, source))
                try:
                    _native.index_ast_facts(str(ast_root), json.dumps({"files": files_facts}))
                except Exception as err:
                    print(
                        f"iai_mcp: AST lane publish failed for this batch ({err}); "
                        "skipped -- a later index_all call converges",
                        file=sys.stderr,
                    )

    return len(decodable)

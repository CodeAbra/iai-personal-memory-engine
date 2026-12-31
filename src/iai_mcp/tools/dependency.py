from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

DEPENDENCY_INDEX_MAX_FILES_ENV = "IAI_MCP_DEPENDENCY_INDEX_MAX_FILES"
DEPENDENCY_INDEX_MAX_FILES_DEFAULT = 20000

_PYTHON_RESOLVE_SNIPPET = """
import importlib.util as _u
import site as _site
import sys as _sys

_name = _sys.argv[1]
_spec = _u.find_spec(_name)
if _spec is None:
    raise SystemExit(1)
if _spec.submodule_search_locations:
    _location = list(_spec.submodule_search_locations)[0]
elif _spec.origin:
    _location = _spec.origin
else:
    raise SystemExit(1)
_roots = []
try:
    _roots.extend(_site.getsitepackages())
except Exception:
    pass
try:
    _roots.append(_site.getusersitepackages())
except Exception:
    pass
print(_location)
for _root in _roots:
    print(_root)
"""


class DependencyRequestError(ValueError):
    pass

class AmbiguousDependencyVersionError(ValueError):
    def __init__(self, package: str, matched_versions: "list[str]") -> None:
        self.package = package
        self.matched_versions = matched_versions
        super().__init__(
            f"ambiguous package {package!r}: {len(matched_versions)} versions matched"
        )


def validate_index_target(
    *,
    path: "str | None",
    ecosystem: "str | None",
    package: "str | None",
    project_dir: "str | None",
) -> None:
    dep_fields = (ecosystem, package, project_dir)
    has_dep_any = any(field is not None for field in dep_fields)
    has_dep_all = all(field is not None for field in dep_fields)
    if has_dep_any and not has_dep_all:
        raise DependencyRequestError(
            "index: --ecosystem/--package/--project-dir must all be supplied together"
        )
    has_path = path is not None
    if has_path and has_dep_all:
        raise DependencyRequestError(
            "index: supply either a path or --ecosystem/--package/--project-dir, not both"
        )
    if not has_path and not has_dep_all:
        raise DependencyRequestError(
            "index: supply either a path or --ecosystem/--package/--project-dir"
        )


_PYTHON_VENV_CANDIDATES = (
    Path(".venv") / "bin" / "python3",
    Path("venv") / "bin" / "python3",
    Path(".env") / "bin" / "python3",
    Path("env") / "bin" / "python3",
)


def _python_interpreter_for(project_dir: Path) -> "str | None":
    """Returns None when no known venv shape is found; the caller must treat that as a clean not-found, never substitute its own PATH."""
    for candidate in _PYTHON_VENV_CANDIDATES:
        venv_python = project_dir / candidate
        if venv_python.is_file():
            return str(venv_python)
    return None


_PYTHON_LOCATION_DENYLIST = (
    Path("/tmp"),
    Path("/var/tmp"),
    Path("/etc"),
    Path("/dev"),
    Path("/proc"),
    Path("/sys"),
)


def _is_denied_python_location(location: Path) -> bool:
    for denied in _PYTHON_LOCATION_DENYLIST:
        try:
            location.relative_to(denied.resolve())
            return True
        except (ValueError, OSError):
            continue
    return False


def _resolve_python_package(package: str, project_dir: Path) -> "Path | None":
    interpreter = _python_interpreter_for(project_dir)
    if interpreter is None:
        return None
    try:
        proc = subprocess.run(
            [interpreter, "-I", "-c", _PYTHON_RESOLVE_SNIPPET, package],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None

    lines = [line for line in proc.stdout.splitlines() if line]
    if not lines:
        return None
    location = Path(lines[0]).resolve()
    for root in lines[1:]:
        try:
            location.relative_to(Path(root).resolve())
            return location
        except (ValueError, OSError):
            continue
    if _is_denied_python_location(location):
        return None
    return location


def _resolve_node_package(package: str, project_dir: Path) -> "Path | None":
    current = project_dir.resolve()
    while True:
        node_modules = current / "node_modules"
        candidate = node_modules / package
        if candidate.is_dir():
            resolved = candidate.resolve()
            try:
                resolved.relative_to(node_modules.resolve())
            except (ValueError, OSError):
                return None
            return resolved
        parent = current.parent
        if parent == current:
            return None
        current = parent


def _cargo_home() -> Path:
    override = os.environ.get("CARGO_HOME")
    if override:
        return Path(override)
    return Path.home() / ".cargo"


_RUST_VERSION_SUFFIX_RE = re.compile(r"^\d")


def _resolve_rust_package(package: str) -> "Path | None":
    registry_src = _cargo_home() / "registry" / "src"
    if not registry_src.is_dir():
        return None

    prefix = f"{package}-"
    matches: "list[Path]" = []
    for index_dir in sorted(registry_src.iterdir()):
        if not index_dir.is_dir():
            continue
        for candidate in sorted(index_dir.iterdir()):
            if not candidate.is_dir() or not candidate.name.startswith(prefix):
                continue
            suffix = candidate.name[len(prefix):]
            if _RUST_VERSION_SUFFIX_RE.match(suffix):
                matches.append(candidate)

    if not matches:
        return None
    if len(matches) > 1:
        raise AmbiguousDependencyVersionError(package, sorted(m.name for m in matches))

    resolved = matches[0].resolve()
    try:
        resolved.relative_to(registry_src.resolve())
    except (ValueError, OSError):
        return None
    return resolved


def resolve_package_location(
    ecosystem: str, package: str, project_dir: "str | Path"
) -> "Path | None":
    from iai_mcp.tools import validate_dependency_segment

    validate_dependency_segment(ecosystem, label="ecosystem")
    validate_dependency_segment(package, label="package")

    if ecosystem == "python":
        return _resolve_python_package(package, Path(project_dir))
    if ecosystem == "node":
        return _resolve_node_package(package, Path(project_dir))
    if ecosystem == "rust":
        return _resolve_rust_package(package)
    raise ValueError(f"unsupported ecosystem: {ecosystem!r}")


def _dependency_index_max_files() -> int:
    try:
        return int(
            os.environ.get(
                DEPENDENCY_INDEX_MAX_FILES_ENV, str(DEPENDENCY_INDEX_MAX_FILES_DEFAULT)
            )
        )
    except (TypeError, ValueError):
        return DEPENDENCY_INDEX_MAX_FILES_DEFAULT


def index_dependency(
    ecosystem: str, package: str, project_dir: "str | Path", *, root: "Path | None" = None
) -> "dict[str, Any]":
    from iai_mcp.study import iter_study_files
    from iai_mcp.tools import DependencySegmentError, dependency_store_root_for, index_paths

    try:
        location = resolve_package_location(ecosystem, package, project_dir)
    except AmbiguousDependencyVersionError as exc:
        return {
            "resolved": False,
            "path": None,
            "indexed": 0,
            "truncated": False,
            "store_root": None,
            "ambiguous": True,
            "matched_versions": exc.matched_versions,
        }
    except DependencySegmentError:
        return {
            "resolved": False,
            "path": None,
            "indexed": 0,
            "truncated": False,
            "store_root": None,
        }
    if location is None:
        return {
            "resolved": False,
            "path": None,
            "indexed": 0,
            "truncated": False,
            "store_root": None,
        }

    store_root = dependency_store_root_for(ecosystem, package, root=root)
    cap = _dependency_index_max_files()
    files, skipped_over_cap = iter_study_files(location, max_files=cap, return_skipped=True)
    indexed = index_paths([str(f) for f in files], store_root=store_root)
    return {
        "resolved": True,
        "path": str(location),
        "indexed": indexed,
        "truncated": skipped_over_cap > 0,
        "store_root": str(store_root),
    }


def is_dependency_store_indexed(store_root: Path) -> bool:
    return store_root.is_dir()


DEPENDENCY_WATERMARK_DIRNAME = ".watermarks"
DEPENDENCY_LOCK_STALE_SECONDS_ENV = "IAI_MCP_DEPENDENCY_LOCK_STALE_SECONDS"
DEPENDENCY_LOCK_STALE_SECONDS = 60


def _dependency_lock_stale_seconds() -> int:
    try:
        return int(
            os.environ.get(
                DEPENDENCY_LOCK_STALE_SECONDS_ENV, str(DEPENDENCY_LOCK_STALE_SECONDS)
            )
        )
    except (TypeError, ValueError):
        return DEPENDENCY_LOCK_STALE_SECONDS


_LOCKFILE_NAMES = ("requirements.txt", "poetry.lock", "package-lock.json", "Cargo.lock")


def lockfile_signature(project_dir: "str | Path") -> "str | None":
    base = Path(project_dir)
    for name in _LOCKFILE_NAMES:
        candidate = base / name
        if candidate.is_file():
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            return f"{name}:{digest}"
    return None


def _dependency_watermark_key(ecosystem: str, package: str) -> str:
    return hashlib.sha256(f"{ecosystem}:{package}".encode("utf-8")).hexdigest()


def dependency_watermark_path(
    ecosystem: str, package: str, *, root: "Path | None" = None
) -> Path:
    from iai_mcp.tools import default_dependency_store_root

    base = root or default_dependency_store_root()
    return base / DEPENDENCY_WATERMARK_DIRNAME / _dependency_watermark_key(ecosystem, package)


def dependency_lock_path(ecosystem: str, package: str, *, root: "Path | None" = None) -> Path:
    watermark = dependency_watermark_path(ecosystem, package, root=root)
    return watermark.with_name(watermark.name + ".lock")


def _acquire_dependency_lock(
    lock_dir: Path, *, stale_seconds: "int | None" = None
) -> "str | None":
    """Returns the winning nonce, or None when the caller must skip."""
    if stale_seconds is None:
        stale_seconds = _dependency_lock_stale_seconds()
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    nonce = f"{os.getpid()}-{time.time_ns()}"
    try:
        os.mkdir(lock_dir)
    except FileExistsError:
        try:
            mtime = lock_dir.stat().st_mtime
        except OSError:
            return None
        if time.time() - mtime <= stale_seconds:
            return None
        steal_tmp = lock_dir.with_name(lock_dir.name + f".stale.{os.getpid()}")
        shutil.rmtree(steal_tmp, ignore_errors=True)
        try:
            os.rename(lock_dir, steal_tmp)
        except OSError:
            return None
        shutil.rmtree(steal_tmp, ignore_errors=True)
        try:
            os.mkdir(lock_dir)
        except FileExistsError:
            return None
    owner_file = lock_dir / "owner"
    owner_file.write_text(nonce, encoding="utf-8")
    # A legitimately-stolen lock's original owner must never delete the new holder's lock on
    # its own release -- release only fires when the nonce read back still matches the one
    # this call just wrote.
    if owner_file.read_text(encoding="utf-8") != nonce:
        return None
    return nonce


def _release_dependency_lock(lock_dir: Path, nonce: str) -> None:
    try:
        owner = (lock_dir / "owner").read_text(encoding="utf-8")
    except OSError:
        return
    if owner == nonce:
        shutil.rmtree(lock_dir, ignore_errors=True)


def index_dependency_gated(
    ecosystem: str, package: str, project_dir: "str | Path", *, root: "Path | None" = None
) -> "dict[str, Any]":
    watermark_file = dependency_watermark_path(ecosystem, package, root=root)
    lock_dir = dependency_lock_path(ecosystem, package, root=root)

    nonce = _acquire_dependency_lock(lock_dir)
    if nonce is None:
        return {"reused": True, "resolved": False, "skipped_reason": "locked"}
    try:
        signature = lockfile_signature(project_dir)
        if signature is not None and watermark_file.is_file():
            prior = watermark_file.read_text(encoding="utf-8")
            if prior == signature:
                return {"reused": True, "resolved": True, "skipped_reason": "fresh"}
        report = index_dependency(ecosystem, package, project_dir, root=root)
        if signature is not None and report.get("resolved"):
            watermark_file.parent.mkdir(parents=True, exist_ok=True)
            watermark_file.write_text(signature, encoding="utf-8")
        report["reused"] = False
        return report
    finally:
        _release_dependency_lock(lock_dir, nonce)


def describe_index_outcome(
    ecosystem: str, package: str, report: "dict[str, Any]"
) -> "tuple[str, int]":
    if report.get("reused") and report.get("skipped_reason") == "locked":
        return (
            f"{ecosystem} package {package} reused (skipped_reason=locked, "
            "held by a concurrent indexer)",
            0,
        )
    if report.get("reused") and report.get("skipped_reason") == "fresh":
        return (
            f"{ecosystem} package {package} reused (skipped_reason=fresh, "
            "lockfile unchanged)",
            0,
        )
    if report.get("ambiguous"):
        versions = ", ".join(report.get("matched_versions", []))
        return (
            f"{ecosystem} package {package!r} is ambiguous: "
            f"{len(report.get('matched_versions', []))} versions matched ({versions})",
            1,
        )
    if not report["resolved"]:
        return (f"{ecosystem} package not found: {package}", 1)
    suffix = " (truncated)" if report["truncated"] else ""
    return (
        f"indexed {report['indexed']} files under {report['store_root']} "
        f"for {ecosystem} package {package}{suffix}",
        0,
    )

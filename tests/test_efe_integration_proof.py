from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent))
from test_store import _make

import iai_mcp
from iai_mcp.store import MemoryStore

_SET_CLAUSE = re.compile(
    r"\bUPDATE\b.*?\bSET\b(.*?)(?=\bWHERE\b|$)", re.IGNORECASE | re.DOTALL,
)
_ASSIGNED_STAMP = re.compile(r"\btombstoned_at\s*=\s*([^\s,;)]+)", re.IGNORECASE)


def _sleep_sources() -> list[Path]:
    root = Path(iai_mcp.__file__).parent
    return [
        *sorted((root / "lilli" / "cycle").rglob("*.py")),
        root / "sleep.py",
        root / "maintenance.py",
    ]


def _literal_text(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) else "{}"
            for part in node.values
        )
    return None


def _stamp_writes(tree: ast.AST) -> list[tuple[int, bool]]:
    writes: list[tuple[int, bool]] = []
    fragments = {
        id(part)
        for node in ast.walk(tree) if isinstance(node, ast.JoinedStr)
        for part in node.values
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg != "values" or not isinstance(keyword.value, ast.Dict):
                    continue
                for key, value in zip(keyword.value.keys, keyword.value.values):
                    if isinstance(key, ast.Constant) and key.value == "tombstoned_at":
                        is_none = isinstance(value, ast.Constant) and value.value is None
                        writes.append((value.lineno, is_none))
        if id(node) in fragments:
            continue
        sql = _literal_text(node)
        if sql is None:
            continue
        for clause in _SET_CLAUSE.findall(sql):
            for assigned in _ASSIGNED_STAMP.findall(clause):
                writes.append((node.lineno, assigned.upper() == "NULL"))
    return writes


class TestEFEIntegration:

    def test_pipeline_scoring_includes_stability_bonus(self, tmp_path):
        import iai_mcp.pipeline as pipeline_mod
        import inspect
        source = inspect.getsource(pipeline_mod)
        assert "_stability" in source, "EFE stability variable not in pipeline.py"
        assert "_ig" in source, "EFE information-gain variable not in pipeline.py"
        assert "1.0 - min(float(_stability)" in source, "EFE formula not in pipeline.py"

class TestWALIntegration:

    def test_sleep_code_never_hides_a_record(self):
        sources = _sleep_sources()
        hides: list[str] = []
        un_hides = 0
        for path in sources:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for line, is_un_hide in _stamp_writes(tree):
                if is_un_hide:
                    un_hides += 1
                else:
                    hides.append(f"{path.name}:{line}")

        assert hides == [], f"sleep code hides records at {sorted(hides)}"
        names = {path.name for path in sources}
        required = {
            "_compact.py", "_optimize.py", "chunk.py", "sleep.py", "maintenance.py",
        }
        assert required <= names, f"files not scanned: {sorted(required - names)}"
        assert un_hides >= 2, f"expected the un-hide writes, saw {un_hides}"

    def test_wal_writes_to_file(self, tmp_path):
        from iai_mcp.sleep_wal import SleepWAL
        wal = SleepWAL(path=tmp_path / ".sleep-wal.jsonl")
        entry = wal.begin("tombstone", ["rec-1", "rec-2"])
        assert (tmp_path / ".sleep-wal.jsonl").exists()
        content = (tmp_path / ".sleep-wal.jsonl").read_text()
        data = json.loads(content.strip())
        assert data["operation"] == "tombstone"
        assert data["target_ids"] == ["rec-1", "rec-2"]
        assert data["status"] == "pending"

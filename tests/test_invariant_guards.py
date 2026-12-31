from __future__ import annotations

import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "iai_mcp"

DAEMON_MODULES: tuple[str, ...] = (
    "daemon/__init__.py",
    "daemon/__main__.py",
    "daemon/_watchdog.py",
    "dream.py",
    "identity_audit.py",
    "bedtime.py",
    "claude_cli.py",
    "insight.py",
    "quiet_window.py",
    "daemon_state.py",
    "concurrency.py",
    "hippea_cascade.py",
)


def _existing_daemon_files() -> list[Path]:
    return [SRC / n for n in DAEMON_MODULES if (SRC / n).exists()]


def test_daemon_files_are_actually_scanned():
    scanned = _existing_daemon_files()
    assert scanned, "daemon-side guard scan resolved to an empty file list"
    assert (SRC / "daemon" / "__init__.py") in scanned, (
        "daemon package source is not in the scanned guard list — "
        "the no-paid-API-key / verbatim guards would silently skip it"
    )


def test_no_api_key_in_daemon():
    offenders: list[str] = []
    for f in _existing_daemon_files():
        text = f.read_text()
        if "ANTHROPIC_API_KEY" in text:
            offenders.append(f.name)
    assert not offenders, f"paid-API violation: ANTHROPIC_API_KEY found in {offenders}"


def _all_iai_mcp_files() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def test_no_api_key_anywhere_in_src():
    offenders: list[str] = []
    for f in _all_iai_mcp_files():
        text = f.read_text()
        if "ANTHROPIC_API_KEY" in text:
            offenders.append(str(f.relative_to(SRC.parent.parent)))
    assert not offenders, (
        f"paid-API violation: ANTHROPIC_API_KEY found in {offenders}. "
        "claude_cli.invoke_claude_sync via subscription is the only LLM channel."
    )


def test_no_anthropic_sdk_import_anywhere_in_src():
    import_pattern = re.compile(r"^(?:from anthropic\b|import anthropic\b)", re.MULTILINE)
    offenders: list[tuple[str, list[str]]] = []
    for f in _all_iai_mcp_files():
        text = f.read_text()
        matches = import_pattern.findall(text)
        if matches:
            offenders.append((str(f.relative_to(SRC.parent.parent)), matches))
    assert not offenders, (
        f"paid-API violation: `import anthropic` / `from anthropic` in "
        f"{offenders}. The SDK is not a runtime dependency."
    )


def test_no_anthropic_client_construction_anywhere_in_src():
    offenders: list[tuple[str, str]] = []
    for f in _all_iai_mcp_files():
        text = f.read_text()
        if "anthropic.Anthropic(" in text:
            for line in text.splitlines():
                if "anthropic.Anthropic(" in line:
                    offenders.append(
                        (str(f.relative_to(SRC.parent.parent)), line.strip()),
                    )
    assert not offenders, (
        f"paid-API violation: anthropic.Anthropic() construction in {offenders}"
    )


def test_no_anthropic_messages_sdk_calls_anywhere_in_src():
    forbidden_patterns = (
        "messages.batches.create",
        "messages.batches.retrieve",
        "messages.batches.results",
        ".messages.create(",
    )
    offenders: list[tuple[str, str]] = []
    for f in _all_iai_mcp_files():
        text = f.read_text()
        for pat in forbidden_patterns:
            if pat in text:
                for line in text.splitlines():
                    if pat in line:
                        offenders.append(
                            (str(f.relative_to(SRC.parent.parent)), line.strip()),
                        )
    assert not offenders, (
        f"paid-API violation: Anthropic SDK call pattern in {offenders}"
    )


def test_reconsolidation_critic_does_not_modify_literal_surface():
    f = SRC / "reconsolidation_critic.py"
    assert f.exists(), "reconsolidation_critic.py missing"
    text = f.read_text()
    forbidden = (
        re.compile(r"\.literal_surface\s*="),
        re.compile(r"store\.insert\b"),
        re.compile(r"rec\.literal_surface\s*="),
    )
    offenders: list[str] = []
    for pat in forbidden:
        if pat.search(text):
            offenders.append(pat.pattern)
    assert not offenders, (
        f"cognitive-integrity violation in reconsolidation_critic.py: "
        f"forbidden write patterns {offenders}"
    )


def test_reconsolidation_critic_cap_constant_present():
    from iai_mcp.reconsolidation_critic import MAX_RECORDS_PER_CALL

    assert isinstance(MAX_RECORDS_PER_CALL, int)
    assert 1 <= MAX_RECORDS_PER_CALL <= 200, (
        f"cap drifted: MAX_RECORDS_PER_CALL={MAX_RECORDS_PER_CALL}. "
        "Tunable but must stay bounded — a runaway per-record loop is exactly "
        "what the cap exists to prevent."
    )


def test_no_anthropic_dependency_in_pyproject():
    pyproject = SRC.parent.parent / "pyproject.toml"
    assert pyproject.exists(), "pyproject.toml missing"
    text = pyproject.read_text()
    dep_pattern = re.compile(r'^\s*"anthropic[>=<~!]', re.MULTILINE)
    offenders = dep_pattern.findall(text)
    assert not offenders, (
        f"paid-API violation: anthropic dependency re-pinned in pyproject.toml: "
        f"{offenders}"
    )


def test_no_lockf_anywhere():
    offenders: list[str] = []
    for f in SRC.glob("*.py"):
        text = f.read_text()
        if "fcntl.lockf" in text:
            offenders.append(f.name)
    assert not offenders, f"close-fd-trap violation: fcntl.lockf in {offenders}"


def test_no_literal_surface_mutation_in_daemon():
    pattern = re.compile(r"\.literal_surface\s*=")
    offenders: list[tuple[str, list[str]]] = []
    for f in _existing_daemon_files():
        text = f.read_text()
        matches = pattern.findall(text)
        if matches:
            offenders.append((f.name, matches))
    assert not offenders, f"verbatim-preservation violation: {offenders}"


def test_no_hardcoded_clock_time_in_quiet_window():
    f = SRC / "quiet_window.py"
    if not f.exists():
        return
    text = f.read_text()
    forbidden = [
        r"\b22:00\b",
        r"\b02:00\b",
        r"hour\s*==\s*22\b",
        r"hour\s*==\s*2\b",
    ]
    offenders: list[str] = []
    for pat in forbidden:
        if re.search(pat, text):
            offenders.append(pat)
    assert not offenders, (
        f"learned-quiet-window violation: hardcoded clock-time patterns in "
        f"quiet_window.py: {offenders}"
    )


def test_profile_knobs_still_sealed():
    from iai_mcp import profile
    assert len(profile.PROFILE_KNOBS) == 10, (
        f"PROFILE_KNOBS unseal: expected 10, got {len(profile.PROFILE_KNOBS)}"
    )


def test_no_profile_knob_in_session_start_payload(tmp_path):
    from iai_mcp import profile
    from iai_mcp.community import CommunityAssignment
    from iai_mcp.core import _seed_l0_identity
    from iai_mcp.session import assemble_session_start
    from iai_mcp.store import MemoryStore

    store = MemoryStore(path=tmp_path)
    _seed_l0_identity(store)
    assignment = CommunityAssignment()

    for mode in ("minimal", "standard", "deep"):
        state = profile.default_state()
        state["wake_depth"] = mode
        payload = assemble_session_start(
            store, assignment, [], profile_state=state,
        )
        lazy_text = " ".join(
            [
                payload.identity_pointer,
                payload.brain_handle,
                payload.topic_cluster_hint,
            ],
        )
        for knob_name in profile.PROFILE_KNOBS:
            assert knob_name not in lazy_text, (
                f"knob-leak violation: knob name '{knob_name}' found in "
                f"lazy session-start payload at wake_depth={mode} "
                f"(identity_pointer/brain_handle/topic_cluster_hint)"
            )


def test_no_cache_control_in_session_assembler():
    f = SRC / "session.py"
    assert f.exists(), "session.py missing"
    text = f.read_text()
    pattern = re.compile(r"cache_control\s*[:=]")
    offenders = pattern.findall(text)
    assert not offenders, (
        f"cache-minimum violation: cache_control assignment/kwarg in "
        f"session.py: {offenders}"
    )


def test_no_api_key_in_response_decorator():
    f = SRC / "response_decorator.py"
    assert f.exists(), "response_decorator.py missing"
    text = f.read_text()
    lower = text.lower()
    assert "anthropic" not in lower, (
        "paid-API violation: response_decorator references 'anthropic'"
    )
    assert "ANTHROPIC_API_KEY" not in text, (
        "paid-API violation: response_decorator references ANTHROPIC_API_KEY"
    )
    assert "import anthropic" not in lower, (
        "paid-API violation: response_decorator imports anthropic SDK"
    )


def test_identity_audit_has_no_lock_import():
    f = SRC / "identity_audit.py"
    if not f.exists():
        return
    text = f.read_text()
    assert "iai_mcp.concurrency" not in text, (
        "lock-free-audit violation: identity_audit.py imports iai_mcp.concurrency"
    )
    assert "ProcessLock" not in text, (
        "lock-free-audit violation: identity_audit.py references ProcessLock"
    )
    assert "fcntl." not in text, (
        "lock-free-audit violation: identity_audit.py uses fcntl directly"
    )


def test_no_api_key_in_hippea_cascade():
    f = SRC / "hippea_cascade.py"
    if not f.exists():
        return
    text = f.read_text()
    assert "ANTHROPIC_API_KEY" not in text, (
        "paid-API violation: ANTHROPIC_API_KEY in hippea_cascade.py"
    )
    assert "import anthropic" not in text, (
        "paid-API violation: `import anthropic` in hippea_cascade.py"
    )
    assert "from anthropic" not in text, (
        "paid-API violation: `from anthropic` in hippea_cascade.py"
    )


def test_hippea_cascade_is_read_only_against_store():
    f = SRC / "hippea_cascade.py"
    if not f.exists():
        return
    text = f.read_text()
    forbidden_calls = [
        "store.insert(",
        "store.append_provenance(",
        "store.append_provenance_batch(",
        "store.update(",
        "store.boost_edges(",
        "store.add_contradicts_edge(",
    ]
    offenders = [p for p in forbidden_calls if p in text]
    assert not offenders, (
        f"read-only violation: hippea_cascade.py contains store mutators: {offenders}"
    )


_SET_RE = re.compile(r"\bUPDATE\b.*?\bSET\b", re.IGNORECASE | re.DOTALL)
_WHERE_RE = re.compile(r"\bWHERE\b", re.IGNORECASE)
_TOMBSTONED_AT_ASSIGN_RE = re.compile(r"tombstoned_at\s*=")
_LIVE_ASSIGN_RE = re.compile(r"\blive\s*=")


def _joinedstr_skeleton(node: ast.JoinedStr) -> str:
    parts: list[str] = []
    for value in node.values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            parts.append(value.value)
        else:
            parts.append(" ")
    return "".join(parts)


def _set_segment(text: str) -> str | None:
    set_match = _SET_RE.search(text)
    if set_match is None:
        return None
    start = set_match.end()
    where_match = _WHERE_RE.search(text, start)
    end = where_match.start() if where_match is not None else len(text)
    return text[start:end]


class _TombstoneLiveVisitor(ast.NodeVisitor):
    def __init__(self, file: Path) -> None:
        self.file = file
        self.violations: list[tuple[Path, str, int]] = []
        self.candidates = 0

    def visit_Call(self, node: ast.Call) -> None:
        for kw in node.keywords:
            if kw.arg == "values" and isinstance(kw.value, ast.Dict):
                self._check_dict(kw.value)
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self._check_sql(_joinedstr_skeleton(node), node.lineno)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self._check_sql(node.value, node.lineno)

    def _check_dict(self, node: ast.Dict) -> None:
        keys = {
            k.value
            for k in node.keys
            if isinstance(k, ast.Constant) and isinstance(k.value, str)
        }
        if "tombstoned_at" not in keys:
            return
        self.candidates += 1
        if "live" not in keys:
            self.violations.append((
                self.file,
                "values= dict sets tombstoned_at without live",
                node.lineno,
            ))

    def _check_sql(self, text: str, lineno: int) -> None:
        segment = _set_segment(text)
        if segment is None:
            return
        if not _TOMBSTONED_AT_ASSIGN_RE.search(segment):
            return
        self.candidates += 1
        if not _LIVE_ASSIGN_RE.search(segment):
            self.violations.append((
                self.file,
                "SQL SET clause sets tombstoned_at without live",
                lineno,
            ))


def test_tombstoned_at_write_derives_live_in_same_write():
    all_violations: list[tuple[Path, str, int]] = []
    total_candidates = 0
    for f in _all_iai_mcp_files():
        tree = ast.parse(f.read_text(), filename=str(f))
        visitor = _TombstoneLiveVisitor(f)
        visitor.visit(tree)
        all_violations.extend(visitor.violations)
        total_candidates += visitor.candidates

    assert not all_violations, "a write sets tombstoned_at without live:\n" + "\n".join(
        f"  {path}:{lineno} -- {detail}" for path, detail, lineno in all_violations
    )
    assert total_candidates >= 6, (
        f"only found {total_candidates} tombstoned_at write candidates across "
        "src/iai_mcp/ -- expected at least 6; the scan is broken (renamed "
        "column, moved file, or a regex that stopped matching), not clean"
    )


def test_tombstoned_at_guard_scan_is_actually_populated():
    scanned = _all_iai_mcp_files()
    assert scanned, "live/tombstoned_at guard scan resolved to an empty file list"
    assert (SRC / "migrate" / "_blob_quarantine.py") in scanned
    assert (SRC / "migrate" / "_dedupe.py") in scanned


MIGRATE_DIR = SRC / "migrate"


def _migrate_files() -> list[Path]:
    return sorted(MIGRATE_DIR.glob("*.py"))


class _ToRowIntoAddVisitor(ast.NodeVisitor):
    def __init__(self, file: Path) -> None:
        self.file = file
        self.violations: list[tuple[Path, int]] = []

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr == "add":
            for arg in node.args:
                candidates = arg.elts if isinstance(arg, ast.List) else [arg]
                for candidate in candidates:
                    if self._contains_to_row_call(candidate):
                        self.violations.append((self.file, node.lineno))
                        break
        self.generic_visit(node)

    def _contains_to_row_call(self, node: ast.AST) -> bool:
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "_to_row"
            ):
                return True
        return False


def test_migrate_add_never_fed_by_to_row():
    all_violations: list[tuple[Path, int]] = []
    for f in _migrate_files():
        tree = ast.parse(f.read_text(), filename=str(f))
        visitor = _ToRowIntoAddVisitor(f)
        visitor.visit(tree)
        all_violations.extend(visitor.violations)

    assert not all_violations, (
        "migrate staging seam violation: .add(...) fed by store._to_row(...):\n"
        + "\n".join(f"  {path}:{lineno}" for path, lineno in all_violations)
    )


def test_migrate_guard_scan_is_actually_populated():
    scanned = _migrate_files()
    assert scanned, "migrate staging-seam guard scan resolved to an empty file list"
    for f in scanned:
        ast.parse(f.read_text(), filename=str(f))
    assert (MIGRATE_DIR / "_crypto_mig.py") in scanned


def test_to_row_into_add_visitor_flags_planted_violation():
    source = "tbl.add([o._to_row(r)])\n"
    tree = ast.parse(source, filename="<synthetic>")
    visitor = _ToRowIntoAddVisitor(Path("<synthetic>"))
    visitor.visit(tree)
    assert len(visitor.violations) == 1, (
        f"expected exactly one violation for a planted .add([o._to_row(r)]) "
        f"call, got {visitor.violations}"
    )


_RICH_CLUB_ENV = "IAI_MCP_RICH_CLUB_COMPACT_LABEL"


def _seed_rich_club_record(
    store,
    i: int,
    *,
    entity_tags: "list[str] | None" = None,
    plain_tags: "list[str] | None" = None,
    pinned: bool = False,
    never_merge: bool = False,
    s5_trust_score: float = 0.5,
    detail_level: int = 3,
    created_at=None,
):
    from datetime import datetime, timedelta, timezone
    from uuid import uuid4
    from iai_mcp.types import EMBED_DIM, MemoryRecord

    now = datetime.now(timezone.utc)
    ts = created_at if created_at is not None else now - timedelta(days=12)
    tags = list(plain_tags or []) + [f"entity:{e}" for e in (entity_tags or [])]
    prefix = f"alice memory record {i:04d} "
    literal_surface = (prefix + "z" * 80)[:80]
    rid = uuid4()
    rec = MemoryRecord(
        id=rid,
        tier="semantic",
        literal_surface=literal_surface,
        aaak_index="",
        embedding=[0.1] * EMBED_DIM,
        community_id=None,
        centrality=0.5,
        detail_level=detail_level,
        pinned=pinned,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=True,
        never_merge=never_merge,
        provenance=[],
        created_at=ts,
        updated_at=ts,
        tags=tags,
        language="en",
        s5_trust_score=s5_trust_score,
    )
    store.insert(rec)
    return rec


def _compose_standard(store, rich_club_ids, *, compact: bool, monkeypatch):
    from iai_mcp.community import CommunityAssignment
    from iai_mcp.profile import default_state
    from iai_mcp.session import assemble_session_start

    monkeypatch.setenv(_RICH_CLUB_ENV, "1" if compact else "0")
    state = {**default_state(), "wake_depth": "standard"}
    return assemble_session_start(
        store, CommunityAssignment(), rich_club_ids,
        session_id="rich-club-lever-test", profile_state=state,
    )


def _rich_club_lines(markdown: str) -> list[str]:
    if "## Key memories" not in markdown:
        return []
    block = markdown.split("## Key memories", 1)[1]
    block = block.split("\n\n", 1)[0]
    return [ln for ln in block.strip("\n").splitlines() if ln.strip()]


def test_compact_aaak_label_format():
    from iai_mcp.session import _compact_aaak_label

    assert _compact_aaak_label("semantic", ["semantic", "cls_summary"]) == "S"
    assert (
        _compact_aaak_label(
            "episodic", ["capture", "entity:provenance_json", "entity:session_id"]
        )
        == "E ·provenance_json,session_id"
    )


def test_compact_aaak_label_caps_entity_list_with_marker():
    from iai_mcp.session import _compact_aaak_label

    exactly_four = _compact_aaak_label(
        "episodic", ["capture"] + [f"entity:{c}" for c in "abcd"]
    )
    assert exactly_four == "E ·a,b,c,d"

    more_than_four = _compact_aaak_label(
        "episodic", ["capture"] + [f"entity:{c}" for c in "abcdef"]
    )
    assert more_than_four == "E ·a,b,c,d…"
    assert "e" not in more_than_four.split("·", 1)[1].rstrip("…").split(",")


def test_compact_aaak_label_caps_entity_string_by_characters():
    from iai_mcp.session import _COMPACT_LABEL_ENTITY_CHAR_CAP, _compact_aaak_label

    long_entities = [f"entity:very_long_provenance_entity_name_{i:02d}" for i in range(4)]
    label = _compact_aaak_label("episodic", long_entities)
    body = label.split("·", 1)[1]
    assert body.endswith("…"), f"long entity string must carry the truncation marker: {body!r}"
    assert len(body.rstrip("…")) <= _COMPACT_LABEL_ENTITY_CHAR_CAP

    short_entities = ["entity:a", "entity:b"]
    short_label = _compact_aaak_label("episodic", short_entities)
    assert not short_label.endswith("…"), "a short entity string must not be marked truncated"


def test_rich_club_two_part_lossless_guard(tmp_path, monkeypatch):
    from iai_mcp.session import _clean_surface
    from iai_mcp.store import MemoryStore

    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path))
    monkeypatch.setattr("iai_mcp.capture.read_pending_live_events", lambda *a, **k: [])

    store = MemoryStore(path=tmp_path / "store")
    records = [
        _seed_rich_club_record(
            store, i,
            entity_tags=["provenance_json", "session_id"] if i == 3 else None,
            plain_tags=["semantic"],
            pinned=(i == 1),
            never_merge=(i == 2),
            s5_trust_score=0.91,
            detail_level=4,
        )
        for i in range(6)
    ]
    rich_club_ids = [r.id for r in records]
    before = {
        r.id: (r.literal_surface, r.pinned, r.never_merge, r.s5_trust_score, r.detail_level)
        for r in records
    }

    for compact in (False, True):
        payload = _compose_standard(store, rich_club_ids, compact=compact, monkeypatch=monkeypatch)
        assert payload.rich_club, "rich_club segment must be composed from the seeded ids"

        from iai_mcp.session import format_payload_as_markdown
        markdown = format_payload_as_markdown(payload)
        lines = _rich_club_lines(markdown)
        assert lines, "no rendered rich_club lines found under '## Key memories'"
        assert len(lines) <= len(records)

        for idx, line in enumerate(lines):
            assert ": " in line, f"malformed rich_club line (no index/content separator): {line!r}"
            index_side, content_side = line.split(": ", 1)
            expected = _clean_surface(records[idx].literal_surface)[:60]
            assert content_side == expected, (
                f"line {idx} content side is not the verbatim source record's "
                f"literal_surface[:60]: got {content_side!r}, expected {expected!r}"
            )
            if compact:
                assert "R:" not in index_side and "T:" not in index_side, (
                    f"compact label ON must drop R:/T: from the index side: {index_side!r}"
                )
            else:
                assert "R:" in index_side and "T:" in index_side, (
                    f"compact label OFF (legacy) must retain R:/T: rendering: {index_side!r}"
                )

    for r in records:
        stored = store.get(r.id)
        assert (
            stored.literal_surface,
            stored.pinned,
            stored.never_merge,
            stored.s5_trust_score,
            stored.detail_level,
        ) == before[r.id], f"stored record {r.id} mutated by composition"


def test_rich_club_compact_label_token_reduction_and_saturated_identity(tmp_path, monkeypatch):
    import tiktoken

    from iai_mcp.session import format_payload_as_markdown
    from iai_mcp.store import MemoryStore

    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path))
    monkeypatch.setattr("iai_mcp.capture.read_pending_live_events", lambda *a, **k: [])

    store = MemoryStore(path=tmp_path / "store")
    records = []
    for i in range(80):
        entity_tags = (
            [f"provenance_entity_{i}_{j}" for j in range(8)]
            if i % 5 == 0
            else ["context_data"]
        )
        records.append(
            _seed_rich_club_record(
                store, i,
                plain_tags=["semantic", "cls_summary_pad1"],
                entity_tags=entity_tags,
            )
        )
    rich_club_ids = [r.id for r in records]

    payload_off = _compose_standard(store, rich_club_ids, compact=False, monkeypatch=monkeypatch)
    payload_on = _compose_standard(store, rich_club_ids, compact=True, monkeypatch=monkeypatch)

    md_off = format_payload_as_markdown(payload_off)
    md_on = format_payload_as_markdown(payload_on)

    lines_off = _rich_club_lines(md_off)
    lines_on = _rich_club_lines(md_on)
    assert lines_off, "OFF branch produced no rich_club lines"
    assert lines_on, "ON branch produced no rich_club lines"
    assert len(lines_off) < len(records)
    assert len(lines_on) < len(records)

    ids_off = rich_club_ids[: len(lines_off)]
    ids_on = rich_club_ids[: len(lines_on)]
    assert ids_off == ids_on, (
        "admitted-id-set is not IDENTICAL OFF vs ON -- selection must be "
        "keyed to the legacy line cost regardless of the label toggle "
        f"(off={len(ids_off)}, on={len(ids_on)})"
    )

    encoder = tiktoken.get_encoding("cl100k_base")
    tok_off = len(encoder.encode(payload_off.rich_club))
    tok_on = len(encoder.encode(payload_on.rich_club))
    assert tok_on < tok_off, (
        f"compact label ON must strictly reduce the rich_club tiktoken count: "
        f"off={tok_off} on={tok_on}"
    )

    assert "T:" in md_off and "R:" in md_off
    assert "T:" not in md_on and "R:" not in md_on


def test_deep_branch_admitted_set_identical_regardless_of_label_toggle(tmp_path, monkeypatch):
    import iai_mcp.session as session_mod
    from iai_mcp.community import CommunityAssignment
    from iai_mcp.profile import default_state
    from iai_mcp.session import format_payload_as_markdown
    from iai_mcp.store import MemoryStore

    monkeypatch.setenv("IAI_MCP_STORE", str(tmp_path))
    monkeypatch.setattr("iai_mcp.capture.read_pending_live_events", lambda *a, **k: [])

    store = MemoryStore(path=tmp_path / "store")
    records = []
    for i in range(80):
        entity_tags = (
            [f"provenance_entity_{i}_{j}" for j in range(6)] if i % 5 == 0 else ["context_data"]
        )
        records.append(
            _seed_rich_club_record(
                store, i,
                plain_tags=["semantic", "cls_summary_pad1"],
                entity_tags=entity_tags,
            )
        )
    rich_club_ids = [r.id for r in records]

    seen_budgets: list[int] = []
    real = session_mod._rich_club_segment_with_budget

    def _spy(store, rich_club, *, budget):
        seen_budgets.append(budget)
        return real(store, rich_club, budget=budget)

    monkeypatch.setattr(session_mod, "_rich_club_segment_with_budget", _spy)

    def _run(compact: bool):
        seen_budgets.clear()
        monkeypatch.setenv(_RICH_CLUB_ENV, "1" if compact else "0")
        state = {**default_state(), "wake_depth": "deep"}
        payload = session_mod._compose_session_start_payload(
            store, CommunityAssignment(), rich_club_ids,
            session_id="deep-budget-identity", profile_state=state,
        )
        return seen_budgets[-1], payload

    legacy_budget, payload_off = _run(False)
    compact_budget, payload_on = _run(True)

    assert legacy_budget == compact_budget == session_mod._RICH_CLUB_DEEP_BUDGET_TOKENS, (
        "deep-branch selection must use ONE legacy-cost budget regardless "
        f"of the label toggle: off={legacy_budget} on={compact_budget}"
    )

    md_off = format_payload_as_markdown(payload_off)
    md_on = format_payload_as_markdown(payload_on)
    lines_off = _rich_club_lines(md_off)
    lines_on = _rich_club_lines(md_on)
    assert lines_off, "OFF branch produced no deep rich_club lines"
    assert lines_on, "ON branch produced no deep rich_club lines"
    assert len(lines_off) < len(records), "fixture must saturate the deep budget"

    ids_off = rich_club_ids[: len(lines_off)]
    ids_on = rich_club_ids[: len(lines_on)]
    assert ids_off == ids_on, (
        "deep-branch admitted-id-set is not IDENTICAL OFF vs ON "
        f"(off={len(ids_off)}, on={len(ids_on)})"
    )


_ALLOWED_COUNTER_ATTRS = frozenset({"_pool_content_version", "_dirty_since_centrality"})

_GRAPH_COUNTER_MUTATOR_METHODS = frozenset({
    "add_node", "set_node_payload", "remove_node", "add_edge",
})


def _is_self_attr(node: ast.AST) -> "ast.Attribute | None":
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return node
    return None


class _VersionCounterVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.found: set[str] = set()
        self._in_scope = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        was_in_scope = self._in_scope
        if node.name in _GRAPH_COUNTER_MUTATOR_METHODS:
            self._in_scope = True
        self.generic_visit(node)
        self._in_scope = was_in_scope

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if (
            self._in_scope
            and isinstance(node.op, ast.Add)
            and _is_self_attr(node.target)
            and isinstance(node.value, ast.Constant)
            and node.value.value == 1
            and not isinstance(node.value.value, bool)
        ):
            self.found.add(node.target.attr)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if (
            self._in_scope
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, bool)
        ):
            for target in node.targets:
                attr_node = _is_self_attr(target)
                if attr_node is not None:
                    self.found.add(attr_node.attr)
        self.generic_visit(node)


def test_no_new_version_counter_or_dirty_flag_in_graph_mutators():
    tree = ast.parse((SRC / "graph.py").read_text(), filename="graph.py")
    visitor = _VersionCounterVisitor()
    visitor.visit(tree)
    assert visitor.found == _ALLOWED_COUNTER_ATTRS, (
        f"graph.py mutators' incremented/dirty-flag attribute set is "
        f"{sorted(visitor.found)}, expected exactly "
        f"{sorted(_ALLOWED_COUNTER_ATTRS)} -- either a new counter was "
        "added, or the scan pattern stopped matching one of the "
        "allow-listed pair (both are failures, not passes)"
    )


def test_version_counter_visitor_flags_planted_third_counter():
    source = (
        "class MemoryGraph:\n"
        "    def add_node(self, node_id, community_id, embedding):\n"
        "        self._pool_content_version += 1\n"
        "        self._dirty_since_centrality = True\n"
        "        self._shadow_generation += 1\n"
    )
    tree = ast.parse(source, filename="<synthetic>")
    visitor = _VersionCounterVisitor()
    visitor.visit(tree)
    assert visitor.found == _ALLOWED_COUNTER_ATTRS | {"_shadow_generation"}, (
        f"expected the planted third counter to be flagged, got {sorted(visitor.found)}"
    )
    assert visitor.found != _ALLOWED_COUNTER_ATTRS, (
        "the planted-third-counter snippet must NOT pass the allow-list "
        "exact-match check -- the guard would be vacuous otherwise"
    )


_LIVE_GRAPH_ATTRS = frozenset({"_node_payload", "_adj"})
_LIVE_GRAPH_MUTATOR_METHODS = frozenset({"pop", "clear", "setdefault", "update"})


def _live_graph_root_attr(node: ast.AST) -> str | None:
    while isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Attribute) and node.attr in _LIVE_GRAPH_ATTRS:
        return node.attr
    return None


class _LiveGraphMutationVisitor(ast.NodeVisitor):
    def __init__(self, file: Path) -> None:
        self.file = file
        self.violations: list[tuple[Path, str, int]] = []
        self.candidates = 0

    def _record(self, attr: str, detail: str, lineno: int) -> None:
        self.candidates += 1
        if self.file.name != "graph.py":
            self.violations.append((self.file, detail, lineno))

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                attr = _live_graph_root_attr(target)
                if attr is not None:
                    self._record(
                        attr, f"assignment to .{attr}[...] outside graph.py", node.lineno,
                    )
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Subscript):
            attr = _live_graph_root_attr(node.target)
            if attr is not None:
                self._record(
                    attr, f"augmented assignment to .{attr}[...] outside graph.py", node.lineno,
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _LIVE_GRAPH_MUTATOR_METHODS:
            attr = _live_graph_root_attr(func.value)
            if attr is not None:
                self._record(
                    attr,
                    f".{attr}.{func.attr}(...) call outside graph.py",
                    node.lineno,
                )
        self.generic_visit(node)


def test_live_graph_mutation_only_in_graph_py():
    all_violations: list[tuple[Path, str, int]] = []
    graph_py_candidates = 0
    for f in _all_iai_mcp_files():
        tree = ast.parse(f.read_text(), filename=str(f))
        visitor = _LiveGraphMutationVisitor(f)
        visitor.visit(tree)
        all_violations.extend(visitor.violations)
        if f.name == "graph.py":
            graph_py_candidates += visitor.candidates

    assert not all_violations, (
        "live graph mutation outside graph.py:\n"
        + "\n".join(f"  {path}:{lineno} -- {detail}" for path, detail, lineno in all_violations)
    )
    assert graph_py_candidates >= 5, (
        f"only found {graph_py_candidates} in-graph.py _node_payload/_adj "
        "mutation sites -- expected at least 5; the scan is broken "
        "(renamed attribute, moved file, or a pattern that stopped "
        "matching), not clean"
    )


def test_live_graph_mutation_guard_scan_is_actually_populated():
    scanned = _all_iai_mcp_files()
    assert scanned, "live-graph-mutation guard scan resolved to an empty file list"
    assert (SRC / "graph.py") in scanned


def test_live_graph_mutation_visitor_flags_planted_violation():
    source = (
        "def leaky_sync(graph, node_id, payload):\n"
        "    graph._node_payload[str(node_id)] = payload\n"
    )
    tree = ast.parse(source, filename="<synthetic>")
    visitor = _LiveGraphMutationVisitor(Path("not_graph.py"))
    visitor.visit(tree)
    assert len(visitor.violations) == 1, (
        f"expected exactly one violation for a planted out-of-graph.py "
        f"_node_payload write, got {visitor.violations}"
    )

    graph_py_visitor = _LiveGraphMutationVisitor(Path("graph.py"))
    graph_py_visitor.visit(tree)
    assert not graph_py_visitor.violations, (
        "the same write inside graph.py must not be a violation"
    )
    assert graph_py_visitor.candidates == 1

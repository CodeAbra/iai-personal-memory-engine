from __future__ import annotations

import json
import os
import platform
import sqlite3
import subprocess
import sys
import textwrap
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pytest

from iai_mcp.migrate import (
    migrate_sqlite_to_lilli,
    MigrateReport,
    normalize_prune_cutoff,
    verify_store_equality,
)


def _ru_maxrss_mb(raw: int) -> float:
    if platform.system() == "Darwin":
        return raw / (1024 * 1024)
    return raw / 1024


def _migrate_in_subprocess(
    src_db: str, dst_root: str, *, batch: int
) -> tuple[MigrateReport, float]:
    worker = textwrap.dedent(
        """
        import json, resource, sys
        from iai_mcp.migrate import migrate_sqlite_to_lilli

        src_db, dst_root, batch = sys.argv[1], sys.argv[2], int(sys.argv[3])
        report = migrate_sqlite_to_lilli(src_db, dst_root, batch=batch)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps({
            "rows_copied": report.rows_copied,
            "max_vec_label": report.max_vec_label,
            "elapsed_sec": report.elapsed_sec,
            "child_peak_rss_raw": peak,
        }))
        """
    )
    env = os.environ.copy()
    env["LILLI_STORAGE_DRIVER"] = "lilli"
    env.setdefault("IAI_MCP_CRYPTO_PASSPHRASE", "test-passphrase-not-secret")
    proc = subprocess.run(
        [sys.executable, "-c", worker, src_db, dst_root, str(batch)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"migration subprocess failed (rc={proc.returncode}):\n{proc.stderr}"
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    report = MigrateReport(
        rows_copied=payload["rows_copied"],
        max_vec_label=payload["max_vec_label"],
        elapsed_sec=payload["elapsed_sec"],
    )
    return report, _ru_maxrss_mb(int(payload["child_peak_rss_raw"]))


def _make_record(i: int, vec: list[float], *, created_at: datetime):
    from iai_mcp.types import MemoryRecord

    return MemoryRecord(
        id=uuid.uuid4(),
        tier="episodic",
        literal_surface=f"alice said thing number {i} about cats and rust",
        aaak_index="",
        embedding=vec,
        community_id=None,
        centrality=0.0,
        detail_level=1,
        pinned=False,
        stability=0.0,
        difficulty=0.0,
        last_reviewed=None,
        never_decay=False,
        never_merge=False,
        provenance=[{"session_id": "sess", "role": "user"}],
        created_at=created_at,
        updated_at=created_at,
        tags=["role:user"],
        language="en",
    )


def _build_native_source_store(
    root: Path, *, monkeypatch: pytest.MonkeyPatch, n_records: int = 3
) -> str:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(root))
    from iai_mcp.store import MemoryStore, flush_record_buffer

    store = MemoryStore(root)
    rng = np.random.RandomState(7)
    base = datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc)
    for i in range(n_records):
        vec = rng.randn(384).tolist()
        store.insert(_make_record(i, vec, created_at=base + timedelta(seconds=i)))
    flush_record_buffer(store)
    src_db = str(root / "hippo" / "brain.sqlite3")
    store.db.close()
    return src_db


def _build_source_store(
    root: Path, *, monkeypatch: pytest.MonkeyPatch, n_records: int, n_events: int = 0
) -> str:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    monkeypatch.setenv("IAI_MCP_STORE", str(root))
    from iai_mcp.store import MemoryStore, flush_record_buffer, flush_edge_buffer
    from iai_mcp.events import write_event, flush_event_buffer

    store = MemoryStore(root)
    rng = np.random.RandomState(11)
    ids: list = []
    base = datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc)
    for i in range(n_records):
        vec = rng.randn(384).tolist()
        rec = _make_record(i, vec, created_at=base + timedelta(seconds=i))
        ids.append(rec.id)
        store.insert(rec)
    flush_record_buffer(store)
    if len(ids) >= 4:
        store.boost_edges([(ids[0], ids[1]), (ids[2], ids[3])])
        flush_edge_buffer(store)
    for j in range(n_events):
        write_event(store, kind="probe_event", data={"j": j})
    flush_event_buffer(store)
    src_db = str(root / "hippo" / "brain.sqlite3")
    store.db.close()
    return src_db


def _crypto_key(root: Path) -> bytes:
    from iai_mcp.crypto import CryptoKey

    return CryptoKey(store_root=root).get_or_create()


def _table_count_lilli(
    dst_root: Path, table: str, *, monkeypatch: pytest.MonkeyPatch
) -> int:
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))
    from iai_mcp.hippo import HippoDB

    dst = HippoDB(dst_root)
    try:
        with dst._conn_lock:
            return int(dst._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        dst.close()


def _table_count_src(src_db: str, table: str) -> int:
    c = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    try:
        return int(c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        c.close()


def _set_event_timestamps(
    src_db: str, ts_values: list[str], *, kind: str = "probe_event"
) -> None:
    conn = sqlite3.connect(src_db)
    try:
        rows = conn.execute(
            "SELECT id FROM events WHERE kind = ? ORDER BY id", (kind,)
        ).fetchall()
        assert len(rows) == len(ts_values), (
            f"expected {len(ts_values)} {kind!r} event rows, found {len(rows)}"
        )
        for (row_id,), ts in zip(rows, ts_values):
            conn.execute("UPDATE events SET ts = ? WHERE id = ?", (ts, row_id))
        conn.commit()
    finally:
        conn.close()


def _read_event_ts_values(src_db: str, *, kind: str = "probe_event") -> list[str]:
    conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT ts FROM events WHERE kind = ? ORDER BY id", (kind,)
        ).fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()


_PRUNE_STORED_TS = [
    "2026-05-01 09:00:00.100000+00:00",
    "2026-05-02 09:00:00.200000+00:00",
    "2026-05-03 09:00:00.300000+00:00",
    "2026-05-04 09:00:00.400000+00:00",
    "2026-05-05 09:00:00.500000+00:00",
]


@pytest.fixture
def migrated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(src_root, monkeypatch=monkeypatch, n_records=50)
    report = migrate_sqlite_to_lilli(src_db, dst_root, batch=20)
    key = _crypto_key(src_root)
    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    return src_db, src_root, dst_root, key, report


def test_counts_match(migrated, monkeypatch: pytest.MonkeyPatch):
    src_db, src_root, dst_root, key, report = migrated
    assert isinstance(report, MigrateReport)
    for table in ("records", "edges", "events", "_hippo_meta"):
        assert _table_count_src(src_db, table) == _table_count_lilli(
            dst_root, table, monkeypatch=monkeypatch
        ), table


def test_ciphertext_roundtrip(migrated):
    src_db, src_root, dst_root, key, report = migrated
    rep = verify_store_equality(src_db, dst_root, key, src_root=src_root)
    assert rep.dimensions["B_bytes"].ok is True, rep.dimensions["B_bytes"].reason
    assert rep.dimensions["C_decrypt"].ok is True, rep.dimensions["C_decrypt"].reason


def test_embedding_bytes(migrated):
    src_db, src_root, dst_root, key, report = migrated
    rep = verify_store_equality(src_db, dst_root, key, src_root=src_root)
    assert rep.dimensions["B_bytes"].ok is True


def test_recall_parity(migrated):
    src_db, src_root, dst_root, key, report = migrated
    rep = verify_store_equality(src_db, dst_root, key, src_root=src_root)
    assert rep.dimensions["D_recall"].ok is True, rep.dimensions["D_recall"].reason


def test_temporal_parity(migrated):
    src_db, src_root, dst_root, key, report = migrated
    rep = verify_store_equality(src_db, dst_root, key, src_root=src_root)
    assert rep.dimensions["E_temporal"].ok is True, rep.dimensions["E_temporal"].reason


def test_vec_label_hwm(migrated, monkeypatch: pytest.MonkeyPatch):
    src_db, src_root, dst_root, key, report = migrated
    src_max = _table_count_src(src_db, "records")
    assert report.max_vec_label >= src_max

    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))
    from iai_mcp.store import MemoryStore, flush_record_buffer

    store = MemoryStore(dst_root)
    try:
        before = int(
            store.db._conn.execute("SELECT MAX(vec_label) FROM records").fetchone()[0]
        )
        rec = _make_record(
            999, np.random.RandomState(99).randn(384).tolist(),
            created_at=datetime.now(timezone.utc),
        )
        store.insert(rec)
        flush_record_buffer(store)
        after = int(
            store.db._conn.execute(
                "SELECT vec_label FROM records WHERE id = ?", (str(rec.id),)
            ).fetchone()[0]
        )
    finally:
        store.db.close()

    assert after > before, f"new label {after} did not exceed prior max {before}"


def test_rss_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(
        src_root, monkeypatch=monkeypatch, n_records=2000, n_events=10000
    )
    report, child_peak_mb = _migrate_in_subprocess(
        src_db, str(dst_root), batch=1000
    )
    assert report.rows_copied.get("records", 0) == 2000

    assert child_peak_mb < 800, (
        f"migration child peak RSS {child_peak_mb:.0f} MB too high"
    )

    src_root2 = tmp_path / "src2"
    dst_root2 = tmp_path / "dst2"
    src_root2.mkdir()
    src_db2 = _build_source_store(
        src_root2, monkeypatch=monkeypatch, n_records=1000, n_events=5000
    )
    report2, child_peak_mb2 = _migrate_in_subprocess(
        src_db2, str(dst_root2), batch=1000
    )
    assert report2.rows_copied.get("records", 0) == 1000
    assert child_peak_mb2 > child_peak_mb * 0.5, (
        f"peak RSS scaled with row count (full={child_peak_mb:.0f} "
        f"half={child_peak_mb2:.0f}) -- not streaming"
    )


def test_same_path_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_root = tmp_path / "src"
    src_root.mkdir()
    src_db = _build_source_store(src_root, monkeypatch=monkeypatch, n_records=5)
    same_root = src_root
    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    with pytest.raises(ValueError, match="same store"):
        migrate_sqlite_to_lilli(src_db, same_root, batch=10)


def test_fresh_dest_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(src_root, monkeypatch=monkeypatch, n_records=5)

    dst_hippo = dst_root / "hippo"
    dst_hippo.mkdir(parents=True)
    pre_existing = sqlite3.connect(str(dst_hippo / "brain.sqlite3"))
    pre_existing.execute("CREATE TABLE sentinel (x INTEGER)")
    pre_existing.commit()
    pre_existing.close()

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    with pytest.raises(ValueError, match="already exists"):
        migrate_sqlite_to_lilli(src_db, dst_root, batch=10)


def test_full_report_green(migrated):
    src_db, src_root, dst_root, key, report = migrated
    rep = verify_store_equality(src_db, dst_root, key, src_root=src_root)
    assert rep.ok is True, {k: v.reason for k, v in rep.dimensions.items()}


def test_already_native_source_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_native_source_store(src_root, monkeypatch=monkeypatch)

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    with pytest.raises(ValueError, match="already a native lilli store"):
        migrate_sqlite_to_lilli(src_db, dst_root, batch=10)
    with pytest.raises(ValueError, match="--swap"):
        migrate_sqlite_to_lilli(src_db, dst_root, batch=10)


def test_already_native_source_creates_no_dst(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_native_source_store(src_root, monkeypatch=monkeypatch)

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    with pytest.raises(ValueError):
        migrate_sqlite_to_lilli(src_db, dst_root, batch=10)

    assert not dst_root.exists()


def test_legacy_stdlib_source_preflight_does_not_fire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(src_root, monkeypatch=monkeypatch, n_records=5)

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")
    report = migrate_sqlite_to_lilli(src_db, dst_root, batch=10)
    assert report.rows_copied.get("records", 0) == 5
    assert dst_root.exists()


def test_cli_already_native_source_exits_1_with_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    from iai_mcp.cli import _build_parser
    from iai_mcp.cli._analytics import cmd_migrate_to_lilli

    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_native_source_store(src_root, monkeypatch=monkeypatch)

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")

    parser = _build_parser()
    ns = parser.parse_args(
        ["migrate-to-lilli", "--src", src_db, "--dst", str(dst_root)]
    )
    rc = cmd_migrate_to_lilli(ns)
    captured = capsys.readouterr()

    assert rc == 1
    assert "already a native lilli store" in captured.err
    assert "--swap" in captured.err
    assert "Traceback (most recent call last)" not in captured.err
    assert "Traceback (most recent call last)" not in captured.out
    assert "sqlite3.DatabaseError" not in captured.err
    assert not dst_root.exists()


def test_normalize_prune_cutoff_stored_shape_passthrough():
    cutoff = "2026-05-03 09:00:00.300000+00:00"
    assert normalize_prune_cutoff(cutoff) == cutoff


def test_normalize_prune_cutoff_iso_t_z_normalizes_to_stored_shape():
    assert (
        normalize_prune_cutoff("2026-05-03T09:00:00.300000Z")
        == "2026-05-03 09:00:00.300000+00:00"
    )
    assert (
        normalize_prune_cutoff("2026-05-03T09:00:00.300000+00:00")
        == "2026-05-03 09:00:00.300000+00:00"
    )


def test_normalize_prune_cutoff_rejects_epoch_string():
    from datetime import datetime, timezone as _tz

    epoch = str(int(datetime(2026, 5, 3, 9, 0, 0, tzinfo=_tz.utc).timestamp()))
    with pytest.raises(ValueError, match="prune-telemetry-before"):
        normalize_prune_cutoff(epoch)


def test_normalize_prune_cutoff_rejects_garbage():
    with pytest.raises(ValueError, match="prune-telemetry-before"):
        normalize_prune_cutoff("not-a-timestamp")


def test_prune_stored_shape_cutoff_drops_older_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(
        src_root, monkeypatch=monkeypatch, n_records=5, n_events=5
    )
    _set_event_timestamps(src_db, _PRUNE_STORED_TS)
    total_before = _table_count_src(src_db, "events")

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")

    report = migrate_sqlite_to_lilli(
        src_db, dst_root, batch=10,
        prune_telemetry_before="2026-05-03 09:00:00.300000+00:00",
    )
    assert report.rows_copied["events"] == total_before - 2


def test_prune_iso_cutoff_drops_same_rows_as_stored_shape_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(
        src_root, monkeypatch=monkeypatch, n_records=5, n_events=5
    )
    _set_event_timestamps(src_db, _PRUNE_STORED_TS)
    total_before = _table_count_src(src_db, "events")

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")

    report = migrate_sqlite_to_lilli(
        src_db, dst_root, batch=10,
        prune_telemetry_before="2026-05-03T09:00:00.300000Z",
    )
    assert report.rows_copied["events"] == total_before - 2


def test_prune_accepts_verbatim_stored_ts_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(
        src_root, monkeypatch=monkeypatch, n_records=5, n_events=5
    )
    _set_event_timestamps(src_db, _PRUNE_STORED_TS)
    stored_values = _read_event_ts_values(src_db)
    total_before = _table_count_src(src_db, "events")

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")

    report = migrate_sqlite_to_lilli(
        src_db, dst_root, batch=10,
        prune_telemetry_before=stored_values[2],
    )
    assert report.rows_copied["events"] == total_before - 2


def test_prune_unparseable_cutoff_raises_and_writes_no_dest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(
        src_root, monkeypatch=monkeypatch, n_records=5, n_events=5
    )
    _set_event_timestamps(src_db, _PRUNE_STORED_TS)

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")

    with pytest.raises(ValueError, match="prune-telemetry-before"):
        migrate_sqlite_to_lilli(
            src_db, dst_root, batch=10, prune_telemetry_before="1777021200",
        )
    assert not dst_root.exists()

    with pytest.raises(ValueError, match="prune-telemetry-before"):
        migrate_sqlite_to_lilli(
            src_db, dst_root, batch=10, prune_telemetry_before="garbage",
        )
    assert not dst_root.exists()


def test_prune_default_none_stays_lossless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(
        src_root, monkeypatch=monkeypatch, n_records=5, n_events=5
    )
    _set_event_timestamps(src_db, _PRUNE_STORED_TS)
    total_before = _table_count_src(src_db, "events")

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")

    report = migrate_sqlite_to_lilli(src_db, dst_root, batch=10)
    assert report.rows_copied["events"] == total_before


def test_cli_prune_cutoff_unparseable_exits_1_before_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    from iai_mcp.cli import _build_parser
    from iai_mcp.cli._analytics import cmd_migrate_to_lilli

    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(
        src_root, monkeypatch=monkeypatch, n_records=5, n_events=3
    )

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")

    parser = _build_parser()
    ns = parser.parse_args(
        [
            "migrate-to-lilli",
            "--src", src_db,
            "--dst", str(dst_root),
            "--prune-telemetry-before", "1777021200",
        ]
    )
    rc = cmd_migrate_to_lilli(ns)
    captured = capsys.readouterr()

    assert rc == 1
    assert "prune-telemetry-before" in captured.err
    assert "Traceback (most recent call last)" not in captured.err
    assert not dst_root.exists()


def test_cli_prune_cutoff_valid_value_prunes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    from iai_mcp.cli import _build_parser
    from iai_mcp.cli._analytics import cmd_migrate_to_lilli

    src_root = tmp_path / "src"
    dst_root = tmp_path / "dst"
    src_root.mkdir()
    src_db = _build_source_store(
        src_root, monkeypatch=monkeypatch, n_records=5, n_events=5
    )
    _set_event_timestamps(src_db, _PRUNE_STORED_TS)
    total_before = _table_count_src(src_db, "events")

    monkeypatch.setenv("IAI_MCP_STORE", str(src_root))
    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "stdlib")

    parser = _build_parser()
    ns = parser.parse_args(
        [
            "migrate-to-lilli",
            "--src", src_db,
            "--dst", str(dst_root),
            "--prune-telemetry-before", "2026-05-03 09:00:00.300000+00:00",
        ]
    )
    rc = cmd_migrate_to_lilli(ns)
    captured = capsys.readouterr()

    assert "error: --prune-telemetry-before" not in captured.err
    assert dst_root.exists()
    assert f"events={total_before - 2}" in captured.out

    monkeypatch.setenv("LILLI_STORAGE_DRIVER", "lilli")
    monkeypatch.setenv("IAI_MCP_STORE", str(dst_root))
    assert (
        _table_count_lilli(dst_root, "events", monkeypatch=monkeypatch)
        == total_before - 2
    )

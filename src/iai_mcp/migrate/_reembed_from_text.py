from __future__ import annotations

import json
import logging
import os
import tempfile

from iai_mcp.events import write_event

log = logging.getLogger(__name__)


DEFAULT_BATCH_SIZE = 256
PROGRESS_FILE = "reembed_progress.json"


def _progress_path(store) -> str:
    return os.path.join(str(store.root), PROGRESS_FILE)


def _load_resume_cursor(store) -> str:
    path = _progress_path(store)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        cursor = data.get("last_id")
        return cursor if isinstance(cursor, str) else ""
    except (OSError, ValueError, TypeError):
        return ""


def _save_resume_cursor(store, last_id: str, stats: dict) -> None:
    path = _progress_path(store)
    payload = {
        "last_id": last_id,
        "reembedded": int(stats.get("reembedded", 0)),
        "skipped": int(stats.get("skipped", 0)),
        "total": int(stats.get("total", 0)),
    }
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=".reembed_progress.", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _clear_resume_cursor(store) -> None:
    try:
        os.unlink(_progress_path(store))
    except OSError:
        pass


def migrate_reembed_from_text(
    store: "MemoryStore",
    *,
    dry_run: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    resume: bool = False,
) -> dict:
    from iai_mcp.crypto import is_encrypted
    from iai_mcp.embed import embedder_for_store
    from iai_mcp.hippo import HippoDB, HippoIntegrityError, _encode_embedding

    db = store.db
    if not isinstance(db, HippoDB):
        return {"reembedded": 0, "skipped": 0, "total": 0, "dry_run": dry_run}

    if batch_size < 1:
        batch_size = DEFAULT_BATCH_SIZE

    embedder = embedder_for_store(store, allow_identity_mismatch=True)

    reembedded = 0
    skipped = 0
    total = 0

    with db._conn_lock:
        total_target_row = db._conn.execute(
            "SELECT COUNT(*) AS n FROM records"
            " WHERE tombstoned_at IS NULL"
            "   AND COALESCE(embedding_pending, 0) = 0"
        ).fetchone()
    total_target = int(total_target_row["n"]) if total_target_row is not None else 0

    last_id = _load_resume_cursor(store) if resume else ""
    if resume and last_id:
        log.info("reembed_from_text: resuming from last_id=%s", last_id)

    while True:
        with db._conn_lock:
            rows = db._conn.execute(
                "SELECT id, literal_surface FROM records"
                " WHERE tombstoned_at IS NULL"
                "   AND COALESCE(embedding_pending, 0) = 0"
                "   AND id > ?"
                " ORDER BY id"
                " LIMIT ?",
                (last_id, int(batch_size)),
            ).fetchall()
        if not rows:
            break
        window_last_id = rows[-1]["id"]

        window_ids: list[str] = []
        window_texts: list[str] = []
        for row in rows:
            total += 1
            rid_str = row["id"]
            literal_raw = row["literal_surface"] or ""
            try:
                from uuid import UUID as _UUID
                if is_encrypted(literal_raw):
                    literal_raw = store._decrypt_for_record(
                        _UUID(rid_str), literal_raw
                    )
            except (HippoIntegrityError, ValueError, TypeError) as exc:
                log.warning(
                    "reembed_from_text: skip id=%s (decrypt failed: %s)",
                    rid_str,
                    type(exc).__name__,
                )
                skipped += 1
                continue
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "reembed_from_text: skip id=%s (decrypt failed: %s)",
                    rid_str,
                    type(exc).__name__,
                )
                skipped += 1
                continue

            text = (literal_raw or "").strip()
            if not text:
                skipped += 1
                continue
            window_ids.append(rid_str)
            window_texts.append(text)

        if window_texts:
            try:
                vectors = embedder.embed_batch(window_texts)
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "reembed_from_text: skip window ending id=%s (embed failed: %s)",
                    window_last_id,
                    type(exc).__name__,
                )
                skipped += len(window_texts)
                window_ids = []
                vectors = []
        else:
            vectors = []

        if not dry_run and window_ids:
            blobs = [_encode_embedding(vec) for vec in vectors]
            with db._conn_lock:
                db._conn.execute("BEGIN")
                try:
                    db._conn.executemany(
                        "UPDATE records SET embedding = ? WHERE id = ?",
                        list(zip(blobs, window_ids)),
                    )
                    db._conn.execute("COMMIT")
                except Exception:
                    db._conn.execute("ROLLBACK")
                    raise
            reembedded += len(window_ids)
        else:
            reembedded += len(window_ids)

        last_id = window_last_id
        if not dry_run:
            _save_resume_cursor(
                store,
                last_id,
                {"reembedded": reembedded, "skipped": skipped, "total": total},
            )

        log.info(
            "reembed: done %d/%d, reembedded %d, skipped %d, last_id=%s",
            total,
            total_target,
            reembedded,
            skipped,
            last_id,
        )

    if not dry_run:
        rebuild = db._rebuild_index_from_sqlite()
        try:
            from iai_mcp import runtime_graph_cache as _rgc
            _rgc.invalidate(store)
        except Exception:  # noqa: BLE001
            pass
        try:
            _inv_exact = getattr(store, "invalidate_exact_index", None)
            if callable(_inv_exact):
                _inv_exact()
        except Exception:  # noqa: BLE001
            pass
        try:
            write_event(
                store,
                "migration_reembed_from_text",
                {
                    "reembedded": reembedded,
                    "skipped": skipped,
                    "total": total,
                    "rebuild": rebuild,
                },
            )
        except (OSError, ValueError, RuntimeError) as exc:
            log.error("migration_reembed_from_text event write failed: %s", exc)
        _clear_resume_cursor(store)
        if skipped == 0:
            from iai_mcp.embed import (
                EmbedderConfigError,
                EmbedIdentityMismatch,
                stamp_store_embed_identity,
            )

            try:
                stamp_store_embed_identity(store, embedder)
            except (EmbedderConfigError, EmbedIdentityMismatch):
                raise
            except Exception as exc:  # noqa: BLE001
                log.error("reembed identity stamp failed: %s", exc)

    return {
        "reembedded": reembedded,
        "skipped": skipped,
        "total": total,
        "dry_run": dry_run,
    }

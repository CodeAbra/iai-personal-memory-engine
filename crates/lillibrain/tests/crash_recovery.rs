use lillibrain::pos_io::PosIo;
use std::fs::OpenOptions;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use lillibrain::consts::{HDR_WRITE_VERSION_OFFSET, PAGE_SIZE, WRITE_VERSION_WAL};
use lillibrain::journal::journal_path_for;
use lillibrain::wal::{wal_path_for, WalWriter};
use lillibrain::{Store, StoreError};

fn temp_db() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("brain.lilli");
    (dir, path)
}

fn new_tree(store: &Store) -> u32 {
    store.create_tree().unwrap()
}

#[test]
fn crash_recovery_rollback_restores_pre_transaction_state() {
    let (_d, path) = temp_db();
    let store = Store::open(&path).unwrap();
    let root = new_tree(&store);

    store.begin_write().unwrap();
    {
        let t = store.tree(root);
        t.insert(1, b"one").unwrap();
        t.insert(2, b"two").unwrap();
    }
    store.commit().unwrap();
    let baseline = store.tree(root).full_scan().unwrap();

    store.begin_write().unwrap();
    {
        let t = store.tree(root);
        t.insert(3, b"three").unwrap();
        t.insert(4, b"four").unwrap();
        t.delete(1).unwrap();
    }
    store.rollback().unwrap();

    let after = store.tree(root).full_scan().unwrap();
    assert_eq!(
        after, baseline,
        "rollback must restore the pre-transaction state"
    );
    assert!(store.check_integrity(root).unwrap().is_empty());
}

#[test]
fn crash_recovery_journal_commit_survives_reopen() {
    let (_d, path) = temp_db();
    let root;
    {
        let store = Store::open(&path).unwrap();
        root = new_tree(&store);
        store.begin_write().unwrap();
        {
            let t = store.tree(root);
            for k in 0..50i64 {
                t.insert(k, format!("v{k}").as_bytes()).unwrap();
            }
        }
        store.commit().unwrap();
    }
    let store = Store::open(&path).unwrap();
    let scan = store.tree(root).full_scan().unwrap();
    assert_eq!(scan.len(), 50);
    assert_eq!(scan[7], (7, b"v7".to_vec()));
    assert!(store.check_integrity(root).unwrap().is_empty());
}

#[test]
fn crash_recovery_enable_wal_flips_header_and_routes_commit() {
    let (_d, path) = temp_db();
    let root;
    {
        let store = Store::open(&path).unwrap();
        root = new_tree(&store);
        store.enable_wal_mode().unwrap();
        assert!(store.is_wal_mode());

        store.begin_write().unwrap();
        {
            let t = store.tree(root);
            for k in 0..30i64 {
                t.insert(k, format!("w{k}").as_bytes()).unwrap();
            }
        }
        store.commit().unwrap();

        let scan = store.tree(root).full_scan().unwrap();
        assert_eq!(scan.len(), 30);
    }
    let f = OpenOptions::new().read(true).open(&path).unwrap();
    let mut vbyte = [0u8; 1];
    f.read_exact_at(&mut vbyte, HDR_WRITE_VERSION_OFFSET as u64)
        .unwrap();
    assert_eq!(vbyte[0], WRITE_VERSION_WAL);

    let store = Store::open(&path).unwrap();
    let scan = store.tree(root).full_scan().unwrap();
    assert_eq!(scan.len(), 30);
    assert_eq!(scan[5], (5, b"w5".to_vec()));
    assert!(store.check_integrity(root).unwrap().is_empty());
}

#[test]
fn crash_recovery_wal_rollback_drops_uncommitted() {
    let (_d, path) = temp_db();
    let store = Store::open(&path).unwrap();
    let root = new_tree(&store);
    store.enable_wal_mode().unwrap();

    store.begin_write().unwrap();
    {
        let t = store.tree(root);
        t.insert(1, b"keep").unwrap();
    }
    store.commit().unwrap();

    store.begin_write().unwrap();
    {
        let t = store.tree(root);
        t.insert(2, b"drop").unwrap();
        t.insert(3, b"drop").unwrap();
    }
    store.rollback().unwrap();

    let scan = store.tree(root).full_scan().unwrap();
    assert_eq!(scan, vec![(1, b"keep".to_vec())]);
    assert!(store.check_integrity(root).unwrap().is_empty());
}

#[test]
fn crash_recovery_killpoint_before_commit_journal() {
    let (_d, path) = temp_db();
    let root;
    {
        let store = Store::open(&path).unwrap();
        root = new_tree(&store);
        store.begin_write().unwrap();
        {
            let t = store.tree(root);
            t.insert(1, b"committed").unwrap();
        }
        store.commit().unwrap();

        store.begin_write().unwrap();
        {
            let t = store.tree(root);
            t.insert(2, b"never").unwrap();
            t.insert(3, b"never").unwrap();
        }
        drop(store);
    }
    let store = Store::open(&path).unwrap();
    let scan = store.tree(root).full_scan().unwrap();
    assert_eq!(
        scan,
        vec![(1, b"committed".to_vec())],
        "uncommitted txn gone"
    );
    assert!(store.check_integrity(root).unwrap().is_empty());
    assert!(!journal_path_for(&path).exists());
}

#[test]
fn crash_recovery_killpoint_committed_journal_replays() {
    let (_d, path) = temp_db();
    let root;
    {
        let store = Store::open(&path).unwrap();
        root = new_tree(&store);
        store.begin_write().unwrap();
        {
            let t = store.tree(root);
            for k in 0..20i64 {
                t.insert(k, format!("b{k}").as_bytes()).unwrap();
            }
        }
        store.commit().unwrap();
    }
    let pre = {
        let store = Store::open(&path).unwrap();
        store.tree(root).full_scan().unwrap()
    };

    use lillibrain::journal::Journal;
    let root_offset = (root as u64 - 1) * PAGE_SIZE as u64;
    let before_image = {
        let f = OpenOptions::new().read(true).open(&path).unwrap();
        let mut buf = vec![0u8; PAGE_SIZE];
        f.read_exact_at(&mut buf, root_offset).unwrap();
        buf
    };
    {
        let mut j = Journal::create(&path).unwrap();
        j.record_before_image(root, &before_image);
        j.flush_pending().unwrap();
        j.sync().unwrap();
        j.write_page_count().unwrap();
        j.sync().unwrap();
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        f.write_all_at(&vec![0xEE; PAGE_SIZE], root_offset).unwrap();
        f.sync_all().unwrap();
    }

    let store = Store::open(&path).unwrap();
    let after = store.tree(root).full_scan().unwrap();
    assert_eq!(
        after, pre,
        "committed journal before-image restored on reopen"
    );
    assert!(store.check_integrity(root).unwrap().is_empty());
    assert!(!journal_path_for(&path).exists());
}

#[test]
fn crash_recovery_killpoint_torn_wal_frame() {
    let (_d, path) = temp_db();
    let root;
    {
        let store = Store::open(&path).unwrap();
        root = new_tree(&store);
        store.enable_wal_mode().unwrap();
        store.begin_write().unwrap();
        {
            let t = store.tree(root);
            for k in 0..10i64 {
                t.insert(k, format!("c{k}").as_bytes()).unwrap();
            }
        }
        store.commit().unwrap();
        drop(store);
    }

    let wal_path = wal_path_for(&path);
    {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&wal_path)
            .unwrap();
        let len = f.metadata().unwrap().len();
        f.write_all_at(&[0u8; 16], len).unwrap();
        f.sync_all().unwrap();
    }

    let store = Store::open(&path).unwrap();
    let scan = store.tree(root).full_scan().unwrap();
    assert_eq!(
        scan.len(),
        10,
        "committed frames replayed; torn tail ignored"
    );
    assert!(store.check_integrity(root).unwrap().is_empty());
}

#[test]
fn crash_recovery_wal_recovery_is_idempotent() {
    let (_d, path) = temp_db();
    let root;
    {
        let store = Store::open(&path).unwrap();
        root = new_tree(&store);
        store.enable_wal_mode().unwrap();
        store.begin_write().unwrap();
        {
            let t = store.tree(root);
            for k in 0..15i64 {
                t.insert(k, format!("i{k}").as_bytes()).unwrap();
            }
        }
        store.commit().unwrap();
        drop(store);
    }
    let first = {
        let store = Store::open(&path).unwrap();
        store.tree(root).full_scan().unwrap()
    };
    let second = {
        let store = Store::open(&path).unwrap();
        store.tree(root).full_scan().unwrap()
    };
    assert_eq!(first, second, "replay twice == replay once");
    assert_eq!(first.len(), 15);
}

#[test]
fn crash_recovery_wal_double_replay_same_bytes() {
    let (_d, path) = temp_db();
    let dbf = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(&path)
        .unwrap();
    dbf.set_len((5 * PAGE_SIZE) as u64).unwrap();
    drop(dbf);

    let wal_path = wal_path_for(&path);
    {
        let mut w = WalWriter::open(&path).unwrap();
        w.commit_transaction(&[(4, vec![0xA1; PAGE_SIZE]), (5, vec![0xB2; PAGE_SIZE])], 5)
            .unwrap();
    }
    let sidecar_bytes = std::fs::read(&wal_path).unwrap();

    use lillibrain::wal::recover_wal_on_open;
    recover_wal_on_open(&path, &wal_path, PAGE_SIZE).unwrap();
    let after_once = std::fs::read(&path).unwrap();

    std::fs::write(&wal_path, &sidecar_bytes).unwrap();
    recover_wal_on_open(&path, &wal_path, PAGE_SIZE).unwrap();
    let after_twice = std::fs::read(&path).unwrap();

    assert_eq!(
        after_once, after_twice,
        "double replay writes identical bytes"
    );
}

fn seed_checkpointed_tree(path: &std::path::Path, keys: std::ops::Range<i64>) -> u32 {
    let store = Store::open(path).unwrap();
    let root = new_tree(&store);
    store.enable_wal_mode().unwrap();
    store.begin_write().unwrap();
    {
        let t = store.tree(root);
        for k in keys {
            t.insert(k, vec![(k & 0xFF) as u8; 512].as_slice()).unwrap();
        }
    }
    store.commit().unwrap();
    store.checkpoint().unwrap();
    root
}

#[test]
fn ro_reader_happy_path_read_is_unchanged_without_a_concurrent_checkpoint() {
    let (_d, path) = temp_db();
    let root = seed_checkpointed_tree(&path, 0..200);

    let writer = Store::open(&path).unwrap();

    let reader = Store::open_read_only(&path).unwrap();
    let scan = reader.tree(root).full_scan().unwrap();
    assert_eq!(scan.len(), 200, "happy-path read returns the whole tree");
    assert_eq!(scan[7].0, 7);
    assert_eq!(scan[7].1, vec![7u8; 512]);

    drop(writer);
}

#[test]
fn ro_reader_under_concurrent_checkpoint_is_consistent_or_typed_error() {
    let (_d, path) = temp_db();
    let root = seed_checkpointed_tree(&path, 0..400);

    let writer = Store::open(&path).unwrap();

    let reader = Store::open_read_only(&path).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let writer_stop = stop.clone();
    let writer_path = path.clone();
    let churn = std::thread::spawn(move || {
        let mut next = 1_000i64;
        while !writer_stop.load(Ordering::Relaxed) {
            writer.begin_write().unwrap();
            {
                let t = writer.tree(root);
                for _ in 0..32 {
                    t.insert(next, vec![(next & 0xFF) as u8; 512].as_slice())
                        .unwrap();
                    next += 1;
                }
            }
            writer.commit().unwrap();
            writer.checkpoint().unwrap();
        }
        writer
    });

    let mut saw_typed_error = false;
    let mut saw_consistent = false;
    for _ in 0..400 {
        match reader.tree(root).full_scan() {
            Ok(rows) => {
                for (k, v) in &rows {
                    assert_eq!(
                        v.as_slice(),
                        vec![(*k & 0xFF) as u8; 512].as_slice(),
                        "a returned row must be internally consistent, never a torn cross-generation read"
                    );
                }
                saw_consistent = true;
            }
            Err(StoreError::Integrity { .. }) | Err(StoreError::CrcMismatch { .. }) => {
                saw_typed_error = true;
            }
            Err(other) => panic!("unexpected error kind: {other:?}"),
        }
    }

    stop.store(true, Ordering::Relaxed);
    let writer = churn.join().unwrap();

    assert!(
        saw_consistent || saw_typed_error,
        "the reader produced neither a consistent snapshot nor a typed error"
    );

    drop(writer);
}

#[test]
fn ro_reader_returns_typed_error_when_checkpoint_advances_after_open() {
    let (_d, path) = temp_db();
    let root = seed_checkpointed_tree(&path, 0..400);

    let writer = Store::open(&path).unwrap();
    let reader = Store::open_read_only(&path).unwrap();

    let snapshot_pages = reader.db_size().unwrap();
    assert!(
        snapshot_pages > root,
        "the seeded tree must span several pages"
    );
    let uncached_page = root;
    assert!(
        !reader.pager().is_cached(uncached_page),
        "the chosen page must be uncached"
    );

    for batch in 0..4 {
        writer.begin_write().unwrap();
        {
            let t = writer.tree(root);
            for i in 0..64i64 {
                let k = 10_000 + batch * 64 + i;
                t.insert(k, vec![(k & 0xFF) as u8; 512].as_slice()).unwrap();
            }
        }
        writer.commit().unwrap();
        writer.checkpoint().unwrap();
    }

    let fresh = Store::open_read_only(&path).unwrap();
    let fresh_scan = fresh.tree(root).full_scan().unwrap();
    assert!(
        fresh_scan.len() >= 400,
        "a freshly opened reader sees a consistent, larger snapshot"
    );

    let err = reader.pager().read_page(uncached_page).unwrap_err();
    match err {
        StoreError::SnapshotFence { detail } => {
            assert!(
                detail.contains("read-only snapshot invalidated"),
                "expected the snapshot-fence error, got: {detail}"
            );
        }
        StoreError::CrcMismatch { .. } => {
        }
        other => panic!("expected a typed fence/checksum error, got {other:?}"),
    }

    drop(writer);
}

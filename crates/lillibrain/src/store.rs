use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use crate::btree::cursor::{init_root_leaf, Cursor};
use crate::error::Result;
use crate::pager::Pager;

pub struct Store {
    pager: Pager,
    cell_counts: Mutex<HashMap<u32, u64>>,
    cell_counts_txn_snapshot: Mutex<Option<HashMap<u32, u64>>>,
}

impl Store {
    fn from_pager(pager: Pager) -> Store {
        Store {
            pager,
            cell_counts: Mutex::new(HashMap::new()),
            cell_counts_txn_snapshot: Mutex::new(None),
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Store> {
        Ok(Store::from_pager(Pager::open(path)?))
    }

    /// The caller must read a checkpointed store (no pending WAL).
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Store> {
        Ok(Store::from_pager(Pager::open_read_only(path)?))
    }

    fn counts(&self) -> std::sync::MutexGuard<'_, HashMap<u32, u64>> {
        match self.cell_counts.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                let mut g = poisoned.into_inner();
                g.clear();
                g
            }
        }
    }

    fn counts_snapshot(&self) -> std::sync::MutexGuard<'_, Option<HashMap<u32, u64>>> {
        self.cell_counts_txn_snapshot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn refresh_read_only(&mut self) -> Result<bool> {
        let changed = self.pager.refresh_ro_snapshot()?;
        if changed {
            self.counts().clear();
        }
        Ok(changed)
    }

    fn adjust_cell_count(&self, root: u32, delta: i64) {
        let mut counts = self.counts();
        if let Some(c) = counts.get_mut(&root) {
            *c = c.saturating_add_signed(delta);
        }
    }

    pub fn create_tree(&self) -> Result<u32> {
        let root = self.pager.extend_file()?;
        init_root_leaf(&self.pager, root)?;
        self.pager.flush()?;
        Ok(root)
    }

    pub fn tree(&self, root_page_no: u32) -> Tree<'_> {
        Tree {
            store: self,
            root_page_no,
        }
    }

    pub fn set_cache_pages(&self, n: Option<usize>) {
        self.pager.set_cache_pages(n);
    }

    pub fn flush(&self) -> Result<()> {
        self.pager.flush()
    }

    pub fn unlock(&self) -> Result<()> {
        self.pager.unlock()
    }

    pub fn is_open(&self) -> bool {
        self.pager.is_open()
    }

    pub fn enable_wal_mode(&self) -> Result<()> {
        self.pager.enable_wal_mode()
    }

    pub fn is_wal_mode(&self) -> bool {
        self.pager.is_wal_mode()
    }

    pub fn begin_write(&self) -> Result<()> {
        self.pager.begin_write()?;
        let snapshot = self.counts().clone();
        *self.counts_snapshot() = Some(snapshot);
        Ok(())
    }

    pub fn commit(&self) -> Result<()> {
        let result = self.pager.commit();
        if result.is_ok() {
            *self.counts_snapshot() = None;
        }
        result
    }

    pub fn rollback(&self) -> Result<()> {
        // Restore the count cache to its pre-transaction snapshot; when no snapshot
        // exists (a rollback without a begin), drop the cache entirely — a stale count
        // must never survive an ambiguous abort.
        let restored = self.counts_snapshot().take();
        let mut counts = self.counts();
        match restored {
            Some(restored) => *counts = restored,
            None => counts.clear(),
        }
        drop(counts);
        self.pager.rollback()
    }

    pub fn checkpoint(&self) -> Result<()> {
        self.pager.checkpoint()
    }

    pub fn db_size(&self) -> Result<u32> {
        self.pager.db_size()
    }

    pub fn free_page_count(&self) -> Result<u32> {
        self.pager.freelist_count()
    }

    pub fn check_integrity(&self, root_page_no: u32) -> Result<Vec<String>> {
        let reserved: Vec<u32> = [2u32, 3u32]
            .into_iter()
            .filter(|&p| p != root_page_no)
            .collect();
        crate::check::check_integrity_with_reserved(&self.pager, root_page_no, &reserved)
    }

    pub fn pager(&self) -> &Pager {
        &self.pager
    }

    pub fn path(&self) -> &Path {
        self.pager.path()
    }

    pub fn read_count(&self) -> u64 {
        self.pager.read_count()
    }

    pub fn reset_read_count(&self) {
        self.pager.reset_read_count();
    }

    pub fn full_scan_count(&self) -> u64 {
        self.pager.full_scan_count()
    }

    pub fn reset_full_scan_count(&self) {
        self.pager.reset_full_scan_count();
    }

    pub fn cells_visited_count(&self) -> u64 {
        self.pager.cells_visited_count()
    }

    pub fn reset_cells_visited_count(&self) {
        self.pager.reset_cells_visited_count();
    }
}

pub struct Tree<'s> {
    store: &'s Store,
    root_page_no: u32,
}

impl Tree<'_> {
    pub fn root_page_no(&self) -> u32 {
        self.root_page_no
    }

    fn cursor(&self) -> Cursor<'_> {
        Cursor::new(&self.store.pager, self.root_page_no)
    }

    pub fn insert(&self, key: i64, value: &[u8]) -> Result<()> {
        let mut cursor = self.cursor();
        let added = cursor.insert(key, value)?;
        if added {
            self.store.adjust_cell_count(self.root_page_no, 1);
        }
        self.store.pager.flush()
    }

    pub fn get(&self, key: i64) -> Result<Option<Vec<u8>>> {
        let mut cursor = self.cursor();
        cursor.get(key)
    }

    pub fn get_many(&self, keys: &[i64]) -> Result<Vec<(i64, Vec<u8>)>> {
        let mut cursor = self.cursor();
        cursor.get_many(keys)
    }

    pub fn delete(&self, key: i64) -> Result<()> {
        let mut cursor = self.cursor();
        let removed = cursor.delete(key)?;
        if removed {
            self.store.adjust_cell_count(self.root_page_no, -1);
        }
        self.store.pager.flush()
    }

    pub fn max_key(&self) -> Result<Option<i64>> {
        self.cursor().max_key()
    }

    pub fn full_scan(&self) -> Result<Vec<(i64, Vec<u8>)>> {
        self.cursor().full_scan()
    }

    pub fn count_cells(&self) -> Result<u64> {
        if let Some(&c) = self.store.counts().get(&self.root_page_no) {
            return Ok(c);
        }
        let walked = self.cursor().count_cells()?;
        self.store.counts().insert(self.root_page_no, walked);
        Ok(walked)
    }

    pub fn scan_cells_with<E, F>(&self, visitor: F) -> std::result::Result<(), E>
    where
        E: From<crate::error::StoreError>,
        F: FnMut(i64, Vec<u8>) -> std::result::Result<(), E>,
    {
        self.cursor().scan_cells_with(visitor)
    }

    pub fn range_scan(&self, lo: i64, hi: i64) -> Result<Vec<(i64, Vec<u8>)>> {
        self.cursor().range_scan(lo, hi)
    }
}

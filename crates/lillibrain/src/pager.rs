use crate::pos_io::PosIo;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use fs4::FileExt as Fs4FileExt;
use parking_lot::Mutex;

use crate::consts::{
    DB_MAGIC, HDR_DB_SIZE_OFFSET, HDR_FIRST_FREELIST_OFFSET, HDR_FREELIST_COUNT_OFFSET,
    HDR_MAGIC_OFFSET, HDR_PAGE_SIZE_OFFSET, HDR_READ_VERSION_OFFSET, HDR_WRITE_VERSION_OFFSET,
    PAGE_CRC_COVERED, PAGE_CRC_OFFSET, PAGE_SIZE, WRITE_VERSION_JOURNAL, WRITE_VERSION_WAL,
};
use crate::error::{Result, StoreError};
use crate::io::{durable_fsync, fsync_parent_directory};
use crate::journal::{journal_path_for, recover_journal_on_open, Journal};
use crate::wal::{
    read_checkpoint_generation, read_committed_wal_frames_to_end, recover_wal_on_open,
    wal_path_for, CheckpointGeneration, WalWriter,
};

const HEADER_PAGE: u32 = 1;

pub const RO_SNAPSHOT_FENCE_PREFIX: &str = "read-only snapshot invalidated";

fn page_crc(page: &[u8]) -> u32 {
    crc32fast::hash(&page[..PAGE_CRC_COVERED])
}

fn stamp_crc(page: &mut [u8]) {
    let crc = page_crc(page);
    page[PAGE_CRC_OFFSET..PAGE_CRC_OFFSET + 4].copy_from_slice(&crc.to_be_bytes());
}

fn stored_crc(page: &[u8]) -> u32 {
    u32::from_be_bytes(
        page[PAGE_CRC_OFFSET..PAGE_CRC_OFFSET + 4]
            .try_into()
            .unwrap(),
    )
}

struct CacheEntry {
    buf: Vec<u8>,
    used: u64,
}

struct Inner {
    cache: HashMap<u32, CacheEntry>,
    dirty: std::collections::HashSet<u32>,
    pinned: std::collections::HashSet<u32>,
    max_cached_pages: Option<usize>,
    clock: u64,
}

struct TxState {
    open: bool,
    pre_txn_db_size: u32,
    journal: Option<Journal>,
    wal: Option<WalWriter>,
    wal_mode: bool,
}

pub struct Pager {
    path: PathBuf,
    file: Mutex<Option<File>>,
    page_size: usize,
    inner: Mutex<Inner>,
    tx: Mutex<TxState>,
    pub root_page_no: u32,
    read_counter: std::sync::atomic::AtomicU64,
    full_scan_counter: std::sync::atomic::AtomicU64,
    cells_visited_counter: std::sync::atomic::AtomicU64,
    read_only: bool,
    wal_overlay: HashMap<u32, Vec<u8>>,
    ro_snapshot_fence: Option<RoSnapshotFence>,
    wal_committed_end: u64,
}

struct RoSnapshotFence {
    main_len: u64,
    generation: Option<CheckpointGeneration>,
    wal_path: PathBuf,
}

impl Pager {
    pub fn open(path: impl AsRef<Path>) -> Result<Pager> {
        let path = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        Fs4FileExt::try_lock(&file).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                format!("store is locked: {e}"),
            )
        })?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o600);
            let _ = std::fs::set_permissions(&path, perms);
        }

        let existing_size = file.metadata()?.len();

        let pager = Pager {
            path,
            file: Mutex::new(Some(file)),
            page_size: PAGE_SIZE,
            inner: Mutex::new(Inner {
                cache: HashMap::new(),
                dirty: std::collections::HashSet::new(),
                pinned: {
                    let mut s = std::collections::HashSet::new();
                    s.insert(HEADER_PAGE);
                    s
                },
                max_cached_pages: None,
                clock: 0,
            }),
            tx: Mutex::new(TxState {
                open: false,
                pre_txn_db_size: 0,
                journal: None,
                wal: None,
                wal_mode: false,
            }),
            root_page_no: 2,
            read_counter: std::sync::atomic::AtomicU64::new(0),
            full_scan_counter: std::sync::atomic::AtomicU64::new(0),
            cells_visited_counter: std::sync::atomic::AtomicU64::new(0),
            read_only: false,
            wal_overlay: HashMap::new(),
            ro_snapshot_fence: None,
            wal_committed_end: 0,
        };

        if existing_size == 0 {
            pager.init_fresh_file()?;
        } else {
            pager.recover_if_needed()?;
            let _ = pager.read_page(1)?;
            pager.attach_wal_if_header_says_so()?;
        }
        Ok(pager)
    }

    fn capture_ro_view(
        wal_path: &Path,
        page_size: usize,
        main_len: &dyn Fn() -> Result<u64>,
    ) -> Result<(
        HashMap<u32, Vec<u8>>,
        u64,
        Option<CheckpointGeneration>,
        u64,
    )> {
        const ATTEMPTS: u32 = 8;
        let mut prev_probe: Option<(u64, Option<CheckpointGeneration>, u64)> = None;
        for attempt in 0..ATTEMPTS {
            let gen_before = read_checkpoint_generation(wal_path);
            let (overlay, end) = read_committed_wal_frames_to_end(wal_path, page_size);
            let main_len_after = main_len()?;
            let wal_len_after = std::fs::metadata(wal_path).map(|m| m.len()).unwrap_or(0);
            let gen_after = read_checkpoint_generation(wal_path);
            if gen_after == gen_before {
                let complete = if wal_len_after <= crate::consts::WAL_HEADER_SIZE as u64 {
                    true
                } else {
                    end >= crate::consts::WAL_HEADER_SIZE as u64
                        && wal_len_after.saturating_sub(end) < crate::consts::WAL_FRAME_SIZE as u64
                };
                if complete {
                    return Ok((overlay, main_len_after, gen_after, end));
                }
                let probe = (wal_len_after, gen_after, end);
                if prev_probe.as_ref() == Some(&probe) {
                    return Ok((overlay, main_len_after, gen_after, end));
                }
                prev_probe = Some(probe);
            } else {
                prev_probe = None;
            }
            std::thread::sleep(std::time::Duration::from_micros(150 * (attempt as u64 + 1)));
        }
        Err(StoreError::Integrity {
            detail: "read-only snapshot capture: WAL kept tearing across bounded retries"
                .to_string(),
        })
    }

    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Pager> {
        let path = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .read(true)
            .write(false)
            .create(false)
            .open(&path)?;

        let existing_size = file.metadata()?.len();
        if existing_size == 0 {
            return Err(StoreError::Integrity {
                detail: "open_read_only: store file is empty".to_string(),
            });
        }

        let wal_path = wal_path_for(&path);
        let main_len = |f: &File| -> Result<u64> { Ok(f.metadata()?.len()) };
        let (wal_overlay, fence_main_len, fence_generation, committed_end) =
            Self::capture_ro_view(&wal_path, PAGE_SIZE, &|| main_len(&file))?;

        let ro_snapshot_fence = Some(RoSnapshotFence {
            main_len: fence_main_len,
            generation: fence_generation,
            wal_path,
        });

        let pager = Pager {
            path,
            file: Mutex::new(Some(file)),
            page_size: PAGE_SIZE,
            inner: Mutex::new(Inner {
                cache: HashMap::new(),
                dirty: std::collections::HashSet::new(),
                pinned: {
                    let mut s = std::collections::HashSet::new();
                    s.insert(HEADER_PAGE);
                    s
                },
                max_cached_pages: None,
                clock: 0,
            }),
            tx: Mutex::new(TxState {
                open: false,
                pre_txn_db_size: 0,
                journal: None,
                wal: None,
                wal_mode: false,
            }),
            root_page_no: 2,
            read_counter: std::sync::atomic::AtomicU64::new(0),
            full_scan_counter: std::sync::atomic::AtomicU64::new(0),
            cells_visited_counter: std::sync::atomic::AtomicU64::new(0),
            read_only: true,
            wal_overlay,
            ro_snapshot_fence,
            wal_committed_end: committed_end,
        };

        let _ = pager.read_page(1)?;
        Ok(pager)
    }

    fn with_file<T, Op>(&self, mut op: Op) -> Result<T>
    where
        Op: FnMut(&File) -> Result<T>,
    {
        let guard = self.file.lock();
        match guard.as_ref() {
            Some(file) => op(file),
            None => Err(StoreError::Io(std::io::Error::new(
                std::io::ErrorKind::NotConnected,
                "pager file already closed",
            ))),
        }
    }

    fn validate_ro_snapshot_fence(&self) -> Result<()> {
        let Some(fence) = self.ro_snapshot_fence.as_ref() else {
            return Ok(());
        };
        let current_len = self.with_file(|f| Ok(f.metadata()?.len()))?;
        if current_len != fence.main_len {
            return Err(StoreError::SnapshotFence {
                detail: format!(
                    "{RO_SNAPSHOT_FENCE_PREFIX}: main file size changed under a concurrent checkpoint"
                ),
            });
        }
        let current_generation = read_checkpoint_generation(&fence.wal_path);
        if current_generation != fence.generation {
            return Err(StoreError::SnapshotFence {
                detail: format!(
                    "{RO_SNAPSHOT_FENCE_PREFIX}: checkpoint generation advanced under a concurrent checkpoint"
                ),
            });
        }
        Ok(())
    }

    pub fn revalidate_ro_snapshot_fence(&self) -> Result<()> {
        self.validate_ro_snapshot_fence()
    }

    pub fn refresh_ro_snapshot(&mut self) -> Result<bool> {
        if !self.read_only {
            return Err(StoreError::Integrity {
                detail: "refresh_ro_snapshot: pager is not read-only".to_string(),
            });
        }
        let Some(fence) = self.ro_snapshot_fence.as_ref() else {
            return Err(StoreError::Integrity {
                detail: "refresh_ro_snapshot: read-only pager has no snapshot fence".to_string(),
            });
        };
        let wal_path = fence.wal_path.clone();
        let fence_main_len = fence.main_len;
        let fence_generation = fence.generation;
        let (new_overlay, current_len, current_generation, committed_end) =
            Self::capture_ro_view(&wal_path, self.page_size, &|| {
                self.with_file(|f| Ok(f.metadata()?.len()))
            })?;
        let checkpoint_crossed =
            current_len != fence_main_len || current_generation != fence_generation;
        if !checkpoint_crossed && committed_end < self.wal_committed_end {
            return Err(StoreError::Integrity {
                detail: format!(
                    "refresh_ro_snapshot: captured tail {committed_end} behind adopted tail {}",
                    self.wal_committed_end
                ),
            });
        }
        let unfenceable = current_generation.is_none()
            && fence_generation.is_none()
            && new_overlay.is_empty()
            && self.wal_overlay.is_empty();
        if !unfenceable && !checkpoint_crossed && new_overlay == self.wal_overlay {
            return Ok(false);
        }
        {
            let mut inner = self.inner.lock();
            if checkpoint_crossed || unfenceable {
                inner.cache.clear();
            } else {
                for page_no in new_overlay.keys() {
                    if self.wal_overlay.get(page_no) != new_overlay.get(page_no) {
                        inner.cache.remove(page_no);
                    }
                }
            }
        }
        self.wal_overlay = new_overlay;
        self.wal_committed_end = committed_end;
        self.ro_snapshot_fence = Some(RoSnapshotFence {
            main_len: current_len,
            generation: current_generation,
            wal_path,
        });
        Ok(true)
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn is_open(&self) -> bool {
        self.file.lock().is_some()
    }

    fn init_fresh_file(&self) -> Result<()> {
        let mut header = vec![0u8; self.page_size];
        header[HDR_MAGIC_OFFSET..HDR_MAGIC_OFFSET + DB_MAGIC.len()].copy_from_slice(&DB_MAGIC);
        header[HDR_PAGE_SIZE_OFFSET..HDR_PAGE_SIZE_OFFSET + 2]
            .copy_from_slice(&(self.page_size as u16).to_be_bytes());
        header[HDR_WRITE_VERSION_OFFSET] = WRITE_VERSION_JOURNAL;
        header[HDR_READ_VERSION_OFFSET] = WRITE_VERSION_JOURNAL;
        header[HDR_DB_SIZE_OFFSET..HDR_DB_SIZE_OFFSET + 4].copy_from_slice(&3u32.to_be_bytes());

        let root = vec![0u8; self.page_size];
        let meta = vec![0u8; self.page_size];

        self.write_page(1, &header)?;
        self.write_page(2, &root)?;
        self.write_page(3, &meta)?;
        self.flush()?;
        Ok(())
    }

    fn recover_if_needed(&self) -> Result<()> {
        let mut vbyte = [0u8; 1];
        if self
            .with_file(|f| Ok(f.read_exact_at(&mut vbyte, HDR_WRITE_VERSION_OFFSET as u64)?))
            .is_err()
        {
            return Ok(());
        }
        if vbyte[0] == WRITE_VERSION_WAL {
            let wal_path = wal_path_for(&self.path);
            recover_wal_on_open(&self.path, &wal_path, self.page_size)?;
            return Ok(());
        }
        let journal_path = journal_path_for(&self.path);
        recover_journal_on_open(&self.path, &journal_path)
    }

    fn attach_wal_if_header_says_so(&self) -> Result<()> {
        let mut vbyte = [0u8; 1];
        self.with_file(|f| Ok(f.read_exact_at(&mut vbyte, HDR_WRITE_VERSION_OFFSET as u64)?))?;
        if vbyte[0] == WRITE_VERSION_WAL {
            let mut tx = self.tx.lock();
            if tx.wal.is_none() {
                tx.wal = Some(WalWriter::open(&self.path)?);
                tx.wal_mode = true;
            }
        }
        Ok(())
    }

    pub fn enable_wal_mode(&self) -> Result<()> {
        {
            let tx = self.tx.lock();
            if tx.wal_mode {
                return Ok(());
            }
        }
        let writer = WalWriter::open(&self.path)?;

        let header_bytes = {
            let mut inner = self.inner.lock();
            let mut h = self.ensure_cached(&mut inner, 1)?;
            h[HDR_WRITE_VERSION_OFFSET] = WRITE_VERSION_WAL;
            h[HDR_READ_VERSION_OFFSET] = WRITE_VERSION_WAL;
            stamp_crc(&mut h);
            self.store_dirty(&mut inner, 1, h.clone());
            inner.dirty.remove(&1);
            h
        };
        self.with_file(|f| Ok(f.write_all_at(&header_bytes, 0)?))?;
        self.with_file(|f| durable_fsync(f))?;

        let mut tx = self.tx.lock();
        tx.wal = Some(writer);
        tx.wal_mode = true;
        Ok(())
    }

    pub fn is_wal_mode(&self) -> bool {
        self.tx.lock().wal_mode
    }

    pub fn begin_write(&self) -> Result<()> {
        if self.read_only {
            return Err(StoreError::Integrity {
                detail: "begin_write: pager is read-only".to_string(),
            });
        }
        let pre_size = self.db_size()?;
        let mut tx = self.tx.lock();
        if tx.open {
            return Err(StoreError::Integrity {
                detail: "begin_write: a transaction is already open".to_string(),
            });
        }
        tx.open = true;
        tx.pre_txn_db_size = pre_size;
        if !tx.wal_mode {
            tx.journal = Some(Journal::create(&self.path)?);
        }
        Ok(())
    }

    pub fn in_transaction(&self) -> bool {
        self.tx.lock().open
    }

    fn capture_before_image(&self, page_no: u32) -> Result<()> {
        let mut tx = self.tx.lock();
        if !tx.open || tx.wal_mode {
            return Ok(());
        }
        let pre_size = tx.pre_txn_db_size;
        if page_no > pre_size {
            return Ok(());
        }
        if let Some(journal) = tx.journal.as_mut() {
            let mut buf = vec![0u8; self.page_size];
            let offset = (page_no as u64 - 1) * self.page_size as u64;
            self.with_file(|f| Ok(f.read_exact_at(&mut buf, offset)?))?;
            journal.record_before_image(page_no, &buf);
        }
        Ok(())
    }

    fn offset_of(&self, page_no: u32) -> u64 {
        (page_no as u64 - 1) * self.page_size as u64
    }

    fn read_header_u32(&self, offset: usize) -> Result<u32> {
        let mut inner = self.inner.lock();
        let buf = self.ensure_cached(&mut inner, 1)?;
        Ok(u32::from_be_bytes(
            buf[offset..offset + 4].try_into().unwrap(),
        ))
    }

    pub fn db_size(&self) -> Result<u32> {
        self.read_header_u32(HDR_DB_SIZE_OFFSET)
    }

    pub fn physical_page_count(&self) -> Result<u32> {
        let len = self.with_file(|f| Ok(f.metadata()?.len()))?;
        Ok((len / PAGE_SIZE as u64) as u32)
    }

    pub fn first_freelist_trunk(&self) -> Result<u32> {
        self.read_header_u32(HDR_FIRST_FREELIST_OFFSET)
    }

    pub fn freelist_count(&self) -> Result<u32> {
        self.read_header_u32(HDR_FREELIST_COUNT_OFFSET)
    }

    pub fn update_header_u32(&self, offset: usize, value: u32) -> Result<()> {
        self.capture_before_image(1)?;
        let mut inner = self.inner.lock();
        let mut buf = self.ensure_cached(&mut inner, 1)?;
        buf[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
        self.store_dirty(&mut inner, 1, buf);
        Ok(())
    }

    pub fn set_cache_pages(&self, n: Option<usize>) {
        let mut inner = self.inner.lock();
        inner.max_cached_pages = n;
        self.evict_if_over_budget(&mut inner);
    }

    pub fn pin_page(&self, page_no: u32) {
        self.inner.lock().pinned.insert(page_no);
    }

    pub fn unpin_page(&self, page_no: u32) {
        if page_no != HEADER_PAGE {
            self.inner.lock().pinned.remove(&page_no);
        }
    }

    pub fn cached_len(&self) -> usize {
        self.inner.lock().cache.len()
    }

    pub fn is_cached(&self, page_no: u32) -> bool {
        self.inner.lock().cache.contains_key(&page_no)
    }

    pub fn read_page(&self, page_no: u32) -> Result<Vec<u8>> {
        self.read_counter
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut inner = self.inner.lock();
        let header = self.ensure_cached(&mut inner, 1)?;
        let db_size = u32::from_be_bytes(
            header[HDR_DB_SIZE_OFFSET..HDR_DB_SIZE_OFFSET + 4]
                .try_into()
                .unwrap(),
        );
        if page_no == 0 || page_no > db_size {
            return Err(StoreError::PageOutOfBounds { page_no, db_size });
        }
        self.ensure_cached(&mut inner, page_no)
    }

    /// Does NOT touch the page cache — the caller decides whether to cache the result
    /// (`ensure_present`) or use it transiently (a scan that must not pollute or thrash the
    /// LRU cache).
    fn load_and_verify_page(&self, page_no: u32) -> Result<Vec<u8>> {
        let buf = if self.read_only {
            match self.wal_overlay.get(&page_no) {
                Some(b) => b.clone(),
                None => {
                    self.validate_ro_snapshot_fence()?;
                    let mut b = vec![0u8; self.page_size];
                    let offset = self.offset_of(page_no);
                    self.with_file(|f| Ok(f.read_exact_at(&mut b, offset)?))?;
                    b
                }
            }
        } else {
            match self.wal_read_page(page_no)? {
                Some(b) => b,
                None => {
                    let mut b = vec![0u8; self.page_size];
                    let offset = self.offset_of(page_no);
                    self.with_file(|f| Ok(f.read_exact_at(&mut b, offset)?))?;
                    b
                }
            }
        };
        let actual = page_crc(&buf);
        let expected = stored_crc(&buf);
        if actual != expected {
            return Err(StoreError::CrcMismatch {
                page_no,
                expected,
                actual,
            });
        }
        Ok(buf)
    }

    pub fn read_page_scan(&self, page_no: u32) -> Result<Vec<u8>> {
        {
            let mut inner = self.inner.lock();
            self.ensure_present(&mut inner, 1)?;
            let db_size = u32::from_be_bytes(
                inner.cache.get(&1).expect("header resident").buf
                    [HDR_DB_SIZE_OFFSET..HDR_DB_SIZE_OFFSET + 4]
                    .try_into()
                    .unwrap(),
            );
            if page_no == 0 || page_no > db_size {
                return Err(StoreError::PageOutOfBounds { page_no, db_size });
            }
            if let Some(entry) = inner.cache.get(&page_no) {
                return Ok(entry.buf.clone());
            }
        }
        // Miss: load transiently outside the cache lock; do NOT insert.
        self.load_and_verify_page(page_no)
    }

    fn ensure_cached(&self, inner: &mut Inner, page_no: u32) -> Result<Vec<u8>> {
        self.ensure_present(inner, page_no)?;
        Ok(inner
            .cache
            .get(&page_no)
            .expect("page resident after ensure_present")
            .buf
            .clone())
    }

    fn ensure_present(&self, inner: &mut Inner, page_no: u32) -> Result<()> {
        if inner.cache.contains_key(&page_no) {
            inner.clock += 1;
            let clock = inner.clock;
            if let Some(entry) = inner.cache.get_mut(&page_no) {
                entry.used = clock;
            }
            return Ok(());
        }
        let buf = self.load_and_verify_page(page_no)?;
        inner.clock += 1;
        let used = inner.clock;
        inner.cache.insert(page_no, CacheEntry { buf, used });
        self.evict_if_over_budget_protecting(inner, Some(page_no));
        Ok(())
    }

    pub fn count_leaf_cells(
        &self,
        first_leaf: u32,
        num_cells_off: usize,
        sibling_off: usize,
    ) -> Result<u64> {
        let mut inner = self.inner.lock();
        self.ensure_present(&mut inner, 1)?;
        let db_size = {
            let header = &inner.cache.get(&1).expect("header resident").buf;
            u32::from_be_bytes(
                header[HDR_DB_SIZE_OFFSET..HDR_DB_SIZE_OFFSET + 4]
                    .try_into()
                    .unwrap(),
            )
        };

        #[inline]
        fn header_fields(buf: &[u8], num_cells_off: usize, sibling_off: usize) -> (u64, u32) {
            let num_cells =
                u16::from_be_bytes(buf[num_cells_off..num_cells_off + 2].try_into().unwrap())
                    as u64;
            let sibling = u32::from_be_bytes(buf[sibling_off..sibling_off + 4].try_into().unwrap());
            (num_cells, sibling)
        }

        let mut total: u64 = 0;
        let mut page_no = first_leaf;
        while page_no != 0 {
            if page_no > db_size {
                return Err(StoreError::PageOutOfBounds { page_no, db_size });
            }
            let (num_cells, sibling) = if let Some(entry) = inner.cache.get(&page_no) {
                header_fields(&entry.buf, num_cells_off, sibling_off)
            } else {
                // Not resident: load + CRC-verify transiently, do NOT cache.
                let buf = self.load_and_verify_page(page_no)?;
                header_fields(&buf, num_cells_off, sibling_off)
            };
            total += num_cells;
            page_no = sibling;
        }
        Ok(total)
    }

    pub fn write_page(&self, page_no: u32, data: &[u8]) -> Result<()> {
        if data.len() != self.page_size {
            return Err(StoreError::Integrity {
                detail: format!(
                    "write_page: data length {} != page_size {}",
                    data.len(),
                    self.page_size
                ),
            });
        }
        self.capture_before_image(page_no)?;
        let buf = data.to_vec();
        let mut inner = self.inner.lock();
        self.store_dirty(&mut inner, page_no, buf);
        Ok(())
    }

    fn store_dirty(&self, inner: &mut Inner, page_no: u32, mut buf: Vec<u8>) {
        stamp_crc(&mut buf);
        inner.clock += 1;
        let used = inner.clock;
        inner.cache.insert(page_no, CacheEntry { buf, used });
        inner.dirty.insert(page_no);
        self.evict_if_over_budget(inner);
    }

    fn wal_read_page(&self, page_no: u32) -> Result<Option<Vec<u8>>> {
        let tx = self.tx.lock();
        match tx.wal.as_ref() {
            Some(wal) => wal.read_page(page_no),
            None => Ok(None),
        }
    }

    pub fn extend_file(&self) -> Result<u32> {
        self.capture_before_image(1)?;
        let current = self.db_size()?;
        let new_page_no = current + 1;
        let buf = vec![0u8; self.page_size];
        {
            let mut inner = self.inner.lock();
            self.store_dirty(&mut inner, new_page_no, buf);
            let mut h = self.ensure_cached(&mut inner, 1)?;
            h[HDR_DB_SIZE_OFFSET..HDR_DB_SIZE_OFFSET + 4]
                .copy_from_slice(&new_page_no.to_be_bytes());
            self.store_dirty(&mut inner, 1, h);
        }
        Ok(new_page_no)
    }

    fn evict_if_over_budget(&self, inner: &mut Inner) {
        self.evict_if_over_budget_protecting(inner, None)
    }

    fn evict_if_over_budget_protecting(&self, inner: &mut Inner, protected: Option<u32>) {
        let Some(max) = inner.max_cached_pages else {
            return;
        };
        if inner.cache.len() <= max {
            return;
        }
        let mut candidates: Vec<(u64, u32)> = inner
            .cache
            .iter()
            .filter(|(pno, _)| {
                !inner.dirty.contains(*pno)
                    && !inner.pinned.contains(*pno)
                    && protected != Some(**pno)
            })
            .map(|(pno, e)| (e.used, *pno))
            .collect();
        candidates.sort_unstable_by_key(|(used, _)| *used);
        let mut over = inner.cache.len().saturating_sub(max);
        for (_, pno) in candidates {
            if over == 0 {
                break;
            }
            inner.cache.remove(&pno);
            over -= 1;
        }
    }

    pub fn flush(&self) -> Result<()> {
        if self.in_transaction() {
            return Ok(());
        }
        self.begin_write()?;
        self.commit()
    }

    pub fn unlock(&self) -> Result<()> {
        if !self.read_only {
            self.tx.lock().wal = None;
        }
        let mut file_guard = self.file.lock();
        if !self.read_only {
            if let Some(ref f) = *file_guard {
                Fs4FileExt::unlock(f)?;
            }
        }
        *file_guard = None;
        Ok(())
    }

    fn collect_dirty(&self) -> Vec<(u32, Vec<u8>)> {
        let inner = self.inner.lock();
        inner
            .dirty
            .iter()
            .filter_map(|pno| inner.cache.get(pno).map(|e| (*pno, e.buf.clone())))
            .collect()
    }

    pub fn commit(&self) -> Result<()> {
        let dirty = self.collect_dirty();
        let db_size = self.db_size()?;

        let mut tx = self.tx.lock();
        if !tx.open {
            return Err(StoreError::Integrity {
                detail: "commit: no transaction is open".to_string(),
            });
        }

        if tx.wal_mode {
            if !dirty.is_empty() {
                let wal = tx.wal.as_mut().ok_or_else(|| StoreError::Integrity {
                    detail: "commit: WAL mode without a writer".to_string(),
                })?;
                if let Err(e) = wal.commit_transaction(&dirty, db_size) {
                    wal.rollback();
                    return Err(e);
                }
                if wal.committed_frame_count() >= crate::consts::WAL_AUTOCHECKPOINT_FRAMES as u64 {
                    self.with_file(|f| wal.checkpoint(f))?;
                }
            }
            tx.open = false;
            drop(tx);
            self.inner.lock().dirty.clear();
            return Ok(());
        }

        if let Some(journal) = tx.journal.as_mut() {
            journal.flush_pending()?;
            journal.sync()?;
            journal.write_page_count()?;
            journal.sync()?;
        }
        for (pno, buf) in &dirty {
            let offset = self.offset_of(*pno);
            self.with_file(|f| Ok(f.write_all_at(buf, offset)?))?;
        }
        self.with_file(|f| durable_fsync(f))?;

        let journal_path = journal_path_for(&self.path);
        tx.journal = None;
        match std::fs::remove_file(&journal_path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        fsync_parent_directory(&journal_path)?;
        tx.open = false;
        drop(tx);
        self.inner.lock().dirty.clear();
        Ok(())
    }

    pub fn rollback(&self) -> Result<()> {
        let mut tx = self.tx.lock();
        if !tx.open {
            return Ok(());
        }
        let pre_size = tx.pre_txn_db_size;

        if tx.wal_mode {
            if let Some(wal) = tx.wal.as_mut() {
                wal.rollback();
            }
            tx.open = false;
            drop(tx);
            let mut inner = self.inner.lock();
            let dirty: Vec<u32> = inner.dirty.iter().copied().collect();
            for pno in dirty {
                inner.cache.remove(&pno);
            }
            inner.dirty.clear();
            return Ok(());
        }

        let before: Vec<(u32, Vec<u8>)> = tx
            .journal
            .as_ref()
            .map(|j| j.before_images().to_vec())
            .unwrap_or_default();
        let journal_path = journal_path_for(&self.path);
        tx.journal = None;
        tx.open = false;
        drop(tx);

        let mut inner = self.inner.lock();
        let dirty: Vec<u32> = inner.dirty.iter().copied().collect();
        for pno in dirty {
            inner.cache.remove(&pno);
        }
        inner.dirty.clear();
        for (pno, buf) in before {
            inner.clock += 1;
            let used = inner.clock;
            inner.cache.insert(pno, CacheEntry { buf, used });
        }
        drop(inner);
        let cur_len = self.with_file(|f| Ok(f.metadata()?.len()))?;
        let want_len = pre_size as u64 * self.page_size as u64;
        if cur_len > want_len {
            self.with_file(|f| Ok(f.set_len(want_len)?))?;
        }
        let _ = std::fs::remove_file(&journal_path);
        Ok(())
    }

    pub fn checkpoint(&self) -> Result<()> {
        let mut tx = self.tx.lock();
        if let Some(wal) = tx.wal.as_mut() {
            self.with_file(|f| wal.checkpoint(f))?;
        }
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn read_count(&self) -> u64 {
        self.read_counter.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn reset_read_count(&self) {
        self.read_counter
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn note_full_scan(&self) {
        self.full_scan_counter
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn full_scan_count(&self) -> u64 {
        self.full_scan_counter
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn reset_full_scan_count(&self) {
        self.full_scan_counter
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn note_cells_visited(&self, n: u64) {
        self.cells_visited_counter
            .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn cells_visited_count(&self) -> u64 {
        self.cells_visited_counter
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn reset_cells_visited_count(&self) {
        self.cells_visited_counter
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("brain.lilli");
        (dir, path)
    }

    fn page_of(byte: u8) -> Vec<u8> {
        vec![byte; PAGE_SIZE]
    }

    fn counting_main_len(calls: &std::cell::Cell<u32>) -> impl Fn() -> Result<u64> + '_ {
        move || {
            calls.set(calls.get() + 1);
            Ok(0)
        }
    }

    #[test]
    fn capture_ro_view_returns_empty_overlay_on_header_only_sidecar() {
        let (_d, path) = temp_db();
        let w = WalWriter::open(&path).unwrap();
        let wal_path = w.path().to_path_buf();
        drop(w);

        let calls = std::cell::Cell::new(0u32);
        let (overlay, _main_len, _gen, end) =
            Pager::capture_ro_view(&wal_path, PAGE_SIZE, &counting_main_len(&calls)).unwrap();
        assert!(
            overlay.is_empty(),
            "a header-only sidecar has nothing to overlay"
        );
        assert!(end <= crate::consts::WAL_HEADER_SIZE as u64);
        assert_eq!(
            calls.get(),
            1,
            "an empty sidecar must be accepted on the first attempt"
        );
    }

    #[test]
    fn capture_ro_view_adopts_full_overlay_when_sidecar_parse_is_complete() {
        let (_d, path) = temp_db();
        let mut w = WalWriter::open(&path).unwrap();
        w.commit_transaction(&[(4, page_of(0xAA)), (5, page_of(0xBB))], 5)
            .unwrap();
        let wal_path = w.path().to_path_buf();
        let sidecar_len = std::fs::metadata(&wal_path).unwrap().len();
        drop(w);

        let calls = std::cell::Cell::new(0u32);
        let (overlay, _main_len, _gen, end) =
            Pager::capture_ro_view(&wal_path, PAGE_SIZE, &counting_main_len(&calls)).unwrap();
        let mut expected = HashMap::new();
        expected.insert(4u32, page_of(0xAA));
        expected.insert(5u32, page_of(0xBB));
        assert_eq!(overlay, expected);
        assert_eq!(
            end, sidecar_len,
            "a complete parse over a static committed sidecar consumes it to the end"
        );
        assert_eq!(
            calls.get(),
            1,
            "a complete committed sidecar must be accepted on the first attempt"
        );
    }

    fn write_bad_salt_frame(wal_path: &Path, offset: u64, gen: CheckpointGeneration, len: usize) {
        let mut frame = vec![0xEEu8; len];
        frame[0..4].copy_from_slice(&5u32.to_be_bytes());
        frame[4..8].copy_from_slice(&0u32.to_be_bytes());
        frame[8..12].copy_from_slice(&gen.salt1.wrapping_add(1).to_be_bytes());
        frame[12..16].copy_from_slice(&gen.salt2.wrapping_add(1).to_be_bytes());
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(wal_path)
            .unwrap();
        f.write_all_at(&frame, offset).unwrap();
    }

    #[test]
    fn capture_ro_view_adopts_at_rest_short_parse_on_the_second_attempt() {
        let (_d, path) = temp_db();
        let mut w = WalWriter::open(&path).unwrap();
        w.commit_transaction(&[(4, page_of(0xAA))], 4).unwrap();
        let wal_path = w.path().to_path_buf();
        let committed_end = std::fs::metadata(&wal_path).unwrap().len();
        let gen = read_checkpoint_generation(&wal_path).unwrap();
        drop(w);

        write_bad_salt_frame(
            &wal_path,
            committed_end,
            gen,
            crate::consts::WAL_FRAME_SIZE + 16,
        );
        let sidecar_len = std::fs::metadata(&wal_path).unwrap().len();
        assert!(
            sidecar_len - committed_end > crate::consts::WAL_FRAME_SIZE as u64,
            "test setup must leave more than one frame of at-rest bytes beyond the committed tail"
        );

        let calls = std::cell::Cell::new(0u32);
        let (overlay, _main_len, _gen, end) =
            Pager::capture_ro_view(&wal_path, PAGE_SIZE, &counting_main_len(&calls)).unwrap();

        let mut expected = HashMap::new();
        expected.insert(4u32, page_of(0xAA));
        assert_eq!(
            overlay, expected,
            "the adopted overlay must be exactly the committed prefix, not the abandoned bytes"
        );
        assert_eq!(end, committed_end);
        assert_eq!(
            calls.get(),
            2,
            "an at-rest short parse must be adopted on the second attempt, not the first"
        );
    }

    #[test]
    fn capture_ro_view_exhausts_when_the_sidecar_keeps_growing_every_attempt() {
        let (_d, path) = temp_db();
        let mut w = WalWriter::open(&path).unwrap();
        w.commit_transaction(&[(4, page_of(0xAA))], 4).unwrap();
        let wal_path = w.path().to_path_buf();
        let committed_end = std::fs::metadata(&wal_path).unwrap().len();
        let gen = read_checkpoint_generation(&wal_path).unwrap();
        drop(w);

        let initial_len = crate::consts::WAL_FRAME_SIZE + 16;
        write_bad_salt_frame(&wal_path, committed_end, gen, initial_len);

        let calls = std::cell::Cell::new(0u32);
        let write_offset = std::cell::Cell::new(committed_end + initial_len as u64);
        let grow = || -> Result<u64> {
            calls.set(calls.get() + 1);
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&wal_path)
                .unwrap();
            let off = write_offset.get();
            f.write_all_at(&[0xEEu8; 8], off).unwrap();
            write_offset.set(off + 8);
            Ok(0)
        };

        let err = Pager::capture_ro_view(&wal_path, PAGE_SIZE, &grow).unwrap_err();
        match err {
            StoreError::Integrity { .. } => {}
            other => panic!("expected Integrity, got {other:?}"),
        }
        assert_eq!(
            calls.get(),
            8,
            "a sidecar that changes on every attempt must exhaust all bounded retries"
        );
    }

    #[test]
    fn ro_fence_prefix_is_the_python_pool_contract() {
        assert_eq!(RO_SNAPSHOT_FENCE_PREFIX, "read-only snapshot invalidated");
    }

    #[test]
    fn pager_open_writes_header_and_reopens() {
        let (_d, path) = temp_db();
        {
            let p = Pager::open(&path).unwrap();
            assert_eq!(p.db_size().unwrap(), 3);
            let hdr = p.read_page(1).unwrap();
            assert_eq!(&hdr[..DB_MAGIC.len()], &DB_MAGIC);
        }
        let p = Pager::open(&path).unwrap();
        assert_eq!(p.db_size().unwrap(), 3);
        let hdr = p.read_page(1).unwrap();
        let ps = u16::from_be_bytes(
            hdr[HDR_PAGE_SIZE_OFFSET..HDR_PAGE_SIZE_OFFSET + 2]
                .try_into()
                .unwrap(),
        );
        assert_eq!(ps as usize, PAGE_SIZE);
    }

    #[test]
    fn pager_write_read_roundtrip_through_cache_and_after_flush() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        let pno = p.extend_file().unwrap();
        let mut data = vec![0u8; PAGE_SIZE];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        p.write_page(pno, &data).unwrap();
        let got = p.read_page(pno).unwrap();
        let mut expected = data.clone();
        stamp_crc(&mut expected);
        assert_eq!(got, expected);

        p.flush().unwrap();
        drop(p);
        let p2 = Pager::open(&path).unwrap();
        let got2 = p2.read_page(pno).unwrap();
        assert_eq!(got2, expected);
    }

    #[test]
    fn pager_crc_detects_flipped_byte_on_disk() {
        let (_d, path) = temp_db();
        let pno;
        {
            let p = Pager::open(&path).unwrap();
            pno = p.extend_file().unwrap();
            let data = vec![7u8; PAGE_SIZE];
            p.write_page(pno, &data).unwrap();
            p.flush().unwrap();
        }
        let offset = (pno as u64 - 1) * PAGE_SIZE as u64;
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let mut one = [0u8; 1];
        f.read_exact_at(&mut one, offset + 10).unwrap();
        one[0] ^= 0xFF;
        f.write_all_at(&one, offset + 10).unwrap();
        f.sync_all().unwrap();
        drop(f);

        let p2 = Pager::open(&path).unwrap();
        let err = p2.read_page(pno).unwrap_err();
        match err {
            StoreError::CrcMismatch { page_no, .. } => assert_eq!(page_no, pno),
            other => panic!("expected CrcMismatch, got {other:?}"),
        }
    }

    #[test]
    fn pager_dirty_and_pinned_pages_survive_eviction() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        p.set_cache_pages(Some(2));

        let mut pages = vec![];
        for _ in 0..5 {
            let pno = p.extend_file().unwrap();
            p.write_page(pno, &vec![1u8; PAGE_SIZE]).unwrap();
            pages.push(pno);
        }
        let pinned = pages[0];
        p.pin_page(pinned);

        p.flush().unwrap();
        let dirty = pages[1];
        p.write_page(dirty, &vec![2u8; PAGE_SIZE]).unwrap();

        for &pno in &pages[2..] {
            let _ = p.read_page(pno).unwrap();
        }

        assert!(p.is_cached(pinned), "pinned page must survive eviction");
        assert!(p.is_cached(dirty), "dirty page must survive eviction");
    }

    #[test]
    fn pager_extend_file_returns_fresh_zero_buffer() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        let before = p.db_size().unwrap();
        let pno = p.extend_file().unwrap();
        assert_eq!(pno, before + 1);
        assert_eq!(p.db_size().unwrap(), before + 1);
        let buf = p.read_page(pno).unwrap();
        assert!(buf[..PAGE_CRC_OFFSET].iter().all(|&b| b == 0));
    }

    #[test]
    fn pager_bounded_cache_stays_bounded_under_write_loop() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        p.set_cache_pages(Some(4));
        for _ in 0..50 {
            let pno = p.extend_file().unwrap();
            p.write_page(pno, &vec![9u8; PAGE_SIZE]).unwrap();
            p.flush().unwrap();
            let _ = p.read_page(pno).unwrap();
        }
        assert!(
            p.cached_len() <= 4 + 2,
            "cache grew unbounded: {}",
            p.cached_len()
        );
    }

    #[test]
    fn pager_open_read_only_reads_committed_pages_without_a_lock() {
        let (_d, path) = temp_db();
        let writer = Pager::open(&path).unwrap();
        let pno = writer.extend_file().unwrap();
        let mut data = vec![0u8; PAGE_SIZE];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i % 97) as u8;
        }
        writer.write_page(pno, &data).unwrap();
        writer.flush().unwrap();

        let reader = Pager::open_read_only(&path).unwrap();
        assert!(reader.is_read_only());
        let mut expected = data.clone();
        stamp_crc(&mut expected);
        assert_eq!(reader.read_page(pno).unwrap(), expected);

        let blocked = Pager::open(&path);
        assert!(blocked.is_err(), "writer's exclusive lock must still hold");
    }

    #[test]
    fn pager_read_only_rejects_writes() {
        let (_d, path) = temp_db();
        {
            let _ = Pager::open(&path).unwrap();
        }
        let reader = Pager::open_read_only(&path).unwrap();
        assert!(reader.begin_write().is_err());
        reader.unlock().unwrap();
    }

    #[test]
    fn pager_open_read_only_missing_file_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("does-not-exist.lilli");
        assert!(Pager::open_read_only(&path).is_err());
    }

    #[test]
    fn ro_fence_fires_even_when_the_page_is_already_cache_resident() {
        let (_d, path) = temp_db();
        let writer = Pager::open(&path).unwrap();
        writer.enable_wal_mode().unwrap();

        let pno = writer.extend_file().unwrap();
        writer.begin_write().unwrap();
        writer.write_page(pno, &vec![1u8; PAGE_SIZE]).unwrap();
        writer.commit().unwrap();
        writer.checkpoint().unwrap();

        let reader = Pager::open_read_only(&path).unwrap();
        let first = reader.read_page(pno).unwrap();
        assert_eq!(first[0], 1u8);
        reader.revalidate_ro_snapshot_fence().unwrap();

        writer.begin_write().unwrap();
        writer.write_page(pno, &vec![2u8; PAGE_SIZE]).unwrap();
        writer.commit().unwrap();
        writer.checkpoint().unwrap();

        let result = reader.revalidate_ro_snapshot_fence();
        assert!(
            result.is_err(),
            "fence must fire after a concurrent checkpoint even though the \
             reader already has this page cached from its first read"
        );

        let cached_reread = reader.read_page(pno).unwrap();
        assert_eq!(
            cached_reread[0], 1u8,
            "the pager's own page cache is unconditionally trusted once \
             resident -- proving the fence gap lives in the CALLER needing \
             its own unconditional check, not in read_page itself"
        );
    }
}

use crate::pos_io::PosIo;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use crate::consts::PAGE_SIZE;
use crate::error::{Result, StoreError};
use crate::wal::wal_checksum;

pub const JOURNAL_MAGIC: [u8; 12] = *b"LILLI-JRNL\x00\x00";
pub const JOURNAL_MAGIC_V2: [u8; 12] = *b"LILLI-JRN2\x00\x00";
pub const JOURNAL_HEADER_SIZE: usize = 16;
const JOURNAL_TRAILER_SIZE: usize = 8;

fn journal_checksum<'a>(
    page_count: u32,
    records: impl IntoIterator<Item = (u32, &'a [u8])>,
) -> [u8; JOURNAL_TRAILER_SIZE] {
    let mut lead = [0u8; 8];
    lead[0..4].copy_from_slice(&page_count.to_be_bytes());
    let (mut s0, mut s1) = wal_checksum(&lead, 0, 0);
    for (page_no, data) in records {
        let mut pn = [0u8; 8];
        pn[0..4].copy_from_slice(&page_no.to_be_bytes());
        let (a, b) = wal_checksum(&pn, s0, s1);
        let (a, b) = wal_checksum(data, a, b);
        s0 = a;
        s1 = b;
    }
    let mut trailer = [0u8; JOURNAL_TRAILER_SIZE];
    trailer[0..4].copy_from_slice(&s0.to_be_bytes());
    trailer[4..8].copy_from_slice(&s1.to_be_bytes());
    trailer
}

pub fn journal_path_for(db_path: &Path) -> PathBuf {
    let mut name = db_path.file_name().unwrap_or_default().to_os_string();
    name.push(".journal");
    db_path.with_file_name(name)
}

pub struct Journal {
    path: PathBuf,
    file: File,
    journaled: std::collections::HashSet<u32>,
    pending: Vec<(u32, Vec<u8>)>,
}

impl Journal {
    pub fn create(db_path: &Path) -> Result<Journal> {
        let path = journal_path_for(db_path);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o600);
            let _ = std::fs::set_permissions(&path, perms);
        }

        let mut header = Vec::with_capacity(JOURNAL_HEADER_SIZE);
        header.extend_from_slice(&JOURNAL_MAGIC_V2);
        header.extend_from_slice(&0u32.to_be_bytes());
        file.write_all_at(&header, 0)?;
        crate::io::fsync_parent_directory(&path)?;

        Ok(Journal {
            path,
            file,
            journaled: std::collections::HashSet::new(),
            pending: Vec::new(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn record_before_image(&mut self, page_no: u32, data: &[u8]) {
        if self.journaled.contains(&page_no) {
            return;
        }
        self.journaled.insert(page_no);
        self.pending.push((page_no, data.to_vec()));
    }

    pub fn page_count(&self) -> u32 {
        self.pending.len() as u32
    }

    pub fn before_images(&self) -> &[(u32, Vec<u8>)] {
        &self.pending
    }

    pub fn flush_pending(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let record_size = 4 + PAGE_SIZE;
        let mut buf = vec![0u8; self.pending.len() * record_size + JOURNAL_TRAILER_SIZE];
        let mut off = 0;
        for (page_no, data) in &self.pending {
            buf[off..off + 4].copy_from_slice(&page_no.to_be_bytes());
            off += 4;
            buf[off..off + PAGE_SIZE].copy_from_slice(data);
            off += PAGE_SIZE;
        }
        let trailer = journal_checksum(
            self.page_count(),
            self.pending
                .iter()
                .map(|(pno, data)| (*pno, data.as_slice())),
        );
        buf[off..off + JOURNAL_TRAILER_SIZE].copy_from_slice(&trailer);
        self.file.write_all_at(&buf, JOURNAL_HEADER_SIZE as u64)?;
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        crate::io::durable_fsync(&self.file)
    }

    pub fn write_page_count(&self) -> Result<()> {
        let count = self.page_count();
        self.file
            .write_all_at(&count.to_be_bytes(), JOURNAL_MAGIC.len() as u64)?;
        Ok(())
    }
}

pub fn recover_journal_on_open(db_path: &Path, journal_path: &Path) -> Result<()> {
    if !journal_path.exists() {
        return Ok(());
    }
    let data = match std::fs::read(journal_path) {
        Ok(d) => d,
        Err(_) => return Ok(()),
    };
    if data.len() < JOURNAL_HEADER_SIZE {
        let _ = std::fs::remove_file(journal_path);
        return Ok(());
    }
    let magic = &data[..JOURNAL_MAGIC.len()];
    let checksummed = magic == JOURNAL_MAGIC_V2;
    if !checksummed && magic != JOURNAL_MAGIC {
        let _ = std::fs::remove_file(journal_path);
        return Ok(());
    }
    let page_count = u32::from_be_bytes(data[12..16].try_into().unwrap());
    if page_count == 0 {
        let _ = std::fs::remove_file(journal_path);
        return Ok(());
    }

    // Validate the ENTIRE journal before touching the main file: an armed but corrupt
    // journal must never partially apply a before-image to a wrong offset.
    let db_file = OpenOptions::new().read(true).write(true).open(db_path)?;
    let db_pages = (db_file.metadata()?.len() / PAGE_SIZE as u64) as u32;
    let record_size = 4 + PAGE_SIZE;
    let records_end = JOURNAL_HEADER_SIZE + page_count as usize * record_size;
    let required = records_end + if checksummed { JOURNAL_TRAILER_SIZE } else { 0 };
    if data.len() < required {
        return Err(StoreError::Integrity {
            detail: format!(
                "journal truncated: have {} bytes, need {required} for {page_count} pages",
                data.len()
            ),
        });
    }

    let mut records: Vec<(u32, &[u8])> = Vec::with_capacity(page_count as usize);
    let mut pos = JOURNAL_HEADER_SIZE;
    for _ in 0..page_count {
        let page_no = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let page_data = &data[pos..pos + PAGE_SIZE];
        pos += PAGE_SIZE;
        if page_no == 0 || page_no > db_pages {
            return Err(StoreError::Integrity {
                detail: format!("journal page {page_no} out of bounds (db_pages={db_pages})"),
            });
        }
        records.push((page_no, page_data));
    }

    if checksummed {
        let stored = &data[records_end..records_end + JOURNAL_TRAILER_SIZE];
        let computed = journal_checksum(page_count, records.iter().copied());
        if stored != computed {
            return Err(StoreError::Integrity {
                detail: "journal integrity trailer mismatch".to_string(),
            });
        }
    }

    for (page_no, page_data) in &records {
        let offset = (*page_no as u64 - 1) * PAGE_SIZE as u64;
        db_file.write_all_at(page_data, offset)?;
    }
    crate::io::durable_fsync(&db_file)?;

    match std::fs::remove_file(journal_path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    crate::io::fsync_parent_directory(journal_path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("brain.lilli");
        File::create(&path).unwrap();
        (dir, path)
    }

    #[test]
    fn journal_uncommitted_is_discarded_on_recovery() {
        let (_d, db) = temp_db();
        let mut j = Journal::create(&db).unwrap();
        j.record_before_image(2, &vec![0u8; PAGE_SIZE]);
        j.flush_pending().unwrap();
        let jp = j.path().to_path_buf();
        drop(j);
        recover_journal_on_open(&db, &jp).unwrap();
        assert!(!jp.exists());
    }

    #[test]
    fn journal_committed_replays_before_images() {
        let (_d, db) = temp_db();
        let dbf = OpenOptions::new().read(true).write(true).open(&db).unwrap();
        dbf.set_len((3 * PAGE_SIZE) as u64).unwrap();
        dbf.write_all_at(&vec![0xFF; PAGE_SIZE], PAGE_SIZE as u64)
            .unwrap();
        drop(dbf);

        let jp = {
            let mut j = Journal::create(&db).unwrap();
            j.record_before_image(2, &vec![0x42; PAGE_SIZE]);
            j.flush_pending().unwrap();
            j.sync().unwrap();
            j.write_page_count().unwrap();
            j.sync().unwrap();
            j.path().to_path_buf()
        };

        recover_journal_on_open(&db, &jp).unwrap();
        let dbf = File::open(&db).unwrap();
        let mut p2 = vec![0u8; PAGE_SIZE];
        dbf.read_exact_at(&mut p2, PAGE_SIZE as u64).unwrap();
        assert_eq!(p2, vec![0x42; PAGE_SIZE], "before-image restored");
        assert!(!jp.exists());
    }

    fn armed_journal(db: &Path, images: &[(u32, u8)]) -> PathBuf {
        let mut j = Journal::create(db).unwrap();
        for &(pno, byte) in images {
            j.record_before_image(pno, &vec![byte; PAGE_SIZE]);
        }
        j.flush_pending().unwrap();
        j.sync().unwrap();
        j.write_page_count().unwrap();
        j.sync().unwrap();
        j.path().to_path_buf()
    }

    fn sized_db(pages: usize) -> (tempfile::TempDir, PathBuf) {
        let (d, db) = temp_db();
        let f = OpenOptions::new().read(true).write(true).open(&db).unwrap();
        f.set_len((pages * PAGE_SIZE) as u64).unwrap();
        f.write_all_at(&vec![0xEE; PAGE_SIZE], PAGE_SIZE as u64)
            .unwrap();
        (d, db)
    }

    #[test]
    fn journal_out_of_bounds_page_is_rejected_without_touching_main_file() {
        let (_d, db) = sized_db(3);
        let jp = armed_journal(&db, &[(999, 0x42)]);
        let err = recover_journal_on_open(&db, &jp).unwrap_err();
        assert!(matches!(err, crate::error::StoreError::Integrity { .. }));
        let f = File::open(&db).unwrap();
        let mut p1 = vec![0u8; PAGE_SIZE];
        f.read_exact_at(&mut p1, PAGE_SIZE as u64).unwrap();
        assert_eq!(p1, vec![0xEE; PAGE_SIZE], "corrupt journal must not apply");
    }

    #[test]
    fn journal_zero_page_no_is_rejected() {
        let (_d, db) = sized_db(3);
        let jp = armed_journal(&db, &[(0, 0x42)]);
        let err = recover_journal_on_open(&db, &jp).unwrap_err();
        assert!(matches!(err, crate::error::StoreError::Integrity { .. }));
    }

    #[test]
    fn journal_checksum_mismatch_is_rejected_without_applying() {
        let (_d, db) = sized_db(3);
        let jp = armed_journal(&db, &[(2, 0x42)]);
        let mut bytes = std::fs::read(&jp).unwrap();
        let data_off = JOURNAL_HEADER_SIZE + 4;
        bytes[data_off] ^= 0xFF;
        std::fs::write(&jp, &bytes).unwrap();

        let err = recover_journal_on_open(&db, &jp).unwrap_err();
        assert!(matches!(err, crate::error::StoreError::Integrity { .. }));
        let f = File::open(&db).unwrap();
        let mut p1 = vec![0u8; PAGE_SIZE];
        f.read_exact_at(&mut p1, PAGE_SIZE as u64).unwrap();
        assert_eq!(p1, vec![0xEE; PAGE_SIZE], "tampered journal must not apply");
    }
}

use crate::pos_io::PosIo;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use crate::consts::{
    PAGE_SIZE, WAL_FORMAT_VERSION, WAL_FRAME_HEADER_SIZE, WAL_FRAME_SIZE, WAL_HEADER_SIZE,
    WAL_MAGIC_BE,
};
use crate::error::Result;
use crate::io::{durable_fsync, fsync_parent_directory};

pub fn wal_checksum(data: &[u8], mut s0: u32, mut s1: u32) -> (u32, u32) {
    for chunk in data.chunks_exact(8) {
        let w0 = u32::from_be_bytes(chunk[0..4].try_into().unwrap());
        let w1 = u32::from_be_bytes(chunk[4..8].try_into().unwrap());
        s0 = s0.wrapping_add(w0).wrapping_add(s1);
        s1 = s1.wrapping_add(w1).wrapping_add(s0);
    }
    (s0, s1)
}

/// The salt is a secondary guard behind frame truncation and the checksum chain, but a repeated
/// salt weakens stale-frame rejection, so it must not lean on the low bits of a single
/// sub-second read.
fn fresh_salt() -> u32 {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    let stack_entropy = {
        let local = 0u8;
        (&local as *const u8) as u64
    };

    let mut x = nanos
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(seq.wrapping_mul(0xD1B5_4A32_9E37_79B9))
        .wrapping_add(pid.rotate_left(17))
        .wrapping_add(stack_entropy);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as u32) ^ ((x >> 32) as u32)
}

/// The caller holds the single-writer lock; this type is not internally synchronized.
pub struct WalWriter {
    path: PathBuf,
    file: File,
    page_size: usize,
    salt1: u32,
    salt2: u32,
    checkpoint_seq: u32,
    running_s0: u32,
    running_s1: u32,
    next_frame_offset: u64,
    index: std::collections::HashMap<u32, u64>,
    committed_frame_count: u64,
    committed_s0: u32,
    committed_s1: u32,
    committed_next_frame_offset: u64,
}

impl WalWriter {
    pub fn open(db_path: impl AsRef<Path>) -> Result<WalWriter> {
        let db_path = db_path.as_ref().to_path_buf();
        let path = wal_path_for(&db_path);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        file.set_len(0)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o600);
            let _ = std::fs::set_permissions(&path, perms);
        }

        let mut w = WalWriter {
            path,
            file,
            page_size: PAGE_SIZE,
            salt1: fresh_salt(),
            salt2: fresh_salt().wrapping_add(0x5BD1_E995),
            checkpoint_seq: 0,
            running_s0: 0,
            running_s1: 0,
            next_frame_offset: WAL_HEADER_SIZE as u64,
            index: std::collections::HashMap::new(),
            committed_frame_count: 0,
            committed_s0: 0,
            committed_s1: 0,
            committed_next_frame_offset: WAL_HEADER_SIZE as u64,
        };
        w.write_header()?;
        fsync_parent_directory(&w.path)?;
        Ok(w)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn committed_frame_count(&self) -> u64 {
        self.committed_frame_count
    }

    fn write_header(&mut self) -> Result<()> {
        let mut body = Vec::with_capacity(24);
        body.extend_from_slice(&WAL_MAGIC_BE.to_be_bytes());
        body.extend_from_slice(&WAL_FORMAT_VERSION.to_be_bytes());
        body.extend_from_slice(&(self.page_size as u32).to_be_bytes());
        body.extend_from_slice(&self.checkpoint_seq.to_be_bytes());
        body.extend_from_slice(&self.salt1.to_be_bytes());
        body.extend_from_slice(&self.salt2.to_be_bytes());
        let (s0, s1) = wal_checksum(&body, 0, 0);
        let mut header = body;
        header.extend_from_slice(&s0.to_be_bytes());
        header.extend_from_slice(&s1.to_be_bytes());
        self.file.write_all_at(&header, 0)?;

        self.running_s0 = s0;
        self.running_s1 = s1;
        self.committed_s0 = s0;
        self.committed_s1 = s1;
        self.committed_next_frame_offset = WAL_HEADER_SIZE as u64;
        Ok(())
    }

    fn append_frame(&mut self, page_no: u32, page_data: &[u8], db_size_after: u32) -> Result<()> {
        debug_assert_eq!(page_data.len(), self.page_size);
        let mut raw_header = Vec::with_capacity(WAL_FRAME_HEADER_SIZE);
        raw_header.extend_from_slice(&page_no.to_be_bytes());
        raw_header.extend_from_slice(&db_size_after.to_be_bytes());
        raw_header.extend_from_slice(&self.salt1.to_be_bytes());
        raw_header.extend_from_slice(&self.salt2.to_be_bytes());

        let mut chk_input = Vec::with_capacity(8 + self.page_size);
        chk_input.extend_from_slice(&raw_header[..8]);
        chk_input.extend_from_slice(page_data);
        let (new_s0, new_s1) = wal_checksum(&chk_input, self.running_s0, self.running_s1);

        raw_header.extend_from_slice(&new_s0.to_be_bytes());
        raw_header.extend_from_slice(&new_s1.to_be_bytes());

        let mut frame = Vec::with_capacity(WAL_FRAME_SIZE);
        frame.extend_from_slice(&raw_header);
        frame.extend_from_slice(page_data);
        self.file.write_all_at(&frame, self.next_frame_offset)?;

        self.next_frame_offset += WAL_FRAME_SIZE as u64;
        self.running_s0 = new_s0;
        self.running_s1 = new_s1;
        Ok(())
    }

    pub fn commit_transaction(
        &mut self,
        dirty: &[(u32, Vec<u8>)],
        db_size_after: u32,
    ) -> Result<()> {
        if dirty.is_empty() {
            return Ok(());
        }
        let start_frame_idx = self.committed_frame_count;
        let last = dirty.len() - 1;
        for (i, (page_no, page_data)) in dirty.iter().enumerate() {
            let commit_size = if i == last { db_size_after } else { 0 };
            self.append_frame(*page_no, page_data, commit_size)?;
        }

        durable_fsync(&self.file)?;

        for (idx, (page_no, _)) in dirty.iter().enumerate() {
            self.index.insert(*page_no, start_frame_idx + idx as u64);
        }
        self.committed_frame_count += dirty.len() as u64;

        self.committed_s0 = self.running_s0;
        self.committed_s1 = self.running_s1;
        self.committed_next_frame_offset = self.next_frame_offset;
        Ok(())
    }

    pub fn rollback(&mut self) {
        self.running_s0 = self.committed_s0;
        self.running_s1 = self.committed_s1;
        self.next_frame_offset = self.committed_next_frame_offset;
    }

    pub fn read_page(&self, page_no: u32) -> Result<Option<Vec<u8>>> {
        let Some(frame_idx) = self.index.get(&page_no) else {
            return Ok(None);
        };
        let frame_offset = WAL_HEADER_SIZE as u64 + frame_idx * WAL_FRAME_SIZE as u64;
        let mut raw = vec![0u8; WAL_FRAME_SIZE];
        self.file.read_exact_at(&mut raw, frame_offset)?;
        Ok(Some(raw[WAL_FRAME_HEADER_SIZE..].to_vec()))
    }

    pub fn checkpoint(&mut self, db_file: &File) -> Result<()> {
        if self.index.is_empty() {
            return Ok(());
        }

        durable_fsync(&self.file)?;

        for (&page_no, &frame_idx) in self.index.iter() {
            let frame_offset = WAL_HEADER_SIZE as u64 + frame_idx * WAL_FRAME_SIZE as u64;
            let mut raw = vec![0u8; WAL_FRAME_SIZE];
            self.file.read_exact_at(&mut raw, frame_offset)?;
            let page_data = &raw[WAL_FRAME_HEADER_SIZE..];
            let db_offset = (page_no as u64 - 1) * self.page_size as u64;
            db_file.write_all_at(page_data, db_offset)?;
        }

        durable_fsync(db_file)?;

        self.checkpoint_seq += 1;
        self.salt2 = fresh_salt().wrapping_add(self.checkpoint_seq);
        self.file.set_len(WAL_HEADER_SIZE as u64)?;
        self.write_header()?;

        self.index.clear();
        self.committed_frame_count = 0;
        self.next_frame_offset = WAL_HEADER_SIZE as u64;
        Ok(())
    }
}

pub fn wal_path_for(db_path: &Path) -> PathBuf {
    let mut name = db_path.file_name().unwrap_or_default().to_os_string();
    name.push("-wal");
    db_path.with_file_name(name)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointGeneration {
    pub seq: u32,
    pub salt1: u32,
    pub salt2: u32,
}

pub fn read_checkpoint_generation(wal_path: &Path) -> Option<CheckpointGeneration> {
    let wal_file = File::open(wal_path).ok()?;
    let mut raw_header = vec![0u8; WAL_HEADER_SIZE];
    wal_file.read_exact_at(&mut raw_header, 0).ok()?;
    let magic = u32::from_be_bytes(raw_header[0..4].try_into().unwrap());
    if magic != WAL_MAGIC_BE {
        return None;
    }
    let seq = u32::from_be_bytes(raw_header[12..16].try_into().unwrap());
    let salt1 = u32::from_be_bytes(raw_header[16..20].try_into().unwrap());
    let salt2 = u32::from_be_bytes(raw_header[20..24].try_into().unwrap());
    Some(CheckpointGeneration { seq, salt1, salt2 })
}

pub fn read_committed_wal_frames(
    wal_path: &Path,
    page_size: usize,
) -> std::collections::HashMap<u32, Vec<u8>> {
    read_committed_wal_frames_to_end(wal_path, page_size).0
}

pub fn read_committed_wal_frames_to_end(
    wal_path: &Path,
    page_size: usize,
) -> (std::collections::HashMap<u32, Vec<u8>>, u64) {
    let mut newest: std::collections::HashMap<u32, Vec<u8>> = std::collections::HashMap::new();
    if !wal_path.exists() {
        return (newest, 0);
    }
    let wal_file = match File::open(wal_path) {
        Ok(f) => f,
        Err(_) => return (newest, 0),
    };

    let mut raw_header = vec![0u8; WAL_HEADER_SIZE];
    if wal_file.read_exact_at(&mut raw_header, 0).is_err() {
        return (newest, 0);
    }
    let magic = u32::from_be_bytes(raw_header[0..4].try_into().unwrap());
    let hdr_pgsz = u32::from_be_bytes(raw_header[8..12].try_into().unwrap()) as usize;
    let hdr_salt1 = u32::from_be_bytes(raw_header[16..20].try_into().unwrap());
    let hdr_salt2 = u32::from_be_bytes(raw_header[20..24].try_into().unwrap());
    let hdr_s0 = u32::from_be_bytes(raw_header[24..28].try_into().unwrap());
    let hdr_s1 = u32::from_be_bytes(raw_header[28..32].try_into().unwrap());

    if magic != WAL_MAGIC_BE || hdr_pgsz != page_size {
        return (newest, 0);
    }
    let (c0, c1) = wal_checksum(&raw_header[..24], 0, 0);
    if (c0, c1) != (hdr_s0, hdr_s1) {
        return (newest, 0);
    }

    let mut running_s0 = hdr_s0;
    let mut running_s1 = hdr_s1;
    let mut pending: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut read_offset = WAL_HEADER_SIZE as u64;

    loop {
        let mut fh = vec![0u8; WAL_FRAME_HEADER_SIZE];
        if wal_file.read_exact_at(&mut fh, read_offset).is_err() {
            break;
        }
        let mut page_data = vec![0u8; page_size];
        if wal_file
            .read_exact_at(&mut page_data, read_offset + WAL_FRAME_HEADER_SIZE as u64)
            .is_err()
        {
            break;
        }
        let page_no = u32::from_be_bytes(fh[0..4].try_into().unwrap());
        let db_size_after = u32::from_be_bytes(fh[4..8].try_into().unwrap());
        let f_salt1 = u32::from_be_bytes(fh[8..12].try_into().unwrap());
        let f_salt2 = u32::from_be_bytes(fh[12..16].try_into().unwrap());
        let f_s0 = u32::from_be_bytes(fh[16..20].try_into().unwrap());
        let f_s1 = u32::from_be_bytes(fh[20..24].try_into().unwrap());

        if (f_salt1, f_salt2) != (hdr_salt1, hdr_salt2) {
            break;
        }
        let mut chk_input = Vec::with_capacity(8 + page_size);
        chk_input.extend_from_slice(&fh[..8]);
        chk_input.extend_from_slice(&page_data);
        let (new_s0, new_s1) = wal_checksum(&chk_input, running_s0, running_s1);
        if (new_s0, new_s1) != (f_s0, f_s1) {
            break;
        }
        running_s0 = new_s0;
        running_s1 = new_s1;
        pending.push((page_no, page_data));
        read_offset += WAL_FRAME_SIZE as u64;

        if db_size_after > 0 {
            for (pno, body) in pending.drain(..) {
                newest.insert(pno, body);
            }
        }
    }
    (newest, read_offset)
}

pub fn recover_wal_on_open(db_path: &Path, wal_path: &Path, page_size: usize) -> Result<()> {
    if !wal_path.exists() {
        return Ok(());
    }

    let wal_file = match File::open(wal_path) {
        Ok(f) => f,
        Err(_) => return Ok(()),
    };

    let mut committed: Vec<(u32, Vec<u8>)> = Vec::new();
    {
        let mut raw_header = vec![0u8; WAL_HEADER_SIZE];
        if wal_file.read_exact_at(&mut raw_header, 0).is_err() {
            let _ = std::fs::remove_file(wal_path);
            return Ok(());
        }
        let magic = u32::from_be_bytes(raw_header[0..4].try_into().unwrap());
        let hdr_pgsz = u32::from_be_bytes(raw_header[8..12].try_into().unwrap()) as usize;
        let hdr_salt1 = u32::from_be_bytes(raw_header[16..20].try_into().unwrap());
        let hdr_salt2 = u32::from_be_bytes(raw_header[20..24].try_into().unwrap());
        let hdr_s0 = u32::from_be_bytes(raw_header[24..28].try_into().unwrap());
        let hdr_s1 = u32::from_be_bytes(raw_header[28..32].try_into().unwrap());

        if magic != WAL_MAGIC_BE || hdr_pgsz != page_size {
            let _ = std::fs::remove_file(wal_path);
            return Ok(());
        }
        let (c0, c1) = wal_checksum(&raw_header[..24], 0, 0);
        if (c0, c1) != (hdr_s0, hdr_s1) {
            let _ = std::fs::remove_file(wal_path);
            return Ok(());
        }

        let mut running_s0 = hdr_s0;
        let mut running_s1 = hdr_s1;

        let mut pending: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut read_offset = WAL_HEADER_SIZE as u64;

        loop {
            let mut fh = vec![0u8; WAL_FRAME_HEADER_SIZE];
            if wal_file.read_exact_at(&mut fh, read_offset).is_err() {
                break;
            }
            let mut page_data = vec![0u8; page_size];
            if wal_file
                .read_exact_at(&mut page_data, read_offset + WAL_FRAME_HEADER_SIZE as u64)
                .is_err()
            {
                break;
            }

            let page_no = u32::from_be_bytes(fh[0..4].try_into().unwrap());
            let db_size_after = u32::from_be_bytes(fh[4..8].try_into().unwrap());
            let f_salt1 = u32::from_be_bytes(fh[8..12].try_into().unwrap());
            let f_salt2 = u32::from_be_bytes(fh[12..16].try_into().unwrap());
            let f_s0 = u32::from_be_bytes(fh[16..20].try_into().unwrap());
            let f_s1 = u32::from_be_bytes(fh[20..24].try_into().unwrap());

            if (f_salt1, f_salt2) != (hdr_salt1, hdr_salt2) {
                break;
            }

            let mut chk_input = Vec::with_capacity(8 + page_size);
            chk_input.extend_from_slice(&fh[..8]);
            chk_input.extend_from_slice(&page_data);
            let (new_s0, new_s1) = wal_checksum(&chk_input, running_s0, running_s1);
            if (new_s0, new_s1) != (f_s0, f_s1) {
                break;
            }

            running_s0 = new_s0;
            running_s1 = new_s1;
            pending.push((page_no, page_data));
            read_offset += WAL_FRAME_SIZE as u64;

            if db_size_after > 0 {
                committed.append(&mut pending);
                pending = Vec::new();
            }
        }
    }

    if !committed.is_empty() {
        let mut newest: std::collections::HashMap<u32, Vec<u8>> = std::collections::HashMap::new();
        for (page_no, page_data) in committed {
            newest.insert(page_no, page_data);
        }
        let db_file = OpenOptions::new().read(true).write(true).open(db_path)?;
        for (page_no, page_data) in &newest {
            let offset = (*page_no as u64 - 1) * page_size as u64;
            db_file.write_all_at(page_data, offset)?;
        }
        durable_fsync(&db_file)?;
    }

    match std::fs::remove_file(wal_path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    fsync_parent_directory(wal_path)?;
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

    fn page_of(byte: u8) -> Vec<u8> {
        vec![byte; PAGE_SIZE]
    }

    #[test]
    fn wal_checksum_matches_reference_on_fixed_input() {
        let data: [u8; 16] = [
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00,
            0x00, 0x04,
        ];
        let (s0, s1) = wal_checksum(&data, 0, 0);
        assert_eq!((s0, s1), (7, 14));
    }

    #[test]
    fn wal_append_two_frames_plus_commit_marker_one_header() {
        let (_d, db) = temp_db();
        let mut w = WalWriter::open(&db).unwrap();
        w.commit_transaction(&[(4, page_of(0xAA)), (5, page_of(0xBB))], 5)
            .unwrap();
        let f = File::open(w.path()).unwrap();
        let mut hdr = vec![0u8; WAL_HEADER_SIZE];
        f.read_exact_at(&mut hdr, 0).unwrap();
        assert_eq!(
            u32::from_be_bytes(hdr[0..4].try_into().unwrap()),
            WAL_MAGIC_BE
        );
        assert_eq!(
            u32::from_be_bytes(hdr[4..8].try_into().unwrap()),
            WAL_FORMAT_VERSION
        );
        assert_eq!(w.committed_frame_count(), 2);
        assert_eq!(w.read_page(4).unwrap(), Some(page_of(0xAA)));
        assert_eq!(w.read_page(5).unwrap(), Some(page_of(0xBB)));
        assert_eq!(w.read_page(9).unwrap(), None);
    }

    #[test]
    fn wal_recovery_replays_committed_run_and_is_idempotent() {
        let (_d, db) = temp_db();
        let dbf = OpenOptions::new().read(true).write(true).open(&db).unwrap();
        dbf.set_len((5 * PAGE_SIZE) as u64).unwrap();
        drop(dbf);

        let wal_path = {
            let mut w = WalWriter::open(&db).unwrap();
            w.commit_transaction(&[(4, page_of(0x11)), (5, page_of(0x22))], 5)
                .unwrap();
            w.path().to_path_buf()
        };

        recover_wal_on_open(&db, &wal_path, PAGE_SIZE).unwrap();
        let dbf = File::open(&db).unwrap();
        let mut p4 = vec![0u8; PAGE_SIZE];
        let mut p5 = vec![0u8; PAGE_SIZE];
        dbf.read_exact_at(&mut p4, 3 * PAGE_SIZE as u64).unwrap();
        dbf.read_exact_at(&mut p5, 4 * PAGE_SIZE as u64).unwrap();
        assert_eq!(p4, page_of(0x11));
        assert_eq!(p5, page_of(0x22));
        assert!(!wal_path.exists());

        recover_wal_on_open(&db, &wal_path, PAGE_SIZE).unwrap();
        let dbf = File::open(&db).unwrap();
        let mut p4b = vec![0u8; PAGE_SIZE];
        dbf.read_exact_at(&mut p4b, 3 * PAGE_SIZE as u64).unwrap();
        assert_eq!(p4b, page_of(0x11));
    }

    #[test]
    fn wal_torn_final_frame_is_not_replayed() {
        let (_d, db) = temp_db();
        let dbf = OpenOptions::new().read(true).write(true).open(&db).unwrap();
        dbf.set_len((6 * PAGE_SIZE) as u64).unwrap();
        drop(dbf);

        let wal_path = {
            let mut w = WalWriter::open(&db).unwrap();
            w.commit_transaction(&[(4, page_of(0x33))], 6).unwrap();
            w.append_frame(5, &page_of(0x44), 6).unwrap();
            let p = w.path().to_path_buf();
            let f = OpenOptions::new().read(true).write(true).open(&p).unwrap();
            let full = f.metadata().unwrap().len();
            f.set_len(full - 100).unwrap();
            p
        };

        recover_wal_on_open(&db, &wal_path, PAGE_SIZE).unwrap();
        let dbf = File::open(&db).unwrap();
        let mut p4 = vec![0u8; PAGE_SIZE];
        let mut p5 = vec![0u8; PAGE_SIZE];
        dbf.read_exact_at(&mut p4, 3 * PAGE_SIZE as u64).unwrap();
        dbf.read_exact_at(&mut p5, 4 * PAGE_SIZE as u64).unwrap();
        assert_eq!(p4, page_of(0x33));
        assert_ne!(p5, page_of(0x44));
    }

    #[test]
    fn wal_stale_frame_from_prior_cycle_is_rejected() {
        let (_d, db) = temp_db();
        let dbf = OpenOptions::new().read(true).write(true).open(&db).unwrap();
        dbf.set_len((6 * PAGE_SIZE) as u64).unwrap();
        drop(dbf);

        let wal_path = {
            let mut w = WalWriter::open(&db).unwrap();
            w.commit_transaction(&[(4, page_of(0x55))], 6).unwrap();
            let p = w.path().to_path_buf();
            let f = OpenOptions::new().read(true).write(true).open(&p).unwrap();
            let off = f.metadata().unwrap().len();
            let mut fh = vec![0u8; WAL_FRAME_HEADER_SIZE];
            fh[0..4].copy_from_slice(&5u32.to_be_bytes());
            fh[4..8].copy_from_slice(&6u32.to_be_bytes());
            fh[8..12].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
            fh[12..16].copy_from_slice(&0xFEED_FACEu32.to_be_bytes());
            f.write_all_at(&fh, off).unwrap();
            f.write_all_at(&page_of(0x66), off + WAL_FRAME_HEADER_SIZE as u64)
                .unwrap();
            p
        };

        recover_wal_on_open(&db, &wal_path, PAGE_SIZE).unwrap();
        let dbf = File::open(&db).unwrap();
        let mut p5 = vec![0u8; PAGE_SIZE];
        dbf.read_exact_at(&mut p5, 4 * PAGE_SIZE as u64).unwrap();
        assert_ne!(p5, page_of(0x66), "stale-salt frame must not be replayed");
    }

    #[test]
    fn wal_checkpoint_merges_in_place_and_keeps_fd_open() {
        let (_d, db) = temp_db();
        let dbf = OpenOptions::new().read(true).write(true).open(&db).unwrap();
        dbf.set_len((5 * PAGE_SIZE) as u64).unwrap();
        drop(dbf);

        let mut w = WalWriter::open(&db).unwrap();
        w.commit_transaction(&[(4, page_of(0x77))], 5).unwrap();

        let dbf = OpenOptions::new().read(true).write(true).open(&db).unwrap();
        w.checkpoint(&dbf).unwrap();

        let mut p4 = vec![0u8; PAGE_SIZE];
        dbf.read_exact_at(&mut p4, 3 * PAGE_SIZE as u64).unwrap();
        assert_eq!(p4, page_of(0x77));

        let sidecar_len = std::fs::metadata(w.path()).unwrap().len();
        assert_eq!(sidecar_len, WAL_HEADER_SIZE as u64);
        assert_eq!(w.committed_frame_count(), 0);
        assert_eq!(w.read_page(4).unwrap(), None);

        w.commit_transaction(&[(5, page_of(0x88))], 5).unwrap();
        assert_eq!(w.read_page(5).unwrap(), Some(page_of(0x88)));
    }

    #[test]
    fn overlay_parse_reports_end_at_the_committed_tail() {
        let (_d, db) = temp_db();
        let mut w = WalWriter::open(&db).unwrap();
        w.commit_transaction(&[(4, page_of(0xAA)), (5, page_of(0xBB))], 5)
            .unwrap();
        w.commit_transaction(&[(6, page_of(0xCC))], 6).unwrap();
        let wal = wal_path_for(&db);
        let len = std::fs::metadata(&wal).unwrap().len();
        let (overlay, end) = read_committed_wal_frames_to_end(&wal, PAGE_SIZE);
        assert_eq!(overlay.len(), 3);
        assert_eq!(end, len, "a clean parse must consume the whole sidecar");
    }

    #[test]
    fn overlay_parse_reports_a_short_end_on_a_truncated_tail_frame() {
        let (_d, db) = temp_db();
        let mut w = WalWriter::open(&db).unwrap();
        w.commit_transaction(&[(4, page_of(0xAA))], 4).unwrap();
        w.commit_transaction(&[(5, page_of(0xBB))], 5).unwrap();
        let wal = wal_path_for(&db);
        let full = std::fs::metadata(&wal).unwrap().len();
        let torn = full - (WAL_FRAME_SIZE as u64) / 2;
        let f = std::fs::OpenOptions::new().write(true).open(&wal).unwrap();
        f.set_len(torn).unwrap();
        let (overlay, end) = read_committed_wal_frames_to_end(&wal, PAGE_SIZE);
        assert_eq!(overlay.len(), 1, "only the first commit survives the tear");
        assert_eq!(end, WAL_HEADER_SIZE as u64 + WAL_FRAME_SIZE as u64);
        assert!(torn.saturating_sub(end) >= 1);
    }

    #[test]
    fn overlay_parse_reports_zero_end_on_a_torn_header() {
        let (_d, db) = temp_db();
        let mut w = WalWriter::open(&db).unwrap();
        w.commit_transaction(&[(4, page_of(0xAA))], 4).unwrap();
        let wal = wal_path_for(&db);
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&wal)
            .unwrap();
        let mut b = [0u8; 1];
        f.read_exact_at(&mut b, 24).unwrap();
        f.write_all_at(&[b[0] ^ 0xFF], 24).unwrap();
        let (overlay, end) = read_committed_wal_frames_to_end(&wal, PAGE_SIZE);
        assert!(overlay.is_empty());
        assert_eq!(end, 0);
        assert!(std::fs::metadata(&wal).unwrap().len() > WAL_HEADER_SIZE as u64);
    }
}

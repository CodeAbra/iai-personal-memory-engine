use std::fs::File;
use std::path::Path;

use crate::error::Result;

fn full_flush_disabled() -> bool {
    std::env::var("LILLI_FSYNC_MODE")
        .map(|v| v == "fast")
        .unwrap_or(false)
}

pub fn durable_fsync(file: &File) -> Result<()> {
    if full_flush_disabled() {
        file.sync_data()?;
        return Ok(());
    }
    full_fsync(file)
}

#[cfg(target_os = "macos")]
fn full_fsync(file: &File) -> Result<()> {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    // SAFETY: fd is a valid open file descriptor owned by `file` for the call.
    let ret = unsafe { libc::fcntl(fd, libc::F_FULLFSYNC) };
    if ret != 0 {
        file.sync_all()?;
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn full_fsync(file: &File) -> Result<()> {
    file.sync_all()?;
    Ok(())
}

pub fn fsync_directory(path: &Path) -> Result<()> {
    let dir = File::open(path)?;
    dir.sync_all()?;
    Ok(())
}

pub fn fsync_parent_directory(path: &Path) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fsync_directory(parent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn io_durable_fsync_full_mode_returns_ok() {
        std::env::remove_var("LILLI_FSYNC_MODE");
        let mut f = tempfile::tempfile().unwrap();
        f.write_all(b"hello world").unwrap();
        durable_fsync(&f).unwrap();
    }

    #[test]
    fn io_durable_fsync_fast_mode_returns_ok() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fast.bin");
        let mut f = File::create(&path).unwrap();
        f.write_all(b"fast path").unwrap();
        f.sync_data().unwrap();
        durable_fsync(&f).unwrap();
    }

    #[test]
    fn io_fsync_directory_returns_ok() {
        let dir = tempfile::tempdir().unwrap();
        fsync_directory(dir.path()).unwrap();
    }
}

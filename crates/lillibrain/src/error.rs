use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("checksum mismatch on page {page_no} (expected {expected:#010x}, got {actual:#010x})")]
    CrcMismatch {
        page_no: u32,
        expected: u32,
        actual: u32,
    },

    #[error("freelist corruption: {detail}")]
    FreelistCorruption {
        detail: String,
    },

    #[error("integrity violation: {detail}")]
    Integrity {
        detail: String,
    },

    #[error("page {page_no} out of bounds (db_size={db_size})")]
    PageOutOfBounds {
        page_no: u32,
        db_size: u32,
    },

    /// Transient and retryable (reopen or refresh the snapshot) — NOT corruption, and must
    /// never be classified as such, or the reader's fence-retry loop stops catching it.
    #[error("{detail}")]
    SnapshotFence {
        detail: String,
    },
}

pub type Result<T> = std::result::Result<T, StoreError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_crc_mismatch_carries_page_and_values() {
        let e = StoreError::CrcMismatch {
            page_no: 7,
            expected: 0xAABB_CCDD,
            actual: 0x0011_2233,
        };
        let s = format!("{e}");
        assert!(s.contains("page 7"));
        assert!(s.contains("aabbccdd"));
        assert!(s.contains("00112233"));
    }

    #[test]
    fn error_freelist_corruption_carries_detail() {
        let e = StoreError::FreelistCorruption {
            detail: "cycle at page 5".to_string(),
        };
        assert!(format!("{e}").contains("cycle at page 5"));
    }

    #[test]
    fn error_page_out_of_bounds_carries_context() {
        let e = StoreError::PageOutOfBounds {
            page_no: 99,
            db_size: 4,
        };
        let s = format!("{e}");
        assert!(s.contains("99"));
        assert!(s.contains("db_size=4"));
    }

    #[test]
    fn error_io_converts_from_std() {
        let io = std::io::Error::other("boom");
        let e: StoreError = io.into();
        assert!(matches!(e, StoreError::Io(_)));
    }
}

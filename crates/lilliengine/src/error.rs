use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorruptionKind {
    ChecksumMismatch,
    Freelist,
    Integrity,
    PageOutOfBounds,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum EngineError {
    #[error("{0}")]
    ParseError(String),

    #[error("{0}")]
    UnsupportedStatement(String),

    #[error("{0}")]
    ProgrammingError(String),

    #[error("{0}")]
    Integrity(String),

    #[error("storage corruption: {detail}")]
    Corruption {
        kind: CorruptionKind,
        detail: String,
    },

    #[error("storage io error: {0}")]
    StorageIo(String),

    /// The boundary raises a dedicated OperationalError subclass so the reader's
    /// fence-retry loop catches it structurally; it must never be classified as corruption.
    #[error("{0}")]
    SnapshotFence(String),
}

impl EngineError {
    pub fn parse(msg: impl Into<String>) -> Self {
        EngineError::ParseError(msg.into())
    }

    pub fn unsupported(msg: impl Into<String>) -> Self {
        EngineError::UnsupportedStatement(msg.into())
    }
}

pub type Result<T> = std::result::Result<T, EngineError>;

impl From<lillibrain::StoreError> for EngineError {
    fn from(e: lillibrain::StoreError) -> Self {
        use lillibrain::StoreError as S;
        let detail = e.to_string();
        match e {
            S::Io(_) => EngineError::StorageIo(detail),
            S::SnapshotFence { .. } => EngineError::SnapshotFence(detail),
            S::CrcMismatch { .. } => EngineError::Corruption {
                kind: CorruptionKind::ChecksumMismatch,
                detail,
            },
            S::FreelistCorruption { .. } => EngineError::Corruption {
                kind: CorruptionKind::Freelist,
                detail,
            },
            S::Integrity { .. } => EngineError::Corruption {
                kind: CorruptionKind::Integrity,
                detail,
            },
            S::PageOutOfBounds { .. } => EngineError::Corruption {
                kind: CorruptionKind::PageOutOfBounds,
                detail,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_error_displays_carried_string() {
        let e = EngineError::parse("expected 'FROM', got 'AS' at position 5");
        assert_eq!(format!("{e}"), "expected 'FROM', got 'AS' at position 5");
    }

    #[test]
    fn unsupported_displays_carried_string() {
        let e = EngineError::unsupported("unsupported statement type: 'DROP'");
        assert_eq!(format!("{e}"), "unsupported statement type: 'DROP'");
    }

    #[test]
    fn programming_error_displays_carried_string() {
        let e = EngineError::ProgrammingError("Incorrect number of bindings supplied.".to_string());
        assert_eq!(format!("{e}"), "Incorrect number of bindings supplied.");
    }

    #[test]
    fn store_corruption_classes_are_preserved_across_the_boundary() {
        use lillibrain::StoreError;
        let cases = [
            (
                StoreError::CrcMismatch {
                    page_no: 7,
                    expected: 0xAABB_CCDD,
                    actual: 0x0011_2233,
                },
                CorruptionKind::ChecksumMismatch,
            ),
            (
                StoreError::FreelistCorruption {
                    detail: "cycle at page 5".to_string(),
                },
                CorruptionKind::Freelist,
            ),
            (
                StoreError::Integrity {
                    detail: "separator out of range".to_string(),
                },
                CorruptionKind::Integrity,
            ),
            (
                StoreError::PageOutOfBounds {
                    page_no: 99,
                    db_size: 4,
                },
                CorruptionKind::PageOutOfBounds,
            ),
        ];
        for (store_err, expected_kind) in cases {
            match EngineError::from(store_err) {
                EngineError::Corruption { kind, .. } => assert_eq!(kind, expected_kind),
                other => panic!("corruption must not flatten to {other:?}"),
            }
        }
    }

    #[test]
    fn store_io_is_recoverable_not_corruption() {
        use lillibrain::StoreError;
        let e = EngineError::from(StoreError::Io(std::io::Error::other("disk hiccup")));
        assert!(
            matches!(e, EngineError::StorageIo(_)),
            "transient io must not be classified as corruption"
        );
    }
}

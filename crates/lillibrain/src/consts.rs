pub const DB_MAGIC: [u8; 16] = *b"LILLI storage 1\x00";

pub const PAGE_SIZE: usize = 8192;

pub const HEADER_SIZE: usize = 100;

pub const PAGE_LEAF_TABLE: u8 = 0x0D;
pub const PAGE_INTERIOR_TABLE: u8 = 0x05;

pub const LEAF_HEADER_SIZE: usize = 8;
pub const INTERIOR_HEADER_SIZE: usize = 12;

pub const HDR_MAGIC_OFFSET: usize = 0;
pub const HDR_PAGE_SIZE_OFFSET: usize = 16;
pub const HDR_WRITE_VERSION_OFFSET: usize = 18;
pub const HDR_READ_VERSION_OFFSET: usize = 19;
pub const HDR_DB_SIZE_OFFSET: usize = 28;
pub const HDR_FIRST_FREELIST_OFFSET: usize = 32;
pub const HDR_FREELIST_COUNT_OFFSET: usize = 36;
pub const HDR_SCHEMA_COOKIE_OFFSET: usize = 40;

pub const WRITE_VERSION_JOURNAL: u8 = 1;
pub const WRITE_VERSION_WAL: u8 = 2;

pub const WAL_MAGIC_BE: u32 = 0x377F_0683;
pub const WAL_FORMAT_VERSION: u32 = 3_007_000;
pub const WAL_HEADER_SIZE: usize = 32;
pub const WAL_FRAME_HEADER_SIZE: usize = 24;
pub const WAL_FRAME_SIZE: usize = WAL_FRAME_HEADER_SIZE + PAGE_SIZE;
pub const WAL_AUTOCHECKPOINT_FRAMES: u32 = 1_000;

pub const OVERFLOW_THRESHOLD: usize = PAGE_SIZE - 35;
pub const OVERFLOW_NEXT_OFFSET: usize = 0;
pub const OVERFLOW_DATA_OFFSET: usize = 4;

pub const PAGE_CRC_SIZE: usize = 4;

pub const PAGE_CRC_COVERED: usize = PAGE_SIZE - PAGE_CRC_SIZE;

pub const PAGE_CRC_OFFSET: usize = PAGE_CRC_COVERED;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consts_magic_is_sixteen_bytes() {
        assert_eq!(DB_MAGIC.len(), 16);
        assert_eq!(&DB_MAGIC, b"LILLI storage 1\x00");
    }

    #[test]
    fn consts_page_geometry() {
        assert_eq!(PAGE_SIZE, 8192);
        assert_eq!(HEADER_SIZE, 100);
        assert_eq!(OVERFLOW_THRESHOLD, 8192 - 35);
    }

    #[test]
    fn consts_page_type_bytes() {
        assert_eq!(PAGE_LEAF_TABLE, 0x0D);
        assert_eq!(PAGE_INTERIOR_TABLE, 0x05);
        assert_eq!(LEAF_HEADER_SIZE, 8);
        assert_eq!(INTERIOR_HEADER_SIZE, 12);
    }

    #[test]
    fn consts_header_offsets_match_reference() {
        assert_eq!(HDR_MAGIC_OFFSET, 0);
        assert_eq!(HDR_PAGE_SIZE_OFFSET, 16);
        assert_eq!(HDR_WRITE_VERSION_OFFSET, 18);
        assert_eq!(HDR_READ_VERSION_OFFSET, 19);
        assert_eq!(HDR_DB_SIZE_OFFSET, 28);
        assert_eq!(HDR_FIRST_FREELIST_OFFSET, 32);
        assert_eq!(HDR_FREELIST_COUNT_OFFSET, 36);
        assert_eq!(HDR_SCHEMA_COOKIE_OFFSET, 40);
    }

    #[test]
    fn consts_crc_layout_is_trailing_four_bytes() {
        assert_eq!(PAGE_CRC_SIZE, 4);
        assert_eq!(PAGE_CRC_COVERED, PAGE_SIZE - 4);
        assert_eq!(PAGE_CRC_OFFSET, PAGE_SIZE - 4);
    }

    #[test]
    fn consts_wal_frame_geometry() {
        assert_eq!(WAL_FRAME_SIZE, WAL_FRAME_HEADER_SIZE + PAGE_SIZE);
    }

    #[test]
    fn consts_write_version_bytes() {
        assert_eq!(WRITE_VERSION_JOURNAL, 1);
        assert_eq!(WRITE_VERSION_WAL, 2);
    }
}

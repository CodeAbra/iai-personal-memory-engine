use crate::consts::{HDR_FIRST_FREELIST_OFFSET, HDR_FREELIST_COUNT_OFFSET, PAGE_CRC_COVERED};
use crate::error::{Result, StoreError};
use crate::pager::Pager;

const TRUNK_FIXED_SIZE: usize = 8;
const TRUNK_ENTRY_SIZE: usize = 4;

struct TrunkPage {
    next_trunk: u32,
    leaf_pages: Vec<u32>,
}

impl TrunkPage {
    fn decode(data: &[u8]) -> Result<TrunkPage> {
        let next_trunk = u32::from_be_bytes(data[0..4].try_into().unwrap());
        let leaf_count = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
        let cap = max_leaves(data.len());
        if leaf_count > cap {
            return Err(StoreError::FreelistCorruption {
                detail: format!("trunk leaf_count {leaf_count} exceeds capacity {cap}"),
            });
        }
        let mut leaf_pages = Vec::with_capacity(leaf_count);
        for i in 0..leaf_count {
            let off = TRUNK_FIXED_SIZE + i * TRUNK_ENTRY_SIZE;
            leaf_pages.push(u32::from_be_bytes(data[off..off + 4].try_into().unwrap()));
        }
        Ok(TrunkPage {
            next_trunk,
            leaf_pages,
        })
    }

    fn encode(&self, page_size: usize) -> Vec<u8> {
        let mut buf = vec![0u8; page_size];
        buf[0..4].copy_from_slice(&self.next_trunk.to_be_bytes());
        buf[4..8].copy_from_slice(&(self.leaf_pages.len() as u32).to_be_bytes());
        for (i, pno) in self.leaf_pages.iter().enumerate() {
            let off = TRUNK_FIXED_SIZE + i * TRUNK_ENTRY_SIZE;
            buf[off..off + 4].copy_from_slice(&pno.to_be_bytes());
        }
        buf
    }
}

fn max_leaves(page_size: usize) -> usize {
    (PAGE_CRC_COVERED.min(page_size) - TRUNK_FIXED_SIZE) / TRUNK_ENTRY_SIZE
}

pub fn alloc_page(pager: &Pager) -> Result<u32> {
    let first_trunk = pager.first_freelist_trunk()?;
    if first_trunk == 0 {
        return pager.extend_file();
    }

    let trunk_data = pager.read_page(first_trunk)?;
    let mut trunk = TrunkPage::decode(&trunk_data)?;

    if let Some(allocated) = trunk.leaf_pages.pop() {
        pager.write_page(first_trunk, &trunk.encode(pager.page_size()))?;
        let count = pager.freelist_count()?;
        pager.update_header_u32(HDR_FREELIST_COUNT_OFFSET, count.saturating_sub(1))?;
        Ok(allocated)
    } else {
        pager.update_header_u32(HDR_FIRST_FREELIST_OFFSET, trunk.next_trunk)?;
        let count = pager.freelist_count()?;
        pager.update_header_u32(HDR_FREELIST_COUNT_OFFSET, count.saturating_sub(1))?;
        Ok(first_trunk)
    }
}

pub fn free_page(pager: &Pager, page_no: u32) -> Result<()> {
    let first_trunk = pager.first_freelist_trunk()?;
    let page_size = pager.page_size();
    let cap = max_leaves(page_size);

    if first_trunk == 0 {
        let new_trunk = TrunkPage {
            next_trunk: 0,
            leaf_pages: Vec::new(),
        };
        pager.write_page(page_no, &new_trunk.encode(page_size))?;
        pager.update_header_u32(HDR_FIRST_FREELIST_OFFSET, page_no)?;
        let count = pager.freelist_count()?;
        pager.update_header_u32(HDR_FREELIST_COUNT_OFFSET, count + 1)?;
        return Ok(());
    }

    let trunk_data = pager.read_page(first_trunk)?;
    let mut trunk = TrunkPage::decode(&trunk_data)?;

    if page_no == first_trunk || trunk.leaf_pages.contains(&page_no) {
        return Err(StoreError::FreelistCorruption {
            detail: format!("double free: page {page_no} is already on the head trunk"),
        });
    }
    #[cfg(debug_assertions)]
    {
        if freelist_pages(pager)?.contains(&page_no) {
            return Err(StoreError::FreelistCorruption {
                detail: format!("double free: page {page_no} is already on the freelist chain"),
            });
        }
    }

    if trunk.leaf_pages.len() < cap {
        trunk.leaf_pages.push(page_no);
        pager.write_page(first_trunk, &trunk.encode(page_size))?;
        let count = pager.freelist_count()?;
        pager.update_header_u32(HDR_FREELIST_COUNT_OFFSET, count + 1)?;
    } else {
        let new_trunk = TrunkPage {
            next_trunk: first_trunk,
            leaf_pages: Vec::new(),
        };
        pager.write_page(page_no, &new_trunk.encode(page_size))?;
        pager.update_header_u32(HDR_FIRST_FREELIST_OFFSET, page_no)?;
        let count = pager.freelist_count()?;
        pager.update_header_u32(HDR_FREELIST_COUNT_OFFSET, count + 1)?;
    }
    Ok(())
}

pub fn freelist_pages(pager: &Pager) -> Result<std::collections::HashSet<u32>> {
    let mut result = std::collections::HashSet::new();
    let db_size = pager.db_size()?;
    let mut trunk_no = pager.first_freelist_trunk()?;
    let mut seen = std::collections::HashSet::new();

    while trunk_no != 0 {
        if !seen.insert(trunk_no) {
            return Err(StoreError::FreelistCorruption {
                detail: format!("chain cycle: page {trunk_no} repeated"),
            });
        }
        if trunk_no > db_size {
            return Err(StoreError::FreelistCorruption {
                detail: format!("trunk page {trunk_no} exceeds db_size={db_size}"),
            });
        }
        result.insert(trunk_no);

        let trunk_data = pager.read_page(trunk_no)?;
        let trunk = TrunkPage::decode(&trunk_data)?;
        for leaf in &trunk.leaf_pages {
            if !seen.insert(*leaf) {
                return Err(StoreError::FreelistCorruption {
                    detail: format!("chain cycle: leaf page {leaf} repeated"),
                });
            }
            result.insert(*leaf);
        }
        trunk_no = trunk.next_trunk;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_db() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("brain.lilli");
        (dir, path)
    }

    #[test]
    fn freelist_empty_alloc_extends_file() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        let before = p.db_size().unwrap();
        let pno = alloc_page(&p).unwrap();
        assert_eq!(pno, before + 1);
        assert_eq!(p.db_size().unwrap(), before + 1);
    }

    #[test]
    fn freelist_free_then_alloc_reuses_page_without_growth() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        let pno = alloc_page(&p).unwrap();
        let size_after_alloc = p.db_size().unwrap();
        free_page(&p, pno).unwrap();
        assert_eq!(p.freelist_count().unwrap(), 1);

        let reused = alloc_page(&p).unwrap();
        assert_eq!(reused, pno, "freelist must be preferred over extend");
        assert_eq!(p.db_size().unwrap(), size_after_alloc);
        assert_eq!(p.freelist_count().unwrap(), 0);
    }

    #[test]
    fn freelist_three_free_three_alloc_no_leak() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        let a = alloc_page(&p).unwrap();
        let b = alloc_page(&p).unwrap();
        let c = alloc_page(&p).unwrap();
        let stable = p.db_size().unwrap();

        free_page(&p, a).unwrap();
        free_page(&p, b).unwrap();
        free_page(&p, c).unwrap();
        assert_eq!(p.freelist_count().unwrap(), 3);

        let mut got = std::collections::HashSet::new();
        got.insert(alloc_page(&p).unwrap());
        got.insert(alloc_page(&p).unwrap());
        got.insert(alloc_page(&p).unwrap());

        let mut want = std::collections::HashSet::new();
        want.insert(a);
        want.insert(b);
        want.insert(c);
        assert_eq!(got, want);
        assert_eq!(p.db_size().unwrap(), stable);
        assert_eq!(p.freelist_count().unwrap(), 0);
    }

    #[test]
    fn freelist_double_free_is_rejected() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        let a = alloc_page(&p).unwrap();
        let b = alloc_page(&p).unwrap();
        free_page(&p, a).unwrap();
        free_page(&p, b).unwrap();
        let count_before = p.freelist_count().unwrap();
        let err = free_page(&p, a).unwrap_err();
        assert!(matches!(err, StoreError::FreelistCorruption { .. }));
        assert_eq!(
            p.freelist_count().unwrap(),
            count_before,
            "a rejected double free must not change the freelist count"
        );
    }

    #[test]
    fn freelist_trunk_chain_grows_past_one_trunk_without_leak() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        let cap = max_leaves(p.page_size());
        let n = cap + cap / 2;
        let mut allocated: Vec<u32> = (0..n).map(|_| alloc_page(&p).unwrap()).collect();
        let stable = p.db_size().unwrap();

        for &pno in &allocated {
            free_page(&p, pno).unwrap();
        }
        assert_eq!(p.freelist_count().unwrap() as usize, n);

        let mut reused = std::collections::HashSet::new();
        for _ in 0..n {
            assert!(
                reused.insert(alloc_page(&p).unwrap()),
                "a page was handed out twice"
            );
        }
        allocated.sort_unstable();
        let mut got: Vec<u32> = reused.into_iter().collect();
        got.sort_unstable();
        assert_eq!(
            got, allocated,
            "every freed page must come back exactly once"
        );
        assert_eq!(p.db_size().unwrap(), stable, "reuse must not grow the file");
        assert_eq!(p.freelist_count().unwrap(), 0);
    }

    #[test]
    fn freelist_cycle_is_detected() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        let trunk_no = alloc_page(&p).unwrap();
        let self_cycle = TrunkPage {
            next_trunk: trunk_no,
            leaf_pages: Vec::new(),
        };
        p.write_page(trunk_no, &self_cycle.encode(p.page_size()))
            .unwrap();
        p.update_header_u32(HDR_FIRST_FREELIST_OFFSET, trunk_no)
            .unwrap();

        let err = freelist_pages(&p).unwrap_err();
        assert!(matches!(err, StoreError::FreelistCorruption { .. }));
    }

    #[test]
    fn trunk_decode_rejects_out_of_range_leaf_count() {
        let (_d, path) = temp_db();
        let p = Pager::open(&path).unwrap();
        let trunk_no = alloc_page(&p).unwrap();
        let mut page = vec![0u8; p.page_size()];
        let bogus = (max_leaves(p.page_size()) + 1) as u32;
        page[4..8].copy_from_slice(&bogus.to_be_bytes());
        p.write_page(trunk_no, &page).unwrap();
        p.update_header_u32(HDR_FIRST_FREELIST_OFFSET, trunk_no)
            .unwrap();

        let err = freelist_pages(&p).unwrap_err();
        assert!(matches!(err, StoreError::FreelistCorruption { .. }));
    }
}

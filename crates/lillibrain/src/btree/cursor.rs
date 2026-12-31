use crate::btree::overflow::{free_overflow_chain, read_overflow_chain, write_overflow_chain};
use crate::btree::page::{
    empty_leaf, encode_inline_cell, encode_spilled_cell, get_sibling, on_page_cell_size, page_kind,
    raw_leaf_cell_bytes, read_interior_header, read_interior_node, read_leaf_cell_raw,
    read_leaf_header, read_leaf_keys, read_spilled_pointer, set_sibling, write_leaf_from_raw,
    LeafCellRaw, PageKind, LEAF_NUM_CELLS_OFFSET, LEAF_PTR_ARRAY_START, LEAF_SIBLING_OFFSET,
    USABLE_END,
};
use crate::consts::OVERFLOW_THRESHOLD;
use crate::error::{Result, StoreError};
use crate::pager::Pager;

pub fn leaf_max_cells() -> usize {
    std::env::var("LILLI_LEAF_MAX_CELLS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9999)
}

const SMALL_CAP_SENTINEL: usize = 9999;

pub fn small_cap_active() -> bool {
    leaf_max_cells() < SMALL_CAP_SENTINEL
}

pub type Cell = (i64, Vec<u8>);

pub struct Cursor<'p> {
    pager: &'p Pager,
    root_page_no: u32,
    path_stack: Vec<(u32, usize)>,
}

impl<'p> Cursor<'p> {
    pub fn new(pager: &'p Pager, root_page_no: u32) -> Cursor<'p> {
        Cursor {
            pager,
            root_page_no,
            path_stack: Vec::new(),
        }
    }

    fn move_to(&mut self, key: i64) -> Result<(u32, usize)> {
        self.path_stack.clear();
        let mut page_no = self.root_page_no;
        loop {
            let page = self.pager.read_page(page_no)?;
            match page_kind(&page)? {
                PageKind::Leaf => {
                    let keys = read_leaf_keys(&page, OVERFLOW_THRESHOLD)?;
                    let idx = bisect_left(&keys, key);
                    return Ok((page_no, idx));
                }
                PageKind::Interior => {
                    let node = read_interior_node(&page)?;
                    let child_idx = bisect_right(&node.keys, key);
                    self.path_stack.push((page_no, child_idx));
                    page_no = node.children[child_idx];
                }
            }
        }
    }

    fn leftmost_leaf(&self) -> Result<u32> {
        let mut page_no = self.root_page_no;
        loop {
            let page = self.pager.read_page(page_no)?;
            match page_kind(&page)? {
                PageKind::Leaf => return Ok(page_no),
                PageKind::Interior => {
                    let node = read_interior_node(&page)?;
                    page_no = node.children[0];
                }
            }
        }
    }

    pub fn max_key(&self) -> Result<Option<i64>> {
        let mut page_no = self.root_page_no;
        loop {
            let page = self.pager.read_page(page_no)?;
            match page_kind(&page)? {
                PageKind::Leaf => {
                    let hdr = read_leaf_header(&page);
                    if hdr.num_cells == 0 {
                        return Ok(None);
                    }
                    let raw = read_leaf_cell_raw(&page, hdr.num_cells - 1, OVERFLOW_THRESHOLD)?;
                    return Ok(Some(raw.key));
                }
                PageKind::Interior => {
                    page_no = read_interior_header(&page).rightmost_child;
                }
            }
        }
    }

    pub fn path_stack(&self) -> Vec<(u32, usize)> {
        self.path_stack.clone()
    }

    pub fn get(&mut self, key: i64) -> Result<Option<Vec<u8>>> {
        let (leaf_page_no, idx) = self.move_to(key)?;
        let page = self.pager.read_page(leaf_page_no)?;
        let hdr = read_leaf_header(&page);
        if idx >= hdr.num_cells {
            return Ok(None);
        }
        let raw = read_leaf_cell_raw(&page, idx, OVERFLOW_THRESHOLD)?;
        if raw.key != key {
            return Ok(None);
        }
        Ok(Some(self.payload_of(&page, &raw)?))
    }

    fn payload_of(&self, page: &[u8], raw: &LeafCellRaw) -> Result<Vec<u8>> {
        if raw.spilled {
            let first_ovf = read_spilled_pointer(page, raw.payload_start)?;
            read_overflow_chain(self.pager, first_ovf, raw.payload_len)
        } else {
            Ok(page[raw.payload_start..raw.payload_start + raw.payload_len].to_vec())
        }
    }

    pub fn insert(&mut self, key: i64, value: &[u8]) -> Result<bool> {
        let (leaf_page_no, insert_idx) = self.move_to(key)?;
        let page = self.pager.read_page(leaf_page_no)?;
        let keys = read_leaf_keys(&page, OVERFLOW_THRESHOLD)?;

        if insert_idx < keys.len() && keys[insert_idx] == key {
            let old = read_leaf_cell_raw(&page, insert_idx, OVERFLOW_THRESHOLD)?;
            if old.spilled {
                let first_ovf = read_spilled_pointer(&page, old.payload_start)?;
                free_overflow_chain(self.pager, first_ovf)?;
            }
            if self.leaf_has_room_for(&page, keys.len(), Some(insert_idx), key, value)? {
                let sibling = get_sibling(&page);
                let new_page = self.rebuild_leaf(
                    &page,
                    keys.len(),
                    Some(insert_idx),
                    insert_idx,
                    key,
                    value,
                    sibling,
                )?;
                self.pager.write_page(leaf_page_no, &new_page)?;
                return Ok(false);
            }
            let sibling = get_sibling(&page);
            let slimmed = self.rebuild_leaf_excluding(&page, keys.len(), insert_idx, sibling)?;
            self.pager.write_page(leaf_page_no, &slimmed)?;
            let path = self.path_stack.clone();
            crate::btree::split::leaf_split_and_insert(self.pager, path, leaf_page_no, key, value)?;
            return Ok(false);
        }

        let fits = self.leaf_has_room_for(&page, keys.len(), None, key, value)?
            && keys.len() < leaf_max_cells();
        if fits {
            let sibling = get_sibling(&page);
            let new_page =
                self.rebuild_leaf(&page, keys.len(), None, insert_idx, key, value, sibling)?;
            self.pager.write_page(leaf_page_no, &new_page)?;
            return Ok(true);
        }

        let path = self.path_stack.clone();
        crate::btree::split::leaf_split_and_insert(self.pager, path, leaf_page_no, key, value)?;
        Ok(true)
    }

    fn leaf_has_room_for(
        &self,
        page: &[u8],
        num_cells: usize,
        exclude_idx: Option<usize>,
        new_key: i64,
        new_value: &[u8],
    ) -> Result<bool> {
        let mut existing = 0usize;
        let mut kept = 0usize;
        for i in 0..num_cells {
            if Some(i) == exclude_idx {
                continue;
            }
            let raw = read_leaf_cell_raw(page, i, OVERFLOW_THRESHOLD)?;
            existing += on_page_cell_size(raw.key, raw.payload_len, OVERFLOW_THRESHOLD);
            kept += 1;
        }
        let new_cell = on_page_cell_size(new_key, new_value.len(), OVERFLOW_THRESHOLD);
        let n_total = kept + 1;
        let ptr_area = LEAF_PTR_ARRAY_START + n_total * 2;
        Ok(ptr_area + existing + new_cell <= USABLE_END)
    }

    fn build_cell(&self, key: i64, value: &[u8]) -> Result<Vec<u8>> {
        if value.len() > OVERFLOW_THRESHOLD {
            let first = write_overflow_chain(self.pager, value)?;
            Ok(encode_spilled_cell(key, value.len(), first))
        } else {
            Ok(encode_inline_cell(key, value))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild_leaf(
        &self,
        page: &[u8],
        num_cells: usize,
        replace_idx: Option<usize>,
        insert_idx: usize,
        key: i64,
        value: &[u8],
        sibling: u32,
    ) -> Result<Vec<u8>> {
        let new_cell = self.build_cell(key, value)?;
        let mut raw_cells: Vec<Vec<u8>> = Vec::with_capacity(num_cells + 1);
        match replace_idx {
            Some(r) => {
                for i in 0..num_cells {
                    if i == r {
                        raw_cells.push(new_cell.clone());
                    } else {
                        raw_cells.push(raw_leaf_cell_bytes(page, i, OVERFLOW_THRESHOLD)?);
                    }
                }
            }
            None => {
                for i in 0..num_cells {
                    raw_cells.push(raw_leaf_cell_bytes(page, i, OVERFLOW_THRESHOLD)?);
                }
                raw_cells.insert(insert_idx, new_cell);
            }
        }
        write_leaf_from_raw(&raw_cells, sibling)
    }

    fn rebuild_leaf_excluding(
        &self,
        page: &[u8],
        num_cells: usize,
        exclude_idx: usize,
        sibling: u32,
    ) -> Result<Vec<u8>> {
        let mut raw_cells: Vec<Vec<u8>> = Vec::with_capacity(num_cells);
        for i in 0..num_cells {
            if i == exclude_idx {
                continue;
            }
            raw_cells.push(raw_leaf_cell_bytes(page, i, OVERFLOW_THRESHOLD)?);
        }
        write_leaf_from_raw(&raw_cells, sibling)
    }

    pub fn delete(&mut self, key: i64) -> Result<bool> {
        let (leaf_page_no, _idx) = self.move_to(key)?;
        let removed = crate::btree::delete::remove_cell_from_leaf(self.pager, leaf_page_no, key)?;
        if !removed {
            return Ok(false);
        }

        let is_root_leaf = leaf_page_no == self.root_page_no;
        if !is_root_leaf {
            let page = self.pager.read_page(leaf_page_no)?;
            let num_cells = read_leaf_header(&page).num_cells;
            let mut underflow = crate::btree::delete::leaf_underflows(&page, num_cells)?;
            if !underflow && leaf_max_cells() < SMALL_CAP_SENTINEL {
                underflow = num_cells < crate::btree::delete::leaf_min_cells();
            }
            if underflow {
                let path = self.path_stack.clone();
                crate::btree::delete::rebalance_leaf(self.pager, path, leaf_page_no)?;
            }
        }
        crate::btree::delete::shrink_root_if_needed(self.pager, self.root_page_no)?;
        Ok(true)
    }

    pub fn full_scan(&self) -> Result<Vec<(i64, Vec<u8>)>> {
        self.pager.note_full_scan();
        let mut out = Vec::new();
        let mut page_no = self.leftmost_leaf()?;
        while page_no != 0 {
            let page = self.pager.read_page(page_no)?;
            let hdr = read_leaf_header(&page);
            for i in 0..hdr.num_cells {
                let raw = read_leaf_cell_raw(&page, i, OVERFLOW_THRESHOLD)?;
                let payload = self.payload_of(&page, &raw)?;
                out.push((raw.key, payload));
            }
            page_no = get_sibling(&page);
        }
        Ok(out)
    }

    pub fn get_many(&mut self, keys: &[i64]) -> Result<Vec<(i64, Vec<u8>)>> {
        let mut out: Vec<(i64, Vec<u8>)> = Vec::with_capacity(keys.len());
        if keys.is_empty() {
            return Ok(out);
        }
        let page_budget = 4usize.saturating_add(keys.len().saturating_mul(3));
        let mut pages_visited = 0usize;
        let (mut page_no, _) = self.move_to(keys[0])?;
        let mut ki = 0usize;
        while page_no != 0 && ki < keys.len() && pages_visited < page_budget {
            let page = self.pager.read_page_scan(page_no)?;
            pages_visited += 1;
            let hdr = read_leaf_header(&page);
            if hdr.num_cells == 0 {
                page_no = get_sibling(&page);
                continue;
            }
            let last_key = read_leaf_cell_raw(&page, hdr.num_cells - 1, OVERFLOW_THRESHOLD)?.key;
            let mut lo = 0usize;
            while ki < keys.len() {
                let target = keys[ki];
                if target > last_key {
                    break;
                }
                let mut left = lo;
                let mut right = hdr.num_cells;
                while left < right {
                    let mid = left + (right - left) / 2;
                    let mid_key = read_leaf_cell_raw(&page, mid, OVERFLOW_THRESHOLD)?.key;
                    if mid_key < target {
                        left = mid + 1;
                    } else {
                        right = mid;
                    }
                }
                lo = left;
                if left < hdr.num_cells {
                    let raw = read_leaf_cell_raw(&page, left, OVERFLOW_THRESHOLD)?;
                    if raw.key == target {
                        let payload = self.payload_of(&page, &raw)?;
                        out.push((raw.key, payload));
                    }
                    while ki < keys.len() && keys[ki] == target {
                        ki += 1;
                    }
                } else {
                    break;
                }
            }
            page_no = get_sibling(&page);
        }
        while ki < keys.len() {
            let key = keys[ki];
            if let Some(payload) = self.get(key)? {
                out.push((key, payload));
            }
            while ki < keys.len() && keys[ki] == key {
                ki += 1;
            }
        }
        Ok(out)
    }

    pub fn count_cells(&self) -> Result<u64> {
        let first_leaf = self.leftmost_leaf()?;
        if first_leaf == 0 {
            return Ok(0);
        }
        self.pager
            .count_leaf_cells(first_leaf, LEAF_NUM_CELLS_OFFSET, LEAF_SIBLING_OFFSET)
    }

    pub fn scan_cells_with<E, F>(&self, mut visitor: F) -> std::result::Result<(), E>
    where
        E: From<StoreError>,
        F: FnMut(i64, Vec<u8>) -> std::result::Result<(), E>,
    {
        let mut page_no = self.leftmost_leaf().map_err(E::from)?;
        while page_no != 0 {
            let page = self.pager.read_page_scan(page_no).map_err(E::from)?;
            let hdr = read_leaf_header(&page);
            for i in 0..hdr.num_cells {
                let raw = read_leaf_cell_raw(&page, i, OVERFLOW_THRESHOLD).map_err(E::from)?;
                let payload = self.payload_of(&page, &raw).map_err(E::from)?;
                self.pager.note_cells_visited(1);
                visitor(raw.key, payload)?;
            }
            page_no = get_sibling(&page);
        }
        Ok(())
    }

    pub fn range_scan(&mut self, lo: i64, hi: i64) -> Result<Vec<(i64, Vec<u8>)>> {
        let mut out = Vec::new();
        if lo > hi {
            return Ok(out);
        }
        let (mut page_no, _start_idx) = self.move_to(lo)?;
        while page_no != 0 {
            let page = self.pager.read_page(page_no)?;
            let hdr = read_leaf_header(&page);
            for i in 0..hdr.num_cells {
                let raw = read_leaf_cell_raw(&page, i, OVERFLOW_THRESHOLD)?;
                if raw.key < lo {
                    continue;
                }
                if raw.key > hi {
                    return Ok(out);
                }
                let payload = self.payload_of(&page, &raw)?;
                out.push((raw.key, payload));
            }
            page_no = get_sibling(&page);
        }
        Ok(out)
    }
}

pub fn init_root_leaf(pager: &Pager, root_page_no: u32) -> Result<()> {
    pager.write_page(root_page_no, &empty_leaf())
}

pub fn write_sibling(pager: &Pager, page_no: u32, sibling: u32) -> Result<()> {
    let mut page = pager.read_page(page_no)?;
    set_sibling(&mut page, sibling);
    pager.write_page(page_no, &page)
}

pub fn read_sibling(pager: &Pager, page_no: u32) -> Result<u32> {
    Ok(get_sibling(&pager.read_page(page_no)?))
}

pub fn bisect_left(keys: &[i64], key: i64) -> usize {
    keys.partition_point(|&k| k < key)
}

pub fn bisect_right(keys: &[i64], key: i64) -> usize {
    keys.partition_point(|&k| k <= key)
}

pub fn read_full_cell(pager: &Pager, page: &[u8], idx: usize) -> Result<(i64, Vec<u8>)> {
    let raw = read_leaf_cell_raw(page, idx, OVERFLOW_THRESHOLD)?;
    if raw.spilled {
        let first_ovf = read_spilled_pointer(page, raw.payload_start)?;
        let payload = read_overflow_chain(pager, first_ovf, raw.payload_len)?;
        Ok((raw.key, payload))
    } else {
        Ok((
            raw.key,
            page[raw.payload_start..raw.payload_start + raw.payload_len].to_vec(),
        ))
    }
}

pub fn build_cell_for(pager: &Pager, key: i64, value: &[u8]) -> Result<Vec<u8>> {
    if value.len() > OVERFLOW_THRESHOLD {
        let first = write_overflow_chain(pager, value)?;
        Ok(encode_spilled_cell(key, value.len(), first))
    } else {
        Ok(encode_inline_cell(key, value))
    }
}

pub fn ensure(cond: bool, detail: &str) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(StoreError::Integrity {
            detail: detail.to_string(),
        })
    }
}

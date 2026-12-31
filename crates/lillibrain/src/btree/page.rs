use crate::codec::{decode_varint, encode_varint};
use crate::consts::{
    INTERIOR_HEADER_SIZE, LEAF_HEADER_SIZE, PAGE_CRC_OFFSET, PAGE_INTERIOR_TABLE, PAGE_LEAF_TABLE,
    PAGE_SIZE,
};
use crate::error::{Result, StoreError};

pub const USABLE_END: usize = PAGE_CRC_OFFSET;

pub const LEAF_NUM_CELLS_OFFSET: usize = 3;
pub const LEAF_SIBLING_OFFSET: usize = LEAF_HEADER_SIZE;
pub const LEAF_PTR_ARRAY_START: usize = LEAF_HEADER_SIZE + 4;
pub const INTERIOR_PTR_ARRAY_START: usize = INTERIOR_HEADER_SIZE;

const INTERIOR_CHILD_SIZE: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageKind {
    Leaf,
    Interior,
}

pub fn page_kind(page: &[u8]) -> Result<PageKind> {
    match page[0] {
        PAGE_LEAF_TABLE => Ok(PageKind::Leaf),
        PAGE_INTERIOR_TABLE => Ok(PageKind::Interior),
        other => Err(StoreError::Integrity {
            detail: format!("unknown page-type byte {other:#04x}"),
        }),
    }
}

fn read_u16(page: &[u8], at: usize) -> u16 {
    u16::from_be_bytes(page[at..at + 2].try_into().unwrap())
}

fn checked_u16(page: &[u8], at: usize) -> Result<u16> {
    let bytes = page.get(at..at + 2).ok_or_else(|| StoreError::Integrity {
        detail: format!("page read of 2 bytes at {at} is out of bounds"),
    })?;
    Ok(u16::from_be_bytes(bytes.try_into().unwrap()))
}

fn read_u32(page: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(page[at..at + 4].try_into().unwrap())
}

fn checked_u32(page: &[u8], at: usize) -> Result<u32> {
    let bytes = page.get(at..at + 4).ok_or_else(|| StoreError::Integrity {
        detail: format!("page read of 4 bytes at {at} is out of bounds"),
    })?;
    Ok(u32::from_be_bytes(bytes.try_into().unwrap()))
}

pub fn read_spilled_pointer(page: &[u8], payload_start: usize) -> Result<u32> {
    checked_u32(page, payload_start)
}

#[derive(Debug, Clone, Copy)]
pub struct LeafHeader {
    pub num_cells: usize,
    pub cell_content_start: usize,
}

pub fn read_leaf_header(page: &[u8]) -> LeafHeader {
    LeafHeader {
        num_cells: read_u16(page, LEAF_NUM_CELLS_OFFSET) as usize,
        cell_content_start: read_u16(page, 5) as usize,
    }
}

fn write_leaf_header(page: &mut [u8], num_cells: usize, cell_content_start: usize) {
    page[0] = PAGE_LEAF_TABLE;
    page[1..3].copy_from_slice(&0u16.to_be_bytes());
    page[3..5].copy_from_slice(&(num_cells as u16).to_be_bytes());
    page[5..7].copy_from_slice(&(cell_content_start as u16).to_be_bytes());
    page[7] = 0;
}

pub fn get_sibling(page: &[u8]) -> u32 {
    read_u32(page, LEAF_SIBLING_OFFSET)
}

pub fn set_sibling(page: &mut [u8], sibling: u32) {
    page[LEAF_SIBLING_OFFSET..LEAF_SIBLING_OFFSET + 4].copy_from_slice(&sibling.to_be_bytes());
}

pub fn leaf_cell_ptr(page: &[u8], idx: usize) -> Result<usize> {
    let at = LEAF_PTR_ARRAY_START
        .checked_add(idx.checked_mul(2).ok_or_else(|| StoreError::Integrity {
            detail: format!("leaf cell index {idx} pointer offset overflow"),
        })?)
        .ok_or_else(|| StoreError::Integrity {
            detail: format!("leaf cell index {idx} pointer offset overflow"),
        })?;
    let ptr = checked_u16(page, at)? as usize;
    if ptr < LEAF_PTR_ARRAY_START || ptr >= USABLE_END {
        return Err(StoreError::Integrity {
            detail: format!("leaf cell {idx} pointer {ptr} outside usable area"),
        });
    }
    Ok(ptr)
}

#[derive(Debug, Clone, Copy)]
pub struct InteriorHeader {
    pub num_cells: usize,
    pub rightmost_child: u32,
}

pub fn read_interior_header(page: &[u8]) -> InteriorHeader {
    InteriorHeader {
        num_cells: read_u16(page, 3) as usize,
        rightmost_child: read_u32(page, 8),
    }
}

fn write_interior_header(
    page: &mut [u8],
    num_cells: usize,
    cell_content_start: usize,
    rightmost_child: u32,
) {
    page[0] = PAGE_INTERIOR_TABLE;
    page[1..3].copy_from_slice(&0u16.to_be_bytes());
    page[3..5].copy_from_slice(&(num_cells as u16).to_be_bytes());
    page[5..7].copy_from_slice(&(cell_content_start as u16).to_be_bytes());
    page[7] = 0;
    page[8..12].copy_from_slice(&rightmost_child.to_be_bytes());
}

#[derive(Debug, Clone)]
pub struct LeafCellRaw {
    pub key: i64,
    pub payload_len: usize,
    pub spilled: bool,
    pub payload_start: usize,
}

pub fn encode_inline_cell(key: i64, payload: &[u8]) -> Vec<u8> {
    let mut cell = encode_varint(key);
    cell.extend_from_slice(&encode_varint(payload.len() as i64));
    cell.extend_from_slice(payload);
    cell
}

pub fn encode_spilled_cell(key: i64, total_len: usize, first_ovf: u32) -> Vec<u8> {
    let mut cell = encode_varint(key);
    cell.extend_from_slice(&encode_varint(total_len as i64));
    cell.extend_from_slice(&first_ovf.to_be_bytes());
    cell
}

pub fn read_leaf_cell_raw(page: &[u8], idx: usize, threshold: usize) -> Result<LeafCellRaw> {
    let ptr = leaf_cell_ptr(page, idx)?;
    let (key, kn) = decode_varint(page, ptr)?;
    let (payload_len, vn) = decode_varint(page, ptr + kn)?;
    let payload_len = payload_len as usize;
    let spilled = payload_len > threshold;
    Ok(LeafCellRaw {
        key,
        payload_len,
        spilled,
        payload_start: ptr + kn + vn,
    })
}

pub fn raw_leaf_cell_bytes(page: &[u8], idx: usize, threshold: usize) -> Result<Vec<u8>> {
    let ptr = leaf_cell_ptr(page, idx)?;
    let raw = read_leaf_cell_raw(page, idx, threshold)?;
    let on_page = if raw.spilled { 4 } else { raw.payload_len };
    let end = raw.payload_start + on_page;
    let slice = page.get(ptr..end).ok_or_else(|| StoreError::Integrity {
        detail: format!("leaf cell {idx} spans [{ptr}, {end}) past the page"),
    })?;
    Ok(slice.to_vec())
}

pub fn write_leaf_from_raw(cells: &[Vec<u8>], sibling: u32) -> Result<Vec<u8>> {
    let mut page = vec![0u8; PAGE_SIZE];
    let ptr_area_end = LEAF_PTR_ARRAY_START + cells.len() * 2;
    let mut write_pos = USABLE_END;
    let mut ptrs: Vec<usize> = Vec::with_capacity(cells.len());
    for raw in cells {
        write_pos = write_pos
            .checked_sub(raw.len())
            .ok_or_else(|| StoreError::Integrity {
                detail: "leaf page overflow while packing cells".to_string(),
            })?;
        if write_pos < ptr_area_end {
            return Err(StoreError::Integrity {
                detail: "leaf page overflow while packing cells".to_string(),
            });
        }
        page[write_pos..write_pos + raw.len()].copy_from_slice(raw);
        ptrs.push(write_pos);
    }
    for (i, p) in ptrs.iter().enumerate() {
        page[LEAF_PTR_ARRAY_START + i * 2..LEAF_PTR_ARRAY_START + i * 2 + 2]
            .copy_from_slice(&(*p as u16).to_be_bytes());
    }
    let ccs = if cells.is_empty() {
        USABLE_END
    } else {
        write_pos
    };
    write_leaf_header(&mut page, cells.len(), ccs);
    set_sibling(&mut page, sibling);
    Ok(page)
}

pub fn read_leaf_keys(page: &[u8], threshold: usize) -> Result<Vec<i64>> {
    let hdr = read_leaf_header(page);
    let mut keys = Vec::with_capacity(hdr.num_cells);
    for i in 0..hdr.num_cells {
        keys.push(read_leaf_cell_raw(page, i, threshold)?.key);
    }
    Ok(keys)
}

pub fn on_page_cell_size(key: i64, declared_len: usize, threshold: usize) -> usize {
    let payload_bytes = if declared_len > threshold {
        4
    } else {
        declared_len
    };
    encode_varint(key).len() + encode_varint(declared_len as i64).len() + payload_bytes
}

#[derive(Debug, Clone)]
pub struct InteriorNode {
    pub keys: Vec<i64>,
    pub children: Vec<u32>,
}

pub fn read_interior_node(page: &[u8]) -> Result<InteriorNode> {
    let hdr = read_interior_header(page);
    let mut keys = Vec::with_capacity(hdr.num_cells);
    let mut children = Vec::with_capacity(hdr.num_cells + 1);
    for i in 0..hdr.num_cells {
        let at = INTERIOR_PTR_ARRAY_START
            .checked_add(i.checked_mul(2).ok_or_else(|| StoreError::Integrity {
                detail: format!("interior cell index {i} pointer offset overflow"),
            })?)
            .ok_or_else(|| StoreError::Integrity {
                detail: format!("interior cell index {i} pointer offset overflow"),
            })?;
        let ptr = checked_u16(page, at)? as usize;
        if ptr < INTERIOR_PTR_ARRAY_START || ptr + INTERIOR_CHILD_SIZE > USABLE_END {
            return Err(StoreError::Integrity {
                detail: format!("interior cell {i} pointer {ptr} outside usable area"),
            });
        }
        let left_child = checked_u32(page, ptr)?;
        let (key, _n) = decode_varint(page, ptr + INTERIOR_CHILD_SIZE)?;
        children.push(left_child);
        keys.push(key);
    }
    children.push(hdr.rightmost_child);
    Ok(InteriorNode { keys, children })
}

pub fn write_interior_node(keys: &[i64], children: &[u32]) -> Result<Vec<u8>> {
    if children.len() != keys.len() + 1 {
        return Err(StoreError::Integrity {
            detail: format!(
                "interior node: {} children for {} keys",
                children.len(),
                keys.len()
            ),
        });
    }
    let mut page = vec![0u8; PAGE_SIZE];
    let rightmost = *children.last().unwrap();
    let ptr_area_end = INTERIOR_PTR_ARRAY_START + keys.len() * 2;
    let mut write_pos = USABLE_END;
    let mut ptrs: Vec<usize> = Vec::with_capacity(keys.len());
    for (i, key) in keys.iter().enumerate() {
        let mut cell = children[i].to_be_bytes().to_vec();
        cell.extend_from_slice(&encode_varint(*key));
        write_pos = write_pos
            .checked_sub(cell.len())
            .ok_or_else(|| StoreError::Integrity {
                detail: "interior page overflow while packing cells".to_string(),
            })?;
        if write_pos < ptr_area_end {
            return Err(StoreError::Integrity {
                detail: "interior page overflow while packing cells".to_string(),
            });
        }
        page[write_pos..write_pos + cell.len()].copy_from_slice(&cell);
        ptrs.push(write_pos);
    }
    for (i, p) in ptrs.iter().enumerate() {
        page[INTERIOR_PTR_ARRAY_START + i * 2..INTERIOR_PTR_ARRAY_START + i * 2 + 2]
            .copy_from_slice(&(*p as u16).to_be_bytes());
    }
    let ccs = if keys.is_empty() {
        USABLE_END
    } else {
        write_pos
    };
    write_interior_header(&mut page, keys.len(), ccs, rightmost);
    Ok(page)
}

pub fn interior_used_bytes(keys: &[i64]) -> usize {
    let ptr_area = INTERIOR_HEADER_SIZE + keys.len() * 2;
    let cell_bytes: usize = keys.iter().map(|k| 4 + encode_varint(*k).len()).sum();
    ptr_area + cell_bytes
}

pub fn interior_fits(keys: &[i64]) -> bool {
    interior_used_bytes(keys) <= USABLE_END
}

pub fn empty_leaf() -> Vec<u8> {
    write_leaf_from_raw(&[], 0).unwrap()
}

use std::collections::HashSet;
use std::path::PathBuf;

use lillibrain::btree::delete::rebalance_leaf;
use lillibrain::btree::overflow::write_overflow_chain;
use lillibrain::btree::page::{
    encode_inline_cell, encode_spilled_cell, set_sibling, write_interior_node, write_leaf_from_raw,
};
use lillibrain::check::page_census;
use lillibrain::consts::OVERFLOW_THRESHOLD;
use lillibrain::freelist::{alloc_page, freelist_pages};
use lillibrain::pager::Pager;

fn temp_path() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("brain.lilli");
    (dir, path)
}

fn accounted_pages(pager: &Pager, root: u32, reserved: &[u32]) -> HashSet<u32> {
    let census = page_census(pager, root).unwrap();
    let mut all: HashSet<u32> = reserved.iter().copied().collect();
    for s in [&census.tree_nodes, &census.overflow_pages, &census.freelist] {
        all.extend(s.iter().copied());
    }
    all
}

#[test]
fn right_borrow_with_spilled_receiver_cell_does_not_leak_overflow_pages() {
    std::env::set_var("LILLI_LEAF_MAX_CELLS", "4");
    if std::env::var("LILLI_FSYNC_MODE").is_err() {
        std::env::set_var("LILLI_FSYNC_MODE", "fast");
    }

    let (_d, path) = temp_path();
    let pager = Pager::open(&path).unwrap();

    let big: Vec<u8> = vec![0xA7u8; OVERFLOW_THRESHOLD + 800];
    let recv_chain = write_overflow_chain(&pager, &big).unwrap();

    let root = alloc_page(&pager).unwrap();
    let l0 = alloc_page(&pager).unwrap();
    let l1 = alloc_page(&pager).unwrap();
    let l2 = alloc_page(&pager).unwrap();

    let l0_cells = vec![encode_inline_cell(0, b"a"), encode_inline_cell(1, b"b")];
    let mut l0_page = write_leaf_from_raw(&l0_cells, l1).unwrap();
    set_sibling(&mut l0_page, l1);
    pager.write_page(l0, &l0_page).unwrap();

    let l1_cells = vec![encode_spilled_cell(10, big.len(), recv_chain)];
    let mut l1_page = write_leaf_from_raw(&l1_cells, l2).unwrap();
    set_sibling(&mut l1_page, l2);
    pager.write_page(l1, &l1_page).unwrap();

    let l2_cells = vec![
        encode_inline_cell(20, b"u"),
        encode_inline_cell(21, b"v"),
        encode_inline_cell(22, b"w"),
    ];
    let mut l2_page = write_leaf_from_raw(&l2_cells, 0).unwrap();
    set_sibling(&mut l2_page, 0);
    pager.write_page(l2, &l2_page).unwrap();

    let root_page = write_interior_node(&[10, 20], &[l0, l1, l2]).unwrap();
    pager.write_page(root, &root_page).unwrap();

    let reserved = [1u32, 2, 3];
    let db_before = pager.db_size().unwrap();
    let accounted_before = accounted_pages(&pager, root, &reserved);
    assert_eq!(
        accounted_before.len(),
        db_before as usize,
        "hand-built tree is not conservative before the borrow"
    );
    let freelist_before = freelist_pages(&pager).unwrap();

    let path_stack = vec![(root, 1usize)];
    rebalance_leaf(&pager, path_stack, l1).unwrap();

    let db_after = pager.db_size().unwrap();
    let accounted_after = accounted_pages(&pager, root, &reserved);
    assert_eq!(
        accounted_after.len(),
        db_after as usize,
        "overflow-page leak: a borrow orphaned the receiver's old overflow chain \
         ({} pages accounted != db_size {})",
        accounted_after.len(),
        db_after
    );

    let freelist_after = freelist_pages(&pager).unwrap();
    assert!(
        freelist_after.len() >= freelist_before.len() || db_after > db_before,
        "the freed receiver chain did not return to the freelist"
    );
}

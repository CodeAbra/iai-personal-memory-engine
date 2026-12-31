use std::collections::BTreeMap;
use std::path::PathBuf;

use lillibrain::check::page_census;
use lillibrain::Store;

use proptest::prelude::*;

#[derive(Debug, Clone)]
enum Op {
    Insert(i64, Vec<u8>),
    Delete(i64),
    Replace(i64, Vec<u8>),
}

fn temp_db() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("brain.lilli");
    (dir, path)
}

fn force_dense_cap() {
    std::env::set_var("LILLI_LEAF_MAX_CELLS", "4");
    if std::env::var("LILLI_FSYNC_MODE").is_err() {
        std::env::set_var("LILLI_FSYNC_MODE", "fast");
    }
}

fn apply(store: &Store, root: u32, oracle: &mut BTreeMap<i64, Vec<u8>>, op: &Op) {
    store.begin_write().unwrap();
    {
        let t = store.tree(root);
        match op {
            Op::Insert(k, v) | Op::Replace(k, v) => {
                t.insert(*k, v).unwrap();
                oracle.insert(*k, v.clone());
            }
            Op::Delete(k) => {
                t.delete(*k).unwrap();
                oracle.remove(k);
            }
        }
    }
    store.commit().unwrap();
}

fn assert_invariants(
    store: &Store,
    root: u32,
    oracle: &BTreeMap<i64, Vec<u8>>,
) -> std::result::Result<(), String> {
    let scan = store.tree(root).full_scan().map_err(|e| e.to_string())?;
    let want: Vec<(i64, Vec<u8>)> = oracle.iter().map(|(k, v)| (*k, v.clone())).collect();
    if scan != want {
        return Err(format!(
            "oracle mismatch: tree has {} keys, oracle has {} keys",
            scan.len(),
            want.len()
        ));
    }
    for (k, v) in oracle.iter().take(16) {
        let got = store.tree(root).get(*k).map_err(|e| e.to_string())?;
        if got.as_deref() != Some(v.as_slice()) {
            return Err(format!("get({k}) parity mismatch"));
        }
    }
    let want_max = oracle.keys().last().copied();
    let got_max = store.tree(root).max_key().map_err(|e| e.to_string())?;
    if got_max != want_max {
        return Err(format!(
            "max_key mismatch: got {got_max:?}, want {want_max:?}"
        ));
    }

    let errs = store.check_integrity(root).map_err(|e| e.to_string())?;
    if !errs.is_empty() {
        return Err(format!("integrity errors: {errs:?}"));
    }

    let db_size = store.db_size().map_err(|e| e.to_string())?;
    let free_count = store.free_page_count().map_err(|e| e.to_string())?;
    let census = page_census(store.pager(), root).map_err(|e| e.to_string())?;

    let mut reserved: std::collections::HashSet<u32> = [1u32].into_iter().collect();
    for p in [2u32, 3u32] {
        if p != root {
            reserved.insert(p);
        }
    }

    let mut all: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut double = None;
    for set in [
        &reserved,
        &census.tree_nodes,
        &census.overflow_pages,
        &census.freelist,
    ] {
        for &p in set {
            if !all.insert(p) {
                double = Some(p);
            }
        }
    }
    if let Some(p) = double {
        return Err(format!(
            "page {p} appears in more than one role (double-free/use)"
        ));
    }
    if free_count as usize != census.freelist.len() {
        return Err(format!(
            "freelist count {} != actual freelist set {} (leak or double-free)",
            free_count,
            census.freelist.len()
        ));
    }
    if all.len() != db_size as usize {
        return Err(format!(
            "page conservation: accounted {} pages != db_size {} (leak or orphan)",
            all.len(),
            db_size
        ));
    }
    Ok(())
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

fn gen_value(rng: &mut XorShift64) -> Vec<u8> {
    let roll = rng.below(100);
    let len = if roll < 5 {
        8200 + (rng.below(2000) as usize)
    } else {
        (rng.below(48) as usize) + 1
    };
    let fill = (rng.next_u64() & 0xFF) as u8;
    vec![fill; len]
}

#[test]
fn btree_proptest_seeded_loop_survives_5000_ops() {
    force_dense_cap();
    let (_d, path) = temp_db();
    let store = Store::open(&path).unwrap();
    let root = store.create_tree().unwrap();
    let mut oracle: BTreeMap<i64, Vec<u8>> = BTreeMap::new();
    let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);

    const N_OPS: usize = 5200;
    const KEY_RANGE: u64 = 256;

    for i in 0..N_OPS {
        let key = rng.below(KEY_RANGE) as i64;
        let op = match rng.below(3) {
            0 => Op::Insert(key, gen_value(&mut rng)),
            1 => Op::Delete(key),
            _ => Op::Replace(key, gen_value(&mut rng)),
        };
        apply(&store, root, &mut oracle, &op);

        if i % 100 == 0 {
            if let Err(reason) = assert_invariants(&store, root, &oracle) {
                panic!("seeded loop diverged at op {i} ({op:?}): {reason}");
            }
        }
    }
    if let Err(reason) = assert_invariants(&store, root, &oracle) {
        panic!("seeded loop final assertion failed: {reason}");
    }
}

fn op_strategy() -> impl Strategy<Value = Op> {
    let key = 0i64..256;
    let value = prop_oneof![
        9 => proptest::collection::vec(any::<u8>(), 1..48),
        1 => proptest::collection::vec(any::<u8>(), 8200..9000),
    ];
    prop_oneof![
        (key.clone(), value.clone()).prop_map(|(k, v)| Op::Insert(k, v)),
        key.clone().prop_map(Op::Delete),
        (key, value).prop_map(|(k, v)| Op::Replace(k, v)),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 60,
        max_shrink_iters: 4096,
        .. ProptestConfig::default()
    })]

    #[test]
    fn btree_proptest_oracle_equivalence(ops in proptest::collection::vec(op_strategy(), 1..120)) {
        force_dense_cap();
        let (_d, path) = temp_db();
        let store = Store::open(&path).unwrap();
        let root = store.create_tree().unwrap();
        let mut oracle: BTreeMap<i64, Vec<u8>> = BTreeMap::new();

        for op in &ops {
            apply(&store, root, &mut oracle, op);
            assert_invariants(&store, root, &oracle)
                .map_err(|reason| TestCaseError::fail(format!("after {op:?}: {reason}")))?;
        }
    }
}

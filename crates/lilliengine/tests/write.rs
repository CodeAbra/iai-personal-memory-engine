use std::collections::BTreeMap;

use lillibrain::{Store, Value};
use lilliengine::ast::Stmt;
use lilliengine::catalog::Catalog;
use lilliengine::conn::Connection;
use lilliengine::exec::{
    execute_delete, execute_insert, execute_insert_many, execute_select, execute_update, ColIndex,
    ConflictIndex, IdIndex, TxnScope, WriteOutcome,
};
use lilliengine::meta::MetaTable;
use lilliengine::parser::parse;
use lilliengine::plan::plan_select;
use lilliengine::EngineError;
use tempfile::tempdir;

const DDL_RECORDS: &str = "CREATE TABLE IF NOT EXISTS records ( \
    vec_label INTEGER PRIMARY KEY AUTOINCREMENT , id TEXT NOT NULL UNIQUE , \
    n INTEGER , label TEXT )";

const DDL_EDGES: &str = "CREATE TABLE IF NOT EXISTS edges ( \
    src TEXT , dst TEXT , edge_type TEXT , weight REAL , updated_at TEXT , \
    PRIMARY KEY ( src , dst , edge_type ) )";

struct Fixture {
    _dir: tempfile::TempDir,
    store: Store,
    meta: MetaTable,
    catalog: Catalog,
    root_map: BTreeMap<String, u32>,
}

impl Fixture {
    fn new(ddls: &[&str]) -> Fixture {
        let dir = tempdir().unwrap();
        let path = dir.path().join("t.lilli");
        let store = Store::open(&path).unwrap();
        let meta = MetaTable::open(&store).unwrap();
        let mut catalog = Catalog::new();
        let mut root_map: BTreeMap<String, u32> = BTreeMap::new();
        for ddl in ddls {
            meta.create_table(&store, &mut catalog, &mut root_map, ddl)
                .unwrap();
        }
        Fixture {
            _dir: dir,
            store,
            meta,
            catalog,
            root_map,
        }
    }

    fn insert(&self, sql: &str, params: Vec<Value>) -> Option<i64> {
        self.insert_idx(sql, params, None)
    }

    fn insert_idx(&self, sql: &str, params: Vec<Value>, idx: Option<&mut IdIndex>) -> Option<i64> {
        let stmt = match parse(sql).unwrap() {
            Stmt::Insert(i) => i,
            _ => panic!("not an insert"),
        };
        execute_insert(
            &stmt,
            &self.store,
            &self.meta,
            &self.catalog,
            &self.root_map,
            params,
            None,
            TxnScope::Own,
            idx,
            None,
            None,
            None,
        )
        .unwrap()
        .lastrowid
    }

    fn insert_cidx(&self, sql: &str, params: Vec<Value>, cidx: &mut ConflictIndex) -> Option<i64> {
        let stmt = match parse(sql).unwrap() {
            Stmt::Insert(i) => i,
            _ => panic!("not an insert"),
        };
        execute_insert(
            &stmt,
            &self.store,
            &self.meta,
            &self.catalog,
            &self.root_map,
            params,
            None,
            TxnScope::Own,
            None,
            Some(cidx),
            None,
            None,
        )
        .unwrap()
        .lastrowid
    }

    fn try_insert_cidx(
        &self,
        sql: &str,
        params: Vec<Value>,
        cidx: &mut ConflictIndex,
    ) -> Result<WriteOutcome, EngineError> {
        let stmt = match parse(sql).unwrap() {
            Stmt::Insert(i) => i,
            _ => panic!("not an insert"),
        };
        execute_insert(
            &stmt,
            &self.store,
            &self.meta,
            &self.catalog,
            &self.root_map,
            params,
            None,
            TxnScope::Own,
            None,
            Some(cidx),
            None,
            None,
        )
    }

    fn update(&self, sql: &str, params: Vec<Value>, idx: Option<&mut IdIndex>) -> i64 {
        let stmt = match parse(sql).unwrap() {
            Stmt::Update(u) => u,
            _ => panic!("not an update"),
        };
        execute_update(
            &stmt,
            &self.store,
            &self.meta,
            &self.catalog,
            &self.root_map,
            params,
            None,
            TxnScope::Own,
            idx,
            None,
            None,
            None,
        )
        .unwrap()
        .rowcount
    }

    fn delete(&self, sql: &str, params: Vec<Value>) -> i64 {
        let stmt = match parse(sql).unwrap() {
            Stmt::Delete(d) => d,
            _ => panic!("not a delete"),
        };
        execute_delete(
            &stmt,
            &self.store,
            &self.meta,
            &self.catalog,
            &self.root_map,
            params,
            None,
            TxnScope::Own,
            None,
            None,
            None,
            None,
        )
        .unwrap()
        .rowcount
    }

    fn rows(&self, table: &str) -> Vec<Vec<(String, Value)>> {
        let stmt = parse(&format!("SELECT * FROM {table}")).unwrap();
        let select = match stmt {
            Stmt::Select(s) => s,
            _ => panic!("not a select"),
        };
        let plan = plan_select(&select, &self.catalog, vec![], None).unwrap();
        let rs = execute_select(
            &plan,
            &self.store,
            &self.catalog,
            &self.root_map,
            None,
            None,
            None,
        )
        .unwrap();
        rs.rows
    }

    fn build_id_index(&self, table: &str) -> IdIndex {
        let root = *self.root_map.get(table).unwrap();
        let col_names = self.catalog.column_names(table).unwrap();
        let mut idx = IdIndex::new();
        idx.ensure_built(&self.store.tree(root), &col_names)
            .unwrap();
        idx
    }

    fn build_col_index(&self, table: &str, cols: &[&str]) -> ColIndex {
        let root = *self.root_map.get(table).unwrap();
        let col_names = self.catalog.column_names(table).unwrap();
        let mut cidx = ColIndex::new(cols.iter().map(|c| c.to_string()).collect());
        cidx.ensure_built(&self.store.tree(root), &col_names)
            .unwrap();
        cidx
    }

    fn update_full(
        &self,
        sql: &str,
        params: Vec<Value>,
        id_index: Option<&mut IdIndex>,
        col_index: Option<&mut ColIndex>,
    ) -> i64 {
        let stmt = match parse(sql).unwrap() {
            Stmt::Update(u) => u,
            _ => panic!("not an update"),
        };
        execute_update(
            &stmt,
            &self.store,
            &self.meta,
            &self.catalog,
            &self.root_map,
            params,
            None,
            TxnScope::Own,
            id_index,
            None,
            col_index,
            None,
        )
        .unwrap()
        .rowcount
    }

    fn cell(row: &[(String, Value)], col: &str) -> Value {
        row.iter()
            .find(|(c, _)| c == col)
            .map(|(_, v)| v.clone())
            .unwrap_or(Value::Null)
    }
}

fn t(s: &str) -> Value {
    Value::Text(s.to_string())
}

#[test]
fn insert_injects_and_exposes_vec_label() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let id1 = f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("a"), Value::Int(10)],
    );
    let id2 = f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("b"), Value::Int(20)],
    );
    assert_eq!(id1, Some(1));
    assert_eq!(id2, Some(2));
    let rows = f.rows("records");
    assert_eq!(rows.len(), 2);
    assert_eq!(Fixture::cell(&rows[0], "vec_label"), Value::Int(1));
    assert_eq!(Fixture::cell(&rows[0], "id"), t("a"));
    assert_eq!(Fixture::cell(&rows[1], "vec_label"), Value::Int(2));
}

#[test]
fn insert_explicit_vec_label_is_not_reinjected() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let id = f.insert(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?)",
        vec![Value::Int(42), t("a"), Value::Int(1)],
    );
    assert_eq!(id, None);
    let rows = f.rows("records");
    assert_eq!(Fixture::cell(&rows[0], "vec_label"), Value::Int(42));
}

#[test]
fn insert_next_key_via_max_key_no_full_scan_per_row() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let mut cidx = ConflictIndex::default();
    f.store.reset_full_scan_count();
    for i in 0..2000 {
        f.insert_cidx(
            "INSERT INTO records (id, n) VALUES (?, ?)",
            vec![t(&format!("id-{i}")), Value::Int(i)],
            &mut cidx,
        );
    }
    assert_eq!(
        f.store.full_scan_count(),
        0,
        "insert path must not full_scan per row (the O(rows^2) regression)"
    );
    let rows = f.rows("records");
    assert_eq!(rows.len(), 2000);
    assert_eq!(
        Fixture::cell(rows.last().unwrap(), "vec_label"),
        Value::Int(2000)
    );
}

const DDL_TAGS_NULLABLE_UNIQUE: &str =
    "CREATE TABLE IF NOT EXISTS tags ( n INTEGER , tag TEXT UNIQUE )";

#[test]
fn plain_insert_duplicate_id_raises_integrity_error() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let mut cidx = ConflictIndex::default();
    f.insert_cidx(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("a"), Value::Int(1)],
        &mut cidx,
    );
    let err = f
        .try_insert_cidx(
            "INSERT INTO records (id, n) VALUES (?, ?)",
            vec![t("a"), Value::Int(2)],
            &mut cidx,
        )
        .unwrap_err();
    assert!(
        matches!(err, EngineError::Integrity(_)),
        "expected EngineError::Integrity, got {err:?}"
    );
    assert!(
        format!("{err}").contains("UNIQUE constraint failed: records.id"),
        "got: {err}"
    );
    assert_eq!(f.rows("records").len(), 1, "the duplicate must not land");
}

#[test]
fn plain_insert_duplicate_id_raises_without_a_caller_supplied_index() {
    let f = Fixture::new(&[DDL_RECORDS]);
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("a"), Value::Int(1)],
    );
    let stmt = match parse("INSERT INTO records (id, n) VALUES (?, ?)").unwrap() {
        Stmt::Insert(i) => i,
        _ => unreachable!(),
    };
    let err = execute_insert(
        &stmt,
        &f.store,
        &f.meta,
        &f.catalog,
        &f.root_map,
        vec![t("a"), Value::Int(2)],
        None,
        TxnScope::Own,
        None,
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err, EngineError::Integrity(_)), "got {err:?}");
    assert_eq!(f.rows("records").len(), 1);
}

#[test]
fn plain_insert_composite_pk_duplicate_raises_integrity_error() {
    let f = Fixture::new(&[DDL_EDGES]);
    let mut cidx = ConflictIndex::default();
    f.insert_cidx(
        "INSERT INTO edges (src, dst, edge_type, weight) VALUES (?, ?, ?, ?)",
        vec![t("a"), t("b"), t("rel"), Value::Float(1.0)],
        &mut cidx,
    );
    let err = f
        .try_insert_cidx(
            "INSERT INTO edges (src, dst, edge_type, weight) VALUES (?, ?, ?, ?)",
            vec![t("a"), t("b"), t("rel"), Value::Float(2.0)],
            &mut cidx,
        )
        .unwrap_err();
    assert!(matches!(err, EngineError::Integrity(_)), "got {err:?}");
    assert!(
        format!("{err}").contains("UNIQUE constraint failed: edges.src, edges.dst, edges.edge_type"),
        "got: {err}"
    );
    assert_eq!(f.rows("edges").len(), 1, "the duplicate composite key must not land");
}

#[test]
fn plain_insert_null_unique_member_never_conflicts() {
    let f = Fixture::new(&[DDL_TAGS_NULLABLE_UNIQUE]);
    let mut cidx = ConflictIndex::default();
    f.insert_cidx(
        "INSERT INTO tags (n, tag) VALUES (?, ?)",
        vec![Value::Int(1), Value::Null],
        &mut cidx,
    );
    f.insert_cidx(
        "INSERT INTO tags (n, tag) VALUES (?, ?)",
        vec![Value::Int(2), Value::Null],
        &mut cidx,
    );
    assert_eq!(
        f.rows("tags").len(),
        2,
        "a NULL UNIQUE member is distinct from every other NULL, so both insert"
    );
}

#[test]
fn executemany_intra_batch_duplicate_id_rolls_back_whole_batch() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let stmt = match parse("INSERT INTO records (id, n) VALUES (?, ?)").unwrap() {
        Stmt::Insert(i) => i,
        _ => unreachable!(),
    };
    let seq = vec![
        vec![t("a"), Value::Int(1)],
        vec![t("b"), Value::Int(2)],
        vec![t("a"), Value::Int(3)],
    ];
    let mut cidx = ConflictIndex::default();
    let err = execute_insert_many(
        &stmt,
        &f.store,
        &f.meta,
        &f.catalog,
        &f.root_map,
        seq,
        None,
        Some(&mut cidx),
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err, EngineError::Integrity(_)), "got {err:?}");
    assert!(format!("{err}").contains("UNIQUE constraint failed: records.id"));
    assert_eq!(
        f.rows("records").len(),
        0,
        "an intra-batch duplicate must roll back the whole batch"
    );
}

#[test]
fn plain_insert_naming_vec_label_rejects_duplicate_id() {
    let f = Fixture::new(&[DDL_RECORDS]);
    f.insert("INSERT INTO records (id) VALUES (?)", vec![t("alice")]);
    let mut cidx = ConflictIndex::default();
    let result = f.try_insert_cidx(
        "INSERT INTO records (vec_label, id) VALUES (?, ?)",
        vec![Value::Int(2), t("alice")],
        &mut cidx,
    );
    let rows_after = f.rows("records").len();
    eprintln!("FAILOPEN rows_after={rows_after}");
    let err = result.unwrap_err();
    assert!(matches!(err, EngineError::Integrity(_)), "got {err:?}");
    assert_eq!(rows_after, 1, "a vec_label-named duplicate id must not land");
}

#[test]
fn intra_batch_duplicate_id_naming_vec_label_rolls_back() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let stmt = match parse("INSERT INTO records (vec_label, id) VALUES (?, ?)").unwrap() {
        Stmt::Insert(i) => i,
        _ => unreachable!(),
    };
    let seq = vec![
        vec![Value::Int(1), t("alice")],
        vec![Value::Int(2), t("alice")],
    ];
    let mut cidx = ConflictIndex::default();
    let err = execute_insert_many(
        &stmt,
        &f.store,
        &f.meta,
        &f.catalog,
        &f.root_map,
        seq,
        None,
        Some(&mut cidx),
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err, EngineError::Integrity(_)), "got {err:?}");
    assert!(format!("{err}").contains("UNIQUE constraint failed: records.id"));
    assert_eq!(
        f.rows("records").len(),
        0,
        "an intra-batch duplicate naming vec_label must roll back the whole batch"
    );
}

#[test]
fn insert_or_ignore_skips_collision() {
    let f = Fixture::new(&[DDL_RECORDS]);
    f.insert(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?)",
        vec![Value::Int(7), t("a"), Value::Int(1)],
    );
    f.insert(
        "INSERT OR IGNORE INTO records (vec_label, id, n) VALUES (?, ?, ?)",
        vec![Value::Int(7), t("b"), Value::Int(2)],
    );
    let rows = f.rows("records");
    assert_eq!(rows.len(), 1);
    assert_eq!(Fixture::cell(&rows[0], "id"), t("a"));
    assert_eq!(Fixture::cell(&rows[0], "n"), Value::Int(1));
}

#[test]
fn insert_or_replace_overwrites_collision() {
    let f = Fixture::new(&[DDL_RECORDS]);
    f.insert(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?)",
        vec![Value::Int(7), t("a"), Value::Int(1)],
    );
    f.insert(
        "INSERT OR REPLACE INTO records (vec_label, id, n) VALUES (?, ?, ?)",
        vec![Value::Int(7), t("b"), Value::Int(2)],
    );
    let rows = f.rows("records");
    assert_eq!(rows.len(), 1);
    assert_eq!(Fixture::cell(&rows[0], "id"), t("b"));
    assert_eq!(Fixture::cell(&rows[0], "n"), Value::Int(2));
}

#[test]
fn insert_bind_count_mismatch_too_few() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let stmt = match parse("INSERT INTO records (id, n) VALUES (?, ?)").unwrap() {
        Stmt::Insert(i) => i,
        _ => unreachable!(),
    };
    let err = execute_insert(
        &stmt,
        &f.store,
        &f.meta,
        &f.catalog,
        &f.root_map,
        vec![t("a")],
        None,
        TxnScope::Own,
        None,
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("Incorrect number of bindings supplied"));
}

#[test]
fn insert_bind_count_mismatch_too_many() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let stmt = match parse("INSERT INTO records (id, n) VALUES (?, ?)").unwrap() {
        Stmt::Insert(i) => i,
        _ => unreachable!(),
    };
    let err = execute_insert(
        &stmt,
        &f.store,
        &f.meta,
        &f.catalog,
        &f.root_map,
        vec![t("a"), Value::Int(1), Value::Int(2)],
        None,
        TxnScope::Own,
        None,
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("Incorrect number of bindings supplied"));
}

const UPSERT: &str = "INSERT INTO edges (src, dst, edge_type, weight, updated_at) \
    VALUES (?, ?, ?, ?, ?) ON CONFLICT (src, dst, edge_type) \
    DO UPDATE SET weight = excluded.weight , updated_at = excluded.updated_at";

#[test]
fn upsert_inserts_then_updates_in_place() {
    let f = Fixture::new(&[DDL_EDGES]);
    f.insert(
        UPSERT,
        vec![t("a"), t("b"), t("rel"), Value::Float(1.0), t("t1")],
    );
    f.insert(
        UPSERT,
        vec![t("a"), t("b"), t("rel"), Value::Float(9.0), t("t2")],
    );
    let rows = f.rows("edges");
    assert_eq!(rows.len(), 1, "the composite key must not duplicate");
    assert_eq!(Fixture::cell(&rows[0], "weight"), Value::Float(9.0));
    assert_eq!(Fixture::cell(&rows[0], "updated_at"), t("t2"));
}

#[test]
fn upsert_distinct_keys_each_insert() {
    let f = Fixture::new(&[DDL_EDGES]);
    f.insert(
        UPSERT,
        vec![t("a"), t("b"), t("rel"), Value::Float(1.0), t("t1")],
    );
    f.insert(
        UPSERT,
        vec![t("a"), t("b"), t("other"), Value::Float(2.0), t("t1")],
    );
    f.insert(
        UPSERT,
        vec![t("x"), t("y"), t("rel"), Value::Float(3.0), t("t1")],
    );
    assert_eq!(f.rows("edges").len(), 3);
}

#[test]
fn upsert_do_nothing_keeps_existing() {
    const DDL_TAGS: &str = "CREATE TABLE tags ( a TEXT , b TEXT , PRIMARY KEY ( a , b ) )";
    const DO_NOTHING: &str = "INSERT INTO tags (a, b) VALUES (?, ?) ON CONFLICT (a, b) DO NOTHING";
    let f = Fixture::new(&[DDL_TAGS]);
    f.insert(DO_NOTHING, vec![t("x"), t("y")]);
    f.insert(DO_NOTHING, vec![t("x"), t("y")]);
    f.insert(DO_NOTHING, vec![t("x"), t("z")]);
    assert_eq!(f.rows("tags").len(), 2);
}

#[test]
fn upsert_null_conflict_key_never_conflicts() {
    const DDL_LINKS: &str =
        "CREATE TABLE links ( src TEXT , dst TEXT , edge_type TEXT , weight REAL )";
    const UPSERT_LINKS: &str = "INSERT INTO links (src, dst, edge_type, weight) \
        VALUES (?, ?, ?, ?) ON CONFLICT (src, dst, edge_type) \
        DO UPDATE SET weight = excluded.weight";
    let f = Fixture::new(&[DDL_LINKS]);
    f.insert(
        UPSERT_LINKS,
        vec![t("a"), t("b"), Value::Null, Value::Float(1.0)],
    );
    f.insert(
        UPSERT_LINKS,
        vec![t("a"), t("b"), Value::Null, Value::Float(2.0)],
    );
    assert_eq!(
        f.rows("links").len(),
        2,
        "a NULL conflict key always inserts"
    );
}

#[test]
fn or_ignore_uses_catalog_pk_as_conflict_key() {
    let f = Fixture::new(&[DDL_EDGES]);
    f.insert(
        "INSERT INTO edges (src, dst, edge_type, weight) VALUES (?, ?, ?, ?)",
        vec![t("a"), t("b"), t("rel"), Value::Float(1.0)],
    );
    f.insert(
        "INSERT OR IGNORE INTO edges (src, dst, edge_type, weight) VALUES (?, ?, ?, ?)",
        vec![t("a"), t("b"), t("rel"), Value::Float(2.0)],
    );
    let rows = f.rows("edges");
    assert_eq!(rows.len(), 1);
    assert_eq!(Fixture::cell(&rows[0], "weight"), Value::Float(1.0));
}

#[test]
fn indexed_upsert_matches_unindexed_result() {
    let f = Fixture::new(&[DDL_EDGES]);
    let mut cidx = ConflictIndex::default();
    f.insert_cidx(
        UPSERT,
        vec![t("a"), t("b"), t("rel"), Value::Float(1.0), t("t1")],
        &mut cidx,
    );
    f.insert_cidx(
        UPSERT,
        vec![t("a"), t("b"), t("rel"), Value::Float(9.0), t("t2")],
        &mut cidx,
    );
    f.insert_cidx(
        UPSERT,
        vec![t("a"), t("b"), t("other"), Value::Float(2.0), t("t1")],
        &mut cidx,
    );
    f.insert_cidx(
        UPSERT,
        vec![t("x"), t("y"), t("rel"), Value::Float(3.0), t("t1")],
        &mut cidx,
    );

    let rows = f.rows("edges");
    assert_eq!(
        rows.len(),
        3,
        "the composite key must not duplicate under the index"
    );
    let rel = rows
        .iter()
        .find(|r| Fixture::cell(r, "src") == t("a") && Fixture::cell(r, "edge_type") == t("rel"))
        .expect("the (a,b,rel) edge");
    assert_eq!(Fixture::cell(rel, "weight"), Value::Float(9.0));
    assert_eq!(Fixture::cell(rel, "updated_at"), t("t2"));
}

#[test]
fn indexed_bulk_upsert_does_not_full_scan_per_row() {
    let f = Fixture::new(&[DDL_EDGES]);
    let mut cidx = ConflictIndex::default();
    f.insert_cidx(
        UPSERT,
        vec![t("a"), t("b"), t("rel"), Value::Float(0.0), t("t0")],
        &mut cidx,
    );

    f.store.reset_full_scan_count();
    for i in 0..500 {
        let src = format!("n{}", i % 16);
        let dst = format!("n{}", i % 8);
        f.insert_cidx(
            UPSERT,
            vec![t(&src), t(&dst), t("rel"), Value::Float(i as f64), t("t")],
            &mut cidx,
        );
    }
    let scans = f.store.full_scan_count();
    assert!(
        scans <= 1,
        "indexed bulk UPSERT issued {scans} full scans over 500 rows (must be <= 1: the lazy \
         build only); a per-row scan is the O(rows^2) conflict regression"
    );
    assert!(f.rows("edges").len() <= 16 * 8 + 1);
}

#[test]
fn indexed_upsert_null_conflict_key_still_inserts() {
    const DDL_LINKS: &str =
        "CREATE TABLE links ( src TEXT , dst TEXT , edge_type TEXT , weight REAL )";
    const UPSERT_LINKS: &str = "INSERT INTO links (src, dst, edge_type, weight) \
        VALUES (?, ?, ?, ?) ON CONFLICT (src, dst, edge_type) \
        DO UPDATE SET weight = excluded.weight";
    let f = Fixture::new(&[DDL_LINKS]);
    let mut cidx = ConflictIndex::default();
    f.insert_cidx(
        UPSERT_LINKS,
        vec![t("a"), t("b"), Value::Null, Value::Float(1.0)],
        &mut cidx,
    );
    f.insert_cidx(
        UPSERT_LINKS,
        vec![t("a"), t("b"), Value::Null, Value::Float(2.0)],
        &mut cidx,
    );
    assert_eq!(
        f.rows("links").len(),
        2,
        "a NULL conflict key always inserts under the index"
    );
}

#[test]
fn indexed_upsert_after_delete_reinserts() {
    let f = Fixture::new(&[DDL_EDGES]);
    let mut cidx = ConflictIndex::default();
    f.insert_cidx(
        UPSERT,
        vec![t("a"), t("b"), t("rel"), Value::Float(1.0), t("t1")],
        &mut cidx,
    );
    {
        let stmt = match parse("DELETE FROM edges WHERE src = 'a'").unwrap() {
            Stmt::Delete(d) => d,
            _ => unreachable!(),
        };
        execute_delete(
            &stmt,
            &f.store,
            &f.meta,
            &f.catalog,
            &f.root_map,
            vec![],
            None,
            TxnScope::Own,
            None,
            Some(&mut cidx),
            None,
            None,
        )
        .unwrap();
    }
    assert_eq!(f.rows("edges").len(), 0);
    f.insert_cidx(
        UPSERT,
        vec![t("a"), t("b"), t("rel"), Value::Float(5.0), t("t2")],
        &mut cidx,
    );
    let rows = f.rows("edges");
    assert_eq!(
        rows.len(),
        1,
        "the re-UPSERT after delete must insert, not vanish"
    );
    assert_eq!(Fixture::cell(&rows[0], "weight"), Value::Float(5.0));
}

#[test]
fn update_full_scan_where() {
    let f = Fixture::new(&[DDL_RECORDS]);
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("a"), Value::Int(1)],
    );
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("b"), Value::Int(1)],
    );
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("c"), Value::Int(5)],
    );
    let n = f.update(
        "UPDATE records SET label = ? WHERE n = ?",
        vec![t("hit"), Value::Int(1)],
        None,
    );
    assert_eq!(n, 2);
    let rows = f.rows("records");
    assert_eq!(Fixture::cell(&rows[0], "label"), t("hit"));
    assert_eq!(Fixture::cell(&rows[1], "label"), t("hit"));
    assert_eq!(Fixture::cell(&rows[2], "label"), Value::Null);
}

#[test]
fn update_id_literal_fast_path_no_full_scan() {
    let f = Fixture::new(&[DDL_RECORDS]);
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("a"), Value::Int(1)],
    );
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("b"), Value::Int(2)],
    );
    let mut idx = f.build_id_index("records");

    f.store.reset_full_scan_count();
    let n = f.update(
        "UPDATE records SET n = ? WHERE id = 'b'",
        vec![Value::Int(99)],
        Some(&mut idx),
    );
    assert_eq!(n, 1);
    assert_eq!(
        f.store.full_scan_count(),
        0,
        "id='lit' UPDATE must be a point lookup"
    );
    let rows = f.rows("records");
    assert_eq!(Fixture::cell(&rows[1], "n"), Value::Int(99));
}

#[test]
fn update_id_literal_absent_skips_scan() {
    let f = Fixture::new(&[DDL_RECORDS]);
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("a"), Value::Int(1)],
    );
    let mut idx = f.build_id_index("records");
    f.store.reset_full_scan_count();
    let n = f.update(
        "UPDATE records SET n = ? WHERE id = 'missing'",
        vec![Value::Int(99)],
        Some(&mut idx),
    );
    assert_eq!(n, 0);
    assert_eq!(
        f.store.full_scan_count(),
        0,
        "an absent id skips the scan entirely"
    );
}

fn seed_labelled(f: &Fixture, rows: &[(&str, i64, &str)]) {
    for (id, n, label) in rows {
        f.insert(
            "INSERT INTO records (id, n, label) VALUES (?, ?, ?)",
            vec![t(id), Value::Int(*n), t(label)],
        );
    }
}

#[test]
fn update_id_in_fast_path_no_full_scan() {
    let rows = [("a", 1, "x"), ("b", 2, "x"), ("c", 3, "y")];
    let indexed = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&indexed, &rows);
    let plain = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&plain, &rows);

    let mut idx = indexed.build_id_index("records");
    indexed.store.reset_full_scan_count();
    let n = indexed.update_full(
        "UPDATE records SET n = ? WHERE id IN ('a', 'c')",
        vec![Value::Int(99)],
        Some(&mut idx),
        None,
    );
    assert_eq!(n, 2);
    assert_eq!(
        indexed.store.full_scan_count(),
        0,
        "id IN (...) UPDATE must resolve by id-index point lookups"
    );

    let n_plain = plain.update_full(
        "UPDATE records SET n = ? WHERE id IN ('a', 'c')",
        vec![Value::Int(99)],
        None,
        None,
    );
    assert_eq!(n_plain, 2);
    assert_eq!(indexed.rows("records"), plain.rows("records"));
    let out = indexed.rows("records");
    assert_eq!(Fixture::cell(&out[0], "n"), Value::Int(99));
    assert_eq!(Fixture::cell(&out[1], "n"), Value::Int(2));
    assert_eq!(Fixture::cell(&out[2], "n"), Value::Int(99));
}

#[test]
fn update_col_in_fast_path_no_full_scan() {
    let rows = [("a", 1, "x"), ("b", 2, "x"), ("c", 3, "y")];
    let indexed = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&indexed, &rows);
    let plain = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&plain, &rows);

    let mut cidx = indexed.build_col_index("records", &["label"]);
    indexed.store.reset_full_scan_count();
    let n = indexed.update_full(
        "UPDATE records SET n = ? WHERE label IN ('x')",
        vec![Value::Int(99)],
        None,
        Some(&mut cidx),
    );
    assert_eq!(n, 2);
    assert_eq!(
        indexed.store.full_scan_count(),
        0,
        "col IN (...) UPDATE must resolve by the col-index"
    );

    let n_plain = plain.update_full(
        "UPDATE records SET n = ? WHERE label IN ('x')",
        vec![Value::Int(99)],
        None,
        None,
    );
    assert_eq!(n_plain, 2);
    assert_eq!(indexed.rows("records"), plain.rows("records"));
}

#[test]
fn update_col_eq_literal_fast_path_no_full_scan() {
    let rows = [("a", 1, "x"), ("b", 1, "y"), ("c", 5, "z")];
    let indexed = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&indexed, &rows);
    let plain = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&plain, &rows);

    let mut cidx = indexed.build_col_index("records", &["n"]);
    indexed.store.reset_full_scan_count();
    let n = indexed.update_full(
        "UPDATE records SET label = ? WHERE n = 1",
        vec![t("hit")],
        None,
        Some(&mut cidx),
    );
    assert_eq!(n, 2);
    assert_eq!(
        indexed.store.full_scan_count(),
        0,
        "col = <lit> UPDATE must resolve by the col-index"
    );

    let n_plain = plain.update_full(
        "UPDATE records SET label = ? WHERE n = 1",
        vec![t("hit")],
        None,
        None,
    );
    assert_eq!(n_plain, 2);
    assert_eq!(indexed.rows("records"), plain.rows("records"));
}

#[test]
fn update_col_in_predicate_reapplied() {
    let rows = [("a", 1, "x"), ("b", 10, "x"), ("c", 3, "x")];
    let f = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&f, &rows);

    let mut cidx = f.build_col_index("records", &["label"]);
    f.store.reset_full_scan_count();
    let n = f.update_full(
        "UPDATE records SET n = ? WHERE label IN ('x') AND n > 5",
        vec![Value::Int(99)],
        None,
        Some(&mut cidx),
    );
    assert_eq!(n, 1, "only b (n=10) passes label IN ('x') AND n > 5");
    assert_eq!(
        f.store.full_scan_count(),
        0,
        "an AND-tail over an indexed IN still rides the col-index"
    );
    let out = f.rows("records");
    assert_eq!(Fixture::cell(&out[0], "n"), Value::Int(1));
    assert_eq!(Fixture::cell(&out[1], "n"), Value::Int(99));
    assert_eq!(Fixture::cell(&out[2], "n"), Value::Int(3));
}

#[test]
fn update_col_in_missing_key_falls_back_to_scan() {
    use lilliengine::rowcodec::encode_row;
    let f = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&f, &[("a", 1, "drop"), ("b", 2, "drop"), ("d", 3, "keep")]);
    let root = *f.root_map.get("records").unwrap();

    let mut cidx = f.build_col_index("records", &["label"]);
    f.store.begin_write().unwrap();
    f.store.tree(root).delete(2).unwrap();
    let e = vec![Value::Int(5), t("e"), Value::Int(7), t("drop")];
    f.store.tree(root).insert(5, &encode_row(&e)).unwrap();
    f.store.commit().unwrap();

    let n = f.update_full(
        "UPDATE records SET n = ? WHERE label IN ('drop')",
        vec![Value::Int(99)],
        None,
        Some(&mut cidx),
    );
    assert_eq!(n, 2, "the fallback scan must not silently skip the moved-in row");
    let out = f.rows("records");
    assert_eq!(out.len(), 3);
    assert_eq!(Fixture::cell(&out[0], "id"), t("a"));
    assert_eq!(Fixture::cell(&out[0], "n"), Value::Int(99));
    assert_eq!(Fixture::cell(&out[1], "id"), t("d"));
    assert_eq!(Fixture::cell(&out[1], "n"), Value::Int(3));
    assert_eq!(Fixture::cell(&out[2], "id"), t("e"));
    assert_eq!(Fixture::cell(&out[2], "n"), Value::Int(99));
}

#[test]
fn update_id_in_missing_key_falls_back_to_scan() {
    let f = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&f, &[("a", 1, "x"), ("b", 2, "x")]);
    let root = *f.root_map.get("records").unwrap();

    let mut idx = f.build_id_index("records");
    f.store.begin_write().unwrap();
    let payload = f.store.tree(root).get(2).unwrap().unwrap();
    f.store.tree(root).delete(2).unwrap();
    f.store.tree(root).insert(9, &payload).unwrap();
    f.store.commit().unwrap();

    let n = f.update_full(
        "UPDATE records SET n = ? WHERE id IN ('a', 'b')",
        vec![Value::Int(99)],
        Some(&mut idx),
        None,
    );
    assert_eq!(n, 2, "the moved row b must still be updated, not dropped");
    let out = f.rows("records");
    assert_eq!(out.len(), 2);
    assert_eq!(Fixture::cell(&out[0], "id"), t("a"));
    assert_eq!(Fixture::cell(&out[0], "n"), Value::Int(99));
    assert_eq!(Fixture::cell(&out[1], "id"), t("b"));
    assert_eq!(Fixture::cell(&out[1], "n"), Value::Int(99));
}

#[test]
fn update_col_in_invalidates_id_index() {
    let f = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&f, &[("a", 1, "x"), ("b", 2, "x"), ("c", 3, "y")]);

    let mut idx = f.build_id_index("records");
    let mut cidx = f.build_col_index("records", &["label"]);
    assert!(idx.is_built(), "the id-index is built after the seed scan");

    f.update_full(
        "UPDATE records SET n = ? WHERE label IN ('x')",
        vec![Value::Int(99)],
        Some(&mut idx),
        Some(&mut cidx),
    );
    assert!(
        !idx.is_built(),
        "a col-index selection must invalidate the id-index (no id-index fact)"
    );
}

#[test]
fn update_id_in_untouched_id_keeps_id_index_valid() {
    let f = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&f, &[("a", 1, "x"), ("b", 2, "x"), ("c", 3, "y")]);

    let mut idx = f.build_id_index("records");
    f.update_full(
        "UPDATE records SET n = ? WHERE id IN ('a', 'b')",
        vec![Value::Int(99)],
        Some(&mut idx),
        None,
    );
    assert!(
        idx.is_built(),
        "an id-IN UPDATE that leaves `id` alone keeps the id-index valid"
    );
    f.store.reset_full_scan_count();
    let n = f.update_full(
        "UPDATE records SET n = ? WHERE id = 'a'",
        vec![Value::Int(1)],
        Some(&mut idx),
        None,
    );
    assert_eq!(n, 1);
    assert_eq!(f.store.full_scan_count(), 0);
}

#[test]
fn update_id_in_touching_id_invalidates_id_index() {
    let f = Fixture::new(&[DDL_RECORDS]);
    seed_labelled(&f, &[("a", 1, "x"), ("b", 2, "x")]);

    let mut idx = f.build_id_index("records");
    assert!(idx.is_built());
    let n = f.update_full(
        "UPDATE records SET id = 'z' WHERE id IN ('a')",
        vec![],
        Some(&mut idx),
        None,
    );
    assert_eq!(n, 1);
    assert!(
        !idx.is_built(),
        "an UPDATE that rewrites `id` must invalidate the id-index"
    );
    let out = f.rows("records");
    let ids: Vec<Value> = out.iter().map(|r| Fixture::cell(r, "id")).collect();
    assert!(ids.contains(&t("z")));
    assert!(!ids.contains(&t("a")));
}

#[test]
fn delete_where_and_clear_all() {
    let f = Fixture::new(&[DDL_RECORDS]);
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("a"), Value::Int(1)],
    );
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("b"), Value::Int(2)],
    );
    f.insert(
        "INSERT INTO records (id, n) VALUES (?, ?)",
        vec![t("c"), Value::Int(3)],
    );
    let n = f.delete("DELETE FROM records WHERE n = ?", vec![Value::Int(2)]);
    assert_eq!(n, 1);
    assert_eq!(f.rows("records").len(), 2);
    let n = f.delete("DELETE FROM records", vec![]);
    assert_eq!(n, 2);
    assert_eq!(f.rows("records").len(), 0);
}

#[test]
fn executemany_is_atomic_and_suppresses_inner_txn() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let stmt = match parse("INSERT INTO records (id, n) VALUES (?, ?)").unwrap() {
        Stmt::Insert(i) => i,
        _ => unreachable!(),
    };
    let seq = vec![
        vec![t("a"), Value::Int(1)],
        vec![t("b"), Value::Int(2)],
        vec![t("c"), Value::Int(3)],
    ];
    let outcome = execute_insert_many(
        &stmt,
        &f.store,
        &f.meta,
        &f.catalog,
        &f.root_map,
        seq,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(outcome.rowcount, 3);
    let rows = f.rows("records");
    assert_eq!(rows.len(), 3);
    assert_eq!(Fixture::cell(&rows[0], "vec_label"), Value::Int(1));
    assert_eq!(Fixture::cell(&rows[2], "vec_label"), Value::Int(3));
}

#[test]
fn executemany_mid_batch_error_rolls_back_whole_batch() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let stmt = match parse("INSERT INTO records (id, n) VALUES (?, ?)").unwrap() {
        Stmt::Insert(i) => i,
        _ => unreachable!(),
    };
    let seq = vec![
        vec![t("a"), Value::Int(1)],
        vec![Value::Null, Value::Int(2)],
        vec![t("c"), Value::Int(3)],
    ];
    let err = execute_insert_many(
        &stmt,
        &f.store,
        &f.meta,
        &f.catalog,
        &f.root_map,
        seq,
        None,
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("NOT NULL constraint failed"));
    assert_eq!(
        f.rows("records").len(),
        0,
        "a partial batch must not survive"
    );
}

#[test]
fn conflict_update_rewriting_id_keeps_id_index_current() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let mut idx = f.build_id_index("records");
    let mut cidx = ConflictIndex::default();

    {
        let stmt = match parse("INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?)").unwrap() {
            Stmt::Insert(i) => i,
            _ => unreachable!(),
        };
        execute_insert(
            &stmt,
            &f.store,
            &f.meta,
            &f.catalog,
            &f.root_map,
            vec![Value::Int(7), t("old"), Value::Int(1)],
            None,
            TxnScope::Own,
            Some(&mut idx),
            Some(&mut cidx),
            None,
            None,
        )
        .unwrap();
    }
    let row_key = idx.lookup("old").expect("the seeded id is indexed");

    {
        let stmt = match parse(
            "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?) \
             ON CONFLICT (vec_label) DO UPDATE SET id = excluded.id , n = excluded.n",
        )
        .unwrap()
        {
            Stmt::Insert(i) => i,
            _ => unreachable!(),
        };
        execute_insert(
            &stmt,
            &f.store,
            &f.meta,
            &f.catalog,
            &f.root_map,
            vec![Value::Int(7), t("new"), Value::Int(2)],
            None,
            TxnScope::Own,
            Some(&mut idx),
            Some(&mut cidx),
            None,
            None,
        )
        .unwrap();
    }

    assert!(
        idx.lookup("old").is_none(),
        "the stale id must be removed from the index"
    );
    assert_eq!(
        idx.lookup("new"),
        Some(row_key),
        "the new id must map to the same row-key"
    );

    let rows = f.rows("records");
    assert_eq!(rows.len(), 1);
    assert_eq!(Fixture::cell(&rows[0], "id"), t("new"));
    assert_eq!(Fixture::cell(&rows[0], "n"), Value::Int(2));
}

#[test]
fn conflict_index_reconciled_on_key_change() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let mut cidx = ConflictIndex::default();

    f.insert_cidx(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?) \
         ON CONFLICT (vec_label) DO UPDATE SET n = excluded.n",
        vec![Value::Int(1), t("a"), Value::Int(10)],
        &mut cidx,
    );

    f.insert_cidx(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?) \
         ON CONFLICT (vec_label) DO UPDATE SET vec_label = 2 , n = excluded.n",
        vec![Value::Int(1), t("a"), Value::Int(20)],
        &mut cidx,
    );
    {
        let rows = f.rows("records");
        assert_eq!(rows.len(), 1, "the rewrite updated in place, no duplicate");
        assert_eq!(Fixture::cell(&rows[0], "vec_label"), Value::Int(2));
    }

    f.insert_cidx(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?) \
         ON CONFLICT (vec_label) DO UPDATE SET n = excluded.n",
        vec![Value::Int(1), t("b"), Value::Int(30)],
        &mut cidx,
    );
    assert_eq!(
        f.rows("records").len(),
        2,
        "the old conflict key must insert fresh after the re-key (no false conflict)"
    );

    f.insert_cidx(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?) \
         ON CONFLICT (vec_label) DO UPDATE SET n = excluded.n",
        vec![Value::Int(2), t("c"), Value::Int(99)],
        &mut cidx,
    );
    let rows = f.rows("records");
    assert_eq!(
        rows.len(),
        2,
        "the new conflict key must update in place, not insert"
    );
    let updated = rows
        .iter()
        .find(|r| Fixture::cell(r, "vec_label") == Value::Int(2))
        .expect("the row at vec_label 2");
    assert_eq!(
        Fixture::cell(updated, "n"),
        Value::Int(99),
        "the new key conflicted and updated"
    );
}

#[test]
fn do_update_onto_third_row_key_raises_unique() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let mut cidx = ConflictIndex::default();

    f.insert_cidx(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?) \
         ON CONFLICT (vec_label) DO UPDATE SET n = excluded.n",
        vec![Value::Int(1), t("a"), Value::Int(10)],
        &mut cidx,
    );
    f.insert_cidx(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?) \
         ON CONFLICT (vec_label) DO UPDATE SET n = excluded.n",
        vec![Value::Int(3), t("c"), Value::Int(30)],
        &mut cidx,
    );

    let err = f
        .try_insert_cidx(
            "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?) \
             ON CONFLICT (vec_label) DO UPDATE SET vec_label = 3 , n = excluded.n",
            vec![Value::Int(1), t("a"), Value::Int(20)],
            &mut cidx,
        )
        .expect_err("rewriting a conflict key onto a third row must raise UNIQUE");
    assert!(
        format!("{err}").contains("UNIQUE constraint failed: records.vec_label"),
        "expected the sqlite3-shaped UNIQUE error, got {err}"
    );

    let rows = f.rows("records");
    assert_eq!(
        rows.len(),
        2,
        "the rejected rewrite must leave both rows intact"
    );
    let r1 = rows
        .iter()
        .find(|r| Fixture::cell(r, "vec_label") == Value::Int(1))
        .expect("the row at vec_label 1 still exists");
    assert_eq!(Fixture::cell(r1, "id"), t("a"));
    assert_eq!(
        Fixture::cell(r1, "n"),
        Value::Int(10),
        "row 1 was not rewritten"
    );
    let r3 = rows
        .iter()
        .find(|r| Fixture::cell(r, "vec_label") == Value::Int(3))
        .expect("the row at vec_label 3 still exists");
    assert_eq!(Fixture::cell(r3, "id"), t("c"));
    assert_eq!(
        Fixture::cell(r3, "n"),
        Value::Int(30),
        "row 3 was not overwritten"
    );
}

#[test]
fn or_replace_keeps_conflict_index_consistent() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let mut cidx = ConflictIndex::default();

    f.insert_cidx(
        "INSERT OR REPLACE INTO records (vec_label, id, n) VALUES (?, ?, ?)",
        vec![Value::Int(1), t("a"), Value::Int(10)],
        &mut cidx,
    );
    f.insert_cidx(
        "INSERT OR REPLACE INTO records (vec_label, id, n) VALUES (?, ?, ?)",
        vec![Value::Int(1), t("b"), Value::Int(20)],
        &mut cidx,
    );
    {
        let rows = f.rows("records");
        assert_eq!(
            rows.len(),
            1,
            "OR REPLACE overwrites in place, no duplicate"
        );
        assert_eq!(Fixture::cell(&rows[0], "id"), t("b"));
        assert_eq!(Fixture::cell(&rows[0], "n"), Value::Int(20));
    }
    f.insert_cidx(
        "INSERT INTO records (vec_label, id, n) VALUES (?, ?, ?) \
         ON CONFLICT (vec_label) DO UPDATE SET n = excluded.n",
        vec![Value::Int(1), t("c"), Value::Int(99)],
        &mut cidx,
    );
    let rows = f.rows("records");
    assert_eq!(
        rows.len(),
        1,
        "the conflict index still resolves key 1: update in place"
    );
    assert_eq!(Fixture::cell(&rows[0], "n"), Value::Int(99));
}

#[test]
fn executemany_rollback_invalidates_id_index() {
    let f = Fixture::new(&[DDL_RECORDS]);
    let mut idx = f.build_id_index("records");

    let stmt = match parse("INSERT INTO records (id, n) VALUES (?, ?)").unwrap() {
        Stmt::Insert(i) => i,
        _ => unreachable!(),
    };
    let seq = vec![
        vec![t("alpha"), Value::Int(1)],
        vec![t("beta"), Value::Int(2)],
        vec![Value::Null, Value::Int(3)],
    ];
    let err = execute_insert_many(
        &stmt,
        &f.store,
        &f.meta,
        &f.catalog,
        &f.root_map,
        seq,
        Some(&mut idx),
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(format!("{err}").contains("NOT NULL constraint failed"));

    assert_eq!(
        f.rows("records").len(),
        0,
        "a partial batch must not survive"
    );
    assert!(
        idx.lookup("alpha").is_none(),
        "a rolled-back id must be dropped from the id-index"
    );
    assert!(
        idx.lookup("beta").is_none(),
        "a rolled-back id must be dropped from the id-index"
    );
}

#[test]
fn conflict_rekey_through_both_indexes_inserts_old_key_fresh() {
    const DDL_KEYED: &str = "CREATE TABLE keyed ( k INTEGER , label TEXT )";
    let f = Fixture::new(&[DDL_KEYED]);
    let mut cidx = ConflictIndex::default();
    let mut idx = IdIndex::new();
    let run = |sql: &str, params: Vec<Value>, idx: &mut IdIndex, cidx: &mut ConflictIndex| {
        let stmt = match parse(sql).unwrap() {
            Stmt::Insert(i) => i,
            _ => unreachable!(),
        };
        execute_insert(
            &stmt,
            &f.store,
            &f.meta,
            &f.catalog,
            &f.root_map,
            params,
            None,
            TxnScope::Own,
            Some(idx),
            Some(cidx),
            None,
            None,
        )
        .unwrap();
    };
    let up = "INSERT INTO keyed (k, label) VALUES (?, ?) \
              ON CONFLICT (k) DO UPDATE SET label = excluded.label";
    run(up, vec![Value::Int(1), t("first")], &mut idx, &mut cidx);
    run(
        "INSERT INTO keyed (k, label) VALUES (?, ?) \
         ON CONFLICT (k) DO UPDATE SET k = 2, label = excluded.label",
        vec![Value::Int(1), t("moved")],
        &mut idx,
        &mut cidx,
    );
    run(up, vec![Value::Int(1), t("oldkey")], &mut idx, &mut cidx);

    let rows = f.rows("keyed");
    assert_eq!(
        rows.len(),
        2,
        "the old conflict key inserts fresh after the re-key"
    );
    let mut ks: Vec<i64> = rows
        .iter()
        .map(|r| match Fixture::cell(r, "k") {
            Value::Int(i) => i,
            other => panic!("unexpected k {other:?}"),
        })
        .collect();
    ks.sort_unstable();
    assert_eq!(
        ks,
        vec![1, 2],
        "both the moved row (k=2) and the fresh old-key row (k=1) survive"
    );
}

#[test]
fn update_then_insert_on_other_keyset_is_enforced() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("t.lilli");
    let mut conn = Connection::open(path.to_str().unwrap(), 384).unwrap();
    conn.execute(DDL_RECORDS, vec![]).unwrap();

    conn.execute(
        "INSERT INTO records (id) VALUES (?)",
        vec![t("alice")],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO records (vec_label, id) VALUES (?, ?)",
        vec![Value::Int(100), t("bob")],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO records (id) VALUES (?)",
        vec![t("carol")],
    )
    .unwrap();

    conn.execute(
        "UPDATE records SET n = ? WHERE id = ?",
        vec![Value::Int(99), t("alice")],
    )
    .unwrap();

    let err = conn
        .execute(
            "INSERT INTO records (vec_label, id) VALUES (?, ?)",
            vec![Value::Int(200), t("carol")],
        )
        .unwrap_err();
    assert!(matches!(err, EngineError::Integrity(_)), "got {err:?}");

    let err = conn
        .execute("INSERT INTO records (id) VALUES (?)", vec![t("bob")])
        .unwrap_err();
    assert!(matches!(err, EngineError::Integrity(_)), "got {err:?}");

    let mut cur = conn.execute("SELECT * FROM records", vec![]).unwrap();
    let rows = cur.fetchall();
    assert_eq!(rows.len(), 3, "neither duplicate must land");
}

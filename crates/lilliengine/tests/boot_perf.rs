use std::collections::BTreeMap;

use lillibrain::{Store, Value};
use lilliengine::ast::Stmt;
use lilliengine::catalog::Catalog;
use lilliengine::conn::Connection;
use lilliengine::exec::{execute_select, execute_select_instrumented};
use lilliengine::meta::MetaTable;
use lilliengine::parser::parse;
use lilliengine::plan::plan_select;
use lilliengine::rowcodec::encode_row;
use tempfile::tempdir;

const DDL_RECORDS: &str = "CREATE TABLE IF NOT EXISTS records ( \
    vec_label        INTEGER PRIMARY KEY AUTOINCREMENT , \
    id               TEXT NOT NULL UNIQUE , \
    tier             TEXT , \
    tombstoned_at    TEXT , \
    embedding_pending INTEGER , \
    embedding        BLOB NOT NULL )";

const EMBEDDING_BYTES: usize = 4 * 384;

const N_ROWS: i64 = 2_000;

struct WideFixture {
    _dir: tempfile::TempDir,
    store: Store,
    catalog: Catalog,
    root_map: BTreeMap<String, u32>,
}

impl WideFixture {
    fn new() -> WideFixture {
        let dir = tempdir().unwrap();
        let path = dir.path().join("records.lilli");
        let store = Store::open(&path).unwrap();
        let meta = MetaTable::open(&store).unwrap();
        let mut catalog = Catalog::new();
        let mut root_map: BTreeMap<String, u32> = BTreeMap::new();
        meta.create_table(&store, &mut catalog, &mut root_map, DDL_RECORDS)
            .unwrap();

        store.begin_write().unwrap();
        for k in 1..=N_ROWS {
            let byte = (k % 256) as u8;
            let blob = vec![byte; EMBEDDING_BYTES];
            let tombstoned_at = if k % 2 == 0 {
                Value::Null
            } else {
                Value::Text("2024-01-01 00:00:00".to_string())
            };
            let row = vec![
                Value::Int(k),
                Value::Text(format!("id-{k:06}")),
                Value::Text("episodic".to_string()),
                tombstoned_at,
                Value::Int(0),
                Value::Blob(blob),
            ];
            store
                .tree(*root_map.get("records").unwrap())
                .insert(k, &encode_row(&row))
                .unwrap();
        }
        store.commit().unwrap();

        WideFixture {
            _dir: dir,
            store,
            catalog,
            root_map,
        }
    }

    fn run_sql(&self, sql: &str) -> lilliengine::exec::ResultSet {
        let stmt = parse(sql).unwrap();
        let select = match stmt {
            Stmt::Select(s) => s,
            _ => panic!("not a SELECT"),
        };
        let plan = plan_select(&select, &self.catalog, vec![], None).unwrap();
        execute_select(
            &plan,
            &self.store,
            &self.catalog,
            &self.root_map,
            None,
            None,
            None,
        )
        .unwrap()
    }

    fn run_instrumented(&self, sql: &str) -> (lilliengine::exec::ResultSet, bool) {
        let stmt = parse(sql).unwrap();
        let select = match stmt {
            Stmt::Select(s) => s,
            _ => panic!("not a SELECT"),
        };
        let plan = plan_select(&select, &self.catalog, vec![], None).unwrap();
        let (rs, stats) = execute_select_instrumented(
            &plan,
            &self.store,
            &self.catalog,
            &self.root_map,
            None,
            None,
            None,
        )
        .unwrap();
        (rs, stats.decoded_rows)
    }
}

#[test]
fn count_star_is_key_only() {
    let f = WideFixture::new();
    f.store.reset_full_scan_count();

    let rs = f.run_sql("SELECT COUNT ( * ) FROM records");

    assert_eq!(
        rs.rows[0][0].1,
        Value::Int(N_ROWS),
        "COUNT(*) must return the right row count"
    );

    let scan_count = f.store.full_scan_count();
    assert_eq!(
        scan_count, 0,
        "bare COUNT(*) must not trigger a full payload scan \
         (full_scan_count should be 0, got {scan_count})"
    );
}

#[test]
fn filtered_count_skips_wide_column() {
    let f = WideFixture::new();

    let reference = f.run_sql("SELECT COUNT ( * ) FROM records WHERE tombstoned_at IS NULL");
    let expected_count = match reference.rows[0][0].1 {
        Value::Int(n) => n,
        _ => panic!("expected integer count"),
    };
    assert_eq!(
        expected_count,
        N_ROWS / 2,
        "reference count must match the seeded even-row split"
    );

    f.store.reset_full_scan_count();
    let rs = f.run_sql("SELECT COUNT ( * ) FROM records WHERE tombstoned_at IS NULL");
    assert_eq!(
        rs.rows[0][0].1,
        Value::Int(expected_count),
        "filtered COUNT(*) must return the correct count"
    );
    let scan_count = f.store.full_scan_count();
    assert_eq!(
        scan_count, 0,
        "filtered COUNT(*) WHERE <narrow_col> must not perform a full payload scan \
         (full_scan_count should be 0, got {scan_count})"
    );
}

#[test]
fn projected_select_skips_wide_column() {
    let f = WideFixture::new();

    let reference = f.run_sql("SELECT id , tier FROM records WHERE tombstoned_at IS NULL");
    let expected_row_count = reference.rows.len();
    assert_eq!(expected_row_count, (N_ROWS / 2) as usize);

    f.store.reset_full_scan_count();
    let rs = f.run_sql("SELECT id , tier FROM records WHERE tombstoned_at IS NULL");
    assert_eq!(
        rs.rows.len(),
        expected_row_count,
        "projected SELECT must return the same row count as the reference"
    );
    let scan_count = f.store.full_scan_count();
    assert_eq!(
        scan_count, 0,
        "a 2-column projected SELECT that excludes the embedding BLOB must not \
         perform a full payload scan \
         (full_scan_count should be 0, got {scan_count})"
    );
}

#[test]
fn projected_decode_parity() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("parity.lilli");
    let store = Store::open(&path).unwrap();
    let meta = MetaTable::open(&store).unwrap();
    let mut catalog = Catalog::new();
    let mut root_map: BTreeMap<String, u32> = BTreeMap::new();
    meta.create_table(&store, &mut catalog, &mut root_map, DDL_RECORDS)
        .unwrap();

    let cases: Vec<(i64, &str, &str, Value, usize)> = vec![
        (1, "id-nul", "episodic", Value::Null, EMBEDDING_BYTES),
        (2, "id-emoji", "semantic", Value::Null, 16),
        (
            3,
            "id-cjk",
            "episodic",
            Value::Text("2024-01-01 00:00:00".into()),
            32,
        ),
        (4, "id-big", "procedural", Value::Null, EMBEDDING_BYTES * 4),
        (5, "id-zero", "episodic", Value::Null, 1),
    ];

    store.begin_write().unwrap();
    for (k, id, tier, tomb, blob_len) in &cases {
        let blob = vec![(*k % 256) as u8; *blob_len];
        let row = vec![
            Value::Int(*k),
            Value::Text(id.to_string()),
            Value::Text(tier.to_string()),
            tomb.clone(),
            Value::Int(0),
            Value::Blob(blob),
        ];
        let root = *root_map.get("records").unwrap();
        store.tree(root).insert(*k, &encode_row(&row)).unwrap();
    }
    store.commit().unwrap();

    let full_stmt = parse("SELECT * FROM records").unwrap();
    let full_select = match full_stmt {
        Stmt::Select(s) => s,
        _ => unreachable!(),
    };
    let full_plan = plan_select(&full_select, &catalog, vec![], None).unwrap();
    let full_rs =
        execute_select(&full_plan, &store, &catalog, &root_map, None, None, None).unwrap();

    let id_idx = full_rs.columns.iter().position(|c| c == "id").unwrap();
    let tier_idx = full_rs.columns.iter().position(|c| c == "tier").unwrap();
    let tomb_idx = full_rs
        .columns
        .iter()
        .position(|c| c == "tombstoned_at")
        .unwrap();

    let mut full_map: std::collections::HashMap<String, (Value, Value)> =
        std::collections::HashMap::new();
    for row in &full_rs.rows {
        let id = match &row[id_idx].1 {
            Value::Text(s) => s.clone(),
            _ => panic!(),
        };
        full_map.insert(id, (row[tier_idx].1.clone(), row[tomb_idx].1.clone()));
    }

    let proj_stmt = parse("SELECT id , tier , tombstoned_at FROM records").unwrap();
    let proj_select = match proj_stmt {
        Stmt::Select(s) => s,
        _ => unreachable!(),
    };
    let proj_plan = plan_select(&proj_select, &catalog, vec![], None).unwrap();
    let proj_rs =
        execute_select(&proj_plan, &store, &catalog, &root_map, None, None, None).unwrap();

    assert_eq!(
        proj_rs.rows.len(),
        full_rs.rows.len(),
        "projected SELECT must return the same number of rows as the full decode"
    );

    let p_id_idx = proj_rs.columns.iter().position(|c| c == "id").unwrap();
    let p_tier_idx = proj_rs.columns.iter().position(|c| c == "tier").unwrap();
    let p_tomb_idx = proj_rs
        .columns
        .iter()
        .position(|c| c == "tombstoned_at")
        .unwrap();

    for proj_row in &proj_rs.rows {
        let id = match &proj_row[p_id_idx].1 {
            Value::Text(s) => s.clone(),
            _ => panic!(),
        };
        let (expected_tier, expected_tomb) = full_map
            .get(&id)
            .unwrap_or_else(|| panic!("projected row id {id:?} not in full-decode set"));
        assert_eq!(
            &proj_row[p_tier_idx].1, expected_tier,
            "projected tier for {id} must be byte-identical to full decode"
        );
        assert_eq!(
            &proj_row[p_tomb_idx].1, expected_tomb,
            "projected tombstoned_at for {id} must be byte-identical to full decode"
        );
    }
}

const DDL_EDGES: &str = "CREATE TABLE IF NOT EXISTS edges ( \
    src TEXT NOT NULL , \
    dst TEXT NOT NULL , \
    edge_type TEXT )";

const DDL_IDX_SRC: &str = "CREATE INDEX idx_edges_src ON edges (src)";
const DDL_IDX_DST: &str = "CREATE INDEX idx_edges_dst ON edges (dst)";

struct EdgeFixture {
    dir: tempfile::TempDir,
    store_path: std::path::PathBuf,
}

impl EdgeFixture {
    fn seeded(n: i64) -> EdgeFixture {
        let dir = tempdir().unwrap();
        let store_path = dir.path().join("records.lilli");
        {
            let mut conn = Connection::open(store_path.to_str().unwrap(), 0).unwrap();
            conn.execute(DDL_EDGES, vec![]).unwrap();
            conn.execute(DDL_IDX_SRC, vec![]).unwrap();
            conn.execute(DDL_IDX_DST, vec![]).unwrap();
            let seq: Vec<Vec<Value>> = (0..n)
                .map(|i| {
                    vec![
                        Value::Text(format!("src-{i:06}")),
                        Value::Text(format!("dst-{i:06}")),
                        Value::Text("hebbian".to_string()),
                    ]
                })
                .collect();
            conn.executemany(
                "INSERT INTO edges (src, dst, edge_type) VALUES (?, ?, ?)",
                seq,
            )
            .unwrap();
        }
        EdgeFixture { dir, store_path }
    }

    fn open(&self) -> Connection {
        Connection::open(self.store_path.to_str().unwrap(), 0).unwrap()
    }

    fn open_ro(&self) -> Connection {
        Connection::open_read_only(self.store_path.to_str().unwrap(), 0).unwrap()
    }

    fn sidecar_path(&self) -> std::path::PathBuf {
        self.dir.path().join("records.colindex")
    }
}

fn probe_src(conn: &mut Connection, src: &str) -> Vec<String> {
    let mut cur = conn
        .execute(
            "SELECT dst FROM edges WHERE src IN (?)",
            vec![Value::Text(src.to_string())],
        )
        .unwrap();
    let mut out: Vec<String> = cur
        .fetchall()
        .iter()
        .map(|r| match r.get_index(0) {
            Some(Value::Text(s)) => s.clone(),
            other => panic!("expected text dst, got {other:?}"),
        })
        .collect();
    out.sort();
    out
}

#[test]
fn persisted_col_index_loads_without_scan() {
    let f = EdgeFixture::seeded(50);

    {
        let mut conn = f.open();
        let _ = probe_src(&mut conn, "src-000000");
        conn.persist_col_indexes().unwrap();
    }
    assert!(
        f.sidecar_path().exists(),
        "persist must create the sidecar file"
    );

    let mut loaded = f.open();
    loaded.reset_full_scan_count();
    let held_out = probe_src(&mut loaded, "src-000049");
    assert_eq!(
        loaded.full_scan_count(),
        0,
        "a loaded sidecar must serve a held-out value with zero full scans"
    );
    assert_eq!(held_out, vec!["dst-000049".to_string()]);

    let control_dir = tempdir().unwrap();
    std::fs::copy(
        f.dir.path().join("records.lilli"),
        control_dir.path().join("control.lilli"),
    )
    .unwrap();
    let mut control = Connection::open(
        control_dir.path().join("control.lilli").to_str().unwrap(),
        0,
    )
    .unwrap();
    let control_rows = probe_src(&mut control, "src-000049");
    assert_eq!(
        held_out, control_rows,
        "loaded and lazy-built results must be byte-identical"
    );
}

#[test]
fn stale_generation_discards_and_lazy_rebuilds() {
    let f = EdgeFixture::seeded(20);
    {
        let mut conn = f.open();
        let _ = probe_src(&mut conn, "src-000000");
        conn.persist_col_indexes().unwrap();
        conn.execute(
            "INSERT INTO edges (src, dst, edge_type) VALUES (?, ?, ?)",
            vec![
                Value::Text("src-new".to_string()),
                Value::Text("dst-new".to_string()),
                Value::Text("hebbian".to_string()),
            ],
        )
        .unwrap();
    }

    let mut reopened = f.open();
    reopened.reset_full_scan_count();
    reopened.reset_cells_visited_count();
    let rows = probe_src(&mut reopened, "src-new");
    assert_eq!(
        rows,
        vec!["dst-new".to_string()],
        "the post-persist insert must be visible"
    );
    assert!(
        reopened.full_scan_count() > 0 || reopened.cells_visited_count() > 0,
        "a generation mismatch must discard the sidecar and lazily rebuild \
         (expected a whole-table rebuild pass, saw neither counter move)"
    );
}

#[test]
fn equal_count_update_discards_sidecar() {
    let f = EdgeFixture::seeded(10);
    {
        let mut conn = f.open();
        let _ = probe_src(&mut conn, "src-000000");
        conn.persist_col_indexes().unwrap();
    }
    {
        let mut writer = f.open();
        writer
            .execute(
                "UPDATE edges SET src = ? WHERE src = ?",
                vec![
                    Value::Text("src-000000-renamed".to_string()),
                    Value::Text("src-000000".to_string()),
                ],
            )
            .unwrap();
    }

    let mut reopened = f.open();
    reopened.reset_full_scan_count();
    reopened.reset_cells_visited_count();
    let old_value_rows = probe_src(&mut reopened, "src-000000");
    assert!(
        old_value_rows.is_empty(),
        "the OLD src value must not return the row after the in-place rename \
         (a falsely-loaded sidecar would still show it)"
    );
    let new_value_rows = probe_src(&mut reopened, "src-000000-renamed");
    assert_eq!(new_value_rows, vec!["dst-000000".to_string()]);
    assert!(
        reopened.full_scan_count() > 0 || reopened.cells_visited_count() > 0,
        "an equal-count in-place UPDATE of an indexed column must discard the \
         sidecar and lazily rebuild (expected a whole-table rebuild pass, \
         saw neither counter move)"
    );
}

#[test]
fn loaded_then_repersisted_equals_from_tree_rebuild() {
    let f = EdgeFixture::seeded(15);
    {
        let mut conn = f.open();
        let _ = probe_src(&mut conn, "src-000000");
        conn.persist_col_indexes().unwrap();
    }

    let dir_a = tempdir().unwrap();
    let path_a = dir_a.path().join("records.lilli");
    std::fs::copy(f.dir.path().join("records.lilli"), &path_a).unwrap();
    std::fs::copy(f.sidecar_path(), dir_a.path().join("records.colindex")).unwrap();
    {
        let mut conn_a = Connection::open(path_a.to_str().unwrap(), 0).unwrap();
        conn_a.persist_col_indexes().unwrap();
    }

    let dir_b = tempdir().unwrap();
    let path_b = dir_b.path().join("records.lilli");
    std::fs::copy(f.dir.path().join("records.lilli"), &path_b).unwrap();
    {
        let mut conn_b = Connection::open(path_b.to_str().unwrap(), 0).unwrap();
        conn_b.persist_col_indexes().unwrap();
    }

    let envelope_a = decode_envelope(&dir_a.path().join("records.colindex"));
    let envelope_b = decode_envelope(&dir_b.path().join("records.colindex"));
    assert_envelopes_equal(&envelope_a, &envelope_b);
}

fn decode_envelope(
    path: &std::path::Path,
) -> Vec<(
    String,
    i64,
    u64,
    Vec<String>,
    Vec<((String, String), Vec<i64>)>,
)> {
    let bytes = std::fs::read(path).unwrap();
    let envelope: lilliengine::conn::PersistedColIndexes =
        ciborium::de::from_reader(bytes.as_slice()).unwrap();
    let mut tables: Vec<_> = envelope
        .tables
        .into_iter()
        .map(|t| {
            let mut columns = t.columns.clone();
            columns.sort();
            let mut postings: Vec<((String, String), Vec<i64>)> = t
                .index
                .into_postings()
                .into_iter()
                .map(|(k, mut v)| {
                    v.sort();
                    (k, v)
                })
                .collect();
            postings.sort();
            (t.table, t.generation, t.row_count, columns, postings)
        })
        .collect();
    tables.sort_by(|a, b| a.0.cmp(&b.0));
    tables
}

fn assert_envelopes_equal(
    a: &[(
        String,
        i64,
        u64,
        Vec<String>,
        Vec<((String, String), Vec<i64>)>,
    )],
    b: &[(
        String,
        i64,
        u64,
        Vec<String>,
        Vec<((String, String), Vec<i64>)>,
    )],
) {
    assert_eq!(
        a, b,
        "a loaded-then-re-persisted sidecar must be equivalent to a pure \
         from-tree rebuild at the same generation (no self-sealing)"
    );
}

#[test]
fn read_only_open_loads_sidecar() {
    let f = EdgeFixture::seeded(12);
    {
        let mut conn = f.open();
        let _ = probe_src(&mut conn, "src-000000");
        conn.persist_col_indexes().unwrap();
    }
    let sidecar_bytes_before = std::fs::read(f.sidecar_path()).unwrap();

    let mut ro = f.open_ro();
    ro.reset_full_scan_count();
    let rows = probe_src(&mut ro, "src-000011");
    assert_eq!(rows, vec!["dst-000011".to_string()]);
    assert_eq!(
        ro.full_scan_count(),
        0,
        "a read-only open must load the sidecar and serve a held-out value \
         with zero full scans"
    );

    let result = ro.persist_col_indexes();
    assert!(
        result.is_ok(),
        "a read-only connection's persist must be a no-op, not an error"
    );
    let sidecar_bytes_after = std::fs::read(f.sidecar_path()).unwrap();
    assert_eq!(
        sidecar_bytes_before, sidecar_bytes_after,
        "a no-op RO persist must leave the sidecar file byte-unchanged"
    );
}

#[test]
fn garbage_sidecar_falls_back_lazily() {
    let f = EdgeFixture::seeded(8);
    std::fs::write(
        f.sidecar_path(),
        b"not a valid cbor envelope, just junk bytes",
    )
    .unwrap();

    let mut conn = f.open();
    conn.reset_full_scan_count();
    conn.reset_cells_visited_count();
    let rows = probe_src(&mut conn, "src-000003");
    assert_eq!(
        rows,
        vec!["dst-000003".to_string()],
        "results must stay correct on a garbage sidecar"
    );
    assert!(
        conn.full_scan_count() > 0 || conn.cells_visited_count() > 0,
        "a garbage sidecar must be treated as absent (lazy rebuild fires)"
    );
}

#[test]
fn persist_refuses_inside_open_transaction() {
    let f = EdgeFixture::seeded(5);
    let mut conn = f.open();
    conn.execute("BEGIN", vec![]).unwrap();
    let result = conn.persist_col_indexes();
    assert!(
        result.is_err(),
        "persist_col_indexes must refuse inside an open transaction"
    );
    assert!(
        !f.sidecar_path().exists(),
        "a refused persist inside an open transaction must not create the sidecar"
    );
    conn.execute("ROLLBACK", vec![]).unwrap();
}

#[test]
fn cbor_map_shape_round_trip() {
    let f = EdgeFixture::seeded(6);
    {
        let mut conn = f.open();
        let _ = probe_src(&mut conn, "src-000000");
        conn.persist_col_indexes().unwrap();
    }
    let bytes = std::fs::read(f.sidecar_path()).unwrap();
    let envelope: lilliengine::conn::PersistedColIndexes =
        ciborium::de::from_reader(bytes.as_slice()).expect("CBOR decode must succeed");
    assert_eq!(envelope.format_version, 3);
    let edges_table = envelope
        .tables
        .iter()
        .find(|t| t.table == "edges")
        .expect("edges table entry must be present");
    assert!(
        !edges_table.index.map_is_empty(),
        "the edges ColIndex map must be populated"
    );
    assert!(
        !edges_table.id_index.is_built(),
        "the edges table has no id column to index"
    );

    let mut reencoded = Vec::new();
    ciborium::ser::into_writer(&envelope, &mut reencoded).unwrap();
    let redecoded: lilliengine::conn::PersistedColIndexes =
        ciborium::de::from_reader(reencoded.as_slice()).unwrap();
    assert_eq!(redecoded.tables.len(), envelope.tables.len());
}

#[test]
fn persisted_id_index_serves_warm_boot_without_scan() {
    const DDL_R: &str = "CREATE TABLE IF NOT EXISTS records ( \
        vec_label INTEGER PRIMARY KEY AUTOINCREMENT , id TEXT NOT NULL UNIQUE , \
        tier TEXT , labile_until TEXT , embedding BLOB NOT NULL )";
    const DDL_IDX_ID: &str = "CREATE INDEX idx_records_id ON records (id)";

    let dir = tempdir().unwrap();
    let store_path = dir.path().join("records.lilli");
    let sidecar = dir.path().join("records.colindex");

    {
        let mut conn = Connection::open(store_path.to_str().unwrap(), 0).unwrap();
        conn.execute(DDL_R, vec![]).unwrap();
        conn.execute(DDL_IDX_ID, vec![]).unwrap();
        let seq: Vec<Vec<Value>> = (0..200i64)
            .map(|i| {
                vec![
                    Value::Text(format!("id-{i:06}")),
                    Value::Text("episodic".to_string()),
                    Value::Null,
                    Value::Blob(vec![0u8; 32]),
                ]
            })
            .collect();
        conn.executemany(
            "INSERT INTO records (id, tier, labile_until, embedding) VALUES (?, ?, ?, ?)",
            seq,
        )
        .unwrap();
        conn.persist_col_indexes().unwrap();
    }
    assert!(sidecar.exists(), "persist must create the sidecar");

    {
        let mut warm = Connection::open(store_path.to_str().unwrap(), 0).unwrap();
        warm.reset_full_scan_count();
        let mut cur = warm
            .execute(
                "UPDATE records SET labile_until = '2026-01-01' WHERE id = 'id-000123'",
                vec![],
            )
            .unwrap();
        assert_eq!(cur.rowcount, 1, "the id-000123 row must be updated");
        assert_eq!(
            warm.full_scan_count(),
            0,
            "a loaded id-index must serve WHERE id = ? with zero full scans on a warm boot"
        );
    }

    {
        let cold_dir = tempdir().unwrap();
        let cold_path = cold_dir.path().join("records.lilli");
        std::fs::copy(&store_path, &cold_path).unwrap();
        let mut cold = Connection::open(cold_path.to_str().unwrap(), 0).unwrap();
        assert!(
            !cold.id_index_ready("records"),
            "no sidecar — the cold open must start without a built id index"
        );
        let mut cur = cold
            .execute(
                "UPDATE records SET labile_until = '2026-01-01' WHERE id = 'id-000123'",
                vec![],
            )
            .unwrap();
        assert_eq!(cur.rowcount, 1);
        assert!(
            cold.id_index_ready("records"),
            "the first id lookup on a sidecar-less open must pay the lazy build"
        );
    }
}

#[test]
fn persisted_ordered_index_loads_built() {
    fn probe_ordered(conn: &mut Connection) -> Vec<String> {
        let mut cur = conn
            .execute("SELECT src FROM edges ORDER BY src LIMIT 10", vec![])
            .unwrap();
        cur.fetchall()
            .iter()
            .map(|r| match r.get_index(0) {
                Some(Value::Text(s)) => s.clone(),
                other => panic!("expected text src, got {other:?}"),
            })
            .collect()
    }

    let f = EdgeFixture::seeded(50);
    let expected: Vec<String>;
    {
        let mut conn = f.open();
        expected = probe_ordered(&mut conn);
        assert!(
            conn.ordered_index_is_built("edges"),
            "the ordered probe must have built the ORDER BY index"
        );
        conn.persist_col_indexes().unwrap();
    }

    let mut loaded = f.open();
    assert!(
        loaded.ordered_index_is_built("edges"),
        "a fresh open over the sidecar must admit the ordered index pre-built"
    );
    assert_eq!(
        probe_ordered(&mut loaded),
        expected,
        "the loaded ordered index must serve the same rows as the builder"
    );

    let mut loaded_ro = f.open_ro();
    assert!(
        loaded_ro.ordered_index_is_built("edges"),
        "a read-only open must admit the persisted ordered index too"
    );
    assert_eq!(probe_ordered(&mut loaded_ro), expected);
}

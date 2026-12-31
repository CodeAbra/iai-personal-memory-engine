use std::time::Instant;

use lillibrain::Value;
use lilliengine::conn::Connection;

const EDGES_DDL: &str = "CREATE TABLE edges (\
    src TEXT NOT NULL, \
    dst TEXT NOT NULL, \
    edge_type TEXT NOT NULL, \
    weight REAL NOT NULL DEFAULT 0.0, \
    updated_at TEXT, \
    PRIMARY KEY (src, dst, edge_type))";

const EDGES_UPSERT: &str = "INSERT INTO edges (src, dst, edge_type, weight, updated_at) \
    VALUES (?, ?, ?, ?, ?) \
    ON CONFLICT (src, dst, edge_type) DO UPDATE SET \
    weight = excluded.weight, updated_at = excluded.updated_at";

fn upsert_params(i: i64) -> Vec<Value> {
    let src = format!("n{}", i % 256);
    let dst = format!("n{}", (i / 256) % 4096);
    vec![
        Value::Text(src),
        Value::Text(dst),
        Value::Text("rel".to_string()),
        Value::Float((i % 97) as f64 * 0.01),
        Value::Text("2026-01-01T00:00:00".to_string()),
    ]
}

fn measure_upsert(n: i64) -> (f64, u64) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("edges_upsert.lilli");
    let path_str = path.to_str().expect("utf8 path");

    let mut conn = Connection::open(path_str, 384).expect("open");
    conn.execute(EDGES_DDL, Vec::new()).expect("ddl");

    conn.reset_full_scan_count();
    let start = Instant::now();
    conn.execute("BEGIN", Vec::new()).expect("begin");
    for i in 0..n {
        conn.execute(EDGES_UPSERT, upsert_params(i))
            .expect("upsert");
    }
    conn.execute("COMMIT", Vec::new()).expect("commit");
    let elapsed = start.elapsed().as_secs_f64();
    let full_scans = conn.full_scan_count();

    (elapsed, full_scans)
}

fn main() {
    if std::env::var("LILLI_FSYNC_MODE").is_err() {
        std::env::set_var("LILLI_FSYNC_MODE", "fast");
    }

    let sizes: [i64; 4] = [5_000, 10_000, 20_000, 30_000];
    let mut elapsed = [0f64; 4];
    let mut full_scans = [0u64; 4];

    println!();
    println!("edges UPSERT scaling gate (composite PK (src, dst, edge_type), DO UPDATE)");
    println!(
        "{:>8}  {:>10}  {:>12}  {:>13}",
        "rows", "secs", "rows/s", "full_scans"
    );
    for (i, &n) in sizes.iter().enumerate() {
        let (secs, fs) = measure_upsert(n);
        elapsed[i] = secs;
        full_scans[i] = fs;
        let rps = n as f64 / secs;
        println!("{n:>8}  {secs:>10.4}  {rps:>12.1}  {fs:>13}");
    }

    let ratio_10_20 = elapsed[2] / elapsed[1];
    let ratio_10_30 = elapsed[3] / elapsed[1];

    println!();
    println!("t(20k)/t(10k) = {ratio_10_20:.3}  (gate <= 3.0, linear ~2x + slack)");
    println!("t(30k)/t(10k) = {ratio_10_30:.3}  (gate <= 4.5, linear ~3x + slack)");

    assert!(
        ratio_10_20 <= 3.0,
        "edges UPSERT is super-linear: t(20k)/t(10k) = {ratio_10_20:.3} exceeds 3.0 \
         (the O(rows^2) conflict-scan regression)"
    );
    assert!(
        ratio_10_30 <= 4.5,
        "edges UPSERT shows super-linear blow-up at 30k: t(30k)/t(10k) = {ratio_10_30:.3} \
         exceeds 4.5"
    );

    println!();
    println!("edges UPSERT scaling gate: PASSED");
}

use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use criterion::{criterion_group, criterion_main, Criterion};

use lilli_hd::bsc::{bundle_impl, hamming_impl};
use lilli_hd::projection::project_impl;
use lilli_parity::thresholds::{meets_or_beats, HDC_SPEEDUP_MIN};

const D_4096: usize = 4096;

fn fixtures_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("IAI_MCP_HDC_FIXTURES") {
        return PathBuf::from(dir);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/hdc")
}

fn py_baseline_ns(field: &str) -> f64 {
    let path = fixtures_dir().join("py_baseline.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read py_baseline.json ({}): {e}", path.display()));
    let json: serde_json::Value = serde_json::from_str(&text).expect("py_baseline.json parses");
    let ns = json
        .get(field)
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| panic!("py_baseline.json missing numeric field {field:?}"));
    assert!(
        ns > 0.0,
        "py_baseline.json field {field:?} must be positive"
    );
    ns
}

fn first_embedding() -> Vec<f32> {
    let raw =
        std::fs::read(fixtures_dir().join("proj_100_in.bin")).expect("proj_100_in.bin readable");
    raw.chunks_exact(4)
        .take(384)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn bound_hvs_4096() -> Vec<Vec<u8>> {
    (0..8u8)
        .map(|seed| {
            let mut hv = vec![0u8; D_4096 / 8];
            for (i, byte) in hv.iter_mut().enumerate() {
                *byte = (i as u8)
                    .wrapping_mul(31)
                    .wrapping_add(seed.wrapping_mul(97));
            }
            hv
        })
        .collect()
}

fn measure_ns<F: FnMut()>(iters: u64, mut f: F) -> f64 {
    for _ in 0..(iters / 10).max(1) {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    elapsed.as_secs_f64() / iters as f64 * 1e9
}

fn assert_speedup(name: &str, py_ns: f64, rust_ns: f64) -> f64 {
    let speedup = py_ns / rust_ns;
    println!(
        "[hdc speedup] {name}: python {py_ns:.1} ns/op / rust {rust_ns:.1} ns/op = {speedup:.1}x (gated >= {HDC_SPEEDUP_MIN:.0}x)"
    );
    assert!(
        meets_or_beats(speedup, HDC_SPEEDUP_MIN, false),
        "{name} speedup {speedup:.2}x is below the {HDC_SPEEDUP_MIN:.0}x floor \
         (python {py_ns:.1} ns/op, rust {rust_ns:.1} ns/op)"
    );
    speedup
}

fn report_only(name: &str, py_ns: f64, rust_ns: f64) -> f64 {
    let speedup = py_ns / rust_ns;
    println!(
        "[hdc speedup] {name}: python {py_ns:.1} ns/op / rust {rust_ns:.1} ns/op = {speedup:.2}x \
         (parity-only, numpy-backed in production — bandwidth-bound, NOT gated)"
    );
    speedup
}

fn hdc(c: &mut Criterion) {
    let emb = first_embedding();
    let bound = bound_hvs_4096();
    let (ha, hb) = (&bound[0], &bound[1]);

    c.bench_function("project", |b| {
        b.iter(|| black_box(project_impl(black_box(&emb)).unwrap()))
    });
    c.bench_function("bsc_bundle_vote", |b| {
        b.iter(|| black_box(bundle_impl(black_box(&bound), D_4096).unwrap()))
    });
    c.bench_function("bsc_hamming", |b| {
        b.iter(|| black_box(hamming_impl(black_box(ha), black_box(hb))))
    });

    let project_rust = measure_ns(20_000, || {
        black_box(project_impl(black_box(&emb)).unwrap());
    });
    let bundle_rust = measure_ns(200_000, || {
        black_box(bundle_impl(black_box(&bound), D_4096).unwrap());
    });
    let hamming_rust = measure_ns(2_000_000, || {
        black_box(hamming_impl(black_box(ha), black_box(hb)));
    });

    assert_speedup("hamming", py_baseline_ns("hamming_ns"), hamming_rust);
    assert_speedup(
        "bsc_bundle",
        py_baseline_ns("bsc_bundle_vote_ns"),
        bundle_rust,
    );

    report_only("project", py_baseline_ns("from_embedding_ns"), project_rust);
}

criterion_group!(benches, hdc);
criterion_main!(benches);

use std::collections::HashSet;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::distr::{Distribution, Uniform};
use rand::SeedableRng;
use rand_pcg::Pcg64;

pub(crate) fn gnm_random_graph_core(
    n: usize,
    m: usize,
    seed: u64,
) -> Result<(Vec<i64>, Vec<i64>), String> {
    if n == 0 {
        return Err("n must be >= 1 (G(n, m) is undefined for n=0)".to_string());
    }
    let max_edges = if n == 1 {
        0
    } else {
        n.checked_mul(n - 1)
            .ok_or_else(|| format!("n={n} overflows usize arithmetic"))?
            / 2
    };
    if m > max_edges {
        return Err(format!(
            "m={m} exceeds n*(n-1)/2={max_edges} for undirected G(n, m) with n={n}"
        ));
    }

    let mut u_list: Vec<i64> = Vec::with_capacity(m);
    let mut v_list: Vec<i64> = Vec::with_capacity(m);

    if m == 0 {
        return Ok((u_list, v_list));
    }

    if m == max_edges {
        for u in 0..n {
            for v in (u + 1)..n {
                u_list.push(u as i64);
                v_list.push(v as i64);
            }
        }
        return Ok((u_list, v_list));
    }

    let mut rng = Pcg64::seed_from_u64(seed);
    let between =
        Uniform::new(0, n).map_err(|e| format!("rand::distr::Uniform setup failed: {e}"))?;

    let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(m);
    while u_list.len() < m {
        let u = between.sample(&mut rng);
        let v = between.sample(&mut rng);
        if u == v {
            continue;
        }
        let canon = if u < v { (u, v) } else { (v, u) };
        if seen.insert(canon) {
            u_list.push(u as i64);
            v_list.push(v as i64);
        }
    }

    Ok((u_list, v_list))
}

#[pyfunction]
pub fn gnm_random_graph(
    py: Python<'_>,
    n: usize,
    m: usize,
    seed: u64,
) -> PyResult<(Vec<i64>, Vec<i64>)> {
    py.detach(|| gnm_random_graph_core(n, m, seed))
        .map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_n_zero() {
        let err = gnm_random_graph_core(0, 0, 42).unwrap_err();
        assert!(err.contains("n must be >= 1"), "got: {err}");
    }

    #[test]
    fn rejects_m_over_undirected_max() {
        let err = gnm_random_graph_core(5, 20, 42).unwrap_err();
        assert!(err.contains("exceeds n*(n-1)/2"), "got: {err}");
    }

    #[test]
    fn zero_edges_returns_empty() {
        let (u, v) = gnm_random_graph_core(10, 0, 42).unwrap();
        assert!(u.is_empty());
        assert!(v.is_empty());
    }

    #[test]
    fn complete_graph_fast_path() {
        let (u, v) = gnm_random_graph_core(5, 10, 42).unwrap();
        assert_eq!(u.len(), 10);
        assert_eq!(v.len(), 10);
        for (a, b) in u.iter().zip(v.iter()) {
            assert!(a < b, "complete-graph branch emitted ({a}, {b}) not u<v");
        }
    }

    #[test]
    fn edge_count_matches_m() {
        let (u, v) = gnm_random_graph_core(50, 60, 42).unwrap();
        assert_eq!(u.len(), 60);
        assert_eq!(v.len(), 60);
    }

    #[test]
    fn no_self_loops() {
        let (u, v) = gnm_random_graph_core(100, 200, 7).unwrap();
        for (a, b) in u.iter().zip(v.iter()) {
            assert_ne!(a, b, "self-loop ({a}, {b}) detected");
        }
    }

    #[test]
    fn no_duplicate_edges() {
        let (u, v) = gnm_random_graph_core(200, 400, 42).unwrap();
        let mut seen = HashSet::new();
        for (a, b) in u.iter().zip(v.iter()) {
            let canon = if a <= b { (*a, *b) } else { (*b, *a) };
            assert!(
                seen.insert(canon),
                "duplicate edge {canon:?} found in (u, v) output"
            );
        }
        assert_eq!(seen.len(), 400, "expected 400 unique edges");
    }

    #[test]
    fn deterministic_under_seed() {
        let a = gnm_random_graph_core(200, 400, 42).unwrap();
        let b = gnm_random_graph_core(200, 400, 42).unwrap();
        assert_eq!(
            a, b,
            "two calls with same seed must produce identical edge lists"
        );
    }

    #[test]
    fn node_range_valid() {
        let (u, v) = gnm_random_graph_core(200, 400, 42).unwrap();
        for (a, b) in u.iter().zip(v.iter()) {
            assert!((0..200).contains(&(*a as usize)), "u={a} outside [0, 200)");
            assert!((0..200).contains(&(*b as usize)), "v={b} outside [0, 200)");
        }
    }

    #[test]
    fn distinct_seeds_yield_distinct_outputs() {
        let a = gnm_random_graph_core(100, 200, 42).unwrap();
        let b = gnm_random_graph_core(100, 200, 43).unwrap();
        assert_ne!(a, b);
    }
}

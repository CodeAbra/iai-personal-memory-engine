use std::collections::{HashMap, HashSet, VecDeque};

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use rustworkx_core::connectivity::connected_components;
use rustworkx_core::petgraph::graphmap::UnGraphMap;
use rustworkx_core::shortest_path::distance_matrix;

const PARALLEL_THRESHOLD: usize = 50;

fn build_ungraph_from_csr(indptr: &[i64], indices: &[i64], n_nodes: usize) -> UnGraphMap<i64, ()> {
    let mut g: UnGraphMap<i64, ()> = UnGraphMap::with_capacity(n_nodes, indices.len() / 2);
    for u in 0..n_nodes {
        g.add_node(u as i64);
    }
    for u in 0..n_nodes {
        let start = indptr[u] as usize;
        let end = indptr[u + 1] as usize;
        for &v in &indices[start..end] {
            g.add_edge(u as i64, v, ());
        }
    }
    g
}

fn largest_connected_component_subgraph(graph: &UnGraphMap<i64, ()>) -> UnGraphMap<i64, ()> {
    let components = connected_components(graph);
    let largest = match components.iter().max_by_key(|c| {
        (
            c.len(),
            core::cmp::Reverse(c.iter().copied().min().unwrap_or(i64::MAX)),
        )
    }) {
        Some(c) => c,
        None => return UnGraphMap::new(),
    };
    let keep: HashSet<i64> = largest.iter().copied().collect();
    let mut sub: UnGraphMap<i64, ()> = UnGraphMap::with_capacity(keep.len(), keep.len());
    for &n in &keep {
        sub.add_node(n);
    }
    for (a, b, _) in graph.all_edges() {
        if keep.contains(&a) && keep.contains(&b) {
            sub.add_edge(a, b, ());
        }
    }
    sub
}

fn average_shortest_path_length_on_connected_subgraph(subgraph: &UnGraphMap<i64, ()>) -> f64 {
    let n = subgraph.node_count();
    if n <= 1 {
        return 0.0;
    }
    let dm = distance_matrix(subgraph, PARALLEL_THRESHOLD, false, f64::INFINITY);
    let mut sum: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let d = dm[(i, j)];
            if d.is_finite() {
                sum += d;
            }
        }
    }
    sum / ((n * (n - 1)) as f64)
}

#[pyfunction]
pub fn average_shortest_path_length(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i64>,
    indices: PyReadonlyArray1<i64>,
    n_nodes: usize,
) -> PyResult<f64> {
    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    crate::validate_csr(indptr_slice, indices_slice, n_nodes)?;

    let indptr_owned: Vec<i64> = indptr_slice.to_vec();
    let indices_owned: Vec<i64> = indices_slice.to_vec();

    let result = py.detach(move || {
        let graph = build_ungraph_from_csr(&indptr_owned, &indices_owned, n_nodes);
        let largest_cc = largest_connected_component_subgraph(&graph);
        average_shortest_path_length_on_connected_subgraph(&largest_cc)
    });

    Ok(result)
}

fn sampled_apsl_on_connected_subgraph(subgraph: &UnGraphMap<i64, ()>, n_sources: usize) -> f64 {
    let n = subgraph.node_count();
    if n <= 1 || n_sources == 0 {
        return 0.0;
    }
    let mut nodes: Vec<i64> = subgraph.nodes().collect();
    nodes.sort_unstable();
    let idx: HashMap<i64, usize> = nodes.iter().enumerate().map(|(i, &v)| (v, i)).collect();

    let k = n_sources.min(n);
    let mut total: f64 = 0.0;
    let mut pairs: u64 = 0;
    let mut dist: Vec<i32> = vec![-1; n];
    for s_i in 0..k {
        let source = nodes[s_i * n / k];
        dist.iter_mut().for_each(|d| *d = -1);
        let src_idx = idx[&source];
        dist[src_idx] = 0;
        let mut queue: VecDeque<i64> = VecDeque::new();
        queue.push_back(source);
        while let Some(u) = queue.pop_front() {
            let du = dist[idx[&u]];
            for v in subgraph.neighbors(u) {
                let vi = idx[&v];
                if dist[vi] < 0 {
                    dist[vi] = du + 1;
                    queue.push_back(v);
                }
            }
        }
        for (i, &d) in dist.iter().enumerate() {
            if i != src_idx && d > 0 {
                total += d as f64;
                pairs += 1;
            }
        }
    }
    if pairs == 0 {
        return 0.0;
    }
    total / pairs as f64
}

#[pyfunction]
pub fn average_shortest_path_length_sampled(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i64>,
    indices: PyReadonlyArray1<i64>,
    n_nodes: usize,
    n_sources: usize,
) -> PyResult<f64> {
    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    crate::validate_csr(indptr_slice, indices_slice, n_nodes)?;

    let indptr_owned: Vec<i64> = indptr_slice.to_vec();
    let indices_owned: Vec<i64> = indices_slice.to_vec();

    let result = py.detach(move || {
        let graph = build_ungraph_from_csr(&indptr_owned, &indices_owned, n_nodes);
        let largest_cc = largest_connected_component_subgraph(&graph);
        sampled_apsl_on_connected_subgraph(&largest_cc, n_sources)
    });

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn tie_break_picks_smallest_min_id_component() {
        let edges = [(0i64, 1i64), (1, 2), (3, 4), (4, 5), (3, 5)];
        for _ in 0..64 {
            let mut g: UnGraphMap<i64, ()> = UnGraphMap::new();
            for n in 0..6i64 {
                g.add_node(n);
            }
            for &(a, b) in &edges {
                g.add_edge(a, b, ());
            }
            let sub = largest_connected_component_subgraph(&g);
            assert!(sub.contains_node(0), "min-id component must win the tie");
            assert!(!sub.contains_node(3), "triangle must lose the tie");
            let apsl = average_shortest_path_length_on_connected_subgraph(&sub);
            assert!(
                approx(apsl, 4.0 / 3.0),
                "path-component APSL should be 4/3, got {apsl}"
            );
        }
    }

    #[test]
    fn triangle_apsl_is_unity() {
        let mut g: UnGraphMap<i64, ()> = UnGraphMap::new();
        for n in 0..3i64 {
            g.add_node(n);
        }
        g.add_edge(0, 1, ());
        g.add_edge(1, 2, ());
        g.add_edge(0, 2, ());
        let sub = largest_connected_component_subgraph(&g);
        let apsl = average_shortest_path_length_on_connected_subgraph(&sub);
        assert!(approx(apsl, 1.0));
    }

    #[test]
    fn sampled_with_all_sources_equals_exact() {
        let mut g: UnGraphMap<i64, ()> = UnGraphMap::new();
        for n in 0..6i64 {
            g.add_node(n);
        }
        for n in 0..5i64 {
            g.add_edge(n, n + 1, ());
        }
        let exact = average_shortest_path_length_on_connected_subgraph(&g);
        let sampled = sampled_apsl_on_connected_subgraph(&g, 6);
        assert!(approx(exact, sampled), "exact {exact} != sampled {sampled}");
        let oversampled = sampled_apsl_on_connected_subgraph(&g, 1000);
        assert!(approx(exact, oversampled));
    }

    #[test]
    fn sampled_is_deterministic_and_bounded() {
        let mut g: UnGraphMap<i64, ()> = UnGraphMap::new();
        for n in 0..40i64 {
            g.add_node(n);
        }
        for n in 0..39i64 {
            g.add_edge(n, n + 1, ());
        }
        g.add_edge(39, 0, ());
        let first = sampled_apsl_on_connected_subgraph(&g, 8);
        for _ in 0..16 {
            let again = sampled_apsl_on_connected_subgraph(&g, 8);
            assert!(approx(first, again), "sampled APSL not deterministic");
        }
        assert!(first > 1.0 && first < 40.0);
    }

    #[test]
    fn sampled_zero_sources_and_singleton_return_zero() {
        let mut g: UnGraphMap<i64, ()> = UnGraphMap::new();
        g.add_node(1);
        assert!(approx(sampled_apsl_on_connected_subgraph(&g, 4), 0.0));
        let mut g2: UnGraphMap<i64, ()> = UnGraphMap::new();
        g2.add_node(1);
        g2.add_node(2);
        g2.add_edge(1, 2, ());
        assert!(approx(sampled_apsl_on_connected_subgraph(&g2, 0), 0.0));
    }

    #[test]
    fn empty_and_singleton_return_zero() {
        let empty: UnGraphMap<i64, ()> = UnGraphMap::new();
        assert!(approx(
            average_shortest_path_length_on_connected_subgraph(&empty),
            0.0
        ));
        let mut single: UnGraphMap<i64, ()> = UnGraphMap::new();
        single.add_node(7);
        assert!(approx(
            average_shortest_path_length_on_connected_subgraph(&single),
            0.0
        ));
    }
}

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

#[inline]
fn neighbors_of<'a>(indptr: &[i64], indices: &'a [i64], u: usize) -> &'a [i64] {
    let start = indptr[u] as usize;
    let end = indptr[u + 1] as usize;
    &indices[start..end]
}

#[inline]
fn sorted_contains(slice: &[i64], target: i64) -> bool {
    slice.binary_search(&target).is_ok()
}

fn count_triangles_for_node(indptr: &[i64], indices: &[i64], u: usize) -> u64 {
    let nbrs_u = neighbors_of(indptr, indices, u);
    let d_u = nbrs_u.len();
    if d_u < 2 {
        return 0;
    }
    let mut count: u64 = 0;
    for i in 0..d_u {
        let v = nbrs_u[i];
        // Skip self-loops on u even if the CSR includes them: a (u, u) entry would
        // still produce a (v, w) pair with v == u, which is structurally not a triangle
        // and must not be counted.
        if v as usize == u {
            continue;
        }
        let nbrs_v = neighbors_of(indptr, indices, v as usize);
        for &w in nbrs_u.iter().skip(i + 1) {
            if w as usize == u {
                continue;
            }
            if sorted_contains(nbrs_v, w) {
                count += 1;
            }
        }
    }
    count
}

#[inline]
fn local_clustering_coefficient(t_u: u64, d_u: usize) -> f64 {
    if d_u < 2 {
        0.0
    } else {
        let denom = (d_u as u64) * ((d_u - 1) as u64);
        (2.0 * t_u as f64) / (denom as f64)
    }
}

fn compute_average_clustering(indptr: &[i64], indices: &[i64], n_nodes: usize) -> f64 {
    if n_nodes == 0 {
        return 0.0;
    }
    let mut total: f64 = 0.0;
    for u in 0..n_nodes {
        let d_u = (indptr[u + 1] - indptr[u]) as usize;
        let t_u = count_triangles_for_node(indptr, indices, u);
        total += local_clustering_coefficient(t_u, d_u);
    }
    total / (n_nodes as f64)
}

#[pyfunction]
pub fn average_clustering(
    py: Python<'_>,
    indptr: PyReadonlyArray1<'_, i64>,
    indices: PyReadonlyArray1<'_, i64>,
    n_nodes: usize,
) -> PyResult<f64> {
    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    crate::validate_csr(indptr_slice, indices_slice, n_nodes)?;

    // Copy to owned buffers BEFORE detach -- the closure must not hold Python-bound borrows
    // because the GIL is released for its duration.
    let indptr_owned: Vec<i64> = indptr_slice.to_vec();
    let indices_owned: Vec<i64> = indices_slice.to_vec();

    let result =
        py.detach(move || compute_average_clustering(&indptr_owned, &indices_owned, n_nodes));

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_csr(n: usize, edges: &[(usize, usize)]) -> (Vec<i64>, Vec<i64>) {
        let mut adj: Vec<Vec<i64>> = vec![Vec::new(); n];
        for &(u, v) in edges {
            if u == v {
                continue;
            }
            if !adj[u].contains(&(v as i64)) {
                adj[u].push(v as i64);
            }
            if !adj[v].contains(&(u as i64)) {
                adj[v].push(u as i64);
            }
        }
        for a in adj.iter_mut() {
            a.sort();
        }
        let mut indptr: Vec<i64> = vec![0; n + 1];
        let mut indices: Vec<i64> = Vec::new();
        for u in 0..n {
            indices.extend_from_slice(&adj[u]);
            indptr[u + 1] = indptr[u] + adj[u].len() as i64;
        }
        (indptr, indices)
    }

    #[test]
    fn k5_complete_graph_clusters_to_unity() {
        let n = 5;
        let mut edges = Vec::new();
        for u in 0..n {
            for v in (u + 1)..n {
                edges.push((u, v));
            }
        }
        let (indptr, indices) = build_csr(n, &edges);
        let c = compute_average_clustering(&indptr, &indices, n);
        assert_eq!(c, 1.0);
    }

    #[test]
    fn cycle_5_has_zero_clustering() {
        let n = 5;
        let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)];
        let (indptr, indices) = build_csr(n, &edges);
        let c = compute_average_clustering(&indptr, &indices, n);
        assert_eq!(c, 0.0);
    }

    #[test]
    fn empty_graph_returns_zero() {
        let indptr = vec![0i64];
        let indices: Vec<i64> = vec![];
        let c = compute_average_clustering(&indptr, &indices, 0);
        assert_eq!(c, 0.0);
    }

    #[test]
    fn disjoint_k3_pair_averages_to_unity() {
        let n = 6;
        let edges = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)];
        let (indptr, indices) = build_csr(n, &edges);
        let c = compute_average_clustering(&indptr, &indices, n);
        assert_eq!(c, 1.0);
    }

    #[test]
    fn star_with_isolate_clusters_to_zero() {
        let n = 6;
        let edges = [(0, 1), (0, 2), (0, 3), (0, 4)];
        let (indptr, indices) = build_csr(n, &edges);
        let c = compute_average_clustering(&indptr, &indices, n);
        assert_eq!(c, 0.0);
    }
}

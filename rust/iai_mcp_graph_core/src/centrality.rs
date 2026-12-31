use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use rustworkx_core::centrality::betweenness_centrality as rwx_bc;
use rustworkx_core::petgraph::graph::UnGraph;

use crate::error::GraphError;

const PARALLEL_THRESHOLD: usize = 50;

fn build_graph_from_csr(
    indptr: &[i64],
    indices: &[i64],
    n_nodes: usize,
) -> Result<UnGraph<(), ()>, GraphError> {
    if indptr.len() != n_nodes + 1 {
        return Err(GraphError::InvalidNodeId(format!(
            "indptr length {} != n_nodes + 1 ({})",
            indptr.len(),
            n_nodes + 1
        )));
    }

    let mut g: UnGraph<(), ()> = UnGraph::<(), ()>::with_capacity(n_nodes, indices.len() / 2);
    let mut node_ids = Vec::with_capacity(n_nodes);
    for _ in 0..n_nodes {
        node_ids.push(g.add_node(()));
    }

    for u in 0..n_nodes {
        let start = indptr[u] as usize;
        let end = indptr[u + 1] as usize;
        for k in start..end {
            let v_raw = indices[k];
            if v_raw < 0 {
                return Err(GraphError::InvalidNodeId(format!(
                    "indices[{k}] = {v_raw} is negative"
                )));
            }
            let v = v_raw as usize;
            if v >= n_nodes {
                return Err(GraphError::InvalidNodeId(format!(
                    "indices[{k}] = {v} >= n_nodes ({n_nodes})"
                )));
            }
            if u <= v {
                g.add_edge(node_ids[u], node_ids[v], ());
            }
        }
    }

    Ok(g)
}

#[pyfunction]
#[pyo3(signature = (indptr, indices, n_nodes, normalized=true))]
pub fn betweenness_centrality(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i64>,
    indices: PyReadonlyArray1<i64>,
    n_nodes: usize,
    normalized: bool,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<i64>>)> {
    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;

    if indptr_slice.len() != n_nodes + 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "indptr length {} does not match n_nodes + 1 = {}",
            indptr_slice.len(),
            n_nodes + 1
        )));
    }

    let indptr_owned: Vec<i64> = indptr_slice.to_vec();
    let indices_owned: Vec<i64> = indices_slice.to_vec();

    let centrality_vec = py.detach(move || -> Result<Vec<f64>, GraphError> {
        let graph = build_graph_from_csr(&indptr_owned, &indices_owned, n_nodes)?;
        let raw: Vec<Option<f64>> = rwx_bc(&graph, false, normalized, PARALLEL_THRESHOLD);
        Ok(raw.into_iter().map(|opt| opt.unwrap_or(0.0)).collect())
    })?;

    let node_indices_vec: Vec<i64> = (0..n_nodes as i64).collect();

    let centrality_py: Py<PyArray1<f64>> = centrality_vec.into_pyarray(py).unbind();
    let node_indices_py: Py<PyArray1<i64>> = node_indices_vec.into_pyarray(py).unbind();

    Ok((centrality_py, node_indices_py))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_graph_rejects_indptr_length_mismatch() {
        let indptr = vec![0_i64, 1, 2];
        let indices = vec![1_i64, 0];
        let err = build_graph_from_csr(&indptr, &indices, 5).unwrap_err();
        match err {
            GraphError::InvalidNodeId(msg) => assert!(msg.contains("indptr length")),
            other => panic!("expected InvalidNodeId, got {other:?}"),
        }
    }

    #[test]
    fn build_graph_rejects_out_of_range_neighbour() {
        let indptr = vec![0_i64, 1, 1];
        let indices = vec![99_i64];
        let err = build_graph_from_csr(&indptr, &indices, 2).unwrap_err();
        match err {
            GraphError::InvalidNodeId(msg) => assert!(msg.contains("99")),
            other => panic!("expected InvalidNodeId, got {other:?}"),
        }
    }

    #[test]
    fn star_graph_hub_dominates_leaves() {
        let indptr = vec![0_i64, 4, 5, 6, 7, 8];
        let indices = vec![1_i64, 2, 3, 4, 0, 0, 0, 0];
        let g = build_graph_from_csr(&indptr, &indices, 5).unwrap();
        let bc: Vec<Option<f64>> = rwx_bc(&g, false, true, PARALLEL_THRESHOLD);
        let hub = bc[0].unwrap();
        for leaf_idx in 1..5 {
            let leaf = bc[leaf_idx].unwrap();
            assert!(
                hub > leaf,
                "hub centrality ({hub}) should beat leaf {leaf_idx} ({leaf})"
            );
        }
    }

    #[test]
    fn empty_graph_returns_empty_vec() {
        let indptr = vec![0_i64];
        let indices: Vec<i64> = vec![];
        let g = build_graph_from_csr(&indptr, &indices, 0).unwrap();
        let bc: Vec<Option<f64>> = rwx_bc(&g, false, true, PARALLEL_THRESHOLD);
        assert!(bc.is_empty(), "empty graph should yield empty centrality");
    }

    #[test]
    fn isolated_nodes_unwrap_to_zero() {
        let indptr = vec![0_i64, 0, 0, 0];
        let indices: Vec<i64> = vec![];
        let g = build_graph_from_csr(&indptr, &indices, 3).unwrap();
        let bc: Vec<Option<f64>> = rwx_bc(&g, false, true, PARALLEL_THRESHOLD);
        assert_eq!(bc.len(), 3);
        for (i, c) in bc.iter().enumerate() {
            assert_eq!(c.unwrap_or(-1.0), 0.0, "node {i} should be 0.0");
        }
    }
}

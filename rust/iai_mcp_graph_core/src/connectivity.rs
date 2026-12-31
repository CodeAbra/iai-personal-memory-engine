use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustworkx_core::connectivity::connected_components as rwx_cc;
use rustworkx_core::petgraph::graph::{NodeIndex, UnGraph};

use crate::error::GraphError;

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

    let mut g = UnGraph::<(), ()>::with_capacity(n_nodes, indices.len() / 2);
    let mut node_ids = Vec::with_capacity(n_nodes);
    for _ in 0..n_nodes {
        node_ids.push(g.add_node(()));
    }

    for u in 0..n_nodes {
        let start = *indptr
            .get(u)
            .ok_or_else(|| GraphError::InvalidNodeId(format!("indptr[{u}] out of range")))?
            as usize;
        let end = *indptr
            .get(u + 1)
            .ok_or_else(|| GraphError::InvalidNodeId(format!("indptr[{}] out of range", u + 1)))?
            as usize;

        for k in start..end {
            let v_raw = *indices
                .get(k)
                .ok_or_else(|| GraphError::InvalidNodeId(format!("indices[{k}] out of range")))?;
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
pub fn connected_components(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i64>,
    indices: PyReadonlyArray1<i64>,
    n_nodes: usize,
) -> PyResult<Vec<Vec<i64>>> {
    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;

    let result = py.detach(|| -> Result<Vec<Vec<i64>>, GraphError> {
        let g = build_graph_from_csr(indptr_slice, indices_slice, n_nodes)?;
        let components = rwx_cc(&g);
        let mut out: Vec<Vec<i64>> = components
            .into_iter()
            .map(|set| {
                let mut ids: Vec<i64> = set
                    .into_iter()
                    .map(|nid: NodeIndex| nid.index() as i64)
                    .collect();
                ids.sort_unstable();
                ids
            })
            .collect();
        out.sort_unstable_by_key(|comp| comp.first().copied().unwrap_or(i64::MAX));
        Ok(out)
    })?;

    Ok(result)
}

#[pyfunction]
pub fn is_connected(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i64>,
    indices: PyReadonlyArray1<i64>,
    n_nodes: usize,
) -> PyResult<bool> {
    if n_nodes == 0 {
        return Err(PyValueError::new_err(
            "Connectivity is undefined for the null graph.",
        ));
    }

    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;

    let result = py.detach(|| -> Result<bool, GraphError> {
        let g = build_graph_from_csr(indptr_slice, indices_slice, n_nodes)?;
        Ok(rwx_cc(&g).len() == 1)
    })?;

    Ok(result)
}

#[pyfunction]
pub fn selfloop_edges(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i64>,
    indices: PyReadonlyArray1<i64>,
    n_nodes: usize,
) -> PyResult<Vec<(i64, i64)>> {
    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;

    let result = py.detach(|| -> Result<Vec<(i64, i64)>, GraphError> {
        if indptr_slice.len() != n_nodes + 1 {
            return Err(GraphError::InvalidNodeId(format!(
                "indptr length {} != n_nodes + 1 ({})",
                indptr_slice.len(),
                n_nodes + 1
            )));
        }
        let mut loops: Vec<(i64, i64)> = Vec::new();
        for u in 0..n_nodes {
            let start = indptr_slice[u] as usize;
            let end = indptr_slice[u + 1] as usize;
            let u_i64 = u as i64;
            if (start..end).any(|k| indices_slice.get(k).copied() == Some(u_i64)) {
                loops.push((u_i64, u_i64));
            }
        }
        Ok(loops)
    })?;

    Ok(result)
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
    fn three_node_path_is_single_component() {
        let indptr = vec![0_i64, 1, 3, 4];
        let indices = vec![1_i64, 0, 2, 1];
        let g = build_graph_from_csr(&indptr, &indices, 3).unwrap();
        let components = rwx_cc(&g);
        assert_eq!(components.len(), 1);
        assert_eq!(components[0].len(), 3);
    }

    #[test]
    fn disjoint_pair_is_two_components() {
        let indptr = vec![0_i64, 1, 2, 3, 4];
        let indices = vec![1_i64, 0, 3, 2];
        let g = build_graph_from_csr(&indptr, &indices, 4).unwrap();
        assert_eq!(rwx_cc(&g).len(), 2);
    }
}

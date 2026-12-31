pub mod centrality;
pub mod clustering;
pub mod connectivity;
pub mod error;
pub mod generators;
pub mod shortest;

use pyo3::prelude::*;

use crate::error::GraphError;

pub fn validate_csr(indptr: &[i64], indices: &[i64], n_nodes: usize) -> Result<(), GraphError> {
    if indptr.len() != n_nodes + 1 {
        return Err(GraphError::InvalidNodeId(format!(
            "indptr length {} != n_nodes + 1 = {}",
            indptr.len(),
            n_nodes + 1
        )));
    }
    let mut prev: i64 = 0;
    for (i, &p) in indptr.iter().enumerate() {
        if p < prev {
            return Err(GraphError::InvalidNodeId(format!(
                "indptr not monotonic at {i}: {p} < {prev}"
            )));
        }
        prev = p;
    }
    if indptr[n_nodes] as usize != indices.len() {
        return Err(GraphError::InvalidNodeId(format!(
            "indptr tail {} != indices length {}",
            indptr[n_nodes],
            indices.len()
        )));
    }
    for (k, &v) in indices.iter().enumerate() {
        if v < 0 || v as usize >= n_nodes {
            return Err(GraphError::InvalidNodeId(format!(
                "indices[{k}] = {v} out of range [0, {n_nodes})"
            )));
        }
    }
    Ok(())
}

#[cfg_attr(feature = "stubgen", pyo3_stub_gen::derive::gen_stub_pyfunction(module = "iai_mcp_native.graph"))]
#[pyfunction]
pub fn answer() -> i64 {
    42
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(answer, m)?)?;
    m.add_function(wrap_pyfunction!(centrality::betweenness_centrality, m)?)?;
    m.add_function(wrap_pyfunction!(clustering::average_clustering, m)?)?;
    m.add_function(wrap_pyfunction!(connectivity::connected_components, m)?)?;
    m.add_function(wrap_pyfunction!(connectivity::is_connected, m)?)?;
    m.add_function(wrap_pyfunction!(connectivity::selfloop_edges, m)?)?;
    m.add_function(wrap_pyfunction!(generators::gnm_random_graph, m)?)?;
    m.add_function(wrap_pyfunction!(shortest::average_shortest_path_length, m)?)?;
    m.add_function(wrap_pyfunction!(
        shortest::average_shortest_path_length_sampled,
        m
    )?)?;
    Ok(())
}

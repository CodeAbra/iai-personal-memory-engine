mod ast_compaction;
mod ast_index;
mod ast_segment;
mod bm25;
mod compaction;
pub mod daemon;
pub mod exec;
mod exact_scan;
mod fusion;
mod index;
mod postings;
mod segment;
mod segmentset;
pub mod session;
mod snippet;
mod symbol_compaction;
mod symbol_index;
mod symbol_scan;
mod symbol_segment;
mod termstats;
mod tokenize;
mod vec_index;
mod xref_compaction;
mod xref_index;
mod xref_scan;
mod xref_segment;

#[cfg(feature = "extension-module")]
use std::path::PathBuf;

#[cfg(feature = "extension-module")]
use pyo3::exceptions::PyRuntimeError;
#[cfg(feature = "extension-module")]
use pyo3::prelude::*;

#[cfg(feature = "extension-module")]
#[pyfunction]
fn index_paths(store_root: String, paths: Vec<String>) -> PyResult<()> {
    let store_root = PathBuf::from(store_root);
    let paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    index::append_batch(&store_root, &paths).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn search(store_root: String, query: String, k: usize) -> PyResult<Vec<(String, f64)>> {
    let store_root = PathBuf::from(store_root);
    index::search(&store_root, &query, k).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn manifest_stats(store_root: String) -> PyResult<(u64, u64)> {
    let store_root = PathBuf::from(store_root);
    index::manifest_stats(&store_root).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn search_with_scope(store_root: String, query: String, k: usize) -> PyResult<(Vec<(String, f64)>, u64, u64)> {
    let store_root = PathBuf::from(store_root);
    index::search_with_scope(&store_root, &query, k).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn index_symbols(store_root: String, paths: Vec<String>) -> PyResult<()> {
    let store_root = PathBuf::from(store_root);
    let paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    symbol_index::append_batch(&store_root, &paths)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn search_symbol(store_root: String, query: String, k: usize) -> PyResult<Vec<(String, f64)>> {
    let store_root = PathBuf::from(store_root);
    symbol_index::search(&store_root, &query, k)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn symbol_manifest_stats(store_root: String) -> PyResult<(u64, u64)> {
    let store_root = PathBuf::from(store_root);
    symbol_index::manifest_stats(&store_root).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn search_symbol_with_scope(store_root: String, query: String, k: usize) -> PyResult<(Vec<(String, f64)>, u64, u64)> {
    let store_root = PathBuf::from(store_root);
    symbol_index::search_with_scope(&store_root, &query, k)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn index_both(store_root: String, symbol_store_root: String, paths: Vec<String>) -> PyResult<()> {
    let store_root_path = PathBuf::from(store_root);
    let symbol_store_root_path = PathBuf::from(symbol_store_root);
    let paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    index::append_batch(&store_root_path, &paths)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    symbol_index::append_batch(&symbol_store_root_path, &paths)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(())
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn index_all(
    store_root: String,
    symbol_store_root: String,
    xref_store_root: String,
    paths: Vec<String>,
) -> PyResult<()> {
    let store_root_path = PathBuf::from(store_root);
    let symbol_store_root_path = PathBuf::from(symbol_store_root);
    let xref_store_root_path = PathBuf::from(xref_store_root);
    let paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    index::append_batch(&store_root_path, &paths)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    symbol_index::append_batch(&symbol_store_root_path, &paths)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    xref_index::append_batch(&xref_store_root_path, &paths)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(())
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn index_xref(store_root: String, paths: Vec<String>) -> PyResult<()> {
    let store_root = PathBuf::from(store_root);
    let paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    xref_index::append_batch(&store_root, &paths)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn search_xref(
    store_root: String,
    xref_store_root: String,
    query: String,
    k: usize,
) -> PyResult<Vec<(String, f64)>> {
    let store_root = PathBuf::from(store_root);
    let xref_store_root = PathBuf::from(xref_store_root);
    xref_index::search(&store_root, &xref_store_root, &query, k)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
fn xref_kind_label(kind: xref_scan::XrefKind) -> &'static str {
    match kind {
        xref_scan::XrefKind::Import => "import",
        xref_scan::XrefKind::Call => "call",
        xref_scan::XrefKind::Unresolved => "unresolved",
    }
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn definitions_for_reference(
    xref_store_root: String,
    name: String,
) -> PyResult<Vec<(String, Option<String>, String)>> {
    let xref_store_root = PathBuf::from(xref_store_root);
    xref_index::definitions_for_reference(&xref_store_root, &name)
        .map(|rows| {
            rows.into_iter()
                .map(|(from_path, to_path, kind)| {
                    (from_path, to_path, xref_kind_label(kind).to_string())
                })
                .collect()
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn scan_literal(
    store_root: String,
    literal: String,
) -> PyResult<(Vec<(String, u32)>, u64, u64, u64, u64, u64)> {
    let store_root = PathBuf::from(store_root);
    let result =
        exact_scan::scan(&store_root, &literal).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok((
        result.hits,
        result.files_scanned,
        result.files_unreadable,
        result.files_truncated,
        result.n_files,
        result.generation,
    ))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn literal_scan_read_cap_bytes() -> u64 {
    snippet::MAX_SNIPPET_READ_BYTES
}

#[cfg(feature = "extension-module")]
#[derive(serde::Deserialize)]
struct AstFactsInput {
    files: Vec<ast_segment::FileFacts>,
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn index_ast_facts(store_root: String, facts_json: String) -> PyResult<()> {
    let root = PathBuf::from(store_root);
    let input: AstFactsInput =
        serde_json::from_str(&facts_json).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    ast_index::append_batch(&root, input.files).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn stale_paths(ast_store_root: String, paths: Vec<String>) -> PyResult<Vec<String>> {
    let root = PathBuf::from(ast_store_root);
    ast_index::stale_paths(&root, &paths).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn ast_manifest_stats(ast_store_root: String) -> PyResult<(u64, u64)> {
    let root = PathBuf::from(ast_store_root);
    ast_index::manifest_stats(&root).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn goto_definition(
    ast_store_root: String,
    name: String,
    from_path: String,
) -> PyResult<(String, Option<String>, Option<u32>)> {
    let root = PathBuf::from(ast_store_root);
    let status = ast_index::goto_definition(&root, &name, &from_path)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(match status {
        ast_index::GotoStatus::Resolved { path, line } => {
            ("resolved".to_string(), Some(path), Some(line))
        }
        ast_index::GotoStatus::Unresolved => ("unresolved".to_string(), None, None),
        ast_index::GotoStatus::NotIndexed => ("not_indexed".to_string(), None, None),
        ast_index::GotoStatus::ParseError => ("parse_error".to_string(), None, None),
    })
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn find_references(
    ast_store_root: String,
    name: String,
    def_path: String,
) -> PyResult<(String, Vec<(String, String)>)> {
    let root = PathBuf::from(ast_store_root);
    let status = ast_index::find_references(&root, &name, &def_path)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(match status {
        ast_index::FindReferencesStatus::Hits(rows) => (
            "hits".to_string(),
            rows.into_iter()
                .map(|r| {
                    let row_status = match r.status {
                        ast_index::RefRowStatus::Resolved => "resolved",
                        ast_index::RefRowStatus::Unresolved => "unresolved",
                    };
                    (r.path, row_status.to_string())
                })
                .collect(),
        ),
        ast_index::FindReferencesStatus::NoReferences => ("no_references".to_string(), Vec::new()),
        ast_index::FindReferencesStatus::NotIndexed => ("not_indexed".to_string(), Vec::new()),
        ast_index::FindReferencesStatus::ParseError => ("parse_error".to_string(), Vec::new()),
    })
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn session_capture(store_root: String, hook_json: String) -> PyResult<()> {
    let root = PathBuf::from(store_root);
    let input: session::extract::HookInput =
        serde_json::from_str(&hook_json).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    if let Some(event) = session::extract::classify(&input) {
        let session_id = event.session_id.clone();
        session::store::append_event(&root, &session_id, &event)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    }
    Ok(())
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (store_root, session_id, substring=None, category=None, since=None, until=None))]
fn session_query(
    store_root: String,
    session_id: String,
    substring: Option<String>,
    category: Option<String>,
    since: Option<String>,
    until: Option<String>,
) -> PyResult<Vec<String>> {
    let root = PathBuf::from(store_root);
    let filter = session::store::QueryFilter {
        substring: substring.as_deref(),
        category: category.as_deref(),
        since: since.as_deref(),
        until: until.as_deref(),
    };
    let events = session::store::query_events(&root, &session_id, filter)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    events
        .iter()
        .map(|e| serde_json::to_string(e).map_err(|e| PyRuntimeError::new_err(e.to_string())))
        .collect()
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn session_snapshot(store_root: String, session_id: String) -> PyResult<String> {
    let root = PathBuf::from(store_root);
    let events = session::store::load_all(&root, &session_id)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(session::snapshot::build_snapshot(&events))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn session_snapshot_from_events(events_json: String) -> PyResult<String> {
    let events: Vec<session::SessionEvent> =
        serde_json::from_str(&events_json).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(session::snapshot::build_snapshot(&events))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn index_vectors(
    store_root: String,
    vectors: Vec<Vec<f32>>,
    paths: Vec<String>,
    truncated_flags: Vec<bool>,
) -> PyResult<()> {
    let store_root = PathBuf::from(store_root);
    vec_index::index_vectors(&store_root, &vectors, &paths, &truncated_flags)
        .map_err(PyRuntimeError::new_err)
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn search_vector(
    store_root: String,
    query_vector: Vec<f32>,
    k: usize,
) -> PyResult<Vec<(String, f64)>> {
    let store_root = PathBuf::from(store_root);
    vec_index::search_vector(&store_root, &query_vector, k).map_err(PyRuntimeError::new_err)
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn extract_snippet(
    path: String,
    query: String,
    line_cap: usize,
) -> PyResult<(usize, usize, String, usize)> {
    snippet::extract_snippet(&path, &query, line_cap)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn rrf_merge(lanes: Vec<Vec<String>>) -> Vec<(String, f64)> {
    fusion::rrf_merge(&lanes)
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (base_fused, threshold=None))]
fn gate_is_weak(base_fused: Vec<(String, f64)>, threshold: Option<f64>) -> bool {
    fusion::gate_is_weak(&base_fused, threshold)
}

#[cfg(feature = "extension-module")]
#[pymodule]
fn iai_mcp_tools_core(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(index_paths, m)?)?;
    m.add_function(wrap_pyfunction!(search, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_stats, m)?)?;
    m.add_function(wrap_pyfunction!(search_with_scope, m)?)?;
    m.add_function(wrap_pyfunction!(index_symbols, m)?)?;
    m.add_function(wrap_pyfunction!(search_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(symbol_manifest_stats, m)?)?;
    m.add_function(wrap_pyfunction!(search_symbol_with_scope, m)?)?;
    m.add_function(wrap_pyfunction!(index_both, m)?)?;
    m.add_function(wrap_pyfunction!(index_all, m)?)?;
    m.add_function(wrap_pyfunction!(index_xref, m)?)?;
    m.add_function(wrap_pyfunction!(search_xref, m)?)?;
    m.add_function(wrap_pyfunction!(definitions_for_reference, m)?)?;
    m.add_function(wrap_pyfunction!(index_ast_facts, m)?)?;
    m.add_function(wrap_pyfunction!(stale_paths, m)?)?;
    m.add_function(wrap_pyfunction!(ast_manifest_stats, m)?)?;
    m.add_function(wrap_pyfunction!(goto_definition, m)?)?;
    m.add_function(wrap_pyfunction!(find_references, m)?)?;
    m.add_function(wrap_pyfunction!(scan_literal, m)?)?;
    m.add_function(wrap_pyfunction!(literal_scan_read_cap_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(session_capture, m)?)?;
    m.add_function(wrap_pyfunction!(session_query, m)?)?;
    m.add_function(wrap_pyfunction!(session_snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(session_snapshot_from_events, m)?)?;
    m.add_function(wrap_pyfunction!(index_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(search_vector, m)?)?;
    m.add_function(wrap_pyfunction!(extract_snippet, m)?)?;
    m.add_function(wrap_pyfunction!(rrf_merge, m)?)?;
    m.add_function(wrap_pyfunction!(gate_is_weak, m)?)?;
    Ok(())
}

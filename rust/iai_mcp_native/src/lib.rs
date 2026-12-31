use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pymodule]
fn iai_mcp_native(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    let embed = PyModule::new(py, "iai_mcp_native.embed")?;
    iai_mcp_embed_core::register(py, &embed)?;
    m.add("embed", &embed)?;

    let graph = PyModule::new(py, "iai_mcp_native.graph")?;
    iai_mcp_graph_core::register(py, &graph)?;
    m.add("graph", &graph)?;

    let vec = PyModule::new(py, "iai_mcp_native.vec")?;
    iai_mcp_vec_core::register(py, &vec)?;
    m.add("vec", &vec)?;

    let hd = PyModule::new(py, "iai_mcp_native.hd")?;
    lilli_hd::register(py, &hd)?;
    m.add("hd", &hd)?;

    let store = PyModule::new(py, "iai_mcp_native.store")?;
    lillibrain::register(py, &store)?;
    m.add("store", &store)?;

    let engine = PyModule::new(py, "iai_mcp_native.engine")?;
    lilliengine::register(py, &engine)?;
    m.add("engine", &engine)?;

    let rank = PyModule::new(py, "iai_mcp_native.rank")?;
    iai_mcp_rank_core::register(py, &rank)?;
    m.add("rank", &rank)?;

    let sys_modules: Bound<'_, PyDict> = py.import("sys")?.getattr("modules")?.cast_into()?;
    sys_modules.set_item("iai_mcp_native.embed", &embed)?;
    sys_modules.set_item("iai_mcp_native.graph", &graph)?;
    sys_modules.set_item("iai_mcp_native.vec", &vec)?;
    sys_modules.set_item("iai_mcp_native.hd", &hd)?;
    sys_modules.set_item("iai_mcp_native.store", &store)?;
    sys_modules.set_item("iai_mcp_native.engine", &engine)?;
    sys_modules.set_item("iai_mcp_native.rank", &rank)?;

    Ok(())
}

#[cfg(feature = "stubgen")]
pub fn stub_info_staged() -> pyo3_stub_gen::Result<pyo3_stub_gen::StubInfo> {
    pyo3_stub_gen::StubInfo::from_project_root(
        "iai_mcp_native".to_string(),
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stubs"),
        true,
        pyo3_stub_gen::StubGenConfig::default(),
    )
}

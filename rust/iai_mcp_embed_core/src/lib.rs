#[cfg(feature = "accelerate")]
extern crate accelerate_src;

pub mod bert;
pub mod error;

use pyo3::prelude::*;

use crate::bert::BertEmbedder;

#[cfg_attr(feature = "stubgen", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[pyclass(module = "iai_mcp_native.embed")]
pub struct Embedder {
    inner: BertEmbedder,
}

#[cfg_attr(feature = "stubgen", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl Embedder {
    #[new]
    #[pyo3(signature = (model_id=None, revision=None, pool=None))]
    fn py_new(
        py: Python<'_>,
        model_id: Option<String>,
        revision: Option<String>,
        pool: Option<String>,
    ) -> PyResult<Self> {
        let pooling = pool
            .as_deref()
            .map(bert::Pooling::parse)
            .transpose()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let inner = py
            .detach(|| BertEmbedder::load_with(model_id.as_deref(), revision.as_deref(), pooling))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn encode(&self, py: Python<'_>, text: &str) -> PyResult<Vec<f32>> {
        py.detach(|| self.inner.encode(text))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Embedder>()?;
    Ok(())
}

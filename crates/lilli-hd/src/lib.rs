pub mod bsc;
pub mod codebook;
pub mod errors;
pub mod fhrr;
pub mod projection;
pub mod sparse;

use pyo3::prelude::*;

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(projection::project, m)?)?;

    m.add_function(wrap_pyfunction!(bsc::bind, m)?)?;
    m.add_function(wrap_pyfunction!(bsc::bundle, m)?)?;
    m.add_function(wrap_pyfunction!(bsc::permute, m)?)?;
    m.add_function(wrap_pyfunction!(bsc::hamming, m)?)?;
    m.add_function(wrap_pyfunction!(bsc::cosine_packed, m)?)?;

    m.add_function(wrap_pyfunction!(fhrr::bind, m)?)?;
    m.add_function(wrap_pyfunction!(fhrr::unbind, m)?)?;
    m.add_function(wrap_pyfunction!(fhrr::bundle, m)?)?;
    m.add_function(wrap_pyfunction!(fhrr::permute, m)?)?;
    m.add_function(wrap_pyfunction!(fhrr::similarity, m)?)?;

    m.add_function(wrap_pyfunction!(sparse::bind, m)?)?;
    m.add_function(wrap_pyfunction!(sparse::unbind, m)?)?;
    m.add_function(wrap_pyfunction!(sparse::bundle, m)?)?;
    m.add_function(wrap_pyfunction!(sparse::permute, m)?)?;
    m.add_function(wrap_pyfunction!(sparse::similarity, m)?)?;
    Ok(())
}

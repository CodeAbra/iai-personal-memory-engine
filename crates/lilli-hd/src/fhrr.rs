use std::f64::consts::TAU;

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::errors::HvError;

pub const FHRR_DIM: usize = 10000;

pub fn bind_impl(a: &[u8], b: &[u8]) -> Result<Vec<u8>, HvError> {
    if a.len() != b.len() {
        return Err(HvError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    Ok(a.iter().zip(b).map(|(x, y)| x.wrapping_add(*y)).collect())
}

pub fn unbind_impl(bound: &[u8], key: &[u8]) -> Result<Vec<u8>, HvError> {
    if bound.len() != key.len() {
        return Err(HvError::LengthMismatch {
            left: bound.len(),
            right: key.len(),
        });
    }
    Ok(bound
        .iter()
        .zip(key)
        .map(|(x, y)| x.wrapping_sub(*y))
        .collect())
}

pub fn bundle_impl(hvs: &[Vec<u8>]) -> Result<Vec<u8>, HvError> {
    if hvs.is_empty() {
        return Ok(vec![0u8; FHRR_DIM]);
    }
    for hv in hvs {
        if hv.len() != FHRR_DIM {
            return Err(HvError::Length {
                expected: FHRR_DIM,
                actual: hv.len(),
            });
        }
    }
    if hvs.len() == 1 {
        return Ok(hvs[0].clone());
    }
    let d = hvs[0].len();
    let mut out = vec![0u8; d];
    for j in 0..d {
        let mut c = 0f64;
        let mut s = 0f64;
        for hv in hvs {
            let radians = (hv[j] as f64 / 256.0) * TAU;
            c += radians.cos();
            s += radians.sin();
        }
        let mean = s.atan2(c).rem_euclid(TAU);
        let q = ((mean / TAU * 256.0) as i32) & 0xFF;
        out[j] = q as u8;
    }
    Ok(out)
}

pub fn permute_impl(hv: &[u8], shift: i64) -> Vec<u8> {
    let n = hv.len();
    if n == 0 {
        return Vec::new();
    }
    let n_i = n as i64;
    let s = ((shift % n_i) + n_i) % n_i;
    let mut out = vec![0u8; n];
    for i in 0..n {
        let src = ((i as i64 - s) % n_i + n_i) % n_i;
        out[i] = hv[src as usize];
    }
    out
}

pub fn similarity_impl(a: &[u8], b: &[u8]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut acc = 0f64;
    for (x, y) in a.iter().zip(b) {
        let ar = (*x as f64 / 256.0) * TAU;
        let br = (*y as f64 / 256.0) * TAU;
        acc += (ar - br).cos();
    }
    acc / a.len() as f64
}

#[pyfunction]
#[pyo3(name = "fhrr_bind")]
pub fn bind<'py>(py: Python<'py>, a: &[u8], b: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let out = bind_impl(a, b)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(name = "fhrr_unbind")]
pub fn unbind<'py>(py: Python<'py>, bound: &[u8], key: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let out = unbind_impl(bound, key)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(name = "fhrr_bundle")]
pub fn bundle<'py>(
    py: Python<'py>,
    hvs: &Bound<'py, pyo3::types::PyList>,
) -> PyResult<Bound<'py, PyBytes>> {
    let mats: Vec<Vec<u8>> = hvs
        .iter()
        .map(|item| item.extract::<Vec<u8>>())
        .collect::<PyResult<_>>()?;
    let out = py.detach(|| bundle_impl(&mats))?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(name = "fhrr_permute")]
pub fn permute<'py>(py: Python<'py>, hv: &[u8], shift: i64) -> PyResult<Bound<'py, PyBytes>> {
    let out = permute_impl(hv, shift);
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(name = "fhrr_similarity")]
pub fn similarity(a: &[u8], b: &[u8]) -> f64 {
    similarity_impl(a, b)
}

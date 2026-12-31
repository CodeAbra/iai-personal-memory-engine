use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};

use crate::errors::HvError;

pub fn unpack_bits_msb(hv: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(hv.len() * 8);
    for &byte in hv {
        for shift in (0..8).rev() {
            out.push((byte >> shift) & 1);
        }
    }
    out
}

pub fn pack_bits_msb(bits: &[u8]) -> Vec<u8> {
    let n_bytes = bits.len().div_ceil(8);
    let mut out = vec![0u8; n_bytes];
    for (i, &bit) in bits.iter().enumerate() {
        if bit & 1 != 0 {
            out[i / 8] |= 1 << (7 - (i % 8));
        }
    }
    out
}

pub fn bind_impl(a: &[u8], b: &[u8]) -> Result<Vec<u8>, HvError> {
    if a.len() != b.len() {
        return Err(HvError::LengthMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    Ok(a.iter().zip(b).map(|(x, y)| x ^ y).collect())
}

pub fn bundle_impl(bound_hvs: &[Vec<u8>], d: usize) -> Result<Vec<u8>, HvError> {
    if d % 8 != 0 {
        return Err(HvError::Length {
            expected: d.next_multiple_of(8),
            actual: d,
        });
    }
    let n_bytes = d / 8;
    for hv in bound_hvs {
        if hv.len() != n_bytes {
            return Err(HvError::Length {
                expected: n_bytes,
                actual: hv.len(),
            });
        }
    }
    if bound_hvs.is_empty() {
        return Ok(vec![0u8; n_bytes]);
    }
    let n = bound_hvs.len() as u32;
    let n_words = n_bytes / 8;
    let tail_bytes = n_bytes % 8;
    let mut out = vec![0u8; n_bytes];

    let bit_width = (u32::BITS - n.leading_zeros()).max(1) as usize;

    for w in 0..n_words {
        let off = w * 8;
        let mut planes = vec![0u64; bit_width];
        for hv in bound_hvs {
            let word = u64::from_be_bytes(hv[off..off + 8].try_into().unwrap());
            let mut carry = word;
            for plane in planes.iter_mut() {
                let new = *plane ^ carry;
                carry &= *plane;
                *plane = new;
                if carry == 0 {
                    break;
                }
            }
        }
        let result = majority_from_planes(&planes, n);
        out[off..off + 8].copy_from_slice(&result.to_be_bytes());
    }

    if tail_bytes != 0 {
        let base_byte = n_words * 8;
        for tb in 0..tail_bytes {
            let byte_idx = base_byte + tb;
            for shift in 0..8u32 {
                let mut s = 0u32;
                for hv in bound_hvs {
                    s += ((hv[byte_idx] >> (7 - shift)) & 1) as u32;
                }
                if s * 2 >= n {
                    out[byte_idx] |= 1 << (7 - shift);
                }
            }
        }
    }

    Ok(out)
}

#[inline]
fn majority_from_planes(planes: &[u64], n: u32) -> u64 {
    let t = n.div_ceil(2);
    let mut gt = 0u64;
    let mut eq = !0u64;
    for k in (0..planes.len()).rev() {
        let cbit = planes[k];
        let tbit_set = (t >> k) & 1 != 0;
        if tbit_set {
            eq &= cbit;
        } else {
            gt |= eq & cbit;
            eq &= !cbit;
        }
    }
    gt | eq
}

pub fn permute_impl(hv: &[u8], shift: i64) -> Vec<u8> {
    let bits = unpack_bits_msb(hv);
    let n = bits.len();
    if n == 0 {
        return Vec::new();
    }
    let n_i = n as i64;
    let s = ((shift % n_i) + n_i) % n_i;
    let mut rolled = vec![0u8; n];
    for i in 0..n {
        let src = ((i as i64 - s) % n_i + n_i) % n_i;
        rolled[i] = bits[src as usize];
    }
    pack_bits_msb(&rolled)
}

pub fn hamming_bits(a: &[u8], b: &[u8]) -> u32 {
    let mut acc = 0u32;
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in ca.by_ref().zip(cb.by_ref()) {
        let xa = u64::from_le_bytes(x.try_into().unwrap());
        let yb = u64::from_le_bytes(y.try_into().unwrap());
        acc += (xa ^ yb).count_ones();
    }
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        acc += (x ^ y).count_ones();
    }
    acc
}

pub fn hamming_impl(a: &[u8], b: &[u8]) -> f64 {
    if a.len() != b.len() {
        return 1.0;
    }
    if a.is_empty() {
        return 0.0;
    }
    let ham = hamming_bits(a, b) as f64;
    ham / (a.len() as f64 * 8.0)
}

pub fn cosine_packed_impl(a: &[u8], b: &[u8]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let d = (a.len() * 8) as f64;
    let ham = hamming_bits(a, b) as f64;
    (d - 2.0 * ham) / d
}

#[pyfunction]
#[pyo3(name = "bsc_bind")]
pub fn bind<'py>(py: Python<'py>, a: &[u8], b: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let out = bind_impl(a, b)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(name = "bsc_bundle")]
pub fn bundle<'py>(
    py: Python<'py>,
    bound_hvs: &Bound<'py, PyList>,
    d: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let hvs: Vec<Vec<u8>> = bound_hvs
        .iter()
        .map(|item| item.extract::<Vec<u8>>())
        .collect::<PyResult<_>>()?;
    let out = py.detach(|| bundle_impl(&hvs, d))?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(name = "bsc_permute")]
pub fn permute<'py>(py: Python<'py>, hv: &[u8], shift: i64) -> PyResult<Bound<'py, PyBytes>> {
    let out = permute_impl(hv, shift);
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(name = "bsc_hamming")]
pub fn hamming(a: &[u8], b: &[u8]) -> f64 {
    hamming_impl(a, b)
}

#[pyfunction]
#[pyo3(name = "bsc_cosine_packed")]
pub fn cosine_packed(a: &[u8], b: &[u8]) -> f64 {
    cosine_packed_impl(a, b)
}

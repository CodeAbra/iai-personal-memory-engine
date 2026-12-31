use std::sync::OnceLock;

use numpy::PyReadonlyArray1;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use sha2::{Digest, Sha256};

use crate::errors::HvError;

const FROZEN_P_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/golden/hdc/projection.bin"
));

const FROZEN_P_LEN: usize = EMBED_DIM * HV_DIM * 4;

pub const EMBED_DIM: usize = 384;
pub const HV_DIM: usize = 10000;
pub const HV_BYTES: usize = HV_DIM.div_ceil(8);

pub const P_SHA256: &str = "df97cc72a960567da17edbba16107881340349bd47b69f9b58d3091d96eb4e4e";

static P: OnceLock<Vec<f32>> = OnceLock::new();

fn override_bytes() -> Option<Vec<u8>> {
    let dir = std::env::var_os("IAI_MCP_HDC_FIXTURES")?;
    let bin = std::path::PathBuf::from(dir).join("projection.bin");
    std::fs::read(&bin).ok()
}

fn decode_matrix(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(
        bytes.len(),
        FROZEN_P_LEN,
        "projection matrix length is not {FROZEN_P_LEN} bytes"
    );
    let digest = format!("{:x}", Sha256::digest(bytes));
    assert_eq!(
        digest, P_SHA256,
        "projection matrix hash drifted from the locked value"
    );
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

pub fn embedded_matrix_bytes() -> &'static [u8] {
    FROZEN_P_BYTES
}

pub fn load_p() -> &'static [f32] {
    P.get_or_init(|| match override_bytes() {
        Some(bytes) => decode_matrix(&bytes),
        None => decode_matrix(FROZEN_P_BYTES),
    })
}

pub fn project_impl(emb: &[f32]) -> Result<Vec<u8>, HvError> {
    if emb.len() != EMBED_DIM {
        return Err(HvError::Length {
            expected: EMBED_DIM,
            actual: emb.len(),
        });
    }
    if emb.iter().any(|x| !x.is_finite()) {
        return Err(HvError::NonFinite);
    }
    let p = load_p();

    let mut acc = vec![0f32; HV_DIM];
    for i in 0..EMBED_DIM {
        let e = emb[i];
        let row = &p[i * HV_DIM..(i + 1) * HV_DIM];
        for (a, &pij) in acc.iter_mut().zip(row) {
            *a += e * pij;
        }
    }

    let mut out = vec![0u8; HV_BYTES];
    for (j, &v) in acc.iter().enumerate() {
        if v >= 0.0 {
            out[j / 8] |= 1 << (7 - (j % 8));
        }
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "project")]
pub fn project<'py>(
    py: Python<'py>,
    emb: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let emb = emb.as_slice()?;
    let packed = py.detach(|| project_impl(emb))?;
    Ok(PyBytes::new(py, &packed))
}

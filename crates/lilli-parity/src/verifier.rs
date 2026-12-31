use std::collections::BTreeMap;

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DimStatus {
    Pass,
    Fail,
    Pending,
}

#[derive(Debug, Clone, Serialize)]
pub struct DimensionResult {
    pub status: DimStatus,
    pub reason: String,
    pub counts: BTreeMap<String, i64>,
}

impl DimensionResult {
    pub fn green(reason: impl Into<String>) -> Self {
        Self {
            status: DimStatus::Pass,
            reason: reason.into(),
            counts: BTreeMap::new(),
        }
    }

    pub fn red(reason: impl Into<String>) -> Self {
        Self {
            status: DimStatus::Fail,
            reason: reason.into(),
            counts: BTreeMap::new(),
        }
    }

    /// Returns [`DimStatus::Pending`], which the strict gate treats as NON-passing — a
    /// pending dimension must never green the report.
    pub fn pending() -> Self {
        Self {
            status: DimStatus::Pending,
            reason: "not implemented".to_string(),
            counts: BTreeMap::new(),
        }
    }

    pub fn is_pass(&self) -> bool {
        self.status == DimStatus::Pass
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub ok: bool,
    pub dimensions: BTreeMap<String, DimensionResult>,
}

pub trait StoreVerifier {
    fn dim_a_counts(&self) -> DimensionResult;

    fn dim_b_bytes(&self) -> DimensionResult;

    fn dim_c_decrypt(&self) -> DimensionResult;

    /// Must not force an index rebuild; candidate-empty while source-nonempty is RED.
    fn dim_d_recall(&self) -> DimensionResult;

    fn dim_e_temporal(&self) -> DimensionResult;

    fn dim_f_codec(&self) -> DimensionResult;

    fn verify(&self) -> VerifyReport {
        let mut dimensions = BTreeMap::new();
        dimensions.insert("A_counts".to_string(), self.dim_a_counts());
        dimensions.insert("B_bytes".to_string(), self.dim_b_bytes());
        dimensions.insert("C_decrypt".to_string(), self.dim_c_decrypt());
        dimensions.insert("D_recall".to_string(), self.dim_d_recall());
        dimensions.insert("E_temporal".to_string(), self.dim_e_temporal());
        dimensions.insert("F_codec".to_string(), self.dim_f_codec());

        let ok = dimensions.values().all(|d| d.is_pass());
        VerifyReport { ok, dimensions }
    }
}

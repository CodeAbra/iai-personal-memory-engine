use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HvError {
    Length { expected: usize, actual: usize },
    LengthMismatch { left: usize, right: usize },
    NonFinite,
    UnknownRole { role: String },
    UnsupportedDim { dim: usize },
}

impl fmt::Display for HvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HvError::Length { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
            HvError::LengthMismatch { left, right } => {
                write!(f, "operands differ in length: {left} vs {right}")
            }
            HvError::NonFinite => write!(f, "input contains a non-finite value"),
            HvError::UnknownRole { role } => write!(f, "unknown role {role:?}"),
            HvError::UnsupportedDim { dim } => {
                write!(f, "no role codebook for dimension {dim}")
            }
        }
    }
}

impl std::error::Error for HvError {}

impl From<HvError> for pyo3::PyErr {
    fn from(e: HvError) -> Self {
        pyo3::exceptions::PyValueError::new_err(e.to_string())
    }
}

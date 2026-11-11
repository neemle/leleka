//! Plain public matrix geometries of the CUDA driver projections.

/// Exact whole row-major BF16 matrix and one unchanged F32 input vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16ProjectionShape {
    pub rows: usize,
    pub columns: usize,
}

/// Exact one-column Q5_K matrix geometry: `rows × columns` packed weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q5KProjectionShape {
    pub rows: usize,
    pub columns: usize,
}

/// Exact one-column Q6_K matrix geometry: `rows × columns` packed weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q6KProjectionShape {
    pub rows: usize,
    pub columns: usize,
}

//! The closed projection formats and the plain projection geometries of the CUDA driver crate.

/// Closed ordinary packed matrix formats. No raw executable selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)] // Canonical format spellings are the fixed public ABI.
pub enum DenseFormat {
    Q8_0,
    Q4_K,
    IQ4_NL,
    IQ4_XS,
}
/// Closed preselected expert formats; output is unweighted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)] // Canonical format spellings are the fixed public ABI.
pub enum RoutedFormat {
    IQ3_XXS,
    IQ3_S,
    IQ2_S,
    IQ4_NL,
    IQ4_XS,
    Q2_0,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionKind {
    Dense(DenseFormat),
    Routed(RoutedFormat),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProjectionSpec {
    pub kind: ProjectionKind,
    pub rows: usize,
    pub columns: usize,
}

impl ProjectionKind {
    pub fn layout(self) -> (usize, usize, usize, Option<usize>) {
        use DenseFormat as D;
        use RoutedFormat as R;
        match self {
            Self::Dense(D::Q8_0) => (0, 32, 34, Some(1024)),
            Self::Dense(D::Q4_K) => (1, 256, 144, Some(2048)),
            Self::Routed(R::IQ3_XXS) => (2, 256, 98, None),
            Self::Routed(R::IQ3_S) => (3, 256, 110, None),
            Self::Routed(R::IQ2_S) => (4, 256, 82, None),
            Self::Dense(D::IQ4_NL) => (5, 32, 18, Some(2048)),
            Self::Routed(R::IQ4_NL) => (5, 32, 18, None),
            Self::Dense(D::IQ4_XS) => (6, 256, 136, Some(4096)),
            Self::Routed(R::IQ4_XS) => (6, 256, 136, None),
            Self::Routed(R::Q2_0) => (7, 64, 18, None),
        }
    }
    pub fn weight_alignment(self) -> u64 {
        // Native Q4_K half2/u32 fields and IQ4_XS qs at offset8 require
        // aligned 32-bit loads. The remaining packed blocks use halfwords.
        match self {
            Self::Dense(DenseFormat::Q4_K | DenseFormat::IQ4_XS) | Self::Routed(RoutedFormat::IQ4_XS) => 4,
            _ => 2,
        }
    }
    pub fn required_modes(self) -> (Option<Self>, Option<Self>) {
        match self {
            Self::Dense(DenseFormat::IQ4_NL) | Self::Routed(RoutedFormat::IQ4_NL) => {
                (Some(Self::Dense(DenseFormat::IQ4_NL)), Some(Self::Routed(RoutedFormat::IQ4_NL)))
            }
            Self::Dense(DenseFormat::IQ4_XS) | Self::Routed(RoutedFormat::IQ4_XS) => {
                (Some(Self::Dense(DenseFormat::IQ4_XS)), Some(Self::Routed(RoutedFormat::IQ4_XS)))
            }
            Self::Dense(_) => (Some(self), None),
            Self::Routed(_) => (None, Some(self)),
        }
    }
}

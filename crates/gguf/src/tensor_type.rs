//! The tensor types of GGUF with their codes, names and block geometry.

#[allow(unused_imports)]
use super::*;

/// Tensor element types, with the numeric codes of ggml (`enum ggml_type`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TensorType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Mxfp4,
}

/// `(type, ggml code, name, elements per block, bytes per block)`; the geometry is from the pinned
/// ggml (`ggml-common.h`).
const TYPES: [(TensorType, u32, &str, u64, u64); 30] = [
    (TensorType::F32, 0, "F32", 1, 4),
    (TensorType::F16, 1, "F16", 1, 2),
    (TensorType::Q4_0, 2, "Q4_0", 32, 18),
    (TensorType::Q4_1, 3, "Q4_1", 32, 20),
    (TensorType::Q5_0, 6, "Q5_0", 32, 22),
    (TensorType::Q5_1, 7, "Q5_1", 32, 24),
    (TensorType::Q8_0, 8, "Q8_0", 32, 34),
    (TensorType::Q8_1, 9, "Q8_1", 32, 36),
    (TensorType::Q2K, 10, "Q2_K", 256, 84),
    (TensorType::Q3K, 11, "Q3_K", 256, 110),
    (TensorType::Q4K, 12, "Q4_K", 256, 144),
    (TensorType::Q5K, 13, "Q5_K", 256, 176),
    (TensorType::Q6K, 14, "Q6_K", 256, 210),
    (TensorType::Q8K, 15, "Q8_K", 256, 292),
    (TensorType::Iq2Xxs, 16, "IQ2_XXS", 256, 66),
    (TensorType::Iq2Xs, 17, "IQ2_XS", 256, 74),
    (TensorType::Iq3Xxs, 18, "IQ3_XXS", 256, 98),
    (TensorType::Iq1S, 19, "IQ1_S", 256, 50),
    (TensorType::Iq4Nl, 20, "IQ4_NL", 32, 18),
    (TensorType::Iq3S, 21, "IQ3_S", 256, 110),
    (TensorType::Iq2S, 22, "IQ2_S", 256, 82),
    (TensorType::Iq4Xs, 23, "IQ4_XS", 256, 136),
    (TensorType::I8, 24, "I8", 1, 1),
    (TensorType::I16, 25, "I16", 1, 2),
    (TensorType::I32, 26, "I32", 1, 4),
    (TensorType::I64, 27, "I64", 1, 8),
    (TensorType::F64, 28, "F64", 1, 8),
    (TensorType::Iq1M, 29, "IQ1_M", 256, 56),
    (TensorType::Bf16, 30, "BF16", 1, 2),
    (TensorType::Mxfp4, 39, "MXFP4", 32, 17),
];

impl TensorType {
    pub fn from_code(code: u32) -> Option<Self> {
        TYPES.iter().find(|row| row.1 == code).map(|row| row.0)
    }

    fn row(self) -> &'static (TensorType, u32, &'static str, u64, u64) {
        TYPES
            .iter()
            .find(|row| row.0 == self)
            .expect("every tensor type has a row")
    }

    /// `(elements per block, bytes per block)`, from the pinned ggml (`ggml-common.h`).
    pub fn geometry(self) -> (u64, u64) {
        let row = self.row();
        (row.3, row.4)
    }

    pub fn name(self) -> &'static str {
        self.row().2
    }
}

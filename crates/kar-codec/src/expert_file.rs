//! The routed-expert weight files: one file per (layer, tensor, arm), experts in index order. An expert is `rows x
//! cols` weights, stored as the code plane of all its blocks followed by one little-endian f16 scale per block. A
//! block is `BLOCK_WEIGHTS` consecutive weights of one row, and the blocks are in row-major order.

/// Weights that share one scale.
pub const BLOCK_WEIGHTS: usize = 256;
/// Bytes of one stored scale.
pub const SCALE_BYTES: usize = 2;

/// What a file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// One int8 per weight: `weight = int8 * scale`.
    Reference,
    /// The trellis code of the weights: `weight = value_of(state) * scale`.
    TrellisFirst,
    /// The trellis code of what `Reference - TrellisFirst` leaves; added to `TrellisFirst`.
    TrellisResidual,
}

impl Arm {
    pub const ALL: [Arm; 3] = [Arm::Reference, Arm::TrellisFirst, Arm::TrellisResidual];

    pub fn suffix(self) -> &'static str {
        match self {
            Arm::Reference => "ref",
            Arm::TrellisFirst => "tr1",
            Arm::TrellisResidual => "tr2",
        }
    }

    pub fn from_suffix(suffix: &str) -> Option<Arm> {
        Arm::ALL.into_iter().find(|arm| arm.suffix() == suffix)
    }

    /// Code bytes of one block.
    pub fn block_code_bytes(self) -> usize {
        match self {
            Arm::Reference => BLOCK_WEIGHTS,
            Arm::TrellisFirst | Arm::TrellisResidual => crate::trellis::BLOCK_CODE_BYTES,
        }
    }
}

/// The shape of one expert's matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertShape {
    rows: usize,
    cols: usize,
}

impl ExpertShape {
    pub fn new(rows: usize, cols: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(BLOCK_WEIGHTS) {
            return Err(format!("an expert of {rows} x {cols}: the columns must be a multiple of {BLOCK_WEIGHTS}"));
        }
        Ok(Self { rows, cols })
    }

    pub fn rows(self) -> usize {
        self.rows
    }

    pub fn cols(self) -> usize {
        self.cols
    }

    pub fn weights(self) -> usize {
        self.rows * self.cols
    }

    pub fn blocks(self) -> usize {
        self.weights() / BLOCK_WEIGHTS
    }

    pub fn code_plane_bytes(self, arm: Arm) -> usize {
        self.blocks() * arm.block_code_bytes()
    }

    /// Bytes of one expert: the code plane and the scale plane.
    pub fn stored_bytes(self, arm: Arm) -> usize {
        self.code_plane_bytes(arm) + self.blocks() * SCALE_BYTES
    }
}

pub fn file_name(layer: usize, tensor: &str, arm: Arm) -> String {
    format!("blk.{layer}.ffn_{tensor}.{}", arm.suffix())
}

#[cfg(test)]
mod tests {
    use super::{file_name, Arm, ExpertShape};

    #[test]
    fn sizes_and_names_follow_the_shape_and_the_arm() {
        let shape = ExpertShape::new(3, 512).unwrap();
        assert_eq!(shape.blocks(), 6);
        assert_eq!(shape.stored_bytes(Arm::Reference), 6 * 256 + 12);
        assert_eq!(shape.stored_bytes(Arm::TrellisResidual), 6 * 96 + 12);
        assert_eq!(file_name(7, "up", Arm::TrellisFirst), "blk.7.ffn_up.tr1");
        assert!(ExpertShape::new(4, 300).is_err());
    }
}

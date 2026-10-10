//! Fixed output-head binding over the retained verified two-shard artifact.
//!
//! The only admitted descriptor is the pinned Q6_K output.weight tensor. This
//! module does not decode weights or choose an operator; it streams the
//! already-verified role into one bounded packed owner for the fixed Q6 path.
#![allow(dead_code)]

use super::{
    BindingIdentity, GlobalRole, InputBindingError, InputResult, ModelBinding, TensorRole,
};
use std::io;

pub(crate) type OutputBindingError = InputBindingError;

pub(crate) const OUTPUT_COLUMNS: usize = 2_560;
pub(crate) const OUTPUT_ROWS: usize = 248_320;
pub(crate) const OUTPUT_WEIGHT_BYTES: usize = 521_472_000;
const OUTPUT_ROW_BYTES: usize = 2_100;
const OUTPUT_ABSOLUTE_START: u64 = 11_024_384;

fn validate_descriptor(
    kind: u32,
    shard: u8,
    dimensions: &[u64],
    absolute_start: u64,
    byte_length: u64,
) -> InputResult<()> {
    if kind != 14 {
        return Err(InputBindingError::UnsupportedKind);
    }
    if !(shard == 0
        && dimensions == [OUTPUT_COLUMNS as u64, OUTPUT_ROWS as u64]
        && absolute_start == OUTPUT_ABSOLUTE_START
        && byte_length == OUTPUT_WEIGHT_BYTES as u64
        && absolute_start.checked_add(byte_length).is_some())
    {
        return Err(InputBindingError::Geometry);
    }
    Ok(())
}

/// Opaque packed weights tied to exactly one verified artifact binding.
pub(crate) struct OutputWeights {
    binding: BindingIdentity,
    kind: u32,
    rows: usize,
    columns: usize,
    bytes: Box<[u8]>,
}

impl OutputWeights {
    pub(crate) fn matches(&self, binding: &BindingIdentity) -> bool {
        self.binding.matches(binding)
    }

    pub(crate) fn kind(&self) -> u32 {
        self.kind
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn columns(&self) -> usize {
        self.columns
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[cfg(test)]
    pub(crate) fn test_empty(binding: BindingIdentity) -> Self {
        Self {
            binding,
            kind: 14,
            rows: OUTPUT_ROWS,
            columns: OUTPUT_COLUMNS,
            bytes: Box::new([]),
        }
    }
}

impl ModelBinding {
    /// Read the fixed output role only after validating the complete descriptor.
    /// The artifact owner performs the pinned source-identity admission; this
    /// check binds the output role/range and never infers from filenames.
    pub(crate) fn output_weights(&self) -> InputResult<OutputWeights> {
        let mut artifact = self
            .artifact
            .try_borrow_mut()
            .map_err(|_| InputBindingError::Busy)?;
        {
            let descriptor = artifact
                .tensor(TensorRole::Global(GlobalRole::Output))
                .map_err(|_| InputBindingError::Geometry)?;
            validate_descriptor(
                descriptor.kind(),
                descriptor.shard(),
                descriptor.dimensions(),
                descriptor.absolute_start(),
                descriptor.byte_length(),
            )?;
        }

        let row_blocks = OUTPUT_COLUMNS
            .checked_div(256)
            .filter(|&blocks| blocks != 0)
            .ok_or(InputBindingError::Geometry)?;
        let row_bytes = row_blocks
            .checked_mul(210)
            .ok_or(InputBindingError::Geometry)?;
        if row_bytes != OUTPUT_ROW_BYTES
            || row_bytes
                .checked_mul(OUTPUT_ROWS)
                .filter(|&total| total == OUTPUT_WEIGHT_BYTES)
                .is_none()
        {
            return Err(InputBindingError::Geometry);
        }

        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(OUTPUT_WEIGHT_BYTES)
            .map_err(|_| InputBindingError::Allocation)?;
        for row in 0..OUTPUT_ROWS {
            let row_start = bytes.len();
            artifact
                .stream_row(
                    TensorRole::Global(GlobalRole::Output),
                    row as u64,
                    |chunk| {
                        let next = bytes
                            .len()
                            .checked_add(chunk.len())
                            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidData))?;
                        if next > OUTPUT_WEIGHT_BYTES || next - row_start > row_bytes {
                            return Err(io::Error::from(io::ErrorKind::InvalidData));
                        }
                        bytes.extend_from_slice(chunk);
                        Ok(())
                    },
                )
                .map_err(|_| InputBindingError::Read)?;
            if bytes.len() - row_start != row_bytes {
                return Err(InputBindingError::Read);
            }
        }
        if bytes.len() != OUTPUT_WEIGHT_BYTES {
            return Err(InputBindingError::Read);
        }

        Ok(OutputWeights {
            binding: self.identity(),
            kind: 14,
            rows: OUTPUT_ROWS,
            columns: OUTPUT_COLUMNS,
            bytes: bytes.into_boxed_slice(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{InputBindingError, validate_descriptor};

    #[test]
    fn fixed_output_descriptor_refusals_preserve_kind_precedence() {
        // Literal pinned inventory expectations; no tensor bytes or CUDA owner.
        let dimensions = [2560, 248320];
        assert_eq!(
            validate_descriptor(14, 0, &dimensions, 11_024_384, 521_472_000),
            Ok(())
        );
        for kind in [0, 12, 13, 24] {
            assert_eq!(
                validate_descriptor(kind, 0, &dimensions, 11_024_384, 521_472_000),
                Err(InputBindingError::UnsupportedKind)
            );
            assert_eq!(
                validate_descriptor(kind, 1, &[], u64::MAX, u64::MAX),
                Err(InputBindingError::UnsupportedKind)
            );
        }
        for (shard, dimensions, start, length) in [
            (1, &[2560, 248320][..], 11_024_384, 521_472_000),
            (0, &[][..], 11_024_384, 521_472_000),
            (0, &[248320, 2560][..], 11_024_384, 521_472_000),
            (0, &[2560, 248319][..], 11_024_384, 521_472_000),
            (0, &[2560, 248320, 1][..], 11_024_384, 521_472_000),
            (0, &[2560, 248320][..], 11_024_383, 521_472_000),
            (0, &[2560, 248320][..], 11_024_384, 521_471_999),
            (0, &[2560, 248320][..], 11_024_384, 521_472_001),
            (0, &[2560, 248320][..], u64::MAX, 521_472_000),
            (0, &[2560, 248320][..], 11_024_384, u64::MAX),
        ] {
            assert_eq!(
                validate_descriptor(14, shard, dimensions, start, length),
                Err(InputBindingError::Geometry)
            );
        }
    }
}

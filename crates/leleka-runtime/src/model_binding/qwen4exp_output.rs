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
        let (kind, descriptor_valid) = {
            let descriptor = artifact
                .tensor(TensorRole::Global(GlobalRole::Output))
                .map_err(|_| InputBindingError::Geometry)?;
            (
                descriptor.kind(),
                descriptor.shard() == 0
                    && descriptor.dimensions() == [OUTPUT_COLUMNS as u64, OUTPUT_ROWS as u64]
                    && descriptor.absolute_start() == OUTPUT_ABSOLUTE_START
                    && descriptor.byte_length() == OUTPUT_WEIGHT_BYTES as u64
                    && descriptor
                        .absolute_start()
                        .checked_add(descriptor.byte_length())
                        .is_some(),
            )
        };

        if kind != 14 {
            return Err(InputBindingError::UnsupportedKind);
        }
        if !descriptor_valid {
            return Err(InputBindingError::Geometry);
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

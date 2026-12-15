//! Reads the tensors of the draft block out of a model shard and decodes them to f32.

use std::{fs::File, path::Path};

use leleka_model_format::gguf::{self, TensorIndex, TensorInfo};

use super::super::read_at;
use crate::Result;

const F32: u32 = 0;
const Q4_K: u32 = 12;
const Q4_K_BLOCK_VALUES: usize = 256;
const Q4_K_BLOCK_BYTES: usize = 144;
/// Only the draft block has this tensor, so its prefix names the block.
const MARKER: &str = "nextn.eh_proj.weight";

/// A rectangle of one matrix of the block: `None` takes every row or column.
pub(super) struct Slice {
    tensor: &'static str,
    rows: Option<(usize, usize)>,
    columns: Option<(usize, usize)>,
}

impl Slice {
    pub(super) fn whole(tensor: &'static str) -> Self {
        Self { tensor, rows: None, columns: None }
    }
    pub(super) fn rows(tensor: &'static str, first: usize, count: usize) -> Self {
        Self { tensor, rows: Some((first, count)), columns: None }
    }
    pub(super) fn columns(tensor: &'static str, first: usize, count: usize) -> Self {
        Self { tensor, rows: None, columns: Some((first, count)) }
    }
}

/// The open shard and the prefix of its draft block.
pub(super) struct DraftBlock {
    file: File,
    index: TensorIndex,
    prefix: String,
}

impl DraftBlock {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let index = gguf::tensor_index(path)?;
        let prefix = index
            .tensors
            .iter()
            .find_map(|t| t.name.strip_suffix(MARKER))
            .ok_or_else(|| format!("{} holds no draft block ({MARKER})", path.display()))?
            .to_owned();
        Ok(Self { file: File::open(path)?, index, prefix })
    }
    fn tensor(&self, suffix: &str) -> Result<&TensorInfo> {
        let name = format!("{}{suffix}", self.prefix);
        self.index.tensors.iter().find(|t| t.name == name).ok_or_else(|| format!("{name} is missing").into())
    }
    pub(super) fn dimensions(&self, suffix: &str) -> Result<Vec<u64>> {
        Ok(self.tensor(suffix)?.dimensions.clone())
    }
    /// The values of a slice, row by row.
    pub(super) fn values(&mut self, slice: &Slice) -> Result<Vec<f32>> {
        let tensor = self.tensor(slice.tensor)?;
        let (kind, offset, bytes) = (tensor.kind, tensor.offset, tensor.bytes as usize);
        // The first dimension of a model file is the row width.
        let width = *tensor.dimensions.first().ok_or("tensor without dimensions")? as usize;
        let raw = read_at(&mut self.file, self.index.summary.data_start + offset, bytes)?;
        cut(&decode(kind, &raw)?, width, slice)
    }
    /// The values of one expert's matrix in a tensor stacked over the experts.
    pub(super) fn expert_values(&mut self, suffix: &str, expert: usize) -> Result<Vec<f32>> {
        let tensor = self.tensor(suffix)?;
        let experts = *tensor.dimensions.last().ok_or("tensor without dimensions")? as usize;
        let (kind, offset, bytes) = (tensor.kind, tensor.offset, tensor.bytes as usize);
        if expert >= experts || bytes % experts != 0 {
            return Err(format!("{suffix}: no expert {expert} of {experts}").into());
        }
        let one = bytes / experts;
        let at = self.index.summary.data_start + offset + (expert * one) as u64;
        decode(kind, &read_at(&mut self.file, at, one)?)
    }
}

fn decode(kind: u32, raw: &[u8]) -> Result<Vec<f32>> {
    match kind {
        F32 => Ok(raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()),
        Q4_K => {
            let mut values = vec![0.0f32; raw.len() / Q4_K_BLOCK_BYTES * Q4_K_BLOCK_VALUES];
            leleka_quant_core::q4_k::decode_into(raw, &mut values)?;
            Ok(values)
        }
        other => Err(format!("draft block tensor of type {other}: only F32 and Q4_K are read").into()),
    }
}

fn cut(values: &[f32], width: usize, slice: &Slice) -> Result<Vec<f32>> {
    if width == 0 || !values.len().is_multiple_of(width) {
        return Err(format!("{}: not a whole number of rows", slice.tensor).into());
    }
    let (first_row, rows) = slice.rows.unwrap_or((0, values.len() / width));
    let (first_column, columns) = slice.columns.unwrap_or((0, width));
    if first_row + rows > values.len() / width || first_column + columns > width {
        return Err(format!("{}: slice outside the matrix", slice.tensor).into());
    }
    Ok(values
        .chunks_exact(width)
        .skip(first_row)
        .take(rows)
        .flat_map(|row| row[first_column..first_column + columns].iter().copied())
        .collect())
}

//! Reading the tensors of a GGUF file into matrices, biases and f32 vectors.

use super::{
    Arc, BLOCK, Gguf, Kind, ModelBytes, ModelError, QMatrix, TensorInfo, TensorType, fake_bits_for, fake_quantize_q8_0,
    kar_expert_levels_for, kar_levels_for, kar_roundtrip_mxfp4, kar_roundtrip_q8_0,
};

/// The model file's bytes, shared by every matrix that is read in place.
pub(super) type SharedBytes = Arc<dyn ModelBytes>;

pub(super) fn bytes_of(
    file: &dyn ModelBytes,
    g: &Gguf,
    t: &TensorInfo,
    name: &str,
) -> Result<(usize, usize), ModelError> {
    let start = usize::try_from(g.absolute_offset(t)).map_err(|_| ModelError::Invalid(format!("{name}: offset")))?;
    let len = t.bytes as usize;
    let end = start
        .checked_add(len)
        .ok_or_else(|| ModelError::Invalid(format!("{name}: size")))?;
    if end > file.bytes().len() {
        return Err(ModelError::Invalid(format!("{name}: lies outside the file bytes")));
    }
    Ok((start, len))
}

pub(super) fn f32_tensor(file: &dyn ModelBytes, g: &Gguf, name: &str, expect: &[u64]) -> Result<Vec<f32>, ModelError> {
    let t = g.tensor(name).ok_or_else(|| ModelError::Missing(name.into()))?;
    if t.tensor_type != TensorType::F32 || t.dims != expect {
        return Err(ModelError::Invalid(format!(
            "{name}: expected F32 {expect:?}, found {:?} {:?}",
            t.tensor_type, t.dims
        )));
    }
    let (start, len) = bytes_of(file, g, t, name)?;
    Ok(file.bytes()[start..start + len]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// The EXPERIMENTAL quantization probes of the loader: the replacement bytes of a tensor (and their kind) when
/// one of the probes names it; `None` leaves the tensor in the file.
fn probe_replacement(
    file: &SharedBytes,
    name: &str,
    kind: Kind,
    (offset, len): (usize, usize),
) -> Result<Option<(Vec<u8>, Kind)>, ModelError> {
    if let (Kind::Mxfp4, Some(levels)) = (kind, kar_expert_levels_for(name)) {
        let owned = kar_roundtrip_mxfp4(&file.bytes()[offset..offset + len], levels, name)?;
        eprintln!("leleka-gptoss: EXPERIMENTAL KAR probe: {name} through {levels}-level KAR, stored as Q8_0");
        return Ok(Some((owned, Kind::Q8_0)));
    }
    if let (Kind::Q8_0, Some(levels)) = (kind, kar_levels_for(name)) {
        let owned = kar_roundtrip_q8_0(&file.bytes()[offset..offset + len], levels, name)?;
        eprintln!("leleka-gptoss: EXPERIMENTAL KAR probe: {name} through {levels}-level KAR");
        return Ok(Some((owned, kind)));
    }
    if let (Kind::Q8_0, Some(bits)) = (kind, fake_bits_for(name)) {
        let owned = fake_quantize_q8_0(&file.bytes()[offset..offset + len], bits);
        return Ok(Some((owned, kind)));
    }
    Ok(None)
}

/// Refuse a tensor that is not `want` with `cols` columns and `rows` rows.
fn check_matrix_layout(name: &str, t: &TensorInfo, kind: Kind, cols: usize, rows: usize) -> Result<(), ModelError> {
    let want = match kind {
        Kind::Q8_0 => TensorType::Q8_0,
        Kind::Mxfp4 => TensorType::Mxfp4,
    };
    let total_rows: u64 = t.dims[1..].iter().product();
    if t.tensor_type != want || t.dims[0] != cols as u64 || total_rows != rows as u64 || !cols.is_multiple_of(BLOCK) {
        return Err(ModelError::Invalid(format!(
            "{name}: expected {want:?} with {cols} columns and {rows} rows, found {:?} {:?}",
            t.tensor_type, t.dims
        )));
    }
    Ok(())
}

/// The layout a quantized tensor must have: its block `kind`, `cols` columns and `rows` rows.
#[derive(Clone, Copy)]
pub(super) struct MatrixSpec {
    pub(super) kind: Kind,
    pub(super) cols: usize,
    pub(super) rows: usize,
}

impl MatrixSpec {
    /// A Q8_0 matrix of `cols` columns and `rows` rows.
    pub(super) fn q8(cols: usize, rows: usize) -> Self {
        Self { kind: Kind::Q8_0, cols, rows }
    }

    /// An MXFP4 matrix of `cols` columns and `rows` rows.
    pub(super) fn mxfp4(cols: usize, rows: usize) -> Self {
        Self { kind: Kind::Mxfp4, cols, rows }
    }
}

pub(super) fn q_tensor(file: &SharedBytes, g: &Gguf, name: &str, spec: MatrixSpec) -> Result<QMatrix, ModelError> {
    let MatrixSpec { kind, cols, rows } = spec;
    let t = g.tensor(name).ok_or_else(|| ModelError::Missing(name.into()))?;
    check_matrix_layout(name, t, kind, cols, rows)?;
    let (offset, len) = bytes_of(file.as_ref(), g, t, name)?;
    Ok(match probe_replacement(file, name, kind, (offset, len))? {
        Some((owned, kind)) => owned_matrix(owned, rows, cols, kind),
        None => QMatrix {
            bytes: file.clone(),
            offset,
            len,
            rows,
            cols,
            kind,
        },
    })
}

/// A matrix over bytes this loader made itself (a probe's replacement for the file's).
fn owned_matrix(owned: Vec<u8>, rows: usize, cols: usize, kind: Kind) -> QMatrix {
    let len = owned.len();
    QMatrix {
        bytes: Arc::new(owned),
        offset: 0,
        len,
        rows,
        cols,
        kind,
    }
}

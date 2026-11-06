//! Reading the tensors of a GGUF file into matrices, biases and f32 vectors.

#[allow(unused_imports)]
use super::*;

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

pub(super) fn q_tensor(
    file: &Arc<dyn ModelBytes>,
    g: &Gguf,
    name: &str,
    kind: Kind,
    cols: usize,
    rows: usize,
) -> Result<QMatrix, ModelError> {
    let t = g.tensor(name).ok_or_else(|| ModelError::Missing(name.into()))?;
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
    let (offset, len) = bytes_of(file.as_ref(), g, t, name)?;
    if let (Kind::Mxfp4, Some(levels)) = (kind, kar_expert_levels_for(name)) {
        let owned = kar_roundtrip_mxfp4(&file.bytes()[offset..offset + len], levels, name)?;
        eprintln!("leleka-gptoss: EXPERIMENTAL KAR probe: {name} through {levels}-level KAR, stored as Q8_0");
        let len = owned.len();
        return Ok(QMatrix {
            bytes: Arc::new(owned),
            offset: 0,
            len,
            rows,
            cols,
            kind: Kind::Q8_0,
        });
    }
    if let (Kind::Q8_0, Some(levels)) = (kind, kar_levels_for(name)) {
        let owned = kar_roundtrip_q8_0(&file.bytes()[offset..offset + len], levels, name)?;
        eprintln!("leleka-gptoss: EXPERIMENTAL KAR probe: {name} through {levels}-level KAR");
        let len = owned.len();
        return Ok(QMatrix {
            bytes: Arc::new(owned),
            offset: 0,
            len,
            rows,
            cols,
            kind,
        });
    }
    if let (Kind::Q8_0, Some(bits)) = (kind, fake_bits_for(name)) {
        let owned = fake_quantize_q8_0(&file.bytes()[offset..offset + len], bits);
        let len = owned.len();
        return Ok(QMatrix {
            bytes: Arc::new(owned),
            offset: 0,
            len,
            rows,
            cols,
            kind,
        });
    }
    Ok(QMatrix {
        bytes: file.clone(),
        offset,
        len,
        rows,
        cols,
        kind,
    })
}

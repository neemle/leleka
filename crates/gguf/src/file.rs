//! The parsed GGUF file: header, metadata, tensor table and the reading of them.

use super::{DEFAULT_ALIGNMENT, GgufError, HashSet, Limits, Read, Reader, TensorInfo, TensorType, Value};

/// A validated GGUF header.
#[derive(Clone, Debug)]
pub struct Gguf {
    pub version: u32,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absolute file offset where tensor data begins (aligned).
    pub data_offset: u64,
    pub file_size: u64,
}

impl Gguf {
    /// Read and validate the header from `reader`. `file_size` is the total length of the file.
    pub fn read<R: Read>(reader: R, file_size: u64) -> Result<Self, GgufError> {
        Self::read_with_limits(reader, file_size, Limits::default())
    }

    pub fn read_with_limits<R: Read>(reader: R, file_size: u64, limits: Limits) -> Result<Self, GgufError> {
        let mut r = Reader {
            inner: reader,
            pos: 0,
            size: file_size,
        };
        let (version, tensor_count, metadata_count) = read_header(&mut r, &limits)?;
        let metadata = read_metadata(&mut r, &limits, metadata_count)?;
        let alignment = data_alignment(&metadata)?;
        let tensors = read_tensors(&mut r, &limits, tensor_count)?;
        let data_offset = r
            .pos
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or(GgufError::Truncated("data offset"))?;
        if data_offset > file_size {
            return Err(GgufError::Truncated("tensor data section"));
        }
        check_tensor_spans(&tensors, alignment, file_size - data_offset, &limits)?;
        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            file_size,
        })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Absolute file offset of a tensor's first byte.
    pub fn absolute_offset(&self, tensor: &TensorInfo) -> u64 {
        self.data_offset + tensor.offset
    }
}

/// Magic, version and the two counts, checked against the limits.
fn read_header<R: Read>(r: &mut Reader<R>, limits: &Limits) -> Result<(u32, u64, u64), GgufError> {
    let mut magic = [0u8; 4];
    r.fill(&mut magic, "magic")?;
    if &magic != b"GGUF" {
        return Err(GgufError::BadMagic);
    }
    let version = r.u32("version")?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = r.u64("tensor count")?;
    let metadata_count = r.u64("metadata count")?;
    if tensor_count > limits.max_tensors {
        return Err(GgufError::LimitExceeded("tensor count"));
    }
    if metadata_count > limits.max_metadata {
        return Err(GgufError::LimitExceeded("metadata count"));
    }
    Ok((version, tensor_count, metadata_count))
}

fn read_metadata<R: Read>(
    r: &mut Reader<R>,
    limits: &Limits,
    metadata_count: u64,
) -> Result<Vec<(String, Value)>, GgufError> {
    let mut metadata = Vec::new();
    let mut keys = HashSet::new();
    for _ in 0..metadata_count {
        let key = r.string(limits, "metadata key")?;
        if !keys.insert(key.clone()) {
            return Err(GgufError::DuplicateKey(key));
        }
        let code = r.u32("metadata value type")?;
        let value = r.value(code, limits, 0)?;
        metadata.push((key, value));
    }
    Ok(metadata)
}

fn data_alignment(metadata: &[(String, Value)]) -> Result<u64, GgufError> {
    let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
        Some((_, v)) => v.as_u64().ok_or(GgufError::BadAlignment(0))?,
        None => DEFAULT_ALIGNMENT,
    };
    if alignment == 0 || !alignment.is_power_of_two() || alignment > (1 << 20) {
        return Err(GgufError::BadAlignment(alignment));
    }
    Ok(alignment)
}

fn read_tensors<R: Read>(r: &mut Reader<R>, limits: &Limits, tensor_count: u64) -> Result<Vec<TensorInfo>, GgufError> {
    let mut tensors = Vec::new();
    let mut names = HashSet::new();
    for _ in 0..tensor_count {
        let name = r.string(limits, "tensor name")?;
        if !names.insert(name.clone()) {
            return Err(GgufError::DuplicateTensor(name));
        }
        tensors.push(read_tensor(r, limits, name)?);
    }
    Ok(tensors)
}

/// One tensor-table record after its (already unique) name.
fn read_tensor<R: Read>(r: &mut Reader<R>, limits: &Limits, name: String) -> Result<TensorInfo, GgufError> {
    let n_dims = r.u32("tensor dimension count")?;
    if n_dims == 0 || n_dims > limits.max_dims {
        return Err(GgufError::BadShape(name));
    }
    let mut dims = Vec::with_capacity(n_dims as usize);
    for _ in 0..n_dims {
        dims.push(r.u64("tensor dimension")?);
    }
    let code = r.u32("tensor type")?;
    let offset = r.u64("tensor offset")?;
    let tensor_type = TensorType::from_code(code).ok_or_else(|| GgufError::UnknownTensorType {
        tensor: name.clone(),
        code,
    })?;
    let (elements, bytes) = tensor_extent(&dims, tensor_type, &name)?;
    Ok(TensorInfo {
        name,
        dims,
        tensor_type,
        offset,
        elements,
        bytes,
    })
}

/// Every tensor offset is aligned, inside the data section (when checked) and clear of its neighbours.
fn check_tensor_spans(tensors: &[TensorInfo], alignment: u64, data_len: u64, limits: &Limits) -> Result<(), GgufError> {
    let mut spans: Vec<(&TensorInfo, u64)> = Vec::with_capacity(tensors.len());
    for t in tensors {
        if t.offset % alignment != 0 {
            return Err(GgufError::MisalignedOffset(t.name.clone()));
        }
        let end = t
            .offset
            .checked_add(t.bytes)
            .ok_or_else(|| GgufError::OffsetOutOfRange(t.name.clone()))?;
        if limits.check_data_range && end > data_len {
            return Err(GgufError::OffsetOutOfRange(t.name.clone()));
        }
        spans.push((t, end));
    }
    spans.sort_by_key(|(t, _)| t.offset);
    for pair in spans.windows(2) {
        if pair[0].1 > pair[1].0.offset {
            return Err(GgufError::Overlap(pair[0].0.name.clone(), pair[1].0.name.clone()));
        }
    }
    Ok(())
}

/// `(elements, bytes)` of a tensor with these dimensions; the shape must fit the type's blocks.
fn tensor_extent(dims: &[u64], tensor_type: TensorType, name: &str) -> Result<(u64, u64), GgufError> {
    let (block_elems, block_bytes) = tensor_type.geometry();
    let elements = dims
        .iter()
        .try_fold(1u64, |acc, d| acc.checked_mul(*d))
        .filter(|e| *e > 0)
        .ok_or_else(|| GgufError::BadShape(name.to_owned()))?;
    if !dims[0].is_multiple_of(block_elems) {
        return Err(GgufError::BadShape(name.to_owned()));
    }
    let bytes = (elements / block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| GgufError::BadShape(name.to_owned()))?;
    Ok((elements, bytes))
}

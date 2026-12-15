//! The GGUF v3 header walk shared by the owned reader and the provisional capture reader.

use super::{BTreeMap, Cursor, HashSet, Read, Result, Seek, Summary, TensorIndex, TensorInfo, block_geometry};

/// What differs between the two readers: which header counts are reasonable and how `general.alignment` is read.
pub(super) struct IndexRules {
    pub(super) counts_ok: fn(tensors: u64, metadata: u64) -> bool,
    pub(super) reject_wide_alignment: bool,
}

/// The metadata keys the index keeps.
struct MetadataFields {
    architecture: Option<String>,
    split_no: Option<u64>,
    split_count: Option<u64>,
    split_tensors_count: Option<u64>,
    alignment: u64,
}

impl MetadataFields {
    fn new() -> Self {
        Self { architecture: None, split_no: None, split_count: None, split_tensors_count: None, alignment: 32 }
    }

    fn apply<R: Read + Seek>(
        &mut self,
        cursor: &mut Cursor<R>,
        key: &str,
        kind: u32,
        rules: &IndexRules,
    ) -> Result<()> {
        match key {
            "general.architecture" | "general.alignment" => self.apply_general(cursor, key, kind, rules),
            "split.no" | "split.count" | "split.tensors.count" => self.apply_split(cursor, key, kind),
            _ => cursor.skip_value(kind),
        }
    }

    fn apply_general<R: Read + Seek>(
        &mut self,
        cursor: &mut Cursor<R>,
        key: &str,
        kind: u32,
        rules: &IndexRules,
    ) -> Result<()> {
        match (key, kind) {
            ("general.architecture", 8) => self.architecture = Some(cursor.string()?),
            ("general.alignment", 4) => self.alignment = u64::from(cursor.u32()?),
            ("general.alignment", _) if rules.reject_wide_alignment => {
                // tools/gguf_reader.py accepts any integer width; llama.cpp and the C++ engine read a uint32.
                // Silently keeping the default would place the data section at the wrong byte.
                return Err("general.alignment must be a uint32".into());
            }
            _ => cursor.skip_value(kind)?,
        }
        Ok(())
    }

    fn apply_split<R: Read + Seek>(&mut self, cursor: &mut Cursor<R>, key: &str, kind: u32) -> Result<()> {
        match (key, kind) {
            ("split.no", 2) => self.split_no = Some(u64::from(cursor.u16()?)),
            ("split.count", 2) => self.split_count = Some(u64::from(cursor.u16()?)),
            ("split.tensors.count", 5) => self.split_tensors_count = Some(read_split_tensors_count(cursor)?),
            _ => return Err("GGUF split metadata has an invalid integer type".into()),
        }
        Ok(())
    }

    fn into_summary(self, counts: HeaderCounts, data_start: u64, size: u64, types: BTreeMap<u32, u64>) -> Summary {
        let HeaderCounts { tensors, metadata } = counts;
        Summary {
            tensors,
            metadata,
            architecture: self.architecture,
            split_no: self.split_no,
            split_count: self.split_count,
            split_tensors_count: self.split_tensors_count,
            data_start,
            file_size: size,
            types,
        }
    }

    fn check_split(&self) -> Result<()> {
        if let (Some(no), Some(count)) = (self.split_no, self.split_count)
            && (count == 0 || no >= count)
        {
            return Err("invalid GGUF split metadata".into());
        }
        Ok(())
    }
}

/// The tensor and metadata entry counts of the header.
#[derive(Clone, Copy)]
struct HeaderCounts {
    tensors: u64,
    metadata: u64,
}

pub(super) fn parse_index<R: Read + Seek>(
    cursor: &mut Cursor<R>,
    size: u64,
    strict: bool,
    rules: &IndexRules,
) -> Result<TensorIndex> {
    let (tensors, metadata) = read_counts(cursor, rules)?;
    let fields = read_metadata(cursor, metadata, rules)?;
    let (mut tensor_index, types) = read_tensor_infos(cursor, tensors)?;
    let data_start = data_section_start(cursor.position()?, fields.alignment, size)?;
    check_tensor_offsets(&tensor_index, data_start, fields.alignment, size)?;
    if strict {
        assign_byte_counts(&mut tensor_index, size, data_start, fields.alignment)?;
    }
    fields.check_split()?;
    let summary = fields.into_summary(HeaderCounts { tensors, metadata }, data_start, size, types);
    Ok(TensorIndex { summary, tensors: tensor_index })
}

/// The magic, the version and the two counts: (tensors, metadata entries).
fn read_counts<R: Read + Seek>(cursor: &mut Cursor<R>, rules: &IndexRules) -> Result<(u64, u64)> {
    if cursor.take(4)? != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    if cursor.u32()? != 3 {
        return Err("only GGUF v3 is supported".into());
    }
    let tensors = cursor.u64()?;
    let metadata = cursor.u64()?;
    if !(rules.counts_ok)(tensors, metadata) {
        return Err("unreasonable GGUF header count".into());
    }
    Ok((tensors, metadata))
}

fn read_split_tensors_count<R: Read + Seek>(cursor: &mut Cursor<R>) -> Result<u64> {
    let count = cursor.u32()?;
    if count > i32::MAX as u32 {
        return Err("negative GGUF split tensor count".into());
    }
    Ok(u64::from(count))
}

fn read_metadata<R: Read + Seek>(cursor: &mut Cursor<R>, count: u64, rules: &IndexRules) -> Result<MetadataFields> {
    let mut fields = MetadataFields::new();
    let mut keys = HashSet::new();
    for _ in 0..count {
        let (key, kind) = cursor.entry_header(&mut keys)?;
        fields.apply(cursor, &key, kind, rules)?;
    }
    if !fields.alignment.is_power_of_two() || fields.alignment > 4096 {
        return Err("invalid GGUF alignment".into());
    }
    Ok(fields)
}

fn read_tensor_infos<R: Read + Seek>(
    cursor: &mut Cursor<R>,
    count: u64,
) -> Result<(Vec<TensorInfo>, BTreeMap<u32, u64>)> {
    let mut types = BTreeMap::new();
    let mut names = HashSet::new();
    let mut tensor_index = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let name = cursor.string()?;
        if !names.insert(name.clone()) {
            return Err("duplicate GGUF tensor name".into());
        }
        let dimensions = read_shape(cursor)?;
        let kind = cursor.u32()?;
        let offset = cursor.u64()?;
        *types.entry(kind).or_insert(0) += 1;
        tensor_index.push(TensorInfo { name, dimensions, kind, offset, bytes: 0 });
    }
    Ok((tensor_index, types))
}

fn read_shape<R: Read + Seek>(cursor: &mut Cursor<R>) -> Result<Vec<u64>> {
    let dimensions = cursor.u32()?;
    if !(1..=8).contains(&dimensions) {
        return Err("invalid GGUF tensor dimensions".into());
    }
    let mut shape = Vec::with_capacity(dimensions as usize);
    for _ in 0..dimensions {
        let dim = cursor.u64()?;
        if dim == 0 {
            return Err("zero GGUF tensor dimension".into());
        }
        shape.push(dim);
    }
    Ok(shape)
}

fn data_section_start(header_end: u64, alignment: u64, size: u64) -> Result<u64> {
    let data_start =
        header_end.checked_add(alignment - 1).ok_or("GGUF header offset overflow")? / alignment * alignment;
    if data_start > size {
        return Err("GGUF data section is truncated".into());
    }
    Ok(data_start)
}

fn check_tensor_offsets(tensors: &[TensorInfo], data_start: u64, alignment: u64, size: u64) -> Result<()> {
    for tensor in tensors {
        if tensor.offset % alignment != 0 || data_start.checked_add(tensor.offset).is_none_or(|start| start >= size) {
            return Err("GGUF tensor offset is out of bounds or unaligned".into());
        }
    }
    Ok(())
}

/// Strict mode: the tensors tile the data section in offset order, and each gets its byte count.
fn assign_byte_counts(tensors: &mut [TensorInfo], size: u64, data_start: u64, alignment: u64) -> Result<()> {
    let mut positions = (0..tensors.len()).collect::<Vec<_>>();
    if positions.is_empty() {
        return Err("GGUF has no tensors to index".into());
    }
    positions.sort_unstable_by_key(|&index| tensors[index].offset);
    if tensors[positions[0]].offset != 0 {
        return Err("GGUF first tensor does not start at data offset zero".into());
    }
    for (at, &index) in positions.iter().enumerate() {
        let bytes = tensor_byte_count(&tensors[index])?;
        let next = positions.get(at + 1).map(|&next| tensors[next].offset).unwrap_or(size - data_start);
        check_extent(&tensors[index], bytes, next, alignment)?;
        tensors[index].bytes = bytes;
    }
    Ok(())
}

fn tensor_byte_count(tensor: &TensorInfo) -> Result<u64> {
    let (block_elements, block_bytes) =
        block_geometry(tensor.kind).ok_or_else(|| format!("unsupported GGUF tensor type {}", tensor.kind))?;
    let elements = tensor
        .dimensions
        .iter()
        .try_fold(1u64, |product, dim| product.checked_mul(*dim))
        .ok_or("GGUF tensor element count overflow")?;
    if !tensor.dimensions[0].is_multiple_of(block_elements) {
        return Err(format!("{}: tensor row is not block aligned", tensor.name).into());
    }
    Ok(elements
        .checked_div(block_elements)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or("GGUF tensor byte count overflow")?)
}

fn check_extent(tensor: &TensorInfo, bytes: u64, next: u64, alignment: u64) -> Result<()> {
    let end = tensor.offset.checked_add(bytes).ok_or("GGUF tensor end overflow")?;
    if end > next || next - end >= alignment {
        return Err(format!("{}: tensor bytes overlap or have an invalid gap", tensor.name).into());
    }
    Ok(())
}

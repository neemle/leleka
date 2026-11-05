//! Moved out of the parent module by STRA-338: fn read_index_file, fn block_geometry.

#[allow(unused_imports)]
use super::*;


pub(super) fn read_index_file(file: &mut File, size: u64, strict: bool) -> Result<TensorIndex> {
    file.seek(SeekFrom::Start(0))?;
    let mut cursor = Cursor::new(file, size);
    if cursor.take(4)? != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    if cursor.u32()? != 3 {
        return Err("only GGUF v3 is supported".into());
    }
    let tensors = cursor.u64()?;
    let metadata = cursor.u64()?;
    if tensors > 1_000_000 || metadata > 1_000_000 {
        return Err("unreasonable GGUF header count".into());
    }
    let mut architecture = None;
    let mut split_no = None;
    let mut split_count = None;
    let mut split_tensors_count = None;
    let mut alignment = 32u64;
    let mut keys = HashSet::new();
    for _ in 0..metadata {
        let key = cursor.string()?;
        if !keys.insert(key.clone()) {
            return Err(format!("duplicate GGUF metadata key: {key}").into());
        }
        let kind = cursor.u32()?;
        match (key.as_str(), kind) {
            ("general.architecture", 8) => architecture = Some(cursor.string()?),
            ("general.alignment", 4) => alignment = u64::from(cursor.u32()?),
            ("general.alignment", _) => {
                // tools/gguf_reader.py accepts any integer width; llama.cpp and the C++ engine read a uint32.
                // Silently keeping the default would place the data section at the wrong byte.
                return Err("general.alignment must be a uint32".into());
            }
            ("split.no", 2) => split_no = Some(u64::from(cursor.u16()?)),
            ("split.count", 2) => split_count = Some(u64::from(cursor.u16()?)),
            ("split.tensors.count", 5) => {
                let count = cursor.u32()?;
                if count > i32::MAX as u32 {
                    return Err("negative GGUF split tensor count".into());
                }
                split_tensors_count = Some(u64::from(count));
            }
            ("split.no" | "split.count" | "split.tensors.count", _) => {
                return Err("GGUF split metadata has an invalid integer type".into());
            }
            _ => cursor.skip_value(kind)?,
        }
    }
    if !alignment.is_power_of_two() || alignment > 4096 {
        return Err("invalid GGUF alignment".into());
    }
    let mut types = BTreeMap::new();
    let mut names = HashSet::new();
    let mut tensor_index = Vec::with_capacity(tensors as usize);
    for _ in 0..tensors {
        let name = cursor.string()?;
        if !names.insert(name.clone()) {
            return Err("duplicate GGUF tensor name".into());
        }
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
        let kind = cursor.u32()?;
        let offset = cursor.u64()?;
        *types.entry(kind).or_insert(0) += 1;
        tensor_index.push(TensorInfo {
            name,
            dimensions: shape,
            kind,
            offset,
            bytes: 0,
        });
    }
    let header_end = cursor.position()?;
    let data_start = header_end
        .checked_add(alignment - 1)
        .ok_or("GGUF header offset overflow")?
        / alignment
        * alignment;
    if data_start > size {
        return Err("GGUF data section is truncated".into());
    }
    for tensor in &tensor_index {
        if tensor.offset % alignment != 0
            || data_start
                .checked_add(tensor.offset)
                .is_none_or(|start| start >= size)
        {
            return Err("GGUF tensor offset is out of bounds or unaligned".into());
        }
    }
    if strict {
        let mut positions = (0..tensor_index.len()).collect::<Vec<_>>();
        if positions.is_empty() {
            return Err("GGUF has no tensors to index".into());
        }
        positions.sort_unstable_by_key(|&index| tensor_index[index].offset);
        if tensor_index[positions[0]].offset != 0 {
            return Err("GGUF first tensor does not start at data offset zero".into());
        }
        for (at, &index) in positions.iter().enumerate() {
            let tensor = &tensor_index[index];
            let (block_elements, block_bytes) = block_geometry(tensor.kind)
                .ok_or_else(|| format!("unsupported GGUF tensor type {}", tensor.kind))?;
            let elements = tensor
                .dimensions
                .iter()
                .try_fold(1u64, |product, dim| product.checked_mul(*dim))
                .ok_or("GGUF tensor element count overflow")?;
            if tensor.dimensions[0] % block_elements != 0 {
                return Err(format!("{}: tensor row is not block aligned", tensor.name).into());
            }
            let bytes = elements
                .checked_div(block_elements)
                .and_then(|blocks| blocks.checked_mul(block_bytes))
                .ok_or("GGUF tensor byte count overflow")?;
            let end = tensor
                .offset
                .checked_add(bytes)
                .ok_or("GGUF tensor end overflow")?;
            let next = positions
                .get(at + 1)
                .map(|&next| tensor_index[next].offset)
                .unwrap_or(size - data_start);
            if end > next || next - end >= alignment {
                return Err(format!(
                    "{}: tensor bytes overlap or have an invalid gap",
                    tensor.name
                )
                .into());
            }
            tensor_index[index].bytes = bytes;
        }
    }
    if let (Some(no), Some(count)) = (split_no, split_count)
        && (count == 0 || no >= count)
    {
        return Err("invalid GGUF split metadata".into());
    }
    let summary = Summary {
        tensors,
        metadata,
        architecture,
        split_no,
        split_count,
        split_tensors_count,
        data_start,
        file_size: size,
        types,
    };
    Ok(TensorIndex {
        summary,
        tensors: tensor_index,
    })
}

pub fn block_geometry(kind: u32) -> Option<(u64, u64)> {
    // Mirrors engine/strata/include/strata/artifact/gguf_reader.hpp at the
    // upstream commit recorded in docs/upstream.md, plus the kinds
    // engine/strata/tools/gguf_reader.py BLOCK_GEOMETRY knows beyond it (Q8_K 15,
    // IQ1_S 19, F64 28, MXFP4 39, NVFP4 40). Geometry is only a byte count: a
    // consumer that cannot decode a kind still refuses it at use. Differential:
    // control-plane/tests/gguf_header_differential.rs.
    Some(match kind {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 | 21 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        28 => (1, 8),
        29 => (256, 56),
        39 => (32, 17),
        40 => (64, 36),
        42 => (64, 18),
        // APR trellis types (gguf_reader.hpp 143 to 146, gguf_reader.py BLOCK_GEOMETRY): 128 values per block,
        // PTQ1_0 28 bytes, TQ2_T 34, TQK6 26, TQK7 30
        143 => (128, 28),
        144 => (128, 34),
        145 => (128, 26),
        146 => (128, 30),
        _ => return None,
    })
}

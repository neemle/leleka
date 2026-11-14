//! Encodes the fixed-size directory record of one tensor (name, shape, storage kind, NESTED parameters, payload CRC,
//! section placement, source digest) at its byte offsets, with the little-endian integer writers it uses.

use super::{Placed, Tensor, TensorData};

/// The parameters of a nested tensor: group, nesting, planes_min, planes_max, levels.
type NestedParams = (u16, u8, u8, u8, u8);

pub(super) fn write_record(record: &mut [u8], entry: &Placed<'_>) -> Result<(), String> {
    write_identity(record, entry.name_offset, entry.tensor)?;
    if let Some(params) = nested_params(&entry.tensor.data) {
        write_nested_fields(record, entry, params)?;
    }
    put_u64(record, 48, entry.n_elements);
    put_u64(record, 56, entry.n_padded);
    put_u32(record, 108, entry.payload_crc32);
    put_u64(record, 112, entry.section_offset);
    put_u64(record, 120, entry.section_bytes);
    record[128..160].copy_from_slice(&entry.tensor.source_digest);
    put_u64(record, 160, entry.tensor.source_offset);
    Ok(())
}

/// Name, shape, storage kind and source dtype of the tensor.
fn write_identity(record: &mut [u8], name_offset: u32, tensor: &Tensor<'_>) -> Result<(), String> {
    put_u32(record, 0, name_offset);
    put_u16(
        record,
        4,
        u16::try_from(tensor.name.len()).map_err(|_| "KAR tensor name too long")?,
    );
    record[6] = tensor.dims.len() as u8;
    record[7] = u8::from(matches!(
        tensor.data,
        TensorData::Raw(_) | TensorData::RawFile { .. }
    ));
    for index in 0..4 {
        put_u64(
            record,
            8 + index * 8,
            tensor.dims.get(index).copied().unwrap_or(1),
        );
    }
    record[41] = tensor.source_dtype;
    Ok(())
}

fn nested_params(data: &TensorData<'_>) -> Option<NestedParams> {
    match data {
        TensorData::Nested {
            group,
            nesting,
            planes_min,
            planes_max,
            planes,
            ..
        } => Some((
            *group,
            *nesting,
            *planes_min,
            *planes_max,
            planes.len() as u8,
        )),
        TensorData::NestedFile {
            group,
            nesting,
            planes_min,
            planes_max,
            levels,
            ..
        } => Some((*group, *nesting, *planes_min, *planes_max, *levels)),
        _ => None,
    }
}

fn write_nested_fields(
    record: &mut [u8],
    entry: &Placed<'_>,
    (group, nesting, planes_min, planes_max, levels): NestedParams,
) -> Result<(), String> {
    record[42] = levels;
    record[43] = planes_min;
    record[44] = planes_max;
    record[45] = nesting;
    put_u16(record, 46, group);
    put_u64(record, 64, entry.scales_offset);
    let scales_bytes = (entry.n_padded / u64::from(group))
        .checked_mul(2)
        .ok_or("KAR scales overflow")?;
    put_u64(record, 72, scales_bytes);
    put_u64(record, 80, entry.books_offset);
    put_u64(record, 88, (1u64 << (u32::from(levels) + 2)) - 4);
    put_u64(record, 96, entry.planes_offset);
    put_u32(record, 104, entry.plane_stride);
    Ok(())
}

pub(super) fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}
pub(super) fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
pub(super) fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

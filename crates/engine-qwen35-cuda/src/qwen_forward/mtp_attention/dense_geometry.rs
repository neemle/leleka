//! Geometry and launches of the dense draft attention: causal window shape for a position, the budget of its scratch,
//! norm and rope, K/V packing, query and gate split, the attend launch and the gate application. Windows are half-
//! precision cells checked against the geometry before any launch.

use super::{
    Context, DenseGeometry, DeviceBuffer, Error, HALF_CELL, KV, NormGamma, PackedKv, Q, QGate, Result, WINDOW,
    allocate, attention_driver_error, download, download_bytes, preflight, release, upload, upload_bytes,
    validate_values,
};

pub(super) fn geometry(position: u64) -> Result<DenseGeometry> {
    if position >= crate::qwen_forward::contract::serving_cells() {
        return Err(Error::InvalidPosition);
    }
    let position = u32::try_from(position).map_err(|_| Error::InvalidPosition)?;
    let width =
        usize::try_from(position).map_err(|_| Error::Overflow)?.checked_add(1).ok_or(Error::Overflow)?.min(WINDOW);
    let half_bytes = width.checked_mul(HALF_CELL).ok_or(Error::Overflow)?;
    let scratch = width
        .div_ceil(64)
        .checked_mul(24)
        .and_then(|n| n.checked_mul(256 + 2))
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_add(256))
        .ok_or(Error::Overflow)?;
    // Two causal half windows + exact driver chunk/merge scratch + Q/output;
    // 2MiB covers all fixed norm/split/pack/gate and bounded projection tiles.
    let device_bytes = half_bytes
        .checked_mul(2)
        .and_then(|n| n.checked_add(scratch))
        .and_then(|n| n.checked_add(2 * Q * 4))
        .and_then(|n| n.checked_add(2 * 1024 * 1024))
        .ok_or(Error::Overflow)?;
    Ok(DenseGeometry { position, width, half_bytes, scratch, device_bytes })
}
pub(super) fn validate_window(keys: &[u8], values: &[u8], geometry: &DenseGeometry) -> Result<()> {
    if keys.len() != geometry.half_bytes || values.len() != geometry.half_bytes {
        return Err(Error::InvalidDimension);
    }
    for bytes in [keys, values] {
        if bytes.as_chunks::<2>().0.iter().any(|word| u16::from_le_bytes(*word) & 0x7c00 == 0x7c00) {
            return Err(Error::NonFinite);
        }
    }
    Ok(())
}
fn norm_rope_launch(
    context: &Context<'_>,
    (x, gamma_device): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    (norm, rope): (&mut DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    (position, query): (u32, bool),
) -> Result<Box<[f32]>> {
    let count = if query { Q } else { KV };
    if query { context.qsa_norm_q(x, gamma_device, norm) } else { context.qsa_norm_k(x, gamma_device, norm) }
        .map_err(attention_driver_error)?;
    download(norm, count)?;
    if query { context.qsa_rope_q(norm, position, rope) } else { context.qsa_rope_k(norm, position, rope) }
        .map_err(attention_driver_error)?;
    download(rope, count)
}
pub(super) fn norm_rope(
    context: &Context<'_>,
    values: &[f32],
    gamma: NormGamma<'_, '_>,
    position: u32,
    query: bool,
) -> Result<Box<[f32]>> {
    let count = if query { Q } else { KV };
    validate_values(values, count)?;
    validate_values(gamma.host, 256)?;
    let x = upload(context, values)?;
    let mut norm = allocate(context, count)?;
    let mut rope = allocate(context, count)?;
    let result = norm_rope_launch(context, (&x, gamma.device), (&mut norm, &mut rope), (position, query));
    let cleanup = release([x, norm, rope]);
    let result = result?;
    cleanup?;
    Ok(result)
}
fn attend_launch(
    context: &Context<'_>,
    (q, keys, values): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &DeviceBuffer<'_>),
    out: &mut DeviceBuffer<'_>,
    position: u32,
) -> Result<Box<[f32]>> {
    context
        .mtp_dense_attend_f16(q, leleka_cuda_driver::MtpDenseKv { keys, values }, out, position)
        .map_err(attention_driver_error)?;
    download(out, Q)
}
fn pack_kv_launch(
    context: &Context<'_>,
    (k, v): (&DeviceBuffer<'_>, &DeviceBuffer<'_>),
    (key, value): (&mut DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
) -> Result<PackedKv> {
    context.qsa_pack_kv(k, v, key, value).map_err(attention_driver_error)?;
    Ok((download_bytes(key, HALF_CELL)?, download_bytes(value, HALF_CELL)?))
}
pub(super) fn pack_kv(context: &Context<'_>, k: &[f32], v: &[f32]) -> Result<PackedKv> {
    validate_values(k, KV)?;
    validate_values(v, KV)?;
    let k = upload(context, k)?;
    let v = upload(context, v)?;
    let mut key = context.allocate(HALF_CELL).map_err(attention_driver_error)?;
    let mut value = context.allocate(HALF_CELL).map_err(attention_driver_error)?;
    let result = pack_kv_launch(context, (&k, &v), (&mut key, &mut value));
    let cleanup = release([k, v, key, value]);
    let result = result?;
    cleanup?;
    Ok(result)
}
pub(super) fn split(context: &Context<'_>, full: &[f32]) -> Result<QGate> {
    validate_values(full, 2 * Q)?;
    let full = upload(context, full)?;
    let mut q = allocate(context, Q)?;
    let mut gate = allocate(context, Q)?;
    let result: Result<QGate> = (|| {
        context.qsa_split_q_gate(&full, &mut q, &mut gate).map_err(attention_driver_error)?;
        Ok((download(&q, Q)?, download(&gate, Q)?))
    })();
    let cleanup = release([full, q, gate]);
    let result = result?;
    cleanup?;
    Ok(result)
}
pub(super) fn attend(
    context: &Context<'_>,
    q: &[f32],
    keys: &[u8],
    values: &[u8],
    geometry: &DenseGeometry,
) -> Result<Box<[f32]>> {
    validate_values(q, Q)?;
    validate_window(keys, values, geometry)?;
    // Actual current allocation accounting includes every live caller buffer;
    // the safe facade additionally charges all internal scratch allocations.
    preflight(context, geometry.device_bytes)?;
    let q = upload(context, q)?;
    let keys = upload_bytes(context, keys)?;
    let values = upload_bytes(context, values)?;
    let mut out = allocate(context, Q)?;
    let result = attend_launch(context, (&q, &keys, &values), &mut out, geometry.position);
    let cleanup = release([q, keys, values, out]);
    let result = result?;
    cleanup?;
    Ok(result)
}
pub(super) fn apply_gate(context: &Context<'_>, values: &[f32], gate: &[f32]) -> Result<Box<[f32]>> {
    validate_values(values, Q)?;
    validate_values(gate, Q)?;
    let x = upload(context, values)?;
    let gate = upload(context, gate)?;
    let mut out = allocate(context, Q)?;
    let result: Result<Box<[f32]>> = (|| {
        context.qsa_gate_f32(&x, &gate, &mut out).map_err(attention_driver_error)?;
        download(&out, Q)
    })();
    let cleanup = release([x, gate, out]);
    let result = result?;
    cleanup?;
    Ok(result)
}

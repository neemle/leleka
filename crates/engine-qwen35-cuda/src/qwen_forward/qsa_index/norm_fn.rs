//! Moved out of the parent module by STRA-338: fn norm, fn rope, fn split, fn pack, fn append, fn select ....

#[allow(unused_imports)]
use super::*;

pub(super) fn norm(
    context: &Context<'_>,
    x: &[f32],
    gamma: &[f32],
    which: Norm,
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<Box<[f32]>> {
    let a = upload(context, x)?;
    let owned = if resident.is_none() { Some(upload(context, gamma)?) } else { None };
    let g = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let mut y = allocate(context, x.len())?;
    match which {
        Norm::Q => context.qsa_norm_q(&a, g, &mut y),
        Norm::K => context.qsa_norm_k(&a, g, &mut y),
        Norm::Index => context.qsa_norm_index_q(&a, g, &mut y),
    }
    .map_err(driver_error)?;
    let out = download(&y, x.len())?;
    release([a, y])?;
    if let Some(v) = owned {
        v.release().map_err(driver_error)?;
    }
    Ok(out)
}
pub(super) fn rope(context: &Context<'_>, x: &[f32], p: u32, which: Norm) -> Result<Box<[f32]>> {
    let a = upload(context, x)?;
    let mut y = allocate(context, x.len())?;
    match which {
        Norm::Q => context.qsa_rope_q(&a, p, &mut y),
        Norm::K => context.qsa_rope_k(&a, p, &mut y),
        Norm::Index => context.qsa_rope_index_q(&a, p, &mut y),
    }
    .map_err(driver_error)?;
    let out = download(&y, x.len())?;
    release([a, y])?;
    Ok(out)
}
pub(super) fn split(context: &Context<'_>, full: &[f32]) -> Result<QGate> {
    validate_values(full, Q * 2)?;
    let x = upload(context, full)?;
    let mut q = allocate(context, Q)?;
    let mut g = allocate(context, Q)?;
    context.qsa_split_q_gate(&x, &mut q, &mut g).map_err(driver_error)?;
    let out = (download(&q, Q)?, download(&g, Q)?);
    release([x, q, g])?;
    Ok(out)
}
pub(super) fn pack(context: &Context<'_>, k: &[f32], v: &[f32]) -> Result<PackedKv> {
    validate_values(k, KV)?;
    validate_values(v, KV)?;
    let k = upload(context, k)?;
    let v = upload(context, v)?;
    let mut kh = context.allocate(KV * 2).map_err(driver_error)?;
    let mut vh = context.allocate(KV * 2).map_err(driver_error)?;
    context.qsa_pack_kv(&k, &v, &mut kh, &mut vh).map_err(driver_error)?;
    let out = (download_bytes(&kh, KV * 2)?, download_bytes(&vh, KV * 2)?);
    release([k, v, kh, vh])?;
    Ok(out)
}
pub(super) fn append(
    context: &Context<'_>,
    raw: &[f32],
    gamma: &[f32],
    prior: &[f32],
    p: u32,
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<Box<[f32]>> {
    validate_values(raw, 128)?;
    validate_values(gamma, 128)?;
    validate_values(prior, 512)?;
    let x = upload(context, raw)?;
    let owned = if resident.is_none() { Some(upload(context, gamma)?) } else { None };
    let g = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let old = upload(context, prior)?;
    let mut next = allocate(context, 640)?;
    context.qsa_index_append(&x, g, &old, &mut next, p).map_err(driver_error)?;
    let out = download(&next, 640)?;
    release([x, old, next])?;
    if let Some(v) = owned {
        v.release().map_err(driver_error)?;
    }
    Ok(out)
}
pub(super) fn select(context: &Context<'_>, pooled: &[f32], dead: &[f32], iq: &[f32], p: u32) -> Result<Box<[i32]>> {
    let blocks = (p as usize + 1) / 4 + 1;
    validate_values(pooled, blocks * 128)?;
    validate_values(dead, 128)?;
    validate_values(iq, 512)?;
    let keys = upload(context, pooled)?;
    let result = select_with_keys(context, &keys, dead, iq, p, false);
    let cleanup = keys.release().map_err(driver_error);
    match (result, cleanup) {
        (Ok(ids), Ok(())) => Ok(ids),
        (Err(e), _) | (_, Err(e)) => Err(e),
    }
}
pub(super) fn select_with_keys(
    context: &Context<'_>,
    keys: &DeviceBuffer<'_>,
    dead: &[f32],
    iq: &[f32],
    p: u32,
    retained: bool,
) -> Result<Box<[i32]>> {
    let blocks = (p as usize + 1) / 4 + 1;
    validate_values(dead, 128)?;
    validate_values(iq, 512)?;
    let dead = upload(context, dead)?;
    let q = upload(context, iq)?;
    let mut scores = allocate(context, blocks)?;
    if retained {
        context.qsa_block_scores_prefix(keys, &dead, &q, &mut scores, p)
    } else {
        context.qsa_block_scores(keys, &dead, &q, &mut scores, p)
    }
    .map_err(driver_error)?;
    let _checked = download(&scores, blocks)?;
    let mut ids = context.allocate(2051 * 4).map_err(driver_error)?;
    ids.copy_from(&[0xff; 2051 * 4]).map_err(driver_error)?;
    context.qsa_block_topk(&scores, &mut ids, p).map_err(driver_error)?;
    let out = read_ids(&ids, p)?;
    release([dead, q, scores, ids])?;
    Ok(out)
}
/// The selected block ids the top-k kernel left in `ids`, validated for position `p`.
fn read_ids(ids: &DeviceBuffer<'_>, p: u32) -> Result<Box<[i32]>> {
    let bytes = download_bytes(ids, 2051 * 4)?;
    let width = (p as usize + 1).min(2051);
    let mut out = reserve(width)?;
    for word in bytes[..width * 4].as_chunks::<4>().0 {
        out.push(i32::from_le_bytes(*word));
    }
    validate_ids(&out, u64::from(p) + 1)?;
    Ok(out.into_boxed_slice())
}
pub(in super::super) fn project(
    context: &Context<'_>,
    binding: &ModelBinding,
    w: &QsaWeights,
    role: QsaMatrixRole,
    x: &[f32],
    cache: Option<&DenseWeightCache<'_>>,
) -> Result<Box<[f32]>> {
    let (c, r) = w.shape(role);
    validate_values(x, c)?;
    let a = upload(context, x)?;
    let mut owned = None;
    let (matrix, kind) = if let Some(cache) = cache {
        let entry = cache.qsa(binding, w.layer())?;
        cache.qsa_matrix(entry, role)?
    } else {
        let (buffer, kind) = upload_matrix(context, binding, w, role, r)?;
        owned = Some(buffer);
        (owned.as_ref().ok_or(Error::IdentityMismatch)?, kind)
    };
    let mut y = allocate(context, r)?;
    dispatch_projection(context, matrix, &a, &mut y, kind, c, r).map_err(driver_error)?;
    let values = download(&y, r)?;
    release_projection(y, owned, a)?;
    validate_values(&values, r)?;
    Ok(values)
}
/// The role's matrix from the binding, uploaded for a projection without a cache.
fn upload_matrix<'c>(
    context: &'c Context<'_>,
    binding: &ModelBinding,
    w: &QsaWeights,
    role: QsaMatrixRole,
    rows: usize,
) -> Result<(DeviceBuffer<'c>, QsaMatrixKind)> {
    let block = binding.qsa_matrix_block(w, role, 0, rows).map_err(binding_error)?;
    let mut buffer = context.allocate(block.bytes().len()).map_err(driver_error)?;
    buffer.copy_from(block.bytes()).map_err(driver_error)?;
    Ok((buffer, block.kind()))
}
fn release_projection(y: DeviceBuffer<'_>, owned: Option<DeviceBuffer<'_>>, a: DeviceBuffer<'_>) -> Result<()> {
    y.release().map_err(driver_error)?;
    if let Some(buffer) = owned {
        buffer.release().map_err(driver_error)?;
    }
    a.release().map_err(driver_error)
}

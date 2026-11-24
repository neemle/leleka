//! Kernel runners of the QSA index path: norm, RoPE, query/gate split, K/V pack, index-key append, block scoring and
//! top-k selection, and the index-side projection. Every output is read back and checked finite or in range.

use super::{
    Context, DenseWeightCache, DeviceBuffer, Error, KV, ModelBinding, Norm, PackedKv, Q, QGate, QsaLayerProjection,
    QsaMatrixKind, QsaMatrixLayout, QsaMatrixRole, QsaWeights, Result, allocate, binding_error, dispatch_projection,
    download, download_bytes, driver_error, release, reserve, upload, validate_ids, validate_values,
};

pub(super) fn norm(
    context: &Context<'_>,
    x: &[f32],
    gamma: &[f32],
    which: Norm,
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<Box<[f32]>> {
    let a = upload(context, x)?;
    let owned = upload_gamma(context, gamma, resident)?;
    let g = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let mut y = allocate(context, x.len())?;
    run_norm(context, which, (&a, g, &mut y))?;
    let out = download(&y, x.len())?;
    release([a, y])?;
    release_gamma(owned)?;
    Ok(out)
}
/// The gamma weights uploaded for this call, unless the caller has them resident.
fn upload_gamma<'c>(
    context: &'c Context<'_>,
    gamma: &[f32],
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<Option<DeviceBuffer<'c>>> {
    Ok(if resident.is_none() { Some(upload(context, gamma)?) } else { None })
}
fn release_gamma(owned: Option<DeviceBuffer<'_>>) -> Result<()> {
    if let Some(v) = owned {
        v.release().map_err(driver_error)?;
    }
    Ok(())
}
fn run_norm(
    context: &Context<'_>,
    which: Norm,
    (a, g, y): (&DeviceBuffer<'_>, &DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
) -> Result<()> {
    match which {
        Norm::Q => context.qsa_norm_q(a, g, y),
        Norm::K => context.qsa_norm_k(a, g, y),
        Norm::Index => context.qsa_norm_index_q(a, g, y),
    }
    .map_err(driver_error)
}
/// Every `(values, count)` is finite and of its count.
fn validate_each(inputs: &[(&[f32], usize)]) -> Result<()> {
    for &(values, count) in inputs {
        validate_values(values, count)?;
    }
    Ok(())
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
    validate_each(&[(k, KV), (v, KV)])?;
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
    (raw, gamma): (&[f32], &[f32]),
    prior: &[f32],
    p: u32,
    resident: Option<&DeviceBuffer<'_>>,
) -> Result<Box<[f32]>> {
    validate_each(&[(raw, 128), (gamma, 128), (prior, 512)])?;
    let x = upload(context, raw)?;
    let owned = upload_gamma(context, gamma, resident)?;
    let g = resident.or(owned.as_ref()).ok_or(Error::IdentityMismatch)?;
    let (old, mut next) = append_scratch(context, prior)?;
    let source = leleka_cuda_driver::QsaIndexAppendSource { raw: &x, gamma: g, prior: &old };
    context.qsa_index_append(source, &mut next, p).map_err(driver_error)?;
    let out = download(&next, 640)?;
    release([x, old, next])?;
    release_gamma(owned)?;
    Ok(out)
}
/// The prior index state uploaded, and the output of the next one allocated.
fn append_scratch<'c>(context: &'c Context<'_>, prior: &[f32]) -> Result<(DeviceBuffer<'c>, DeviceBuffer<'c>)> {
    let old = upload(context, prior)?;
    let next = allocate(context, 640)?;
    Ok((old, next))
}
pub(super) fn select(context: &Context<'_>, pooled: &[f32], dead: &[f32], iq: &[f32], p: u32) -> Result<Box<[i32]>> {
    let blocks = (p as usize + 1) / 4 + 1;
    validate_values(pooled, blocks * 128)?;
    validate_values(dead, 128)?;
    validate_values(iq, 512)?;
    let keys = upload(context, pooled)?;
    let result =
        select_with_keys(context, &keys, BlockQuery { dead, index_query: iq, position: p, is_retained: false });
    let cleanup = keys.release().map_err(driver_error);
    match (result, cleanup) {
        (Ok(ids), Ok(())) => Ok(ids),
        (Err(e), _) | (_, Err(e)) => Err(e),
    }
}
/// The block-selection query of one decode position: the dead keys, the index query, the position, and whether the
/// keys are the retained resident ones (prefix scores) rather than uploaded for this call.
#[derive(Clone, Copy)]
pub(super) struct BlockQuery<'a> {
    pub(super) dead: &'a [f32],
    pub(super) index_query: &'a [f32],
    pub(super) position: u32,
    pub(super) is_retained: bool,
}

pub(super) fn select_with_keys(
    context: &Context<'_>,
    keys: &DeviceBuffer<'_>,
    query: BlockQuery<'_>,
) -> Result<Box<[i32]>> {
    let BlockQuery { dead, index_query: iq, position: p, is_retained: retained } = query;
    let blocks = (p as usize + 1) / 4 + 1;
    validate_each(&[(dead, 128), (iq, 512)])?;
    let (dead, q, scores) = score_blocks(context, keys, (dead, iq), (blocks, p, retained))?;
    let mut ids = context.allocate(2051 * 4).map_err(driver_error)?;
    ids.copy_from(&[0xff; 2051 * 4]).map_err(driver_error)?;
    context.qsa_block_topk(&scores, &mut ids, p).map_err(driver_error)?;
    let out = read_ids(&ids, p, context.serving_geometry().cells() as u64)?;
    release([dead, q, scores, ids])?;
    Ok(out)
}
/// The dead keys and the query uploaded and the block scores computed (and read back once, checked finite).
fn score_blocks<'c>(
    context: &'c Context<'_>,
    keys: &DeviceBuffer<'_>,
    (dead, iq): (&[f32], &[f32]),
    (blocks, p, retained): (usize, u32, bool),
) -> Result<(DeviceBuffer<'c>, DeviceBuffer<'c>, DeviceBuffer<'c>)> {
    let dead = upload(context, dead)?;
    let q = upload(context, iq)?;
    let mut scores = allocate(context, blocks)?;
    let image = leleka_cuda_driver::QsaPooledImage { pooled: keys, dead: &dead };
    if retained {
        context.qsa_block_scores_prefix(image, &q, &mut scores, p)
    } else {
        context.qsa_block_scores(image, &q, &mut scores, p)
    }
    .map_err(driver_error)?;
    let _checked = download(&scores, blocks)?;
    Ok((dead, q, scores))
}
/// The selected block ids the top-k kernel left in `ids`, validated for position `p`.
fn read_ids(ids: &DeviceBuffer<'_>, p: u32, bound_cells: u64) -> Result<Box<[i32]>> {
    let bytes = download_bytes(ids, 2051 * 4)?;
    let width = (p as usize + 1).min(2051);
    let mut out = reserve(width)?;
    for word in bytes[..width * 4].as_chunks::<4>().0 {
        out.push(i32::from_le_bytes(*word));
    }
    validate_ids(&out, u64::from(p) + 1, bound_cells)?;
    Ok(out.into_boxed_slice())
}
pub(in super::super) fn project(
    layer: QsaLayerProjection<'_, '_>,
    role: QsaMatrixRole,
    x: &[f32],
    cache: Option<&DenseWeightCache<'_>>,
) -> Result<Box<[f32]>> {
    let QsaLayerProjection { context, binding, weights: w } = layer;
    let (c, r) = w.shape(role);
    validate_values(x, c)?;
    let a = upload(context, x)?;
    let mut owned = None;
    let (matrix, kind) = if let Some(cache) = cache {
        cached_matrix(cache, binding, w, role)?
    } else {
        let (buffer, kind) = upload_matrix(context, binding, w, role, r)?;
        owned = Some(buffer);
        (owned.as_ref().ok_or(Error::IdentityMismatch)?, kind)
    };
    let mut y = allocate(context, r)?;
    dispatch_projection(context, matrix, &a, &mut y, QsaMatrixLayout { kind, columns: c, rows: r })
        .map_err(driver_error)?;
    finish_projection(y, owned, a, r)
}
/// The role's matrix the cache keeps resident for the layer of `w`.
fn cached_matrix<'a, 'ctx>(
    cache: &'a DenseWeightCache<'ctx>,
    binding: &ModelBinding,
    w: &QsaWeights,
    role: QsaMatrixRole,
) -> Result<(&'a DeviceBuffer<'ctx>, QsaMatrixKind)> {
    let entry = cache.qsa(binding, w.layer())?;
    cache.qsa_matrix(entry, role)
}
/// The projection read back and checked finite, after the device buffers are released.
fn finish_projection(
    y: DeviceBuffer<'_>,
    owned: Option<DeviceBuffer<'_>>,
    a: DeviceBuffer<'_>,
    rows: usize,
) -> Result<Box<[f32]>> {
    let values = download(&y, rows)?;
    release_projection(y, owned, a)?;
    validate_values(&values, rows)?;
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

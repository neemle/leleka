//! Expert math of the MTP block on uploaded activations: route on the device, routed Gate/Up/hidden/Down parts,
//! shared expert, and the original ordered combine in router slot order. Also repacks Q2_0 expert rows into the
//! separate scale and code planes of `S2Tile`.

use super::{
    Context, DeviceBuffer, Error, FF, K, ModelBinding, MoeWeightCache, MtpRole, N, Result, S2Tile, allocate,
    append_row, download, download_bytes, moe_driver_error, project, release, reserve, upload, validate_route,
    validate_values,
};

pub(super) fn route(context: &Context<'_>, logits: &[f32]) -> Result<([u32; K], [f32; K])> {
    let x = upload(context, logits)?;
    let mut ids = context.allocate(K * 4).map_err(moe_driver_error)?;
    let mut weights = allocate(context, K)?;
    let result = route_on_device(context, &x, (&mut ids, &mut weights));
    let cleanup = release([x, ids, weights]);
    let value = result?;
    cleanup?;
    Ok(value)
}
fn route_on_device(
    context: &Context<'_>,
    x: &DeviceBuffer<'_>,
    (ids, weights): (&mut DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
) -> Result<([u32; K], [f32; K])> {
    context.qwen_route_top10(x, ids, weights).map_err(moe_driver_error)?;
    let raw = download_bytes(ids, K * 4)?;
    let ids = std::array::from_fn(|i| i32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().expect("fixed IDs")));
    let weights: [f32; K] = download(weights, K)?.as_ref().try_into().map_err(|_| Error::InvalidDimension)?;
    Ok((validate_route(ids, &weights)?, weights))
}
/// The device context, model binding and expert cache the MTP routed and shared expert math runs against.
#[derive(Clone, Copy)]
pub(super) struct MtpRoutingScope<'a, 'c, 'k> {
    pub(super) context: &'a Context<'c>,
    pub(super) binding: &'a ModelBinding,
    pub(super) cache: &'a MoeWeightCache<'k>,
}
pub(super) fn compose(
    scope: MtpRoutingScope<'_, '_, '_>,
    mixed: &[f32],
    x: &DeviceBuffer<'_>,
    ids: [u32; K],
    weights: [f32; K],
) -> Result<Box<[f32]>> {
    let MtpRoutingScope { context, binding, cache } = scope;
    let parts = routed_parts(context, binding, x, ids, cache)?;
    let shared = shared(context, binding, mixed, x, cache)?;
    combine_uploaded(context, &parts, &weights, &shared)
}
pub(super) fn routed_parts(
    context: &Context<'_>,
    binding: &ModelBinding,
    x: &DeviceBuffer<'_>,
    ids: [u32; K],
    cache: &MoeWeightCache<'_>,
) -> Result<Vec<f32>> {
    let mut q = context.allocate(2720).map_err(moe_driver_error)?;
    let mut scales = allocate(context, 80)?;
    context.mtp_quantize_scaled_2560(x, &mut q, &mut scales).map_err(moe_driver_error)?;
    download(&scales, 80)?; // Must inspect FP32 scales before any dot.
    let mut parts = reserve(K * N)?;
    let scope = MtpRoutingScope { context, binding, cache };
    for expert in ids {
        let values = routed(scope, expert, &q, &scales)?;
        validate_values(&values, N)?;
        parts.extend_from_slice(&values);
    }
    release([q, scales])?;
    Ok(parts)
}
pub(super) fn combine_uploaded(
    context: &Context<'_>,
    parts: &[f32],
    weights: &[f32],
    shared: &[f32],
) -> Result<Box<[f32]>> {
    let parts = upload(context, parts)?;
    let weights = upload(context, weights)?;
    let shared = upload(context, shared)?;
    let mut out = allocate(context, N)?;
    let result: Result<Box<[f32]>> = (|| {
        // Original default DOUBLE ordered combine; parts remain router-slot order.
        context.moe_combine_f64(&parts, &weights, &shared, &mut out).map_err(moe_driver_error)?;
        download(&out, N)
    })();
    let cleanup = release([parts, weights, shared, out]);
    let result = result?;
    cleanup?;
    Ok(result)
}
pub(super) fn routed(
    scope: MtpRoutingScope<'_, '_, '_>,
    expert: u32,
    q: &DeviceBuffer<'_>,
    scales: &DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let MtpRoutingScope { context, binding, cache } = scope;
    let bank = cache.mtp_bank(binding, context)?;
    let hidden = routed_hidden(context, bank, expert, q, scales)?;
    routed_down(context, bank, expert, hidden)
}
pub(super) fn routed_hidden<'a>(
    context: &'a Context<'_>,
    bank: &DeviceBuffer<'_>,
    expert: u32,
    q: &DeviceBuffer<'_>,
    scales: &DeviceBuffer<'_>,
) -> Result<DeviceBuffer<'a>> {
    let mut gateup = allocate(context, 2 * FF)?;
    let result = context
        .mtp_s2_gate_up_full(
            leleka_cuda_driver::MtpS2SelectedExpert { bank, expert },
            leleka_cuda_driver::MtpQuantizedInput { values: q, scales },
            &mut gateup,
        )
        .map_err(moe_driver_error)
        .and_then(|()| download(&gateup, 2 * FF));
    let _finite = result?;
    let mut hidden = allocate(context, FF)?;
    context.mtp_swiglu_640(&gateup, &mut hidden).map_err(moe_driver_error)?;
    download(&hidden, FF)?;
    gateup.release().map_err(moe_driver_error)?;
    Ok(hidden)
}
pub(super) fn routed_down(
    context: &Context<'_>,
    bank: &DeviceBuffer<'_>,
    expert: u32,
    hidden: DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let mut q = context.allocate(680).map_err(moe_driver_error)?;
    let mut scales = allocate(context, 20)?;
    context.mtp_quantize_scaled_640(&hidden, &mut q, &mut scales).map_err(moe_driver_error)?;
    download(&scales, 20)?;
    hidden.release().map_err(moe_driver_error)?;
    let mut out = allocate(context, N)?;
    let result = context
        .mtp_s2_down_full(
            leleka_cuda_driver::MtpS2SelectedExpert { bank, expert },
            leleka_cuda_driver::MtpQuantizedInput { values: &q, scales: &scales },
            &mut out,
        )
        .map_err(moe_driver_error)
        .and_then(|()| download(&out, N));
    let cleanup = release([q, scales, out]);
    let values = result?;
    cleanup?;
    Ok(values)
}
pub(super) fn shared(
    context: &Context<'_>,
    binding: &ModelBinding,
    mixed: &[f32],
    x: &DeviceBuffer<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let hidden_values = shared_hidden(context, binding, mixed, cache)?;
    let shared = project(context, binding, MtpRole::SharedDown, &hidden_values, cache)?;
    let (_, _, _, scalar_weights) = cache.mtp_matrix(binding, context, MtpRole::SharedScalar)?;
    let shared = upload(context, &shared)?;
    let mut scalar = allocate(context, 1)?;
    context.moe_shared_scalar_f32_bf16(x, scalar_weights, &mut scalar).map_err(moe_driver_error)?;
    let scalar_value = download(&scalar, 1)?;
    if !(0.0..=1.0).contains(&scalar_value[0]) {
        return Err(Error::NonFinite);
    }
    scale_shared(context, shared, scalar)
}
pub(super) fn shared_hidden(
    context: &Context<'_>,
    binding: &ModelBinding,
    mixed: &[f32],
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let gate = project(context, binding, MtpRole::SharedGate, mixed, cache)?;
    let up = project(context, binding, MtpRole::SharedUp, mixed, cache)?;
    let gate = upload(context, &gate)?;
    let up = upload(context, &up)?;
    let mut hidden = allocate(context, FF)?;
    context.moe_swiglu_f32(&gate, &up, &mut hidden).map_err(moe_driver_error)?;
    let hidden_values = download(&hidden, FF)?;
    release([gate, up, hidden])?;
    Ok(hidden_values)
}
pub(super) fn scale_shared(
    context: &Context<'_>,
    shared: DeviceBuffer<'_>,
    scalar: DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let mut scaled = allocate(context, N)?;
    let result: Result<Box<[f32]>> = (|| {
        context.moe_shared_scale_f32(&shared, &scalar, &mut scaled).map_err(moe_driver_error)?;
        download(&scaled, N)
    })();
    let cleanup = release([shared, scalar, scaled]);
    let result = result?;
    cleanup?;
    Ok(result)
}
pub(super) fn gate_up_tile(gate: &[u8], up: &[u8]) -> Result<S2Tile> {
    if gate.len() != 16 * 40 * 18 || up.len() != gate.len() {
        return Err(Error::InvalidDimension);
    }
    let mut tile = S2Tile { codes: reserve(32 * 40 * 16)?, scales: reserve(32 * 40 * 2)? };
    for row in 0..16 {
        for source in [gate, up] {
            append_row(&mut tile, &source[row * 40 * 18..(row + 1) * 40 * 18])?;
        }
    }
    Ok(tile)
}
pub(super) fn down_tile(rows: &[u8]) -> Result<S2Tile> {
    if rows.len() != 64 * 10 * 18 {
        return Err(Error::InvalidDimension);
    }
    let mut tile = S2Tile { codes: reserve(64 * 10 * 16)?, scales: reserve(64 * 10 * 2)? };
    for row in rows.as_chunks::<{ 10 * 18 }>().0 {
        append_row(&mut tile, row)?;
    }
    Ok(tile)
}

//! Sealed MTP routed/shared experts; no generic Q2 projection or CPU forward.
#![allow(dead_code)]
use super::moe_weight_cache::MoeWeightCache;
use super::{
    contract::{Error, Result, Stage},
    mtp::{MtpFrame, preflight, project, reserve},
    mtp_gr::MtpMlpReady,
    qsa_index::{
        allocate, binding_error, download, download_bytes, driver_error, release, upload,
        validate_values,
    },
    session::QwenSession,
};
use crate::model_binding::qwen4exp_input::{ModelBinding, MtpKind, MtpRole};
use leleka_cuda_driver::{Context, DeviceBuffer};
use std::{cell::Cell, rc::Rc};
#[path = "mtp_expert_workspace.rs"]
pub(super) mod fixed_workspace;
#[path = "mtp_expert_transport.rs"]
mod mtp_expert_transport;
const N: usize = 2560;
const FF: usize = 640;
const K: usize = 10;
const DEVICE_PEAK: usize = 512 * 1024;

/// Only the completed finite expert path can construct this pending block.
pub(super) struct MtpBlock {
    frame: MtpFrame,
    output: Box<[f32]>,
}
impl MtpBlock {
    pub(super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(super) fn output(&self) -> &[f32] {
        &self.output
    }
}
pub(super) struct MtpExpertStage;
impl MtpExpertStage {
    pub(super) fn run(
        binding: &ModelBinding,
        input: &MtpMlpReady,
        session: &QwenSession<'_>,
        cache: &MoeWeightCache<'_>,
        failed: Rc<Cell<bool>>,
    ) -> Result<MtpBlock> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Moe,
        );
        let result = (|| {
            if failed.get() {
                return Err(Error::CudaExecution);
            }
            input.frame().validate(binding, session)?;
            validate_values(input.mixed(), N)?;
            validate_values(input.streams(), 4 * N)?;
            validate_values(input.inject(), 4)?;
            let pack = binding.mtp_weights().map_err(binding_error)?;
            // Admit all fixed dense roles before the first model row or CUDA call.
            for (role, expected) in [
                (MtpRole::Router, (MtpKind::Bf16, 512, N)),
                (MtpRole::SharedGate, (MtpKind::Q8_0, FF, N)),
                (MtpRole::SharedUp, (MtpKind::Q8_0, FF, N)),
                (MtpRole::SharedDown, (MtpKind::Q8_0, N, FF)),
                (MtpRole::SharedScalar, (MtpKind::Bf16, 1, N)),
            ] {
                if pack.dense_shape(binding, role).map_err(binding_error)? != expected {
                    return Err(Error::InvalidDimension);
                }
            }
            let context = session.mtp_context()?;
            preflight(context, DEVICE_PEAK)?;
            let logits = project(context, binding, MtpRole::Router, input.mixed(), cache)?;
            validate_values(&logits, 512)?;
            let (ids, weights) = route(context, &logits)?;
            let output = compose_bound(
                context,
                binding,
                input,
                session,
                ids,
                weights,
                cache,
                Rc::clone(&failed),
            )?;
            validate_values(&output, N)?;
            input.frame().validate(binding, session)?;
            Ok(MtpBlock {
                frame: input.frame().clone(),
                output,
            })
        })();
        if matches!(result, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        if failed.get() {
            cache.note_transport_failure();
        }
        result
    }
}
#[allow(clippy::too_many_arguments)]
fn compose_bound(
    context: &Context<'_>,
    binding: &ModelBinding,
    input: &MtpMlpReady,
    session: &QwenSession<'_>,
    ids: [u32; K],
    weights: [f32; K],
    cache: &MoeWeightCache<'_>,
    failed: Rc<Cell<bool>>,
) -> Result<Box<[f32]>> {
    // Only this current frame-bound invocation can supply the numeric helper.
    // No device product escapes to a later draft position or rollback epoch.
    let frame = input.frame().clone();
    frame.validate(binding, session)?;
    if !std::ptr::eq(context, session.mtp_context()?) {
        return Err(Error::IdentityMismatch);
    }
    cache.validate(binding, context)?;
    let bank = cache.mtp_bank(binding, context)?;
    let matrix = |role, expected| {
        let (kind, rows, columns, weights) = cache.mtp_matrix(binding, context, role)?;
        if (kind, rows, columns) != expected {
            return Err(Error::InvalidDimension);
        }
        Ok(weights)
    };
    let shared = [
        matrix(MtpRole::SharedGate, (MtpKind::Q8_0, FF, N))?,
        matrix(MtpRole::SharedUp, (MtpKind::Q8_0, FF, N))?,
        matrix(MtpRole::SharedDown, (MtpKind::Q8_0, N, FF))?,
        matrix(MtpRole::SharedScalar, (MtpKind::Bf16, 1, N))?,
    ];
    let values = if cache.requires_iq3_mmq_admission() {
        cache.compose_fixed_mtp_experts(
            binding,
            context,
            &frame,
            session,
            bank,
            shared,
            input.mixed(),
            ids,
            weights,
            failed,
        )?
    } else {
        mtp_expert_transport::compose(context, bank, shared, input.mixed(), ids, weights, failed)?
    };
    frame.validate(binding, session)?;
    if !frame.same(input.frame()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(values)
}
fn moe_driver_error(error: leleka_cuda_driver::Error) -> Error {
    match driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::MoeExpert),
        other => other,
    }
}
fn validate_route(ids: [i32; K], weights: &[f32]) -> Result<[u32; K]> {
    validate_values(weights, K)?;
    let mut result = [0u32; K];
    for (slot, id) in ids.into_iter().enumerate() {
        let id = u32::try_from(id).map_err(|_| Error::InvalidExpert)?;
        if id >= 512 || result[..slot].contains(&id) {
            return Err(Error::InvalidExpert);
        }
        if !(0.0..=1.0).contains(&weights[slot]) {
            return Err(Error::NonFinite);
        }
        result[slot] = id;
    }
    Ok(result)
}
fn route(context: &Context<'_>, logits: &[f32]) -> Result<([u32; K], [f32; K])> {
    let x = upload(context, logits)?;
    let mut ids = context.allocate(K * 4).map_err(moe_driver_error)?;
    let mut weights = allocate(context, K)?;
    let result: Result<([u32; K], [f32; K])> = (|| {
        context
            .qwen_route_top10(&x, &mut ids, &mut weights)
            .map_err(moe_driver_error)?;
        let raw = download_bytes(&ids, K * 4)?;
        let ids = std::array::from_fn(|i| {
            i32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().expect("fixed IDs"))
        });
        let weights: [f32; K] = download(&weights, K)?
            .as_ref()
            .try_into()
            .map_err(|_| Error::InvalidDimension)?;
        Ok((validate_route(ids, &weights)?, weights))
    })();
    let cleanup = release([x, ids, weights]);
    let value = result?;
    cleanup?;
    Ok(value)
}
fn compose(
    context: &Context<'_>,
    binding: &ModelBinding,
    mixed: &[f32],
    x: &DeviceBuffer<'_>,
    ids: [u32; K],
    weights: [f32; K],
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let mut q = context.allocate(2720).map_err(moe_driver_error)?;
    let mut scales = allocate(context, 80)?;
    context
        .mtp_quantize_scaled_2560(x, &mut q, &mut scales)
        .map_err(moe_driver_error)?;
    download(&scales, 80)?; // Must inspect FP32 scales before any dot.
    let mut parts = reserve(K * N)?;
    for expert in ids {
        let values = routed(context, binding, expert, &q, &scales, cache)?;
        validate_values(&values, N)?;
        parts.extend_from_slice(&values);
    }
    release([q, scales])?;
    let shared = shared(context, binding, mixed, x, cache)?;
    let parts = upload(context, &parts)?;
    let weights = upload(context, &weights)?;
    let shared = upload(context, &shared)?;
    let mut out = allocate(context, N)?;
    let result: Result<Box<[f32]>> = (|| {
        // Original default DOUBLE ordered combine; parts remain router-slot order.
        context
            .moe_combine_f64(&parts, &weights, &shared, &mut out)
            .map_err(moe_driver_error)?;
        download(&out, N)
    })();
    let cleanup = release([parts, weights, shared, out]);
    let result = result?;
    cleanup?;
    Ok(result)
}
fn routed(
    context: &Context<'_>,
    binding: &ModelBinding,
    expert: u32,
    q: &DeviceBuffer<'_>,
    scales: &DeviceBuffer<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let bank = cache.mtp_bank(binding, context)?;
    let mut gateup = allocate(context, 2 * FF)?;
    let result = context
        .mtp_s2_gate_up_full(bank, expert, q, scales, &mut gateup)
        .map_err(moe_driver_error)
        .and_then(|()| download(&gateup, 2 * FF));
    let _finite = result?;
    let mut hidden = allocate(context, FF)?;
    context
        .mtp_swiglu_640(&gateup, &mut hidden)
        .map_err(moe_driver_error)?;
    download(&hidden, FF)?;
    gateup.release().map_err(moe_driver_error)?;
    let mut q = context.allocate(680).map_err(moe_driver_error)?;
    let mut scales = allocate(context, 20)?;
    context
        .mtp_quantize_scaled_640(&hidden, &mut q, &mut scales)
        .map_err(moe_driver_error)?;
    download(&scales, 20)?;
    hidden.release().map_err(moe_driver_error)?;
    let mut out = allocate(context, N)?;
    let result = context
        .mtp_s2_down_full(bank, expert, &q, &scales, &mut out)
        .map_err(moe_driver_error)
        .and_then(|()| download(&out, N));
    let cleanup = release([q, scales, out]);
    let values = result?;
    cleanup?;
    Ok(values)
}
fn shared(
    context: &Context<'_>,
    binding: &ModelBinding,
    mixed: &[f32],
    x: &DeviceBuffer<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<Box<[f32]>> {
    let gate = project(context, binding, MtpRole::SharedGate, mixed, cache)?;
    let up = project(context, binding, MtpRole::SharedUp, mixed, cache)?;
    let gate = upload(context, &gate)?;
    let up = upload(context, &up)?;
    let mut hidden = allocate(context, FF)?;
    context
        .moe_swiglu_f32(&gate, &up, &mut hidden)
        .map_err(moe_driver_error)?;
    let hidden_values = download(&hidden, FF)?;
    release([gate, up, hidden])?;
    let shared = project(context, binding, MtpRole::SharedDown, &hidden_values, cache)?;
    let (_, _, _, scalar_weights) = cache.mtp_matrix(binding, context, MtpRole::SharedScalar)?;
    let shared = upload(context, &shared)?;
    let mut scalar = allocate(context, 1)?;
    context
        .moe_shared_scalar_f32_bf16(x, scalar_weights, &mut scalar)
        .map_err(moe_driver_error)?;
    let scalar_value = download(&scalar, 1)?;
    if !(0.0..=1.0).contains(&scalar_value[0]) {
        return Err(Error::NonFinite);
    }
    let mut scaled = allocate(context, N)?;
    let result: Result<Box<[f32]>> = (|| {
        context
            .moe_shared_scale_f32(&shared, &scalar, &mut scaled)
            .map_err(moe_driver_error)?;
        download(&scaled, N)
    })();
    let cleanup = release([shared, scalar, scaled]);
    let result = result?;
    cleanup?;
    Ok(result)
}
/// Lossless byte layout only: Q2_0[half2,codes16] into separate source planes.
struct S2Tile {
    codes: Vec<u8>,
    scales: Vec<u8>,
}
fn gate_up_tile(gate: &[u8], up: &[u8]) -> Result<S2Tile> {
    if gate.len() != 16 * 40 * 18 || up.len() != gate.len() {
        return Err(Error::InvalidDimension);
    }
    let mut tile = S2Tile {
        codes: reserve(32 * 40 * 16)?,
        scales: reserve(32 * 40 * 2)?,
    };
    for row in 0..16 {
        for source in [gate, up] {
            append_row(&mut tile, &source[row * 40 * 18..(row + 1) * 40 * 18])?;
        }
    }
    Ok(tile)
}
fn down_tile(rows: &[u8]) -> Result<S2Tile> {
    if rows.len() != 64 * 10 * 18 {
        return Err(Error::InvalidDimension);
    }
    let mut tile = S2Tile {
        codes: reserve(64 * 10 * 16)?,
        scales: reserve(64 * 10 * 2)?,
    };
    for row in rows.as_chunks::<{ 10 * 18 }>().0 {
        append_row(&mut tile, row)?;
    }
    Ok(tile)
}
fn append_row(tile: &mut S2Tile, row: &[u8]) -> Result<()> {
    for block in row.as_chunks::<18>().0 {
        let half = u16::from_le_bytes([block[0], block[1]]);
        if half & 0x7c00 == 0x7c00 {
            return Err(Error::NonFinite);
        }
        tile.scales.extend_from_slice(&block[..2]);
        tile.codes.extend_from_slice(&block[2..]);
    }
    Ok(())
}
#[cfg(test)]
mod tests;

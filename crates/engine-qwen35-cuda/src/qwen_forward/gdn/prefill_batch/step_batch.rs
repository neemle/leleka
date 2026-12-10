//! The phases of `GdnStage::step_chunk_batch`: check the window, gather its genuine rows, resolve the layer's
//! resident matrices, run the closed batch program and settle. Edges are minted only after the whole batch drained
//! finite and the chunk device adopted the final state; a refusal marks the chunk device and, on CUDA failure, the
//! transport.
use crate::qwen_forward::gdn::shape_of;

use super::{
    BoundLayerKind, Buffers, ChunkReady, Context, DenseWeightCache, DeviceBuffer, Dimension, Error, GDN_BATCH_EPSILON,
    GdnBatchResources, GdnChunkDevice, GdnChunkMicro, GdnGemm, GdnMatrixKind, GdnMatrixRole, GdnNativeFormat, LayerId,
    ModelBinding, Result, Stage, TokenLayer, download, driver_error, f32_bytes, native_format, validate_values,
    GdnShape,
};
use crate::qwen_forward::dense_weight_cache::GdnResident;
use leleka_cuda_driver::GdnBatchPrefix;
use std::cell::Cell;

/// The layer's resident GDN device operands as the batch program needs them.
pub(super) struct GdnOperands<'a, 'ctx> {
    qkv: &'a DeviceBuffer<'ctx>,
    z: &'a DeviceBuffer<'ctx>,
    out: &'a DeviceBuffer<'ctx>,
    alpha: &'a DeviceBuffer<'ctx>,
    beta: &'a DeviceBuffer<'ctx>,
    aux: [&'a DeviceBuffer<'ctx>; 4],
    formats: [GdnNativeFormat; 3],
}

/// The window size, chunk state, layer and GDN descriptor must be this binding's own.
pub(super) fn check_gdn_window(
    binding: &ModelBinding,
    layer: LayerId,
    tokens: usize,
    capacity: usize,
    owner: &GdnChunkDevice<'_>,
) -> Result<()> {
    if tokens == 0 || tokens > capacity || owner.is_verification() {
        return Err(Error::IdentityMismatch);
    }
    let expected = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(binding.layer_count()))?)?;
    if expected != layer {
        return Err(Error::IdentityMismatch);
    }
    let descriptor = binding.ordered_layers().get(layer.get() as usize).ok_or(Error::InvalidLayer)?;
    if descriptor.index() != layer.get() || descriptor.kind() != BoundLayerKind::Gdn {
        return Err(Error::InvalidLayer);
    }
    Ok(())
}

/// Genuine rows only: each row's layer and identity match its input, with finite mixed values.
pub(super) fn gather_gdn_rows(
    micro: &GdnChunkMicro,
    layer: LayerId,
    shape: GdnShape,
) -> Result<(Vec<f32>, Vec<TokenLayer>)> {
    let tokens = micro.len();
    let mut host = Vec::new();
    host.try_reserve_exact(tokens * shape.mixed).map_err(|_| Error::InputAllocation)?;
    let mut identities = Vec::new();
    identities.try_reserve_exact(tokens).map_err(|_| Error::InputAllocation)?;
    for local in 0..tokens {
        let row = micro.row(local)?;
        let input = micro.input(local)?;
        if row.identity().layer() != layer || row.identity() != input.identity() {
            return Err(Error::IdentityMismatch);
        }
        validate_values(input.mixed(), shape.mixed)?;
        host.extend_from_slice(input.mixed());
        identities.push(input.identity());
    }
    Ok((host, identities))
}

/// The original prompt path normalizes with its own constant.
fn check_gdn_epsilon(resident: &GdnResident) -> Result<()> {
    if resident.weights.epsilon().to_bits() != GDN_BATCH_EPSILON.to_bits() {
        return Err(Error::Unsupported(Stage::Gdn));
    }
    Ok(())
}

/// Every matrix must have its expected shape.
fn check_gdn_shapes(resident: &GdnResident, shape: GdnShape) -> Result<()> {
    let GdnShape { mixed, channels, values, heads, .. } = shape;
    for (role, columns, rows_) in [
        (GdnMatrixRole::Qkv, mixed, channels),
        (GdnMatrixRole::Z, mixed, values),
        (GdnMatrixRole::Out, values, mixed),
        (GdnMatrixRole::Alpha, mixed, heads),
        (GdnMatrixRole::Beta, mixed, heads),
    ] {
        if resident.weights.shape(role) != (columns, rows_) {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}

pub(super) fn gdn_operands<'a, 'ctx>(
    cache: &'a DenseWeightCache<'ctx>,
    resident: &'a GdnResident,
    shape: GdnShape,
) -> Result<GdnOperands<'a, 'ctx>> {
    check_gdn_epsilon(resident)?;
    let aux = cache.gdn_aux(resident)?;
    let ([qkv, z, out, alpha, beta], [qkv_kind, z_kind, out_kind]) = gdn_matrices(cache, resident)?;
    let formats = [native_format(qkv_kind)?, native_format(z_kind)?, native_format(out_kind)?];
    check_gdn_shapes(resident, shape)?;
    Ok(GdnOperands { qkv, z, out, alpha, beta, aux, formats })
}

type GdnMatrices<'a, 'ctx> = ([&'a DeviceBuffer<'ctx>; 5], [GdnMatrixKind; 3]);

/// The five resident matrices (Qkv, Z, Out, Alpha, Beta) and the kinds of the three projections; Alpha and Beta
/// must be BF16.
fn gdn_matrices<'a, 'ctx>(
    cache: &'a DenseWeightCache<'ctx>,
    resident: &'a GdnResident,
) -> Result<GdnMatrices<'a, 'ctx>> {
    let (qkv, qkv_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Qkv)?;
    let (z, z_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Z)?;
    let (out, out_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Out)?;
    let (alpha, alpha_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Alpha)?;
    let (beta, beta_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Beta)?;
    if alpha_kind != GdnMatrixKind::Bf16 || beta_kind != GdnMatrixKind::Bf16 {
        return Err(Error::Unsupported(Stage::Gdn));
    }
    Ok(([qkv, z, out, alpha, beta], [qkv_kind, z_kind, out_kind]))
}

/// Allocate the exact-T bank; a refusal marks the chunk device and, on a CUDA failure, the transport.
pub(super) fn prepare_or_refuse<'ctx>(
    resources: &mut GdnBatchResources<'ctx>,
    context: &'ctx Context<'ctx>,
    tokens: usize,
    failed: &Cell<bool>,
    owner: &mut GdnChunkDevice<'ctx>,
) -> Result<()> {
    if let Err(primary) = resources.prepare_buffers(context, tokens) {
        if primary == Error::CudaExecution {
            failed.set(true);
        }
        owner.refuse(primary);
        return Err(primary);
    }
    Ok(())
}

/// The state operands and host byte images of one window.
pub(super) struct WindowBytes<'a, 'ctx> {
    pub(super) state: &'a DeviceBuffer<'ctx>,
    pub(super) next_state: &'a DeviceBuffer<'ctx>,
    pub(super) mixed: Vec<u8>,
    pub(super) history: Vec<u8>,
}

/// The state operands and the history/mixed byte images of one window.
pub(super) fn window_bytes<'a, 'ctx>(
    binding: &ModelBinding,
    micro: &GdnChunkMicro,
    owner: &'a GdnChunkDevice<'ctx>,
    host: &[f32],
) -> Result<WindowBytes<'a, 'ctx>> {
    let (state, next_state) = owner.micro_operands(micro, &binding.identity())?;
    let (history, mixed) = (f32_bytes(owner.history()?)?, f32_bytes(host)?);
    Ok(WindowBytes { state, next_state, mixed, history })
}

/// Upload, run the closed GDN program and read back the next history and the Out projection.
pub(super) fn run_gdn_program<'ctx, G: GdnGemm>(
    resources: &mut GdnBatchResources<'ctx>,
    gemm: &G,
    tokens: usize,
    ops: &GdnOperands<'_, 'ctx>,
    bytes: &WindowBytes<'_, 'ctx>,
) -> Result<(Box<[f32]>, Box<[f32]>)> {
    let resources_context = resources.context;
    let GdnBatchResources { batch, scratch, buffers, .. } = &mut *resources;
    let buffers = buffers.as_mut().ok_or(Error::IdentityMismatch)?;
    buffers.mixed.copy_from(&bytes.mixed).map_err(driver_error)?;
    buffers.history.copy_from(&bytes.history).map_err(driver_error)?;
    let batch = batch.as_mut().ok_or(Error::IdentityMismatch)?;
    let scratch = scratch.as_ref().ok_or(Error::IdentityMismatch)?;
    let mut prefix = batch.begin(tokens, gemm).map_err(driver_error)?;
    let program = launch_program(&mut prefix, buffers, scratch, ops, bytes);
    // `finish` drains what was admitted and itself returns the latched admission error only when the drain showed no
    // numerical refusal, so an earlier non-finite stage outranks a later admission error.
    let _ = program;
    let completion = prefix.finish().map_err(driver_error)?;
    let next_history = completion.into_next_history().map_err(|_| Error::NonFinite)?;
    let output = download(&buffers.bo, tokens * shape_of(resources_context).mixed)?;
    Ok((next_history, output))
}

fn launch_program<'l, 'ctx>(
    prefix: &mut GdnBatchPrefix<'l, 'ctx>,
    buffers: &'l Buffers<'ctx>,
    scratch: &'l DeviceBuffer<'ctx>,
    ops: &'l GdnOperands<'l, 'ctx>,
    bytes: &'l WindowBytes<'l, 'ctx>,
) -> std::result::Result<(), leleka_cuda_driver::Error> {
    let [qkv_format, z_format, out_format] = ops.formats;
    prefix.pack_mixed(&buffers.mixed, &buffers.mixed_h, &buffers.mixed_bf, buffers.mixed_bf_lo.as_ref())?;
    prefix.project_qkv(qkv_format, ops.qkv, scratch, &buffers.qkv)?;
    prefix.project_z(z_format, ops.z, scratch, &buffers.z)?;
    prefix.project_alpha_beta(ops.alpha, ops.beta, &buffers.ab)?;
    prefix.gates(ops.aux[1], ops.aux[2], &buffers.gate, &buffers.beta)?;
    prefix.conv(&buffers.history, ops.aux[0], &buffers.next_history, &buffers.h)?;
    prefix.l2()?;
    prefix.recurrence(bytes.state, bytes.next_state, &buffers.y)?;
    prefix.out_norm(ops.aux[3], &buffers.y16)?;
    prefix.project_out(out_format, ops.out, scratch, &buffers.bo)
}

/// Latches the actor-wide failure flag when CUDA execution refused the batched program.
pub(super) fn latch_cuda_failure(operation: &Result<(Box<[f32]>, Box<[f32]>)>, failed: &Cell<bool>) {
    if matches!(operation, Err(Error::CudaExecution)) {
        failed.set(true);
    }
}

/// Clean completion leaves this exact-T bank reusable by the next layer/micro. On uncertainty it stays owned until
/// poisoned-context cleanup; nothing is freed or reissued ahead of the driver's drain. All edges are minted only
/// after the whole batch drained finite and the chunk device adopted the final state.
pub(super) fn settle_gdn<'ctx>(
    operation: Result<(Box<[f32]>, Box<[f32]>)>,
    owner: &mut GdnChunkDevice<'ctx>,
    micro: &GdnChunkMicro,
    binding: &ModelBinding,
    identities: Vec<TokenLayer>,
) -> Result<Vec<ChunkReady>> {
    let (history, output) = match operation {
        Ok(values) => values,
        Err(primary) => {
            owner.refuse(primary);
            return Err(primary);
        }
    };
    let mixed = GdnShape::of(binding.dims()).mixed;
    let edges = owner.finish_micro(micro, &binding.identity(), history)?;
    let mut ready = Vec::new();
    ready.try_reserve_exact(identities.len()).map_err(|_| Error::InputAllocation)?;
    for ((edge, identity), row_output) in edges.into_iter().zip(identities).zip(output.chunks_exact(mixed)) {
        let mut values = Vec::new();
        values.try_reserve_exact(mixed).map_err(|_| Error::InputAllocation)?;
        values.extend_from_slice(row_output);
        ready.push(ChunkReady::from_batch(identity, binding.identity(), values.into_boxed_slice(), edge));
    }
    Ok(ready)
}

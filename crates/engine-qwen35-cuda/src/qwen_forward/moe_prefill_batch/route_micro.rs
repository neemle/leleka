//! Validation and device phases of `MoePrefillStage::route_shared_micro` (STRA-338 size: extract-method only).

use super::{
    Buffers, CombineInput, DeviceBuffer, Dimension, EXPERTS, Error, GdnNativeFormat, GemmRef, GrRole, LayerId, MIXED,
    MOE_BATCH_MAX_TOKENS, ModelBinding, MoeMicroProducts, MoePrefillResources, MoeRouteBatch, ResidualReady, Result,
    RouteRow, SELECTED, SharedWeights, TokenLayer, down_format, driver_error, gate_up_format, validate_descriptors,
    validate_route_row,
};
use leleka_cuda_driver::MoeBatchPrefix;

/// The validated host side of one window: the packed mixed rows, their identities and the shared formats.
pub(super) struct MicroPlan {
    pub(super) tokens: usize,
    pub(super) host: Vec<f32>,
    pub(super) identities: Vec<TokenLayer>,
    pub(super) formats: [GdnNativeFormat; 3],
    pub(super) with_combine: bool,
}

/// The device-side operands of the route program.
pub(super) struct MicroInputs<'a, 'ctx> {
    pub(super) router: &'a DeviceBuffer<'a>,
    pub(super) weights: &'a SharedWeights<'a, 'ctx>,
    pub(super) combine: Option<&'a CombineInput<'a, 'ctx>>,
    pub(super) formats: [GdnNativeFormat; 3],
    pub(super) tokens: usize,
}

/// The router matrix, shared-expert weights and optional combine inputs a window is validated against.
#[derive(Clone, Copy)]
pub(in crate::qwen_forward) struct WindowOperands<'a, 'ctx> {
    pub(in crate::qwen_forward) router: &'a DeviceBuffer<'a>,
    pub(in crate::qwen_forward) weights: &'a SharedWeights<'a, 'ctx>,
    pub(in crate::qwen_forward) combine: Option<&'a CombineInput<'a, 'ctx>>,
}

/// The routed-down inputs of the deferred combine and the output buffer it writes.
pub(super) struct CombineOperands<'a, 'ctx> {
    pub(super) combine: &'a CombineInput<'a, 'ctx>,
    pub(super) bo: &'a DeviceBuffer<'ctx>,
}

/// Validate everything before the first device allocation.
pub(super) fn validate_micro<'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    reads: &[&ResidualReady],
    operands: WindowOperands<'_, 'ctx>,
) -> Result<MicroPlan> {
    let WindowOperands { router, weights, combine } = operands;
    let tokens = reads.len();
    check_window(binding, layer, tokens)?;
    let (host, identities) = gather_reads(binding, layer, reads)?;
    let formats = check_shared(weights, layer)?;
    if router.len() != EXPERTS * MIXED * 2 {
        return Err(Error::InvalidDimension);
    }
    if let Some(input) = combine
        && (input.slot.len() != tokens * SELECTED || input.dm.len() != tokens * SELECTED * MIXED * 4)
    {
        return Err(Error::InvalidDimension);
    }
    Ok(MicroPlan { tokens, host, identities, formats, with_combine: combine.is_some() })
}

/// The window size, layer and expert counts must be this binding's own.
fn check_window(binding: &ModelBinding, layer: LayerId, tokens: usize) -> Result<()> {
    check_window_size(binding, layer, tokens)?;
    // The layer's router weights must be this binding's own (as in `route_from_ffn`).
    let route_weights = binding.moe_route_weights(layer.get()).map_err(|_| Error::IdentityMismatch)?;
    if !route_weights.matches(&binding.identity(), layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}

/// Genuine reads only: origin, layer, and strictly consecutive positions.
fn gather_reads(
    binding: &ModelBinding,
    layer: LayerId,
    reads: &[&ResidualReady],
) -> Result<(Vec<f32>, Vec<TokenLayer>)> {
    let tokens = reads.len();
    let mut host = Vec::new();
    host.try_reserve_exact(tokens * MIXED).map_err(|_| Error::InputAllocation)?;
    let mut identities: Vec<TokenLayer> = Vec::new();
    identities.try_reserve_exact(tokens).map_err(|_| Error::InputAllocation)?;
    for read in reads {
        let identity = read_identity(binding, layer, read, identities.last().copied())?;
        host.extend_from_slice(read.mixed());
        identities.push(identity);
    }
    Ok((host, identities))
}

fn read_identity(
    binding: &ModelBinding,
    layer: LayerId,
    read: &ResidualReady,
    previous: Option<TokenLayer>,
) -> Result<TokenLayer> {
    read.validate_origin(&binding.identity(), GrRole::Ffn(layer.get()))?;
    let identity = read.identity();
    if identity.layer() != layer {
        return Err(Error::IdentityMismatch);
    }
    if let Some(previous) = previous
        && previous.position().get().checked_add(1) != Some(identity.position().get())
    {
        return Err(Error::IdentityMismatch);
    }
    let values = read.mixed();
    if values.len() != MIXED {
        return Err(Error::InvalidDimension);
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(identity)
}

/// The shared expert's real descriptors, sizes and formats. `validate_descriptors` makes all four keys agree; they
/// must also be THIS layer's, before any CUDA write.
fn check_shared(weights: &SharedWeights<'_, '_>, layer: LayerId) -> Result<[GdnNativeFormat; 3]> {
    validate_descriptors(weights.keys)?;
    if weights.keys.iter().any(|key| key.layer != layer.get()) {
        return Err(Error::IdentityMismatch);
    }
    for (buffer, key) in weights.buffers.iter().zip(weights.keys) {
        if buffer.len() != key.bytes {
            return Err(Error::IdentityMismatch);
        }
    }
    Ok([gate_up_format(weights.keys[0])?, gate_up_format(weights.keys[1])?, down_format(weights.keys[2])?])
}

/// Upload the mixed rows and run the closed route program; `finish` drains what was admitted and itself returns the
/// latched admission error only when the drain showed no numerical refusal, so an earlier non-finite stage outranks a
/// later admission error.
pub(super) fn route_on_device<'ctx>(
    mut buffers: Buffers<'ctx>,
    resources: &mut MoePrefillResources<'ctx>,
    gemm: GemmRef<'_>,
    inputs: &MicroInputs<'_, 'ctx>,
    mixed_bytes: &[u8],
) -> Result<(Buffers<'ctx>, MoeRouteBatch)> {
    match launch_route(&mut buffers, resources, gemm, inputs, mixed_bytes) {
        Ok(route) => Ok((buffers, route)),
        Err(primary) => {
            let _ = buffers.release();
            Err(primary)
        }
    }
}

fn launch_route<'ctx>(
    buffers: &mut Buffers<'ctx>,
    resources: &mut MoePrefillResources<'ctx>,
    gemm: GemmRef<'_>,
    inputs: &MicroInputs<'_, 'ctx>,
    mixed_bytes: &[u8],
) -> Result<MoeRouteBatch> {
    buffers.mixed.copy_from(mixed_bytes).map_err(driver_error)?;
    let MoePrefillResources { batch, scratch, .. } = &mut *resources;
    let batch = batch.as_mut().ok_or(Error::IdentityMismatch)?;
    let scratch = scratch.as_ref().ok_or(Error::IdentityMismatch)?;
    let mut prefix = batch.begin(inputs.tokens, gemm).map_err(driver_error)?;
    let program = launch_program(&mut prefix, buffers, scratch, inputs);
    let _ = program;
    let completion = prefix.finish().map_err(driver_error)?;
    completion.into_route().map_err(|_| Error::NonFinite)
}

fn launch_program<'l, 'ctx>(
    prefix: &mut MoeBatchPrefix<'l, 'ctx>,
    b: &'l Buffers<'ctx>,
    scratch: &'l DeviceBuffer<'ctx>,
    inputs: &'l MicroInputs<'l, 'ctx>,
) -> std::result::Result<(), leleka_cuda_driver::Error> {
    let (weights, [gate_format, up_format, down]) = (inputs.weights, inputs.formats);
    prefix.pack_mixed(&b.mixed, &b.mixed_h, &b.mixed_bf, b.mixed_bf_lo.as_ref())?;
    prefix.route(inputs.router, &b.logits, &b.ids, &b.weights)?;
    prefix.shared_gate(gate_format, weights.buffers[0], scratch, &b.sgate)?;
    prefix.shared_up(up_format, weights.buffers[1], scratch, &b.sup)?;
    prefix.swiglu(&b.sh_h)?;
    prefix.shared_down(down, weights.buffers[2], scratch, &b.shared)?;
    prefix.shared_scalar(weights.buffers[3], &b.sg)?;
    if let (Some(input), Some(bo)) = (inputs.combine, b.bo.as_ref()) {
        prefix.combine(input.dm, input.slot, bo)?;
    }
    Ok(())
}

/// One validated `RouteRow` per window row, in order.
pub(super) fn assemble_rows(
    binding: &ModelBinding,
    layer: LayerId,
    route: &MoeRouteBatch,
    identities: Vec<TokenLayer>,
    rows: &mut Vec<RouteRow>,
) -> Result<()> {
    if route.ids.len() != identities.len() * SELECTED || route.weights.len() != identities.len() * SELECTED {
        return Err(Error::InvalidDimension);
    }
    for (index, identity) in identities.into_iter().enumerate() {
        let ids: [i32; SELECTED] = std::array::from_fn(|k| route.ids[index * SELECTED + k]);
        let row_weights: [f32; SELECTED] = std::array::from_fn(|k| route.weights[index * SELECTED + k]);
        validate_route_row(&ids, &row_weights)?;
        rows.push(RouteRow {
            binding: binding.identity(),
            origin: GrRole::Ffn(layer.get()),
            identity,
            ids,
            weights: row_weights,
            _sealed: (),
        });
    }
    Ok(())
}

/// Assemble the validated rows and hand the buffers' outputs to the products; the buffers are released on failure.
pub(super) fn assemble_products<'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    mut buffers: Buffers<'ctx>,
    route: &MoeRouteBatch,
    plan: MicroPlan,
) -> Result<MoeMicroProducts<'ctx>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(plan.tokens).map_err(|_| Error::InputAllocation)?;
    if let Err(primary) = assemble_rows(binding, layer, route, plan.identities, &mut rows) {
        let _ = buffers.release();
        return Err(primary);
    }
    let ((shared, sg, bo, route_weights), internal) = buffers.into_outputs(!plan.with_combine);
    let products = MoeMicroProducts { rows, shared: Some(shared), sg: Some(sg), bo, route_weights };
    if let Err(error) = internal {
        drop(products);
        return Err(error);
    }
    Ok(products)
}

/// The combine window: size, layer, expert counts, the products' own origin and the operand shapes. Returns the
/// token count.
pub(super) fn check_combine_window<'ctx>(
    binding: &ModelBinding,
    layer: LayerId,
    expected: &[TokenLayer],
    products: &MoeMicroProducts<'ctx>,
    combine: &CombineInput<'_, 'ctx>,
) -> Result<usize> {
    let tokens = expected.len();
    check_window_size(binding, layer, tokens)?;
    // The window's own origin: actual binding, FFN role of this layer, exactly the caller's rows.
    products.validate_window(&binding.identity(), layer, expected)?;
    if products.bo.is_some() || products.route_weights.is_none() {
        return Err(Error::IdentityMismatch);
    }
    if combine.slot.len() != tokens * SELECTED || combine.dm.len() != tokens * SELECTED * MIXED * 4 {
        return Err(Error::InvalidDimension);
    }
    Ok(tokens)
}

/// The window size, layer and expert counts.
fn check_window_size(binding: &ModelBinding, layer: LayerId, tokens: usize) -> Result<()> {
    if tokens == 0 || tokens > MOE_BATCH_MAX_TOKENS {
        return Err(Error::IdentityMismatch);
    }
    let checked = LayerId::new(u64::from(layer.get()), Dimension::new(u64::from(binding.layer_count()))?)?;
    if checked != layer {
        return Err(Error::IdentityMismatch);
    }
    if binding.expert_count() != EXPERTS as u32 || binding.expert_used_count() != SELECTED as u32 {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}

/// Run the closed Original-combine program over the window's own drained products. As in `route_shared_micro`,
/// `finish` alone decides, so an admission error here is reported only when the drain showed no numerical refusal.
pub(super) fn combine_on_device<'ctx>(
    resources: &mut MoePrefillResources<'ctx>,
    products: &MoeMicroProducts<'ctx>,
    tokens: usize,
    gemm: GemmRef<'_>,
    operands: CombineOperands<'_, 'ctx>,
) -> Result<()> {
    let CombineOperands { combine, bo } = operands;
    let batch = resources.batch.as_mut().ok_or(Error::IdentityMismatch)?;
    let route_weights = products.route_weights.as_ref().ok_or(Error::IdentityMismatch)?;
    let shared = products.shared.as_ref().ok_or(Error::IdentityMismatch)?;
    let sg = products.sg.as_ref().ok_or(Error::IdentityMismatch)?;
    let mut prefix = batch.begin_combine(tokens, gemm).map_err(driver_error)?;
    let _ = prefix.combine_from(
        leleka_cuda_driver::MoeCombineInputs { route_weights, shared, sg },
        combine.dm,
        combine.slot,
        bo,
    );
    let completion = prefix.finish().map_err(driver_error)?;
    if completion.numerical_refusal().is_some() {
        return Err(Error::NonFinite);
    }
    Ok(())
}

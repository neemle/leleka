//! Final chain of the MTP draft step: the MTP block output and MLP streams are normalized, gated and injected into
//! the draft's final mixed row (`MtpDraftFinal`). Frame, finiteness and dense-shape admission precede any launch. The
//! legacy host-transfer chain stays as the numerical baseline that the retained chain is proved against, never as a
//! fallback.

use super::{
    Cell, Context, Error, FINAL_PEAK, H, ModelBinding, MoeWeightCache, MtpBlock, MtpDraftFinal, MtpFinalMixed, MtpKind,
    MtpMlpReady, MtpRole, N, QwenSession, Rc, Result, STREAMS, admit_role, allocate, download, driver_error,
    f32_weights, mtp_final_transport, preflight, project, release, upload, validate_values,
};

/// Frame, finiteness and dense-shape admission shared by the retained and the legacy final chain.
fn admit_final_inputs(
    binding: &ModelBinding,
    block: &MtpBlock,
    input: &MtpMlpReady,
    session: &QwenSession<'_>,
) -> Result<()> {
    input.frame().validate(binding, session)?;
    block.frame().validate(binding, session)?;
    if !input.frame().same(block.frame()) {
        return Err(Error::IdentityMismatch);
    }
    validate_values(input.streams(), STREAMS)?;
    validate_values(input.inject(), 4)?;
    validate_values(block.output(), N)?;
    for (role, shape) in [
        (MtpRole::FinalNorm, (MtpKind::F32, 1, STREAMS)),
        (MtpRole::FinalDown, (MtpKind::Bf16, H, STREAMS)),
        (MtpRole::FinalUp, (MtpKind::Bf16, STREAMS, H)),
    ] {
        admit_role(binding, role, shape)?;
    }
    Ok(())
}

/// The MTP block output and the MLP-ready streams the final chain composes into the draft's final mixed row.
#[derive(Clone, Copy)]
struct FinalStageInputs<'a> {
    block: &'a MtpBlock,
    input: &'a MtpMlpReady,
}

pub(in super::super) fn finalize(
    binding: &ModelBinding,
    block: &MtpBlock,
    input: &MtpMlpReady,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpDraftFinal> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope =
        crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gr);
    let failed = Rc::new(Cell::new(false));
    let result = finalize_checked(binding, FinalStageInputs { block, input }, session, cache, &failed);
    if matches!(result, Err(Error::CudaExecution)) {
        failed.set(true);
    }
    if failed.get() {
        cache.note_transport_failure();
    }
    result
}
fn finalize_checked(
    binding: &ModelBinding,
    stage: FinalStageInputs<'_>,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
    failed: &Rc<Cell<bool>>,
) -> Result<MtpDraftFinal> {
    let FinalStageInputs { block, input } = stage;
    let frame = input.frame().clone();
    admit_final_inputs(binding, block, input, session)?;
    let context = session.mtp_context()?;
    cache.validate(binding, context)?;
    let candidate = final_chain(context, binding, cache, stage, failed)?;
    frame.validate(binding, session)?;
    cache.validate(binding, context)?;
    if !frame.same(input.frame()) || !frame.same(block.frame()) {
        return Err(Error::IdentityMismatch);
    }
    Ok(MtpDraftFinal { mixed: MtpFinalMixed::from_native_mixer(frame, candidate.mixed)?, streams: candidate.streams })
}
fn final_matrix<'a, 'k>(
    cache: &'a MoeWeightCache<'k>,
    binding: &ModelBinding,
    context: &Context<'_>,
    role: MtpRole,
    expected: (MtpKind, usize, usize),
) -> Result<&'a leleka_cuda_driver::DeviceBuffer<'k>> {
    let (kind, rows, columns, weights) = cache.mtp_matrix(binding, context, role)?;
    if (kind, rows, columns) != expected {
        return Err(Error::InvalidDimension);
    }
    Ok(weights)
}
fn final_chain(
    context: &Context<'_>,
    binding: &ModelBinding,
    cache: &MoeWeightCache<'_>,
    stage: FinalStageInputs<'_>,
    failed: &Rc<Cell<bool>>,
) -> Result<mtp_final_transport::Candidate> {
    let FinalStageInputs { block, input } = stage;
    let gamma = f32_weights(binding, MtpRole::FinalNorm, cache)?;
    let matrices = [
        final_matrix(cache, binding, context, MtpRole::FinalNorm, (MtpKind::F32, 1, STREAMS))?,
        final_matrix(cache, binding, context, MtpRole::FinalDown, (MtpKind::Bf16, H, STREAMS))?,
        final_matrix(cache, binding, context, MtpRole::FinalUp, (MtpKind::Bf16, STREAMS, H))?,
    ];
    let inputs =
        mtp_final_transport::Inputs { streams: input.streams(), block: block.output(), inject: input.inject() };
    mtp_final_transport::compose(context, matrices, &gamma, inputs, Rc::clone(failed))
}

// Retained unchanged numerical baseline: independent fixtures run this original
// host transfer schedule before the new retained chain, never as fallback.
pub(super) fn finalize_legacy(
    binding: &ModelBinding,
    block: &MtpBlock,
    input: &MtpMlpReady,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpDraftFinal> {
    admit_final_inputs(binding, block, input, session)?;
    let context = session.mtp_context()?;
    preflight(context, FINAL_PEAK)?;
    let streams = inject_residual(context, input.streams(), block.output(), input.inject())?;
    let normalized = legacy_normalized(context, binding, cache, &streams)?;
    let result = legacy_tail(context, binding, cache, &normalized)?;
    input.frame().validate(binding, session)?;
    Ok(MtpDraftFinal { mixed: MtpFinalMixed::from_native_mixer(input.frame().clone(), result)?, streams })
}
fn legacy_normalized(
    context: &Context<'_>,
    binding: &ModelBinding,
    cache: &MoeWeightCache<'_>,
    streams: &[f32],
) -> Result<Box<[f32]>> {
    let gamma = f32_weights(binding, MtpRole::FinalNorm, cache)?;
    let r = upload(context, streams)?;
    validate_values(&gamma, STREAMS)?;
    let (_, _, _, w) = cache.mtp_matrix(binding, context, MtpRole::FinalNorm)?;
    let mut xn = allocate(context, STREAMS)?;
    let normalized = (|| {
        context.gr_norm_f32(&r, w, 1e-6, &mut xn).map_err(driver_error)?;
        download(&xn, STREAMS)
    })();
    let cleanup = release([r, xn]);
    let normalized = normalized?;
    cleanup?;
    Ok(normalized)
}
fn legacy_tail(
    context: &Context<'_>,
    binding: &ModelBinding,
    cache: &MoeWeightCache<'_>,
    normalized: &[f32],
) -> Result<Box<[f32]>> {
    let down = project(context, binding, MtpRole::FinalDown, normalized, cache)?;
    let activated = down_silu(context, &down)?;
    let gates = project(context, binding, MtpRole::FinalUp, &activated, cache)?;
    final_gate(context, normalized, &gates)
}

pub(super) fn inject_residual(
    context: &Context<'_>,
    streams: &[f32],
    block: &[f32],
    inject: &[f32],
) -> Result<Box<[f32]>> {
    let r = upload(context, streams)?;
    let b = upload(context, block)?;
    let i = upload(context, inject)?;
    let mut out = allocate(context, STREAMS)?;
    let result = (|| {
        context.gr_inject_residual_f32(&r, &b, &i, &mut out).map_err(driver_error)?;
        download(&out, STREAMS)
    })();
    let cleanup = release([r, b, i, out]);
    result.and_then(|value| cleanup.map(|()| value))
}
pub(super) fn down_silu(context: &Context<'_>, down: &[f32]) -> Result<Box<[f32]>> {
    let x = upload(context, down)?;
    let mut y = allocate(context, H)?;
    let result = (|| {
        context.gr_down_silu_hc_f32(&x, &mut y).map_err(driver_error)?;
        download(&y, H)
    })();
    let cleanup = release([x, y]);
    result.and_then(|value| cleanup.map(|()| value))
}
pub(super) fn final_gate(context: &Context<'_>, normalized: &[f32], gates: &[f32]) -> Result<Box<[f32]>> {
    let x = upload(context, normalized)?;
    let g = upload(context, gates)?;
    let mut products = allocate(context, STREAMS)?;
    let mut out = allocate(context, N)?;
    let result = (|| {
        context.gr_gate_mean_final_unfused_f32(&x, &g, &mut products, &mut out).map_err(driver_error)?;
        let _ = download(&products, STREAMS)?;
        download(&out, N)
    })();
    let cleanup = release([x, g, products, out]);
    result.and_then(|value| cleanup.map(|()| value))
}

//! Moved out of the parent module by STRA-338: fn finalize, fn finalize_legacy, fn inject_residual, fn down_silu, fn final_gate.

#[allow(unused_imports)]
use super::*;


pub(in super::super) fn finalize(
    binding: &ModelBinding,
    block: &MtpBlock,
    input: &MtpMlpReady,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpDraftFinal> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
        crate::qwen_forward::owner_wall_profile::Stage::Gr,
    );
    let failed = Rc::new(Cell::new(false));
    let result = (|| {
        let frame = input.frame().clone();
        frame.validate(binding, session)?;
        block.frame().validate(binding, session)?;
        if !frame.same(block.frame()) {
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
        let context = session.mtp_context()?;
        cache.validate(binding, context)?;
        let gamma = f32_weights(binding, MtpRole::FinalNorm, cache)?;
        let matrix = |role, expected| {
            let (kind, rows, columns, weights) = cache.mtp_matrix(binding, context, role)?;
            if (kind, rows, columns) != expected {
                return Err(Error::InvalidDimension);
            }
            Ok(weights)
        };
        let matrices = [
            matrix(MtpRole::FinalNorm, (MtpKind::F32, 1, STREAMS))?,
            matrix(MtpRole::FinalDown, (MtpKind::Bf16, H, STREAMS))?,
            matrix(MtpRole::FinalUp, (MtpKind::Bf16, STREAMS, H))?,
        ];
        let candidate = mtp_final_transport::compose(
            context,
            matrices,
            &gamma,
            mtp_final_transport::Inputs {
                streams: input.streams(),
                block: block.output(),
                inject: input.inject(),
            },
            Rc::clone(&failed),
        )?;
        frame.validate(binding, session)?;
        cache.validate(binding, context)?;
        if !frame.same(input.frame()) || !frame.same(block.frame()) {
            return Err(Error::IdentityMismatch);
        }
        Ok(MtpDraftFinal {
            mixed: MtpFinalMixed::from_native_mixer(frame, candidate.mixed)?,
            streams: candidate.streams,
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

// Retained unchanged numerical baseline: independent fixtures run this original
// host transfer schedule before the new retained chain, never as fallback.
pub(super) fn finalize_legacy(
    binding: &ModelBinding,
    block: &MtpBlock,
    input: &MtpMlpReady,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpDraftFinal> {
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
    let context = session.mtp_context()?;
    preflight(context, FINAL_PEAK)?;
    let streams = inject_residual(context, input.streams(), block.output(), input.inject())?;
    let gamma = f32_weights(binding, MtpRole::FinalNorm, cache)?;
    let r = upload(context, &streams)?;
    validate_values(&gamma, STREAMS)?;
    let (_, _, _, w) = cache.mtp_matrix(binding, context, MtpRole::FinalNorm)?;
    let mut xn = allocate(context, STREAMS)?;
    let normalized = (|| {
        context
            .gr_norm_f32(&r, w, 1e-6, &mut xn)
            .map_err(driver_error)?;
        download(&xn, STREAMS)
    })();
    let cleanup = release([r, xn]);
    let normalized = normalized?;
    cleanup?;
    let down = project(context, binding, MtpRole::FinalDown, &normalized, cache)?;
    let activated = down_silu(context, &down)?;
    let gates = project(context, binding, MtpRole::FinalUp, &activated, cache)?;
    let result = final_gate(context, &normalized, &gates)?;
    input.frame().validate(binding, session)?;
    Ok(MtpDraftFinal {
        mixed: MtpFinalMixed::from_native_mixer(input.frame().clone(), result)?,
        streams,
    })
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
        context
            .gr_inject_residual_f32(&r, &b, &i, &mut out)
            .map_err(driver_error)?;
        download(&out, STREAMS)
    })();
    let cleanup = release([r, b, i, out]);
    result.and_then(|value| cleanup.map(|()| value))
}
pub(super) fn down_silu(context: &Context<'_>, down: &[f32]) -> Result<Box<[f32]>> {
    let x = upload(context, down)?;
    let mut y = allocate(context, H)?;
    let result = (|| {
        context
            .gr_down_silu_hc_f32(&x, &mut y)
            .map_err(driver_error)?;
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
        context
            .gr_gate_mean_final_unfused_f32(&x, &g, &mut products, &mut out)
            .map_err(driver_error)?;
        let _ = download(&products, STREAMS)?;
        download(&out, N)
    })();
    let cleanup = release([x, g, products, out]);
    result.and_then(|value| cleanup.map(|()| value))
}

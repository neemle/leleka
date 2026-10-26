//! Private pending MTP GR products. Fused read uses its ordinary CUDA profile;
//! the final mixer uses the separately selected native MMVF profile.
//! Original MIT Strata fused_gr.cu SHA6a5547c0c58e41e964898a6b70b9a6cda8c3c3bd3462878eb732e6156dd14899.
#![allow(dead_code)]
use super::moe_weight_cache::MoeWeightCache;
use super::{
    contract::{Error, Result, Stage},
    mtp::{MtpFinalMixed, MtpFrame, MtpInput, f32_weights, preflight, project, reserve},
    mtp_attention::MtpAttentionReady,
    mtp_experts::MtpBlock,
    qsa_index::{
        allocate, binding_error, download, driver_error as shared_driver_error, release, upload,
        validate_values,
    },
    session::QwenSession,
};
use crate::model_binding::qwen4exp_input::{ModelBinding, MtpKind, MtpRole};
use leleka_cuda_driver::Context;
use std::{cell::Cell, rc::Rc};
#[path = "mtp_final_transport.rs"]
mod mtp_final_transport;

const N: usize = 2560;
const STREAMS: usize = 4 * N;
const H: usize = 320;
const FUSED_PEAK: usize = 14 * 1024 * 1024;
const FINAL_PEAK: usize = 2 * 1024 * 1024;

fn driver_error(error: leleka_cuda_driver::Error) -> Error {if crate::bringup_trace_enabled()||std::env::var_os("LELEKA_TRACE_DRIVER_ERRORS").is_some(){eprintln!("driver error: {error:?}");}
    match shared_driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::Gr),
        other => other,
    }
}

/// Constructed only after the attention fused pair and finite readback.
pub(super) struct MtpAttentionRead {
    frame: MtpFrame,
    streams: Box<[f32]>,
    mixed: Box<[f32]>,
    inject: Box<[f32]>,
}
impl MtpAttentionRead {
    pub(super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(super) fn mixed(&self) -> &[f32] {
        &self.mixed
    }
    pub(super) fn inject(&self) -> &[f32] {
        &self.inject
    }
}
/// Separate R' from the attention write, and newly computed MLP injection.
/// This does not commit target or draft session state.
pub(super) struct MtpMlpReady {
    frame: MtpFrame,
    streams: Box<[f32]>,
    mixed: Box<[f32]>,
    inject: Box<[f32]>,
}
impl MtpMlpReady {
    pub(super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(super) fn mixed(&self) -> &[f32] {
        &self.mixed
    }
    pub(super) fn inject(&self) -> &[f32] {
        &self.inject
    }
}

/// Completed draft residual and its final head input remain one frame-bound
/// pending product. The coordinator publishes these with pending dense KV.
pub(super) struct MtpDraftFinal {
    mixed: MtpFinalMixed,
    streams: Box<[f32]>,
}
impl MtpDraftFinal {
    pub(super) fn mixed(&self) -> &MtpFinalMixed {
        &self.mixed
    }
    pub(super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(super) fn frame(&self) -> &MtpFrame {
        self.mixed.frame()
    }
}

pub(super) fn attention_read(
    binding: &ModelBinding,
    input: &MtpInput,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpAttentionRead> {
    input.frame().validate(binding, session)?;
    validate_values(input.streams(), STREAMS)?;
    let candidate = fused(
        session.mtp_context()?,
        binding,
        input.streams(),
        Read::Attention,
        cache,
    )?;
    input.frame().validate(binding, session)?;
    Ok(MtpAttentionRead {
        frame: input.frame().clone(),
        streams: candidate.streams,
        mixed: candidate.mixed,
        inject: candidate.inject,
    })
}

pub(super) fn mlp_read(
    binding: &ModelBinding,
    input: &MtpAttentionReady,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpMlpReady> {
    input.frame().validate(binding, session)?;
    validate_values(input.streams(), STREAMS)?;
    validate_values(input.output(), N)?;
    validate_values(input.inject(), 4)?;
    let candidate = fused(
        session.mtp_context()?,
        binding,
        input.streams(),
        Read::Mlp {
            block: input.output(),
            inject: input.inject(),
        },
        cache,
    )?;
    input.frame().validate(binding, session)?;
    Ok(MtpMlpReady {
        frame: input.frame().clone(),
        streams: candidate.streams,
        mixed: candidate.mixed,
        inject: candidate.inject,
    })
}

enum Read<'a> {
    Attention,
    Mlp { block: &'a [f32], inject: &'a [f32] },
}
struct Candidate {
    streams: Box<[f32]>,
    mixed: Box<[f32]>,
    inject: Box<[f32]>,
}

fn admit_role(
    binding: &ModelBinding,
    role: MtpRole,
    expected: (MtpKind, usize, usize),
) -> Result<()> {
    if binding
        .mtp_weights()
        .map_err(binding_error)?
        .dense_shape(binding, role)
        .map_err(binding_error)?
        != expected
    {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}

fn fused(
    context: &Context<'_>,
    binding: &ModelBinding,
    streams: &[f32],
    read: Read<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<Candidate> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
        crate::qwen_forward::owner_wall_profile::Stage::Gr,
    );
    validate_values(streams, STREAMS)?;
    let roles = match read {
        Read::Attention => [
            MtpRole::AttentionNorm,
            MtpRole::AttentionDown,
            MtpRole::AttentionUp,
            MtpRole::AttentionInject,
        ],
        Read::Mlp { .. } => [
            MtpRole::FfnNorm,
            MtpRole::FfnDown,
            MtpRole::FfnUp,
            MtpRole::FfnInject,
        ],
    };
    for (role, shape) in roles.into_iter().zip([
        (MtpKind::F32, 1, STREAMS),
        (MtpKind::Bf16, H, STREAMS),
        (MtpKind::Bf16, STREAMS, H),
        (MtpKind::Bf16, 4, STREAMS),
    ]) {
        admit_role(binding, role, shape)?;
    }
    preflight(context, FUSED_PEAK)?;
    let r = upload(context, streams)?;
    let (_, _, _, norm) = cache.mtp_matrix(binding, context, roles[0])?;
    let (_, _, _, down) = cache.mtp_matrix(binding, context, roles[1])?;
    let (_, _, _, up) = cache.mtp_matrix(binding, context, roles[2])?;
    let (_, _, _, weights) = cache.mtp_matrix(binding, context, roles[3])?;
    let mut lo = allocate(context, H)?;
    let mut rs = allocate(context, 4)?;
    let mut injection = allocate(context, 4)?;
    let mut mixed = allocate(context, N)?;
    let result = match read {
        Read::Attention => (|| {
            context
                .mtp_gr_attention_down(&r, norm, down, weights, &mut lo, &mut rs, &mut injection)
                .map_err(driver_error)?;
            // Validate every completed component before the up entry consumes it.
            let _ = download(&lo, H)?;
            let _ = download(&rs, 4)?;
            let inject = download(&injection, 4)?;
            context
                .mtp_gr_attention_up(&r, norm, up, &lo, &rs, &mut mixed)
                .map_err(driver_error)?;
            let mut retained = reserve(STREAMS)?;
            retained.extend_from_slice(streams);
            Ok(Candidate {
                streams: retained.into_boxed_slice(),
                mixed: download(&mixed, N)?,
                inject,
            })
        })(),
        Read::Mlp { block, inject } => {
            let bo = upload(context, block)?;
            let previous = upload(context, inject)?;
            let mut out = allocate(context, STREAMS)?;
            let result = (|| {
                context
                    .mtp_gr_mlp_down(
                        &r,
                        &bo,
                        &previous,
                        norm,
                        down,
                        weights,
                        &mut lo,
                        &mut rs,
                        &mut injection,
                    )
                    .map_err(driver_error)?;
                let _ = download(&lo, H)?;
                let _ = download(&rs, 4)?;
                let inject = download(&injection, 4)?;
                context
                    .mtp_gr_mlp_up(&r, &bo, &previous, norm, up, &lo, &rs, &mut out, &mut mixed)
                    .map_err(driver_error)?;
                Ok(Candidate {
                    streams: download(&out, STREAMS)?,
                    mixed: download(&mixed, N)?,
                    inject,
                })
            })();
            let cleanup = release([bo, previous, out]);
            result.and_then(|value| cleanup.map(|()| value))
        }
    };
    let cleanup = release([r, lo, rs, injection, mixed]);
    result.and_then(|value| cleanup.map(|()| value))
}

pub(super) fn finalize(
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
fn finalize_legacy(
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

fn inject_residual(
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
fn down_silu(context: &Context<'_>, down: &[f32]) -> Result<Box<[f32]>> {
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
fn final_gate(context: &Context<'_>, normalized: &[f32], gates: &[f32]) -> Result<Box<[f32]>> {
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

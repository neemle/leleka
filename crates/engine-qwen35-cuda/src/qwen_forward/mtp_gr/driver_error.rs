//! The fused GR reads of the MTP draft step: `MtpAttentionRead` and `MtpMlpReady` (residual streams, mixed row and
//! injection) and the fused launches that produce them. Products are bound to their draft frame and never commit
//! target or draft state; the four dense matrices are admitted before the launch, and each completed component is
//! validated before the next entry consumes it.

use super::{
    Candidate, Context, Error, FUSED_PEAK, H, ModelBinding, MoeWeightCache, MtpAttentionRead, MtpAttentionReady,
    MtpDraftFinal, MtpFinalMixed, MtpFrame, MtpInput, MtpKind, MtpMlpReady, MtpRole, N, QwenSession, Read, Result,
    STREAMS, Stage, allocate, binding_error, download, preflight, release, reserve, shared_driver_error, upload,
    validate_values,
};

pub(super) fn driver_error(error: leleka_cuda_driver::Error) -> Error {
    if crate::driver_errors_traced() {
        eprintln!("driver error: {error:?}");
    }
    match shared_driver_error(error) {
        Error::Unsupported(_) => Error::Unsupported(Stage::Gr),
        other => other,
    }
}
impl MtpAttentionRead {
    pub(in super::super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(in super::super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(in super::super) fn mixed(&self) -> &[f32] {
        &self.mixed
    }
    pub(in super::super) fn inject(&self) -> &[f32] {
        &self.inject
    }
}
impl MtpMlpReady {
    pub(in super::super) fn frame(&self) -> &MtpFrame {
        &self.frame
    }
    pub(in super::super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(in super::super) fn mixed(&self) -> &[f32] {
        &self.mixed
    }
    pub(in super::super) fn inject(&self) -> &[f32] {
        &self.inject
    }
}
impl MtpDraftFinal {
    pub(in super::super) fn mixed(&self) -> &MtpFinalMixed {
        &self.mixed
    }
    pub(in super::super) fn streams(&self) -> &[f32] {
        &self.streams
    }
    pub(in super::super) fn frame(&self) -> &MtpFrame {
        self.mixed.frame()
    }
}

pub(in super::super) fn attention_read(
    binding: &ModelBinding,
    input: &MtpInput,
    session: &QwenSession<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<MtpAttentionRead> {
    input.frame().validate(binding, session)?;
    validate_values(input.streams(), STREAMS)?;
    let candidate = fused(session.mtp_context()?, binding, input.streams(), Read::Attention, cache)?;
    input.frame().validate(binding, session)?;
    Ok(MtpAttentionRead {
        frame: input.frame().clone(),
        streams: candidate.streams,
        mixed: candidate.mixed,
        inject: candidate.inject,
    })
}

pub(in super::super) fn mlp_read(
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
        Read::Mlp { block: input.output(), inject: input.inject() },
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

pub(super) fn admit_role(binding: &ModelBinding, role: MtpRole, expected: (MtpKind, usize, usize)) -> Result<()> {
    if binding.mtp_weights().map_err(binding_error)?.dense_shape(binding, role).map_err(binding_error)? != expected {
        return Err(Error::InvalidDimension);
    }
    Ok(())
}

type Dev<'a, 'k> = &'a leleka_cuda_driver::DeviceBuffer<'k>;
/// The four resident dense matrices one fused read launches against.
struct FusedWeights<'a, 'k> {
    norm: Dev<'a, 'k>,
    down: Dev<'a, 'k>,
    up: Dev<'a, 'k>,
    weights: Dev<'a, 'k>,
}
impl<'a, 'k> FusedWeights<'a, 'k> {
    /// The four weights as the driver's fused GR operand group.
    fn driver_weights(&self) -> leleka_cuda_driver::MtpGrWeights<'a, 'k> {
        leleka_cuda_driver::MtpGrWeights { norm: self.norm, down: self.down, up: self.up, inject: self.weights }
    }
}
/// Per-call device scratch of the fused read; released together with the residual input.
struct FusedScratch<'a> {
    lo: leleka_cuda_driver::DeviceBuffer<'a>,
    rs: leleka_cuda_driver::DeviceBuffer<'a>,
    injection: leleka_cuda_driver::DeviceBuffer<'a>,
    mixed: leleka_cuda_driver::DeviceBuffer<'a>,
}
impl<'a> FusedScratch<'a> {
    fn new(context: &'a Context<'_>) -> Result<Self> {
        let lo = allocate(context, H)?;
        let rs = allocate(context, 4)?;
        let injection = allocate(context, 4)?;
        let mixed = allocate(context, N)?;
        Ok(Self { lo, rs, injection, mixed })
    }
    fn release_with(self, r: leleka_cuda_driver::DeviceBuffer<'a>) -> Result<()> {
        release([r, self.lo, self.rs, self.injection, self.mixed])
    }
}
fn fused_roles(binding: &ModelBinding, read: &Read<'_>) -> Result<[MtpRole; 4]> {
    let roles = match read {
        Read::Attention => {
            [MtpRole::AttentionNorm, MtpRole::AttentionDown, MtpRole::AttentionUp, MtpRole::AttentionInject]
        }
        Read::Mlp { .. } => [MtpRole::FfnNorm, MtpRole::FfnDown, MtpRole::FfnUp, MtpRole::FfnInject],
    };
    for (role, shape) in roles.into_iter().zip([
        (MtpKind::F32, 1, STREAMS),
        (MtpKind::Bf16, H, STREAMS),
        (MtpKind::Bf16, STREAMS, H),
        (MtpKind::Bf16, 4, STREAMS),
    ]) {
        admit_role(binding, role, shape)?;
    }
    Ok(roles)
}
fn fused_weights<'a, 'k>(
    context: &Context<'_>,
    binding: &ModelBinding,
    roles: [MtpRole; 4],
    cache: &'a MoeWeightCache<'k>,
) -> Result<FusedWeights<'a, 'k>> {
    let (_, _, _, norm) = cache.mtp_matrix(binding, context, roles[0])?;
    let (_, _, _, down) = cache.mtp_matrix(binding, context, roles[1])?;
    let (_, _, _, up) = cache.mtp_matrix(binding, context, roles[2])?;
    let (_, _, _, weights) = cache.mtp_matrix(binding, context, roles[3])?;
    Ok(FusedWeights { norm, down, up, weights })
}

pub(super) fn fused(
    context: &Context<'_>,
    binding: &ModelBinding,
    streams: &[f32],
    read: Read<'_>,
    cache: &MoeWeightCache<'_>,
) -> Result<Candidate> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope =
        crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Gr);
    validate_values(streams, STREAMS)?;
    let roles = fused_roles(binding, &read)?;
    preflight(context, FUSED_PEAK)?;
    let r = upload(context, streams)?;
    let weights = fused_weights(context, binding, roles, cache)?;
    let mut scratch = FusedScratch::new(context)?;
    let result = match read {
        Read::Attention => fused_attention(context, &weights, &mut scratch, &r, streams),
        Read::Mlp { block, inject } => fused_mlp(context, &weights, &mut scratch, &r, (block, inject)),
    };
    let cleanup = scratch.release_with(r);
    result.and_then(|value| cleanup.map(|()| value))
}
fn fused_attention(
    context: &Context<'_>,
    w: &FusedWeights<'_, '_>,
    scratch: &mut FusedScratch<'_>,
    r: &leleka_cuda_driver::DeviceBuffer<'_>,
    streams: &[f32],
) -> Result<Candidate> {
    let FusedScratch { lo, rs, injection, mixed } = scratch;
    let weights = w.driver_weights();
    let mut products = leleka_cuda_driver::MtpGrProducts { low_rank: lo, rms_scales: rs, injection_scores: injection };
    context.mtp_gr_attention_down(r, weights, &mut products).map_err(driver_error)?;
    // Validate every completed component before the up entry consumes it.
    let _ = download(products.low_rank, H)?;
    let _ = download(products.rms_scales, 4)?;
    let inject = download(products.injection_scores, 4)?;
    context.mtp_gr_attention_up(r, weights, &products, mixed).map_err(driver_error)?;
    let mut retained = reserve(STREAMS)?;
    retained.extend_from_slice(streams);
    Ok(Candidate { streams: retained.into_boxed_slice(), mixed: download(mixed, N)?, inject })
}
fn fused_mlp(
    context: &Context<'_>,
    w: &FusedWeights<'_, '_>,
    scratch: &mut FusedScratch<'_>,
    r: &leleka_cuda_driver::DeviceBuffer<'_>,
    (block, inject): (&[f32], &[f32]),
) -> Result<Candidate> {
    let bo = upload(context, block)?;
    let previous = upload(context, inject)?;
    let mut out = allocate(context, STREAMS)?;
    let residual =
        leleka_cuda_driver::MtpGrMlpResidual { streams: r, previous_block_output: &bo, previous_injection: &previous };
    let result = fused_mlp_run(context, w, scratch, residual, &mut out);
    let cleanup = release([bo, previous, out]);
    result.and_then(|value| cleanup.map(|()| value))
}
fn fused_mlp_run(
    context: &Context<'_>,
    w: &FusedWeights<'_, '_>,
    scratch: &mut FusedScratch<'_>,
    residual: leleka_cuda_driver::MtpGrMlpResidual<'_, '_>,
    out: &mut leleka_cuda_driver::DeviceBuffer<'_>,
) -> Result<Candidate> {
    let FusedScratch { lo, rs, injection, mixed } = scratch;
    let weights = w.driver_weights();
    let mut products = leleka_cuda_driver::MtpGrProducts { low_rank: lo, rms_scales: rs, injection_scores: injection };
    context.mtp_gr_mlp_down(residual, weights, &mut products).map_err(driver_error)?;
    let _ = download(products.low_rank, H)?;
    let _ = download(products.rms_scales, 4)?;
    let inject = download(products.injection_scores, 4)?;
    let mut outputs = leleka_cuda_driver::MtpGrMlpOutputs { residual_out: out, mixed };
    context.mtp_gr_mlp_up(residual, weights, &products, &mut outputs).map_err(driver_error)?;
    Ok(Candidate { streams: download(outputs.residual_out, STREAMS)?, mixed: download(outputs.mixed, N)?, inject })
}

//! Moved out of the parent module by STRA-338: fn driver_error, impl MtpAttentionRead, impl MtpMlpReady, impl MtpDraftFinal, fn attention_read, fn mlp_read ....

#[allow(unused_imports)]
use super::*;


pub(super) fn driver_error(error: leleka_cuda_driver::Error) -> Error {if crate::bringup_trace_enabled()||std::env::var_os("LELEKA_TRACE_DRIVER_ERRORS").is_some(){eprintln!("driver error: {error:?}");}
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

pub(super) fn admit_role(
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

pub(super) fn fused(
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

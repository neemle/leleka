//! Running one admitted generation: the Generation step context and the choice of the generation loop.
use super::{
    Admitted, Exchange, FinishReason, Generation, GenerationFailure, InferenceMode, Job, MtpContinuation, Ordering,
    QwenSession, Serving, Usage, clock_seed, generate, generate_mtp_resume, invalid, measurement, request_sampler,
    unavailable, unsupported,
};
use std::cell::RefCell;

pub(super) type Sampler = Result<Option<leleka_sampler_ref::SamplerParams>, leleka_sampler_ref::SamplingError>;
pub(super) type Outcome = Result<(FinishReason, Usage), GenerationFailure>;

pub(super) fn run_generation<'c>(
    sv: &mut Serving<'_, 'c, '_>,
    job: &Job,
    admitted: &Admitted,
    x: &mut Exchange<'c>,
) -> Outcome {
    let run = build_run(sv, job, admitted, (&mut x.session, x.measured.as_ref()));
    let sampler = request_sampler(&job.request, clock_seed());
    let max = job.request.max_output_tokens;
    choose_generation(run, sampler, (&admitted.prompt, max), &mut x.resume, &mut x.pending_prefix)
}

/// The session of the exchange and the recorder that observes it, when there is one.
type RunParts<'a, 'c> = (&'a mut QwenSession<'c>, Option<&'a RefCell<measurement::Recorder>>);

pub(super) fn build_run<'a, 'c, 'd>(
    sv: &'a mut Serving<'_, 'c, 'd>,
    job: &'a Job,
    admitted: &'a Admitted,
    (session, measurement): RunParts<'a, 'c>,
) -> Generation<'a, 'c, 'd> {
    Generation {
        measurement,
        execution: sv.env.execution,
        binding: &sv.bound.binding,
        output: &sv.weights.output,
        kar_cache: sv.weights.kar_cache.as_mut(),
        moe_cache: &mut sv.weights.moe_cache,
        dense_cache: &sv.weights.dense_cache,
        session,
        tokenizer: &sv.bound.tokenizer,
        sink: &admitted.sink,
        cancel: &job.cancel,
        shared: sv.env.shared,
        context_tokens: sv.env.config.context_tokens,
        eos: sv.bound.eos,
        mtp: matches!(sv.loaded.effective_mode, InferenceMode::ExperimentalMtp { .. }),
        clock: sv.env.clock,
    }
}

pub(super) fn choose_generation(
    run: Generation<'_, '_, '_>,
    sampler: Sampler,
    (prompt, max): (&[u32], u32),
    resume: &mut Option<MtpContinuation>,
    pending_prefix: &mut Option<MtpContinuation>,
) -> Outcome {
    if !run.shared.ready.load(Ordering::Acquire) {
        Err(GenerationFailure::Backend(unavailable("resident prefix unavailable")))
    } else if matches!(sampler, Err(_) | Ok(Some(_))) && run.mtp {
        // Sampled drafting/verification (coupled draft sampling) is not wired.
        Err(GenerationFailure::Backend(unsupported("sampling is unavailable with MTP")))
    } else if run.mtp {
        generate_mtp_resume(run, prompt, max, resume.take(), pending_prefix)
    } else {
        generate_single(run, sampler, prompt, max)
    }
}

pub(super) fn generate_single(run: Generation<'_, '_, '_>, sampler: Sampler, prompt: &[u32], max: u32) -> Outcome {
    match sampler {
        Ok(None) => generate(run, prompt, max),
        Ok(Some(params)) => generate_sampled(run, params, prompt, max),
        Err(_) => Err(GenerationFailure::Backend(invalid("unsupported generation request"))),
    }
}

pub(super) fn generate_sampled(
    run: Generation<'_, '_, '_>,
    params: leleka_sampler_ref::SamplerParams,
    prompt: &[u32],
    max: u32,
) -> Outcome {
    let output = run.output;
    let armed =
        crate::qwen_forward::step_sampler::StepSampler::new(params, prompt).and_then(|plan| output.arm_sampler(plan));
    match armed {
        Ok(()) => {
            let result = generate(run, prompt, max);
            output.disarm_sampler();
            result
        }
        Err(_) => Err(GenerationFailure::Backend(unavailable("sampling setup failed"))),
    }
}

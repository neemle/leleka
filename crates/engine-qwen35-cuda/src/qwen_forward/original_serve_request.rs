//! Request-level rules of the Original serve path that need no device: admission, the sequencing of one
//! request over the owners, and the mapping of the controller's outcome. The device owners sit behind
//! `RequestOwners`, so the order (reset when the previous request left state behind, condition the prompt
//! up to its last token, decode) and its failure classes are exercised with fakes.
//!
//! Original reference (`generate.cpp` serve): a request with `n + max_new + 8 > max_context` is refused
//! before any work; the prompt is read through token n-2 and token n-1 is the first verify input. With the
//! conversation cache (`RequestOwners::resume`) a request starts reading where an earlier one left a reusable
//! prefix; without it every request starts from the empty prompt.
use super::{contract::Error, original_serve_engine::ServeOutcome, original_spec_controller::SpecError};
use leleka_cuda_driver::{SamplerParams, SamplerPath};

#[cfg(test)]
pub(crate) use leleka_engine_core::request::ENDOFTEXT_TOKEN;
pub(crate) use leleka_engine_core::request::{Admission, original_stop_tokens};

/// How a request ended when it did not complete, over this stack's forward error.
pub(crate) type ServeError = leleka_engine_core::request::ServeError<Error>;

/// A validated request, in the closed vocabulary the owners take.
#[derive(Clone, Debug)]
pub(crate) struct ServeRequest {
    pub(in crate::qwen_forward) prompt: Vec<i32>,
    pub(in crate::qwen_forward) max_new: usize,
    pub(in crate::qwen_forward) params: SamplerParams,
    pub(in crate::qwen_forward) path: SamplerPath,
    /// `spec_min_p`: the draft-probability floor of this request (0 = always the full window).
    pub(in crate::qwen_forward) spec_min_p: f32,
    pub(in crate::qwen_forward) eos: Vec<i32>,
}

/// How a request samples: the CPU-reference sampler plan (`None` = greedy, no penalties) and the entropy that seeds a
/// request that carries no seed (greedy takes it as its seed too, as the Original's `seed = 0` takes the clock).
#[derive(Clone, Copy)]
pub(crate) struct RequestSampling<'a> {
    pub(crate) plan: Option<&'a leleka_sampler_ref::SamplerParams>,
    pub(crate) entropy: u64,
    /// The sampling kernel the request runs (`LELEKA_OLD_SAMPLER`, `LELEKA_SAMPLER_ONE_BLOCK`), from the settings.
    pub(crate) path: leleka_cuda_driver::SamplerPath,
}

impl ServeRequest {
    /// From a validated request: the sampler plan is mapped field for field (`RequestSampling`).
    pub(crate) fn new(
        prompt: Vec<i32>,
        max_new: usize,
        sampling: RequestSampling<'_>,
        spec_min_p: f32,
        eos: Vec<i32>,
    ) -> Self {
        let params = match sampling.plan {
            Some(params) => super::original_serve_config::driver_sampler_params(params),
            None => super::original_serve_config::greedy_params(sampling.entropy),
        };
        Self { prompt, max_new, params, path: sampling.path, spec_min_p, eos }
    }
}

impl ServeRequest {
    /// A greedy request (no sampler plan, no penalties) seeded by `entropy`.
    #[cfg(test)]
    pub(crate) fn greedy(prompt: Vec<i32>, max_new: usize, entropy: u64, spec_min_p: f32, eos: Vec<i32>) -> Self {
        Self::new(
            prompt,
            max_new,
            RequestSampling {
                plan: None,
                entropy,
                path: super::original_serve_config::sampler_path_in(&crate::settings::Settings::from_environment()),
            },
            spec_min_p,
            eos,
        )
    }
}

/// Refusal before any owner is touched.
pub(in crate::qwen_forward) fn admit(request: &ServeRequest, max_context: i64) -> Result<(), Admission> {
    leleka_engine_core::request::admit(&request.prompt, &request.eos, request.max_new, request.spec_min_p, max_context)
}

/// What `run_request` needs from the device owners.
pub(in crate::qwen_forward) trait RequestOwners {
    /// The session, draft ring and resident layers stand at the empty prompt (nothing to reset).
    fn is_fresh(&self) -> bool;
    /// Bring everything back to the empty prompt. A failure is `Broken`.
    fn reset(&mut self) -> Result<(), Error>;
    /// Conversation cache (generate.cpp `--serve`): put the owners at the longest reusable prefix of the
    /// prompt (the live session, a checkpoint, or the empty prompt) and return how many prompt tokens are not
    /// read again. `None` when the cache is off or could not place the owners; the request then starts from
    /// the empty prompt through `is_fresh`/`reset`.
    fn resume(&mut self, _request: &ServeRequest) -> Option<usize> {
        None
    }
    /// Condition `prompt[resume..n-1]` into the session and the draft ring (they stand at `resume`).
    /// `Err(Cancelled)` only when the caller's flag fired.
    fn prefill(
        &mut self,
        request: &ServeRequest,
        resume: usize,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(), SpecError>;
    /// Run the verified-window decode of the request; `emit` receives each committed round.
    fn decode(
        &mut self,
        request: &ServeRequest,
        emit: &mut impl FnMut(&[i32]) -> Result<(), Error>,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<ServeOutcome, SpecError>;
    /// The request that `resume` placed is over (`Ok`, or how it ended); the conversation bookkeeping for the
    /// next one.
    fn finish(&mut self, _ended: Result<(), ServeError>) {}
}

/// What the request layer above a stack (`generate` of the Original serve loop) needs from it, once per request. The
/// production device is `OriginalServeStack`; the lifecycle tests drive the same layer over a scripted one. Generic and
/// statically dispatched: nothing here runs per token, per round or per chunk.
pub(crate) trait ServeDevice {
    /// One request: admission, reset or resume, prompt, decode (`run_request`).
    fn serve<E, C>(&mut self, request: &ServeRequest, emit: &mut E, cancel: &mut C) -> Result<ServeOutcome, ServeError>
    where
        E: FnMut(&[i32]) -> Result<(), Error>,
        C: FnMut() -> bool;
    /// Prompt tokens the last request did not read again.
    fn reused_tokens(&self) -> usize;
    /// Milliseconds of the last request's prompt phase and decode phase.
    fn last_timing(&self) -> (f64, f64);
    /// The expert tier's counters, `None` without a tier.
    fn expert_tier_stats(&self) -> Option<super::original_serve_residency::ResidencyStats>;
}

/// The runtime's owners seen through the pure request lifecycle of `leleka-engine-core`.
struct Owners<'o, O>(&'o mut O);

impl<O: RequestOwners> leleka_engine_core::request::Lifecycle for Owners<'_, O> {
    type Request = ServeRequest;
    type Error = Error;
    type Interrupted = SpecError;
    type Outcome = ServeOutcome;

    fn admit(request: &ServeRequest, max_context: i64) -> Result<(), Admission> {
        admit(request, max_context)
    }
    fn prompt_len(request: &ServeRequest) -> usize {
        request.prompt.len()
    }
    fn classify(error: SpecError) -> ServeError {
        match error {
            SpecError::Cancelled => ServeError::Cancelled,
            SpecError::Forward(error) => ServeError::Failed(error),
        }
    }
    fn invalid_position() -> Error {
        Error::InvalidPosition
    }
    fn identity_mismatch() -> Error {
        Error::IdentityMismatch
    }
    fn is_fresh(&self) -> bool {
        self.0.is_fresh()
    }
    fn reset(&mut self) -> Result<(), Error> {
        self.0.reset()
    }
    fn resume(&mut self, request: &ServeRequest) -> Option<usize> {
        self.0.resume(request)
    }
    fn prefill<C: FnMut() -> bool>(
        &mut self,
        request: &ServeRequest,
        resume: usize,
        cancel: &mut C,
    ) -> Result<(), SpecError> {
        self.0.prefill(request, resume, cancel)
    }
    fn decode<E: FnMut(&[i32]) -> Result<(), Error>, C: FnMut() -> bool>(
        &mut self,
        request: &ServeRequest,
        emit: &mut E,
        cancel: &mut C,
    ) -> Result<ServeOutcome, SpecError> {
        self.0.decode(request, emit, cancel)
    }
    fn finish(&mut self, ended: Result<(), ServeError>) {
        self.0.finish(ended);
    }
}

/// One request over the owners (the sequencing is `leleka_engine_core::request::run_request`).
pub(in crate::qwen_forward) fn run_request<O: RequestOwners>(
    owners: &mut O,
    request: &ServeRequest,
    max_context: i64,
    emit: &mut impl FnMut(&[i32]) -> Result<(), Error>,
    cancel: &mut impl FnMut() -> bool,
) -> Result<ServeOutcome, ServeError> {
    // sized closures over the caller's trait objects: the core is generic, so no trait object is added to the lifecycle
    let mut emit = |tokens: &[i32]| emit(tokens);
    let mut cancel = || cancel();
    leleka_engine_core::request::run_request(&mut Owners(owners), request, max_context, &mut emit, &mut cancel)
}

#[cfg(test)]
mod tests;

//! Request-level rules of the Original serve path that need no device: admission, the sequencing of one
//! request over the owners, and the mapping of the controller's outcome. The device owners sit behind
//! `RequestOwners`, so the order (reset when the previous request left state behind, condition the prompt
//! up to its last token, decode) and its failure classes are exercised with fakes.
//!
//! Original reference (`generate.cpp` serve): a request with `n + max_new + 8 > max_context` is refused
//! before any work; the prompt is read through token n-2 and token n-1 is the first verify input. With the
//! conversation cache (`RequestOwners::resume`) a request starts reading where an earlier one left a reusable
//! prefix; without it every request starts from the empty prompt.
use super::{
    contract::Error,
    original_serve_engine::ServeOutcome,
    original_spec_controller::SpecError,
};
use leleka_cuda_driver::{SamplerParams, SamplerPath};

/// `<|endoftext|>`: the Original's `--eos-ids` default is {248044, 248046}; the GGUF's `tokenizer.ggml.eos_token_id` is only 248046
/// (`<|im_end|>`), so a request that stops on the metadata id alone runs on past an `<|endoftext|>` (quality gate, docs/quality-gate.md).
pub(crate) const ENDOFTEXT_TOKEN: i32 = 248_044;

/// The stop set of a request on the Original serve path: generate.cpp's `eos_ids` ({248044, 248046}) plus the model's own EOS id.
pub(crate) fn original_stop_tokens(eos: u32) -> Vec<i32> {
    let eos = eos as i32;
    if eos == ENDOFTEXT_TOKEN { vec![eos] } else { vec![eos, ENDOFTEXT_TOKEN] }
}

/// Cells a request keeps free beyond `n + max_new`: the last verify window may overshoot by up to this.
pub(in crate::qwen_forward) const CONTEXT_SLACK: usize = 8;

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

impl ServeRequest {
    /// From a validated request: the CPU-reference sampler plan (`None` = greedy, no penalties) is mapped
    /// field for field; `entropy` seeds a request that carries no seed (greedy takes it as its seed too, as
    /// the Original's `seed = 0` takes the clock).
    pub(crate) fn new(
        prompt: Vec<i32>,
        max_new: usize,
        sampler: Option<&leleka_sampler_ref::SamplerParams>,
        entropy: u64,
        spec_min_p: f32,
        eos: Vec<i32>,
    ) -> Self {
        let params = match sampler {
            Some(params) => super::original_serve_config::driver_sampler_params(params),
            None => super::original_serve_config::greedy_params(entropy),
        };
        Self { prompt, max_new, params, path: super::original_serve_config::sampler_path_from_environment(), spec_min_p, eos }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Admission {
    EmptyPrompt,
    NoOutput,
    /// `n + max_new + 8 > max_context`, or a count that does not fit the index space.
    Context,
    BadToken,
}

/// Refusal before any owner is touched.
pub(in crate::qwen_forward) fn admit(request: &ServeRequest, max_context: i64) -> Result<(), Admission> {
    if request.prompt.is_empty() {
        return Err(Admission::EmptyPrompt);
    }
    if request.max_new == 0 {
        return Err(Admission::NoOutput);
    }
    if request.prompt.iter().chain(&request.eos).any(|&t| !(0..248_320).contains(&t)) {
        return Err(Admission::BadToken);
    }
    let needed = request
        .prompt
        .len()
        .checked_add(request.max_new)
        .and_then(|n| n.checked_add(CONTEXT_SLACK))
        .ok_or(Admission::Context)?;
    if i64::try_from(needed).map_or(true, |needed| needed > max_context) {
        return Err(Admission::Context);
    }
    if !request.spec_min_p.is_finite() || !(0.0..=1.0).contains(&request.spec_min_p) {
        return Err(Admission::BadToken);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ServeError {
    /// Refused before any owner was touched.
    Refused(Admission),
    /// The caller's cancel flag ended the request (the owners were closed cleanly or will be reset).
    Cancelled,
    /// A forward/commit/draft failure; the next request starts from a reset.
    Failed(Error),
    /// The owners could not be brought back to a usable state: the stack must not serve again.
    Broken(Error),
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
    fn prefill(&mut self, request: &ServeRequest, resume: usize, cancel: &mut dyn FnMut() -> bool) -> Result<(), SpecError>;
    /// Run the verified-window decode of the request; `emit` receives each committed round.
    fn decode(
        &mut self,
        request: &ServeRequest,
        emit: &mut dyn FnMut(&[i32]) -> Result<(), Error>,
        cancel: &mut dyn FnMut() -> bool,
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

fn classify(error: SpecError) -> ServeError {
    match error {
        SpecError::Cancelled => ServeError::Cancelled,
        SpecError::Forward(error) => ServeError::Failed(error),
    }
}

/// One request over the owners.
pub(in crate::qwen_forward) fn run_request<O: RequestOwners>(
    owners: &mut O,
    request: &ServeRequest,
    max_context: i64,
    emit: &mut dyn FnMut(&[i32]) -> Result<(), Error>,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<ServeOutcome, ServeError> {
    admit(request, max_context).map_err(ServeError::Refused)?;
    if cancel() {
        return Err(ServeError::Cancelled);
    }
    let resume = match owners.resume(request) {
        Some(resume) => {
            if resume >= request.prompt.len() {
                // the last prompt token always starts the first verify window
                owners.finish(Err(ServeError::Broken(Error::InvalidPosition)));
                return Err(ServeError::Broken(Error::InvalidPosition));
            }
            resume
        }
        None => {
            if !owners.is_fresh() {
                owners.reset().map_err(ServeError::Broken)?;
                if !owners.is_fresh() {
                    return Err(ServeError::Broken(Error::IdentityMismatch));
                }
            }
            0
        }
    };
    let served = owners
        .prefill(request, resume, cancel)
        .and_then(|()| owners.decode(request, emit, cancel))
        .map_err(classify);
    owners.finish(served.as_ref().map(|_| ()).map_err(|e| *e));
    served
}

#[cfg(test)]
mod tests {
    use super::super::original_serve_engine::ServeStop;
    use super::*;
    use leleka_cuda_driver::SamplerPath;

    fn request(prompt: usize, max_new: usize) -> ServeRequest {
        ServeRequest {
            prompt: (0..prompt as i32).collect(),
            max_new,
            params: super::super::original_serve_config::greedy_params(1),
            path: SamplerPath::Split,
            spec_min_p: 0.0,
            eos: vec![7],
        }
    }

    #[test]
    fn the_stop_set_is_the_originals_endoftext_and_im_end() {
        assert_eq!(original_stop_tokens(248_046), vec![248_046, 248_044]);
        assert_eq!(original_stop_tokens(248_044), vec![248_044]);
        assert!(original_stop_tokens(248_046).contains(&ENDOFTEXT_TOKEN), "generate.cpp stops on <|endoftext|> as well");
    }

    #[derive(Default)]
    struct Fake {
        fresh: bool,
        log: Vec<&'static str>,
        fail_reset: bool,
        reset_leaves_state: bool,
        prefill: Option<SpecError>,
        decode: Option<SpecError>,
        emitted: Vec<i32>,
        resume_at: Option<usize>,
        prefilled_from: Option<usize>,
        ended: Option<Result<(), ServeError>>,
    }
    impl RequestOwners for Fake {
        fn is_fresh(&self) -> bool {
            self.fresh
        }
        fn reset(&mut self) -> Result<(), Error> {
            self.log.push("reset");
            if self.fail_reset {
                return Err(Error::CudaExecution);
            }
            self.fresh = !self.reset_leaves_state;
            Ok(())
        }
        fn resume(&mut self, request: &ServeRequest) -> Option<usize> {
            let resume = self.resume_at.map(|r| r.min(request.prompt.len()))?;
            self.log.push("resume");
            self.fresh = false;
            Some(resume)
        }
        fn prefill(&mut self, _: &ServeRequest, resume: usize, cancel: &mut dyn FnMut() -> bool) -> Result<(), SpecError> {
            self.log.push("prefill");
            self.prefilled_from = Some(resume);
            self.fresh = false;
            if let Some(error) = self.prefill {
                return Err(error);
            }
            if cancel() {
                return Err(SpecError::Cancelled);
            }
            Ok(())
        }
        fn decode(
            &mut self,
            request: &ServeRequest,
            emit: &mut dyn FnMut(&[i32]) -> Result<(), Error>,
            _: &mut dyn FnMut() -> bool,
        ) -> Result<ServeOutcome, SpecError> {
            self.log.push("decode");
            if let Some(error) = self.decode {
                return Err(error);
            }
            emit(&[3, 4]).map_err(SpecError::Forward)?;
            self.emitted.extend([3, 4]);
            Ok(ServeOutcome { stop: ServeStop::Length, produced: 2.min(request.max_new), rounds: 1 })
        }
        fn finish(&mut self, ended: Result<(), ServeError>) {
            self.log.push("finish");
            self.ended = Some(ended);
        }
    }

    #[test]
    fn a_resumed_request_skips_the_reset_reads_from_the_resume_point_and_always_finishes() {
        let mut owners = Fake { resume_at: Some(5), ..Default::default() };
        run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap();
        assert_eq!(owners.log, ["resume", "prefill", "decode", "finish"]);
        assert_eq!((owners.prefilled_from, owners.ended), (Some(5), Some(Ok(()))));
        // a resume that would swallow the last prompt token is refused as broken, and still finished
        let mut owners = Fake { resume_at: Some(8), ..Default::default() };
        let error = run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap_err();
        assert_eq!(error, ServeError::Broken(Error::InvalidPosition));
        assert_eq!(owners.log, ["resume", "finish"]);
        // the outcome of a failed request reaches finish
        let mut owners = Fake { resume_at: Some(0), decode: Some(SpecError::Forward(Error::NonFinite)), ..Default::default() };
        run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap_err();
        assert_eq!(owners.ended, Some(Err(ServeError::Failed(Error::NonFinite))));
        // without a cache the reset path runs and the prompt is read from 0
        let mut owners = Fake::default();
        run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap();
        assert_eq!(owners.log, ["reset", "prefill", "decode", "finish"]);
        assert_eq!(owners.prefilled_from, Some(0));
    }

    #[test]
    fn admission_follows_generate_cpp() {
        assert_eq!(admit(&request(10, 20), 38), Ok(()));
        assert_eq!(admit(&request(10, 21), 38), Err(Admission::Context));
        assert_eq!(admit(&request(0, 5), 100), Err(Admission::EmptyPrompt));
        assert_eq!(admit(&request(5, 0), 100), Err(Admission::NoOutput));
        let mut bad = request(5, 5);
        bad.prompt[2] = 248_320;
        assert_eq!(admit(&bad, 100), Err(Admission::BadToken));
        let mut bad = request(5, 5);
        bad.eos = vec![-1];
        assert_eq!(admit(&bad, 100), Err(Admission::BadToken));
        let mut bad = request(5, 5);
        bad.spec_min_p = 1.5;
        assert_eq!(admit(&bad, 100), Err(Admission::BadToken));
        let mut huge = request(5, 5);
        huge.max_new = usize::MAX;
        assert_eq!(admit(&huge, i64::MAX), Err(Admission::Context));
    }

    #[test]
    fn a_fresh_stack_skips_the_reset_and_a_used_one_resets_first() {
        let mut fresh = Fake { fresh: true, ..Default::default() };
        let out = run_request(&mut fresh, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap();
        assert_eq!(fresh.log, ["prefill", "decode", "finish"]);
        assert_eq!(out.produced, 2);
        let mut used = Fake::default();
        run_request(&mut used, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap();
        assert_eq!(used.log, ["reset", "prefill", "decode", "finish"]);
    }

    #[test]
    fn a_refused_request_touches_no_owner() {
        let mut owners = Fake::default();
        let error = run_request(&mut owners, &request(8, 400), 100, &mut |_| Ok(()), &mut || false).unwrap_err();
        assert_eq!(error, ServeError::Refused(Admission::Context));
        assert!(owners.log.is_empty());
        // cancelled before the first owner call
        let error = run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || true).unwrap_err();
        assert_eq!(error, ServeError::Cancelled);
        assert!(owners.log.is_empty());
    }

    #[test]
    fn an_unrecoverable_reset_is_broken_not_failed() {
        let mut owners = Fake { fail_reset: true, ..Default::default() };
        let error = run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap_err();
        assert_eq!(error, ServeError::Broken(Error::CudaExecution));
        assert_eq!(owners.log, ["reset"]);
        // a reset that reports success but leaves state behind is a broken stack as well
        let mut owners = Fake { reset_leaves_state: true, ..Default::default() };
        let error = run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap_err();
        assert_eq!(error, ServeError::Broken(Error::IdentityMismatch));
        assert_eq!(owners.log, ["reset"]);
    }

    #[test]
    fn prefill_and_decode_errors_keep_their_class() {
        let mut owners = Fake { fresh: true, prefill: Some(SpecError::Cancelled), ..Default::default() };
        let error = run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap_err();
        assert_eq!(error, ServeError::Cancelled);
        assert_eq!(owners.log, ["prefill", "finish"], "no decode after a failed prefill");
        let mut owners = Fake { fresh: true, prefill: Some(SpecError::Forward(Error::NonFinite)), ..Default::default() };
        let error = run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap_err();
        assert_eq!(error, ServeError::Failed(Error::NonFinite));
        let mut owners = Fake { fresh: true, decode: Some(SpecError::Forward(Error::IdentityMismatch)), ..Default::default() };
        let error = run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || false).unwrap_err();
        assert_eq!(error, ServeError::Failed(Error::IdentityMismatch));
        // a cancel that fires during the prompt surfaces from the prefill
        let mut owners = Fake { fresh: true, ..Default::default() };
        let mut calls = 0;
        let error = run_request(&mut owners, &request(8, 4), 100, &mut |_| Ok(()), &mut || {
            calls += 1;
            calls > 1
        })
        .unwrap_err();
        assert_eq!(error, ServeError::Cancelled);
        assert_eq!(owners.log, ["prefill", "finish"]);
    }

    #[test]
    fn emitted_rounds_reach_the_caller_and_an_emit_failure_fails_the_request() {
        let mut owners = Fake { fresh: true, ..Default::default() };
        let mut seen = Vec::new();
        run_request(&mut owners, &request(8, 4), 100, &mut |t| { seen.extend_from_slice(t); Ok(()) }, &mut || false).unwrap();
        assert_eq!(seen, [3, 4]);
        let mut owners = Fake { fresh: true, ..Default::default() };
        let error = run_request(&mut owners, &request(8, 4), 100, &mut |_| Err(Error::InputRead), &mut || false).unwrap_err();
        assert_eq!(error, ServeError::Failed(Error::InputRead));
    }
}

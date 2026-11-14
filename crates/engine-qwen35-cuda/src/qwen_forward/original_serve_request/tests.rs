//! Pins the request flow of the serve layer: the stop set, reset and resume rules for fresh, used and resumed
//! stacks, admission as in generate.cpp, untouched owners on refusal, error classes and emit failure handling.

use super::super::original_serve_engine::ServeStop;
use super::{
    Admission, ENDOFTEXT_TOKEN, Error, RequestOwners, ServeError, ServeOutcome, ServeRequest, SpecError, admit,
    original_stop_tokens, run_request,
};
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
    fn prefill(&mut self, _: &ServeRequest, resume: usize, cancel: &mut impl FnMut() -> bool) -> Result<(), SpecError> {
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
        emit: &mut impl FnMut(&[i32]) -> Result<(), Error>,
        _: &mut impl FnMut() -> bool,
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
    let mut owners =
        Fake { resume_at: Some(0), decode: Some(SpecError::Forward(Error::NonFinite)), ..Default::default() };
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
    let mut owners =
        Fake { fresh: true, decode: Some(SpecError::Forward(Error::IdentityMismatch)), ..Default::default() };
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
    run_request(
        &mut owners,
        &request(8, 4),
        100,
        &mut |t| {
            seen.extend_from_slice(t);
            Ok(())
        },
        &mut || false,
    )
    .unwrap();
    assert_eq!(seen, [3, 4]);
    let mut owners = Fake { fresh: true, ..Default::default() };
    let error =
        run_request(&mut owners, &request(8, 4), 100, &mut |_| Err(Error::InputRead), &mut || false).unwrap_err();
    assert_eq!(error, ServeError::Failed(Error::InputRead));
}

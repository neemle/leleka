//! The step of `OriginalServeStack::decode_phase` that serves one request over the host: run the engine, note the
//! end of the request and settle the served state. Separate from `decode_phase_steps`, which prepares its inputs.

use super::{
    Clock, Error, NativeServePort, OriginalServeEngine, OriginalServeHost, OriginalServePool, OriginalServeSettings,
    OriginalSpecController, Result, ServeConversation, ServeOutcome, ServeRequest, SpecError, StackConfig, StackPoint,
    TtftMarks, VOCABULARY, dbg_el, operator_text, profile, serve_request,
};
use crate::qwen_forward::original_serve_engine::{OriginalServePort, ServeCallbacks, SpeculativeRequest};
use crate::qwen_forward::original_serve_host::HostOutcome;
use leleka_cuda_driver::{OriginalVerifier, OriginalVerifyWindowResources};

type Verifier<'a, 'ctx> = OriginalVerifier<'ctx, OriginalVerifyWindowResources<'ctx>>;

/// The borrowed state the serve step reads and writes besides the verifier and the host.
pub(super) struct ServeEnv<'r, 'ctx> {
    pub(super) config: &'r StackConfig,
    pub(super) settings: &'r OriginalServeSettings,
    pub(super) controller: &'r mut OriginalSpecController,
    pub(super) marks: &'r mut TtftMarks,
    pub(super) arm_label: &'r str,
    pub(super) conversation: &'r mut Option<ServeConversation<StackPoint<'ctx>>>,
    pub(super) prefix_live: bool,
    pub(super) tail_consumed: &'r mut Option<Vec<i32>>,
    pub(super) broken: &'r mut Option<Error>,
    pub(super) want_tail: bool,
}

/// What the serve step hands back: the request's result, the verifier, and the host's outcome.
pub(super) type Served<'a, 'ctx> =
    (std::result::Result<ServeOutcome, SpecError>, Verifier<'a, 'ctx>, Option<HostOutcome>);

/// Run the request over the engine built from `verifier` and `host`, settle the state and finish the host.
pub(super) fn serve_over_host<'a, 'ctx, P: OriginalServePool<'ctx>>(
    verifier: Verifier<'a, 'ctx>,
    host: Result<OriginalServeHost<'_, 'ctx, P>>,
    request: &ServeRequest,
    channels: (&mut impl FnMut(&[i32]) -> Result<()>, &mut impl FnMut() -> bool),
    mut env: ServeEnv<'_, 'ctx>,
) -> std::result::Result<Served<'a, 'ctx>, SpecError> {
    let host = match host {
        Err(error) => return Ok((Err(SpecError::Forward(error)), verifier, None)),
        Ok(host) => host,
    };
    let decode = host.decode_settings();
    let port = super::super::super::original_serve_engine::TracePort(NativeServePort::new(verifier, host, decode));
    let engine = OriginalServeEngine::new(port, VOCABULARY, env.settings.max_t, env.settings.max_drafts());
    let mut engine = match engine {
        Err(_) => {
            // `new` consumed the port on failure; the verifier is gone with it. Treated as lost below.
            env.broken.get_or_insert(Error::IdentityMismatch);
            return Err(SpecError::Forward(Error::IdentityMismatch));
        }
        Ok(engine) => engine,
    };
    crate::bringup_trace!("DBG[{:.0}s] decode: engine ready, serving", dbg_el());
    let result = run_engine(&mut engine, request, channels, &mut env);
    let (mut verifier, mut host) = engine.into_port().0.into_parts();
    settle_served(&mut verifier, &mut host, &result, &mut env);
    let outcome = host.finish();
    Ok((result, verifier, Some(outcome)))
}

/// `serve_request` over the engine, timed, with the controller's round counters taken for this request.
fn run_engine<P: OriginalServePort>(
    engine: &mut OriginalServeEngine<P>,
    request: &ServeRequest,
    channels: (&mut impl FnMut(&[i32]) -> Result<()>, &mut impl FnMut() -> bool),
    env: &mut ServeEnv<'_, '_>,
) -> std::result::Result<ServeOutcome, SpecError> {
    let (emit, cancel) = channels;
    let (config, controller, marks) = (env.config, &mut *env.controller, &mut *env.marks);
    let started = config.clock.now();
    let serve_span = profile::span("decode.serve");
    let result = engine.set_min_p(request.spec_min_p).map_err(SpecError::Forward).and_then(|()| {
        let speculative = SpeculativeRequest::from_request(request);
        let callbacks = ServeCallbacks {
            emit: |tokens: &[i32]| {
                marks.note_first_round(&config.clock);
                emit(tokens)
            },
            cancel: &mut *cancel,
            clock_ms: || config.clock.since(started).as_secs_f64() * 1e3,
        };
        serve_request(controller, engine, speculative, callbacks)
    });
    drop(serve_span);
    note_request_end(controller, env.arm_label, &result);
    result
}

/// The controller's round counters belong to this request in every window policy.
fn note_request_end(
    controller: &mut OriginalSpecController,
    arm_label: &str,
    result: &std::result::Result<ServeOutcome, SpecError>,
) {
    let stats = controller.take_stats();
    if controller.stats_traced() {
        eprintln!("DBG spec-stats arm={} {}", arm_label, stats.line());
    }
    if let Err(e) = result {
        crate::bringup_trace!("DBG[{:.0}s] serve_request err {e:?}", dbg_el());
    }
}

/// After the request: the GPU profile line, then the state settle that the conversation cache or the prefix tail needs.
fn settle_served<'a, 'ctx, P: OriginalServePool<'ctx>>(
    verifier: &mut Verifier<'a, 'ctx>,
    host: &mut OriginalServeHost<'_, 'ctx, P>,
    result: &std::result::Result<ServeOutcome, SpecError>,
    env: &mut ServeEnv<'_, 'ctx>,
) {
    // LELEKA_VERIFY_PROFILE=1: the GPU stage times of the request's windows (empty otherwise)
    let gpu_profile = verifier.profile_report();
    if !gpu_profile.is_empty() {
        eprintln!("DBG verify-profile:{gpu_profile}");
    }
    let (live, tail) = settle_wanted(host, result, env);
    if !((result.is_ok() && env.config.settle_state) || live || tail) {
        return;
    }
    settle_state_into(verifier, host, env, (live, tail));
}

/// Whether the session can be continued as is (`live`: conversation cache) and whether the prefix tail checkpoints
/// (`tail`).
fn settle_wanted<'ctx, P: OriginalServePool<'ctx>>(
    host: &OriginalServeHost<'_, 'ctx, P>,
    result: &std::result::Result<ServeOutcome, SpecError>,
    env: &ServeEnv<'_, '_>,
) -> (bool, bool) {
    // conversation cache: the session can be continued as is only when the draft ring
    // stands at its position (then its recurrent state is settled to match)
    let live =
        env.conversation.is_some() && matches!(result, Ok(_) | Err(SpecError::Cancelled)) && host.draft_in_step();
    // prefix cache, TailMode::Reply: the session settled and the ring in step (the final window was drafted)
    let tail = env.want_tail && result.is_ok() && env.prefix_live && host.draft_in_step();
    if env.want_tail && result.is_ok() && !tail {
        operator_text(
            "prefix tail: the draft ring is not at the session's position; no checkpoint at the end of this decode",
        );
    }
    (live, tail)
}

/// Settle the verifier's recurrent state into the session and note what the settled session is good for.
fn settle_state_into<'a, 'ctx, P: OriginalServePool<'ctx>>(
    verifier: &mut Verifier<'a, 'ctx>,
    host: &mut OriginalServeHost<'_, 'ctx, P>,
    env: &mut ServeEnv<'_, 'ctx>,
    wanted: (bool, bool),
) {
    let (live, tail) = wanted;
    match host.settle_state(verifier) {
        Ok(()) if live => {
            if let Some(conversation) = env.conversation.as_mut() {
                conversation.note_live(host.committed().to_vec());
            }
        }
        Ok(()) if tail => *env.tail_consumed = Some(host.committed().to_vec()),
        Ok(()) => {}
        Err(error) => {
            // settling is the last device work of the request: without this line the leg leaves no trace at all
            operator_text(&format!("settle state after the decode: {error:?}"));
            env.broken.get_or_insert(error);
        }
    }
}

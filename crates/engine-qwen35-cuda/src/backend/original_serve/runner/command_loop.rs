//! The command loop of the Original owner: publish readiness, then receive commands, sweep idle sessions while none
//! arrives, and answer Load (refused), Reconfigure, Unload and Generate until unload or shutdown.

use super::{
    BackendError, Command, Duration, GenerateEnv, IdleSweep, Live, LoadPhase, LoadedModel, Ordering,
    OriginalServeStack, Receiver, ReopenEnv, Reply, Shared, SystemClock, Tokenizer, abandon_stack, exhausted, invalid,
    load_failure, mpsc, reconfigure, serve_generate, sweep_idle, unavailable,
};

/// What the loop reads and does not change: the channel, the flags, the model handle and the clock.
pub(super) struct LoopCtx<'r, 'a, 'ctx> {
    pub(super) rx: &'r Receiver<Command>,
    pub(super) shared: &'r Shared,
    pub(super) reopen: ReopenEnv<'a, 'ctx, 'r>,
    pub(super) loaded: &'r LoadedModel,
    pub(super) tokenizer: &'r Tokenizer,
    pub(super) eos: u32,
    pub(super) clock: &'r SystemClock,
    /// The tier counters after the previous request, kept by the owner loop for its life.
    pub(super) last_tier: &'r std::cell::RefCell<Option<leleka_memory::telemetry::TierCounters>>,
}

impl<'r> LoopCtx<'r, '_, '_> {
    /// What a generate command reads: the loop's facts and the settings in force.
    fn generate_env(&self, live: &Live<'_, '_, '_>) -> GenerateEnv<'_> {
        GenerateEnv {
            shared: self.shared,
            tokenizer: self.tokenizer,
            eos: self.eos,
            loaded: self.loaded,
            clock: self.clock,
            spec_min_p: live.options.spec_min_p,
            context_tokens: *live.context_tokens,
            memory: self.reopen.memory,
            settings: self.reopen.binding.settings(),
            previous_tier: self.last_tier,
        }
    }
}

/// The state is ready: refuse a cancelled load, publish readiness and answer the load. `false`: nobody was listening.
pub(super) fn announce(
    shared: &Shared,
    reply: &Reply<LoadedModel>,
    loaded: &LoadedModel,
    stack: &mut Option<OriginalServeStack<'_, '_>>,
) -> Result<bool, BackendError> {
    if shared.shutdown.load(Ordering::Acquire) {
        abandon_stack(stack);
        return Err(load_failure(LoadPhase::Cancellation, unavailable("native load cancelled")));
    }
    shared.ready.store(true, Ordering::Release);
    crate::load_clock::lap("ready_published");
    if reply.send(Ok(loaded.clone())).is_err() {
        shared.ready.store(false, Ordering::Release);
        abandon_stack(stack);
        return Ok(false);
    }
    Ok(true)
}

/// Serve commands until unload or shutdown; the unload's reply target is handed back to answer after the close.
pub(super) fn command_loop<'a, 'ctx>(
    ctx: &LoopCtx<'_, 'a, 'ctx>,
    live: &mut Live<'_, 'a, 'ctx>,
) -> Result<Option<Reply<()>>, BackendError> {
    let mut sweep = IdleSweep::new(Duration::from_secs(15), ctx.clock);
    while !ctx.shared.shutdown.load(Ordering::Acquire) {
        match ctx.rx.recv_timeout(Duration::from_millis(100)) {
            Err(mpsc::RecvTimeoutError::Timeout) => sweep_idle(live.stack, &mut sweep, ctx.clock, ctx.shared),
            Err(_) => break,
            Ok(command) => {
                if let Some(reply) = handle_command(ctx, live, command)? {
                    return Ok(Some(reply));
                }
            }
        }
    }
    Ok(None)
}

fn handle_command<'a, 'ctx>(
    ctx: &LoopCtx<'_, 'a, 'ctx>,
    live: &mut Live<'_, 'a, 'ctx>,
    command: Command,
) -> Result<Option<Reply<()>>, BackendError> {
    match command {
        Command::Load(_, _, reply) => {
            let _ = reply.send(Err(exhausted("unload the existing model before another load")));
        }
        Command::Reconfigure(text, reply) => {
            let _ = reply.send(reconfigure(&ctx.reopen, live, &text));
        }
        Command::Unload(candidate, reply) => {
            if &candidate == ctx.loaded {
                return Ok(Some(reply));
            }
            let _ = reply.send(Err(invalid("unknown loaded model handle")));
        }
        Command::Generate(candidate, request, cancel, reply) => {
            let env = ctx.generate_env(live);
            serve_generate(&env, live.stack, (candidate, request, cancel, reply))?;
        }
    }
    Ok(None)
}

/// A failed close stops the engine; the unload (if that ended the loop) is answered with the close's result.
pub(super) fn answer_unload(shared: &Shared, closed: Result<(), BackendError>, unload_reply: Option<Reply<()>>) {
    if closed.is_err() {
        shared.shutdown.store(true, Ordering::Release);
    }
    if let Some(reply) = unload_reply {
        let _ = reply.send(closed);
    }
}

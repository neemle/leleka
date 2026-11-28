//! `Command::Reconfigure` of the Original owner loop: close the old stack, open one with the new settings, or reopen
//! the previous ones when that fails. Separate from `runner` because it is one command with its own roll-back.

use super::{
    BackendError, Clock, Duration, ErrorCode, ModelBinding, Ordering, OriginalServeOptions, OriginalServeStack,
    RECONFIGURE_HEADROOM_BYTES, Rc, Shared, SystemClock, open_error, publish_prefix_summary, stack_config, thread,
    unavailable,
};
use leleka_cuda_driver::Context;
use leleka_memory::MemoryServices;
use std::time::Instant;

type Stack<'a, 'ctx> = OriginalServeStack<'a, 'ctx>;

/// The run-time state of the owner loop that `Command::Reconfigure` may replace.
pub(super) struct Live<'r, 'a, 'ctx> {
    pub(super) options: &'r mut OriginalServeOptions,
    pub(super) context_tokens: &'r mut u32,
    pub(super) workers: &'r mut i32,
    pub(super) stack: &'r mut Option<Stack<'a, 'ctx>>,
}

/// What a reconfigure reads: the owners the new stack is built over, the shared flags and the clock.
pub(super) struct ReopenEnv<'a, 'ctx, 'r> {
    pub(super) binding: &'a ModelBinding,
    pub(super) context: &'ctx Rc<Context<'ctx>>,
    pub(super) shared: &'r Shared,
    pub(super) clock: &'r SystemClock,
    pub(super) memory: &'r MemoryServices,
}

/// The old stack is closed before the new one opens, so the new one's pinned host memory (K/V, rings, pools) must fit
/// in
/// what is free now. Refuse up front on a starved host instead of leaving the engine without a stack (live native run
/// 2026-10-25).
fn refuse_starved_host(memory: &MemoryServices) -> Result<(), BackendError> {
    if let Some(governor) = memory.governor() {
        let need = governor.policy().soft_floor.saturating_add(RECONFIGURE_HEADROOM_BYTES);
        if let Some(available) = governor.probe().effective_available().filter(|available| *available < need) {
            return Err(starved_host_error(available, need));
        }
    }
    Ok(())
}

fn starved_host_error(available: u64, need: u64) -> BackendError {
    BackendError {
        code: ErrorCode::ResourceExhausted,
        message: format!(
            "reconfigure refused: only {} MiB of host memory are available and reopening the serve stack needs {} \
             MiB (the soft floor plus {} MiB); free memory first or restart with `leleka up`; nothing was changed",
            available >> 20,
            need >> 20,
            RECONFIGURE_HEADROOM_BYTES >> 20
        ),
        retryable: false,
    }
}

fn open_stack<'a, 'ctx>(
    env: &ReopenEnv<'a, 'ctx, '_>,
    options: &OriginalServeOptions,
    tokens: u32,
) -> Result<(Stack<'a, 'ctx>, i32), BackendError> {
    let config = stack_config(options, tokens, (env.memory, env.binding.settings()))?;
    let workers = config.cpu_workers;
    let opened = OriginalServeStack::open(env.binding, env.context.as_ref(), Rc::clone(env.context), config)
        .map_err(|failure| open_error(&failure))?;
    Ok((opened, workers))
}

/// The previous settings are reopened after the new ones failed; with no stack left the process ends a moment after
/// the reply.
fn roll_back<'a, 'ctx>(
    env: &ReopenEnv<'a, 'ctx, '_>,
    live: &mut Live<'_, 'a, 'ctx>,
    failure: &BackendError,
) -> Result<(), BackendError> {
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-serve reconfigure failed: {}; reopening with the previous settings",
        failure.message
    );
    match open_stack(env, live.options, *live.context_tokens) {
        Ok((again, w)) => {
            publish_prefix_summary(&again, env.shared);
            *live.stack = Some(again);
            *live.workers = w;
            env.shared.ready.store(true, Ordering::Release);
        }
        Err(_) => {
            env.shared.shutdown.store(true, Ordering::Release);
            return Err(exit_for_restart());
        }
    }
    Ok(())
}

/// No stack is left and none can be built here: end the process a moment after the reply goes out so that the
/// supervisor starts a fresh engine instead of keeping a half-dead one.
fn exit_for_restart() -> BackendError {
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-serve: reconfigure and rollback both failed; exiting so that the supervisor restarts the engine"
    );
    thread::spawn(|| {
        thread::sleep(Duration::from_secs(2));
        std::process::exit(70);
    });
    unavailable("reconfigure failed and the previous settings could not be restored")
}

/// Close the old stack and open one with the new settings; on failure the previous settings come back and the reply is
/// the refusal.
fn swap_stack<'a, 'ctx>(
    env: &ReopenEnv<'a, 'ctx, '_>,
    live: &mut Live<'_, 'a, 'ctx>,
    next: (OriginalServeOptions, u32),
) -> Result<(), BackendError> {
    let (next_options, next_context) = next;
    match open_stack(env, &next_options, next_context) {
        Ok((opened, w)) => {
            publish_prefix_summary(&opened, env.shared);
            *live.stack = Some(opened);
            *live.options = next_options;
            *live.context_tokens = next_context;
            *live.workers = w;
            Ok(())
        }
        Err(failure) => {
            roll_back(env, live, &failure)?;
            Err(BackendError {
                code: ErrorCode::InvalidRequest,
                message: format!("reconfigure refused: {}; the previous settings are back", failure.message),
                retryable: false,
            })
        }
    }
}

/// `Command::Reconfigure`: new inference settings as a JSON document; the reply is the effective settings.
pub(super) fn reconfigure<'a, 'ctx>(
    env: &ReopenEnv<'a, 'ctx, '_>,
    live: &mut Live<'_, 'a, 'ctx>,
    text: &str,
) -> Result<String, BackendError> {
    let tuning = crate::serve_tuning::Tuning::parse(text).map_err(super::super::super::invalid_dynamic)?;
    let mut next_options = live.options.clone();
    let mut next_context = *live.context_tokens;
    let changed = tuning.apply(&mut next_options, &mut next_context).map_err(super::super::super::invalid_dynamic)?;
    if changed.is_empty() || live.stack.is_none() {
        return Ok(crate::serve_tuning::describe(live.options, *live.context_tokens, *live.workers, None).to_string());
    }
    use std::io::Write;
    refuse_starved_host(env.memory)?;
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve reconfigure: {changed:?}; reopening the serve stack");
    let started = env.clock.now();
    env.shared.ready.store(false, Ordering::Release);
    if let Some(old) = live.stack.take() {
        if old.close().is_err() {
            env.shared.shutdown.store(true, Ordering::Release);
            return Err(unavailable("Original serve stack cleanup failed during reconfigure"));
        }
    }
    swap_stack(env, live, (next_options, next_context))?;
    Ok(publish_effective(env, live, started))
}

/// The new stack serves: ready again, the telemetry carries the effective settings, which are also the reply.
fn publish_effective(env: &ReopenEnv<'_, '_, '_>, live: &Live<'_, '_, '_>, started: Instant) -> String {
    use std::io::Write;
    env.shared.ready.store(true, Ordering::Release);
    leleka_memory::telemetry::set_context_max(u64::from(*live.context_tokens));
    let effective = crate::serve_tuning::describe(live.options, *live.context_tokens, *live.workers, None);
    leleka_memory::telemetry::set_settings(effective.clone());
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-serve reconfigure done in {:.1} s",
        env.clock.since(started).as_secs_f64()
    );
    effective.to_string()
}

//! Moved out of the parent module by STRA-338: fn run.

#[allow(unused_imports)]
use super::*;

/// Open the stack, answer the load, then serve commands until unload/shutdown. Returns the unload reply
/// target, as `serve_load` does after its loop.
pub(in super::super::super) fn run(args: Run<'_, '_>) -> Result<(), BackendError> {
    let Run {
        context_tokens,
        rx,
        shared,
        binding,
        context,
        tokenizer,
        eos,
        loaded,
        reply,
        options,
        model_files,
        clock,
        gpu_ordinal,
    } = args;
    // the settings can change at run time (`Command::Reconfigure`): this thread owns the current copy
    let mut options = options.clone();
    let mut context_tokens = context_tokens;
    options.validate()?;
    let (stack, mut workers) = open_run_stack(&binding, &context, &options, context_tokens, &loaded, &model_files)?;
    emit_cache_line(&stack);
    publish_prefix_summary(&stack, shared);
    crate::load_clock::lap("serve_stack_open_total");
    #[cfg(target_os = "linux")]
    drop_model_page_cache(&options, &model_files);
    leleka_memory::telemetry::set_settings(crate::serve_tuning::describe(&options, context_tokens, workers, None));
    // operator telemetry: GPU/RAM/CPU once a second, throughput and cache hits recorded per request
    leleka_memory::telemetry::set_context_max(u64::from(context_tokens));
    let _telemetry = leleka_memory::telemetry::start(gpu_probe(gpu_ordinal), Duration::from_secs(1));
    let mut stack = Some(stack);
    if shared.shutdown.load(Ordering::Acquire) {
        abandon_stack(&mut stack);
        return Err(load_failure(LoadPhase::Cancellation, unavailable("native load cancelled")));
    }
    shared.ready.store(true, Ordering::Release);
    crate::load_clock::lap("ready_published");
    if reply.send(Ok(loaded.clone())).is_err() {
        shared.ready.store(false, Ordering::Release);
        abandon_stack(&mut stack);
        drop(stack);
        let _ = Rc::try_unwrap(context).map(|c| c.close());
        return Ok(());
    }
    let mut unload_reply = None;
    let mut sweep = IdleSweep::new(Duration::from_secs(15), &clock);
    let reopen = ReopenEnv { binding: &binding, context: &context, shared, clock: &clock };
    while !shared.shutdown.load(Ordering::Acquire) {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Err(mpsc::RecvTimeoutError::Timeout) => {
                sweep_idle(&mut stack, &mut sweep, &clock, shared);
                continue;
            }
            Err(_) => break,
            Ok(Command::Load(_, _, reply)) => {
                let _ = reply.send(Err(exhausted("unload the existing model before another load")));
            }
            Ok(Command::Reconfigure(text, reply)) => {
                let mut live = Live {
                    options: &mut options,
                    context_tokens: &mut context_tokens,
                    workers: &mut workers,
                    stack: &mut stack,
                };
                let _ = reply.send(reconfigure(&reopen, &mut live, &text));
            }
            Ok(Command::Unload(candidate, reply)) => {
                if candidate != loaded {
                    let _ = reply.send(Err(invalid("unknown loaded model handle")));
                } else {
                    unload_reply = Some(reply);
                    break;
                }
            }
            Ok(Command::Generate(candidate, request, cancel, reply)) => {
                let env = GenerateEnv {
                    shared,
                    tokenizer: &tokenizer,
                    eos,
                    loaded: &loaded,
                    clock: &clock,
                    spec_min_p: options.spec_min_p,
                    context_tokens,
                };
                serve_generate(&env, &mut stack, (candidate, request, cancel, reply))?;
            }
        }
    }
    shared.ready.store(false, Ordering::Release);
    let stack_closed = close_stack(stack.take());
    // the stack's borrow of the context ends with it
    drop(stack);
    let closed = close_context(context)?.and(stack_closed);
    if closed.is_err() {
        shared.shutdown.store(true, Ordering::Release);
    }
    if let Some(reply) = unload_reply {
        let _ = reply.send(closed);
    }
    Ok(())
}

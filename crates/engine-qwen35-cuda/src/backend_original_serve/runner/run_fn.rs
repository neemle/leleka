//! Moved out of the parent module by STRA-338: fn run.

#[allow(unused_imports)]
use super::*;

/// Open the stack, answer the load, then serve commands until unload/shutdown. Returns the unload reply
/// target, as `serve_load` does after its loop.
pub(in super::super::super) fn run(args: Run<'_, '_>) -> Result<(), BackendError> {
    #[rustfmt::skip]
    let Run { context_tokens, rx, shared, binding, context, tokenizer, eos, loaded, reply, options, model_files,
        clock, gpu_ordinal } = args;
    // the settings can change at run time (`Command::Reconfigure`): this thread owns the current copy
    let mut options = options.clone();
    let mut context_tokens = context_tokens;
    options.validate()?;
    let (stack, mut workers) = open_run_stack(&binding, &context, &options, context_tokens, &loaded, &model_files)?;
    publish_open(&stack, shared, (&options, &model_files), (context_tokens, workers));
    let _telemetry = leleka_memory::telemetry::start(gpu_probe(gpu_ordinal), Duration::from_secs(1));
    let mut stack = Some(stack);
    if !announce(shared, reply, &loaded, &mut stack)? {
        drop(stack);
        let _ = Rc::try_unwrap(context).map(|c| c.close());
        return Ok(());
    }
    #[rustfmt::skip]
    let ctx = LoopCtx { rx, shared, loaded: &loaded, tokenizer: &tokenizer, eos, clock: &clock,
        reopen: ReopenEnv { binding: &binding, context: &context, shared, clock: &clock } };
    let mut live =
        Live { options: &mut options, context_tokens: &mut context_tokens, workers: &mut workers, stack: &mut stack };
    let unload_reply = command_loop(&ctx, &mut live)?;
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

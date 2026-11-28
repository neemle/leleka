//! The owner loop of the Original serve stack: open it, answer the load, serve commands until unload.

use super::{
    BackendError, Duration, Live, LoopCtx, Ordering, Rc, RecordedModel, ReopenEnv, Run, announce, answer_unload,
    close_context, close_stack, command_loop, gpu_probe, open_run_stack, publish_open,
};
use leleka_memory::telemetry;
use leleka_memory_os::HostProc;

/// Open the stack, answer the load, then serve commands until unload/shutdown. Returns the unload reply
/// target, as `serve_load` does after its loop.
pub(in super::super::super) fn run(args: Run<'_, '_>) -> Result<(), BackendError> {
    #[rustfmt::skip]
    let Run { mut context_tokens, rx, shared, binding, context, tokenizer, eos, loaded, reply, options, model_files,
        memory, clock, gpu_ordinal, last_tier } = args;
    // the settings can change at run time (`Command::Reconfigure`): this thread owns the current copy
    let mut options = options.clone();
    options.validate()?;
    let model = RecordedModel { artifact_digest: &loaded.descriptor.artifact_digest, files: &model_files };
    let (stack, mut workers) = open_run_stack(&binding, &context, (&options, context_tokens), model, memory)?;
    publish_open(&stack, shared, (&options, &model_files), (context_tokens, workers), memory);
    let _telemetry = telemetry::start(gpu_probe(gpu_ordinal), Duration::from_secs(1), HostProc::default());
    let mut stack = Some(stack);
    if !announce(shared, reply, &loaded, &mut stack)? {
        drop(stack);
        let _ = Rc::try_unwrap(context).map(|c| c.close());
        return Ok(());
    }
    #[rustfmt::skip]
    let ctx = LoopCtx { rx, shared, loaded: &loaded, tokenizer: &tokenizer, eos, clock: &clock, last_tier: &last_tier,
        reopen: ReopenEnv { binding: &binding, context: &context, shared, clock: &clock, memory } };
    let mut live =
        Live { options: &mut options, context_tokens: &mut context_tokens, workers: &mut workers, stack: &mut stack };
    let unload_reply = command_loop(&ctx, &mut live)?;
    shared.ready.store(false, Ordering::Release);
    let stack_closed = close_stack(stack.take());
    // the stack's borrow of the context ends with it
    drop(stack);
    answer_unload(shared, close_context(context)?.and(stack_closed), unload_reply);
    Ok(())
}

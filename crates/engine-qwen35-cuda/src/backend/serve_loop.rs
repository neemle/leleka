//! The command loop of a loaded native model: Load and Reconfigure are refused, Unload ends the loop, Generate runs.
use super::{
    BackendError, Bound, Command, Duration, Job, LoadEnv, LoadedModel, Ordering, PrefixSession, Rc, Reply, Weights,
    exhausted, handle_generate, invalid, mpsc, unsupported,
};
#[cfg(feature = "preview-path")]
use super::{ResidentConversations, ResidentPolicy};
use leleka_cuda_driver::Context;

/// The resident conversations of one loaded model: the live continuation plus (operator opt-in) parked ones.
pub(super) type Conversations<'c> = ResidentConversations<PrefixSession<'c>>;

/// Everything the command loop works on, borrowed from the Load that owns it.
pub(super) struct Serving<'a, 'c, 'd> {
    pub(super) env: &'a LoadEnv<'a>,
    pub(super) bound: &'a Bound,
    pub(super) context: &'a Rc<Context<'d>>,
    pub(super) loaded: &'a LoadedModel,
    pub(super) weights: &'a mut Weights<'c, 'd>,
}
impl<'a, 'c, 'd> Serving<'a, 'c, 'd> {
    pub(super) fn new(
        env: &'a LoadEnv<'a>,
        bound: &'a Bound,
        context: &'a Rc<Context<'d>>,
        loaded: &'a LoadedModel,
        weights: &'a mut Weights<'c, 'd>,
    ) -> Self {
        Self { env, bound, context, loaded, weights }
    }
}

/// Whether the loop goes on after a command.
#[derive(PartialEq)]
enum Flow {
    Continue,
    Unload,
}

// One live continuation, plus (operator opt-in) parked conversations with
// the Original's best-prefix / slot / byte-budget policy. Disabled (the
// default) this is exactly the former single resident prefix.
pub(super) fn new_conversations<'c>(settings: &crate::settings::Settings) -> Conversations<'c> {
    ResidentConversations::<PrefixSession<'_>>::new(ResidentPolicy::from_source(settings.env()).unwrap_or_else(
        |reason| {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "leleka-conversation configuration-rejected reason={reason}; parking disabled"
            );
            ResidentPolicy::disabled()
        },
    ))
}

pub(super) fn serve_commands<'c>(
    sv: &mut Serving<'_, 'c, '_>,
    conversations: &mut Conversations<'c>,
    unload_reply: &mut Option<Reply<()>>,
) -> Result<(), BackendError> {
    while !sv.env.shared.shutdown.load(Ordering::Acquire) {
        match sv.env.rx.recv_timeout(Duration::from_millis(100)) {
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => break,
            Ok(command) => {
                if dispatch(sv, conversations, unload_reply, command)? == Flow::Unload {
                    break;
                }
            }
        }
    }
    Ok(())
}

fn dispatch<'c>(
    sv: &mut Serving<'_, 'c, '_>,
    conversations: &mut Conversations<'c>,
    unload_reply: &mut Option<Reply<()>>,
    command: Command,
) -> Result<Flow, BackendError> {
    match command {
        Command::Load(_, _, reply) => refuse_load(conversations, reply),
        Command::Reconfigure(_, reply) => refuse_reconfigure(reply),
        Command::Unload(candidate, reply) => {
            conversations.clear();
            return Ok(unload(sv.loaded, candidate, reply, unload_reply));
        }
        Command::Generate(candidate, request, cancel, reply) => {
            handle_generate(sv, conversations, Job::new(candidate, request, cancel, reply))?;
        }
    }
    Ok(Flow::Continue)
}

fn refuse_load(conversations: &mut Conversations<'_>, reply: Reply<LoadedModel>) {
    conversations.clear();
    let _ = reply.send(Err(exhausted("unload the existing model before another load")));
}

fn refuse_reconfigure(reply: Reply<String>) {
    let _ = reply.send(Err(unsupported("this backend cannot be reconfigured at run time")));
}

/// The loop ends when the handle is the loaded one; its reply is kept until the model is closed.
fn unload(
    loaded: &LoadedModel,
    candidate: LoadedModel,
    reply: Reply<()>,
    unload_reply: &mut Option<Reply<()>>,
) -> Flow {
    if candidate != *loaded {
        let _ = reply.send(Err(invalid("unknown loaded model handle")));
        return Flow::Continue;
    }
    *unload_reply = Some(reply);
    Flow::Unload
}

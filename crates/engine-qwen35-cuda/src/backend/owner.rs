//! The owner thread loop and the load-failure diagnostics.
use super::{
    BackendError, Command, Duration, EvaluationObserver, InputBindingError, LoadEnv, LoadedModel, ModelDescriptor,
    NativeBackendConfig, Ordering, OwnerExecution, Receiver, Reply, RuntimeConfig, Shared, SystemClock, clear_active,
    invalid, mpsc, serve_load,
};

#[derive(Clone, Copy, Debug)]
pub(super) enum LoadPhase {
    Config,
    Selection,
    Shard0,
    Shard1,
    Artifact,
    Tokenizer,
    Eos,
    SelectedBinding,
    EffectiveMode,
    Cancellation,
    Driver,
    Device,
    Context,
    OutputHead,
    KarCache,
    MoeWeightCache,
    DenseWeightCache,
    OriginalStack,
    Identity,
}

pub(super) fn load_failure(phase: LoadPhase, error: BackendError) -> BackendError {
    use std::io::Write;
    // BackendError.message is deliberately excluded from operator diagnostics.
    let _ = writeln!(std::io::stderr().lock(), "leleka-load phase={phase:?} class={:?}", error.code);
    error
}
pub(super) fn selected_binding_failure(error: InputBindingError) -> BackendError {
    use std::io::Write;
    let phase = LoadPhase::SelectedBinding;
    let _ = writeln!(std::io::stderr().lock(), "leleka-load phase={phase:?} class={error:?}");
    invalid("selected input binding failed")
}
#[cfg(feature = "preview-path")]
pub(super) fn load_forward_failure(
    phase: LoadPhase,
    error: crate::qwen_forward::contract::Error,
    result: BackendError,
) -> BackendError {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "leleka-load phase={phase:?} class={error:?}");
    result
}

/// What the owner thread keeps for its whole life: what it serves with, where its commands arrive and which backend
/// instance it is; one `LoadEnv` is made from it per Load. The owned fields are in the order they are dropped.
pub(super) struct OwnerThread<'a> {
    pub(super) selection: OwnerExecution,
    pub(super) observer: Option<EvaluationObserver>,
    pub(super) commands: Receiver<Command>,
    pub(super) config: NativeBackendConfig,
    /// The serving context this backend serves, made at spawn from `config.context_tokens`.
    pub(super) serving: leleka_cuda_driver::ServingContext,
    pub(super) shared: &'a Shared,
    pub(super) instance: u64,
    /// The operator settings, captured by the spawn from the process environment.
    pub(super) settings: std::sync::Arc<crate::settings::Settings>,
    /// The engine's memory services, created at spawn and dropped (the sampler stopped) with the owner thread.
    pub(super) memory: leleka_memory::MemoryServices,
}
impl OwnerThread<'_> {
    /// Serve the commands of the owner thread until shutdown: every Load runs its generations until Unload.
    pub(super) fn run(&self) {
        let mut serial = 0_u64;
        while !self.shared.shutdown.load(Ordering::Acquire) {
            let command = match self.commands.recv_timeout(Duration::from_millis(100)) {
                Ok(command) => command,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => break,
            };
            match command {
                Command::Load(model, requested, reply) => {
                    let Some(next) = serial.checked_add(1) else {
                        break;
                    };
                    serial = next;
                    self.load(serial, model, requested, reply);
                }
                other => refuse_unloaded(self.shared, other),
            }
        }
    }
    fn load(&self, serial: u64, model: ModelDescriptor, requested: RuntimeConfig, reply: Reply<LoadedModel>) {
        let env = LoadEnv {
            config: &self.config,
            serving: self.serving,
            rx: &self.commands,
            shared: self.shared,
            reply: &reply,
            instance: self.instance,
            serial,
            observer: self.observer.as_ref(),
            execution: self.selection.kind,
            optimized: self.selection.optimized.as_ref(),
            original: self.selection.original.as_ref(),
            settings: &self.settings,
            memory: &self.memory,
            clock: SystemClock,
        };
        if let Err(error) = serve_load(&env, model, requested) {
            let _ = reply.send(Err(error));
        }
    }
}

fn reply_no_model<T>(reply: Reply<T>) {
    let _ = reply.send(Err(invalid("no model is loaded")));
}
/// Every command except Load while nothing is loaded.
fn refuse_unloaded(shared: &Shared, command: Command) {
    match command {
        Command::Generate(_, _, _, reply) => {
            clear_active(shared);
            reply_no_model(reply);
        }
        Command::Unload(_, reply) => reply_no_model(reply),
        Command::Reconfigure(_, reply) => reply_no_model(reply),
        Command::Load(_, _, reply) => reply_no_model(reply),
    }
}

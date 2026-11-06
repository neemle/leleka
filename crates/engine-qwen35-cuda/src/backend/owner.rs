//! The owner thread loop and the load-failure diagnostics.
use super::*;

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
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-load phase={phase:?} class={:?}",
        error.code
    );
    error
}
pub(super) fn selected_binding_failure(error: InputBindingError) -> BackendError {
    use std::io::Write;
    let phase = LoadPhase::SelectedBinding;
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-load phase={phase:?} class={error:?}"
    );
    invalid("selected input binding failed")
}
pub(super) fn load_forward_failure(
    phase: LoadPhase,
    error: crate::qwen_forward::contract::Error,
    result: BackendError,
) -> BackendError {
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-load phase={phase:?} class={error:?}"
    );
    result
}

/// What the owner thread keeps for its whole life; one `LoadEnv` is made from it per Load.
struct OwnerCtx<'a> {
    config: &'a NativeBackendConfig,
    rx: &'a Receiver<Command>,
    shared: &'a Shared,
    instance: u64,
    observer: Option<&'a EvaluationObserver>,
    selection: &'a OwnerExecution,
}
impl<'a> OwnerCtx<'a> {
    fn new(
        config: &'a NativeBackendConfig,
        rx: &'a Receiver<Command>,
        shared: &'a Shared,
        instance: u64,
        observer: Option<&'a EvaluationObserver>,
        selection: &'a OwnerExecution,
    ) -> Self {
        Self {
            config,
            rx,
            shared,
            instance,
            observer,
            selection,
        }
    }
    fn run(&self) {
        let mut serial = 0_u64;
        while !self.shared.shutdown.load(Ordering::Acquire) {
            let command = match self.rx.recv_timeout(Duration::from_millis(100)) {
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
    fn load(
        &self,
        serial: u64,
        model: ModelDescriptor,
        requested: RuntimeConfig,
        reply: Reply<LoadedModel>,
    ) {
        let env = LoadEnv {
            config: self.config,
            rx: self.rx,
            shared: self.shared,
            reply: &reply,
            instance: self.instance,
            serial,
            observer: self.observer,
            execution: self.selection.kind,
            optimized: self.selection.optimized.as_ref(),
            original: self.selection.original.as_ref(),
            settings: crate::settings::process(),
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

pub(super) fn owner(
    config: NativeBackendConfig,
    rx: Receiver<Command>,
    shared: &Shared,
    instance: u64,
    observer: Option<EvaluationObserver>,
    selection: OwnerExecution,
) {
    OwnerCtx::new(
        &config,
        &rx,
        shared,
        instance,
        observer.as_ref(),
        &selection,
    )
    .run();
}

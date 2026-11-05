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

pub(super) fn owner(
    config: NativeBackendConfig,
    rx: Receiver<Command>,
    shared: &Shared,
    instance: u64,
    observer: Option<EvaluationObserver>,
    selection: OwnerExecution,
) {
    let execution = selection.kind;
    let mut serial = 0_u64;
    while !shared.shutdown.load(Ordering::Acquire) {
        let command = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(command) => command,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => break,
        };
        match command {
            Command::Load(model, requested, reply) => {
                serial = match serial.checked_add(1) {
                    Some(value) => value,
                    None => break,
                };
                if let Err(error) = serve_load(
                    &config,
                    &rx,
                    shared,
                    model,
                    requested,
                    &reply,
                    (
                        instance,
                        serial,
                        observer.as_ref(),
                        execution,
                        selection.optimized.as_ref(),
                        selection.original.as_ref(),
                    ),
                ) {
                    let _ = reply.send(Err(error));
                }
            }
            Command::Generate(_, _, _, reply) => {
                clear_active(shared);
                let _ = reply.send(Err(invalid("no model is loaded")));
            }
            Command::Unload(_, reply) => {
                let _ = reply.send(Err(invalid("no model is loaded")));
            }
            Command::Reconfigure(_, reply) => {
                let _ = reply.send(Err(invalid("no model is loaded")));
            }
        }
    }
}

//! The worker's entry points (`run`, `run_with_requests`), its answers while the engine is unloaded (waiting loads,
//! refused reconfigure) and the gate before a reload; also the methods of `GenerationResult` and the defaults of
//! `WorkerStatus` and `WorkerConfig`.

use crate::{adapters::SystemClock, ports::Clock};
use super::{
    Arc, BeforeLoad, Command, Control, Duration, Event, GenerationCommand, GenerationResult, LoadError, LoadReply,
    OsString, RwLock, Stdio, Wake, WorkerConfig, WorkerState, WorkerStatus, mpsc, oneshot, run_supervised, timeout,
    watch,
};

impl GenerationResult {
    pub(crate) fn take(&mut self) -> Self {
        std::mem::replace(self, Self::Finished)
    }

    pub(crate) fn is_closed(&self) -> bool {
        match self {
            Self::Buffered(sender) => sender.is_closed(),
            Self::Streaming(sender) => sender.is_closed(),
            Self::Finished => true,
        }
    }

    pub(crate) async fn closed(&mut self) {
        match self {
            Self::Buffered(sender) => sender.closed().await,
            Self::Streaming(sender) => sender.closed().await,
            Self::Finished => {}
        }
    }

    pub(crate) async fn send_event(&self, event: Event) {
        if let Self::Streaming(sender) = self {
            let _ = sender.send(Ok(event)).await;
        }
    }
}

impl Default for WorkerStatus {
    fn default() -> Self {
        Self {
            state: WorkerState::Unconfigured,
            max_context: None,
            known_max_context: None,
            last_activity: None,
            metrics: crate::metrics::GenerationMetrics::with_history(),
            output_cap: None,
            text_level_engine: false,
        }
    }
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            cuda_memory: None,
            executable: OsString::new(),
            args: Vec::new(),
            startup_timeout: Duration::from_secs(600),
            generation_timeout: None,
            max_restarts: 0,
            lazy: false,
            stall_timeout: None,
            before_load: None,
            min_free_vram_mib: 0,
            vision: None,
        }
    }
}

/// Answer a reconfigure that reached a worker which cannot do it.
pub fn reconfigure_unavailable(reply: oneshot::Sender<Result<String, (u16, String)>>, why: &str) {
    let _ = reply.send(Err((503, why.to_owned())));
}

pub async fn run(
    config: WorkerConfig,
    status: Arc<RwLock<WorkerStatus>>,
    shutdown: watch::Receiver<bool>,
) {
    let (sender, receiver) = mpsc::channel(1);
    run_with_requests(config, status, shutdown, receiver).await;
    drop(sender);
}

pub async fn run_with_requests(
    config: WorkerConfig,
    status: Arc<RwLock<WorkerStatus>>,
    shutdown: watch::Receiver<bool>,
    requests: mpsc::Receiver<GenerationCommand>,
) {
    // The sender stays alive for the duration: with no administrative channel, nothing is ever sent.
    let (_idle, control) = mpsc::channel(1);
    run_supervised(config, status, shutdown, requests, control).await;
}

pub(super) async fn fail_loads(waiting: &mut Vec<LoadReply>, error: &LoadError) {
    for reply in waiting.drain(..) {
        let _ = reply.send(Err(error.clone()));
    }
}

/// Answer one control message while the engine is unloaded; `true` when it is a load (the caller wakes up).
fn answer_unloaded_control(
    message: Option<Control>,
    waiting: &mut Vec<LoadReply>,
    control_closed: &mut bool,
) -> bool {
    match message {
        Some(Control::Reconfigure { reply, .. }) => {
            reconfigure_unavailable(reply, "the engine is not loaded")
        }
        Some(Control::Load { reply }) => {
            waiting.push(reply);
            return true;
        }
        Some(Control::Unload { reply, .. }) => {
            let _ = reply.send(leleka_serving_policy::idle::Outcome::NotLoaded);
        }
        None => *control_closed = true,
    }
    false
}

/// Wait while the engine is unloaded for something that needs it.
pub(super) async fn wait_unloaded(
    shutdown: &mut watch::Receiver<bool>,
    requests: &mut mpsc::Receiver<GenerationCommand>,
    control: &mut mpsc::Receiver<Control>,
    waiting: &mut Vec<LoadReply>,
) -> Wake {
    let mut requests_closed = false;
    let mut control_closed = false;
    loop {
        tokio::select! {
            biased;
            _ = shutdown.changed() => return Wake::Shutdown,
            message = control.recv(), if !control_closed => {
                if answer_unloaded_control(message, waiting, &mut control_closed) {
                    return Wake::Load;
                }
            }
            command = requests.recv(), if !requests_closed => match command {
                Some(command) => return Wake::Command(Box::new(command)),
                None => requests_closed = true,
            },
        }
    }
}

/// Run the `before_load` command with a two minute limit; a failure is logged and the load goes on.
async fn run_before_load(before: &BeforeLoad) {
    crate::elog!("before loading: {before:?}");
    let mut command = match before {
        BeforeLoad::Shell(line) => {
            let mut c = Command::new("sh");
            c.arg("-c").arg(line);
            c
        }
        BeforeLoad::Argv(argv) if !argv.is_empty() => {
            let mut c = Command::new(&argv[0]);
            c.args(&argv[1..]);
            c
        }
        BeforeLoad::Argv(_) => Command::new("true"),
    };
    command.stdin(Stdio::null()).kill_on_drop(true);
    match command.spawn() {
        Ok(mut child) => match timeout(Duration::from_secs(120), child.wait()).await {
            Ok(Ok(_)) => {}
            Ok(Err(error)) => {
                crate::elog!("the before_load command failed ({error}); loading anyway")
            }
            Err(_) => {
                crate::elog!("the before_load command timed out; loading anyway");
                let _ = child.kill().await;
            }
        },
        Err(error) => crate::elog!("the before_load command failed ({error}); loading anyway"),
    }
}

/// The free-VRAM gate: memory another process just gave back can take a moment.
async fn check_free_vram(config: &WorkerConfig) -> Result<(), LoadError> {
    let deadline = SystemClock.now() + Duration::from_secs(15);
    let mut free = crate::cuda_memory::free_mib(config.cuda_memory.as_ref()).await;
    while free.is_some_and(|f| f < config.min_free_vram_mib)
        && SystemClock.now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(500)).await;
        free = crate::cuda_memory::free_mib(config.cuda_memory.as_ref()).await;
    }
    if let Some(free) = free.filter(|f| *f < config.min_free_vram_mib) {
        return Err(LoadError::GpuBusy(format!(
            concat!(
                "the GPU is in use by another program: {} MiB of VRAM free, the model needs {} ",
                "(min_free_vram_mib) - it stays unloaded until that is free"
            ),
            free, config.min_free_vram_mib
        )));
    }
    Ok(())
}

/// The checks before an engine is started again (not the first start): the `before_load` command,
/// then the free-VRAM gate. A failing command is logged and the load goes on, as in the Original.
pub(super) async fn reload_gate(config: &WorkerConfig) -> Result<(), LoadError> {
    if let Some(before) = &config.before_load {
        run_before_load(before).await;
    }
    if config.min_free_vram_mib > 0 {
        check_free_vram(config).await?;
    }
    Ok(())
}

//! The loop of one generation: what wakes the worker (the engine's events, the deadlines, the client going away,
//! the shutdown) and what each wake-up does, ending with the terminal event for the HTTP layer.

use crate::{adapters::SystemClock, ports::Clock};
use super::{
    BackendWorkerConfig, Cancel, Conclusion, Duration, Engine, Event, GenerationCommand, Instant, RwLock,
    STOP_LITERALS, Served, WorkerStatus, api, conclude, deliver, fail_command, mpsc, text_tokens, trigger_cancel,
    watch,
};

type Item = Option<Result<api::GenerationEvent, api::StreamError>>;

/// What ended one wait of the generation loop.
enum Wake {
    Shutdown,
    /// A cancelled generation did not terminate within the drain time.
    DrainExpired,
    DeadlineExpired,
    ClientGone,
    StallCheck,
    Item(Item),
}

/// The request as the engine knows it, and when the engine started it.
pub(super) struct Started {
    pub(super) id: String,
    pub(super) counted_input: u64,
    pub(super) started: Instant,
}

/// What a generation shares with the worker that serves it.
#[derive(Clone, Copy)]
pub(super) struct Context<'a> {
    pub(super) engine: &'a Engine,
    pub(super) config: &'a BackendWorkerConfig,
    pub(super) status: &'a RwLock<WorkerStatus>,
}

/// Which of the timed wake-ups are armed right now.
struct Armed {
    drain: Option<Instant>,
    deadline: Option<Instant>,
    running: bool,
    stall: bool,
}

/// The state of one generation from the engine's start to its terminal event.
pub(super) struct Run<'a> {
    ctx: Context<'a>,
    shutdown: &'a mut watch::Receiver<bool>,
    command: &'a mut GenerationCommand,
    events: mpsc::Receiver<Result<api::GenerationEvent, api::StreamError>>,
    ticker: tokio::time::Interval,
    id: String,
    counted_input: u64,
    started: Instant,
    stops: leleka_serving_policy::stop::LiteralStops,
    buffered: Vec<Event>,
    usage: Option<api::Usage>,
    cancel: Option<Cancel>,
    first_delta: Option<Instant>,
    delivered: u64,
    last_progress: Instant,
    deadline: Option<Instant>,
    drain_deadline: Option<Instant>,
}

/// The contract stream blocks; a thread moves it onto an async channel. Dropping the receiver
/// ends the thread, and dropping the stream tells the engine nobody is listening.
pub(super) fn pump_events(
    stream: api::GenerationStream,
) -> mpsc::Receiver<Result<api::GenerationEvent, api::StreamError>> {
    let (pump, events) = mpsc::channel::<Result<api::GenerationEvent, api::StreamError>>(16);
    std::thread::spawn(move || pump_blocking(stream, pump));
    events
}

fn pump_blocking(
    mut stream: api::GenerationStream,
    pump: mpsc::Sender<Result<api::GenerationEvent, api::StreamError>>,
) {
    loop {
        match stream.recv() {
            Ok(Some(event)) => {
                let last = matches!(event, api::GenerationEvent::Terminal(_));
                if pump.blocking_send(Ok(event)).is_err() || last {
                    return;
                }
            }
            Ok(None) => return,
            Err(error) => {
                let _ = pump.blocking_send(Err(error));
                return;
            }
        }
    }
}

/// The one-second tick of the stall watchdog; a late tick is not made up.
fn stall_ticker() -> tokio::time::Interval {
    let mut ticker = tokio::time::interval(Duration::from_secs(1));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.reset();
    ticker
}

/// The drain time of a cancelled generation, or else the execution deadline, whichever is armed; never ready if none.
async fn timer_wake(drain: Option<Instant>, deadline: Option<Instant>) -> Wake {
    match (drain, deadline) {
        (Some(at), _) => {
            tokio::time::sleep_until(at).await;
            Wake::DrainExpired
        }
        (None, Some(at)) => {
            tokio::time::sleep_until(at).await;
            Wake::DeadlineExpired
        }
        (None, None) => std::future::pending().await,
    }
}

impl<'a> Run<'a> {
    pub(super) fn new(
        ctx: Context<'a>,
        shutdown: &'a mut watch::Receiver<bool>,
        command: &'a mut GenerationCommand,
        events: mpsc::Receiver<Result<api::GenerationEvent, api::StreamError>>,
        request: Started,
    ) -> Self {
        Self {
            ctx,
            shutdown,
            command,
            events,
            ticker: stall_ticker(),
            id: request.id,
            counted_input: request.counted_input,
            started: request.started,
            stops: leleka_serving_policy::stop::LiteralStops::new(&STOP_LITERALS),
            buffered: Vec::new(),
            usage: None,
            cancel: None,
            first_delta: None,
            delivered: 0,
            last_progress: SystemClock.now(),
            deadline: ctx
                .config
                .generation_timeout
                .map(|limit| request.started + limit),
            drain_deadline: None,
        }
    }

    fn armed(&self) -> Armed {
        let running = self.cancel.is_none();
        Armed {
            drain: self.drain_deadline,
            deadline: self.deadline.filter(|_| running),
            running,
            stall: self.ctx.config.stall_timeout.is_some() && running,
        }
    }

    /// Wait for the next thing that needs the worker; the checks run in this order when several are ready.
    async fn next_wake(&mut self) -> Wake {
        let armed = self.armed();
        tokio::select! {
            biased;
            _ = self.shutdown.changed() => Wake::Shutdown,
            wake = timer_wake(armed.drain, armed.deadline) => wake,
            _ = self.command.result.closed(), if armed.running => Wake::ClientGone,
            _ = self.ticker.tick(), if armed.stall => Wake::StallCheck,
            item = self.events.recv() => Wake::Item(item),
        }
    }

    /// The generation runs until its terminal event, or until the engine is lost or the service shuts down.
    pub(super) async fn run(&mut self) -> Served {
        loop {
            match self.next_wake().await {
                Wake::Shutdown => {
                    trigger_cancel(self.ctx.engine, &self.id).await;
                    return Served::Shutdown;
                }
                Wake::DrainExpired => {
                    let message = "engine did not terminate the generation after it was cancelled";
                    return self.lose(message).await;
                }
                Wake::DeadlineExpired => {
                    let message = "generation exceeded configured execution deadline";
                    self.begin_cancel(Cancel::Failure(message.to_owned())).await;
                }
                Wake::ClientGone => self.begin_cancel(Cancel::Client).await,
                Wake::StallCheck => self.cancel_stalled_generation().await,
                Wake::Item(item) => {
                    if let Some(served) = self.on_item(item).await {
                        return served;
                    }
                }
            }
        }
    }

    /// End the generation as a failure and report the engine as lost.
    async fn lose(&mut self, default_message: &str) -> Served {
        self.ctx.status.write().await.metrics.fail();
        let message = match self.cancel.take() {
            Some(Cancel::Failure(message)) => message,
            _ => default_message.to_owned(),
        };
        fail_command(self.command, message.clone()).await;
        Served::Lost(message)
    }

    async fn begin_cancel(&mut self, cause: Cancel) {
        self.cancel = Some(cause);
        self.drain_deadline = Some(SystemClock.now() + self.ctx.config.cancel_drain_timeout);
        trigger_cancel(self.ctx.engine, &self.id).await;
    }

    async fn cancel_stalled_generation(&mut self) {
        if let Some(limit) = self.ctx.config.stall_timeout
            && self.last_progress.elapsed() >= limit
        {
            let message = format!(
                "engine made no progress for {} s during a request (stall watchdog)",
                self.last_progress.elapsed().as_secs()
            );
            self.begin_cancel(Cancel::Failure(message)).await;
        }
    }

    async fn on_item(&mut self, item: Item) -> Option<Served> {
        self.last_progress = SystemClock.now();
        match item {
            Some(Ok(event)) => self.on_event(event).await,
            Some(Err(api::StreamError::MissingTerminal)) | None => {
                let message = "engine stream ended without a terminal event";
                Some(self.lose(message).await)
            }
        }
    }

    /// One event of the engine; `Some` ends the generation.
    async fn on_event(&mut self, event: api::GenerationEvent) -> Option<Served> {
        match event {
            api::GenerationEvent::TextDelta { text } => self.on_text(&text).await,
            api::GenerationEvent::Usage(report) => self.usage = Some(report),
            api::GenerationEvent::ToolCallDelta { .. } => {
                if self.cancel.is_none() {
                    let message = concat!(
                        "the engine sent a tool-call delta although it advertises ",
                        "native tool calls as unsupported"
                    );
                    self.begin_cancel(Cancel::Failure(message.to_owned())).await;
                }
            }
            api::GenerationEvent::Terminal(terminal) => return Some(self.conclude(terminal).await),
        }
        None
    }

    /// A text delta: held back while it may start a stop literal, otherwise re-tokenized and delivered.
    async fn on_text(&mut self, text: &str) {
        if self.cancel.is_some() {
            return;
        }
        if self.first_delta.is_none() {
            self.command.request.obs.first_token();
        }
        self.first_delta.get_or_insert_with(Instant::now);
        let piece = self.stops.push(text);
        if !piece.emit.is_empty()
            && let Err(message) = self.deliver_text(&piece.emit).await
        {
            self.begin_cancel(Cancel::Failure(message)).await;
            return;
        }
        if piece.stopped {
            self.begin_cancel(Cancel::Marker).await;
        }
    }

    async fn deliver_text(&mut self, emit: &str) -> Result<(), String> {
        let ids = crate::stage_trace::time("delta_retokenize", || {
            text_tokens(&self.ctx.config.tokenizer, emit)
        })?;
        for id in ids {
            self.delivered += 1;
            deliver(self.command, &mut self.buffered, Event::Token(id)).await;
        }
        Ok(())
    }

    async fn conclude(&mut self, terminal: api::GenerationTerminal) -> Served {
        conclude(
            self.command,
            self.ctx.status,
            std::mem::take(&mut self.buffered),
            terminal,
            Conclusion {
                cancel: self.cancel.take(),
                stops: &mut self.stops,
                usage: self.usage.take(),
                delivered: self.delivered,
                started: self.started,
                first_delta: self.first_delta,
                counted_input: self.counted_input,
                tokenizer: &self.ctx.config.tokenizer,
            },
        )
        .await
    }
}

//! Moved out of the parent module by STRA-338: fn play.

#[allow(unused_imports)]
use super::*;

/// What the play loop does after a step.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    Next,
    Stop,
}

/// Why a generation is cut short before its next step.
#[derive(Clone, Copy)]
enum Interrupt {
    /// The engine was killed: the sink drops without a terminal event.
    Killed,
    /// The caller cancelled or dropped the stream: the generation ends with `Terminal(Cancelled)`.
    Cancelled,
}

impl Step {
    /// The event a delta step publishes; any other step comes back unchanged.
    fn into_event(self) -> Result<GenerationEvent, Step> {
        match self {
            Step::Text(text) => Ok(GenerationEvent::TextDelta { text }),
            Step::Usage(usage) => Ok(GenerationEvent::Usage(usage)),
            Step::ToolCall {
                index,
                id,
                name,
                arguments_delta,
            } => Ok(GenerationEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            }),
            other => Err(other),
        }
    }
}

/// The running generation: the engine state it releases, its cancel flag and its sink.
struct Player<'a> {
    shared: &'a Shared,
    cancel: &'a AtomicBool,
    sink: GenerationSink,
}

/// Plays one script. The active slot is released before the terminal event is published, so a
/// caller that reacts to the terminal can start the next generation at once.
pub(super) fn play(shared: &Shared, cancel: &AtomicBool, sink: GenerationSink, script: Script) {
    let player = Player {
        shared,
        cancel,
        sink,
    };
    for step in script.steps {
        if let Some(interrupt) = player.interrupt() {
            player.apply(interrupt);
            return;
        }
        if player.perform(step) == Flow::Stop {
            return;
        }
    }
    // A script that ends without a terminal step is an engine that died.
    player.release();
}

impl Player<'_> {
    fn release(&self) {
        *self.shared.active.lock().unwrap() = None;
    }

    fn killed(&self) -> bool {
        self.shared.kill.load(Ordering::Acquire)
    }

    /// Whether a sleeping step must wake up: cancelled, killed or the stream is gone.
    fn awake(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || self.killed() || self.sink.is_closed()
    }

    fn interrupt(&self) -> Option<Interrupt> {
        if self.killed() {
            Some(Interrupt::Killed)
        } else if self.cancel.load(Ordering::Acquire) || self.sink.is_closed() {
            Some(Interrupt::Cancelled)
        } else {
            None
        }
    }

    fn apply(&self, interrupt: Interrupt) {
        self.release();
        if let Interrupt::Cancelled = interrupt {
            let _ = self.sink.cancel();
        }
    }

    fn perform(&self, step: Step) -> Flow {
        match step.into_event() {
            Ok(event) => self.emit(event),
            Err(control) => self.perform_control(control),
        }
    }

    /// Runs a step that publishes no delta: a sleep, a wait or the end of the generation.
    fn perform_control(&self, step: Step) -> Flow {
        match step {
            Step::Pause(duration) => self.pause(duration),
            Step::Unresponsive(duration) => {
                thread::sleep(duration);
                Flow::Next
            }
            Step::AwaitCancel => self.await_cancel(),
            Step::Finish { reason, usage } => {
                self.end_with(GenerationTerminal::Completed { reason, usage })
            }
            Step::Fail {
                code,
                message,
                retryable,
            } => self.end_with(GenerationTerminal::Failed {
                code,
                message,
                retryable,
            }),
            Step::CancelledUnasked => self.end_cancelled(),
            Step::DropWithoutTerminal => self.end_silently(),
            Step::Text(_) | Step::Usage(_) | Step::ToolCall { .. } => {
                unreachable!("delta steps are published by `emit`")
            }
        }
    }

    /// Publishes one non-terminal event; a closed stream ends the generation.
    fn emit(&self, event: GenerationEvent) -> Flow {
        if self.sink.emit(event).is_err() {
            self.release();
            return Flow::Stop;
        }
        Flow::Next
    }

    fn pause(&self, duration: Duration) -> Flow {
        let until = Instant::now() + duration;
        while Instant::now() < until && !self.awake() {
            thread::sleep(Duration::from_millis(2));
        }
        Flow::Next
    }

    fn await_cancel(&self) -> Flow {
        while !self.awake() {
            thread::sleep(Duration::from_millis(2));
        }
        if self.killed() {
            return self.end_silently();
        }
        self.end_cancelled()
    }

    fn end_with(&self, terminal: GenerationTerminal) -> Flow {
        self.release();
        let _ = self.sink.emit(GenerationEvent::Terminal(terminal));
        Flow::Stop
    }

    fn end_cancelled(&self) -> Flow {
        self.release();
        let _ = self.sink.cancel();
        Flow::Stop
    }

    fn end_silently(&self) -> Flow {
        self.release();
        Flow::Stop
    }
}

//! Playing one script on the scripted engine's thread: each step streams an event, waits, or ends the generation, the
//! slot is released before the terminal event is published, and a kill, a cancel or a dropped stream stops the script.

use super::{
    AtomicBool, Duration, GenerationEvent, GenerationSink, GenerationTerminal, Instant, Ordering, Script, Shared, Step,
    thread,
};

/// What the player does after one step.
enum Flow {
    /// Play the next step.
    Continue,
    /// Release the slot and stop; the sink drops without a terminal event.
    End,
    /// Release the slot, publish `Terminal(Cancelled)` and stop.
    EndCancelled,
    /// Release the slot, publish this terminal event and stop.
    EndWith(GenerationTerminal),
}

/// The state one script is played with.
struct Player<'a> {
    shared: &'a Shared,
    cancel: &'a AtomicBool,
    sink: GenerationSink,
}

impl Player<'_> {
    fn release(&self) {
        *self.shared.active.lock().unwrap() = None;
    }

    fn killed(&self) -> bool {
        self.shared.kill.load(Ordering::Acquire)
    }

    /// Whether the generation was cancelled, the engine killed or the stream dropped.
    fn halted(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || self.killed() || self.sink.is_closed()
    }

    /// The flow that ends the script when the engine was killed, the generation cancelled or the stream dropped.
    fn interrupted(&self) -> Option<Flow> {
        if self.killed() {
            return Some(Flow::End);
        }
        (self.cancel.load(Ordering::Acquire) || self.sink.is_closed()).then_some(Flow::EndCancelled)
    }

    fn emitted(&self, event: GenerationEvent) -> Flow {
        match self.sink.emit(event) {
            Ok(()) => Flow::Continue,
            Err(_) => Flow::End,
        }
    }

    /// Sleeps for `duration`, ending early when the generation is halted.
    fn pause(&self, duration: Duration) -> Flow {
        let until = Instant::now() + duration;
        while Instant::now() < until && !self.halted() {
            thread::sleep(Duration::from_millis(2));
        }
        Flow::Continue
    }

    /// Blocks until the generation is halted: a kill ends silently, a cancel publishes `Terminal(Cancelled)`.
    fn await_cancel(&self) -> Flow {
        while !self.halted() {
            thread::sleep(Duration::from_millis(2));
        }
        if self.killed() {
            Flow::End
        } else {
            Flow::EndCancelled
        }
    }

    fn step(&self, step: Step) -> Flow {
        match step {
            Step::Pause(duration) => self.pause(duration),
            Step::Unresponsive(duration) => {
                thread::sleep(duration);
                Flow::Continue
            }
            Step::AwaitCancel => self.await_cancel(),
            other => match streamed(other) {
                Ok(event) => self.emitted(event),
                Err(ending) => ended(ending),
            },
        }
    }

    /// Releases the slot, then publishes what the ending flow asks for.
    fn end(&self, flow: Flow) {
        self.release();
        match flow {
            Flow::Continue | Flow::End => {}
            Flow::EndCancelled => {
                let _ = self.sink.cancel();
            }
            Flow::EndWith(terminal) => {
                let _ = self.sink.emit(GenerationEvent::Terminal(terminal));
            }
        }
    }
}

/// The event a step streams, or the step itself when it streams none.
fn streamed(step: Step) -> Result<GenerationEvent, Step> {
    match step {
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

/// How a step that neither streams nor waits ends the script.
fn ended(step: Step) -> Flow {
    match step {
        Step::Finish { reason, usage } => {
            Flow::EndWith(GenerationTerminal::Completed { reason, usage })
        }
        Step::Fail {
            code,
            message,
            retryable,
        } => Flow::EndWith(GenerationTerminal::Failed {
            code,
            message,
            retryable,
        }),
        Step::CancelledUnasked => Flow::EndCancelled,
        Step::DropWithoutTerminal => Flow::End,
        // Handled by `Player::step` and `streamed` before this is reached.
        Step::Text(_)
        | Step::Usage(_)
        | Step::ToolCall { .. }
        | Step::Pause(_)
        | Step::Unresponsive(_)
        | Step::AwaitCancel => Flow::Continue,
    }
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
        let flow = player.interrupted().unwrap_or_else(|| player.step(step));
        if !matches!(flow, Flow::Continue) {
            player.end(flow);
            return;
        }
    }
    // A script that ends without a terminal step is an engine that died.
    player.release();
}

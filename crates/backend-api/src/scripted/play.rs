//! Moved out of the parent module by STRA-338: fn play.

#[allow(unused_imports)]
use super::*;

/// Plays one script. The active slot is released before the terminal event is published, so a
/// caller that reacts to the terminal can start the next generation at once.
pub(super) fn play(shared: &Shared, cancel: &AtomicBool, sink: GenerationSink, script: Script) {
    let release = || {
        *shared.active.lock().unwrap() = None;
    };
    let killed = || shared.kill.load(Ordering::Acquire);
    for step in script.steps {
        if killed() {
            release();
            return; // the sink drops without a terminal event
        }
        if cancel.load(Ordering::Acquire) || sink.is_closed() {
            release();
            let _ = sink.cancel();
            return;
        }
        let sent = match step {
            Step::Text(text) => sink.emit(GenerationEvent::TextDelta { text }),
            Step::Usage(usage) => sink.emit(GenerationEvent::Usage(usage)),
            Step::ToolCall {
                index,
                id,
                name,
                arguments_delta,
            } => sink.emit(GenerationEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            }),
            Step::Pause(duration) => {
                let until = Instant::now() + duration;
                while Instant::now() < until
                    && !cancel.load(Ordering::Acquire)
                    && !killed()
                    && !sink.is_closed()
                {
                    thread::sleep(Duration::from_millis(2));
                }
                Ok(())
            }
            Step::Unresponsive(duration) => {
                thread::sleep(duration);
                Ok(())
            }
            Step::AwaitCancel => {
                while !cancel.load(Ordering::Acquire) && !killed() && !sink.is_closed() {
                    thread::sleep(Duration::from_millis(2));
                }
                if killed() {
                    release();
                    return;
                }
                release();
                let _ = sink.cancel();
                return;
            }
            Step::Finish { reason, usage } => {
                release();
                let _ = sink.emit(GenerationEvent::Terminal(GenerationTerminal::Completed {
                    reason,
                    usage,
                }));
                return;
            }
            Step::Fail {
                code,
                message,
                retryable,
            } => {
                release();
                let _ = sink.emit(GenerationEvent::Terminal(GenerationTerminal::Failed {
                    code,
                    message,
                    retryable,
                }));
                return;
            }
            Step::CancelledUnasked => {
                release();
                let _ = sink.cancel();
                return;
            }
            Step::DropWithoutTerminal => {
                release();
                return;
            }
        };
        if sent.is_err() {
            release();
            return;
        }
    }
    // A script that ends without a terminal step is an engine that died.
    release();
}

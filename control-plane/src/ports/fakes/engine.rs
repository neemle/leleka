use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Duration,
};

use crate::{
    ports::{BoxFuture, EngineClient},
    queue::Error,
    wire::{Done, Event, Finish, Generate},
    worker::{GenerationCommand, GenerationResult},
};

/// What the fake engine does with the next submitted command.
pub enum Script {
    /// Answer with these events (the last one should be `Event::Done`).
    Events(Vec<Event>),
    /// Answer with a generation error (the 502 `generation_failed` path).
    Fail(String),
    /// Do not take the command: the queue refused it.
    Refuse(Error),
}

impl Script {
    /// The tokens, then a `Done` that stopped normally.
    pub fn tokens(tokens: &[u32]) -> Self {
        let mut events: Vec<Event> = tokens.iter().copied().map(Event::Token).collect();
        events.push(Event::Done(Done {
            generated: tokens.len() as u64,
            prompt_tokens: 0,
            prompt_ms: 0.0,
            decode_ms: 0.0,
            finish: Finish::Stop,
            drafts_accepted: None,
            drafts_offered: None,
            reused: None,
            expert_hits: None,
            expert_lookups: None,
        }));
        Self::Events(events)
    }
}

/// An engine that answers from a script and remembers what it was asked. Commands beyond the script get a bare
/// `Stop`.
pub struct ScriptedEngine {
    scripts: Mutex<VecDeque<Script>>,
    seen: Mutex<Vec<Generate>>,
    budgets: Mutex<Vec<Option<Duration>>>,
    capacity: usize,
}

impl ScriptedEngine {
    pub fn new(scripts: Vec<Script>) -> Arc<Self> {
        Arc::new(Self {
            scripts: Mutex::new(scripts.into()),
            seen: Mutex::new(Vec::new()),
            budgets: Mutex::new(Vec::new()),
            capacity: 16,
        })
    }

    /// The requests the engine took, oldest first.
    pub fn requests(&self) -> Vec<Generate> {
        self.seen.lock().unwrap().clone()
    }

    /// The queue budget of every submit, including refused ones.
    pub fn budgets(&self) -> Vec<Option<Duration>> {
        self.budgets.lock().unwrap().clone()
    }

    fn next(&self) -> Script {
        let script = self.scripts.lock().unwrap().pop_front();
        script.unwrap_or_else(|| Script::tokens(&[]))
    }
}

impl EngineClient for ScriptedEngine {
    fn submit(
        &self,
        mut command: GenerationCommand,
        budget: Option<Duration>,
    ) -> BoxFuture<'_, Result<(), Error>> {
        self.budgets.lock().unwrap().push(budget);
        let script = self.next();
        Box::pin(async move {
            if let Script::Refuse(error) = script {
                return Err(error);
            }
            self.seen.lock().unwrap().push(command.request.clone());
            let result = command.result.take();
            let _activity = command.activity.take();
            answer(result, script);
            Ok(())
        })
    }

    fn queue_capacity(&self) -> usize {
        self.capacity
    }

    fn queue_used(&self) -> usize {
        0
    }
}

fn answer(result: GenerationResult, script: Script) {
    match (result, script) {
        (GenerationResult::Buffered(sender), Script::Events(events)) => {
            let _ = sender.send(Ok(events));
        }
        (GenerationResult::Buffered(sender), Script::Fail(message)) => {
            let _ = sender.send(Err(message));
        }
        // The reader starts after `submit` returned: feed the stream from a task, not from the submit.
        (GenerationResult::Streaming(sender), Script::Events(events)) => {
            tokio::spawn(async move {
                for event in events {
                    let _ = sender.send(Ok(event)).await;
                }
            });
        }
        (GenerationResult::Streaming(sender), Script::Fail(message)) => {
            tokio::spawn(async move {
                let _ = sender.send(Err(message)).await;
            });
        }
        _ => {}
    }
}

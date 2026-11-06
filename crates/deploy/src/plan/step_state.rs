//! The state of one plan step and the constructor of a step.

#[allow(unused_imports)]
use super::*;

impl StepState {
    pub fn tag(&self) -> &'static str {
        match self {
            StepState::Done(_) => "done",
            StepState::Todo(_) => "todo",
            StepState::Skip(_) => "skip",
            StepState::Blocked(_) => "BLOCKED",
        }
    }
    pub fn why(&self) -> &str {
        match self {
            StepState::Done(s)
            | StepState::Todo(s)
            | StepState::Skip(s)
            | StepState::Blocked(s) => s,
        }
    }
}

pub(super) fn step(id: &'static str, title: &str, state: StepState, commands: Vec<String>) -> Step {
    Step {
        id,
        title: title.to_owned(),
        state,
        commands,
    }
}

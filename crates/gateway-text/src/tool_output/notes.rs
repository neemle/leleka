//! `Notes`, the counts of what a parse accepted beyond the strict template form (supplied closers, repaired arguments,
//! recovered forms), and `CodeState`, which tracks code fences and inline code so that a call a text only quotes is
//! not taken for a call.

use super::{CodeState, Notes};

impl Notes {
    pub fn is_empty(&self) -> bool {
        *self == Notes::default()
    }

    pub(super) fn absorb(&mut self, other: &Notes) {
        self.closers_supplied += other.closers_supplied;
        self.repaired_arguments += other.repaired_arguments;
        self.recovered_forms += other.recovered_forms;
    }
}

impl std::fmt::Display for Notes {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "closers supplied: {}, arguments repaired: {}, drifted forms recovered: {}",
            self.closers_supplied, self.repaired_arguments, self.recovered_forms
        )
    }
}

impl CodeState {
    pub(super) fn feed(&mut self, text: &str) {
        let mut parts = text.split('\n');
        if let Some(first) = parts.next() {
            self.line.push_str(first);
        }
        for part in parts {
            let line = std::mem::take(&mut self.line);
            self.close_line(&line);
            self.line.push_str(part);
        }
    }

    pub(super) fn close_line(&mut self, line: &str) {
        let start = line.trim_start();
        if let Some(mark) = self.fence {
            if start.starts_with(&mark.to_string().repeat(3)) {
                self.fence = None;
            }
        } else if (start.starts_with("```") || start.starts_with("~~~"))
            && !start[3..].contains(&start[..3])
        {
            self.fence = start.chars().next();
        } else if start.is_empty() {
            self.ticks = 0;
        } else {
            self.ticks += line.matches('`').count();
        }
    }

    /// Whether the next character starts a line outside a code fence and outside inline code.
    pub(super) fn at_opener(&self) -> bool {
        self.fence.is_none() && self.line.trim().is_empty() && self.ticks.is_multiple_of(2)
    }
}

/// Whether the next character, after `before`, starts a line outside a code fence and outside inline code.
pub(super) fn stands_outside_code(before: &str) -> bool {
    let mut state = CodeState::default();
    state.feed(before);
    state.at_opener()
}

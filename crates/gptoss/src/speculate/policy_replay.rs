//! Replaying a drafting policy over a recorded output, without a model.

use super::{Drafter, Policy};

/// What [`replay`] counted.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Replay {
    pub tokens: usize,
    /// Decoder passes after the prompt (plain decoding makes `tokens - 1`).
    pub passes: usize,
    pub batches: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Summed pass costs in single steps.
    pub cost: f64,
}

impl Replay {
    /// Plain decoding's cost divided by this one's.
    pub fn speedup(&self) -> f64 {
        self.tokens.saturating_sub(1) as f64 / self.cost.max(f64::MIN_POSITIVE)
    }
}

impl Replay {
    /// A count of nothing yet for an output of `tokens` tokens.
    fn of(tokens: usize) -> Self {
        Self {
            tokens,
            ..Self::default()
        }
    }
}

/// Run `policy` over a known output the way the worker's loop does (it emits `output` after `prompt`, verifies each
/// draft against it, and charges `cost[n - 1]` single steps for a pass over n tokens) without a model, to compare
/// policies on recorded greedy outputs. `cost` needs `policy.max_draft + 1` entries.
pub fn replay(policy: Policy, prompt: &[u32], output: &[u32], cost: &[f64]) -> Replay {
    let mut drafter = Drafter::with_policy(policy);
    let mut history = prompt.to_vec();
    let mut r = Replay::of(output.len());
    let mut round = DraftRound::default();
    for (i, &token) in output.iter().enumerate() {
        if i + 1 == output.len() {
            break; // the last token (a stop token or the budget) is never fed
        }
        history.push(token);
        if round.confirm(token, &mut drafter, &mut r) {
            continue;
        }
        round.abandon(&mut drafter);
        let mut drafts = drafter.draft(&history);
        drafts.truncate(output.len() - i - 2);
        let n = drafts.len() + 1;
        r.cost += cost[n - 1];
        r.passes += 1;
        drafter.observe(n, cost[n - 1]);
        if drafts.is_empty() {
            continue;
        }
        r.batches += 1;
        r.drafted += drafts.len();
        round.start(drafts);
    }
    r
}

/// The draft [`replay`] is verifying: the tokens still expected and what the round counted so far.
#[derive(Default)]
struct DraftRound {
    pending: std::collections::VecDeque<u32>,
    drafted: usize,
    accepted: usize,
}

impl DraftRound {
    fn start(&mut self, drafts: Vec<u32>) {
        (self.drafted, self.accepted) = (drafts.len(), 0);
        self.pending = drafts.into();
    }

    /// Whether `token` is the next expected draft token (counted as accepted; the round is recorded when done).
    fn confirm(&mut self, token: u32, drafter: &mut Drafter, r: &mut Replay) -> bool {
        if self.pending.front() != Some(&token) {
            return false;
        }
        self.pending.pop_front();
        self.accepted += 1;
        r.accepted += 1;
        if self.pending.is_empty() {
            drafter.record(self.drafted, self.accepted);
        }
        true
    }

    /// A token that departs from the draft ends the round early.
    fn abandon(&mut self, drafter: &mut Drafter) {
        if !self.pending.is_empty() {
            self.pending.clear();
            drafter.record(self.drafted, self.accepted);
        }
    }
}

//! Prompt-lookup drafting for exact speculative decoding.
//!
//! The draft is a guess of the next few tokens taken from earlier text: the tokens that followed the latest earlier
//! occurrence of the last few tokens. It needs no extra model. The decoder verifies a draft by feeding it as one batch
//! and sampling from the real logits after every position, so the output is exactly what plain decoding gives; a
//! wrong guess only costs the extra compute of the batch.
//!
//! On the CPU that cost is high: a pass over n tokens takes about 0.74 + 0.42 n single steps (`examples/batch_cost.rs`
//! on the reference laptop), so even a perfect 8-token draft gains at most about 2x and a draft that is right 60% of
//! the time gains almost nothing. The drafter therefore estimates how often a drafted position is accepted, separately
//! by how long the matched context is, and drafts only the length whose expected tokens per pass beat its cost; the
//! costs start from the measured ratios and follow the observed pass times.

/// Longest draft ever proposed.
pub const MAX_DRAFT: usize = 8;

/// Time of a pass over n tokens divided by one single-token step, n = 1..=9: the line 0.737 + 0.421 n fitted for n >= 2
/// to the medians measured without the multi-activation kernels (1.56, 2.16, 2.84, 3.37, 4.01, 4.76, 5.22, 5.98)
/// times the paired ratios of their pass times with and without them (0.976, 0.924, 0.903, 0.833, 0.805, 0.771, 0.785,
/// 0.759); reference laptop, 14 threads, position 900, `examples/batch_cost.rs`, 2026-10-16. Used until the pass times
/// have been observed.
pub const MEASURED_COST: [f64; MAX_DRAFT + 1] =
    [1.0, 1.58, 2.00, 2.42, 2.84, 3.27, 3.69, 4.11, 4.53];
/// Upper bounds of the matched-context lengths that share one acceptance estimate.
const BUCKETS: [usize; 3] = [4, 8, 16];
/// Observed passes of one size before their time replaces the measured ratio.
const MIN_OBSERVED: u32 = 3;

/// The tunable part of drafting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    /// Tokens of context that must match before a draft is proposed.
    pub min_match: usize,
    /// Longest draft (at most [`MAX_DRAFT`]).
    pub max_draft: usize,
    /// Starting (accepted, rejected) counts of every acceptance estimate.
    pub prior: (f64, f64),
    /// Weight that older outcomes keep at every update of an acceptance estimate.
    pub forget: f64,
    /// Expected tokens per pass divided by its cost must reach this to draft.
    pub min_gain: f64,
    /// Without a worthwhile draft, a one-token probe is made after this many emitted tokens so that estimates recover.
    pub probe_after: usize,
}

/// The defaults were chosen by replaying a grid of policies over four recorded greedy agent-style outputs
/// (`ab_speculation` with `LELEKA_AB_REPLAY`); neighbouring settings differ by about 1%.
impl Default for Policy {
    fn default() -> Self {
        Self {
            min_match: 3,
            max_draft: MAX_DRAFT,
            prior: (4.0, 1.0),
            forget: 0.9,
            min_gain: 1.03,
            probe_after: 16,
        }
    }
}

pub struct Drafter {
    policy: Policy,
    /// Per bucket of matched-context length: accepted drafted positions and rejections, both decaying.
    acceptance: [(f64, f64); BUCKETS.len() + 1],
    /// Per pass size n (index n - 1): mean observed seconds (moving average) and how many were observed.
    pass_time: Vec<(f64, u32)>,
    /// Bucket of the draft awaiting [`Drafter::record`].
    last_bucket: usize,
    since_draft: usize,
}

impl Default for Drafter {
    fn default() -> Self {
        Self::with_policy(Policy::default())
    }
}

impl Drafter {
    pub fn new(min_match: usize, max_draft: usize) -> Self {
        Self::with_policy(Policy {
            min_match,
            max_draft,
            ..Policy::default()
        })
    }

    pub fn with_policy(mut policy: Policy) -> Self {
        policy.min_match = policy.min_match.max(1);
        policy.max_draft = policy.max_draft.clamp(1, MAX_DRAFT);
        Self {
            policy,
            acceptance: [policy.prior; BUCKETS.len() + 1],
            pass_time: vec![(0.0, 0); policy.max_draft + 1],
            last_bucket: 0,
            since_draft: 0,
        }
    }

    /// Propose tokens to follow `history`, or nothing when no draft is expected to pay. Call once per emitted token.
    pub fn draft(&mut self, history: &[u32]) -> Vec<u32> {
        self.since_draft += 1;
        let Some((end, matched)) = self.best_match(history) else {
            return Vec::new();
        };
        let available = (history.len() - end).min(self.policy.max_draft);
        let bucket = BUCKETS
            .iter()
            .position(|b| matched < *b)
            .unwrap_or(BUCKETS.len());
        let (accepted, rejected) = self.acceptance[bucket];
        let p = accepted / (accepted + rejected);
        let (mut best, mut best_gain, mut tokens, mut power) = (0, 0.0, 1.0, 1.0);
        for k in 1..=available {
            power *= p;
            tokens += power; // expected tokens of a pass drafting k: 1 + p + ... + p^k
            let gain = tokens / self.relative_cost(k + 1);
            if gain > best_gain {
                (best, best_gain) = (k, gain);
            }
        }
        let take = if best_gain >= self.policy.min_gain {
            best
        } else if self.since_draft >= self.policy.probe_after {
            1
        } else {
            return Vec::new();
        };
        self.last_bucket = bucket;
        self.since_draft = 0;
        history[end..end + take].to_vec()
    }

    /// The latest earlier occurrence of the last `min_match` tokens, preferring among the 16 most recent the one
    /// whose preceding text also matches longest: (index after it, matched length).
    fn best_match(&self, history: &[u32]) -> Option<(usize, usize)> {
        let n = self.policy.min_match;
        if history.len() <= n {
            return None;
        }
        let key = &history[history.len() - n..];
        let (mut best, mut seen) = (None, 0usize);
        for end in (n..history.len()).rev() {
            if &history[end - n..end] != key {
                continue;
            }
            let mut len = n;
            while len < 64
                && end > len
                && history[end - len - 1] == history[history.len() - len - 1]
            {
                len += 1;
            }
            if best.is_none_or(|(_, l)| len > l) {
                best = Some((end, len));
            }
            seen += 1;
            if seen == 16 {
                break;
            }
        }
        best
    }

    /// Cost of a pass over `n` tokens in single steps.
    fn relative_cost(&self, n: usize) -> f64 {
        let (single, singles) = self.pass_time[0];
        match self.pass_time.get(n - 1) {
            Some(&(time, count))
                if count >= MIN_OBSERVED && singles >= MIN_OBSERVED && single > 0.0 =>
            {
                time / single
            }
            _ => MEASURED_COST[n - 1],
        }
    }

    /// Report how many of the `drafted` tokens the model confirmed.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let (a, r) = &mut self.acceptance[self.last_bucket];
        *a = *a * self.policy.forget + accepted as f64;
        *r = *r * self.policy.forget + f64::from(u8::from(accepted < drafted));
    }

    /// Report the time of one decoder pass over `tokens` tokens (1 for a plain step).
    pub fn observe(&mut self, tokens: usize, seconds: f64) {
        let Some((time, count)) = self.pass_time.get_mut(tokens.wrapping_sub(1)) else {
            return;
        };
        *time = if *count == 0 {
            seconds
        } else {
            0.8 * *time + 0.2 * seconds
        };
        *count = count.saturating_add(1);
    }
}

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

/// Run `policy` over a known output the way the worker's loop does (it emits `output` after `prompt`, verifies each
/// draft against it, and charges `cost[n - 1]` single steps for a pass over n tokens) without a model, to compare
/// policies on recorded greedy outputs. `cost` needs `policy.max_draft + 1` entries.
pub fn replay(policy: Policy, prompt: &[u32], output: &[u32], cost: &[f64]) -> Replay {
    let mut drafter = Drafter::with_policy(policy);
    let mut history = prompt.to_vec();
    let mut r = Replay {
        tokens: output.len(),
        ..Replay::default()
    };
    let mut pending = std::collections::VecDeque::new();
    let (mut round_drafted, mut round_accepted) = (0, 0);
    for (i, &token) in output.iter().enumerate() {
        if i + 1 == output.len() {
            break; // the last token (a stop token or the budget) is never fed
        }
        history.push(token);
        if pending.front() == Some(&token) {
            pending.pop_front();
            round_accepted += 1;
            r.accepted += 1;
            if pending.is_empty() {
                drafter.record(round_drafted, round_accepted);
            }
            continue;
        }
        if !pending.is_empty() {
            pending.clear();
            drafter.record(round_drafted, round_accepted);
        }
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
        (round_drafted, round_accepted) = (drafts.len(), 0);
        pending = drafts.into();
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drafter that has seen every drafted position accepted many times.
    fn confident(min_match: usize, max_draft: usize) -> Drafter {
        let mut d = Drafter::new(min_match, max_draft);
        for bucket in 0..d.acceptance.len() {
            d.acceptance[bucket] = (200.0, 1.0);
        }
        d
    }

    #[test]
    fn a_repeated_phrase_is_continued() {
        let mut d = confident(2, 4);
        // 1 2 3 4 5 6 ... 1 2 -> expects 3 4 5 6
        let history = [1, 2, 3, 4, 5, 6, 9, 9, 1, 2];
        assert_eq!(d.draft(&history), vec![3, 4, 5, 6]);
    }

    #[test]
    fn no_match_no_draft_and_short_history_is_safe() {
        let mut d = confident(3, 4);
        assert!(d.draft(&[1, 2, 3, 4, 5]).is_empty());
        assert!(d.draft(&[1]).is_empty());
        assert!(d.draft(&[]).is_empty());
    }

    #[test]
    fn the_continuation_never_runs_past_the_history() {
        let mut d = confident(2, 8);
        // the latest earlier match is right before the end: only two tokens can follow it
        let history = [7, 8, 7, 8];
        assert_eq!(d.draft(&history), vec![7, 8]);
    }

    #[test]
    fn the_longer_matching_context_wins_over_the_latest() {
        let mut d = confident(2, 2);
        // "a b c x y" appears first, "q b c z w" later: after "a b c" the first continuation is right
        let history = [1, 2, 3, 10, 11, 5, 2, 3, 20, 21, 1, 2, 3];
        assert_eq!(d.draft(&history), vec![10, 11]);
    }

    #[test]
    fn the_draft_length_follows_the_acceptance_and_the_cost() {
        let history: Vec<u32> = (0..20).chain(0..3).collect();
        // near-certain acceptance: the longest draft
        let mut d = confident(3, 8);
        assert_eq!(d.draft(&history).len(), 8);
        // at 0.9 a longer pass costs more than it adds after about 4 tokens
        let mut d = Drafter::new(3, 8);
        d.acceptance = [(90.0, 10.0); BUCKETS.len() + 1];
        let n = d.draft(&history).len();
        assert!((3..=5).contains(&n), "{n}");
        // acceptance around 0.6 pays for no draft at the measured costs
        let mut d = Drafter::new(3, 8);
        d.acceptance = [(6.0, 4.0); BUCKETS.len() + 1];
        assert!(d.draft(&history).is_empty());
        // ... until a one-token probe is due
        for _ in 0..Policy::default().probe_after - 2 {
            assert!(d.draft(&history).is_empty());
        }
        assert_eq!(d.draft(&history), vec![3]);
    }

    #[test]
    fn rejections_lower_the_estimate_of_their_own_bucket_only() {
        let history: Vec<u32> = (0..20).chain(0..3).collect(); // matched length 3: the first bucket
        let mut d = confident(3, 8);
        assert!(!d.draft(&history).is_empty());
        for _ in 0..60 {
            d.record(4, 0);
        }
        let (a, r) = d.acceptance[0];
        assert!(a / (a + r) < 0.05);
        assert_eq!(d.acceptance[1], (200.0, 1.0));
        assert!(d.draft(&history).is_empty());
    }

    #[test]
    fn observed_pass_times_replace_the_measured_costs() {
        let mut d = Drafter::new(3, 8);
        assert_eq!(d.relative_cost(4), MEASURED_COST[3]);
        for _ in 0..MIN_OBSERVED {
            d.observe(1, 0.1);
            d.observe(4, 0.2);
        }
        assert!((d.relative_cost(4) - 2.0).abs() < 1e-9);
        assert_eq!(d.relative_cost(5), MEASURED_COST[4]);
        d.observe(0, 1.0); // ignored
        d.observe(99, 1.0); // ignored
    }

    #[test]
    fn replay_gains_on_copied_text_and_does_not_lose_on_new_text() {
        let prompt: Vec<u32> = (100..400).collect();
        let copied: Vec<u32> = (100..300).collect();
        let r = replay(Policy::default(), &prompt, &copied, &MEASURED_COST);
        assert!(r.speedup() > 1.3, "{r:?}");
        assert_eq!(r.accepted + r.passes, copied.len() - 1);
        // every token new: no match, so plain decoding
        let fresh: Vec<u32> = (1000..1200).collect();
        let r = replay(Policy::default(), &prompt, &fresh, &MEASURED_COST);
        assert_eq!((r.batches, r.passes), (0, fresh.len() - 1));
        assert!((r.speedup() - 1.0).abs() < 1e-9);
    }
}

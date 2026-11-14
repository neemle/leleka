//! Per-round statistics of the adaptive policy (width, accepted rows, flags, milliseconds) and the one-line report
//! printed from them.

use super::{MAX_T, RoundFlags, SpecStats};

impl SpecStats {
    pub fn record(&mut self, t: usize, accepted: usize, flags: RoundFlags, ms: f64) {
        let RoundFlags { from_lookup: lookup, was_explored: explored } = flags;
        self.rounds += 1;
        self.tokens += accepted as u64 + 1;
        self.offered += (t - 1) as u64;
        self.accepted += accepted as u64;
        self.lookup_rounds += lookup as u64;
        self.explored += explored as u64;
        self.by_t[t.min(MAX_T)] += 1;
        self.ms_by_t[t.min(MAX_T)] += ms;
        self.acc_hist[accepted.min(MAX_T)] += 1;
        self.total_ms += ms;
    }
    pub fn line(&self) -> String {
        let hist = |h: &[u64]| h.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",");
        let mean_ms: Vec<String> = (0..=MAX_T)
            .map(
                |t| if self.by_t[t] > 0 { format!("{:.1}", self.ms_by_t[t] / self.by_t[t] as f64) } else { "-".into() },
            )
            .collect();
        format!(
            "rounds={} tokens={} tok_per_round={:.3} lookup_rounds={} explored={} accepted={}/{} round_ms={:.2} \
             T_hist[0..={}]={} acc_hist={} ms_by_T={} healed={}",
            self.rounds,
            self.tokens,
            self.tokens as f64 / self.rounds.max(1) as f64,
            self.lookup_rounds,
            self.explored,
            self.accepted,
            self.offered,
            self.total_ms / self.rounds.max(1) as f64,
            MAX_T,
            hist(&self.by_t),
            hist(&self.acc_hist),
            mean_ms.join(","),
            self.healed
        )
    }
}

//! What the prefix-cache smoke does around the served requests: the per-request accounting, the verification
//! against a full read, the summary, the pool protocol on the live cache and the cancellation checks.
use super::run::Pfx;
use super::{CancelAt, ServeError, Served, env, filler, ids, mem_available_mib, rss_mib, serve_one};

/// What the served requests added up to.
#[derive(Default)]
pub(super) struct Tally {
    decode_rates: Vec<f64>,
    reused_total: usize,
    prompt_total: usize,
    ttft_sum: f64,
}
/// Request `i` of the run, served for session `s`.
#[derive(Clone, Copy)]
pub(super) struct RequestAt {
    pub(super) index: usize,
    pub(super) session: usize,
}
/// The letter of session `s`.
fn letter(s: usize) -> char {
    (b'A' + s as u8) as char
}
impl Pfx<'_, '_> {
    /// Counts request `i` of session `s` and prints its `PFX` line.
    pub(super) fn account(&mut self, i: usize, s: usize, prompt: &[u32], served: &Served) {
        let n = prompt.len();
        let read = (n - 1).saturating_sub(served.reused);
        let rate = if served.decode_ms > 0.0 { served.tokens.len() as f64 * 1e3 / served.decode_ms } else { 0.0 };
        let t = &mut self.tally;
        t.decode_rates.push(rate);
        t.reused_total += served.reused;
        t.prompt_total += n - 1;
        t.ttft_sum += served.ttft_ms;
        eprintln!(
            "PFX req={i} session={} turn={} n={n} reused={} read={read} ttft_ms={:.1} prompt_ms={:.1} \
             decode_ms={:.1} decode_tok_s={rate:.1} total_ms={:.1} avail_mib={} rss_mib={} out={}",
            letter(s),
            self.w.sessions[s].turn,
            served.reused,
            served.ttft_ms,
            served.prompt_ms,
            served.decode_ms,
            served.total_ms,
            mem_available_mib(),
            rss_mib(),
            ids(&served.tokens)
        );
    }
    /// Reads the same prompt again with the cache bypassed (a full read on the same chunk grid): the greedy ids
    /// must be identical.
    pub(super) fn verify(&mut self, request: RequestAt, prompt: &[u32], served: &Served, last: usize) {
        let RequestAt { index: i, session: s } = request;
        if !self.wants_verification(i, served, last) {
            return;
        }
        self.stack.prefix_bypass(true);
        let full = self
            .serve(prompt, self.plan.max_new, None, None)
            .unwrap_or_else(|e| panic!("PFX verify {i} failed: {e:?} health={:?}", self.stack.health()));
        self.stack.prefix_bypass(false);
        let equal = full.tokens == served.tokens;
        eprintln!(
            "PFX-VERIFY req={i} session={} n={} cached_reused={} equal={equal} ttft_cached_ms={:.1} \
             ttft_full_ms={:.1} full_out={}",
            letter(s),
            prompt.len(),
            served.reused,
            served.ttft_ms,
            full.ttft_ms,
            ids(&full.tokens)
        );
        if !equal {
            self.failed.push(format!("verify req {i}"));
            self.diagnose(i, prompt, served, &full);
        }
    }
    /// Whether request `index` is read again with the cache bypassed: by the `verify` mode, with the prefix cache on.
    fn wants_verification(&self, index: usize, served: &Served, last: usize) -> bool {
        let wants_check = match self.plan.verify.as_str() {
            "every" => served.reused > 0,
            "last" => index == last,
            _ => false,
        };
        wants_check && self.plan.mode == "prefix"
    }
    /// Localises a mismatch: where the ids first differ, and whether each arm is repeatable on its own.
    fn diagnose(&mut self, i: usize, prompt: &[u32], served: &Served, full: &Served) {
        let max_new = self.plan.max_new;
        let at = served.tokens.iter().zip(&full.tokens).position(|(a, b)| a != b);
        let cached_again = self.serve(prompt, max_new, None, None).expect("repeat cached read failed");
        self.stack.prefix_bypass(true);
        let full_again = self.serve(prompt, max_new, None, None).expect("repeat full read failed");
        self.stack.prefix_bypass(false);
        eprintln!(
            "PFX-VERIFY-DIAG req={i} first_difference_at={at:?} cached_repeat_equal_cached={} (reused {}) \
             full_repeat_equal_full={} cached_repeat_equal_full={}",
            cached_again.tokens == served.tokens,
            cached_again.reused,
            full_again.tokens == full.tokens,
            cached_again.tokens == full.tokens
        );
    }
    pub(super) fn summary(&self) {
        let t = &self.tally;
        eprintln!(
            "PFX-SUMMARY mode={} scenario={} requests={} prompt_tokens={} reused_tokens={} read_tokens={} \
             reuse_pct={:.1} mean_ttft_ms={:.1} mean_decode_tok_s={:.2}",
            self.plan.mode,
            self.plan.scenario,
            self.w.order.len(),
            t.prompt_total,
            t.reused_total,
            t.prompt_total - t.reused_total,
            100.0 * t.reused_total as f64 / t.prompt_total.max(1) as f64,
            t.ttft_sum / self.w.order.len().max(1) as f64,
            t.decode_rates.iter().sum::<f64>() / t.decode_rates.len().max(1) as f64
        );
    }
    /// The pool protocol on the live cache.
    pub(super) fn pool_protocol(&mut self) {
        let Some(summary) = self.stack.prefix_summary(512) else { return };
        let json = serde_json::to_string(&summary).expect("summary json");
        eprintln!(
            "PFX-POOL summary: namespace={} nodes={} blocks={} heads={} json_bytes={} truncated={}",
            summary.namespace,
            summary.nodes,
            summary.blocks,
            summary.heads.len(),
            json.len(),
            summary.truncated
        );
        for s in 0..self.plan.sessions_n {
            self.pool_match(s, &summary);
        }
    }
    fn pool_match(&mut self, s: usize, summary: &crate::prefix_cache::PrefixSummary) {
        let prompt = &self.w.sessions[s].prompt;
        let chain = crate::prefix_cache::chain(
            &prompt.iter().map(|&t| t as i32).collect::<Vec<_>>(),
            summary.block_tokens as usize,
        );
        let started = std::time::Instant::now();
        let from_summary = summary.match_tokens(&chain);
        let query = self.stack.prefix_match(&chain).map_or(0, |m| m.cached_tokens);
        eprintln!(
            "PFX-POOL match session={} prompt={} blocks_hashed={} summary_match={from_summary} \
             query_match={query} us={:.0}",
            letter(s),
            prompt.len(),
            chain.len(),
            started.elapsed().as_secs_f64() * 1e6
        );
    }
    /// The prompt of the first session plus a tool output of three chunks.
    fn cancel_prompt(&mut self) -> Vec<u32> {
        let mut next = self.w.sessions[0].prompt.clone();
        next.extend(self.tok(
            "<tool_call>shell {\"cmd\": \"ls\"}</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n",
            true,
        ));
        next.extend(filler(self.tokenizer, &mut self.w.rng, 1, 3 * self.plan.capacity.min(2048)));
        next.extend(self.tok("\n</tool_response><|im_end|>\n<|im_start|>assistant\n", true));
        next
    }
    /// Cancellation safety: a request cancelled during the prefill, one cancelled after the first round, then
    /// the same prompt served and verified, and a switch to another session.
    pub(super) fn cancellation(&mut self) {
        if !(env::var("LELEKA_PFX_CANCEL").is_ok_and(|v| v == "yes") && self.plan.mode == "prefix") {
            return;
        }
        let (max_new, eos) = (self.plan.max_new, self.eos);
        let next = self.cancel_prompt();
        let cancelled_prefill =
            serve_one(&mut self.stack, &next, max_new, eos, CancelAt { probes: Some(3), rounds: None });
        let ok1 = matches!(cancelled_prefill, Err(ServeError::Cancelled)) && self.stack.health().is_none();
        eprintln!("PFX-CANCEL prefill cancelled={ok1}");
        let cancelled_decode = serve_one(&mut self.stack, &next, 64, eos, CancelAt { probes: None, rounds: Some(1) });
        let ok2 = matches!(cancelled_decode, Err(ServeError::Cancelled)) && self.stack.health().is_none();
        eprintln!("PFX-CANCEL decode cancelled={ok2}");
        let after = self.serve(&next, max_new, None, None).expect("request after cancellation failed");
        self.stack.prefix_bypass(true);
        let full = self.serve(&next, max_new, None, None).expect("verification read failed");
        self.stack.prefix_bypass(false);
        let equal = after.tokens == full.tokens;
        eprintln!("PFX-CANCEL after reused={} equal_full={equal} out={}", after.reused, ids(&after.tokens));
        if !(ok1 && ok2 && equal) {
            self.failed.push("cancel".into());
        }
        // a switch to another session right after a cancelled request
        let other = self.w.sessions[1 % self.plan.sessions_n].prompt.clone();
        let switched = self.serve(&other, max_new, None, None).expect("switch after cancellation failed");
        eprintln!("PFX-CANCEL switch reused={} out={}", switched.reused, ids(&switched.tokens));
    }
    pub(super) fn finish(&self) {
        if let Some(line) = self.stack.prefix_metrics() {
            eprintln!("PFX-FINAL {line}");
        }
        eprintln!("PFX host memory at end: available_mib={} rss_mib={}", mem_available_mib(), rss_mib());
        eprintln!("PFX-RESULT failed={:?}", self.failed);
    }
}

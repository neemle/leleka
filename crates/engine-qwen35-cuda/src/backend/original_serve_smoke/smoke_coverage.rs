//! Coverage of the conversation cache on the real model (documented on
//! `original_serve_conversation_coverage_smoke`): every resumed request is compared token for token with the
//! same request read from the empty prompt; every check prints a `CONV-CHECK name ok|FAIL` line.
use super::{
    CancelAfter, OriginalServeStack, PROMPT, PathBuf, PromptRequest, ServeError, Served, StackConfig, Tokenizer,
    agent_sampler, dbg_el, env, env_or, ids, open_pinned, open_stack, optin, same_chunks, serve_once, with_context,
};

/// The knobs of the coverage smoke.
struct Knobs {
    cache: bool,
    reread: bool,
    every: usize,
    max_new: usize,
    cancel_probes: usize,
}
impl Knobs {
    fn from_env() -> Knobs {
        let cache = env::var("LELEKA_CONVERSATION_CACHE").map_or(true, |v| v != "off");
        let every = env_or("LELEKA_CONVERSATION_EVERY", 2048);
        Knobs {
            cache,
            reread: env::var_os("LELEKA_CKPT_REREAD").is_some(),
            every,
            max_new: env_or("LELEKA_CONVERSATION_MAX_NEW", 48),
            cancel_probes: env_or("LELEKA_CONVERSATION_CANCEL_PROBES", 4),
        }
    }
}
fn chat(system: &str, turns: &[(&str, &str)], user: &str) -> String {
    let mut text = format!("<|im_start|>system\n{system}<|im_end|>\n");
    for (u, a) in turns {
        text.push_str(&format!("<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"));
    }
    text.push_str(&format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"));
    text
}
/// The stack under test, the checks so far and the number of strict resumed comparisons.
struct Cov<'a, 'ctx> {
    stack: OriginalServeStack<'a, 'ctx>,
    tokenizer: &'a Tokenizer,
    eos: u32,
    knobs: Knobs,
    failed: Vec<&'static str>,
    strict: usize,
}
impl Cov<'_, '_> {
    fn check(&mut self, name: &'static str, ok: bool) {
        eprintln!("CONV-CHECK {name} {}", if ok { "ok" } else { "FAIL" });
        if !ok {
            self.failed.push(name);
        }
    }
    fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text, true).expect("tokenization failed")
    }
    fn greedy(&mut self, prompt: &[u32], what: &str) -> Served {
        let served = serve_once(
            &mut self.stack,
            PromptRequest { prompt, max_new: self.knobs.max_new, sampler: None, eos: self.eos },
            CancelAfter::default(),
        )
        .unwrap_or_else(|e| panic!("CONV {what} failed: {e:?} health={:?}", self.stack.health()));
        eprintln!(
            "CONV {what} n={} reused={} ttft={:.1}ms out={}",
            prompt.len(),
            served.reused,
            served.ttft,
            ids(&served.tokens)
        );
        served
    }
    /// The tokens of the reply of a request without the EOS, to continue the prompt with.
    fn reply_ids(&self, tokens: &[i32]) -> Vec<u32> {
        tokens.iter().map(|&t| t as u32).filter(|&t| t != self.eos).collect()
    }
    /// Compares a resumed request with the same request read from 0 when both cut the prompt the same way.
    fn compare(&mut self, name: &'static str, prompt: &[u32], cached: &Served, full: &Served) {
        let Knobs { cache, reread, every, .. } = self.knobs;
        let reread_to = (reread && cached.resume > 0).then_some(cached.resume);
        if same_chunks(prompt, cached.resume, reread_to, every, cache) {
            self.strict += usize::from(cached.resume > 0);
            self.check(name, cached.tokens == full.tokens);
        } else {
            eprintln!(
                "CONV-INFO {name}: different prefill chunks than the full read (equal={})",
                cached.tokens == full.tokens
            );
        }
    }
    fn resumes(&self) -> bool {
        self.knobs.cache && !self.knobs.reread
    }
    /// 1. determinism: chat A read cold twice in this process
    fn determinism(&mut self, system: &str) -> (Vec<u32>, Served) {
        let a = self.encode(&chat(system, &[], "Name three more European capitals."));
        let a1 = self.greedy(&a, "A1(cold)");
        self.stack.forget_conversation();
        let a2 = self.greedy(&a, "A2(cold)");
        eprintln!("CONV-DET A1 tokens={}", ids(&a1.tokens));
        eprintln!("CONV-DET A2 tokens={}", ids(&a2.tokens));
        self.check("determinism_same_process", a1.tokens == a2.tokens);
        (a, a1)
    }
    /// 2. periodic checkpoint: diverge inside the system prompt, past the 4096 periodic checkpoint; returns the
    ///    edited system prompt, the prompt and the tokens of its full read
    fn periodic(&mut self, system: &str, a: &[u32]) -> (String, Vec<u32>, Served) {
        let every = self.knobs.every;
        let cut = system.len() * 9 / 10;
        let edited = format!("{} Note: this sentence was inserted. {}", &system[..cut], &system[cut..]);
        let p = self.encode(&chat(&edited, &[], "Name three more European capitals."));
        let shared = p.iter().zip(a).take_while(|(x, y)| x == y).count();
        let p_cached = self.greedy(&p, "P(periodic)");
        let expected = (shared.min(p.len() - 1) / every) * every;
        eprintln!("CONV P shared_prefix={shared} expected_resume={expected}");
        if self.resumes() {
            self.check("periodic_resume", every > 0 && p_cached.reused == expected && expected > 0);
        }
        self.stack.forget_conversation();
        let p_full = self.greedy(&p, "P(full)");
        self.compare("periodic_equal", &p, &p_cached, &p_full);
        (edited, p, p_full)
    }
    /// 3. fallback: the follow-up edits the earlier user turn (it does NOT extend the previous prompt); then an
    ///    unrelated prompt starts empty. Returns the unrelated prompt and its reply.
    fn fallback(&mut self, edited: &str, p: &[u32], p_full: &Served) -> (Vec<u32>, Served) {
        let reply = self.tokenizer.decode(&self.reply_ids(&p_full.tokens)).unwrap_or_default();
        let follow = self.encode(&chat(
            edited,
            &[("Name three other European capitals.", reply.as_str())],
            "And the capital of Spain?",
        ));
        let f_cached = self.greedy(&follow, "F(root fallback)");
        if self.resumes() {
            // the edited user turn starts right after the root (the first turn boundary past the system prompt)
            self.check("fallback_root", f_cached.reused > 4096 && f_cached.reused < p.len() - 8);
        }
        self.stack.forget_conversation();
        let f_full = self.greedy(&follow, "F(full)");
        self.compare("fallback_equal", &follow, &f_cached, &f_full);
        let unrelated = self.encode(&chat("You are a terse assistant.", &[], "What is the capital of Poland?"));
        let u = self.greedy(&unrelated, "U(unrelated)");
        self.check("unrelated_empty", u.reused == 0);
        (unrelated, u)
    }
    /// 4. sampled: a seeded sampled follow-up of U, resumed vs read from 0; returns the prompt and the full read
    fn sampled(&mut self, unrelated: &[u32], u: &Served) -> (Vec<u32>, Served) {
        let sampler = agent_sampler();
        let (max_new, eos) = (self.knobs.max_new, self.eos);
        let mut q = unrelated.to_vec();
        q.extend(self.reply_ids(&u.tokens));
        q.extend(self.encode("<|im_end|>\n<|im_start|>user\nAnd of Hungary?<|im_end|>\n<|im_start|>assistant\n"));
        let ask = PromptRequest { prompt: &q, max_new, sampler: Some(&sampler), eos };
        let s_cached =
            serve_once(&mut self.stack, ask, CancelAfter::default()).expect("sampled resumed request failed");
        eprintln!("CONV S(sampled cache) n={} reused={} out={}", q.len(), s_cached.reused, ids(&s_cached.tokens));
        if self.resumes() {
            self.check("sampled_resume", s_cached.reused > 0);
        }
        self.stack.forget_conversation();
        let s_full = serve_once(&mut self.stack, ask, CancelAfter::default()).expect("sampled full request failed");
        eprintln!("CONV S(sampled full) n={} reused={} out={}", q.len(), s_full.reused, ids(&s_full.tokens));
        self.compare("sampled_equal", &q, &s_cached, &s_full);
        (q, s_full)
    }
    /// 5. cancel in the decode phase after the first committed round, then the next request
    fn cancel_decode(&mut self, q: &[u32], s_full: &Served) {
        let mut q2 = q.to_vec();
        q2.extend(self.reply_ids(&s_full.tokens));
        q2.extend(self.encode("<|im_end|>\n<|im_start|>user\nAnd of Austria?<|im_end|>\n<|im_start|>assistant\n"));
        let ask = PromptRequest { prompt: &q2, max_new: self.knobs.max_new, sampler: None, eos: self.eos };
        let cancelled = serve_once(&mut self.stack, ask, CancelAfter { rounds: Some(1), probes: None });
        self.check("cancel_decode_reports_cancelled", matches!(cancelled, Err(ServeError::Cancelled)));
        self.check("cancel_decode_healthy", self.stack.health().is_none());
        let after = self.greedy(&q2, "Q2(after decode cancel)");
        self.stack.forget_conversation();
        let q2_full = self.greedy(&q2, "Q2(full)");
        self.compare("cancel_decode_equal", &q2, &after, &q2_full);
    }
    /// 6. cancel during the prefill of the long prompt, then the same prompt again
    fn cancel_prefill(&mut self, a: &[u32], a1: &Served) {
        self.stack.forget_conversation();
        let (max_new, eos, probes) = (self.knobs.max_new, self.eos, self.knobs.cancel_probes);
        let cancelled = serve_once(
            &mut self.stack,
            PromptRequest { prompt: a, max_new, sampler: None, eos },
            CancelAfter { rounds: None, probes: Some(probes) },
        );
        self.check("cancel_prefill_reports_cancelled", matches!(cancelled, Err(ServeError::Cancelled)));
        self.check("cancel_prefill_healthy", self.stack.health().is_none());
        let a3 = self.greedy(a, "A3(after prefill cancel)");
        self.check("cancel_prefill_equal_cold", a3.tokens == a1.tokens);
        eprintln!("CONV-DET A3 tokens={}", ids(&a3.tokens));
        self.check("final_health", self.stack.health().is_none());
        eprintln!("CONV strict resumed comparisons: {}", self.strict);
        if self.resumes() {
            self.check("some_resumed_comparison_is_strict", self.strict >= 1);
        }
    }
    fn steps(&mut self, repeat: usize) {
        let system = format!("{PROMPT} ").repeat(repeat);
        let (a, a1) = self.determinism(&system);
        let (edited, p, p_full) = self.periodic(&system, &a);
        let (unrelated, u) = self.fallback(&edited, &p, &p_full);
        let (q, s_full) = self.sampled(&unrelated, &u);
        self.cancel_decode(&q, &s_full);
        self.cancel_prefill(&a, &a1);
    }
}
fn coverage_config(conversation: Option<crate::qwen_forward::original_serve_stack::ConversationConfig>) -> StackConfig {
    let mut config = StackConfig::new(16_384, &crate::settings::Settings::from_environment());
    config.capacity = env_or("LELEKA_ORIGINAL_SERVE_CAPACITY", 1024);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.conversation = conversation;
    config
}
pub(super) fn run() {
    let _ = dbg_el();
    let knobs = Knobs::from_env();
    let Knobs { cache, reread, every, max_new, .. } = knobs;
    let conversation = cache.then(|| crate::qwen_forward::original_serve_stack::ConversationConfig {
        prompt_cache_every: every,
        ..crate::qwen_forward::original_serve_stack::ConversationConfig::original_from_environment()
    });
    let repeat: usize = env_or("LELEKA_CONVERSATION_SYSTEM_REPEAT", 250);
    eprintln!(
        "CONV cache={} reread={reread} every={every} max_new={max_new} repeat={repeat}",
        if cache { "on" } else { "off" }
    );
    optin();
    let pinned = open_pinned(false);
    let budget_gib: usize = env_or("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 28);
    let failed = with_context(budget_gib, |context| {
        let stack = open_stack(&pinned.binding, context, coverage_config(conversation));
        let mut cov =
            Cov { stack, tokenizer: &pinned.tokenizer, eos: pinned.eos, knobs, failed: Vec::new(), strict: 0 };
        cov.steps(repeat);
        cov.stack.close().expect("stack cleanup failed");
        cov.failed
    });
    eprintln!("CONV-SUMMARY failed={failed:?}");
    assert!(failed.is_empty(), "conversation coverage checks failed: {failed:?}");
}

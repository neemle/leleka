//! The main smoke: greedy twice across a reset, a sampled request, a cancellation, the optional parity corpus
//! and a short prompt on the scalar draft-KV path.
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, OriginalServeStack, PROMPT, PathBuf, PrefixCacheOptions, PrefixTail, Qwen4ExpArtifact,
    Qwen35Cuda, Qwen35CudaStart, Rc, Receiver, RecentIds, RuntimeConfig, ServeError, ServeRequest, Sha256, StackConfig,
    SupportedModelTuple, SyncSender, SystemClock, Tokenizer, Usage, VerifiedGgufFile, WindowWitness, agent_sampler,
    collect, dbg_el, env, env_or, ids, open_pinned, open_stack, optin, report_timing, request, with_context,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::original_serve_arms;
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};

mod corpus;

/// The stack under test, with what every step needs of it.
struct Smoke<'a, 'ctx> {
    stack: OriginalServeStack<'a, 'ctx>,
    tokenizer: &'a Tokenizer,
    eos: u32,
    /// With the expert tier on, adaptive swaps move experts between the GPU and the CPU between requests and the
    /// two round differently, so a repeated greedy request may legitimately differ: reported, not asserted.
    tier_on: bool,
}
fn smoke_config() -> StackConfig {
    let mut config = StackConfig::new(env_or("LELEKA_SMOKE_MAX_CONTEXT", 4096));
    config.capacity = env_or("LELEKA_ORIGINAL_SERVE_CAPACITY", 1024);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    if let Some(cells) = env::var("LELEKA_ORIGINAL_SERVE_KV_RESIDENT").ok().and_then(|v| v.parse().ok()) {
        config.kv_resident = cells;
    }
    // LELEKA_SMOKE_PROMPT_CACHE=0: every request reads its whole prompt (the first-request experiments)
    if env::var("LELEKA_SMOKE_PROMPT_CACHE").is_ok_and(|v| v == "0") {
        config.conversation = None;
    }
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    eprintln!("DBG smoke: expert tier {:?}", config.expert_tier);
    config
}
impl Smoke<'_, '_> {
    fn same(&self, label: &str, a: &[i32], b: &[i32]) {
        if !self.tier_on {
            assert_eq!(a, b, "{label}");
            return;
        }
        let first = a.iter().zip(b).position(|(x, y)| x != y);
        eprintln!(
            "DBG smoke: {label}: {} (expert tier on: residency changes between requests)",
            match first {
                None if a.len() == b.len() => "identical".to_owned(),
                None => format!("lengths {} vs {}", a.len(), b.len()),
                Some(i) => format!("first difference at token {i}"),
            }
        );
    }
    /// 1. greedy, twice: the second request starts from a reset and must reproduce the first exactly
    fn greedy_twice(&mut self, prompt: &[u32]) -> Vec<Vec<i32>> {
        let mut runs: Vec<Vec<i32>> = Vec::new();
        for _ in 0..2 {
            let (outcome, tokens) = collect(&mut self.stack, &request(prompt, 24, None, self.eos));
            let outcome = outcome.unwrap_or_else(|e| panic!("greedy request failed: {e:?}"));
            assert!(outcome.rounds >= 1 && !tokens.is_empty(), "no committed round");
            assert_eq!(outcome.produced, tokens.len());
            assert!(tokens.iter().all(|&t| (0..248_320).contains(&t)));
            report_timing(&self.stack, "greedy", tokens.len());
            runs.push(tokens);
        }
        eprintln!("DBG[{:.0}s] smoke: greedy run0 tokens ({}): {:?}", dbg_el(), runs[0].len(), runs[0]);
        eprintln!("DBG[{:.0}s] smoke: greedy run1 tokens ({}): {:?}", dbg_el(), runs[1].len(), runs[1]);
        self.same("a reset must return to the empty prompt", &runs[0], &runs[1]);
        assert_eq!(self.stack.health(), None);
        runs
    }
    /// 2. a sampled request with penalties completes
    fn sampled(&mut self, prompt: &[u32]) {
        let sampler = agent_sampler();
        let (result, sampled) = collect(&mut self.stack, &request(prompt, 16, Some(&sampler), self.eos));
        result.unwrap_or_else(|e| panic!("sampled request failed: {e:?}"));
        eprintln!("DBG[{:.0}s] smoke: sampled tokens ({}): {:?}", dbg_el(), sampled.len(), sampled);
        assert!(!sampled.is_empty());
    }
    /// 3. cancellation after the first committed round returns Cancelled and leaves the stack usable
    fn cancelled(&mut self, prompt: &[u32], first_run: &[i32]) {
        let emitted = std::cell::Cell::new(0usize);
        let cancelled = self.stack.serve(
            &request(prompt, 64, None, self.eos),
            &mut |round| {
                emitted.set(emitted.get() + round.len());
                Ok(())
            },
            &mut || emitted.get() > 0,
        );
        assert_eq!(cancelled.err(), Some(ServeError::Cancelled));
        assert_eq!(self.stack.health(), None);
        let (result, after) = collect(&mut self.stack, &request(prompt, 24, None, self.eos));
        result.unwrap_or_else(|e| panic!("request after a cancellation failed: {e:?}"));
        self.same("a cancelled request must not disturb the next one", &after, first_run);
    }
    /// 4. a short prompt (<= 64 tokens) takes the scalar draft-KV path of the Original; report instead of asserting
    fn short_prompt(&mut self, short_prompt: &[u32]) {
        eprintln!("DBG[{:.0}s] smoke: short-prompt request ({} tokens)", dbg_el(), short_prompt.len());
        let (result, short_out) = collect(&mut self.stack, &request(short_prompt, 16, None, self.eos));
        match result {
            Ok(outcome) => eprintln!(
                "DBG[{:.0}s] smoke: short prompt ok produced={} tokens={:?}",
                dbg_el(),
                outcome.produced,
                short_out
            ),
            Err(e) => {
                eprintln!("DBG[{:.0}s] smoke: short prompt FAILED {e:?} health={:?}", dbg_el(), self.stack.health())
            }
        }
    }
    fn steps(&mut self, short_prompt: &[u32], prompt: &[u32]) {
        let runs = self.greedy_twice(prompt);
        self.sampled(prompt);
        self.cancelled(prompt, &runs[0]);
        // 3b. the parity corpus ends the smoke when it ran the arms
        if self.corpus() {
            return;
        }
        self.short_prompt(short_prompt);
    }
}
pub(super) fn run() {
    let _ = dbg_el();
    optin();
    let pinned = open_pinned(true);
    let budget_gib: usize = env_or("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 28);
    with_context(budget_gib, |context| {
        let config = smoke_config();
        let tier_on = config.expert_tier.enabled();
        eprintln!(
            "DBG[{:.0}s] smoke: opening serve stack (budget {budget_gib} GiB, capacity {})",
            dbg_el(),
            config.capacity
        );
        let stack = open_stack(&pinned.binding, context, config);
        let mut smoke = Smoke { stack, tokenizer: &pinned.tokenizer, eos: pinned.eos, tier_on };
        eprintln!("DBG[{:.0}s] smoke: stack open", dbg_el());
        let tokenizer = smoke.tokenizer;
        let short_prompt = tokenizer.encode(PROMPT, true).expect("short prompt tokenization failed");
        let prompt = tokenizer.encode(&[PROMPT; 6].join(" "), true).expect("prompt tokenization failed");
        assert!(prompt.len() >= 8, "the smoke prompt must exercise the batched read");
        eprintln!("DBG[{:.0}s] smoke: prompt ids ({}): {:?}", dbg_el(), prompt.len(), &prompt[..prompt.len().min(24)]);
        smoke.steps(&short_prompt, &prompt);
        smoke.stack.close().expect("stack cleanup failed");
    });
}

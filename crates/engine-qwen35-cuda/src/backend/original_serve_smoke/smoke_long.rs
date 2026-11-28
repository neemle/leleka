//! Long-context smoke of the streamed INT8 KV: one greedy request over a prompt far longer than the resident
//! window (documented on `original_serve_long_context_streamed_kv_smoke`).
#[cfg(all(test, target_arch = "x86_64"))]
use super::original_serve_arms;
use super::{
    OriginalServeStack, PathBuf, ServeRequest, StackConfig, Tokenizer, collect, dbg_el, env, env_or, ids, number,
    open_pinned, open_stack, request, with_context,
};
use std::time::Instant;

const COLORS: [&str; 8] = ["amber", "blue", "crimson", "green", "grey", "ivory", "orange", "violet"];
const THINGS: [&str; 8] = ["heron", "lantern", "barge", "orchard", "glacier", "market", "violin", "quarry"];
const PLACES: [&str; 8] = ["harbour", "valley", "library", "bridge", "station", "garden", "tower", "village"];

/// The knobs of the long smoke that decide the prompts and the ceiling.
struct Plan {
    targets: Vec<usize>,
    target: usize,
    resident: usize,
    max_context: usize,
    max_new: usize,
}
impl Plan {
    fn from_env() -> Plan {
        // one prompt length, or a comma-separated list served in order on the same stack
        let targets: Vec<usize> = env::var("LELEKA_ORIGINAL_SERVE_LONG_TOKENS")
            .map(|v| {
                v.split(',')
                    .map(|t| t.trim().parse().expect("LELEKA_ORIGINAL_SERVE_LONG_TOKENS must be counts"))
                    .collect()
            })
            .unwrap_or_else(|_| vec![40_000]);
        let target = targets.iter().copied().max().expect("at least one prompt length");
        let resident = number("LELEKA_ORIGINAL_SERVE_KV_RESIDENT", 20_480);
        let max_context = number("LELEKA_ORIGINAL_SERVE_MAX_CONTEXT", 65_536);
        let max_new = number("LELEKA_ORIGINAL_SERVE_LONG_MAX_NEW", 32);
        assert!(
            targets.iter().all(|&t| t >= 64) && target + max_new + 8 <= max_context,
            "the prompt and the answer must fit the ceiling"
        );
        Plan { targets, target, resident, max_context, max_new }
    }
}
/// 64 deterministic varied sentences; `state` and `note` advance.
fn notes(state: &mut u64, note: &mut usize) -> String {
    let mut sentences = String::new();
    for _ in 0..64 {
        *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let s = *state;
        let pick = |shift: u32| (s >> shift) as usize % 8;
        sentences.push_str(&format!(
            "Note {}: the {} {} near the {} was counted {} times. ",
            *note,
            COLORS[pick(20)],
            THINGS[pick(30)],
            PLACES[pick(40)],
            (s >> 50) % 997
        ));
        *note += 1;
    }
    sentences
}
/// Deterministic varied filler of `budget` tokens, or the tokens of `LELEKA_ORIGINAL_SERVE_LONG_TEXT_FILE` repeated.
fn filler(tokenizer: &Tokenizer, budget: usize) -> Vec<u32> {
    let mut filler: Vec<u32> = Vec::with_capacity(budget + 64);
    let mut state = 0x2545_f491u64;
    let mut note = 0usize;
    if let Some(path) = env::var_os("LELEKA_ORIGINAL_SERVE_LONG_TEXT_FILE") {
        let text = std::fs::read_to_string(path).expect("long text file unreadable");
        let ids = tokenizer.encode(&text, false).expect("tokenization failed");
        assert!(!ids.is_empty(), "empty long text file");
        while filler.len() < budget {
            filler.extend_from_slice(&ids);
        }
    }
    while filler.len() < budget {
        let sentences = notes(&mut state, &mut note);
        filler.extend(tokenizer.encode(&sentences, false).expect("tokenization failed"));
    }
    filler.truncate(budget);
    filler
}
fn head_and_question(tokenizer: &Tokenizer) -> (Vec<u32>, Vec<u32>) {
    let head = tokenizer
        .encode("Remember this: the secret passcode is 4817-QX. Below is a long log of unrelated notes.\n\n", true)
        .expect("tokenization failed");
    let question = tokenizer
        .encode(
            "\n\nEnd of the notes. Question: what is the secret passcode given at the very beginning? \
             Answer: the secret passcode is",
            false,
        )
        .expect("tokenization failed");
    // LELEKA_ORIGINAL_SERVE_LONG_TEXT_FILE: a natural document (e.g. source code) as the filler instead of the
    // notes, and LELEKA_ORIGINAL_SERVE_LONG_QUESTION: the closing question for it
    let question = match env::var("LELEKA_ORIGINAL_SERVE_LONG_QUESTION") {
        Ok(q) => tokenizer.encode(&q, false).expect("tokenization failed"),
        Err(_) => question,
    };
    (head, question)
}
/// The prompt: passcode, deterministic varied filler up to the target length, the question. Every shorter prompt
/// takes a prefix of the same filler (what a single-length run builds).
fn build_prompts(tokenizer: &Tokenizer, plan: &Plan) -> Vec<Vec<u32>> {
    let (head, question) = head_and_question(tokenizer);
    let budget = plan.target.saturating_sub(head.len() + question.len());
    let filler = filler(tokenizer, budget);
    plan.targets
        .iter()
        .map(|&t| {
            let budget = t.saturating_sub(head.len() + question.len());
            head.iter().chain(&filler[..budget]).chain(&question).copied().collect()
        })
        .collect()
}
fn long_config(plan: &Plan) -> StackConfig {
    let mut config = StackConfig::new(plan.max_context as i64, &crate::settings::Settings::from_environment());
    config.capacity = number("LELEKA_ORIGINAL_SERVE_CAPACITY", 2048);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.kv_resident = plan.resident;
    // A prefill measurement: every request is read from the empty prompt unless
    // LELEKA_ORIGINAL_SERVE_LONG_CONVERSATION=yes keeps the stack's conversation cache.
    if !env::var("LELEKA_ORIGINAL_SERVE_LONG_CONVERSATION").is_ok_and(|v| v == "yes") {
        config.conversation = None;
    }
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    eprintln!("long-smoke capacity={} expert tier {:?}", config.capacity, config.expert_tier);
    config
}
/// LELEKA_ORIGINAL_SERVE_LONG_IDS_DIR: write the prompt as `prompt<N>.ids` (comma-separated) for the Original's
/// `--tokens-file`, so both engines read the identical token sequence
fn write_prompt_ids(prompt: &[u32]) {
    if let Some(dir) = env::var_os("LELEKA_ORIGINAL_SERVE_LONG_IDS_DIR") {
        let path = PathBuf::from(dir).join(format!("prompt{}.ids", prompt.len()));
        let text = prompt.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
        std::fs::write(&path, text).unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
        eprintln!("long-smoke prompt ids -> {}", path.display());
    }
}
/// What varies from pass to pass of one prompt.
struct Passes {
    spec_arms: Vec<String>,
    spec_min_p: f32,
    forced_answer: Option<Vec<i32>>,
    max_new: usize,
    stream_seq: Vec<(i8, usize)>,
    late_seq: Vec<i8>,
}
impl Passes {
    fn for_prompt(stack: &OriginalServeStack<'_, '_>, prompt: &[u32], max_new: usize) -> Passes {
        // LELEKA_SPEC_ARMS: pass p of the prompt is served by arm p % arms (the window policy A/B inside one load);
        // LELEKA_SMOKE_MIN_P: the request's draft floor (default 0).
        let spec_arms = stack.spec_arms();
        let spec_min_p: f32 = env_or("LELEKA_SMOKE_MIN_P", 0.0);
        let forced_answer = forced_answer(prompt);
        let max_new = forced_answer.as_ref().map_or(max_new, |a| a.len());
        // LELEKA_PREFILL_STREAM_SEQ=1,0,1,0: the expert stream per pass (paired A/B inside one process)
        let stream_seq: Vec<(i8, usize)> = env::var("LELEKA_PREFILL_STREAM_SEQ")
            .map(|v| {
                v.split(',')
                    .filter_map(|t| {
                        let mut parts = t.trim().splitn(2, ':');
                        Some((parts.next()?.parse().ok()?, parts.next().and_then(|d| d.parse().ok()).unwrap_or(0)))
                    })
                    .collect()
            })
            .unwrap_or_default();
        // LELEKA_QSA_LATE_SEQ=1,0,0,1: the QSA late-selection kernels per pass (paired A/B inside one process)
        let late_seq: Vec<i8> = env::var("LELEKA_QSA_LATE_SEQ")
            .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
            .unwrap_or_default();
        Passes { spec_arms, spec_min_p, forced_answer, max_new, stream_seq, late_seq }
    }
    fn late_override(&self, pass: usize) {
        if !self.late_seq.is_empty() {
            let v = self.late_seq[pass % self.late_seq.len()];
            leleka_cuda_driver::set_qsa_late_override(v);
            eprintln!("long-smoke pass={pass} qsa_late={v}");
        }
    }
    fn stream_override(&self, pass: usize) {
        if !self.stream_seq.is_empty() {
            let (v, depth) = self.stream_seq[pass % self.stream_seq.len()];
            leleka_cuda_driver::compute_drain::set_issue_depth(depth);
            // bit 0: the expert stream, bit 1: all-zero uploads as memsets while it is in flight
            crate::qwen_forward::moe_weight_cache::PREFILL_STREAM_OVERRIDE
                .store((v & 1) as i8, std::sync::atomic::Ordering::Relaxed);
            leleka_cuda_driver::compute_drain::set_zero_memset(v & 2 != 0);
            eprintln!("long-smoke pass={pass} stream_override={v} depth={depth}");
        }
    }
}
/// LELEKA_ORIGINAL_SERVE_LONG_FORCE_DIR (quality gate): `answer<N>.ids` (comma-separated)
/// holds the tokens another engine answered to the N-token prompt; the request then decodes along that text
/// (teacher forcing, see `quality_force`) for exactly that many tokens, with the port's own logits and
/// `LELEKA_TRACE_LOGPROBS` rows.
fn forced_answer(prompt: &[u32]) -> Option<Vec<i32>> {
    env::var_os("LELEKA_ORIGINAL_SERVE_LONG_FORCE_DIR").and_then(|dir| {
        let text = std::fs::read_to_string(PathBuf::from(dir).join(format!("answer{}.ids", prompt.len()))).ok()?;
        Some(text.trim().split(',').map(|t| t.trim().parse().expect("forced token id")).collect())
    })
}
/// The stack under test and the knobs of the run.
struct Long<'a, 'ctx> {
    stack: OriginalServeStack<'a, 'ctx>,
    tokenizer: &'a Tokenizer,
    eos: u32,
    plan: &'a Plan,
    repeat: usize,
}
/// What a finished long request produced: its tokens, the outcome (produced and round counts) and when it started.
struct FinishedLongRequest<'t> {
    tokens: &'t [i32],
    started: Instant,
    outcome: crate::qwen_forward::original_serve_engine::ServeOutcome,
}
impl Long<'_, '_> {
    /// LELEKA_ORIGINAL_SERVE_LONG_ARMS (see backend_original_serve_arms.rs): the prompt once per arm from a
    /// first-request tier state, the order reversed on odd passes (`repeat` passes); replaces the plain passes.
    fn arms(&mut self, arms: &str, prompt: &[u32]) {
        let arms = original_serve_arms::parse_arms(arms);
        for pass in 0..self.repeat {
            for arm in original_serve_arms::arms_for(&arms, pass) {
                original_serve_arms::serve_arm(
                    &mut self.stack,
                    &arm,
                    &request(prompt, self.plan.max_new, None, self.eos),
                    &format!("long pass{pass}"),
                    &format!("prompt={}", prompt.len()),
                );
            }
        }
    }
    fn report(&self, pass: usize, prompt: &[u32], finished: FinishedLongRequest<'_>) {
        let FinishedLongRequest { tokens, started, outcome } = finished;
        let (prompt_ms, decode_ms) = self.stack.last_timing();
        eprintln!(
            "long-smoke prefill pass={pass} arm={} prompt={} prompt_ms={prompt_ms:.1} prefill_tok_s={:.1} \
             decode_ms={decode_ms:.1}",
            self.stack.spec_arm(),
            prompt.len(),
            (prompt.len() - 1) as f64 / (prompt_ms / 1e3).max(1e-9)
        );
        let token_ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        let text = self.tokenizer.decode(&token_ids).unwrap_or_default();
        eprintln!("long-smoke output ids ({}): {}", token_ids.len(), ids(tokens));
        eprintln!(
            "long-smoke result pass={pass} prompt={} resident={} produced={} rounds={} wall_s={:.1} needle_found={} \
             text={text:?}",
            prompt.len(),
            self.plan.resident,
            outcome.produced,
            outcome.rounds,
            started.elapsed().as_secs_f64(),
            text.contains("4817")
        );
    }
    fn pass(&mut self, prompt: &[u32], pass: usize, passes: &Passes) {
        passes.late_override(pass);
        crate::qwen_forward::quality_force::set(
            passes
                .forced_answer
                .as_ref()
                .map(|answer| prompt.iter().map(|&t| t as i32).chain(answer.iter().copied()).collect()),
        );
        passes.stream_override(pass);
        if !passes.spec_arms.is_empty() {
            assert!(self.stack.select_spec_arm(&passes.spec_arms[pass % passes.spec_arms.len()]));
        }
        let started = Instant::now();
        let long_request = ServeRequest::greedy(
            prompt.iter().map(|&t| t as i32).collect(),
            passes.max_new,
            7,
            passes.spec_min_p,
            vec![self.eos as i32],
        );
        let (result, tokens) = collect(&mut self.stack, &long_request);
        let outcome =
            result.unwrap_or_else(|e| panic!("long-context request failed: {e:?} health={:?}", self.stack.health()));
        crate::qwen_forward::quality_force::set(None);
        assert!(outcome.rounds >= 1 && !tokens.is_empty(), "no committed round");
        assert!(tokens.iter().all(|&t| (0..248_320).contains(&t)));
        assert_eq!(self.stack.health(), None);
        self.report(pass, prompt, FinishedLongRequest { tokens: &tokens, started, outcome });
    }
    fn prompt(&mut self, prompt: &[u32]) {
        eprintln!(
            "long-smoke prompt tokens={} kv-resident={} max-context={}",
            prompt.len(),
            self.plan.resident,
            self.plan.max_context
        );
        write_prompt_ids(prompt);
        if let Ok(arms) = env::var("LELEKA_ORIGINAL_SERVE_LONG_ARMS") {
            self.arms(&arms, prompt);
            return;
        }
        let passes = Passes::for_prompt(&self.stack, prompt, self.plan.max_new);
        for pass in 0..self.repeat {
            self.pass(prompt, pass, &passes);
        }
    }
}
pub(super) fn run() {
    let _ = dbg_el();
    assert!(
        env::var("LELEKA_ORIGINAL_SERVE_LONG_SMOKE").is_ok_and(|value| value == "yes"),
        "explicit long-context serve smoke opt-in required"
    );
    let plan = Plan::from_env();
    let pinned = open_pinned(false);
    let budget_gib = number("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 28);
    with_context(budget_gib, |context| {
        let prompts = build_prompts(&pinned.tokenizer, &plan);
        let config = long_config(&plan);
        let repeat = number("LELEKA_ORIGINAL_SERVE_LONG_REPEAT", 1).max(1);
        let stack = open_stack(&pinned.binding, context, config);
        let mut long = Long { stack, tokenizer: &pinned.tokenizer, eos: pinned.eos, plan: &plan, repeat };
        for prompt in &prompts {
            long.prompt(prompt);
        }
        long.stack.close().expect("stack cleanup failed");
    });
}

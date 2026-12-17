//! The conversation cache on the real model: the resume smoke, and the requests, the timing and the chunk
//! comparison the coverage smoke shares.
use super::{
    OriginalServeStack, PROMPT, PathBuf, ServeError, StackConfig, Tokenizer, dbg_el, env, env_or, open_pinned,
    open_stack, optin, request, with_context,
};

/// What one request of the conversation smokes returned.
pub(super) struct Served {
    pub(super) tokens: Vec<i32>,
    pub(super) ttft: f64,
    pub(super) reused: usize,
    /// Where the conversation cache placed the request (with `LELEKA_CKPT_REREAD` it then read from 0).
    pub(super) resume: usize,
}

/// The clock, the committed rounds and the cancel probes of one request.
struct Watch {
    started: std::time::Instant,
    first: std::cell::Cell<Option<f64>>,
    rounds: std::cell::Cell<usize>,
    probes: std::cell::Cell<usize>,
}
impl Watch {
    fn new() -> Watch {
        Watch {
            started: std::time::Instant::now(),
            first: std::cell::Cell::new(None),
            rounds: std::cell::Cell::new(0),
            probes: std::cell::Cell::new(0),
        }
    }
    fn on_round(&self) {
        if self.first.get().is_none() {
            self.first.set(Some(self.started.elapsed().as_secs_f64() * 1e3));
        }
        self.rounds.set(self.rounds.get() + 1);
    }
    fn should_cancel(&self, cancel_rounds: Option<usize>, cancel_probes: Option<usize>) -> bool {
        self.probes.set(self.probes.get() + 1);
        cancel_rounds.is_some_and(|n| self.rounds.get() >= n) || cancel_probes.is_some_and(|n| self.probes.get() >= n)
    }
}

/// The request `serve_once` serves: the prompt, the token budget, an optional sampler and the EOS token.
#[derive(Clone, Copy)]
pub(super) struct PromptRequest<'a> {
    pub(super) prompt: &'a [u32],
    pub(super) max_new: usize,
    pub(super) sampler: Option<&'a leleka_sampler_ref::SamplerParams>,
    pub(super) eos: u32,
}

/// When a request is cancelled: after `rounds` committed rounds, or after `probes` calls of the cancel flag, which
/// the prefill polls before and during every chunk.
#[derive(Clone, Copy, Default)]
pub(super) struct CancelAfter {
    pub(super) rounds: Option<usize>,
    pub(super) probes: Option<usize>,
}

/// One request with an optional sampler and cancellation.
pub(super) fn serve_once(
    stack: &mut OriginalServeStack<'_, '_>,
    ask: PromptRequest<'_>,
    cancel: CancelAfter,
) -> Result<Served, ServeError> {
    let PromptRequest { prompt, max_new, sampler, eos } = ask;
    let CancelAfter { rounds: cancel_rounds, probes: cancel_probes } = cancel;
    let watch = Watch::new();
    let mut tokens = Vec::new();
    let result = stack.serve(
        &request(prompt, max_new, sampler, eos),
        &mut |round| {
            watch.on_round();
            tokens.extend_from_slice(round);
            Ok(())
        },
        &mut || watch.should_cancel(cancel_rounds, cancel_probes),
    );
    result.map(|outcome| {
        assert_eq!(outcome.produced, tokens.len());
        Served {
            tokens,
            ttft: watch.first.get().unwrap_or(f64::NAN),
            reused: stack.reused_tokens(),
            resume: stack.resume_point(),
        }
    })
}

/// Whether a request read from `read_from` (a restore, or `LELEKA_CKPT_REREAD`'s re-read from 0 up to
/// `reread_to`) cuts its prompt into the same batched chunks as the same request read from 0 with the cache on,
/// from `read_from` on. Only then must the two produce the same tokens: the batched prefill's arithmetic depends
/// on how the prompt is split (a root boundary is only cut when reading from 0, a resume point is a boundary the
/// full read does not have), so different chunks may flip a near tie, with or without the cache.
pub(super) fn same_chunks(prompt: &[u32], resume: usize, reread_to: Option<usize>, every: usize, cache: bool) -> bool {
    use crate::backend::original_prompt::{PlanLimits, PromptOptions, PromptPath, PromptPlan, ResumePoint};
    let options = PromptOptions { short_read: 64, force_batched: true, ..PromptOptions::original_mode17(16_384) };
    let options = if cache {
        crate::qwen_forward::original_serve_stack::ConversationConfig {
            prompt_cache_every: every,
            ..crate::qwen_forward::original_serve_stack::ConversationConfig::original_from_environment()
        }
        .plan_options(options)
    } else {
        PromptOptions { prompt_cache: false, turn_token: None, root_min: 0, ..options }
    };
    let capacity = env_or("LELEKA_ORIGINAL_SERVE_CAPACITY", 1024);
    let cuts = |resume: usize, reread_to: Option<usize>| -> Vec<(usize, usize)> {
        PromptPlan::new(prompt, ResumePoint { resume, reread_to }, None, PlanLimits::new(options, capacity))
            .map(|plan| plan.filter(|a| a.path != PromptPath::FinalSeed).map(|a| (a.first, a.count)).collect())
            .unwrap_or_default()
    };
    let full = cuts(0, None);
    let read = cuts(resume, reread_to);
    let from = read.first().map_or(prompt.len(), |a| a.0);
    full.iter().filter(|a| a.0 >= from).copied().collect::<Vec<_>>() == read
        && full.iter().all(|a| a.0 >= from || a.0 + a.1 <= from)
}

/// One greedy request; returns (tokens, time to the first committed round in ms, total ms, reused tokens).
fn timed(
    stack: &mut OriginalServeStack<'_, '_>,
    prompt: &[u32],
    max_new: usize,
    eos: u32,
) -> (Vec<i32>, f64, f64, usize) {
    let started = std::time::Instant::now();
    let mut first: Option<f64> = None;
    let mut tokens = Vec::new();
    let outcome = stack
        .serve(
            &request(prompt, max_new, None, eos),
            &mut |round| {
                first.get_or_insert_with(|| started.elapsed().as_secs_f64() * 1e3);
                tokens.extend_from_slice(round);
                Ok(())
            },
            &mut || false,
        )
        .unwrap_or_else(|e| {
            eprintln!("CONV FAILED n={} error={e:?} health={:?}", prompt.len(), stack.health());
            panic!("conversation smoke request failed: {e:?}")
        });
    assert_eq!(outcome.produced, tokens.len());
    (tokens, first.unwrap_or(f64::NAN), started.elapsed().as_secs_f64() * 1e3, stack.reused_tokens())
}

/// The chat requests of the resume smoke on one stack.
struct Resume<'a, 'ctx> {
    stack: OriginalServeStack<'a, 'ctx>,
    tokenizer: &'a Tokenizer,
    eos: u32,
    cache: bool,
    max_new: usize,
}
impl Resume<'_, '_> {
    /// 0. the first request after open is ONE token (the streamed-KV resolver was never initialised)
    fn one_token(&mut self) {
        let turn = self.tokenizer.encode("<|im_start|>", true).expect("turn token");
        assert_eq!(turn, [248_045], "<|im_start|> is the --turn-token");
        let (one, one_ttft, _, _) = timed(&mut self.stack, &turn, 4, self.eos);
        eprintln!("CONV one-token prompt ok: {} tokens, ttft {one_ttft:.1} ms", one.len());
    }
    /// 1. a chat request with a long system prompt; returns the prompt and the reply
    fn first_chat(&mut self, system: &str) -> (Vec<u32>, Vec<i32>) {
        let first_text = format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nName three \
             more European capitals.<|im_end|>\n<|im_start|>assistant\n"
        );
        let first = self.tokenizer.encode(&first_text, true).expect("first prompt tokenization failed");
        let (reply, ttft_a, total_a, reused_a) = timed(&mut self.stack, &first, self.max_new, self.eos);
        eprintln!("CONV A n={} reused={reused_a} ttft={ttft_a:.1}ms total={total_a:.1}ms out={reply:?}", first.len());
        (first, reply)
    }
    /// 2. the next turn: the first prompt, the reply, a new user turn; returns the prompt, the tokens and the TTFT
    fn second_turn(&mut self, first: &[u32], reply: &[i32]) -> (Vec<u32>, Vec<i32>, f64) {
        let eos = self.eos;
        let mut second = first.to_vec();
        second.extend(reply.iter().map(|&t| t as u32).filter(|&t| t != eos));
        let next_turn = "<|im_end|>\n<|im_start|>user\nAnd the capital of Spain?<|im_end|>\n<|im_start|>assistant\n";
        second.extend(self.tokenizer.encode(next_turn, true).expect("second turn"));
        let (cached, ttft_b, total_b, reused_b) = timed(&mut self.stack, &second, self.max_new, eos);
        eprintln!(
            "CONV B(cache) n={} reused={reused_b} ttft={ttft_b:.1}ms total={total_b:.1}ms out={cached:?}",
            second.len()
        );
        if self.cache {
            assert!(
                reused_b > 0 || env::var_os("LELEKA_CKPT_REREAD").is_some(),
                "the second turn must resume from a checkpoint"
            );
        } else {
            assert_eq!(reused_b, 0, "nothing is reused with the cache off");
        }
        assert_eq!(self.stack.health(), None);
        (second, cached, ttft_b)
    }
    /// 3. the same second request read from the empty prompt
    fn full_read(&mut self, second: &[u32], cached: &[i32], ttft_b: f64) -> Vec<i32> {
        self.stack.forget_conversation();
        let (full, ttft_f, total_f, reused_f) = timed(&mut self.stack, second, self.max_new, self.eos);
        eprintln!(
            "CONV B(full)  n={} reused={reused_f} ttft={ttft_f:.1}ms total={total_f:.1}ms out={full:?}",
            second.len()
        );
        assert_eq!(reused_f, 0);
        eprintln!("CONV greedy equal: {}  ttft cache/full: {ttft_b:.1}/{ttft_f:.1} ms", cached == full);
        full
    }
    /// 4. a new chat with the same system prompt resumes from the root checkpoint taken by step 3
    fn root_resume(&mut self, system: &str) {
        let other_text = format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nWhat is the capital of \
             Poland?<|im_end|>\n<|im_start|>assistant\n"
        );
        let other = self.tokenizer.encode(&other_text, true).expect("other prompt");
        let (other_out, ttft_o, _, reused_o) = timed(&mut self.stack, &other, self.max_new.min(16), self.eos);
        eprintln!("CONV C(root) n={} reused={reused_o} ttft={ttft_o:.1}ms out={other_out:?}", other.len());
        assert_eq!(self.stack.health(), None);
    }
}
fn resume_config(cache: bool) -> StackConfig {
    let mut config = StackConfig::new(8192, &crate::settings::Settings::from_environment());
    config.capacity = env_or("LELEKA_ORIGINAL_SERVE_CAPACITY", 1024);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.conversation = cache.then(crate::qwen_forward::original_serve_stack::ConversationConfig::original);
    config
}
pub(super) fn run_resume() {
    let _ = dbg_el();
    optin();
    let pinned = open_pinned(false);
    let budget_gib: usize = env_or("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 28);
    let (cached, full) = with_context(budget_gib, |context| {
        let cache = env::var("LELEKA_CONVERSATION_CACHE").map_or(true, |v| v != "off");
        let config = resume_config(cache);
        eprintln!("CONV cache={}", if cache { "on" } else { "off" });
        let stack = open_stack(&pinned.binding, context, config);
        let max_new: usize = env_or("LELEKA_CONVERSATION_MAX_NEW", 48);
        let repeat: usize = env_or("LELEKA_CONVERSATION_SYSTEM_REPEAT", 120);
        let mut resume = Resume { stack, tokenizer: &pinned.tokenizer, eos: pinned.eos, cache, max_new };
        resume.one_token();
        let system = format!("{PROMPT} ").repeat(repeat);
        let (first, reply) = resume.first_chat(&system);
        let (second, cached, ttft_b) = resume.second_turn(&first, &reply);
        let full = resume.full_read(&second, &cached, ttft_b);
        resume.root_resume(&system);
        resume.stack.close().expect("stack cleanup failed");
        (cached, full)
    });
    assert_eq!(cached, full, "a resumed request must produce the tokens of a full read");
}

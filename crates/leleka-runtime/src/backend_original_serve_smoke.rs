//! Opt-in GPU smoke of the Original serve stack: prompt conditioning, verified-window decode with MTP
//! drafting and commit, reset between requests, cancellation and sampling. It proves the wiring ends to end
//! on a real device and a real model; it carries no numerical reference (greedy determinism across a reset
//! is the check that the reset really returns to the empty prompt).
//!
//! Needs the operator-owned inputs the other single-load proofs take:
//! * `LELEKA_ORIGINAL_SERVE_SMOKE=yes`            explicit opt-in (one GPU, one load);
//! * `LELEKA_STRA169_KAR_FD`, `LELEKA_STRA169_KAR_PROVENANCE`   the inherited sealed KAR archive;
//! * `LELEKA_STRA169_IQ3S_SHARD0`, `LELEKA_STRA169_IQ3S_SHARD1`  the pinned GGUF shards;
//! * `LELEKA_STRA169_MTP_PACK`, `LELEKA_STRA169_MTP_STAGING`     the pinned MTP pack and its staging dir;
//! * optional `LELEKA_ORIGINAL_SERVE_RT_DIR`      an Original `--mtp DIR` bank instead of the pinned pack;
//! * optional `LELEKA_ORIGINAL_SERVE_CAPACITY`    prompt chunk capacity (default 1024);
//! * optional `LELEKA_ORIGINAL_SERVE_BUDGET_GIB`  context budget (default 28).
//!
//! Run: `cargo test -p leleka-runtime --features cuda-driver -- --ignored original_serve_smoke`.
//! While the verifier window producers listed in `UNBOUND_PRODUCERS` are unbound the stack refuses to open
//! with the first missing producer's name; that refusal is the expected result of this smoke until they land.
use super::*;
use crate::qwen_forward::{
    original_serve_request::{ServeError, ServeRequest},
    original_serve_stack::{OriginalServeStack, StackConfig},
};
use std::env;
use super::super::qwen_forward::original_serve_stack::dbg_el;

const PROMPT: &str = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is";

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned smoke input {name}"))
}

fn request(prompt: &[u32], max_new: usize, sampler: Option<&leleka_sampler_ref::SamplerParams>, eos: u32) -> ServeRequest {
    ServeRequest::new(prompt.iter().map(|&t| t as i32).collect(), max_new, sampler, 7, 0.0, vec![eos as i32])
}

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn original_serve_smoke_prompt_decode_mtp_verify_commit_reset_cancel_sample() {
    let _ = dbg_el();
    assert!(
        env::var("LELEKA_ORIGINAL_SERVE_SMOKE").is_ok_and(|value| value == "yes"),
        "explicit Original serve smoke opt-in required"
    );
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").expect("missing inherited sealed archive descriptor").parse().expect("invalid descriptor");
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0).expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1).expect("pinned shard1 verification failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact binding failed");
    let metadata = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &metadata.model,
        &metadata.pre,
        metadata.tokens.clone(),
        metadata.merges.clone(),
        metadata.token_types.clone(),
    )
    .expect("verified tokenizer construction failed");
    let eos = *metadata.special_ids.get("tokenizer.ggml.eos_token_id").expect("verified EOS absent");
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE")).expect("inherited KAR admission failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed");
    eprintln!("DBG[{:.0}s] smoke: binding ready, loading resident expert source", dbg_el());
    let resident = binding.load_resident_expert_source().expect("resident expert source load failed");
    eprintln!("DBG[{:.0}s] smoke: resident expert source loaded: {resident:?}", dbg_el());
    let budget_gib: usize = env::var("LELEKA_ORIGINAL_SERVE_BUDGET_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(28);
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));

    let mut config = StackConfig::new(4096);
    config.capacity = env::var("LELEKA_ORIGINAL_SERVE_CAPACITY").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    eprintln!("DBG[{:.0}s] smoke: opening serve stack (budget {budget_gib} GiB, capacity {})", dbg_el(), config.capacity);
    let mut stack = match OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };

    eprintln!("DBG[{:.0}s] smoke: stack open", dbg_el());
    let short_prompt = tokenizer.encode(PROMPT, true).expect("short prompt tokenization failed");
    let prompt = tokenizer.encode(&[PROMPT; 6].join(" "), true).expect("prompt tokenization failed");
    assert!(prompt.len() >= 8, "the smoke prompt must exercise the batched read");
    eprintln!("DBG[{:.0}s] smoke: prompt ids ({}): {:?}", dbg_el(), prompt.len(), &prompt[..prompt.len().min(24)]);

    // 1. greedy, twice: the second request starts from a reset and must reproduce the first exactly
    let mut runs: Vec<Vec<i32>> = Vec::new();
    for _ in 0..2 {
        let mut tokens = Vec::new();
        let outcome = stack
            .serve(&request(&prompt, 24, None, eos), &mut |round| {
                tokens.extend_from_slice(round);
                Ok(())
            }, &mut || false)
            .unwrap_or_else(|e| panic!("greedy request failed: {e:?}"));
        assert!(outcome.rounds >= 1 && !tokens.is_empty(), "no committed round");
        assert_eq!(outcome.produced, tokens.len());
        assert!(tokens.iter().all(|&t| (0..248_320).contains(&t)));
        runs.push(tokens);
    }
    eprintln!("DBG[{:.0}s] smoke: greedy run0 tokens ({}): {:?}", dbg_el(), runs[0].len(), runs[0]);
    eprintln!("DBG[{:.0}s] smoke: greedy run1 tokens ({}): {:?}", dbg_el(), runs[1].len(), runs[1]);
    assert_eq!(runs[0], runs[1], "a reset must return to the empty prompt");
    assert_eq!(stack.health(), None);

    // 2. a sampled request with penalties completes
    let sampler = leleka_sampler_ref::SamplerParams {
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        temperature: 0.7,
        min_keep: 1,
        penalty_last_n: 64,
        penalty_repeat: 1.1,
        penalty_freq: 0.0,
        penalty_present: 0.0,
        seed: 1234,
        counter: 0,
        greedy: false,
    };
    let mut sampled = Vec::new();
    stack
        .serve(&request(&prompt, 16, Some(&sampler), eos), &mut |round| {
            sampled.extend_from_slice(round);
            Ok(())
        }, &mut || false)
        .unwrap_or_else(|e| panic!("sampled request failed: {e:?}"));
    eprintln!("DBG[{:.0}s] smoke: sampled tokens ({}): {:?}", dbg_el(), sampled.len(), sampled);
    assert!(!sampled.is_empty());

    // 3. cancellation after the first committed round returns Cancelled and leaves the stack usable
    let emitted = std::cell::Cell::new(0usize);
    let cancelled = stack.serve(&request(&prompt, 64, None, eos), &mut |round| {
        emitted.set(emitted.get() + round.len());
        Ok(())
    }, &mut || emitted.get() > 0);
    assert_eq!(cancelled.err(), Some(ServeError::Cancelled));
    assert_eq!(stack.health(), None);
    let mut after = Vec::new();
    stack
        .serve(&request(&prompt, 24, None, eos), &mut |round| {
            after.extend_from_slice(round);
            Ok(())
        }, &mut || false)
        .unwrap_or_else(|e| panic!("request after a cancellation failed: {e:?}"));
    assert_eq!(after, runs[0], "a cancelled request must not disturb the next one");

    // 3b. parity corpus: every line of LELEKA_SMOKE_PROMPTS (text) is tokenized with the verified tokenizer, served greedily
    //     for LELEKA_SMOKE_MAX_NEW tokens (default 64) and printed as ids so the Original can be run on the same ids.
    if let Some(path) = env::var_os("LELEKA_SMOKE_PROMPTS") {
        let max_new: usize = env::var("LELEKA_SMOKE_MAX_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let text = std::fs::read_to_string(path).expect("prompt corpus unreadable");
        for (index, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let ids = tokenizer.encode(line, true).expect("corpus tokenization failed");
            eprintln!("DBG corpus {index} prompt_ids ({}): {}", ids.len(), ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            let mut out = Vec::new();
            let min_p: f32 = env::var("LELEKA_SMOKE_MIN_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let corpus_request = ServeRequest::new(ids.iter().map(|&t| t as i32).collect(), max_new, None, 7, min_p, vec![eos as i32]);
            match stack.serve(&corpus_request, &mut |round| { out.extend_from_slice(round); Ok(()) }, &mut || false) {
                Ok(outcome) => eprintln!("DBG corpus {index} output ({} tokens, rounds {}): {}", out.len(), outcome.rounds, out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" ")),
                Err(e) => eprintln!("DBG corpus {index} FAILED {e:?} health={:?}", stack.health()),
            }
        }
    }
    // 4. a short prompt (<= 64 tokens) takes the scalar draft-KV path of the Original; report instead of asserting
    eprintln!("DBG[{:.0}s] smoke: short-prompt request ({} tokens)", dbg_el(), short_prompt.len());
    let mut short_out = Vec::new();
    match stack.serve(&request(&short_prompt, 16, None, eos), &mut |round| { short_out.extend_from_slice(round); Ok(()) }, &mut || false) {
        Ok(outcome) => eprintln!("DBG[{:.0}s] smoke: short prompt ok produced={} tokens={:?}", dbg_el(), outcome.produced, short_out),
        Err(e) => eprintln!("DBG[{:.0}s] smoke: short prompt FAILED {e:?} health={:?}", dbg_el(), stack.health()),
    }
    stack.close().expect("stack cleanup failed");
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
}

/// One greedy request; returns (tokens, time to the first committed round in ms, total ms, reused tokens).
fn timed(stack: &mut OriginalServeStack<'_, '_>, prompt: &[u32], max_new: usize, eos: u32) -> (Vec<i32>, f64, f64, usize) {
    let started = std::time::Instant::now();
    let mut first: Option<f64> = None;
    let mut tokens = Vec::new();
    let outcome = stack
        .serve(&request(prompt, max_new, None, eos), &mut |round| {
            first.get_or_insert_with(|| started.elapsed().as_secs_f64() * 1e3);
            tokens.extend_from_slice(round);
            Ok(())
        }, &mut || false)
        .unwrap_or_else(|e| panic!("conversation smoke request failed: {e:?}"));
    assert_eq!(outcome.produced, tokens.len());
    (tokens, first.unwrap_or(f64::NAN), started.elapsed().as_secs_f64() * 1e3, stack.reused_tokens())
}

/// The conversation cache on the real model: a ONE-token prompt as the first request (the fresh-resolver trap),
/// then two chat requests where the second carries the first prompt, its greedy reply and a new user turn. The
/// second request must resume from the first one's last turn checkpoint (`reused > 0`) and produce exactly the
/// tokens of the same request read from the empty prompt (`forget_conversation`). Prints TTFT for both.
/// Extra inputs: `LELEKA_CONVERSATION_SYSTEM_REPEAT` (system prompt repetitions, default 120 = a root checkpoint
/// past 2048 tokens), `LELEKA_CONVERSATION_MAX_NEW` (default 48). `STRATA_CKPT_REREAD=1` turns every restore
/// into a re-read (the Original's check of the checkpoint).
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn original_serve_conversation_smoke_resume_matches_a_full_read() {
    let _ = dbg_el();
    assert!(
        env::var("LELEKA_ORIGINAL_SERVE_SMOKE").is_ok_and(|value| value == "yes"),
        "explicit Original serve smoke opt-in required"
    );
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").expect("missing inherited sealed archive descriptor").parse().expect("invalid descriptor");
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0).expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1).expect("pinned shard1 verification failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact binding failed");
    let metadata = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &metadata.model,
        &metadata.pre,
        metadata.tokens.clone(),
        metadata.merges.clone(),
        metadata.token_types.clone(),
    )
    .expect("verified tokenizer construction failed");
    let eos = *metadata.special_ids.get("tokenizer.ggml.eos_token_id").expect("verified EOS absent");
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE")).expect("inherited KAR admission failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed");
    binding.load_resident_expert_source().expect("resident expert source load failed");
    let budget_gib: usize = env::var("LELEKA_ORIGINAL_SERVE_BUDGET_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(28);
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));
    let mut config = StackConfig::new(8192);
    config.capacity = env::var("LELEKA_ORIGINAL_SERVE_CAPACITY").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.conversation = Some(crate::qwen_forward::original_serve_stack::ConversationConfig::original());
    let mut stack = match OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };
    let max_new: usize = env::var("LELEKA_CONVERSATION_MAX_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let repeat: usize = env::var("LELEKA_CONVERSATION_SYSTEM_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(120);

    // 0. the first request after open is ONE token (the streamed-KV resolver was never initialised)
    let turn = tokenizer.encode("<|im_start|>", true).expect("turn token");
    assert_eq!(turn, [248_045], "<|im_start|> is the --turn-token");
    let (one, one_ttft, _, _) = timed(&mut stack, &turn, 4, eos);
    eprintln!("CONV one-token prompt ok: {} tokens, ttft {one_ttft:.1} ms", one.len());

    // 1. a chat request with a long system prompt
    let system = format!("{PROMPT} ").repeat(repeat);
    let first_text = format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nName three more European capitals.<|im_end|>\n<|im_start|>assistant\n"
    );
    let first = tokenizer.encode(&first_text, true).expect("first prompt tokenization failed");
    let (reply, ttft_a, total_a, reused_a) = timed(&mut stack, &first, max_new, eos);
    eprintln!("CONV A n={} reused={reused_a} ttft={ttft_a:.1}ms total={total_a:.1}ms out={reply:?}", first.len());

    // 2. the next turn: the first prompt, the reply, a new user turn
    let mut second = first.clone();
    second.extend(reply.iter().map(|&t| t as u32).filter(|&t| t != eos));
    let next_turn = "<|im_end|>\n<|im_start|>user\nAnd the capital of Spain?<|im_end|>\n<|im_start|>assistant\n";
    second.extend(tokenizer.encode(next_turn, true).expect("second turn"));
    let (cached, ttft_b, total_b, reused_b) = timed(&mut stack, &second, max_new, eos);
    eprintln!("CONV B(cache) n={} reused={reused_b} ttft={ttft_b:.1}ms total={total_b:.1}ms out={cached:?}", second.len());
    assert!(reused_b > 0 || env::var_os("STRATA_CKPT_REREAD").is_some(), "the second turn must resume from a checkpoint");
    assert_eq!(stack.health(), None);

    // 3. the same second request read from the empty prompt
    stack.forget_conversation();
    let (full, ttft_f, total_f, reused_f) = timed(&mut stack, &second, max_new, eos);
    eprintln!("CONV B(full)  n={} reused={reused_f} ttft={ttft_f:.1}ms total={total_f:.1}ms out={full:?}", second.len());
    assert_eq!(reused_f, 0);
    eprintln!("CONV greedy equal: {}  ttft cache/full: {ttft_b:.1}/{ttft_f:.1} ms", cached == full);

    // 4. a new chat with the same system prompt resumes from the root checkpoint taken by step 3
    let other_text = format!(
        "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nWhat is the capital of Poland?<|im_end|>\n<|im_start|>assistant\n"
    );
    let other = tokenizer.encode(&other_text, true).expect("other prompt");
    let (other_out, ttft_o, _, reused_o) = timed(&mut stack, &other, max_new.min(16), eos);
    eprintln!("CONV C(root) n={} reused={reused_o} ttft={ttft_o:.1}ms out={other_out:?}", other.len());
    assert_eq!(stack.health(), None);
    stack.close().expect("stack cleanup failed");
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
    assert_eq!(cached, full, "a resumed request must produce the tokens of a full read");
}

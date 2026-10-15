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
    eprintln!("DBG smoke: binding ready, loading resident expert source");
    let resident = binding.load_resident_expert_source().expect("resident expert source load failed");
    eprintln!("DBG smoke: resident expert source loaded: {resident:?}");
    let budget_gib: usize = env::var("LELEKA_ORIGINAL_SERVE_BUDGET_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(28);
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));

    let mut config = StackConfig::new(4096);
    config.capacity = env::var("LELEKA_ORIGINAL_SERVE_CAPACITY").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    eprintln!("DBG smoke: opening serve stack (budget {budget_gib} GiB, capacity {})", config.capacity);
    let mut stack = match OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };

    eprintln!("DBG smoke: stack open");
    let prompt = tokenizer.encode(PROMPT, true).expect("prompt tokenization failed");
    assert!(prompt.len() >= 8, "the smoke prompt must exercise the batched read");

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

    stack.close().expect("stack cleanup failed");
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
}

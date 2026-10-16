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
//! * optional `LELEKA_ORIGINAL_SERVE_BUDGET_GIB`  context budget (default 28);
//! * optional VRAM expert tier (`ExpertTierConfig::from_environment`): `LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS`
//!   (`auto` | N), `LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE` (STRP profile), `LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER`
//!   (`yes`), `LELEKA_ORIGINAL_SERVE_PCIE_FRAC`, `LELEKA_ORIGINAL_SERVE_ADAPT_EVERY` / `_ADAPT_SWAPS`,
//!   `LELEKA_ORIGINAL_SERVE_VRAM_RESERVE_MIB` / `_DECODE_RESERVE_MIB`, `LELEKA_ORIGINAL_SERVE_PREFILL_BORROW` (`no`).
//!   With the tier on, greedy outputs may differ from a tier-off run (GPU experts round differently); the
//!   reset determinism checks still hold within one configuration.
//!
//! Every request prints `DBG timing ...`: prompt ms, decode ms, produced tokens and decode tok/s (wall clock,
//! including the per-request verifier assembly), plus the tier's hit/miss counters when it is on.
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

fn report_timing(stack: &OriginalServeStack<'_, '_>, label: &str, produced: usize) {
    let (prompt_ms, decode_ms) = stack.last_timing();
    let rate = if decode_ms > 0.0 { produced as f64 * 1e3 / decode_ms } else { 0.0 };
    eprintln!("DBG timing {label}: prompt {prompt_ms:.1} ms, decode {decode_ms:.1} ms, produced {produced}, decode {rate:.2} tok/s");
    if let Some(stats) = stack.expert_tier_stats() {
        eprintln!("DBG timing {label}: {}", stats.describe());
    }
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
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    eprintln!("DBG smoke: expert tier {:?}", config.expert_tier);
    // With the tier on, adaptive swaps move experts between the GPU and the CPU between requests and the two
    // round differently, so a repeated greedy request may legitimately differ: reported, not asserted.
    let tier_on = config.expert_tier.enabled();
    let same = |label: &str, a: &[i32], b: &[i32]| {
        if tier_on {
            let first = a.iter().zip(b).position(|(x, y)| x != y);
            eprintln!("DBG smoke: {label}: {} (expert tier on: residency changes between requests)", match first {
                None if a.len() == b.len() => "identical".to_owned(),
                None => format!("lengths {} vs {}", a.len(), b.len()),
                Some(i) => format!("first difference at token {i}"),
            });
        } else {
            assert_eq!(a, b, "{label}");
        }
    };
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
        report_timing(&stack, "greedy", tokens.len());
        runs.push(tokens);
    }
    eprintln!("DBG[{:.0}s] smoke: greedy run0 tokens ({}): {:?}", dbg_el(), runs[0].len(), runs[0]);
    eprintln!("DBG[{:.0}s] smoke: greedy run1 tokens ({}): {:?}", dbg_el(), runs[1].len(), runs[1]);
    same("a reset must return to the empty prompt", &runs[0], &runs[1]);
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
    same("a cancelled request must not disturb the next one", &after, &runs[0]);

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
                Ok(outcome) => {
                    eprintln!("DBG corpus {index} output ({} tokens, rounds {}): {}", out.len(), outcome.rounds, out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
                    report_timing(&stack, &format!("corpus {index}"), out.len());
                }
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

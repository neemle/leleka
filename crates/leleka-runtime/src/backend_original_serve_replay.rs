//! Offline replay of captured agent traffic (`LELEKA_CAPTURE_DIR` of `leleka-inference`): every recorded prompt is served in
//! order on one stack, greedy, with the recorded output length as the budget, so decode tuning (window width, draft floor,
//! expert tier, caches) is measured on the real shape of an agent session without a client. It reports per request the
//! re-prefilled tokens, TTFT, decode tokens / ms, rounds, tokens per round and how far the greedy output agrees with the
//! recording, and for the whole run the weighted decode tok/s (total tokens / total decode time) and tokens per round.
//!
//! * `LELEKA_ORIGINAL_SERVE_REPLAY=yes`   explicit opt-in, plus the model inputs of `backend_original_serve_smoke.rs`;
//! * `LELEKA_REPLAY_DIR`                  capture directory (`req-NNNNNN.json`, replayed in file-name order);
//! * optional `LELEKA_REPLAY_FIRST` / `LELEKA_REPLAY_COUNT`  window of requests (default all);
//! * optional `LELEKA_REPLAY_SPEC_MIN_P` (0 = the shipped default), `LELEKA_REPLAY_CAPACITY` (2048),
//!   `LELEKA_REPLAY_MAX_CONTEXT` (262144), `LELEKA_REPLAY_PREFIX_MIB` (`auto` | MiB: the prefix cache instead of the
//!   conversation cache), `LELEKA_ORIGINAL_SERVE_BUDGET_GIB` (24) and the VRAM expert tier environment of the smoke.
//!
//! * `LELEKA_REPLAY_REPS` (default 1) passes over the selected requests; with `LELEKA_SPEC_ARMS` (window policies, see
//!   `OriginalServeSettings::arms_from_environment`) a warm-up pass runs first (arm 0, labelled `warm`, to be discarded)
//!   and then `REPS x arms` passes, pass q of repetition r served by arm (q + r) mod arms, so every arm meets every
//!   cache state; each pass prints `REPLAY PASS`;
//! * `LELEKA_REPLAY_FORCE=1`  teacher forcing (`quality_force`): every arm decodes exactly the recorded text, so arms do
//!   identical work and differ only in how they speculate (acceptance is measured against the recording).
//!
//! A recorded request with non-greedy sampling is replayed greedily (said in the output). Captures are private data
//! (the user's conversation) and stay out of Git.
//!
//! Run (inside a holder job): `<test binary> --ignored --nocapture original_serve_replay_smoke`.
use super::*;
use crate::qwen_forward::{
    original_serve_request::ServeRequest,
    original_serve_stack::{OriginalServeStack, PrefixBudget, PrefixConfig, StackConfig},
};
use std::env;
use super::super::qwen_forward::original_serve_stack::dbg_el;

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned input {name}"))
}

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; replay of captured agent traffic"]
fn original_serve_replay_smoke() {
    let _ = dbg_el();
    assert!(env::var("LELEKA_ORIGINAL_SERVE_REPLAY").is_ok_and(|v| v == "yes"), "explicit replay opt-in required");
    let number = |name: &str, default: usize| -> usize {
        env::var(name).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a count"))).unwrap_or(default)
    };
    let dir = required_path("LELEKA_REPLAY_DIR");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("capture directory unreadable")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("req-") && n.ends_with(".json")))
        .collect();
    files.sort();
    let files: Vec<PathBuf> = files.into_iter().skip(number("LELEKA_REPLAY_FIRST", 0)).take(number("LELEKA_REPLAY_COUNT", usize::MAX)).collect();
    assert!(!files.is_empty(), "no captured requests selected");
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD").expect("missing inherited sealed archive descriptor").parse().expect("invalid descriptor");
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0).expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1).expect("pinned shard1 verification failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact binding failed");
    let eos = *artifact.tokenizer().special_ids.get("tokenizer.ggml.eos_token_id").expect("verified EOS absent");
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE")).expect("inherited KAR admission failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed");
    binding.load_resident_expert_source().expect("resident expert source load failed");
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(number("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 24) << 30).expect("bounded Context unavailable"));
    let mut config = StackConfig::new(number("LELEKA_REPLAY_MAX_CONTEXT", 262_144) as i64);
    config.capacity = number("LELEKA_REPLAY_CAPACITY", 2048);
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    if let Ok(mib) = env::var("LELEKA_REPLAY_PREFIX_MIB") {
        config.prefix = Some(PrefixConfig {
            budget: if mib == "auto" { PrefixBudget::Auto } else { PrefixBudget::Bytes(mib.parse::<u64>().expect("LELEKA_REPLAY_PREFIX_MIB: auto or MiB") << 20) },
            ..PrefixConfig::auto()
        });
    }
    let min_p: f32 = env::var("LELEKA_REPLAY_SPEC_MIN_P").ok().map(|v| v.parse().expect("LELEKA_REPLAY_SPEC_MIN_P")).unwrap_or(0.0);
    eprintln!(
        "REPLAY config: {} requests from {:?}, capacity {}, spec_min_p {min_p}, prefix cache {}, tier {:?}",
        files.len(), dir, config.capacity, config.prefix.is_some(), config.expert_tier
    );
    let mut stack = match OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };
    let spec_arms = stack.spec_arms();
    let reps = number("LELEKA_REPLAY_REPS", 1).max(1);
    let force = env::var("LELEKA_REPLAY_FORCE").is_ok_and(|v| v == "1");
    // (label, arm) of every pass: a warm-up with arm 0, then reps x arms rotated per repetition
    let mut passes: Vec<(String, Option<String>)> = Vec::new();
    if spec_arms.is_empty() {
        passes.extend((0..reps).map(|r| (format!("p{r}"), None)));
    } else {
        passes.push(("warm".to_owned(), Some(spec_arms[0].clone())));
        for r in 0..reps {
            for q in 0..spec_arms.len() {
                passes.push((format!("r{r}"), Some(spec_arms[(q + r) % spec_arms.len()].clone())));
            }
        }
    }
    for (pass_no, (pass_label, arm)) in passes.iter().enumerate() {
    if let Some(arm) = arm {
        assert!(stack.select_spec_arm(arm), "unknown spec arm {arm}");
    }
    let (mut tokens, mut decode_ms, mut rounds_total, mut prefill_tokens, mut prefill_ms) = (0usize, 0f64, 0usize, 0usize, 0f64);
    for (n, file) in files.iter().enumerate() {
        let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(file).expect("capture unreadable")).expect("capture is not JSON");
        let ids = |key: &str| -> Vec<i32> { doc[key].as_array().expect("ids").iter().map(|v| v.as_i64().expect("id") as i32).collect() };
        let (prompt, recorded) = (ids("prompt_ids"), ids("generated_ids"));
        let max_new = recorded.len().clamp(1, doc["max_new"].as_u64().unwrap_or(4096) as usize);
        let greedy = doc["temperature_milli"].as_u64() == Some(0)
            && doc["repetition_penalty_micro"].as_u64().is_none_or(|v| v == 1_000_000 || v == 0);
        if !greedy {
            eprintln!("REPLAY #{n}: recorded sampling is not greedy; replayed greedily");
        }
        crate::qwen_forward::quality_force::set(force.then(|| prompt.iter().copied().chain(recorded.iter().copied()).collect()));
        let started = std::time::Instant::now();
        let mut first: Option<std::time::Duration> = None;
        let mut out: Vec<i32> = Vec::new();
        let served = stack.serve(
            &ServeRequest::new(prompt.clone(), max_new, None, 7, stack.spec_arm_min_p().unwrap_or(min_p), vec![eos as i32]),
            &mut |round| {
                if first.is_none() {
                    first = Some(started.elapsed());
                }
                out.extend_from_slice(round);
                Ok(())
            },
            &mut || false,
        );
        let total = started.elapsed();
        match served {
            Ok(outcome) => {
                let ttft = first.unwrap_or(total);
                let decode = (total - ttft).as_secs_f64() * 1e3;
                let agree = out.iter().zip(&recorded).take_while(|(a, b)| a == b).count();
                let reused = stack.reused_tokens();
                let (p_ms, d_ms) = stack.last_timing();
                eprintln!(
                    "REPLAY #{n} pass={pass_no} {pass_label} arm={} file={} prompt={} reused={reused} reprefill={} ttft_ms={:.1} produced={} rounds={} tok_per_round={:.2} decode_ms={decode:.1} decode_tok_s={:.1} engine_prompt_ms={p_ms:.1} engine_decode_ms={d_ms:.1} agree={agree}/{}",
                    stack.spec_arm(),
                    file.file_name().and_then(|f| f.to_str()).unwrap_or("?"),
                    prompt.len(),
                    prompt.len().saturating_sub(reused),
                    ttft.as_secs_f64() * 1e3,
                    out.len(),
                    outcome.rounds,
                    out.len() as f64 / outcome.rounds.max(1) as f64,
                    if decode > 0.0 { out.len().saturating_sub(1) as f64 * 1e3 / decode } else { 0.0 },
                    recorded.len()
                );
                tokens += out.len().saturating_sub(1);
                decode_ms += decode;
                rounds_total += outcome.rounds;
                prefill_tokens += prompt.len().saturating_sub(reused);
                prefill_ms += ttft.as_secs_f64() * 1e3;
                if let Some(stats) = stack.expert_tier_stats() {
                    eprintln!("REPLAY #{n} {}", stats.describe());
                }
            }
            Err(e) => eprintln!("REPLAY #{n} FAILED {e:?} health={:?}", stack.health()),
        }
    }
    crate::qwen_forward::quality_force::set(None);
    eprintln!(
        "REPLAY PASS {pass_no} {pass_label} arm={} requests={} weighted_decode_tok_s={:.2} (tokens {tokens} / decode {:.1} s) rounds={rounds_total} reprefilled_tokens={prefill_tokens} sum_ttft_s={:.1}",
        stack.spec_arm(),
        files.len(),
        if decode_ms > 0.0 { tokens as f64 * 1e3 / decode_ms } else { 0.0 },
        decode_ms / 1e3,
        prefill_ms / 1e3
    );
    }
    stack.close().expect("stack cleanup failed");
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
}

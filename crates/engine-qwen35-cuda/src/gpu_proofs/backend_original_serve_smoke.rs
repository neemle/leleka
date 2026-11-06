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
//! Run: `cargo test -p leleka-engine-qwen35-cuda --features cuda-driver -- --ignored original_serve_smoke`.
//! While the verifier window producers listed in `UNBOUND_PRODUCERS` are unbound the stack refuses to open
//! with the first missing producer's name; that refusal is the expected result of this smoke until they land.
use super::super::qwen_forward::original_serve_stack::dbg_el;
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

fn request(
    prompt: &[u32],
    max_new: usize,
    sampler: Option<&leleka_sampler_ref::SamplerParams>,
    eos: u32,
) -> ServeRequest {
    ServeRequest::new(
        prompt.iter().map(|&t| t as i32).collect(),
        max_new,
        sampler,
        7,
        0.0,
        crate::qwen_forward::original_serve_request::original_stop_tokens(eos),
    )
}

fn report_timing(stack: &OriginalServeStack<'_, '_>, label: &str, produced: usize) {
    let (prompt_ms, decode_ms) = stack.last_timing();
    let rate = if decode_ms > 0.0 { produced as f64 * 1e3 / decode_ms } else { 0.0 };
    eprintln!(
        "DBG timing {label}: prompt {prompt_ms:.1} ms, decode {decode_ms:.1} ms, produced {produced}, decode {rate:.2} tok/s"
    );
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
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid descriptor");
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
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
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited KAR admission failed");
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
    let budget_gib: usize =
        env::var("LELEKA_ORIGINAL_SERVE_BUDGET_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(28);
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));

    let mut config =
        StackConfig::new(env::var("LELEKA_SMOKE_MAX_CONTEXT").ok().and_then(|v| v.parse().ok()).unwrap_or(4096));
    config.capacity = env::var("LELEKA_ORIGINAL_SERVE_CAPACITY").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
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
    // With the tier on, adaptive swaps move experts between the GPU and the CPU between requests and the two
    // round differently, so a repeated greedy request may legitimately differ: reported, not asserted.
    let tier_on = config.expert_tier.enabled();
    let same = |label: &str, a: &[i32], b: &[i32]| {
        if tier_on {
            let first = a.iter().zip(b).position(|(x, y)| x != y);
            eprintln!(
                "DBG smoke: {label}: {} (expert tier on: residency changes between requests)",
                match first {
                    None if a.len() == b.len() => "identical".to_owned(),
                    None => format!("lengths {} vs {}", a.len(), b.len()),
                    Some(i) => format!("first difference at token {i}"),
                }
            );
        } else {
            assert_eq!(a, b, "{label}");
        }
    };
    eprintln!(
        "DBG[{:.0}s] smoke: opening serve stack (budget {budget_gib} GiB, capacity {})",
        dbg_el(),
        config.capacity
    );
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
            .serve(
                &request(&prompt, 24, None, eos),
                &mut |round| {
                    tokens.extend_from_slice(round);
                    Ok(())
                },
                &mut || false,
            )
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
        .serve(
            &request(&prompt, 16, Some(&sampler), eos),
            &mut |round| {
                sampled.extend_from_slice(round);
                Ok(())
            },
            &mut || false,
        )
        .unwrap_or_else(|e| panic!("sampled request failed: {e:?}"));
    eprintln!("DBG[{:.0}s] smoke: sampled tokens ({}): {:?}", dbg_el(), sampled.len(), sampled);
    assert!(!sampled.is_empty());

    // 3. cancellation after the first committed round returns Cancelled and leaves the stack usable
    let emitted = std::cell::Cell::new(0usize);
    let cancelled = stack.serve(
        &request(&prompt, 64, None, eos),
        &mut |round| {
            emitted.set(emitted.get() + round.len());
            Ok(())
        },
        &mut || emitted.get() > 0,
    );
    assert_eq!(cancelled.err(), Some(ServeError::Cancelled));
    assert_eq!(stack.health(), None);
    let mut after = Vec::new();
    stack
        .serve(
            &request(&prompt, 24, None, eos),
            &mut |round| {
                after.extend_from_slice(round);
                Ok(())
            },
            &mut || false,
        )
        .unwrap_or_else(|e| panic!("request after a cancellation failed: {e:?}"));
    same("a cancelled request must not disturb the next one", &after, &runs[0]);

    // 3b. parity corpus: every line of LELEKA_SMOKE_PROMPTS (text) is tokenized with the verified tokenizer, served greedily
    //     for LELEKA_SMOKE_MAX_NEW tokens (default 64) and printed as ids so the Original can be run on the same ids.
    if let Some(path) = env::var_os("LELEKA_SMOKE_PROMPTS") {
        let max_new: usize = env::var("LELEKA_SMOKE_MAX_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let text = std::fs::read_to_string(path).expect("prompt corpus unreadable");
        // LELEKA_SMOKE_REPEAT serves every prompt N times (default 1) so warm timings are visible next to the first request.
        let repeat: usize = env::var("LELEKA_SMOKE_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
        // LELEKA_SMOKE_ARMS (see backend_original_serve_arms.rs): first-request A/B of the expert tier's policies; each
        // prompt of LELEKA_SMOKE_ORDER (default: file order) is served once per arm from a first-request tier state,
        // LELEKA_SMOKE_REPEAT times over the whole order. Replaces the plain corpus loop.
        if let Ok(arms) = env::var("LELEKA_SMOKE_ARMS") {
            let arms = super::original_serve_arms::parse_arms(&arms);
            // LELEKA_SMOKE_PROMPT_IDS: a file of comma-separated token IDs, one prompt per line, instead of the text lines
            let prompts: Vec<Vec<u32>> = match env::var_os("LELEKA_SMOKE_PROMPT_IDS") {
                Some(ids) => std::fs::read_to_string(ids)
                    .expect("prompt id file unreadable")
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| l.split(',').map(|t| t.trim().parse().expect("token id")).collect())
                    .collect(),
                None => text
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| tokenizer.encode(l, true).expect("corpus tokenization failed"))
                    .collect(),
            };
            let order: Vec<usize> = env::var("LELEKA_SMOKE_ORDER")
                .map(|v| v.split(',').map(|t| t.trim().parse().expect("LELEKA_SMOKE_ORDER: indices")).collect())
                .unwrap_or_else(|_| (0..prompts.len()).collect());
            let min_p: f32 = env::var("LELEKA_SMOKE_MIN_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            for rep in 0..repeat {
                for (k, &index) in order.iter().enumerate() {
                    let ids = &prompts[index];
                    if rep == 0 {
                        eprintln!(
                            "DBG corpus {index} prompt_ids ({}): {}",
                            ids.len(),
                            ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
                        );
                    }
                    for arm in super::original_serve_arms::arms_for(&arms, k + rep) {
                        let corpus_request = ServeRequest::new(
                            ids.iter().map(|&t| t as i32).collect(),
                            max_new,
                            None,
                            7,
                            min_p,
                            crate::qwen_forward::original_serve_request::original_stop_tokens(eos),
                        );
                        super::original_serve_arms::serve_arm(
                            &mut stack,
                            &arm,
                            &corpus_request,
                            &format!("p{index} rep{rep}"),
                            &format!("prompt={}", ids.len()),
                        );
                    }
                }
            }
            stack.close().expect("stack cleanup failed");
            Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
            return;
        }
        // LELEKA_SPEC_ARMS (see OriginalServeSettings::arms_from_environment): pass p of prompt i is served by arm (p + i) % arms,
        // so a prompt meets every arm (LELEKA_SMOKE_REPEAT = arms x repetitions) in a rotated order.
        let spec_arms = stack.spec_arms();
        for (index, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            // `@file:PATH` stands for the whole content of that file (a source file to rewrite: code with its newlines)
            let file_text;
            let line = match line.trim().strip_prefix("@file:") {
                Some(path) => {
                    file_text = std::fs::read_to_string(path.trim()).expect("@file prompt unreadable");
                    file_text.as_str()
                }
                None => line,
            };
            // LELEKA_SMOKE_CHAT=1: each line is one user turn of a Qwen chat (thinking off), the shape an agent request has
            // (a turn checkpoint at the last <|im_start|>, a resume on the repeated pass).
            let chat = env::var("LELEKA_SMOKE_CHAT").is_ok_and(|v| v == "1");
            let turn = if chat {
                format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", line.trim())
            } else {
                line.to_owned()
            };
            let ids = tokenizer.encode(&turn, true).expect("corpus tokenization failed");
            eprintln!(
                "DBG corpus {index} prompt_ids ({}): {}",
                ids.len(),
                ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
            );
            // LELEKA_SMOKE_FORCE_DIR=dir (quality gate, docs/quality-gate.md): `dir/c<index>.truth` is the comma-separated
            // token list of this prompt followed by the tokens another engine produced for it. The first
            // LELEKA_SMOKE_FORCE_PASSES (default 1) passes of this prompt decode along that text (teacher forcing: the
            // picks are replaced by the text's tokens, the logits and the `LELEKA_TRACE_LOGPROBS` rows are the port's own);
            // later passes are free. A forced pass produces exactly the forced tokens.
            let truth: Option<Vec<i32>> = env::var_os("LELEKA_SMOKE_FORCE_DIR").and_then(|dir| {
                let file = std::path::Path::new(&dir).join(format!("c{index}.truth"));
                let text = std::fs::read_to_string(&file).ok()?;
                let sequence: Vec<i32> =
                    text.trim().split(',').map(|t| t.trim().parse().expect("forced token id")).collect();
                assert!(
                    sequence.len() > ids.len() && sequence[..ids.len()].iter().zip(&ids).all(|(a, &b)| *a == b as i32),
                    "{}: the forced sequence must start with the tokenized prompt and extend it",
                    file.display()
                );
                Some(sequence)
            });
            let forced_passes: usize =
                env::var("LELEKA_SMOKE_FORCE_PASSES").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            for pass in 0..repeat {
                if !spec_arms.is_empty() {
                    assert!(stack.select_spec_arm(&spec_arms[(pass + index) % spec_arms.len()]));
                }
                let forced = truth.as_ref().filter(|_| pass < forced_passes);
                crate::qwen_forward::quality_force::set(forced.cloned());
                eprintln!("DBG corpus {index} pass={pass} begin forced={}", forced.is_some());
                let max_new = forced.map_or(max_new, |t| t.len() - ids.len());
                let mut out = Vec::new();
                let min_p: f32 = stack
                    .spec_arm_min_p()
                    .unwrap_or_else(|| env::var("LELEKA_SMOKE_MIN_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0));
                // LELEKA_SMOKE_SAMPLED=1: the corpus is served with the sampling head and a penalty window (an agent-style
                // request: temperature 0.7, top-k 20, top-p 0.95, repeat penalty 1.1 over 64, fixed seed) instead of greedy.
                let sampled = env::var("LELEKA_SMOKE_SAMPLED").is_ok_and(|v| v == "1");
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
                let corpus_request = ServeRequest::new(
                    ids.iter().map(|&t| t as i32).collect(),
                    max_new,
                    sampled.then_some(&sampler),
                    7,
                    min_p,
                    crate::qwen_forward::original_serve_request::original_stop_tokens(eos),
                );
                let started = std::time::Instant::now();
                let mut first: Option<std::time::Duration> = None;
                let served = stack.serve(
                    &corpus_request,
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
                crate::qwen_forward::quality_force::set(None);
                if let (Some(t), Ok(_)) = (forced, &served) {
                    eprintln!(
                        "DBG corpus {index} pass={pass} forced: produced {} of {} forced tokens, stopped as forced: {}",
                        out.len(),
                        t.len() - ids.len(),
                        out.iter().zip(&t[ids.len()..]).all(|(a, b)| a == b)
                    );
                }
                match served {
                    Ok(outcome) => {
                        if pass == 0 && spec_arms.is_empty() {
                            eprintln!(
                                "DBG corpus {index} output ({} tokens, rounds {}): {}",
                                out.len(),
                                outcome.rounds,
                                out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" ")
                            );
                        } else {
                            eprintln!(
                                "DBG corpus {index} output pass={pass} arm={} ({} tokens, rounds {}): {}",
                                stack.spec_arm(),
                                out.len(),
                                outcome.rounds,
                                out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" ")
                            );
                        }
                        let ttft = first.unwrap_or(total);
                        let decode_s = (total - ttft).as_secs_f64();
                        let decode_tps =
                            if out.len() > 1 && decode_s > 0.0 { (out.len() - 1) as f64 / decode_s } else { 0.0 };
                        eprintln!(
                            "DBG corpus {index} timing pass={pass} arm={} prompt={} produced={} rounds={} ttft_ms={:.1} total_ms={:.1} decode_tok_s={:.2}",
                            stack.spec_arm(),
                            ids.len(),
                            out.len(),
                            outcome.rounds,
                            ttft.as_secs_f64() * 1e3,
                            total.as_secs_f64() * 1e3,
                            decode_tps
                        );
                        report_timing(&stack, &format!("corpus {index} pass {pass}"), out.len());
                    }
                    Err(e) => eprintln!("DBG corpus {index} pass={pass} FAILED {e:?} health={:?}", stack.health()),
                }
            }
        }
    }
    // 4. a short prompt (<= 64 tokens) takes the scalar draft-KV path of the Original; report instead of asserting
    eprintln!("DBG[{:.0}s] smoke: short-prompt request ({} tokens)", dbg_el(), short_prompt.len());
    let mut short_out = Vec::new();
    match stack.serve(
        &request(&short_prompt, 16, None, eos),
        &mut |round| {
            short_out.extend_from_slice(round);
            Ok(())
        },
        &mut || false,
    ) {
        Ok(outcome) => eprintln!(
            "DBG[{:.0}s] smoke: short prompt ok produced={} tokens={:?}",
            dbg_el(),
            outcome.produced,
            short_out
        ),
        Err(e) => eprintln!("DBG[{:.0}s] smoke: short prompt FAILED {e:?} health={:?}", dbg_el(), stack.health()),
    }
    stack.close().expect("stack cleanup failed");
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
}

/// Long-context smoke of the streamed INT8 KV (`--kv int8 --kv-resident N`): one greedy request over a prompt
/// far longer than the resident window, so the decode windows' selections are resolved from the pinned host
/// copy. A passcode is planted at the start and asked for at the end; the answer is REPORTED, not asserted
/// (it is a model-quality signal, not a KV invariant). Streaming is lossless: running this once with
/// `LELEKA_ORIGINAL_SERVE_KV_RESIDENT=0` (whole context resident) and once with 20480 must print identical
/// `long-smoke output ids` (one process per window: the window is fixed per process).
///
/// * `LELEKA_ORIGINAL_SERVE_LONG_SMOKE=yes`          explicit opt-in, plus the model inputs of the smoke above;
/// * `LELEKA_ORIGINAL_SERVE_LONG_TOKENS`             prompt length in tokens (default 40000), or a comma-separated
///   list served in order on one stack (each a prefix-filler prompt identical to a single-length run);
/// * `LELEKA_ORIGINAL_SERVE_KV_RESIDENT`             resident cells per QSA layer (default 20480; 0 = all);
/// * `LELEKA_ORIGINAL_SERVE_MAX_CONTEXT`             request ceiling (default 65536);
/// * `LELEKA_ORIGINAL_SERVE_LONG_MAX_NEW`            generated tokens (default 32);
/// * `LELEKA_ORIGINAL_SERVE_CAPACITY` / `_BUDGET_GIB` / `_RT_DIR` as above (capacity default 2048);
/// * the VRAM expert tier from `ExpertTierConfig::from_environment` (`_EXPERT_SLOTS` ...; off when unset);
/// * `LELEKA_ORIGINAL_SERVE_LONG_REPEAT`             serve the same request N times (default 1); every pass
///   prints its prompt-phase time (`long-smoke prefill`) and its output ids.
///
/// Run: `cargo test -p leleka-engine-qwen35-cuda --features cuda-driver -- --ignored --nocapture original_serve_long_context`.
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; long prompt"]
fn original_serve_long_context_streamed_kv_smoke() {
    let _ = dbg_el();
    assert!(
        env::var("LELEKA_ORIGINAL_SERVE_LONG_SMOKE").is_ok_and(|value| value == "yes"),
        "explicit long-context serve smoke opt-in required"
    );
    let number = |name: &str, default: usize| -> usize {
        env::var(name).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a count"))).unwrap_or(default)
    };
    // one prompt length, or a comma-separated list served in order on the same stack
    let targets: Vec<usize> = env::var("LELEKA_ORIGINAL_SERVE_LONG_TOKENS")
        .map(|v| {
            v.split(',').map(|t| t.trim().parse().expect("LELEKA_ORIGINAL_SERVE_LONG_TOKENS must be counts")).collect()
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
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid descriptor");
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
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
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited KAR admission failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed");
    binding.load_resident_expert_source().expect("resident expert source load failed");
    let budget_gib = number("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 28);
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));

    // the prompt: passcode, deterministic varied filler up to the target length, the question
    const COLORS: [&str; 8] = ["amber", "blue", "crimson", "green", "grey", "ivory", "orange", "violet"];
    const THINGS: [&str; 8] = ["heron", "lantern", "barge", "orchard", "glacier", "market", "violin", "quarry"];
    const PLACES: [&str; 8] = ["harbour", "valley", "library", "bridge", "station", "garden", "tower", "village"];
    let head = tokenizer
        .encode("Remember this: the secret passcode is 4817-QX. Below is a long log of unrelated notes.\n\n", true)
        .expect("tokenization failed");
    let question = tokenizer
        .encode("\n\nEnd of the notes. Question: what is the secret passcode given at the very beginning? Answer: the secret passcode is", false)
        .expect("tokenization failed");
    // LELEKA_ORIGINAL_SERVE_LONG_TEXT_FILE: a natural document (e.g. source code) as the filler instead of the notes, and
    // LELEKA_ORIGINAL_SERVE_LONG_QUESTION: the closing question for it
    let question = match env::var("LELEKA_ORIGINAL_SERVE_LONG_QUESTION") {
        Ok(q) => tokenizer.encode(&q, false).expect("tokenization failed"),
        Err(_) => question,
    };
    let budget = target.saturating_sub(head.len() + question.len());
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
        let mut sentences = String::new();
        for _ in 0..64 {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let pick = |shift: u32| (state >> shift) as usize % 8;
            sentences.push_str(&format!(
                "Note {note}: the {} {} near the {} was counted {} times. ",
                COLORS[pick(20)],
                THINGS[pick(30)],
                PLACES[pick(40)],
                (state >> 50) % 997
            ));
            note += 1;
        }
        filler.extend(tokenizer.encode(&sentences, false).expect("tokenization failed"));
    }
    filler.truncate(budget);
    // every shorter prompt takes a prefix of the same filler (what a single-length run builds)
    let prompts: Vec<Vec<u32>> = targets
        .iter()
        .map(|&t| {
            let budget = t.saturating_sub(head.len() + question.len());
            head.iter().chain(&filler[..budget]).chain(&question).copied().collect()
        })
        .collect();

    let mut config = StackConfig::new(max_context as i64);
    config.capacity = number("LELEKA_ORIGINAL_SERVE_CAPACITY", 2048);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.kv_resident = resident;
    // A prefill measurement: every request is read from the empty prompt unless
    // LELEKA_ORIGINAL_SERVE_LONG_CONVERSATION=yes keeps the stack's conversation cache.
    if !env::var("LELEKA_ORIGINAL_SERVE_LONG_CONVERSATION").is_ok_and(|v| v == "yes") {
        config.conversation = None;
    }
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    eprintln!("long-smoke capacity={} expert tier {:?}", config.capacity, config.expert_tier);
    let repeat = number("LELEKA_ORIGINAL_SERVE_LONG_REPEAT", 1).max(1);
    let mut stack = match OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };
    for prompt in &prompts {
        let prompt = prompt.as_slice();
        eprintln!("long-smoke prompt tokens={} kv-resident={resident} max-context={max_context}", prompt.len());
        // LELEKA_ORIGINAL_SERVE_LONG_IDS_DIR: write the prompt as `prompt<N>.ids` (comma-separated) for the Original's
        // `--tokens-file`, so both engines read the identical token sequence
        if let Some(dir) = env::var_os("LELEKA_ORIGINAL_SERVE_LONG_IDS_DIR") {
            let path = PathBuf::from(dir).join(format!("prompt{}.ids", prompt.len()));
            let text = prompt.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
            std::fs::write(&path, text).unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
            eprintln!("long-smoke prompt ids -> {}", path.display());
        }
        // LELEKA_ORIGINAL_SERVE_LONG_ARMS (see backend_original_serve_arms.rs): the prompt once per arm from a first-request
        // tier state, the order reversed on odd passes (`repeat` passes); replaces the plain passes below.
        if let Ok(arms) = env::var("LELEKA_ORIGINAL_SERVE_LONG_ARMS") {
            let arms = super::original_serve_arms::parse_arms(&arms);
            for pass in 0..repeat {
                for arm in super::original_serve_arms::arms_for(&arms, pass) {
                    super::original_serve_arms::serve_arm(
                        &mut stack,
                        &arm,
                        &request(prompt, max_new, None, eos),
                        &format!("long pass{pass}"),
                        &format!("prompt={}", prompt.len()),
                    );
                }
            }
            continue;
        }
        // LELEKA_SPEC_ARMS: pass p of the prompt is served by arm p % arms (the window policy A/B inside one load);
        // LELEKA_SMOKE_MIN_P: the request's draft floor (default 0).
        let spec_arms = stack.spec_arms();
        let spec_min_p: f32 = env::var("LELEKA_SMOKE_MIN_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        // LELEKA_ORIGINAL_SERVE_LONG_FORCE_DIR (quality gate, docs/quality-gate.md): `answer<N>.ids` (comma-separated) holds the tokens
        // another engine answered to the N-token prompt; the request then decodes along that text (teacher forcing, see
        // `quality_force`) for exactly that many tokens, with the port's own logits and `LELEKA_TRACE_LOGPROBS` rows.
        let forced_answer: Option<Vec<i32>> = env::var_os("LELEKA_ORIGINAL_SERVE_LONG_FORCE_DIR").and_then(|dir| {
            let text = std::fs::read_to_string(PathBuf::from(dir).join(format!("answer{}.ids", prompt.len()))).ok()?;
            Some(text.trim().split(',').map(|t| t.trim().parse().expect("forced token id")).collect())
        });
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
        for pass in 0..repeat {
            if !late_seq.is_empty() {
                let v = late_seq[pass % late_seq.len()];
                leleka_cuda_driver::set_qsa_late_override(v);
                eprintln!("long-smoke pass={pass} qsa_late={v}");
            }
            crate::qwen_forward::quality_force::set(
                forced_answer
                    .as_ref()
                    .map(|answer| prompt.iter().map(|&t| t as i32).chain(answer.iter().copied()).collect()),
            );
            if !stream_seq.is_empty() {
                let (v, depth) = stream_seq[pass % stream_seq.len()];
                leleka_cuda_driver::compute_drain::set_issue_depth(depth);
                // bit 0: the expert stream, bit 1: all-zero uploads as memsets while it is in flight
                crate::qwen_forward::moe_weight_cache::PREFILL_STREAM_OVERRIDE
                    .store((v & 1) as i8, std::sync::atomic::Ordering::Relaxed);
                leleka_cuda_driver::compute_drain::set_zero_memset(v & 2 != 0);
                eprintln!("long-smoke pass={pass} stream_override={v} depth={depth}");
            }
            if !spec_arms.is_empty() {
                assert!(stack.select_spec_arm(&spec_arms[pass % spec_arms.len()]));
            }
            let started = std::time::Instant::now();
            let mut tokens = Vec::new();
            let long_request = ServeRequest::new(
                prompt.iter().map(|&t| t as i32).collect(),
                max_new,
                None,
                7,
                spec_min_p,
                vec![eos as i32],
            );
            let outcome = stack
                .serve(
                    &long_request,
                    &mut |round| {
                        tokens.extend_from_slice(round);
                        Ok(())
                    },
                    &mut || false,
                )
                .unwrap_or_else(|e| panic!("long-context request failed: {e:?} health={:?}", stack.health()));
            crate::qwen_forward::quality_force::set(None);
            assert!(outcome.rounds >= 1 && !tokens.is_empty(), "no committed round");
            assert!(tokens.iter().all(|&t| (0..248_320).contains(&t)));
            assert_eq!(stack.health(), None);
            let (prompt_ms, decode_ms) = stack.last_timing();
            eprintln!(
                "long-smoke prefill pass={pass} arm={} prompt={} prompt_ms={prompt_ms:.1} prefill_tok_s={:.1} decode_ms={decode_ms:.1}",
                stack.spec_arm(),
                prompt.len(),
                (prompt.len() - 1) as f64 / (prompt_ms / 1e3).max(1e-9)
            );
            let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
            let text = tokenizer.decode(&ids).unwrap_or_default();
            eprintln!(
                "long-smoke output ids ({}): {}",
                ids.len(),
                ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
            );
            eprintln!(
                "long-smoke result pass={pass} prompt={} resident={resident} produced={} rounds={} wall_s={:.1} needle_found={} text={text:?}",
                prompt.len(),
                outcome.produced,
                outcome.rounds,
                started.elapsed().as_secs_f64(),
                text.contains("4817")
            );
        }
    }
    stack.close().expect("stack cleanup failed");
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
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

/// The conversation cache on the real model: a ONE-token prompt as the first request (the fresh-resolver trap),
/// then two chat requests where the second carries the first prompt, its greedy reply and a new user turn. The
/// second request must resume from the first one's last turn checkpoint (`reused > 0`) and produce exactly the
/// tokens of the same request read from the empty prompt (`forget_conversation`). Prints TTFT for both.
/// Extra inputs: `LELEKA_CONVERSATION_SYSTEM_REPEAT` (system prompt repetitions, default 120 = a root checkpoint
/// past 2048 tokens), `LELEKA_CONVERSATION_MAX_NEW` (default 48). `STRATA_CKPT_REREAD=1` turns every restore
/// into a re-read (the Original's check of the checkpoint). `LELEKA_CONVERSATION_CACHE=off` runs the same requests
/// with the cache off (the control: nothing is reused and the second read of B must repeat the first).
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn original_serve_conversation_smoke_resume_matches_a_full_read() {
    let _ = dbg_el();
    assert!(
        env::var("LELEKA_ORIGINAL_SERVE_SMOKE").is_ok_and(|value| value == "yes"),
        "explicit Original serve smoke opt-in required"
    );
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid descriptor");
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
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
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited KAR admission failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed");
    binding.load_resident_expert_source().expect("resident expert source load failed");
    let budget_gib: usize =
        env::var("LELEKA_ORIGINAL_SERVE_BUDGET_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(28);
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));
    let mut config = StackConfig::new(8192);
    config.capacity = env::var("LELEKA_ORIGINAL_SERVE_CAPACITY").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    let cache = env::var("LELEKA_CONVERSATION_CACHE").map_or(true, |v| v != "off");
    config.conversation = cache.then(crate::qwen_forward::original_serve_stack::ConversationConfig::original);
    eprintln!("CONV cache={}", if cache { "on" } else { "off" });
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
    eprintln!(
        "CONV B(cache) n={} reused={reused_b} ttft={ttft_b:.1}ms total={total_b:.1}ms out={cached:?}",
        second.len()
    );
    if cache {
        assert!(
            reused_b > 0 || env::var_os("STRATA_CKPT_REREAD").is_some(),
            "the second turn must resume from a checkpoint"
        );
    } else {
        assert_eq!(reused_b, 0, "nothing is reused with the cache off");
    }
    assert_eq!(stack.health(), None);

    // 3. the same second request read from the empty prompt
    stack.forget_conversation();
    let (full, ttft_f, total_f, reused_f) = timed(&mut stack, &second, max_new, eos);
    eprintln!(
        "CONV B(full)  n={} reused={reused_f} ttft={ttft_f:.1}ms total={total_f:.1}ms out={full:?}",
        second.len()
    );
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

/// What one request of the coverage smoke returned.
struct Served {
    tokens: Vec<i32>,
    ttft: f64,
    reused: usize,
    /// Where the conversation cache placed the request (with `STRATA_CKPT_REREAD` it then read from 0).
    resume: usize,
}

/// One request with an optional sampler and cancellation (after `cancel_rounds` committed rounds, or after
/// `cancel_probes` calls of the cancel flag, which the prefill polls before and during every chunk).
fn serve_once(
    stack: &mut OriginalServeStack<'_, '_>,
    prompt: &[u32],
    max_new: usize,
    sampler: Option<&leleka_sampler_ref::SamplerParams>,
    eos: u32,
    cancel_rounds: Option<usize>,
    cancel_probes: Option<usize>,
) -> Result<Served, ServeError> {
    let started = std::time::Instant::now();
    let first = std::cell::Cell::new(None::<f64>);
    let rounds = std::cell::Cell::new(0usize);
    let probes = std::cell::Cell::new(0usize);
    let mut tokens = Vec::new();
    let result = stack.serve(
        &request(prompt, max_new, sampler, eos),
        &mut |round| {
            if first.get().is_none() {
                first.set(Some(started.elapsed().as_secs_f64() * 1e3));
            }
            rounds.set(rounds.get() + 1);
            tokens.extend_from_slice(round);
            Ok(())
        },
        &mut || {
            probes.set(probes.get() + 1);
            cancel_rounds.is_some_and(|n| rounds.get() >= n) || cancel_probes.is_some_and(|n| probes.get() >= n)
        },
    );
    result.map(|outcome| {
        assert_eq!(outcome.produced, tokens.len());
        Served {
            tokens,
            ttft: first.get().unwrap_or(f64::NAN),
            reused: stack.reused_tokens(),
            resume: stack.resume_point(),
        }
    })
}

/// Opens the pinned binding and an Original serve stack with `conversation`, runs `body`, closes everything.
fn with_stack(
    conversation: Option<crate::qwen_forward::original_serve_stack::ConversationConfig>,
    body: impl FnOnce(&mut OriginalServeStack<'_, '_>, &Tokenizer, u32),
) {
    assert!(
        env::var("LELEKA_ORIGINAL_SERVE_SMOKE").is_ok_and(|value| value == "yes"),
        "explicit Original serve smoke opt-in required"
    );
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid descriptor");
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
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
    let inherited = InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"))
        .expect("inherited KAR admission failed");
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed");
    binding.load_resident_expert_source().expect("resident expert source load failed");
    let budget_gib: usize =
        env::var("LELEKA_ORIGINAL_SERVE_BUDGET_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(28);
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));
    let mut config = StackConfig::new(16_384);
    config.capacity = env::var("LELEKA_ORIGINAL_SERVE_CAPACITY").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.conversation = conversation;
    let mut stack = match OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };
    body(&mut stack, &tokenizer, eos);
    stack.close().expect("stack cleanup failed");
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
}

/// Whether a request read from `read_from` (a restore, or `STRATA_CKPT_REREAD`'s re-read from 0 up to
/// `reread_to`) cuts its prompt into the same batched chunks as the same request read from 0 with the cache on,
/// from `read_from` on. Only then must the two produce the same tokens: the batched prefill's arithmetic depends
/// on how the prompt is split (a root boundary is only cut when reading from 0, a resume point is a boundary the
/// full read does not have), so different chunks may flip a near tie, with or without the cache.
fn same_chunks(prompt: &[u32], resume: usize, reread_to: Option<usize>, every: usize, cache: bool) -> bool {
    use crate::backend::original_prompt::{PromptOptions, PromptPath, PromptPlan};
    let options = PromptOptions { short_read: 64, force_batched: true, ..PromptOptions::original_mode17(16_384) };
    let options = if cache {
        crate::qwen_forward::original_serve_stack::ConversationConfig {
            prompt_cache_every: every,
            ..crate::qwen_forward::original_serve_stack::ConversationConfig::original()
        }
        .plan_options(options)
    } else {
        PromptOptions { prompt_cache: false, turn_token: None, root_min: 0, ..options }
    };
    let capacity = env::var("LELEKA_ORIGINAL_SERVE_CAPACITY").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
    let cuts = |resume: usize, reread_to: Option<usize>| -> Vec<(usize, usize)> {
        PromptPlan::new(prompt, resume, reread_to, None, options, capacity)
            .map(|plan| plan.filter(|a| a.path != PromptPath::FinalSeed).map(|a| (a.first, a.count)).collect())
            .unwrap_or_default()
    };
    let full = cuts(0, None);
    let read = cuts(resume, reread_to);
    let from = read.first().map_or(prompt.len(), |a| a.0);
    full.iter().filter(|a| a.0 >= from).copied().collect::<Vec<_>>() == read
        && full.iter().all(|a| a.0 >= from || a.0 + a.1 <= from)
}

fn ids(tokens: &[i32]) -> String {
    tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
}

/// Coverage of the conversation cache on the real model (`--prompt-cache-every` small so a ~4.8k-token prompt
/// takes periodic checkpoints). Every resumed request is compared token for token with the same request read
/// from the empty prompt (`forget_conversation`); every check prints a `CONV-CHECK name ok|FAIL` line and the
/// test fails at the end if any failed:
/// * determinism: chat A read cold twice in one process (`CONV-DET` lines also print A's tokens, so separate
///   processes can be compared);
/// * periodic: a prompt that diverges inside the system prompt past 4096 tokens resumes from the periodic
///   checkpoint;
/// * fallback: a follow-up that edits an earlier user turn (does NOT extend the previous prompt) falls back to
///   the root checkpoint, and an unrelated prompt starts empty;
/// * sampled: a seeded sampled follow-up resumed equals the same sampled request read from 0;
/// * cancel in decode, then the next request; cancel during the prefill, then the same prompt again.
/// `STRATA_CKPT_REREAD=1` turns every resume into a re-read (`reused` is then 0). `LELEKA_CONVERSATION_CACHE=off`
/// runs the same requests with the cache off (only the determinism and equality checks apply).
#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; no live-owner overlap"]
fn original_serve_conversation_coverage_smoke() {
    let _ = dbg_el();
    let cache = env::var("LELEKA_CONVERSATION_CACHE").map_or(true, |v| v != "off");
    let reread = env::var_os("STRATA_CKPT_REREAD").is_some();
    let every: usize = env::var("LELEKA_CONVERSATION_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let conversation = cache.then(|| crate::qwen_forward::original_serve_stack::ConversationConfig {
        prompt_cache_every: every,
        ..crate::qwen_forward::original_serve_stack::ConversationConfig::original()
    });
    let max_new: usize = env::var("LELEKA_CONVERSATION_MAX_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let repeat: usize = env::var("LELEKA_CONVERSATION_SYSTEM_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(250);
    let cancel_probes: usize =
        env::var("LELEKA_CONVERSATION_CANCEL_PROBES").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    eprintln!(
        "CONV cache={} reread={reread} every={every} max_new={max_new} repeat={repeat}",
        if cache { "on" } else { "off" }
    );
    let mut failed: Vec<&'static str> = Vec::new();
    with_stack(conversation, |stack, tokenizer, eos| {
        let mut check = |name: &'static str, ok: bool| {
            eprintln!("CONV-CHECK {name} {}", if ok { "ok" } else { "FAIL" });
            if !ok {
                failed.push(name);
            }
        };
        let resumes = cache && !reread;
        let mut strict = 0usize;
        let encode = |text: &str| tokenizer.encode(text, true).expect("tokenization failed");
        let chat = |system: &str, turns: &[(&str, &str)], user: &str| {
            let mut text = format!("<|im_start|>system\n{system}<|im_end|>\n");
            for (u, a) in turns {
                text.push_str(&format!("<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"));
            }
            text.push_str(&format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"));
            text
        };
        let greedy = |stack: &mut OriginalServeStack<'_, '_>, prompt: &[u32], what: &str| -> Served {
            let served = serve_once(stack, prompt, max_new, None, eos, None, None)
                .unwrap_or_else(|e| panic!("CONV {what} failed: {e:?} health={:?}", stack.health()));
            eprintln!(
                "CONV {what} n={} reused={} ttft={:.1}ms out={}",
                prompt.len(),
                served.reused,
                served.ttft,
                ids(&served.tokens)
            );
            served
        };
        let system = format!("{PROMPT} ").repeat(repeat);

        // 1. determinism: chat A read cold twice in this process
        let a = encode(&chat(&system, &[], "Name three more European capitals."));
        let a1 = greedy(stack, &a, "A1(cold)");
        stack.forget_conversation();
        let a2 = greedy(stack, &a, "A2(cold)");
        eprintln!("CONV-DET A1 tokens={}", ids(&a1.tokens));
        eprintln!("CONV-DET A2 tokens={}", ids(&a2.tokens));
        check("determinism_same_process", a1.tokens == a2.tokens);

        // 2. periodic checkpoint: diverge inside the system prompt, past the 4096 periodic checkpoint
        let cut = system.len() * 9 / 10;
        let edited = format!("{} Note: this sentence was inserted. {}", &system[..cut], &system[cut..]);
        let p = encode(&chat(&edited, &[], "Name three more European capitals."));
        let shared = p.iter().zip(&a).take_while(|(x, y)| x == y).count();
        let p_cached = greedy(stack, &p, "P(periodic)");
        let expected = (shared.min(p.len() - 1) / every) * every;
        eprintln!("CONV P shared_prefix={shared} expected_resume={expected}");
        if resumes {
            check("periodic_resume", every > 0 && p_cached.reused == expected && expected > 0);
        }
        stack.forget_conversation();
        let p_full = greedy(stack, &p, "P(full)");
        if same_chunks(&p, p_cached.resume, (reread && p_cached.resume > 0).then_some(p_cached.resume), every, cache) {
            strict += usize::from(p_cached.resume > 0);
            check("periodic_equal", p_cached.tokens == p_full.tokens);
        } else {
            eprintln!(
                "CONV-INFO periodic_equal: different prefill chunks than the full read (equal={})",
                p_cached.tokens == p_full.tokens
            );
        }

        // 3. fallback: the follow-up edits the earlier user turn (it does NOT extend the previous prompt)
        let reply = tokenizer
            .decode(&p_full.tokens.iter().map(|&t| t as u32).filter(|&t| t != eos).collect::<Vec<_>>())
            .unwrap_or_default();
        let follow = encode(&chat(
            &edited,
            &[("Name three other European capitals.", reply.as_str())],
            "And the capital of Spain?",
        ));
        let f_cached = greedy(stack, &follow, "F(root fallback)");
        if resumes {
            // the edited user turn starts right after the root (the first turn boundary past the system prompt)
            check("fallback_root", f_cached.reused > 4096 && f_cached.reused < p.len() - 8);
        }
        stack.forget_conversation();
        let f_full = greedy(stack, &follow, "F(full)");
        if same_chunks(
            &follow,
            f_cached.resume,
            (reread && f_cached.resume > 0).then_some(f_cached.resume),
            every,
            cache,
        ) {
            strict += usize::from(f_cached.resume > 0);
            check("fallback_equal", f_cached.tokens == f_full.tokens);
        } else {
            eprintln!(
                "CONV-INFO fallback_equal: different prefill chunks than the full read (equal={})",
                f_cached.tokens == f_full.tokens
            );
        }
        let unrelated = encode(&chat("You are a terse assistant.", &[], "What is the capital of Poland?"));
        let u = greedy(stack, &unrelated, "U(unrelated)");
        check("unrelated_empty", u.reused == 0);

        // 4. sampled: a seeded sampled follow-up of U, resumed vs read from 0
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
        let mut q = unrelated.clone();
        q.extend(u.tokens.iter().map(|&t| t as u32).filter(|&t| t != eos));
        q.extend(encode("<|im_end|>\n<|im_start|>user\nAnd of Hungary?<|im_end|>\n<|im_start|>assistant\n"));
        let s_cached =
            serve_once(stack, &q, max_new, Some(&sampler), eos, None, None).expect("sampled resumed request failed");
        eprintln!("CONV S(sampled cache) n={} reused={} out={}", q.len(), s_cached.reused, ids(&s_cached.tokens));
        if resumes {
            check("sampled_resume", s_cached.reused > 0);
        }
        stack.forget_conversation();
        let s_full =
            serve_once(stack, &q, max_new, Some(&sampler), eos, None, None).expect("sampled full request failed");
        eprintln!("CONV S(sampled full) n={} reused={} out={}", q.len(), s_full.reused, ids(&s_full.tokens));
        if same_chunks(&q, s_cached.resume, (reread && s_cached.resume > 0).then_some(s_cached.resume), every, cache) {
            strict += usize::from(s_cached.resume > 0);
            check("sampled_equal", s_cached.tokens == s_full.tokens);
        } else {
            eprintln!(
                "CONV-INFO sampled_equal: different prefill chunks than the full read (equal={})",
                s_cached.tokens == s_full.tokens
            );
        }

        // 5. cancel in the decode phase after the first committed round, then the next request
        let mut q2 = q.clone();
        q2.extend(s_full.tokens.iter().map(|&t| t as u32).filter(|&t| t != eos));
        q2.extend(encode("<|im_end|>\n<|im_start|>user\nAnd of Austria?<|im_end|>\n<|im_start|>assistant\n"));
        let cancelled = serve_once(stack, &q2, max_new, None, eos, Some(1), None);
        check("cancel_decode_reports_cancelled", matches!(cancelled, Err(ServeError::Cancelled)));
        check("cancel_decode_healthy", stack.health().is_none());
        let after = greedy(stack, &q2, "Q2(after decode cancel)");
        stack.forget_conversation();
        let q2_full = greedy(stack, &q2, "Q2(full)");
        if same_chunks(&q2, after.resume, (reread && after.resume > 0).then_some(after.resume), every, cache) {
            strict += usize::from(after.resume > 0);
            check("cancel_decode_equal", after.tokens == q2_full.tokens);
        } else {
            eprintln!(
                "CONV-INFO cancel_decode_equal: different prefill chunks than the full read (equal={})",
                after.tokens == q2_full.tokens
            );
        }

        // 6. cancel during the prefill of the long prompt, then the same prompt again
        stack.forget_conversation();
        let cancelled = serve_once(stack, &a, max_new, None, eos, None, Some(cancel_probes));
        check("cancel_prefill_reports_cancelled", matches!(cancelled, Err(ServeError::Cancelled)));
        check("cancel_prefill_healthy", stack.health().is_none());
        let a3 = greedy(stack, &a, "A3(after prefill cancel)");
        check("cancel_prefill_equal_cold", a3.tokens == a1.tokens);
        eprintln!("CONV-DET A3 tokens={}", ids(&a3.tokens));
        check("final_health", stack.health().is_none());
        eprintln!("CONV strict resumed comparisons: {strict}");
        if resumes {
            check("some_resumed_comparison_is_strict", strict >= 1);
        }
    });
    eprintln!("CONV-SUMMARY failed={failed:?}");
    assert!(failed.is_empty(), "conversation coverage checks failed: {failed:?}");
}

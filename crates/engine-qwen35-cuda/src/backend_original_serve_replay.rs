//! Offline replay of captured agent traffic (`LELEKA_CAPTURE_DIR` of `leleka-inference`): every recorded prompt is served in
//! order on one stack, greedy, with the recorded output length as the budget, so decode tuning (window width, draft floor,
//! expert tier, caches) is measured on the real shape of an agent session without a client. It reports per request the
//! re-prefilled tokens, TTFT, decode tokens / ms, rounds, tokens per round and how far the greedy output agrees with the
//! recording, and for the whole run the weighted decode tok/s (total tokens / total decode time) and tokens per round.
//!
//! * `LELEKA_ORIGINAL_SERVE_REPLAY=yes`   explicit opt-in, plus the model inputs of `backend_original_serve_smoke.rs`;
//! * `LELEKA_REPLAY_DIR`                  capture directory (`req-NNNNNN.json`, replayed in file-name order);
//! * optional `LELEKA_REPLAY_FIRST` / `LELEKA_REPLAY_COUNT`  window of requests (default all);
//! * optional `LELEKA_REPLAY_PREFIX_TAIL` (`off` | `prompt` | `reply`: checkpoints at the end of a request) and `LELEKA_REPLAY_OUT`
//!   (a file that receives one `REPLAY-OUT #n ids` line per request, to compare arms token for token);
//! * optional `LELEKA_REPLAY_MAX_NEW`    cap on the decode budget of every request (a time-to-first-token study does not need the
//!   whole recorded reply; with a cap the next prompt no longer extends this one's reply, which is fine for a grid-only cache);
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
use super::super::qwen_forward::original_serve_stack::dbg_el;
use super::*;
use crate::qwen_forward::{
    original_serve_request::ServeRequest,
    original_serve_stack::{OriginalServeStack, PrefixBudget, PrefixConfig, StackConfig},
};
use std::env;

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
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("req-") && n.ends_with(".json"))
        })
        .collect();
    files.sort();
    let files: Vec<PathBuf> = files
        .into_iter()
        .skip(number("LELEKA_REPLAY_FIRST", 0))
        .take(number("LELEKA_REPLAY_COUNT", usize::MAX))
        .collect();
    assert!(!files.is_empty(), "no captured requests selected");
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact binding failed");
    let eos = *artifact.tokenizer().special_ids.get("tokenizer.ggml.eos_token_id").expect("verified EOS absent");
    // LELEKA_REPLAY_GGUF_PLE=1 (quality / speed study of `kar_source: none`, docs/experiments/kar-off-ab-5090.md): no KAR archive at all, the per-layer
    // n-gram (PLE) rows are read from the GGUF shard by the native reader (the binding of the `qwen4exp-native-mtp-v1` load). Unset: the inherited KAR descriptor, as always.
    let gguf_ple = env::var("LELEKA_REPLAY_GGUF_PLE").is_ok_and(|v| v == "1");
    let mut binding = if gguf_ple {
        ModelBinding::from_artifact_with_pinned_mtp(
            artifact,
            &required_path("LELEKA_STRA169_MTP_PACK"),
            &required_path("LELEKA_STRA169_MTP_STAGING"),
        )
        .expect("pinned GGUF-PLE+MTP binding failed")
    } else {
        let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
            .expect("missing inherited sealed archive descriptor")
            .parse()
            .expect("invalid descriptor");
        // LELEKA_KAR_SPARSE_EXTENTS_SHA256=<64 hex>: the descriptor is a sparse memfd (`leleka seal-exec --sparse-ple`, docs/kar-sparse-memfd.md); it is verified against the
        // pinned digest of its extents instead of the archive's SHA-256. Unset: the full archive, as always.
        let inherited = match env::var("LELEKA_KAR_SPARSE_EXTENTS_SHA256") {
            Ok(text) => {
                assert_eq!(text.len(), 64, "LELEKA_KAR_SPARSE_EXTENTS_SHA256 must be 64 hex digits");
                let digest: [u8; 32] = std::array::from_fn(|i| {
                    u8::from_str_radix(&text[2 * i..2 * i + 2], 16)
                        .expect("LELEKA_KAR_SPARSE_EXTENTS_SHA256 must be hex")
                });
                InheritedKarArchive::open_sparse(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"), digest)
                    .expect("sparse inherited KAR admission failed")
            }
            Err(_) => InheritedKarArchive::open(fd, required_path("LELEKA_STRA169_KAR_PROVENANCE"))
                .expect("inherited KAR admission failed"),
        };
        ModelBinding::from_artifact_with_inherited_kar_mtp(
            artifact,
            &inherited,
            &required_path("LELEKA_STRA169_MTP_PACK"),
            &required_path("LELEKA_STRA169_MTP_STAGING"),
        )
        .expect("actual pinned KAR+MTP binding failed")
    };
    binding.load_resident_expert_source().expect("resident expert source load failed");
    if let Some(report) = leleka_model_format::huge_pages::settle() {
        eprintln!("{report}");
    }
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(
        device
            .create_context(number("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 24) << 30)
            .expect("bounded Context unavailable"),
    );
    // arms: `label=mode,...` with mode conv (the conversation cache) | off | prompt | reply (the prefix cache with that tail mode); each arm is a
    // fresh stack over the same loaded model. Default: one arm, the tail mode of `LELEKA_REPLAY_PREFIX_TAIL`.
    let arms: Vec<(String, String)> = match env::var("LELEKA_REPLAY_ARMS") {
        Ok(spec) => spec
            .split(',')
            .map(|a| {
                let (label, mode) = a.split_once('=').expect("LELEKA_REPLAY_ARMS: label=mode,...");
                (label.to_owned(), mode.to_owned())
            })
            .collect(),
        Err(_) => {
            vec![("replay".to_owned(), env::var("LELEKA_REPLAY_PREFIX_TAIL").unwrap_or_else(|_| "off".to_owned()))]
        }
    };
    // LELEKA_REPLAY_FORCE=1: every request decodes along its RECORDED tokens (teacher forcing, `quality_force`), so all arms
    // read the same path and, with LELEKA_TRACE_LOGPROBS=16 and LELEKA_BRINGUP_TRACE, print the top-16 rows that
    // `scripts/quality/q_tail_gate.py` compares (the arm index plays the corpus pass).
    let force = env::var_os("LELEKA_REPLAY_FORCE").is_some();
    for (arm_index, (label, arm)) in arms.iter().enumerate() {
        // the mode may carry the arm's own prefill chunk and grid: `reply@8192` (chunk 8192, grid = chunk) or `reply@8192/2048`
        let mut down_override: i8 = -1;
        let (mut sm120_attn, mut sm120_gu, mut sm120_side): (i8, i8, i8) = (-1, -1, -1);
        let mut tail_flag: Option<u32> = None;
        let (
            mut gdn_flag,
            mut topk_flag,
            mut cluster_flag,
            mut nostore_flag,
            mut sized_flag,
            mut qpf_flag,
            mut gpool_flag,
            mut mspan_flag,
        ): (i8, i8, i8, i8, i8, i8, i8, i8) = (-1, -1, -1, -1, -1, -1, -1, -1);
        let (arm_mode, arm_capacity, arm_block, arm_tiers): (String, usize, usize, Option<bool>) =
            match arm.split_once('@') {
                Some((mode, shape)) => {
                    // flags after the shape, each introduced by `!`: `tiers` / `notiers` (the prompt loan ladder on / off; default: the stack's), `w8` (the previous
                    // 8-row x all-tokens hyper-connection down projection of the chain kernels instead of the tiled one)
                    let (shape, flags) = shape.split_once('!').map_or((shape, ""), |(s, f)| (s, f));
                    let tiers = if flags.split('!').any(|f| f == "notiers") {
                        Some(false)
                    } else if flags.split('!').any(|f| f == "tiers") {
                        Some(true)
                    } else {
                        None
                    };
                    down_override = if flags.split('!').any(|f| f == "w8") { 0 } else { -1 };
                    // `tailN`: the experimental route tail skip (docs/upstream-port-plan.md 3.1) at rank N for this arm (`tail0` = off); without it the environment decides
                    tail_flag = flags
                        .split('!')
                        .find_map(|f| f.strip_prefix("tail"))
                        .map(|n| n.parse::<u32>().expect("arm flag !tailN"));
                    // docs/upstream-port-plan.md rows 2.4 / 2.5: `kh` / `rec` / `orig` (the prompt GDN recurrence: the three-value-heads kernel, the two-barrier kernel,
                    // the sealed Original one), `wide` / `fast` (the prompt top-k), `cluster` / `nocluster` (the decode window's top-k on a thread-block cluster)
                    let has = |name: &str| flags.split('!').any(|f| f == name);
                    gdn_flag = if has("kh") {
                        1
                    } else if has("rec") {
                        2
                    } else if has("orig") {
                        0
                    } else {
                        -1
                    };
                    topk_flag = if has("wide") {
                        1
                    } else if has("fast") {
                        0
                    } else {
                        -1
                    };
                    cluster_flag = if has("cluster") {
                        1
                    } else if has("nocluster") {
                        0
                    } else {
                        -1
                    };
                    nostore_flag = if has("nostore") {
                        1
                    } else if has("store") {
                        0
                    } else {
                        -1
                    };
                    sized_flag = if has("sized") {
                        1
                    } else if has("uniform") {
                        0
                    } else {
                        -1
                    };
                    qpf_flag = if has("qpf") {
                        1
                    } else if has("noqpf") {
                        0
                    } else {
                        -1
                    };
                    gpool_flag = if has("gpool") {
                        1
                    } else if has("nogpool") {
                        0
                    } else {
                        -1
                    };
                    mspan_flag = if has("mspan") {
                        1
                    } else if has("nomspan") {
                        0
                    } else {
                        -1
                    };
                    // claude/decode-sm120-switches: `attn` / `noattn` (ATTN_DAILY decode attention), `gus` / `nogus` (GU_SWIGLU fused expert gate/up); without a flag the environment and the card decide
                    sm120_attn = if has("attn") {
                        1
                    } else if has("noattn") {
                        0
                    } else {
                        -1
                    };
                    sm120_gu = if has("gus") {
                        1
                    } else if has("nogus") {
                        0
                    } else {
                        -1
                    };
                    sm120_side = if has("side") {
                        1
                    } else if has("noside") {
                        0
                    } else {
                        -1
                    };
                    let (cap, block) = shape.split_once('/').unwrap_or((shape, "0"));
                    (
                        mode.to_owned(),
                        cap.parse::<usize>().expect("arm chunk: mode@CAP[/BLOCK]"),
                        block.parse::<usize>().expect("arm grid: mode@CAP[/BLOCK]"),
                        tiers,
                    )
                }
                None => (arm.clone(), number("LELEKA_REPLAY_CAPACITY", 2048), 0, None),
            };
        let arm = &arm_mode;
        leleka_cuda_driver::set_chain_down_override(down_override);
        leleka_cuda_driver::set_sm120_overrides(sm120_attn, sm120_gu, sm120_side);
        leleka_cuda_driver::set_prefill_gdn_override(gdn_flag);
        leleka_cuda_driver::set_qsa_topk_override(topk_flag);
        leleka_cuda_driver::set_qsa_cluster_override(cluster_flag);
        leleka_cuda_driver::set_prefill_gdn_nostore_override(nostore_flag);
        crate::qwen_forward::original_cache_startup::set_sized_override(sized_flag);
        leleka_cuda_driver::set_qsa_prefetch_override(qpf_flag);
        crate::qwen_forward::gdn::set_pool_override(gpool_flag);
        crate::qwen_forward::moe_weight_cache::set_span_cache_override(mspan_flag);
        crate::qwen_forward::original_serve_residency::set_tail_skip_arm(tail_flag);
        eprintln!(
            "REPLAY-ARM start label={label} mode={arm} capacity={arm_capacity} block={arm_block} tiers={}",
            arm_tiers.map_or("default", |on| if on { "on" } else { "off" })
        );
        let mut config = StackConfig::new(number("LELEKA_REPLAY_MAX_CONTEXT", 262_144) as i64);
        config.capacity = arm_capacity;
        if let Some(on) = arm_tiers {
            config.loan_tiers = on;
        }
        // the Original's draft vocabulary (the MTP pack directory); unset = the full head, as the daemon did without --mtp-rt-dir
        config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
        config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
            .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
        if let (Ok(mib), true) = (env::var("LELEKA_REPLAY_PREFIX_MIB"), arm != "conv") {
            config.prefix = Some(PrefixConfig {
                tail: match Ok::<&str, ()>(arm.as_str()) {
                    Ok("prompt") => crate::qwen_forward::original_serve_stack::TailMode::Prompt,
                    Ok("reply") => crate::qwen_forward::original_serve_stack::TailMode::Reply,
                    Ok("off") | Err(_) => crate::qwen_forward::original_serve_stack::TailMode::Off,
                    Ok(other) => panic!("replay arm mode: conv | off | prompt | reply, not {other}"),
                },
                budget: if mib == "auto" {
                    PrefixBudget::Auto
                } else {
                    PrefixBudget::Bytes(mib.parse::<u64>().expect("LELEKA_REPLAY_PREFIX_MIB: auto or MiB") << 20)
                },
                block_tokens: arm_block,
                ..PrefixConfig::auto()
            });
        }
        let min_p: f32 = env::var("LELEKA_REPLAY_SPEC_MIN_P")
            .ok()
            .map(|v| v.parse().expect("LELEKA_REPLAY_SPEC_MIN_P"))
            .unwrap_or(0.0);
        eprintln!(
            "REPLAY config: {} requests from {:?}, capacity {}, spec_min_p {min_p}, prefix cache {}, tier {:?}",
            files.len(),
            dir,
            config.capacity,
            config.prefix.is_some(),
            config.expert_tier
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
                // `+tailN` in an arm label (`adaptive@0+tail7`): the experimental route tail skip of this pass (docs/upstream-port-plan.md 3.1); without it the environment decides
                if spec_arms.iter().any(|a| a.contains("+tail")) {
                    let tail = arm
                        .split('+')
                        .skip(1)
                        .find_map(|f| f.strip_prefix("tail"))
                        .map(|n| n.parse::<u32>().expect("arm flag +tailN"));
                    crate::qwen_forward::original_serve_residency::set_tail_skip_arm(tail);
                }
            }
            let (mut tokens, mut decode_ms, mut rounds_total, mut prefill_tokens, mut prefill_ms) =
                (0usize, 0f64, 0usize, 0usize, 0f64);
            for (n, file) in files.iter().enumerate() {
                let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(file).expect("capture unreadable"))
                    .expect("capture is not JSON");
                let ids = |key: &str| -> Vec<i32> {
                    doc[key].as_array().expect("ids").iter().map(|v| v.as_i64().expect("id") as i32).collect()
                };
                let (prompt, recorded) = (ids("prompt_ids"), ids("generated_ids"));
                let max_new = recorded
                    .len()
                    .clamp(1, doc["max_new"].as_u64().unwrap_or(4096) as usize)
                    .min(number("LELEKA_REPLAY_MAX_NEW", usize::MAX));
                let greedy = doc["temperature_milli"].as_u64() == Some(0)
                    && doc["repetition_penalty_micro"].as_u64().is_none_or(|v| v == 1_000_000 || v == 0);
                if !greedy {
                    eprintln!("REPLAY #{n}: recorded sampling is not greedy; replayed greedily");
                }
                crate::qwen_forward::quality_force::set(
                    force.then(|| prompt.iter().copied().chain(recorded.iter().copied()).collect()),
                );
                if force {
                    eprintln!("DBG corpus {n} pass={arm_index} begin forced=true");
                }
                let started = std::time::Instant::now();
                let mut first: Option<std::time::Duration> = None;
                let mut out: Vec<i32> = Vec::new();
                let served = stack.serve(
                    &ServeRequest::new(
                        prompt.clone(),
                        max_new,
                        None,
                        7,
                        stack.spec_arm_min_p().unwrap_or(min_p),
                        vec![eos as i32],
                    ),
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
                if force {
                    crate::qwen_forward::quality_force::set(None);
                }
                match served {
                    Ok(outcome) => {
                        let ttft = first.unwrap_or(total);
                        let decode = (total - ttft).as_secs_f64() * 1e3;
                        let agree = out.iter().zip(&recorded).take_while(|(a, b)| a == b).count();
                        if let Some(path) = env::var_os("LELEKA_REPLAY_OUT") {
                            use std::io::Write;
                            let line = format!(
                                "REPLAY-OUT arm={label} #{n} {}\n",
                                out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
                            );
                            let _ = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(path)
                                .and_then(|mut f| f.write_all(line.as_bytes()));
                        }
                        let reused = stack.reused_tokens();
                        let (p_ms, d_ms) = stack.last_timing();
                        let m = stack.ttft_marks();
                        eprintln!(
                            "REPLAY-MARKS #{n} prompt={} reprefill={} ttft_ms={:.1} resumed={:.1} prefilled={:.1} assembled={:.1} first_round={:.1} (stages: resume {:.1}, prefill {:.1}, assemble {:.1}, first round {:.1})",
                            prompt.len(),
                            prompt.len().saturating_sub(reused),
                            ttft.as_secs_f64() * 1e3,
                            m[0],
                            m[1],
                            m[2],
                            m[3],
                            m[0],
                            m[1] - m[0],
                            m[2] - m[1],
                            m[3] - m[2]
                        );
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
    }
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
}

#[path = "backend_original_serve_replay/required_path_fn.rs"]
mod required_path_fn;
#[allow(unused_imports)]
use required_path_fn::required_path;

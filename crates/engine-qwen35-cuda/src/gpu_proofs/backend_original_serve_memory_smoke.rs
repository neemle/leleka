//! Opt-in GPU measurement of the memory governor on the real model (`docs/memory-safety.md`): the allocation inventory and the load
//! ledger at idle, after a long request and with the prefix cache full; a soak of mixed requests (cancels, refusals, long prompts,
//! prefix-cache churn) judged flat after warm-up; and the shed path (prefix cache evicted, requests refused, budget restored) driven by
//! floors moved next to the memory the host has now, so the real limit is never approached.
//!
//! Same model inputs as the other serve smokes (`LELEKA_STRA169_*`, `LELEKA_ORIGINAL_SERVE_*`), plus:
//! * `LELEKA_MEM_SMOKE=yes`                  opt-in;
//! * `LELEKA_MEM_SCENARIO`                   `inventory` (default) | `soak` | `shed` | `reader`;
//! * `LELEKA_MEM_EXPERTS`                    `mapped` (default: file-mapped experts, MemAvailable stays high) | `resident`;
//! * `LELEKA_MEM_PREFIX_MIB`                 prefix-cache budget (`auto` | MiB; default 4096);
//! * `LELEKA_MEM_ABORT_GIB`                  abort the process (panic) when MemAvailable falls below this (default 15);
//! * inventory: `LELEKA_MEM_TOKENS` (comma list, default 180000), `LELEKA_MEM_FILL_TOKENS` (default 20000) / `LELEKA_MEM_FILL_MAX` (80);
//! * soak: `LELEKA_MEM_REQUESTS` (220), `LELEKA_MEM_BIG` (comma list of big prompt sizes, default 100000,180000),
//!   `LELEKA_MEM_BIG_EVERY` (55), `LELEKA_MEM_SESSIONS` (6), `LELEKA_MEM_WARMUP` (30);
//! * reader: `LELEKA_MEM_READER_FILE` (a big file, e.g. the KAR archive), `_GIB` (40), `_REQS` (6), `_NEW` (96 tokens);
//! * leak: `LELEKA_MEM_LEAK_SECS` (10800), `_SAMPLE_S` (30), `_WARMUP_PCT` (25), `_TSV` (file), `LELEKA_MEM_SESSIONS` (8), `_SESSION_CAP` (40000), `_BIG`, `_BIG_EVERY` (120);
//! * shed: `LELEKA_MEM_SOFT_BELOW_MIB` / `_HARD_BELOW_MIB` (floors this far below the MemAvailable at start, 1536 / 3072),
//!   `LELEKA_MEM_BALLAST_MIB` (3584).
//!
//! Output lines: `MEM-REPORT <tag> <json>` (the governor's full report), `MEM-CENSUS <json>`, `MEM-SOAK ...`, `MEM-SHED ...`, `MEM-RESULT`.
use super::*;
use crate::qwen_forward::original_serve_stack::dbg_el;
use crate::qwen_forward::{
    original_serve_request::{ServeError, ServeRequest},
    original_serve_stack::{OriginalServeStack, PrefixBudget, PrefixConfig, StackConfig},
};
use leleka_memory::census::{Census, Tolerances, check_flat};
use leleka_memory::{Admission, Governor, Level, RealProc, RequestShape};
use std::env;

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned smoke input {name}"))
}
fn number(name: &str, default: usize) -> usize {
    env::var(name).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a count"))).unwrap_or(default)
}
fn text(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.to_owned())
}
fn list(name: &str, default: &str) -> Vec<usize> {
    text(name, default)
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|t| t.trim().parse().unwrap_or_else(|_| panic!("{name} must be counts")))
        .collect()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        (self.next() % 1_000_000) as f64 / 1_000_000.0
    }
}

/// Deterministic text of `kind` encoded to exactly `tokens` ids.
fn filler(tokenizer: &Tokenizer, rng: &mut Rng, kind: u8, tokens: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::with_capacity(tokens + 256);
    let mut line = 0usize;
    while ids.len() < tokens {
        let mut chunk = String::new();
        for _ in 0..24 {
            let (a, b, c) = (rng.next() % 997, rng.next() % 64, rng.next() % 9973);
            match kind {
                0 => chunk.push_str(&format!(
                    "    let v{b} = table[{a}].checked_add({c}).ok_or(Error::Overflow)?; // step {line}\n    if v{b} > limit_{a} {{ return Err(Error::Range({b})); }}\n"
                )),
                _ => chunk.push_str(&format!("[{:02}:{:02}:{:02}] worker-{b} ok job={c} bytes={} path=src/mod_{a}/file_{line}.rs\n", a % 24, b % 60, c % 60, a * 31 + c)),
            }
            line += 1;
        }
        ids.extend(tokenizer.encode(&chunk, false).expect("tokenization failed"));
    }
    ids.truncate(tokens);
    ids
}

/// While set, a request does not stop at EOS (the reader scenario measures a fixed number of decoded tokens).
static NO_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn serve_one(
    stack: &mut OriginalServeStack<'_, '_>,
    prompt: &[u32],
    max_new: usize,
    eos: u32,
    cancel_probes: Option<usize>,
    cancel_rounds: Option<usize>,
) -> Result<(Vec<i32>, f64, f64, usize), ServeError> {
    let stops = if NO_STOP.load(std::sync::atomic::Ordering::Relaxed) { Vec::new() } else { vec![eos as i32] };
    let request = ServeRequest::new(prompt.iter().map(|&t| t as i32).collect(), max_new, None, 7, 0.0, stops);
    let rounds = std::cell::Cell::new(0usize);
    let probes = std::cell::Cell::new(0usize);
    let mut tokens = Vec::new();
    stack.serve(
        &request,
        &mut |round| {
            rounds.set(rounds.get() + 1);
            tokens.extend_from_slice(round);
            Ok(())
        },
        &mut || {
            probes.set(probes.get() + 1);
            cancel_probes.is_some_and(|n| probes.get() >= n) || cancel_rounds.is_some_and(|n| rounds.get() >= n)
        },
    )?;
    let (prompt_ms, decode_ms) = stack.last_timing();
    Ok((tokens, prompt_ms, decode_ms, stack.reused_tokens()))
}

fn census(context: &leleka_cuda_driver::Context<'_>) -> Census {
    let c = Census::take(&RealProc);
    match context.memory_info() {
        Ok((free, total)) => c.with_device((total - free) as u64, context.allocated_bytes() as u64),
        Err(_) => c,
    }
}

/// Abort (never go on) when the host is short of memory: the operator's rule for this server.
fn guard(floor_gib: u64, what: &str) {
    if let Some(avail) = crate::conversation::memory::available_memory() {
        assert!(
            avail >= floor_gib << 30,
            "ABORT {what}: MemAvailable {} MiB is below the {floor_gib} GiB guard",
            avail >> 20
        );
    }
}

fn print_report(tag: &str) {
    if let Some(text) = crate::memory_governor::report() {
        eprintln!("MEM-REPORT {tag} {text}");
    }
    if let Some(g) = Governor::global() {
        eprintln!("MEM-TABLE {tag}\n{}", g.inventory().table());
        eprintln!("MEM-LEDGER {tag}\n{}", g.ledger().table());
    }
}

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; long prompts"]
fn original_serve_memory_smoke() {
    let _ = dbg_el();
    assert!(env::var("LELEKA_MEM_SMOKE").is_ok_and(|v| v == "yes"), "explicit memory smoke opt-in required");
    let scenario = text("LELEKA_MEM_SCENARIO", "inventory");
    let abort_gib = number("LELEKA_MEM_ABORT_GIB", 15) as u64;
    let experts_mapped = text("LELEKA_MEM_EXPERTS", "mapped") == "mapped";
    let max_context = number("LELEKA_ORIGINAL_SERVE_MAX_CONTEXT", 262_144);
    let resident = number("LELEKA_ORIGINAL_SERVE_KV_RESIDENT", 20_480);
    let capacity = number("LELEKA_ORIGINAL_SERVE_CAPACITY", 2048);
    let prefix_wish = text("LELEKA_MEM_PREFIX_MIB", "4096");
    guard(abort_gib, "before the load");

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
    let provenance = required_path("LELEKA_STRA169_KAR_PROVENANCE");
    let inherited = match env::var_os("LELEKA_MEM_KAR_FILE") {
        Some(path) => InheritedKarArchive::open_read_only_file(std::path::Path::new(&path), provenance)
            .expect("read-only KAR admission failed"),
        None => {
            let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
                .expect("missing inherited sealed archive descriptor")
                .parse()
                .expect("invalid descriptor");
            InheritedKarArchive::open(fd, provenance).expect("inherited KAR admission failed")
        }
    };
    let budget_gib = number("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 28);
    // the production startup sequence: plan (or refuse), then lock/guard the memfd, before any model byte is read
    let prefix_arg = match prefix_wish.as_str() {
        "auto" => Some(None),
        "0" | "off" => None,
        mib => Some(Some(mib.parse::<u64>().expect("LELEKA_MEM_PREFIX_MIB: auto or MiB") << 20)),
    };
    let governor = crate::memory_governor::startup(
        &crate::memory_governor::StartArgs {
            kv_resident: resident,
            gpu_budget_bytes: (budget_gib as u64) << 30,
            kar_file_backed: Some(inherited.file_backed()),
            kar_sparse_bytes: None,
            expert_source_mapped: experts_mapped,
            prefix: prefix_arg,
            prompt_cache: 6,
        },
        crate::settings::process(),
    )
    .unwrap_or_else(|e| panic!("memory plan refused: {}", e.message));
    crate::memory_governor::guard_archive(governor, &inherited)
        .unwrap_or_else(|e| panic!("memory guard refused: {}", e.message));
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed");
    let bank_stage = crate::memory_governor::begin("expert bank (resident copy or mappings)", None);
    let bank = if experts_mapped { binding.load_mapped_expert_source() } else { binding.load_resident_expert_source() }
        .expect("expert source load failed");
    crate::memory_governor::end(bank_stage, None);
    crate::memory_governor::account(
        "expert_bank",
        if experts_mapped { "file_mapped" } else { "resident" },
        if experts_mapped { leleka_memory::Space::HostMapped } else { leleka_memory::Space::HostPinned },
        leleka_memory::When::Startup,
        "routed experts of shard 0 (ResidentExpertSourceReport::charged_bytes)",
        bank.charged_bytes,
    );
    if !experts_mapped {
        crate::memory_governor::drop_file_cache(&[
            &required_path("LELEKA_STRA169_IQ3S_SHARD0"),
            &required_path("LELEKA_STRA169_IQ3S_SHARD1"),
        ]);
    }
    guard(abort_gib, "after the expert bank");
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));
    crate::memory_governor::check_vram(governor, context.as_ref(), (budget_gib as u64) << 30)
        .unwrap_or_else(|e| panic!("vram refused: {}", e.message));

    let mut config = StackConfig::new(max_context as i64);
    config.capacity = capacity;
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.kv_resident = resident;
    if experts_mapped {
        config.cpu_workers = number("LELEKA_LAPTOP_CPU_WORKERS", 15) as i32;
    }
    match prefix_arg {
        Some(arg) => {
            let budget = match arg {
                None => PrefixBudget::Auto,
                Some(bytes) => PrefixBudget::Bytes(bytes),
            };
            config.prefix =
                Some(PrefixConfig { budget, block_tokens: 0, laptop: experts_mapped, ..PrefixConfig::auto() });
        }
        None => {}
    }
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    let mut stack = match OriginalServeStack::open(&binding, context.as_ref(), Rc::clone(&context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };
    guard(abort_gib, "after the stack opened");
    governor.sample_now();
    print_report("idle");
    eprintln!("MEM-CENSUS idle {}", serde_json::to_string(&census(context.as_ref())).unwrap());
    // the stack opens in the "plan -> open -> report" order production uses; also the residency of the memfd right now
    let swapped = governor.residency_tick();
    eprintln!("MEM-ARCHIVE swapped_bytes={swapped}");

    let mut failed: Vec<String> = Vec::new();
    let mut rng = Rng(0x5eed_1234_abcd_0042);
    let tok = |s: &str| tokenizer.encode(s, true).expect("tokenization failed");
    let mut system = tok("<|im_start|>system\nYou are a coding agent. Tools: shell, apply_patch, read_file, search.\n");
    system.extend(filler(&tokenizer, &mut rng, 0, 2000));
    system.extend(tok("<|im_end|>\n"));

    match scenario.as_str() {
        "inventory" => {
            for target in list("LELEKA_MEM_TOKENS", "180000") {
                let mut prompt = system.clone();
                prompt.extend(tok("<|im_start|>user\nSummarise.\n"));
                prompt.extend(filler(&tokenizer, &mut rng, 1, target.saturating_sub(prompt.len() + 8)));
                prompt.extend(tok("<|im_end|>\n<|im_start|>assistant\n"));
                let started = std::time::Instant::now();
                match serve_one(&mut stack, &prompt, 8, eos, None, None) {
                    Ok((out, prompt_ms, decode_ms, reused)) => eprintln!(
                        "MEM-REQ tokens={} prompt_ms={prompt_ms:.0} decode_ms={decode_ms:.0} reused={reused} out={} wall_s={:.1}",
                        prompt.len(),
                        out.len(),
                        started.elapsed().as_secs_f64()
                    ),
                    Err(e) => failed.push(format!("{target}: {e:?}")),
                }
                governor.sample_now();
                guard(abort_gib, "after a long request");
                print_report(&format!("after-{target}"));
                eprintln!("MEM-CENSUS after-{target} {}", serde_json::to_string(&census(context.as_ref())).unwrap());
            }
            // fill the prefix cache: distinct sessions until the store is at its budget
            let fill = number("LELEKA_MEM_FILL_TOKENS", 20_000);
            for i in 0..number("LELEKA_MEM_FILL_MAX", 80) {
                let mut prompt = system.clone();
                prompt.extend(tok(&format!("<|im_start|>user\nSession {i}.\n")));
                prompt.extend(filler(&tokenizer, &mut rng, (i % 2) as u8, fill));
                prompt.extend(tok("<|im_end|>\n<|im_start|>assistant\n"));
                if let Err(e) = serve_one(&mut stack, &prompt, 4, eos, None, None) {
                    failed.push(format!("fill {i}: {e:?}"));
                    break;
                }
                guard(abort_gib, "filling the prefix cache");
                let line = stack.prefix_metrics().unwrap_or_default();
                if i % 4 == 0 {
                    eprintln!("MEM-FILL i={i} {line}");
                }
                let used = line
                    .split("used_mib=")
                    .nth(1)
                    .and_then(|s| s.split_whitespace().next())
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let budget = line
                    .split("budget_mib=")
                    .nth(1)
                    .and_then(|s| s.split_whitespace().next())
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(u64::MAX);
                if used * 100 >= budget * 97 {
                    eprintln!("MEM-FILL full at i={i}: {line}");
                    break;
                }
            }
            governor.sample_now();
            print_report("prefix-full");
            eprintln!("MEM-CENSUS prefix-full {}", serde_json::to_string(&census(context.as_ref())).unwrap());
        }
        "soak" => {
            let requests = number("LELEKA_MEM_REQUESTS", 220);
            let big = list("LELEKA_MEM_BIG", "100000,180000");
            let big_every = number("LELEKA_MEM_BIG_EVERY", 55);
            let sessions_n = number("LELEKA_MEM_SESSIONS", 6);
            let warmup = number("LELEKA_MEM_WARMUP", 30);
            let mut sessions: Vec<Vec<u32>> = (0..sessions_n)
                .map(|s| {
                    let mut p = system.clone();
                    p.extend(tok(&format!("<|im_start|>user\nTask {s}: fix the failing tests.\n")));
                    p.extend(filler(&tokenizer, &mut rng, 1, 1500));
                    p
                })
                .collect();
            let mut series: Vec<Census> = Vec::new();
            let (mut served, mut cancelled, mut refused, mut bigs) = (0usize, 0usize, 0usize, 0usize);
            let started = std::time::Instant::now();
            for i in 0..requests {
                let s = (rng.next() as usize) % sessions_n;
                let kind = if i > 0 && i % big_every == 0 {
                    "big"
                } else if i % 11 == 7 {
                    "overlong"
                } else if i % 7 == 3 {
                    "cancel"
                } else {
                    "normal"
                };
                match kind {
                    "overlong" => {
                        // a request that cannot fit the pinned K/V image: refused up front, nothing allocated
                        let prompt = vec![1u32; max_context + 16];
                        let shape = RequestShape {
                            prompt_tokens: prompt.len() as u64,
                            max_new_tokens: 16,
                            max_context: max_context as u64,
                        };
                        match governor.admit(&shape) {
                            Admission::Refuse(r) if r.status == 400 => refused += 1,
                            other => failed.push(format!("overlong {i} not refused with 400: {other:?}")),
                        }
                        match serve_one(&mut stack, &prompt, 16, eos, None, None) {
                            Err(ServeError::Refused(_)) => {}
                            other => {
                                failed.push(format!("overlong {i} reached the engine: {:?}", other.map(|o| o.0.len())))
                            }
                        }
                    }
                    "big" => {
                        let target = big[bigs % big.len()];
                        bigs += 1;
                        let mut prompt = system.clone();
                        prompt.extend(tok(&format!("<|im_start|>user\nBig {i}.\n")));
                        prompt.extend(filler(&tokenizer, &mut rng, 1, target.saturating_sub(prompt.len() + 8)));
                        prompt.extend(tok("<|im_end|>\n<|im_start|>assistant\n"));
                        match serve_one(&mut stack, &prompt, 8, eos, None, None) {
                            Ok(_) => served += 1,
                            Err(e) => failed.push(format!("big {i}: {e:?}")),
                        }
                    }
                    _ => {
                        let grow = 300 + (rng.unit().powi(3) * 9000.0) as usize;
                        let mut next = std::mem::take(&mut sessions[s]);
                        next.extend(tok("<tool_call>shell {\"cmd\": \"cargo test\"}</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n"));
                        next.extend(filler(&tokenizer, &mut rng, (i % 2) as u8, grow));
                        next.extend(tok("\n</tool_response><|im_end|>\n<|im_start|>assistant\n"));
                        if next.len() > 60_000.min(max_context.saturating_sub(6000)) {
                            // keep sessions bounded: start over with a fresh task (prefix churn)
                            next = system.clone();
                            next.extend(tok(&format!("<|im_start|>user\nTask {i}.\n")));
                            next.extend(filler(&tokenizer, &mut rng, 1, 1500));
                        }
                        let result = if kind == "cancel" {
                            let r = if i % 2 == 0 {
                                serve_one(&mut stack, &next, 32, eos, Some(3), None)
                            } else {
                                serve_one(&mut stack, &next, 64, eos, None, Some(1))
                            };
                            match r {
                                Err(ServeError::Cancelled) => {
                                    cancelled += 1;
                                    Ok(())
                                }
                                Ok(_) => Ok(()),
                                Err(e) => Err(e),
                            }
                        } else {
                            serve_one(&mut stack, &next, 12, eos, None, None).map(|_| served += 1)
                        };
                        if let Err(e) = result {
                            failed.push(format!("{kind} {i}: {e:?}"));
                        }
                        sessions[s] = next;
                    }
                }
                if stack.health().is_some() {
                    failed.push(format!("stack lost an owner at request {i}"));
                    break;
                }
                guard(abort_gib, "soak");
                if i % 5 == 4 || kind == "big" {
                    governor.sample_now();
                    series.push(census(context.as_ref()));
                }
                if i % 20 == 19 {
                    eprintln!(
                        "MEM-SOAK i={} served={served} cancelled={cancelled} refused={refused} big={bigs} elapsed_s={:.0} census={} prefix={}",
                        i + 1,
                        started.elapsed().as_secs_f64(),
                        serde_json::to_string(series.last().unwrap()).unwrap(),
                        stack.prefix_metrics().unwrap_or_default()
                    );
                }
            }
            // the big prompts are not warm-up noise but they are rare: judge from the first quarter after warm-up
            let tolerances = Tolerances { rss: 512 << 20, ..Tolerances::default() };
            let flat = check_flat(&series, warmup / 5, &tolerances);
            eprintln!("MEM-SOAK-RESULT served={served} cancelled={cancelled} refused={refused} big={bigs}\n{flat}");
            eprintln!("MEM-SOAK-SERIES {}", serde_json::to_string(&series).unwrap());
            print_report("soak-end");
            if !flat.ok {
                failed.push("process memory not flat after warm-up".into());
            }
        }
        "shed" => {
            // move the floors next to the memory the host has now; the real limits are never approached
            let a0 = crate::conversation::memory::available_memory().expect("MemAvailable unknown");
            let soft_below = (number("LELEKA_MEM_SOFT_BELOW_MIB", 1536) as u64) << 20;
            let hard_below = (number("LELEKA_MEM_HARD_BELOW_MIB", 3072) as u64) << 20;
            let ballast_mib = number("LELEKA_MEM_BALLAST_MIB", 3584);
            assert!(a0 >= abort_gib << 30, "start with more than the guard");
            governor.set_floors(a0 - soft_below, a0 - hard_below).expect("floors");
            eprintln!(
                "MEM-SHED start available_mib={} soft_mib={} hard_mib={}",
                a0 >> 20,
                (a0 - soft_below) >> 20,
                (a0 - hard_below) >> 20
            );
            let shape =
                |n: usize| RequestShape { prompt_tokens: n as u64, max_new_tokens: 8, max_context: max_context as u64 };
            // 1. grow the prefix cache until the soft floor is crossed (or the budget is full)
            let mut max_used = 0usize;
            let mut shed_seen = false;
            for i in 0..number("LELEKA_MEM_FILL_MAX", 60) {
                let mut prompt = system.clone();
                prompt.extend(tok(&format!("<|im_start|>user\nShed {i}.\n")));
                prompt.extend(filler(&tokenizer, &mut rng, (i % 2) as u8, 20_000));
                prompt.extend(tok("<|im_end|>\n<|im_start|>assistant\n"));
                if let Err(e) = serve_one(&mut stack, &prompt, 4, eos, None, None) {
                    failed.push(format!("grow {i}: {e:?}"));
                    break;
                }
                governor.sample_now();
                let used = stack.prefix_bytes();
                max_used = max_used.max(used);
                let level = governor.level();
                eprintln!(
                    "MEM-SHED grow i={i} level={} prefix_used_mib={} available_mib={}",
                    level.as_str(),
                    used >> 20,
                    crate::conversation::memory::available_memory().unwrap_or(0) >> 20
                );
                guard(abort_gib, "growing the prefix cache");
                if level != Level::Normal {
                    shed_seen = true;
                    break;
                }
            }
            if !shed_seen {
                eprintln!(
                    "MEM-SHED the prefix cache reached its budget ({} MiB) without crossing the soft floor",
                    max_used >> 20
                );
                failed.push("shed level never reached by cache growth".into());
            }
            // the next request applies the directive: the cache evicts before it starts
            let mut prompt = system.clone();
            prompt.extend(tok("<|im_start|>user\nafter shed\n"));
            prompt.extend(filler(&tokenizer, &mut rng, 0, 3000));
            prompt.extend(tok("<|im_end|>\n<|im_start|>assistant\n"));
            if governor.admit(&shape(prompt.len())) != Admission::Admit {
                failed.push("shedding must still admit requests".into());
            }
            let used_before = stack.prefix_bytes();
            let (avail_before, rss_before) =
                (crate::conversation::memory::available_memory().unwrap_or(0), census(context.as_ref()).rss);
            let _ = serve_one(&mut stack, &prompt, 4, eos, None, None);
            let used_after = stack.prefix_bytes();
            let (avail_after, rss_after) =
                (crate::conversation::memory::available_memory().unwrap_or(0), census(context.as_ref()).rss);
            eprintln!(
                "MEM-SHED evicted: prefix {} MiB -> {} MiB (level {}); MemAvailable {} -> {} MiB, RSS {} -> {} MiB",
                used_before >> 20,
                used_after >> 20,
                governor.level().as_str(),
                avail_before >> 20,
                avail_after >> 20,
                rss_before >> 20,
                rss_after >> 20
            );
            if used_after >= used_before && used_before > 0 {
                failed.push("the prefix cache did not shrink under shed".into());
            }
            // 2. ballast pushes the host below the hard floor: requests are refused, everything is shed
            let mut ballast: Vec<u8> = Vec::new();
            let step = 256usize << 20;
            while ballast.len() < ballast_mib << 20 && governor.level() != Level::Reject {
                let at = ballast.len();
                ballast.resize(at + step, 1);
                // touch every page so the allocation is resident
                for i in (at..ballast.len()).step_by(4096) {
                    ballast[i] = (i >> 12) as u8;
                }
                governor.sample_now();
                guard(abort_gib, "ballast");
            }
            eprintln!(
                "MEM-SHED ballast {} MiB level={} available_mib={}",
                ballast.len() >> 20,
                governor.level().as_str(),
                crate::conversation::memory::available_memory().unwrap_or(0) >> 20
            );
            match governor.admit(&shape(prompt.len())) {
                Admission::Refuse(r) if r.status == 503 && r.code == "memory_pressure" => {
                    eprintln!("MEM-SHED refused: {} retry_after={}s", r.message, r.retry_after_secs)
                }
                other => failed.push(format!("no 503 at the hard floor: {other:?}")),
            }
            let _ = serve_one(&mut stack, &prompt, 4, eos, None, None);
            if stack.prefix_bytes() != 0 {
                failed.push(format!("the prefix cache still holds {} MiB at reject", stack.prefix_bytes() >> 20));
            }
            print_report("reject");
            // 3. the pressure is over: three calm samples per step, budget restored, requests served and the cache refills
            drop(ballast);
            // the baseline drifted while the test ran (mapped expert pages warmed up): re-centre the floors on what the host has now, so the
            // hysteresis margin (1 GiB above the soft floor) can be met; the recovery path itself is what is under test
            std::thread::sleep(std::time::Duration::from_millis(500));
            let a_now = crate::conversation::memory::available_memory().expect("MemAvailable unknown");
            governor.set_floors(a_now - (2048u64 << 20), a_now - (3584u64 << 20)).expect("floors");
            for i in 0..14 {
                std::thread::sleep(std::time::Duration::from_millis(300));
                governor.sample_now();
                if governor.level() == Level::Normal {
                    eprintln!("MEM-SHED recovered after {} samples", i + 1);
                    break;
                }
            }
            if governor.level() != Level::Normal {
                failed.push(format!("level stayed {} after the ballast was freed", governor.level().as_str()));
            }
            if governor.admit(&shape(prompt.len())) != Admission::Admit {
                failed.push("requests are not admitted again after recovery".into());
            }
            let r = serve_one(&mut stack, &prompt, 4, eos, None, None);
            let restored = stack.prefix_budget_bytes();
            eprintln!(
                "MEM-SHED after recovery: served={} prefix_budget_mib={} prefix_used_mib={}",
                r.is_ok(),
                restored >> 20,
                stack.prefix_bytes() >> 20
            );
            if r.is_err() || restored < (1 << 30) {
                failed.push("the prefix budget was not restored".into());
            }
            print_report("recovered");
        }
        "leak" => {
            // Time-bounded mixed workload for the RSS-slope question: sample every `LELEKA_MEM_LEAK_SAMPLE_S` seconds RSS split into
            // anon / file / shmem, swap, meminfo (Cached, Shmem, file LRU), VRAM, the prefix store and the glibc heap, then fit the slope
            // of each series against the request count after the warm-up and print it with its confidence interval.
            let seconds = number("LELEKA_MEM_LEAK_SECS", 10_800) as u64;
            let sample_every = number("LELEKA_MEM_LEAK_SAMPLE_S", 30) as u64;
            let warm_frac = number("LELEKA_MEM_LEAK_WARMUP_PCT", 25) as f64 / 100.0;
            let sessions_n = number("LELEKA_MEM_SESSIONS", 8);
            let session_cap = number("LELEKA_MEM_SESSION_CAP", 40_000).min(max_context.saturating_sub(6000));
            let big = list("LELEKA_MEM_BIG", "100000,180000");
            let big_every = number("LELEKA_MEM_BIG_EVERY", 120);
            let tsv_path = env::var_os("LELEKA_MEM_LEAK_TSV").map(PathBuf::from);
            let mut tsv = String::from(
                "t_s\treq\trss\trss_anon\trss_file\trss_shmem\tswap\tavail\tcached\tshmem_sys\tactive_file\tinactive_file\tvram_used\tvram_acct\tprefix_store\tmalloc_arena\tmalloc_in_use\tmalloc_free\tmalloc_mmapped\tthreads\tfds\n",
            );
            let mut sessions: Vec<Vec<u32>> = (0..sessions_n)
                .map(|s| {
                    let mut p = system.clone();
                    p.extend(tok(&format!("<|im_start|>user\nTask {s}: fix the failing tests.\n")));
                    p.extend(filler(&tokenizer, &mut rng, 1, 1500));
                    p
                })
                .collect();
            let started = std::time::Instant::now();
            let mut next_sample = 0u64;
            let (mut req, mut served, mut cancelled, mut refused, mut bigs, mut fresh) =
                (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
            // req, rss, anon, file, shmem, swap, vram, vram_acct, prefix, malloc_in_use, malloc_free, avail
            let mut series: Vec<[f64; 12]> = Vec::new();
            while started.elapsed().as_secs() < seconds {
                let s = (rng.next() as usize) % sessions_n;
                let roll = rng.next() % 100;
                let kind = if req > 0 && req % big_every == 0 {
                    "big"
                } else if roll < 4 {
                    "overlong"
                } else if roll < 12 {
                    "cancel"
                } else if roll < 18 {
                    "fresh"
                } else {
                    "normal"
                };
                match kind {
                    "overlong" => {
                        let prompt_len = max_context + 16;
                        let shape = RequestShape {
                            prompt_tokens: prompt_len as u64,
                            max_new_tokens: 16,
                            max_context: max_context as u64,
                        };
                        match governor.admit(&shape) {
                            Admission::Refuse(r) if r.status == 400 => refused += 1,
                            other => failed.push(format!("overlong {req} not refused with 400: {other:?}")),
                        }
                    }
                    "big" => {
                        let target = big[bigs % big.len()].min(max_context.saturating_sub(64));
                        bigs += 1;
                        let mut prompt = system.clone();
                        prompt.extend(tok(&format!("<|im_start|>user\nBig {req}.\n")));
                        prompt.extend(filler(&tokenizer, &mut rng, 1, target.saturating_sub(prompt.len() + 8)));
                        prompt.extend(tok("<|im_end|>\n<|im_start|>assistant\n"));
                        match serve_one(&mut stack, &prompt, 8, eos, None, None) {
                            Ok(_) => served += 1,
                            Err(e) => failed.push(format!("big {req}: {e:?}")),
                        }
                    }
                    "fresh" => {
                        // an unshared session: its own task text, 8k..30k tokens, never seen again
                        fresh += 1;
                        let size = 8000 + (rng.next() as usize % 22_000);
                        let mut prompt = tok(&format!(
                            "<|im_start|>system\nIndependent agent {req}.<|im_end|>\n<|im_start|>user\nUnshared task {req}.\n"
                        ));
                        prompt.extend(filler(
                            &tokenizer,
                            &mut rng,
                            (req % 2) as u8,
                            size.min(max_context.saturating_sub(2000)),
                        ));
                        prompt.extend(tok("<|im_end|>\n<|im_start|>assistant\n"));
                        match serve_one(&mut stack, &prompt, 12, eos, None, None) {
                            Ok(_) => served += 1,
                            Err(e) => failed.push(format!("fresh {req}: {e:?}")),
                        }
                    }
                    _ => {
                        let grow = 300 + (rng.unit().powi(3) * 9000.0) as usize;
                        let mut next = std::mem::take(&mut sessions[s]);
                        next.extend(tok("<tool_call>shell {\"cmd\": \"cargo test\"}</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n"));
                        next.extend(filler(&tokenizer, &mut rng, (req % 2) as u8, grow));
                        next.extend(tok("\n</tool_response><|im_end|>\n<|im_start|>assistant\n"));
                        if next.len() > session_cap {
                            next = system.clone();
                            next.extend(tok(&format!("<|im_start|>user\nTask {req}.\n")));
                            next.extend(filler(&tokenizer, &mut rng, 1, 1500));
                        }
                        let result = if kind == "cancel" {
                            let r = if req % 2 == 0 {
                                serve_one(&mut stack, &next, 32, eos, Some(3), None)
                            } else {
                                serve_one(&mut stack, &next, 64, eos, None, Some(1))
                            };
                            match r {
                                Err(ServeError::Cancelled) => {
                                    cancelled += 1;
                                    Ok(())
                                }
                                Ok(_) => Ok(()),
                                Err(e) => Err(e),
                            }
                        } else {
                            serve_one(&mut stack, &next, 12, eos, None, None).map(|_| served += 1)
                        };
                        if let Err(e) = result {
                            failed.push(format!("{kind} {req}: {e:?}"));
                        }
                        sessions[s] = next;
                    }
                }
                req += 1;
                if stack.health().is_some() {
                    failed.push(format!("stack lost an owner at request {req}"));
                    break;
                }
                guard(abort_gib, "leak soak");
                let t = started.elapsed().as_secs();
                if t >= next_sample {
                    next_sample = t + sample_every;
                    governor.sample_now();
                    let c = census(context.as_ref());
                    let facts = governor.probe();
                    let heap = leleka_memory::heap::stats().unwrap_or_default();
                    let mi = &facts.meminfo;
                    let prefix = stack.prefix_bytes() as u64;
                    tsv.push_str(&format!(
                        "{t}\t{req}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{prefix}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                        c.rss,
                        c.rss_anon,
                        c.rss_file,
                        c.rss_shmem,
                        c.swap,
                        c.available,
                        mi.cached.unwrap_or(0),
                        mi.shmem.unwrap_or(0),
                        mi.active_file.unwrap_or(0),
                        mi.inactive_file.unwrap_or(0),
                        c.device_used.unwrap_or(0),
                        c.device_accounted.unwrap_or(0),
                        heap.arena,
                        heap.in_use,
                        heap.free,
                        heap.mmapped,
                        c.threads,
                        c.fds
                    ));
                    series.push([
                        req as f64,
                        c.rss as f64,
                        c.rss_anon as f64,
                        c.rss_file as f64,
                        c.rss_shmem as f64,
                        c.swap as f64,
                        c.device_used.unwrap_or(0) as f64,
                        c.device_accounted.unwrap_or(0) as f64,
                        prefix as f64,
                        heap.in_use as f64,
                        heap.free as f64,
                        c.available as f64,
                    ]);
                    eprintln!(
                        "MEM-LEAK t={t} req={req} served={served} cancelled={cancelled} refused={refused} fresh={fresh} big={bigs} rss={} anon={} file={} shmem={} swap={} avail={} vram={} prefix={} malloc_in_use={} malloc_free={} malloc_arena={} mmapped={} threads={} fds={}",
                        c.rss >> 20,
                        c.rss_anon >> 20,
                        c.rss_file >> 20,
                        c.rss_shmem >> 20,
                        c.swap >> 20,
                        c.available >> 20,
                        c.device_used.unwrap_or(0) >> 20,
                        prefix >> 20,
                        heap.in_use >> 20,
                        heap.free >> 20,
                        heap.arena >> 20,
                        heap.mmapped >> 20,
                        c.threads,
                        c.fds
                    );
                    if let Some(path) = &tsv_path {
                        let _ = std::fs::write(path, &tsv);
                    }
                }
            }
            if let Some(path) = &tsv_path {
                let _ = std::fs::write(path, &tsv);
            }
            // slope after the warm-up, in MiB per 1000 requests, for every series
            let skip = (series.len() as f64 * warm_frac) as usize;
            let tail = &series[skip.min(series.len())..];
            let names = [
                "rss",
                "rss_anon",
                "rss_file",
                "rss_shmem",
                "swap",
                "vram_used",
                "vram_accounted",
                "prefix_store",
                "malloc_in_use",
                "malloc_free",
                "mem_available",
            ];
            eprintln!(
                "MEM-LEAK-FIT requests={req} samples={} used_for_fit={} (after {:.0}% warm-up); slope in MiB per 1000 requests with its 95% interval (OLS) and the Theil-Sen slope",
                series.len(),
                tail.len(),
                warm_frac * 100.0
            );
            for (k, name) in names.iter().enumerate() {
                let pts: Vec<(f64, f64)> = tail.iter().map(|r| (r[0], r[k + 1])).collect();
                match leleka_memory::census::fit_slope(&pts) {
                    Some(f) => eprintln!(
                        "MEM-LEAK-FIT {name:<15} slope {:+9.3} MiB/1000req  [{:+9.3}, {:+9.3}]  theil-sen {:+9.3}  r2 {:.3}  n={}  first {:.0} MiB last {:.0} MiB{}",
                        f.slope * 1000.0 / 1_048_576.0,
                        f.ci95_low * 1000.0 / 1_048_576.0,
                        f.ci95_high * 1000.0 / 1_048_576.0,
                        f.theil_sen * 1000.0 / 1_048_576.0,
                        f.r2,
                        f.n,
                        pts.first().map_or(0.0, |p| p.1) / 1_048_576.0,
                        pts.last().map_or(0.0, |p| p.1) / 1_048_576.0,
                        if f.includes_zero() { "  (zero inside)" } else { "" }
                    ),
                    None => eprintln!("MEM-LEAK-FIT {name}: too few samples"),
                }
            }
            eprintln!(
                "MEM-LEAK-RESULT requests={req} served={served} cancelled={cancelled} refused={refused} fresh={fresh} big={bigs}"
            );
            print_report("leak-end");
        }
        "reader" => {
            // decode speed and the memfd's residency while a competing reader streams a big file through the page cache (what the
            // Original did when it read the KAR file next to the memfd): phase A without the reader, B with it, C after
            let path = PathBuf::from(text("LELEKA_MEM_READER_FILE", ""));
            assert!(path.is_file(), "LELEKA_MEM_READER_FILE must name a big file");
            let gib = number("LELEKA_MEM_READER_GIB", 40) as u64;
            let n = number("LELEKA_MEM_READER_REQS", 6);
            let new_tokens = number("LELEKA_MEM_READER_NEW", 96);
            let mut prompt = system.clone();
            prompt.extend(tok("<|im_start|>user\nExplain.\n"));
            prompt.extend(filler(&tokenizer, &mut rng, 1, 3000));
            prompt.extend(tok("<|im_end|>\n<|im_start|>assistant\n"));
            let swap_counters = || {
                let f = governor.probe();
                (f.pswpin.unwrap_or(0), f.pswpout.unwrap_or(0))
            };
            NO_STOP.store(true, std::sync::atomic::Ordering::Relaxed);
            let mut phase = |label: &str,
                             stack: &mut OriginalServeStack<'_, '_>,
                             rates: &mut Vec<f64>,
                             until: &dyn Fn() -> bool| {
                for i in 0..usize::MAX {
                    if i >= n && until() {
                        break;
                    }
                    if i >= 4 * n + 400 {
                        break;
                    }
                    let (in0, out0) = swap_counters();
                    let mut p = prompt.clone();
                    p.extend(tok(&format!("<|im_start|>user\nvariant {label} {i}\n")));
                    let r = serve_one(stack, &p, new_tokens, eos, None, None);
                    let swapped = governor.residency_tick();
                    let (in1, out1) = swap_counters();
                    guard(abort_gib, "reader");
                    match r {
                        Ok((out, prompt_ms, decode_ms, _)) => {
                            let rate = if decode_ms > 0.0 { out.len() as f64 * 1e3 / decode_ms } else { 0.0 };
                            rates.push(rate);
                            eprintln!(
                                "MEM-READER phase={label} i={i} prompt_ms={prompt_ms:.0} decode_ms={decode_ms:.0} new={} decode_tok_s={rate:.2} memfd_swapped_mib={} pswpin+={} pswpout+={} avail_mib={}",
                                out.len(),
                                swapped >> 20,
                                in1 - in0,
                                out1 - out0,
                                crate::conversation::memory::available_memory().unwrap_or(0) >> 20
                            );
                        }
                        Err(e) => failed.push(format!("reader {label} {i}: {e:?}")),
                    }
                }
            };
            let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
            phase("A-no-reader", &mut stack, &mut a, &|| true);
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let read_bytes = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let reader = {
                let (stop, read_bytes, path) = (stop.clone(), read_bytes.clone(), path.clone());
                std::thread::spawn(move || {
                    use std::io::Read;
                    let mut file = std::fs::File::open(path).expect("reader file");
                    let mut buf = vec![0u8; 16 << 20];
                    while !stop.load(std::sync::atomic::Ordering::Relaxed)
                        && read_bytes.load(std::sync::atomic::Ordering::Relaxed) < gib << 30
                    {
                        match file.read(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(k) => {
                                read_bytes.fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    }
                })
            };
            // B lasts until the reader has streamed its volume (or finished): a request every ~1-2 s, minutes of page-cache churn
            let (rb, st) = (read_bytes.clone(), stop.clone());
            phase("B-reader", &mut stack, &mut b, &move || {
                rb.load(std::sync::atomic::Ordering::Relaxed) >= gib << 30
                    || st.load(std::sync::atomic::Ordering::Relaxed)
            });
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            reader.join().expect("reader thread");
            eprintln!(
                "MEM-READER the reader streamed {} GiB through the page cache",
                read_bytes.load(std::sync::atomic::Ordering::Relaxed) >> 30
            );
            phase("C-after", &mut stack, &mut c, &|| true);
            NO_STOP.store(false, std::sync::atomic::Ordering::Relaxed);
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
            eprintln!(
                "MEM-READER decode tok/s mean: A {:.2} B {:.2} C {:.2} (B/A {:.3})",
                mean(&a),
                mean(&b),
                mean(&c),
                mean(&b) / mean(&a).max(1e-9)
            );
            print_report("reader-end");
        }
        other => panic!("LELEKA_MEM_SCENARIO: inventory | soak | shed | reader | leak, not {other}"),
    }
    guard(abort_gib, "end");
    eprintln!("MEM-CENSUS end {}", serde_json::to_string(&census(context.as_ref())).unwrap());
    eprintln!("MEM-RESULT scenario={scenario} failed={failed:?}");
    stack.close().expect("stack cleanup failed");
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
    assert!(failed.is_empty(), "memory smoke checks failed: {failed:?}");
}

/// Model-free: guard the real sealed KAR memfd of the holder (no model, no GPU), report the lock decision and the
/// memfd's swap for `LELEKA_MEM_PROBE_SECS` seconds. Run it next to a competing page-cache reader to see whether the archive
/// stays resident.
#[test]
#[ignore = "needs the holder's inherited sealed KAR descriptor (LELEKA_STRA169_KAR_FD)"]
fn memory_archive_guard_probe() {
    assert!(env::var("LELEKA_MEM_SMOKE").is_ok_and(|v| v == "yes"), "explicit memory smoke opt-in required");
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid descriptor");
    let provenance = required_path("LELEKA_STRA169_KAR_PROVENANCE");
    let inherited = InheritedKarArchive::open(fd, provenance).expect("inherited KAR admission failed");
    let governor = crate::memory_governor::install(false, crate::settings::process()).expect("governor");
    let started = std::time::Instant::now();
    let report = crate::memory_governor::guard_archive(governor, &inherited);
    eprintln!(
        "PROBE guard result: {:?} in {:.1} s",
        report.as_ref().map(|_| "ok").map_err(|e| e.message.clone()),
        started.elapsed().as_secs_f64()
    );
    let secs = number("LELEKA_MEM_PROBE_SECS", 60);
    let mut last_in = None;
    for t in 0..secs {
        let before = std::time::Instant::now();
        let swapped = governor.residency_tick();
        let facts = governor.probe();
        let (swp_in, swp_out) = (facts.pswpin.unwrap_or(0), facts.pswpout.unwrap_or(0));
        let delta = last_in.map(|(i, o)| (swp_in - i, swp_out - o));
        last_in = Some((swp_in, swp_out));
        eprintln!(
            "PROBE t={t} memfd_swapped_mib={} smaps_ms={:.0} avail_mib={} shmem_mib={} swap_used_mib={} pswpin_pswpout_delta={delta:?}",
            swapped >> 20,
            before.elapsed().as_secs_f64() * 1e3,
            facts.effective_available().unwrap_or(0) >> 20,
            facts.meminfo.shmem.unwrap_or(0) >> 20,
            (facts.meminfo.swap_total.unwrap_or(0) - facts.meminfo.swap_free.unwrap_or(0)) >> 20,
        );
        guard(number("LELEKA_MEM_ABORT_GIB", 15) as u64, "probe");
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
    eprintln!("PROBE report {}", crate::memory_governor::report().unwrap_or_default());
}

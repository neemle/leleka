//! Time-to-first-token study of the agent regime on the real model (`claude/ttft`): the cost of a short prompt suffix
//! after a cache hit, by suffix length, with every stage of the request timed (`OriginalServeStack::ttft_marks`).
//!
//! `original_serve_ttft_sweep`: one captured prompt of at least `LELEKA_SWEEP_CONTEXT` tokens (default 52000; from the
//! capture directory `LELEKA_REPLAY_DIR`) is read cold once up to a node of the cache; then requests that extend the
//! node by `k` tokens (`LELEKA_SWEEP_KS`, default 1,16,64,128,256,340,512,1024) are served three times each, so every
//! one resumes at the same node and reads exactly `k + 1` tokens. Per request: `SWEEP k= rep= reused= reprefill=
//! ttft_ms= marks...`, and the stack's own `DBG profile request:` lines (with `LELEKA_SERVE_PROFILE=1`) give the spans
//! inside each stage.
//!
//! Inputs: those of the replay (`LELEKA_ORIGINAL_SERVE_REPLAY=yes`, model, expert tier, `LELEKA_REPLAY_CAPACITY`,
//! `LELEKA_REPLAY_PREFIX_MIB`, `LELEKA_ORIGINAL_SERVE_RT_DIR`), `LELEKA_SWEEP_MAX_NEW` (4).
use super::super::qwen_forward::original_serve_stack::dbg_el;
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, PathBuf, PrefixCacheOptions, PrefixTail, Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc,
    Receiver, RecentIds, RuntimeConfig, SHARD0, SHARD1, Sha256, SupportedModelTuple, SyncSender, SystemClock,
    Tokenizer, Usage, VerifiedGgufFile, WindowWitness, config, load,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};
use crate::qwen_forward::{
    original_serve_request::ServeRequest,
    original_serve_stack::{OriginalServeStack, PrefixBudget, PrefixConfig, StackConfig},
};
use std::env;

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned input {name}"))
}

fn count_env(name: &str, default: usize) -> usize {
    env::var(name).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a count"))).unwrap_or(default)
}

/// The first captured prompt of at least `LELEKA_SWEEP_CONTEXT` tokens.
fn find_base_prompt() -> Vec<i32> {
    let dir = required_path("LELEKA_REPLAY_DIR");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("capture directory unreadable")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("req-") && n.ends_with(".json"))
        })
        .collect();
    files.sort();
    let want = count_env("LELEKA_SWEEP_CONTEXT", 52_000);
    let mut base: Option<Vec<i32>> = None;
    for file in &files {
        let doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(file).expect("capture unreadable")).expect("capture is not JSON");
        let prompt: Vec<i32> =
            doc["prompt_ids"].as_array().expect("ids").iter().map(|v| v.as_i64().expect("id") as i32).collect();
        if prompt.len() >= want {
            base = Some(prompt);
            break;
        }
    }
    base.expect("no captured prompt is long enough for the sweep")
}

/// The bound model with its resident expert source; the archive handle stays alive beside it.
struct Loaded {
    binding: ModelBinding,
    eos: u32,
    _inherited: InheritedKarArchive,
}

fn load_sweep_binding() -> Loaded {
    let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
        .expect("missing inherited sealed archive descriptor")
        .parse()
        .expect("invalid descriptor");
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact binding failed");
    let eos = *artifact.tokenizer().special_ids.get("tokenizer.ggml.eos_token_id").expect("verified EOS absent");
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
    Loaded { binding, eos, _inherited: inherited }
}

fn sweep_stack_config() -> StackConfig {
    let mut config = StackConfig::new(count_env("LELEKA_REPLAY_MAX_CONTEXT", 262_144) as i64);
    config.capacity = count_env("LELEKA_REPLAY_CAPACITY", 2048);
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    let mib = env::var("LELEKA_REPLAY_PREFIX_MIB").unwrap_or_else(|_| "auto".into());
    config.prefix = Some(PrefixConfig {
        budget: if mib == "auto" {
            PrefixBudget::Auto
        } else {
            PrefixBudget::Bytes(mib.parse::<u64>().expect("LELEKA_REPLAY_PREFIX_MIB: auto or MiB") << 20)
        },
        ..PrefixConfig::auto()
    });
    config
}

fn sweep_ks() -> Vec<usize> {
    env::var("LELEKA_SWEEP_KS")
        .map(|v| v.split(',').map(|t| t.trim().parse().expect("LELEKA_SWEEP_KS: counts")).collect())
        .unwrap_or_else(|_| vec![1, 16, 64, 128, 256, 340, 512, 1024])
}

/// Serve the first `n` tokens of `base` and print the `SWEEP` line with every stage timed.
fn sweep_serve(
    stack: &mut OriginalServeStack<'_, '_>,
    (base, max_new, eos): (&[i32], usize, u32),
    (n, label): (usize, &str),
) {
    let prompt = base[..n].to_vec();
    let started = std::time::Instant::now();
    let mut first: Option<f64> = None;
    let served = stack.serve(
        &ServeRequest::greedy(prompt, max_new, 7, 0.0, vec![eos as i32]),
        &mut |_round| {
            if first.is_none() {
                first = Some(started.elapsed().as_secs_f64() * 1e3);
            }
            Ok(())
        },
        &mut || false,
    );
    match served {
        Ok(_) => eprintln!("{}", sweep_line(stack, (n, label), first.unwrap_or(f64::NAN))),
        Err(e) => panic!("SWEEP {label} failed: {e:?} health={:?}", stack.health()),
    }
}

/// The `SWEEP` line of a served request: time to the first round and every stage between the marks.
fn sweep_line(stack: &OriginalServeStack<'_, '_>, (n, label): (usize, &str), ttft_ms: f64) -> String {
    let m = stack.ttft_marks();
    let reused = stack.reused_tokens();
    format!(
        "SWEEP {label} n={n} reused={reused} reprefill={} ttft_ms={ttft_ms:.1} resume_ms={:.1} prefill_ms={:.1} \
         assemble_ms={:.1} first_round_ms={:.1}",
        n - reused,
        m[0],
        m[1] - m[0],
        m[2] - m[1],
        m[3] - m[2]
    )
}

/// The cache node the sweep extends: a node every `capacity` tokens (and every 8192 for the coarse capacity), so N
/// is a multiple of both.
fn sweep_node(base_len: usize, ks: &[usize]) -> usize {
    let max_k = ks.iter().copied().max().unwrap_or(0);
    let node = (base_len.saturating_sub(max_k + 8) / 8192) * 8192;
    assert!(node >= 8192 && node + max_k + 2 <= base_len, "the base prompt is too short");
    node
}

/// The cold read, the same prompt warm, then every suffix length `reps` times.
fn run_sweep(
    stack: &mut OriginalServeStack<'_, '_>,
    shared: (&[i32], usize, u32),
    (node, ks, reps): (usize, &[usize], usize),
) {
    // the cold read builds the nodes (the last grid point at or below `node + 100` is `node`)
    sweep_serve(stack, shared, (node + 101, "cold"));
    sweep_serve(stack, shared, (node + 101, "warm-same"));
    for rep in 0..reps {
        for &k in ks {
            sweep_serve(stack, shared, (node + k + 1, &format!("k={k} rep={rep}")));
        }
    }
}

#[test]
#[ignore = "one explicitly scheduled inherited KAR+MTP load and GPU; time-to-first-token sweep"]
fn original_serve_ttft_sweep() {
    let _ = dbg_el();
    assert!(env::var("LELEKA_ORIGINAL_SERVE_REPLAY").is_ok_and(|v| v == "yes"), "explicit replay opt-in required");
    let base = find_base_prompt();
    let ks = sweep_ks();
    let max_new = count_env("LELEKA_SWEEP_MAX_NEW", 4);
    let reps = count_env("LELEKA_SWEEP_REPS", 3);
    let loaded = load_sweep_binding();
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let budget = count_env("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 24) << 30;
    let context = Rc::new(device.create_context(budget).expect("bounded Context unavailable"));
    let config = sweep_stack_config();
    let capacity = config.capacity;
    eprintln!(
        "SWEEP config: base prompt {} tokens, capacity {capacity}, ks {ks:?}, reps {reps}, tier {:?}",
        base.len(),
        config.expert_tier
    );
    let mut stack = match OriginalServeStack::open(&loaded.binding, context.as_ref(), Rc::clone(&context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };
    let node = sweep_node(base.len(), &ks);
    run_sweep(&mut stack, (base.as_slice(), max_new, loaded.eos), (node, &ks, reps));
    eprintln!("SWEEP done: node {node}");
    stack.close().expect("stack cleanup failed");
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
}

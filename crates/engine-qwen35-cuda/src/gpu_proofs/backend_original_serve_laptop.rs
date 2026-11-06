//! Opt-in real-model bench of the Original serve stack in the laptop profile (docs/laptop-profile.md): the
//! low-RAM sources instead of the server's resident ones, and fixed pre-tokenized prompts so the Original
//! (`strata generate --serve`, `GEN <max_new> <ids>`) can be run on exactly the same token IDs.
//!
//! * `LELEKA_LAPTOP_BENCH=yes`                        explicit opt-in (one GPU, one model load);
//! * `LELEKA_STRA169_IQ3S_SHARD0`, `_SHARD1`           the pinned GGUF shards;
//! * `LELEKA_LAPTOP_KAR_FILE` (read-only regular file, `InheritedKarArchive::open_read_only_file`) or
//!   `LELEKA_STRA169_KAR_FD` (the sealed memfd), and `LELEKA_STRA169_KAR_PROVENANCE`;
//! * `LELEKA_STRA169_MTP_PACK`, `LELEKA_STRA169_MTP_STAGING`;
//! * `LELEKA_LAPTOP_EXPERTS` = `mapped` (default: read-only shared mapping of shard 0, the Original's
//!   `--mmap-experts` with the GGUF in place) or `resident` (the 50 GB RAM copy of the server profile);
//! * `LELEKA_LAPTOP_PROMPT_IDS`                       file, one comma-separated token-ID line per prompt;
//! * optional `LELEKA_LAPTOP_MAX_NEW` (128), `_REPEAT` (2), `_SPEC_MIN_P` (0.5, setup.py's), `_CPU_WORKERS` (7: the Original's default on an
//!   8-core CPU, one core for the host loop), `_MAX_CONTEXT` (8192), `LELEKA_ORIGINAL_SERVE_CAPACITY` (2048),
//!   `LELEKA_ORIGINAL_SERVE_BUDGET_GIB` (15), `LELEKA_ORIGINAL_SERVE_KV_RESIDENT` (default window),
//!   `LELEKA_ORIGINAL_SERVE_RT_DIR`, and the VRAM expert tier's `LELEKA_ORIGINAL_SERVE_EXPERT_*` switches.
//!
//! * laptop-opt additions: `LELEKA_LAPTOP_PREFIX_MIB` (`auto` | MiB: the cross-session prefix cache replaces the conversation
//!   cache), `LELEKA_LAPTOP_SEQUENCE` (comma-separated prompt indices served in this order, `repeat` times, instead of file
//!   order) and `LELEKA_LAPTOP_SOAK_S` (keep serving the sequence until this many seconds have passed, then stop at a request
//!   boundary), `LELEKA_LAPTOP_SKIP_FAILED=1` (log a failed request and stop instead of panicking, for soaks).
//!
//! Prints one `LAPTOP request` line per request (prompt tokens, TTFT, prompt and decode phase wall time, prefill
//! and decode tok/s) and the output IDs of the first pass. Greedy, no penalties, EOS stops.
//!
//! Run: `cargo test -p leleka-engine-qwen35-cuda --features cuda-driver[,sm86] --release -- --ignored --nocapture
//! original_serve_laptop_bench`.
use super::*;
use crate::qwen_forward::{
    original_serve_engine::ServeOutcome,
    original_serve_request::{ServeError, ServeRequest},
    original_serve_stack::{OriginalServeStack, StackConfig},
};
use std::env;

fn required_path(name: &str) -> PathBuf {
    env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("missing operator-owned bench input {name}"))
}

fn number(name: &str, default: usize) -> usize {
    env::var(name).ok().map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be a count"))).unwrap_or(default)
}

/// `VmRSS`, `VmHWM`, `RssAnon`, `RssFile`, `RssShmem`, `VmLck`, `VmPin` of this process in MiB.
fn memory_line() -> String {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut out = Vec::new();
    for key in ["VmRSS:", "VmHWM:", "RssAnon:", "RssFile:", "RssShmem:", "VmLck:", "VmPin:", "VmSwap:"] {
        if let Some(line) = text.lines().find(|l| l.starts_with(key)) {
            let kib: u64 = line.split_ascii_whitespace().nth(1).and_then(|v| v.parse().ok()).unwrap_or(0);
            out.push(format!("{}={}MiB", key.trim_end_matches(':'), kib / 1024));
        }
    }
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    for key in ["MemAvailable:", "SwapFree:"] {
        if let Some(line) = meminfo.lines().find(|l| l.starts_with(key)) {
            let kib: u64 = line.split_ascii_whitespace().nth(1).and_then(|v| v.parse().ok()).unwrap_or(0);
            out.push(format!("{}={}MiB", key.trim_end_matches(':'), kib / 1024));
        }
    }
    out.join(" ")
}

fn elapsed(start: std::time::Instant) -> f64 {
    start.elapsed().as_secs_f64()
}

/// The pinned shards, verified.
fn verify_shards(start: std::time::Instant) -> (VerifiedGgufFile, VerifiedGgufFile) {
    let shard0 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD0"), SHARD0)
        .expect("pinned shard0 verification failed");
    let shard1 = VerifiedGgufFile::open(&required_path("LELEKA_STRA169_IQ3S_SHARD1"), SHARD1)
        .expect("pinned shard1 verification failed");
    eprintln!("LAPTOP load: shards verified in {:.1} s; {}", elapsed(start), memory_line());
    (shard0, shard1)
}

/// The inherited KAR archive: a read-only file or the sealed memfd.
fn open_inherited() -> InheritedKarArchive {
    let provenance = required_path("LELEKA_STRA169_KAR_PROVENANCE");
    match env::var_os("LELEKA_LAPTOP_KAR_FILE") {
        Some(path) => InheritedKarArchive::open_read_only_file(std::path::Path::new(&path), provenance)
            .expect("read-only KAR admission failed"),
        None => {
            let fd: u32 = env::var("LELEKA_STRA169_KAR_FD")
                .expect("LELEKA_LAPTOP_KAR_FILE or LELEKA_STRA169_KAR_FD")
                .parse()
                .expect("invalid descriptor");
            InheritedKarArchive::open(fd, provenance).expect("inherited KAR admission failed")
        }
    }
}

/// The bound model with its expert source loaded; the archive handle stays alive beside it.
struct Loaded {
    binding: ModelBinding,
    eos: u32,
    _inherited: InheritedKarArchive,
}

/// Bind the pinned artifact to the KAR and MTP inputs, then load the expert source of `LELEKA_LAPTOP_EXPERTS`.
fn bind_laptop(start: std::time::Instant) -> Loaded {
    let (shard0, shard1) = verify_shards(start);
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1).expect("pinned artifact binding failed");
    let eos = *artifact.tokenizer().special_ids.get("tokenizer.ggml.eos_token_id").expect("verified EOS absent");
    let inherited = open_inherited();
    let mut binding = ModelBinding::from_artifact_with_inherited_kar_mtp(
        artifact,
        &inherited,
        &required_path("LELEKA_STRA169_MTP_PACK"),
        &required_path("LELEKA_STRA169_MTP_STAGING"),
    )
    .expect("actual pinned KAR+MTP binding failed");
    eprintln!(
        "LAPTOP load: KAR ({}) + MTP bound at {:.1} s; {}",
        if inherited.file_backed() { "read-only file" } else { "sealed memfd" },
        elapsed(start),
        memory_line()
    );
    load_experts(&mut binding, start);
    Loaded { binding, eos, _inherited: inherited }
}

fn load_experts(binding: &mut ModelBinding, start: std::time::Instant) {
    let experts = env::var("LELEKA_LAPTOP_EXPERTS").unwrap_or_else(|_| "mapped".to_owned());
    let report = match experts.as_str() {
        "mapped" => binding.load_mapped_expert_source().expect("mapped expert source load failed"),
        "resident" => binding.load_resident_expert_source().expect("resident expert source load failed"),
        other => panic!("LELEKA_LAPTOP_EXPERTS must be mapped or resident, not {other}"),
    };
    eprintln!(
        "LAPTOP load: experts {experts} ({} bytes, file_mapped={}) at {:.1} s; {}",
        report.source_bytes,
        report.file_mapped,
        elapsed(start),
        memory_line()
    );
}

/// Experimental: a process geometry of N cells instead of the trained 262144 (the Original sizes its KV by
/// --max-context). Unscaled RoPE; must precede the first CUDA context user.
fn configure_cells() {
    if let Ok(cells) = env::var("LELEKA_LAPTOP_CELLS") {
        let cells: usize = cells.parse().expect("LELEKA_LAPTOP_CELLS must be a count");
        leleka_cuda_driver::configure_serving_context(cells, &Default::default()).expect("serving context refused");
        eprintln!("LAPTOP config: process geometry {cells} cells (experimental)");
    }
}

/// The cross-session prefix cache of `LELEKA_LAPTOP_PREFIX_MIB` (`auto` or MiB), when set.
fn laptop_prefix() -> Option<crate::qwen_forward::original_serve_stack::PrefixConfig> {
    use crate::qwen_forward::original_serve_stack::{PrefixBudget, PrefixConfig};
    let v = env::var("LELEKA_LAPTOP_PREFIX_MIB").ok()?;
    let budget = match v.as_str() {
        "auto" => PrefixBudget::Auto,
        other => PrefixBudget::Bytes(other.parse::<u64>().expect("LELEKA_LAPTOP_PREFIX_MIB: auto or MiB") << 20),
    };
    Some(PrefixConfig {
        budget,
        block_tokens: number("LELEKA_LAPTOP_PREFIX_BLOCK", 0),
        laptop: true,
        ..PrefixConfig::auto()
    })
}

fn laptop_stack_config() -> StackConfig {
    let mut config = StackConfig::new(number("LELEKA_LAPTOP_MAX_CONTEXT", 8192) as i64);
    config.capacity = number("LELEKA_ORIGINAL_SERVE_CAPACITY", 2048);
    config.cpu_workers = number("LELEKA_LAPTOP_CPU_WORKERS", 7) as i32;
    if let Ok(v) = env::var("LELEKA_ORIGINAL_SERVE_KV_RESIDENT") {
        config.kv_resident = v.parse().expect("LELEKA_ORIGINAL_SERVE_KV_RESIDENT must be a count");
    }
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    // LELEKA_LAPTOP_PROMPT_CACHE=0 reads every request from the empty prompt (the stack default is --prompt-cache 6)
    if env::var("LELEKA_LAPTOP_PROMPT_CACHE").is_ok_and(|v| v == "0") {
        config.conversation = None;
    }
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    if let Some(prefix) = laptop_prefix() {
        config.prefix = Some(prefix);
    }
    config
}

fn read_prompts() -> Vec<Vec<i32>> {
    std::fs::read_to_string(required_path("LELEKA_LAPTOP_PROMPT_IDS"))
        .expect("prompt id file unreadable")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|t| t.trim().parse().expect("token id")).collect())
        .collect()
}

/// The parameters every request of the bench shares.
struct Plan {
    max_new: usize,
    repeat: usize,
    /// setup.py's `--spec-min-p 0.5` (the draft-probability floor; greedy output does not depend on it)
    spec_min_p: f32,
    eos: u32,
}

fn laptop_request(ids: Vec<i32>, plan: &Plan) -> ServeRequest {
    ServeRequest::new(
        ids,
        plan.max_new,
        None,
        7,
        plan.spec_min_p,
        crate::qwen_forward::original_serve_request::original_stop_tokens(plan.eos),
    )
}

/// `LELEKA_LAPTOP_ARMS` (see backend_original_serve_arms.rs): first-request A/B of the expert tier's policies; every
/// prompt of `LELEKA_LAPTOP_ORDER` (default: file order) once per arm from a first-request tier state, `repeat` times.
fn run_arms(stack: &mut OriginalServeStack<'_, '_>, prompts: &[Vec<i32>], plan: &Plan, arms: &str) {
    let arms = super::original_serve_arms::parse_arms(arms);
    let order: Vec<usize> = env::var("LELEKA_LAPTOP_ORDER")
        .map(|v| v.split(',').map(|t| t.trim().parse().expect("LELEKA_LAPTOP_ORDER: indices")).collect())
        .unwrap_or_else(|_| (0..prompts.len()).collect());
    for rep in 0..plan.repeat {
        for (k, &index) in order.iter().enumerate() {
            for arm in super::original_serve_arms::arms_for(&arms, k + rep) {
                let request = laptop_request(prompts[index].clone(), plan);
                super::original_serve_arms::serve_arm(
                    stack,
                    &arm,
                    &request,
                    &format!("p{} rep{rep}", index + 1),
                    &format!("prompt={}", prompts[index].len()),
                );
            }
        }
    }
}

/// The serving sequence and the soak limits.
struct Soak {
    sequence: Vec<usize>,
    soak_s: f64,
    skip_failed: bool,
}

fn soak_settings(prompt_count: usize) -> Soak {
    let sequence: Vec<usize> = env::var("LELEKA_LAPTOP_SEQUENCE")
        .map(|v| v.split(',').map(|t| t.trim().parse().expect("LELEKA_LAPTOP_SEQUENCE: indices")).collect())
        .unwrap_or_else(|_| (0..prompt_count).collect());
    assert!(sequence.iter().all(|&i| i < prompt_count), "LELEKA_LAPTOP_SEQUENCE index out of range");
    let soak_s: f64 =
        env::var("LELEKA_LAPTOP_SOAK_S").ok().map(|v| v.parse().expect("LELEKA_LAPTOP_SOAK_S")).unwrap_or(0.0);
    let skip_failed = env::var("LELEKA_LAPTOP_SKIP_FAILED").is_ok_and(|v| v == "1");
    Soak { sequence, soak_s, skip_failed }
}

/// Progress of the serving passes.
struct SoakRun {
    served_from: std::time::Instant,
    done_requests: usize,
}

/// The wall times of one request in milliseconds: time to the first round, the whole request, and the stack's
/// own prompt and decode phases.
struct RequestTimes {
    ttft: f64,
    total: f64,
    prompt_ms: f64,
    decode_ms: f64,
}

/// The `LAPTOP request` line of one served request.
fn request_line(
    (index, pass): (usize, usize),
    (prompt_len, out_len, rounds): (usize, usize, usize),
    times: &RequestTimes,
    run: &SoakRun,
) -> String {
    let RequestTimes { ttft, total, prompt_ms, decode_ms } = *times;
    let prefill = if prompt_ms > 0.0 { prompt_len as f64 * 1e3 / prompt_ms } else { 0.0 };
    let decode = if decode_ms > 0.0 { out_len as f64 * 1e3 / decode_ms } else { 0.0 };
    format!(
        "LAPTOP request p{} pass={pass} prompt={} produced={} rounds={} \
         ttft_ms={ttft:.1} prompt_ms={prompt_ms:.1}                         \
         decode_ms={decode_ms:.1} total_ms={total:.1} prefill_tok_s={prefill:.1} decode_tok_s={decode:.2} t={:.1}; {}",
        index + 1,
        prompt_len,
        out_len,
        rounds,
        run.served_from.elapsed().as_secs_f64(),
        memory_line()
    )
}

/// Serve `request`, collecting its tokens and the wall times (the stack's phase times are read after the serve).
fn serve_timed(
    stack: &mut OriginalServeStack<'_, '_>,
    request: &ServeRequest,
) -> (Result<ServeOutcome, ServeError>, Vec<i32>, RequestTimes) {
    let mut out = Vec::new();
    let begun = std::time::Instant::now();
    let mut first = None;
    let served = stack.serve(
        request,
        &mut |round| {
            if first.is_none() {
                first = Some(begun.elapsed());
            }
            out.extend_from_slice(round);
            Ok(())
        },
        &mut || false,
    );
    let total = begun.elapsed().as_secs_f64() * 1e3;
    let ttft = first.map_or(total, |d| d.as_secs_f64() * 1e3);
    let (prompt_ms, decode_ms) = stack.last_timing();
    (served, out, RequestTimes { ttft, total, prompt_ms, decode_ms })
}

/// Serve prompt `index` of `pass`; false when a failed request ended the soak (`LELEKA_LAPTOP_SKIP_FAILED=1`).
fn serve_index(
    stack: &mut OriginalServeStack<'_, '_>,
    (index, pass): (usize, usize),
    (ids, plan, soak): (&[i32], &Plan, &Soak),
    run: &mut SoakRun,
) -> bool {
    let request = laptop_request(ids.to_vec(), plan);
    let (served, out, times) = serve_timed(stack, &request);
    match served {
        Ok(outcome) => {
            run.done_requests += 1;
            eprintln!("{}", request_line((index, pass), (ids.len(), out.len(), outcome.rounds), &times, run));
            if let Some(stats) = stack.expert_tier_stats() {
                eprintln!("LAPTOP tier p{} pass={pass}: {}", index + 1, stats.describe());
            }
            if pass == 0 {
                let line = out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
                eprintln!("LAPTOP output p{}: {line}", index + 1);
            }
            true
        }
        Err(e) if soak.skip_failed => {
            let done = run.done_requests;
            eprintln!(
                "LAPTOP failed p{} pass={pass} after {done} requests: {e:?} health={:?}; {}",
                index + 1,
                stack.health(),
                memory_line()
            );
            false
        }
        Err(e) => panic!("request p{} pass {pass} failed: {e:?} health={:?}", index + 1, stack.health()),
    }
}

/// Serve the sequence `repeat` times, then keep going until the soak time has passed (at a request boundary).
fn serve_passes(stack: &mut OriginalServeStack<'_, '_>, prompts: &[Vec<i32>], plan: &Plan, soak: &Soak) -> SoakRun {
    let mut run = SoakRun { served_from: std::time::Instant::now(), done_requests: 0 };
    'passes: for pass in 0.. {
        if pass >= plan.repeat && (soak.soak_s <= 0.0 || run.served_from.elapsed().as_secs_f64() >= soak.soak_s) {
            break;
        }
        for &index in &soak.sequence {
            if pass >= plan.repeat && run.served_from.elapsed().as_secs_f64() >= soak.soak_s {
                break 'passes;
            }
            if !serve_index(stack, (index, pass), (&prompts[index], plan, soak), &mut run) {
                break 'passes;
            }
        }
    }
    run
}

/// The context goes after the stack that borrowed it has been closed.
fn close_context(context: Rc<leleka_cuda_driver::Context<'_>>) {
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
}

#[test]
#[ignore = "one explicitly scheduled real-model load and GPU (laptop profile)"]
fn original_serve_laptop_bench() {
    assert!(env::var("LELEKA_LAPTOP_BENCH").is_ok_and(|v| v == "yes"), "explicit laptop bench opt-in required");
    let start = std::time::Instant::now();
    let loaded = bind_laptop(start);
    configure_cells();
    let budget_gib = number("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 15);
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let context = Rc::new(device.create_context(budget_gib << 30).expect("bounded Context unavailable"));
    let config = laptop_stack_config();
    eprintln!(
        "LAPTOP config: capacity {} cpu_workers {} max_context {} kv_resident {} budget {budget_gib} GiB tier {:?}",
        config.capacity, config.cpu_workers, config.max_context, config.kv_resident, config.expert_tier
    );
    let mut stack = match OriginalServeStack::open(&loaded.binding, context.as_ref(), Rc::clone(&context), config) {
        Ok(stack) => stack,
        Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
    };
    eprintln!("LAPTOP load: stack open at {:.1} s; {}", elapsed(start), memory_line());

    let prompts = read_prompts();
    let (max_new, repeat) = (number("LELEKA_LAPTOP_MAX_NEW", 128), number("LELEKA_LAPTOP_REPEAT", 2).max(1));
    let spec_min_p: f32 =
        env::var("LELEKA_LAPTOP_SPEC_MIN_P").ok().map(|v| v.parse().expect("LELEKA_LAPTOP_SPEC_MIN_P")).unwrap_or(0.5);
    let plan = Plan { max_new, repeat, spec_min_p, eos: loaded.eos };
    if let Ok(arms) = env::var("LELEKA_LAPTOP_ARMS") {
        run_arms(&mut stack, &prompts, &plan, &arms);
        stack.close().expect("stack cleanup failed");
        return close_context(context);
    }
    let run = serve_passes(&mut stack, &prompts, &plan, &soak_settings(prompts.len()));
    let (done, secs) = (run.done_requests, run.served_from.elapsed().as_secs_f64());
    eprintln!("LAPTOP done: {done} requests in {secs:.1} s; {}", memory_line());
    stack.close().expect("stack cleanup failed");
    close_context(context);
}

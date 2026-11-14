//! The knobs and the scripted workload of the prefix-cache smoke (identical for every mode).
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, OriginalServeStack, PathBuf, PrefixBudget, PrefixCacheOptions, PrefixConfig, PrefixTail,
    Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc, Receiver, RecentIds, Rng, RuntimeConfig, ServeError,
    ServeRequest, Session, Sha256, StackConfig, SupportedModelTuple, SyncSender, SystemClock, Tokenizer, Usage,
    VerifiedGgufFile, WindowWitness, env, filler, number, text,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};

/// What the operator asked for.
pub(super) struct Plan {
    pub(super) mode: String,
    pub(super) scenario: String,
    pub(super) verify: String,
    pub(super) shared_n: usize,
    pub(super) sessions_n: usize,
    pub(super) turns_n: usize,
    start_n: usize,
    grow_n: usize,
    end_n: usize,
    pub(super) max_new: usize,
    pub(super) capacity: usize,
    pub(super) max_context: usize,
    pub(super) resident: usize,
    pub(super) laptop: bool,
}
impl Plan {
    pub(super) fn from_env() -> Plan {
        let mode = text("LELEKA_PFX_MODE", "prefix");
        let scenario = text("LELEKA_PFX_SCENARIO", "grid");
        let verify = text("LELEKA_PFX_VERIFY", "none");
        let (shared_n, sessions_n, turns_n) =
            (number("LELEKA_PFX_SHARED", 8000), number("LELEKA_PFX_SESSIONS", 3), number("LELEKA_PFX_TURNS", 3));
        let (start_n, grow_n, end_n) =
            (number("LELEKA_PFX_START", 2000), number("LELEKA_PFX_GROW", 2500), number("LELEKA_PFX_END", 40_000));
        let max_new = number("LELEKA_PFX_MAX_NEW", 16);
        let capacity = number("LELEKA_PFX_CAPACITY", 2048);
        let max_context = number("LELEKA_ORIGINAL_SERVE_MAX_CONTEXT", 262_144);
        let resident = number("LELEKA_ORIGINAL_SERVE_KV_RESIDENT", 20_480);
        let laptop = env::var("LELEKA_PFX_LAPTOP").is_ok_and(|v| v == "yes");
        Plan {
            mode,
            scenario,
            verify,
            shared_n,
            sessions_n,
            turns_n,
            start_n,
            grow_n,
            end_n,
            max_new,
            capacity,
            max_context,
            resident,
            laptop,
        }
    }
}
/// The sessions, the order of their requests and the size each turn adds.
pub(super) struct Workload {
    pub(super) rng: Rng,
    pub(super) sessions: Vec<Session>,
    pub(super) order: Vec<usize>,
    pub(super) grow: Vec<Vec<usize>>,
}
/// `turns_n` requests per session, random interleaving; tool outputs are heavy tailed and scaled so a session's
/// last request is about `end_n` tokens long.
fn agent_order(plan: &Plan, rng: &mut Rng, first_len: usize) -> (Vec<usize>, Vec<Vec<usize>>) {
    let (turns_n, sessions_n) = (plan.turns_n, plan.sessions_n);
    let mut grow: Vec<Vec<usize>> = vec![Vec::new(); sessions_n];
    let total_grow = plan.end_n.saturating_sub(first_len);
    for g in grow.iter_mut() {
        let raw: Vec<f64> = (1..turns_n).map(|_| 0.05 + rng.unit().powi(3) * 6.0).collect();
        let sum: f64 = raw.iter().sum();
        *g = raw.iter().map(|r| ((r / sum) * total_grow as f64) as usize).map(|x| x.max(64)).collect();
    }
    let mut order: Vec<usize> = Vec::new();
    let mut left = vec![turns_n; sessions_n];
    while left.iter().any(|&l| l > 0) {
        let s = (rng.next() as usize) % sessions_n;
        if left[s] > 0 {
            left[s] -= 1;
            order.push(s);
        }
    }
    (order, grow)
}
/// `sessions_n` interleaved sessions, `turns_n` times, each turn adding `grow_n` tokens.
fn grid_order(plan: &Plan) -> (Vec<usize>, Vec<Vec<usize>>) {
    let grow = vec![vec![plan.grow_n; plan.turns_n.saturating_sub(1)]; plan.sessions_n];
    let mut order: Vec<usize> = Vec::new();
    for _ in 0..plan.turns_n {
        order.extend(0..plan.sessions_n);
    }
    (order, grow)
}
fn build_sessions(tokenizer: &Tokenizer, plan: &Plan, rng: &mut Rng, system: &[u32]) -> Vec<Session> {
    let tok = |s: &str, special: bool| tokenizer.encode(s, special).expect("tokenization failed");
    let mut sessions: Vec<Session> = Vec::new();
    for s in 0..plan.sessions_n {
        let mut prompt = system.to_vec();
        prompt.extend(tok(&format!("<|im_start|>user\nTask {s}: fix the failing tests in module {s}.\n"), true));
        prompt.extend(filler(tokenizer, rng, 1, plan.start_n));
        prompt.extend(tok("<|im_end|>\n<|im_start|>assistant\n", true));
        sessions.push(Session { prompt, turn: 0 });
    }
    sessions
}
pub(super) fn build(plan: &Plan, tokenizer: &Tokenizer) -> Workload {
    let mut rng = Rng(0x5eed_1234_abcd_0001);
    let tok = |s: &str, special: bool| tokenizer.encode(s, special).expect("tokenization failed");
    let t0 = std::time::Instant::now();
    let mut system = tok(
        "<|im_start|>system\nYou are a coding agent. Tools: shell, apply_patch, read_file, search. \
         Repository notes follow.\n",
        true,
    );
    system.extend(filler(tokenizer, &mut rng, 0, plan.shared_n.saturating_sub(system.len() + 4)));
    system.extend(tok("<|im_end|>\n", true));
    let sessions = build_sessions(tokenizer, plan, &mut rng, &system);
    // the order of requests and the size each turn adds
    let (order, grow) =
        if plan.scenario == "agent" { agent_order(plan, &mut rng, sessions[0].prompt.len()) } else { grid_order(plan) };
    eprintln!(
        "PFX workload: mode={} scenario={} sessions={} turns={} shared={} first_prompt={} requests={} \
         built_in={:.1}s",
        plan.mode,
        plan.scenario,
        plan.sessions_n,
        plan.turns_n,
        system.len(),
        sessions[0].prompt.len(),
        order.len(),
        t0.elapsed().as_secs_f64()
    );
    Workload { rng, sessions, order, grow }
}

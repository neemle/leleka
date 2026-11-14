//! The replay: the pinned model loaded once, then one fresh stack per arm over it.
use super::arm_flags::{self, ArmShape};
use super::load::{self, number};
use super::pass::Replay;
use super::{
    Arc, AtomicBool, AtomicU64, BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    CacheCounts, Clock, ContractError, DeferredTail, Digest, Driver, Duration, ErrorCode, EvaluationMeasurement,
    EvaluationObserver, ExperimentalConfig, ExpertSource, FinishReason, GenerationEvent, GenerationRequest,
    GenerationSink, GenerationStream, GenerationTerminal, InferenceMode, InheritedKarArchive, InputBindingError,
    KarArchiveRef, KarExpertLevels, KarExpertSource, KarExpertSourceConfig, LOAD_CONFIG_VERSION, LoadedModel,
    MeasurementFailure, ModelBinding, ModelDescriptor, Mutex, Ordering, OriginalServeChoice, OriginalServeMode,
    OriginalServeOptions, OriginalServeStack, PathBuf, PrefixBudget, PrefixCacheOptions, PrefixConfig, PrefixTail,
    Qwen4ExpArtifact, Qwen35Cuda, Qwen35CudaStart, Rc, Receiver, RecentIds, Reply, RuntimeConfig, ServeError,
    ServeRequest, Sha256, StackConfig, SupportedModelTuple, SyncSender, SystemClock, Tokenizer, Usage,
    VerifiedGgufFile, WindowWitness, config, dbg_el, env, pass,
};
#[cfg(feature = "preview-path")]
use super::{
    DenseWeightCache, Dimension, InputConstants, Instant, KarPleCache, MoeWeightCache, MtpDecoder, MtpWindowError,
    MtpWindowSpec, OutputStage, Position, QwenForward, QwenSession, ResidentConversations, ResidentPolicy,
    TargetStepProduct, TokenId,
};
use crate::qwen_forward::original_serve_stack::TailMode;

fn tail_mode(arm: &str) -> TailMode {
    match arm {
        "prompt" => TailMode::Prompt,
        "reply" => TailMode::Reply,
        "off" => TailMode::Off,
        other => panic!("replay arm mode: conv | off | prompt | reply, not {other}"),
    }
}
fn arm_config(shape: &ArmShape) -> StackConfig {
    let mut config = StackConfig::new(number("LELEKA_REPLAY_MAX_CONTEXT", 262_144) as i64);
    config.capacity = shape.capacity;
    if let Some(on) = shape.tiers {
        config.loan_tiers = on;
    }
    // the Original's draft vocabulary (the MTP pack directory); unset = the full head, as the daemon did without
    // --mtp-rt-dir
    config.rt_directory = env::var_os("LELEKA_ORIGINAL_SERVE_RT_DIR").map(PathBuf::from);
    config.expert_tier = crate::qwen_forward::original_serve_residency::ExpertTierConfig::from_environment()
        .expect("invalid LELEKA_ORIGINAL_SERVE_EXPERT_* / PCIE / ADAPT setting");
    if let (Ok(mib), true) = (env::var("LELEKA_REPLAY_PREFIX_MIB"), shape.mode != "conv") {
        config.prefix = Some(PrefixConfig {
            tail: tail_mode(&shape.mode),
            budget: if mib == "auto" {
                PrefixBudget::Auto
            } else {
                PrefixBudget::Bytes(mib.parse::<u64>().expect("LELEKA_REPLAY_PREFIX_MIB: auto or MiB") << 20)
            },
            block_tokens: shape.block,
            ..PrefixConfig::auto()
        });
    }
    config
}
/// (label, arm) of every pass: a warm-up with arm 0, then reps x arms rotated per repetition.
fn pass_plan(spec_arms: &[String], reps: usize) -> Vec<(String, Option<String>)> {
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
    passes
}
/// The loaded model and the captured requests every arm replays.
struct Model<'a> {
    binding: &'a ModelBinding,
    context: &'a Rc<leleka_cuda_driver::Context<'a>>,
    files: &'a [PathBuf],
    dir: &'a PathBuf,
    eos: u32,
}
impl Model<'_> {
    /// The stack configuration of an arm, and the draft floor of its requests.
    fn config(&self, shape: &ArmShape) -> (StackConfig, f32) {
        let config = arm_config(shape);
        let min_p: f32 = env::var("LELEKA_REPLAY_SPEC_MIN_P")
            .ok()
            .map(|v| v.parse().expect("LELEKA_REPLAY_SPEC_MIN_P"))
            .unwrap_or(0.0);
        eprintln!(
            "REPLAY config: {} requests from {:?}, capacity {}, spec_min_p {min_p}, prefix cache {}, tier {:?}",
            self.files.len(),
            self.dir,
            config.capacity,
            config.prefix.is_some(),
            config.expert_tier
        );
        (config, min_p)
    }
    fn run_arm(&self, arm_index: usize, label: &str, arm: &str) {
        let shape = arm_flags::parse(arm, &|| number("LELEKA_REPLAY_CAPACITY", 2048));
        shape.flags.apply();
        eprintln!(
            "REPLAY-ARM start label={label} mode={} capacity={} block={} tiers={}",
            shape.mode,
            shape.capacity,
            shape.block,
            shape.tiers.map_or("default", |on| if on { "on" } else { "off" })
        );
        let (config, min_p) = self.config(&shape);
        let mut stack =
            match OriginalServeStack::open(self.binding, self.context.as_ref(), Rc::clone(self.context), config) {
                Ok(stack) => stack,
                Err(failure) => panic!("the Original serve stack did not open: {}", failure.describe()),
            };
        let spec_arms = stack.spec_arms();
        let reps = number("LELEKA_REPLAY_REPS", 1).max(1);
        // LELEKA_REPLAY_FORCE=1: every request decodes along its RECORDED tokens (teacher forcing, `quality_force`), so
        // all arms read the same path and, with LELEKA_TRACE_LOGPROBS=16 and LELEKA_BRINGUP_TRACE, print the top-16
        // rows that `scripts/quality/q_tail_gate.py` compares (the arm index plays the corpus pass).
        let force = env::var("LELEKA_REPLAY_FORCE").is_ok_and(|v| v == "1");
        let replay = Replay { files: self.files, eos: self.eos, force, min_p, arm_index, label };
        for (pass_no, (pass_label, arm)) in pass_plan(&spec_arms, reps).iter().enumerate() {
            replay.pass(&mut stack, (pass_no, pass_label), arm.as_deref(), &spec_arms);
        }
        stack.close().expect("stack cleanup failed");
    }
}
pub(super) fn run() {
    let _ = dbg_el();
    assert!(env::var("LELEKA_ORIGINAL_SERVE_REPLAY").is_ok_and(|v| v == "yes"), "explicit replay opt-in required");
    let (dir, files) = load::captures();
    let (binding, eos) = load::pinned();
    let driver = Driver::load().expect("CUDA driver load failed");
    let device = driver.device(0).expect("CUDA device 0 unavailable");
    let budget = number("LELEKA_ORIGINAL_SERVE_BUDGET_GIB", 24) << 30;
    let context = Rc::new(device.create_context(budget).expect("bounded Context unavailable"));
    let arms = load::arms();
    let model = Model { binding: &binding, context: &context, files: &files, dir: &dir, eos };
    for (arm_index, (label, arm)) in arms.iter().enumerate() {
        model.run_arm(arm_index, label, arm);
    }
    Rc::try_unwrap(context).ok().expect("context still borrowed").close().expect("context cleanup failed");
}

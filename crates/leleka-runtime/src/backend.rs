//! Native and explicitly selected experimental CUDA owner actor.
//! CUDA owners and borrowed buffers remain ordinary locals on that thread.
pub use crate::model_binding::qwen4exp_kar_ple::InheritedKarArchive;
use crate::{
    model_binding::qwen4exp_input::{InputBindingError, InputConstants, ModelBinding},
    qwen_forward::{
        contract::{Dimension, Position, TokenId},
        dense_weight_cache::DenseWeightCache,
        executor::{QwenForward, TargetStepProduct},
        kar_ple_cache::KarPleCache,
        moe_weight_cache::MoeWeightCache,
        mtp_decode::{MtpDecoder, MtpWindowError, MtpWindowSpec},
        output::OutputStage,
        session::QwenSession,
    },
};
use leleka_backend_api::{
    BACKEND_API_VERSION, Backend, BackendCapabilities, BackendError, BackendIdentity,
    ContractError, ErrorCode, FinishReason, GenerationEvent, GenerationRequest, GenerationSink,
    GenerationStream, GenerationTerminal, InferenceMode, LOAD_CONFIG_VERSION, LoadedModel,
    ModelDescriptor, RuntimeConfig, SupportedModelTuple, Usage,
};
use leleka_cuda_driver::Driver;
use leleka_model_format::{gguf::VerifiedGgufFile, qwen4exp::Qwen4ExpArtifact};
use leleka_tokenizer::Tokenizer;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};

const SHARD0: &str = "sha256:4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3";
const SHARD1: &str = "sha256:316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113";
// SHA256(raw32 shard0 digest || raw32 shard1 digest), independently computed.
const MODEL_DIGEST: &str =
    "sha256:80d5e3333801cedbca81a5c19c24ed6bb48fd56977acd190318f66b23a1766a3";
// SHA256 of the newline-terminated profile declaration documented below.
// leleka-native-v1\nmodel=<MODEL_DIGEST without prefix>\nqsa=fp16\nmtp=none\ngreedy=ordered-finite-logits\n
const MODE_DIGEST: &str = "sha256:82b774f9c0daaf4290ae96b079224efea7da49dae74770cb32db3da69e4e3eb5";
const KAR_PROFILE: &str = "qwen-iq3-s-l2-v4-ple";
const NATIVE_MTP_PROFILE: &str = "qwen4exp-native-mtp-v1";
const KAR_MTP_PROFILE: &str = "qwen4exp-kar-ple-mtp-v1";
const PROMPT_LIMIT: usize = 1024 * 1024;
const FRAME_LIMIT: usize = 64 * 1024;
const OUTPUT_LIMIT: u32 = 4096;
const QUEUE: usize = 16;
const REPLY_TIMEOUT: Duration = Duration::from_secs(1200);
// Explicit KAR/MTP files require private copies and complete pinned admission
// after the base GGUF hashes. Their cold physical load has a separate finite
// budget; ordinary controls and Native stay unchanged.
const KAR_LOAD_REPLY_TIMEOUT: Duration = Duration::from_secs(7200);
const BACKPRESSURE_TIMEOUT: Duration = Duration::from_secs(30);
const GENERATION_TIMEOUT: Duration = Duration::from_secs(24 * 60 * 60);
static INSTANCE: AtomicU64 = AtomicU64::new(1);

/// Operator-owned files must remain immutable until explicit unload.
pub struct NativeBackendConfig {
    pub shard0: PathBuf,
    pub shard1: PathBuf,
    pub gpu_device_ordinal: u32,
    pub gpu_budget_bytes: u64,
    pub context_tokens: u32,
    /// Local archive and private staging parent; never sourced from RPCs.
    pub kar_ple_source: Option<(PathBuf, PathBuf)>,
    /// Explicit presealed operator handle; mutually exclusive with kar_ple_source.
    pub kar_ple_inherited: Option<InheritedKarArchive>,
    /// Fixed draft pack and its private staging parent, operator supplied only.
    pub mtp_source: Option<(PathBuf, PathBuf)>,
}

/// Provenance only: this descriptor does not attest a successful load.
pub fn pinned_model_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        family: "qwen4exp".into(),
        architecture: "qwen4exp".into(),
        artifact_digest: MODEL_DIGEST.into(),
        weight_format: "gguf:iq3_s".into(),
    }
}

pub fn spawn_backend(config: NativeBackendConfig) -> Result<Box<dyn Backend>, BackendError> {
    if config.context_tokens == 0
        || config.context_tokens > 262_144
        || config.gpu_budget_bytes == 0
        || usize::try_from(config.gpu_budget_bytes).is_err()
        || i32::try_from(config.gpu_device_ordinal).is_err()
        || (config.kar_ple_source.is_some() && config.kar_ple_inherited.is_some())
    {
        return Err(invalid("invalid native resource configuration"));
    }
    let (tx, rx) = mpsc::sync_channel(QUEUE);
    let shared = Arc::new(Shared {
        ready: AtomicBool::new(false),
        shutdown: AtomicBool::new(false),
        active: Mutex::new(None),
    });
    let kar_configured = config.kar_ple_source.is_some() || config.kar_ple_inherited.is_some();
    let mtp_configured = config.mtp_source.is_some();
    let worker_shared = Arc::clone(&shared);
    let instance = INSTANCE.fetch_add(1, Ordering::Relaxed);
    thread::Builder::new()
        .name("leleka-cuda-owner".into())
        .spawn(move || {
            let _guard = OwnerGuard(Arc::clone(&worker_shared));
            owner(config, rx, &worker_shared, instance);
        })
        .map_err(|_| unavailable("native owner thread unavailable"))?;
    Ok(Box::new(Proxy {
        tx,
        shared,
        seen: HashSet::new(),
        kar_configured,
        mtp_configured,
    }))
}

struct Active {
    id: String,
    cancel: Arc<AtomicBool>,
}
struct Shared {
    ready: AtomicBool,
    shutdown: AtomicBool,
    active: Mutex<Option<Active>>,
}
struct Proxy {
    tx: SyncSender<Command>,
    shared: Arc<Shared>,
    seen: HashSet<String>,
    kar_configured: bool,
    mtp_configured: bool,
}
type Reply<T> = SyncSender<Result<T, BackendError>>;
enum Command {
    Load(ModelDescriptor, RuntimeConfig, Reply<LoadedModel>),
    Generate(
        LoadedModel,
        GenerationRequest,
        Arc<AtomicBool>,
        Reply<GenerationStream>,
    ),
    Unload(LoadedModel, Reply<()>),
}
impl Proxy {
    fn idle(&self) -> Result<(), BackendError> {
        if self.shared.shutdown.load(Ordering::Acquire) {
            return Err(unavailable("native owner stopped"));
        }
        if self
            .shared
            .active
            .lock()
            .map_err(|_| unavailable("native owner state unavailable"))?
            .is_some()
        {
            return Err(exhausted("native generation is active"));
        }
        Ok(())
    }
    fn send(&self, command: Command) -> Result<(), BackendError> {
        self.tx.try_send(command).map_err(|error| match error {
            mpsc::TrySendError::Full(_) => exhausted("native control queue is full"),
            mpsc::TrySendError::Disconnected(_) => unavailable("native owner stopped"),
        })
    }
    fn wait<T>(&self, reply: Receiver<Result<T, BackendError>>) -> Result<T, BackendError> {
        self.wait_with_timeout(reply, REPLY_TIMEOUT)
    }
    fn wait_with_timeout<T>(
        &self,
        reply: Receiver<Result<T, BackendError>>,
        timeout: Duration,
    ) -> Result<T, BackendError> {
        match reply.recv_timeout(timeout) {
            Ok(result) => result,
            Err(_) => {
                // A late/uncertain operation is never retried on this owner.
                self.shared.shutdown.store(true, Ordering::Release);
                cancel_active(&self.shared);
                Err(unavailable("native operation outcome unavailable"))
            }
        }
    }
}
impl Backend for Proxy {
    fn identity(&self) -> BackendIdentity {
        BackendIdentity {
            name: "leleka-native".into(),
            implementation_version: "0.1.0-fp16-qsa-explicit-modes".into(),
            api_version: BACKEND_API_VERSION,
        }
    }
    fn capabilities(&self) -> BackendCapabilities {
        let models = if self.shared.ready.load(Ordering::Acquire)
            && !self.shared.shutdown.load(Ordering::Acquire)
        {
            vec![SupportedModelTuple {
                family: "qwen4exp".into(),
                architecture: "qwen4exp".into(),
                weight_format: "gguf:iq3_s".into(),
            }]
        } else {
            Vec::new()
        };
        BackendCapabilities {
            supported_models: models,
            max_concurrent_generations: 1,
            supports_cancellation: true,
            supports_tool_call_streaming: false,
        }
    }
    fn load(
        &mut self,
        model: ModelDescriptor,
        config: RuntimeConfig,
    ) -> Result<LoadedModel, BackendError> {
        validate_load(&model, &config)?;
        validate_kar_selection(&config, self.kar_configured)?;
        validate_mtp_selection(&config, self.mtp_configured)?;
        self.idle()?;
        let timeout = if requires_kar(&config.inference_mode)
            || matches!(config.inference_mode, InferenceMode::ExperimentalMtp { .. })
        {
            KAR_LOAD_REPLY_TIMEOUT
        } else {
            REPLY_TIMEOUT
        };
        let (tx, rx) = mpsc::sync_channel(1);
        self.send(Command::Load(model, config, tx))?;
        self.wait_with_timeout(rx, timeout)
    }
    fn start_generation(
        &mut self,
        model: &LoadedModel,
        request: GenerationRequest,
    ) -> Result<GenerationStream, BackendError> {
        validate_request(&request)?;
        validate_handle(model)?;
        self.idle()?;
        if !self.shared.ready.load(Ordering::Acquire) {
            return Err(unavailable("native model is not ready"));
        }
        if self.seen.contains(&request.request_id) {
            return Err(invalid("generation request was already accepted"));
        }
        if self.seen.len() == 256 {
            return Err(exhausted("generation identity registry is full"));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        *self
            .shared
            .active
            .lock()
            .map_err(|_| unavailable("native owner state unavailable"))? = Some(Active {
            id: request.request_id.clone(),
            cancel: Arc::clone(&cancel),
        });
        let id = request.request_id.clone();
        let (tx, rx) = mpsc::sync_channel(1);
        if let Err(error) = self.send(Command::Generate(model.clone(), request, cancel, tx)) {
            clear_active(&self.shared);
            return Err(error);
        }
        let result = self.wait(rx);
        if result.is_ok() {
            self.seen.insert(id);
        } else {
            clear_active(&self.shared);
        }
        result
    }
    fn cancel(&mut self, request_id: &str) -> Result<(), BackendError> {
        let active = self
            .shared
            .active
            .lock()
            .map_err(|_| unavailable("native owner state unavailable"))?;
        match active.as_ref() {
            Some(active) if active.id == request_id => {
                active.cancel.store(true, Ordering::Release);
                Ok(())
            }
            _ => Err(invalid("generation is not active")),
        }
    }
    fn unload(&mut self, model: LoadedModel) -> Result<(), BackendError> {
        validate_handle(&model)?;
        self.idle()?;
        let (tx, rx) = mpsc::sync_channel(1);
        self.send(Command::Unload(model, tx))?;
        self.wait(rx)
    }
}
impl Drop for Proxy {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        cancel_active(&self.shared);
    }
}
struct OwnerGuard(Arc<Shared>);
impl Drop for OwnerGuard {
    fn drop(&mut self) {
        self.0.ready.store(false, Ordering::Release);
        self.0.shutdown.store(true, Ordering::Release);
        cancel_active(&self.0);
    }
}
struct ActiveGuard<'a>(&'a Shared);
impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        clear_active(self.0);
    }
}
fn cancel_active(shared: &Shared) {
    if let Ok(active) = shared.active.lock()
        && let Some(active) = active.as_ref()
    {
        active.cancel.store(true, Ordering::Release);
    }
}
fn clear_active(shared: &Shared) {
    if let Ok(mut active) = shared.active.lock() {
        *active = None;
    }
}

#[derive(Clone, Copy, Debug)]
enum LoadPhase {
    Config,
    Selection,
    Shard0,
    Shard1,
    Artifact,
    Tokenizer,
    Eos,
    SelectedBinding,
    EffectiveMode,
    Cancellation,
    Driver,
    Device,
    Context,
    OutputHead,
    KarCache,
    MoeWeightCache,
    DenseWeightCache,
    Identity,
}

fn load_failure(phase: LoadPhase, error: BackendError) -> BackendError {
    use std::io::Write;
    // BackendError.message is deliberately excluded from operator diagnostics.
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-load phase={phase:?} class={:?}",
        error.code
    );
    error
}
fn selected_binding_failure(error: InputBindingError) -> BackendError {
    use std::io::Write;
    let phase = LoadPhase::SelectedBinding;
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-load phase={phase:?} class={error:?}"
    );
    invalid("selected input binding failed")
}
fn load_forward_failure(
    phase: LoadPhase,
    error: crate::qwen_forward::contract::Error,
    result: BackendError,
) -> BackendError {
    use std::io::Write;
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-load phase={phase:?} class={error:?}"
    );
    result
}

fn owner(config: NativeBackendConfig, rx: Receiver<Command>, shared: &Shared, instance: u64) {
    let mut serial = 0_u64;
    while !shared.shutdown.load(Ordering::Acquire) {
        let command = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(command) => command,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => break,
        };
        match command {
            Command::Load(model, requested, reply) => {
                serial = match serial.checked_add(1) {
                    Some(value) => value,
                    None => break,
                };
                if let Err(error) = serve_load(
                    &config,
                    &rx,
                    shared,
                    model,
                    requested,
                    &reply,
                    (instance, serial),
                ) {
                    let _ = reply.send(Err(error));
                }
            }
            Command::Generate(_, _, _, reply) => {
                clear_active(shared);
                let _ = reply.send(Err(invalid("no model is loaded")));
            }
            Command::Unload(_, reply) => {
                let _ = reply.send(Err(invalid("no model is loaded")));
            }
        }
    }
}

fn serve_load(
    config: &NativeBackendConfig,
    rx: &Receiver<Command>,
    shared: &Shared,
    model: ModelDescriptor,
    requested: RuntimeConfig,
    reply: &Reply<LoadedModel>,
    identity: (u64, u64),
) -> Result<(), BackendError> {
    validate_load(&model, &requested).map_err(|e| load_failure(LoadPhase::Config, e))?;
    validate_kar_selection(
        &requested,
        config.kar_ple_source.is_some() || config.kar_ple_inherited.is_some(),
    )
    .map_err(|e| load_failure(LoadPhase::Selection, e))?;
    validate_mtp_selection(&requested, config.mtp_source.is_some())
        .map_err(|e| load_failure(LoadPhase::Selection, e))?;
    if requested
        .gpu_memory_limit_bytes
        .is_some_and(|limit| limit < config.gpu_budget_bytes)
    {
        return Err(load_failure(
            LoadPhase::Config,
            exhausted("requested memory ceiling is below native owner budget"),
        ));
    }
    let shard0 = VerifiedGgufFile::open(&config.shard0, SHARD0).map_err(|_| {
        load_failure(
            LoadPhase::Shard0,
            invalid("pinned shard 0 verification failed"),
        )
    })?;
    let shard1 = VerifiedGgufFile::open(&config.shard1, SHARD1).map_err(|_| {
        load_failure(
            LoadPhase::Shard1,
            invalid("pinned shard 1 verification failed"),
        )
    })?;
    let artifact = Qwen4ExpArtifact::bind(shard0, shard1)
        .map_err(|_| load_failure(LoadPhase::Artifact, invalid("pinned model binding failed")))?;
    let metadata = artifact.tokenizer();
    let tokenizer = Tokenizer::from_vocabulary(
        &metadata.model,
        &metadata.pre,
        metadata.tokens.clone(),
        metadata.merges.clone(),
        metadata.token_types.clone(),
    )
    .map_err(|_| {
        load_failure(
            LoadPhase::Tokenizer,
            invalid("verified tokenizer construction failed"),
        )
    })?;
    let eos = *metadata
        .special_ids
        .get("tokenizer.ggml.eos_token_id")
        .ok_or_else(|| load_failure(LoadPhase::Eos, invalid("verified EOS is absent")))?;
    let binding = match &requested.inference_mode {
        InferenceMode::Native => ModelBinding::from_artifact(artifact),
        InferenceMode::ExperimentalKarPle { .. } => {
            if let Some(source) = config.kar_ple_inherited.as_ref() {
                ModelBinding::from_artifact_with_inherited_kar_ple(artifact, source)
            } else {
                let (source, staging) = config
                    .kar_ple_source
                    .as_ref()
                    .ok_or_else(|| unsupported("KAR PLE operator source is absent"))?;
                ModelBinding::from_artifact_with_pinned_kar_ple(artifact, source, staging)
            }
        }
        InferenceMode::ExperimentalMtp { profile_id } => {
            let (source, staging) = config
                .mtp_source
                .as_ref()
                .ok_or_else(|| unsupported("MTP operator source is absent"))?;
            if profile_id == KAR_MTP_PROFILE {
                if let Some(kar) = config.kar_ple_inherited.as_ref() {
                    ModelBinding::from_artifact_with_inherited_kar_mtp(
                        artifact, kar, source, staging,
                    )
                } else {
                    let (kar, kar_staging) = config
                        .kar_ple_source
                        .as_ref()
                        .ok_or_else(|| unsupported("KAR PLE operator source is absent"))?;
                    ModelBinding::from_artifact_with_pinned_kar_mtp(
                        artifact,
                        kar,
                        kar_staging,
                        source,
                        staging,
                    )
                }
            } else {
                ModelBinding::from_artifact_with_pinned_mtp(artifact, source, staging)
            }
        }
        _ => return Err(unsupported("experimental mode is not supported")),
    }
    .map_err(selected_binding_failure)?;
    let (effective_mode, mode_identity_digest) =
        selected_bound_mode(&binding, &requested.inference_mode)
            .map_err(|e| load_failure(LoadPhase::EffectiveMode, e))?;
    if shared.shutdown.load(Ordering::Acquire) {
        return Err(load_failure(
            LoadPhase::Cancellation,
            unavailable("native load cancelled"),
        ));
    }
    let driver = Driver::load()
        .map_err(|_| load_failure(LoadPhase::Driver, unavailable("CUDA driver unavailable")))?;
    let device = driver
        .device(config.gpu_device_ordinal as i32)
        .map_err(|_| load_failure(LoadPhase::Device, unavailable("CUDA device unavailable")))?;
    let context = Rc::new(
        device
            .create_context(config.gpu_budget_bytes as usize)
            .map_err(|_| {
                load_failure(
                    LoadPhase::Context,
                    exhausted("native CUDA context unavailable"),
                )
            })?,
    );
    let output = OutputStage::load(&binding, context.as_ref()).map_err(|e| {
        load_forward_failure(
            LoadPhase::OutputHead,
            e,
            exhausted("native output head initialization failed"),
        )
    })?;
    let mut kar_cache = binding
        .kar_ple_binding()
        .map(|provider| KarPleCache::new(context.as_ref(), provider))
        .transpose()
        .map_err(|e| {
            load_forward_failure(
                LoadPhase::KarCache,
                e,
                exhausted("KAR PLE cache initialization failed"),
            )
        })?;
    // Immutable weights borrow this actor's stable external Context. MTP pack
    // and fixed dense stages are charged before the lazy MoE LRU can grow.
    let mut moe_cache = MoeWeightCache::new(&binding, context.as_ref()).map_err(|e| {
        load_forward_failure(
            LoadPhase::MoeWeightCache,
            e,
            exhausted("MoE/MTP weight cache initialization failed"),
        )
    })?;
    // This fixed resident MTP charge never participates in the main LRU.
    let mtp_resident_bytes = moe_cache.counters().upload_bytes;
    let dense_cache = DenseWeightCache::new(&binding, context.as_ref()).map_err(|e| {
        load_forward_failure(
            LoadPhase::DenseWeightCache,
            e,
            exhausted("dense weight cache initialization failed"),
        )
    })?;
    // Exercise only structural session initialization; no synthetic inference
    // or repeated model/GPU qualification is performed during load.
    let initial_session = QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
    drop(initial_session);
    let loaded = LoadedModel {
        handle: format!(
            "native-{}-{}-{}",
            std::process::id(),
            identity.0,
            identity.1
        ),
        descriptor: model,
        load_config_version: LOAD_CONFIG_VERSION,
        effective_mode,
        mode_identity_digest,
    };
    loaded
        .validate_for_load(&loaded.descriptor, &requested)
        .map_err(|_| {
            load_failure(
                LoadPhase::Identity,
                unavailable("native load identity failed"),
            )
        })?;
    if shared.shutdown.load(Ordering::Acquire) {
        return Err(load_failure(
            LoadPhase::Cancellation,
            unavailable("native load cancelled"),
        ));
    }
    shared.ready.store(true, Ordering::Release);
    if reply.send(Ok(loaded.clone())).is_err() {
        shared.ready.store(false, Ordering::Release);
        return Ok(());
    }
    let mut unload_reply = None;
    while !shared.shutdown.load(Ordering::Acquire) {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => break,
            Ok(Command::Load(_, _, reply)) => {
                let _ = reply.send(Err(exhausted(
                    "unload the existing model before another load",
                )));
            }
            Ok(Command::Unload(candidate, reply)) => {
                if candidate != loaded {
                    let _ = reply.send(Err(invalid("unknown loaded model handle")));
                } else {
                    unload_reply = Some(reply);
                    break;
                }
            }
            Ok(Command::Generate(candidate, request, cancel, reply)) => {
                let _guard = ActiveGuard(shared);
                if candidate != loaded {
                    let _ = reply.send(Err(invalid("unknown loaded model handle")));
                    continue;
                }
                if !shared.ready.load(Ordering::Acquire) {
                    let _ = reply.send(Err(unavailable("native model is not ready")));
                    continue;
                }
                let prompt = match prepare_prompt(&tokenizer, &request, config.context_tokens) {
                    Ok(prompt) => prompt,
                    Err(error) => {
                        let _ = reply.send(Err(error));
                        continue;
                    }
                };
                let (sink, stream) = GenerationSink::bounded_channel(QUEUE)
                    .map_err(|_| unavailable("generation queue unavailable"))?;
                if reply.send(Ok(stream)).is_err() {
                    continue;
                }
                let mut session =
                    QwenSession::for_binding_on_shared_device(&binding, Rc::clone(&context));
                let before_moe = moe_cache.counters();
                let before_dense = dense_cache.counters();
                let run = Generation {
                    binding: &binding,
                    output: &output,
                    kar_cache: kar_cache.as_mut(),
                    moe_cache: &mut moe_cache,
                    dense_cache: &dense_cache,
                    session: &mut session,
                    tokenizer: &tokenizer,
                    sink: &sink,
                    cancel: &cancel,
                    shared,
                    context_tokens: config.context_tokens,
                    eos,
                    mtp: matches!(loaded.effective_mode, InferenceMode::ExperimentalMtp { .. }),
                };
                let result = generate(run, &prompt, request.max_output_tokens);
                {
                    use std::io::Write;
                    let after_moe = moe_cache.counters();
                    let after_dense = dense_cache.counters();
                    let outcome = match &result {
                        Ok(_) => "completed",
                        Err(GenerationFailure::Cancelled) => "cancelled",
                        Err(GenerationFailure::Backend(_)) => "failed",
                    };
                    // Resident main bytes are successful uploads less successful
                    // LRU frees; eager MTP/dense weights are never eviction victims.
                    let main_resident = after_moe
                        .upload_bytes
                        .saturating_sub(mtp_resident_bytes)
                        .saturating_sub(after_moe.eviction_bytes);
                    let _ = writeln!(
                        std::io::stderr().lock(),
                        "leleka-weight-cache phase=generation outcome={outcome} hits={} misses={} source_bytes={} upload_bytes={} eviction_bytes={} dense_hits={} dense_source_bytes={} dense_upload_bytes={} resident_main_bytes={} resident_dense_bytes={} resident_mtp_bytes={} context_allocated_bytes={}",
                        after_moe.hits.saturating_sub(before_moe.hits),
                        after_moe.misses.saturating_sub(before_moe.misses),
                        after_moe.read_bytes.saturating_sub(before_moe.read_bytes),
                        after_moe
                            .upload_bytes
                            .saturating_sub(before_moe.upload_bytes),
                        after_moe
                            .eviction_bytes
                            .saturating_sub(before_moe.eviction_bytes),
                        after_dense.hits.saturating_sub(before_dense.hits),
                        after_dense
                            .read_bytes
                            .saturating_sub(before_dense.read_bytes),
                        after_dense
                            .upload_bytes
                            .saturating_sub(before_dense.upload_bytes),
                        main_resident,
                        after_dense.upload_bytes,
                        mtp_resident_bytes,
                        context.allocated_bytes()
                    );
                }
                let terminal = match result {
                    Ok((reason, usage)) => GenerationTerminal::Completed { reason, usage },
                    Err(GenerationFailure::Cancelled) => GenerationTerminal::Cancelled,
                    Err(GenerationFailure::Backend(error)) => GenerationTerminal::Failed {
                        code: error.code,
                        message: error.message,
                        retryable: false,
                    },
                };
                // Terminal publication is bounded too; after transport loss,
                // closing without a terminal is reported as MissingTerminal.
                let _ = emit_terminal(&sink, terminal);
            }
        }
    }
    shared.ready.store(false, Ordering::Release);
    {
        use std::io::Write;
        let moe = moe_cache.counters();
        let dense = dense_cache.counters();
        let _ = writeln!(
            std::io::stderr().lock(),
            "leleka-weight-cache hits={} misses={} read_bytes={} upload_bytes={} eviction_bytes={} dense_hits={} dense_matrices={} dense_read_bytes={} dense_upload_bytes={}",
            moe.hits,
            moe.misses,
            moe.read_bytes,
            moe.upload_bytes,
            moe.eviction_bytes,
            dense.hits,
            dense.matrices,
            dense.read_bytes,
            dense.upload_bytes
        );
    }
    let moe_closed = moe_cache.close();
    let dense_closed = dense_cache.close();
    drop(kar_cache);
    drop(output);
    let closed = Rc::try_unwrap(context)
        .map_err(|_| unavailable("native context still borrowed"))?
        .close()
        .map_err(|_| unavailable("native context cleanup failed"));
    let closed = closed.and_then(|()| {
        if moe_closed.is_err() || dense_closed.is_err() {
            Err(unavailable("weight cache cleanup failed"))
        } else {
            Ok(())
        }
    });
    if closed.is_err() {
        shared.shutdown.store(true, Ordering::Release);
    }
    if let Some(reply) = unload_reply {
        let _ = reply.send(closed);
    }
    Ok(())
}

fn validate_load(model: &ModelDescriptor, config: &RuntimeConfig) -> Result<(), BackendError> {
    config
        .validate()
        .map_err(|_| invalid("invalid load configuration"))?;
    if model != &pinned_model_descriptor() {
        return Err(unsupported("unsupported pinned model identity"));
    }
    match &config.inference_mode {
        InferenceMode::Native => {}
        InferenceMode::ExperimentalKarPle { profile_id } if profile_id == KAR_PROFILE => {}
        InferenceMode::ExperimentalMtp { profile_id }
            if profile_id == NATIVE_MTP_PROFILE || profile_id == KAR_MTP_PROFILE => {}
        _ => return Err(unsupported("experimental mode is not supported")),
    }
    Ok(())
}
fn validate_kar_selection(
    config: &RuntimeConfig,
    source_present: bool,
) -> Result<(), BackendError> {
    if requires_kar(&config.inference_mode) && !source_present {
        return Err(unsupported("KAR PLE operator source is absent"));
    }
    Ok(())
}

fn requires_kar(mode: &InferenceMode) -> bool {
    matches!(mode, InferenceMode::ExperimentalKarPle { .. })
        || matches!(mode, InferenceMode::ExperimentalMtp { profile_id } if profile_id == KAR_MTP_PROFILE)
}
fn validate_mtp_selection(config: &RuntimeConfig, present: bool) -> Result<(), BackendError> {
    if matches!(config.inference_mode, InferenceMode::ExperimentalMtp { .. }) && !present {
        return Err(unsupported("MTP operator source is absent"));
    }
    Ok(())
}
fn selected_bound_mode(
    binding: &ModelBinding,
    mode: &InferenceMode,
) -> Result<(InferenceMode, String), BackendError> {
    let (base, base_digest) = bound_mode(binding);
    match mode {
        InferenceMode::ExperimentalMtp { profile_id } => {
            if requires_kar(mode) != matches!(base, InferenceMode::ExperimentalKarPle { .. }) {
                return Err(invalid("MTP input provider mismatch"));
            }
            let pins = binding
                .mtp_pack_identity()
                .map_err(|_| invalid("MTP pack identity absent"))?;
            Ok((
                mode.clone(),
                mtp_mode_digest(&base_digest, profile_id, pins),
            ))
        }
        _ => Ok((base, base_digest)),
    }
}
fn mtp_mode_digest(base: &str, profile: &str, pins: [&str; 3]) -> String {
    let mut digest = Sha256::new();
    for field in [
        "leleka-mtp-v1",
        base,
        profile,
        "depth=4",
        "attention=fp16-dense",
        "experts=s2-greedy",
    ]
    .into_iter()
    .chain(pins)
    {
        digest.update(field.as_bytes());
        digest.update(b"\n");
    }
    let mut result = String::from("sha256:");
    for value in digest.finalize() {
        use std::fmt::Write;
        let _ = write!(result, "{value:02x}");
    }
    result
}

// The mode identity binds actual verified archive/profile bytes and the native
// FP16-QSA/no-MTP implementation, independently of the requested mode label.
fn bound_mode(binding: &ModelBinding) -> (InferenceMode, String) {
    match binding.kar_ple_binding() {
        None => (InferenceMode::Native, MODE_DIGEST.into()),
        Some(provider) => (
            InferenceMode::ExperimentalKarPle {
                profile_id: KAR_PROFILE.into(),
            },
            kar_mode_digest(provider.archive_digest(), provider.profile_digest()),
        ),
    }
}
fn kar_mode_digest(archive: &[u8; 32], profile: &[u8; 32]) -> String {
    let mut digest = Sha256::new();
    digest.update(b"leleka-kar-ple-v1\n");
    digest.update(MODE_DIGEST.as_bytes());
    digest.update(b"\n");
    digest.update(KAR_PROFILE.as_bytes());
    digest.update(b"\n");
    digest.update(archive);
    digest.update(profile);
    let bytes = digest.finalize();
    let mut result = String::with_capacity(71);
    result.push_str("sha256:");
    for value in bytes {
        use std::fmt::Write;
        let _ = write!(result, "{value:02x}");
    }
    result
}
fn validate_handle(model: &LoadedModel) -> Result<(), BackendError> {
    if model.handle.is_empty()
        || model.handle.len() > 128
        || model.handle.chars().any(char::is_control)
        || model.descriptor != pinned_model_descriptor()
        || model.load_config_version != LOAD_CONFIG_VERSION
        || !match &model.effective_mode {
            InferenceMode::Native => model.mode_identity_digest == MODE_DIGEST,
            InferenceMode::ExperimentalKarPle { profile_id } => {
                profile_id == KAR_PROFILE
                    && model
                        .mode_identity_digest
                        .strip_prefix("sha256:")
                        .is_some_and(|hex| {
                            hex.len() == 64
                                && hex
                                    .bytes()
                                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                        })
            }
            InferenceMode::ExperimentalMtp { profile_id } => {
                (profile_id == NATIVE_MTP_PROFILE || profile_id == KAR_MTP_PROFILE)
                    && model
                        .mode_identity_digest
                        .strip_prefix("sha256:")
                        .is_some_and(|hex| {
                            hex.len() == 64
                                && hex
                                    .bytes()
                                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                        })
            }
            _ => false,
        }
    {
        return Err(invalid("invalid loaded model identity"));
    }
    Ok(())
}

fn validate_request(request: &GenerationRequest) -> Result<(), BackendError> {
    if request.request_id.is_empty()
        || request.request_id.len() > 128
        || request.request_id.chars().any(char::is_control)
        || request.prompt.len() > PROMPT_LIMIT
        || request.max_output_tokens == 0
        || request.max_output_tokens > OUTPUT_LIMIT
        || request.temperature_milli != 0
    {
        return Err(invalid("unsupported generation request"));
    }
    Ok(())
}
fn prepare_prompt(
    tokenizer: &Tokenizer,
    request: &GenerationRequest,
    context: u32,
) -> Result<Vec<u32>, BackendError> {
    validate_request(request)?;
    let tokens = tokenizer
        .encode(&request.prompt, true)
        .map_err(|_| invalid("prompt tokenization failed"))?;
    if tokens.is_empty()
        || tokens
            .len()
            .checked_add(request.max_output_tokens as usize)
            .is_none_or(|total| total > context as usize)
    {
        return Err(exhausted("prompt and output exceed configured context"));
    }
    Ok(tokens)
}

/// The operator ceiling governs admission, while the opaque Position carries
/// the verified model dimension used by every stage's identity validation.
fn native_position(
    constants: &InputConstants,
    configured: u32,
    value: usize,
) -> Result<Position, BackendError> {
    let model_context = constants.context_length();
    if configured == 0 || configured > model_context {
        return Err(invalid("native context configuration invalid"));
    }
    let value = u64::try_from(value).map_err(|_| exhausted("native context exhausted"))?;
    if value >= u64::from(configured) {
        return Err(exhausted("native configured context exhausted"));
    }
    let bound = Dimension::new(u64::from(model_context))
        .map_err(|_| invalid("verified native context invalid"))?;
    Position::new(value, bound).map_err(|_| exhausted("native model context exhausted"))
}

struct Generation<'a, 'context, 'driver> {
    binding: &'a ModelBinding,
    output: &'a OutputStage<'context, 'driver>,
    kar_cache: Option<&'a mut KarPleCache<'context>>,
    moe_cache: &'a mut MoeWeightCache<'context>,
    dense_cache: &'a DenseWeightCache<'context>,
    session: &'a mut QwenSession<'driver>,
    tokenizer: &'a Tokenizer,
    sink: &'a GenerationSink,
    cancel: &'a AtomicBool,
    shared: &'a Shared,
    context_tokens: u32,
    eos: u32,
    mtp: bool,
}
enum GenerationFailure {
    Cancelled,
    Backend(BackendError),
}
impl From<BackendError> for GenerationFailure {
    fn from(error: BackendError) -> Self {
        Self::Backend(error)
    }
}
impl Generation<'_, '_, '_> {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
            || self.shared.shutdown.load(Ordering::Acquire)
            || self.sink.is_closed()
    }
    fn step(&mut self, token: u32, position: usize) -> Result<u32, GenerationFailure> {
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        let vocabulary =
            Dimension::new(248_320).map_err(|_| invalid("native vocabulary invalid"))?;

        let token = TokenId::new(u64::from(token), vocabulary)
            .map_err(|_| invalid("native token invalid"))?;
        let position = native_position(
            self.binding.input_constants(),
            self.context_tokens,
            position,
        )?;
        let forwarded = QwenForward::step_cached(
            self.binding,
            token,
            position,
            self.session,
            self.output,
            self.kar_cache.as_deref_mut(),
            self.moe_cache,
            self.dense_cache,
        );
        let token = forwarded.map_err(|failure| {
            // Fixed enums and numeric position only; no token/prompt/path
            // diagnostics. A stderr failure cannot replace the real error.
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "leleka-native phase=forward position={} error={failure:?}",
                position.get()
            );
            // A failed full step never commits its session. Keep the retained
            // owners for explicit unload, but withdraw serving readiness.
            self.shared.ready.store(false, Ordering::Release);
            match failure {
                crate::qwen_forward::contract::Error::InputAllocation => {
                    exhausted("native step allocation failed")
                }
                crate::qwen_forward::contract::Error::Unsupported(_) => {
                    unsupported("native forward operator unavailable")
                }
                crate::qwen_forward::contract::Error::NonFinite => error(
                    ErrorCode::Internal,
                    "native forward produced invalid values",
                ),
                _ => unavailable("native forward failed"),
            }
        })?;
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        Ok(token.get())
    }
    fn mtp_error(&self, failure: crate::qwen_forward::contract::Error) -> GenerationFailure {
        use crate::qwen_forward::contract::Error;
        self.shared.ready.store(false, Ordering::Release);
        let error = match failure {
            Error::InputAllocation => exhausted("MTP allocation failed"),
            Error::Unsupported(_) => unsupported("MTP operator unavailable"),
            Error::NonFinite => error(ErrorCode::Internal, "MTP produced invalid values"),
            _ => unavailable("MTP forward failed"),
        };
        GenerationFailure::Backend(error)
    }
    fn target_step(
        &mut self,
        token: u32,
        position: usize,
    ) -> Result<TargetStepProduct, GenerationFailure> {
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        let token = TokenId::new(
            u64::from(token),
            Dimension::new(248320).map_err(|e| self.mtp_error(e))?,
        )
        .map_err(|e| self.mtp_error(e))?;
        let position = native_position(
            self.binding.input_constants(),
            self.context_tokens,
            position,
        )?;
        let result = QwenForward::step_for_mtp_cached(
            self.binding,
            token,
            position,
            self.session,
            self.output,
            self.kar_cache.as_deref_mut(),
            Some(self.moe_cache),
            Some(self.dense_cache),
        );
        let product = result.map_err(|e| self.mtp_error(e))?;
        if self.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        Ok(product)
    }
    fn emit(&self, event: GenerationEvent) -> Result<(), GenerationFailure> {
        let start = Instant::now();
        loop {
            if self.cancelled() {
                return Err(GenerationFailure::Cancelled);
            }
            match self.sink.try_emit(event.clone()) {
                Ok(()) => return Ok(()),
                Err(ContractError::GenerationBackpressure)
                    if start.elapsed() < BACKPRESSURE_TIMEOUT =>
                {
                    thread::sleep(Duration::from_millis(5))
                }
                Err(ContractError::GenerationClosed) => return Err(GenerationFailure::Cancelled),
                _ => {
                    return Err(
                        exhausted("generation output backpressure deadline exceeded").into(),
                    );
                }
            }
        }
    }
}
fn generate(
    mut run: Generation<'_, '_, '_>,
    prompt: &[u32],
    max: u32,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    if run.mtp {
        return generate_mtp(run, prompt, max);
    }
    let start = Instant::now();
    let mut next = 0;
    for (position, &token) in prompt.iter().enumerate() {
        if start.elapsed() > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        next = run.step(token, position)?;
    }
    let mut utf8 = Utf8Pending::default();
    let mut count = 0;
    for index in 0..max {
        if start.elapsed() > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        if run.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        if next == run.eos {
            utf8.finish()?;
            let usage = Usage {
                input_tokens: prompt.len() as u64,
                output_tokens: count + 1,
                reused_input_tokens: 0,
            };
            run.emit(GenerationEvent::Usage(usage.clone()))?;
            return Ok((FinishReason::Stop, usage));
        }
        let bytes = run
            .tokenizer
            .decode_bytes(&[next])
            .map_err(|_| unavailable("native token decoding failed"))?;
        if let Some(text) = utf8.push(&bytes)? {
            run.emit(GenerationEvent::TextDelta { text })?;
        }
        count += 1;
        if index + 1 < max {
            next = run.step(next, prompt.len() + index as usize)?;
        }
    }
    utf8.finish()?;
    let usage = Usage {
        input_tokens: prompt.len() as u64,
        output_tokens: count,
        reused_input_tokens: 0,
    };
    run.emit(GenerationEvent::Usage(usage.clone()))?;
    Ok((FinishReason::Length, usage))
}

fn generate_mtp(
    mut run: Generation<'_, '_, '_>,
    prompt: &[u32],
    max: u32,
) -> Result<(FinishReason, Usage), GenerationFailure> {
    let start = Instant::now();
    let mut decoder = MtpDecoder::new(run.binding).map_err(|e| run.mtp_error(e))?;
    let vocab = Dimension::new(248320).map_err(|e| run.mtp_error(e))?;
    let eos = TokenId::new(u64::from(run.eos), vocab).map_err(|e| run.mtp_error(e))?;
    let mut latest = None;
    for (position, &token) in prompt.iter().enumerate() {
        if start.elapsed() > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        let product = run.target_step(token, position)?;
        if let Some(&next) = prompt.get(position + 1) {
            let next = TokenId::new(u64::from(next), vocab).map_err(|e| run.mtp_error(e))?;
            decoder
                .warm(
                    run.binding,
                    run.session,
                    &product,
                    next,
                    run.output,
                    run.moe_cache,
                )
                .map_err(|e| run.mtp_error(e))?;
        }
        latest = Some(product);
    }
    let mut product = latest.ok_or_else(|| invalid("empty MTP prompt"))?;
    let mut utf8 = Utf8Pending::default();
    let mut count = 0_u64;
    let reason = loop {
        if start.elapsed() > GENERATION_TIMEOUT {
            return Err(unavailable("generation deadline exceeded").into());
        }
        if run.cancelled() {
            return Err(GenerationFailure::Cancelled);
        }
        if count == u64::from(max) {
            break FinishReason::Length;
        }
        let authoritative = product
            .predicted(run.session)
            .map_err(|e| run.mtp_error(e))?;
        if authoritative == eos {
            count += 1;
            break FinishReason::Stop;
        }
        if count + 1 == u64::from(max) {
            // The last public token is already authoritative. As in Native,
            // no draft or unused next-position target step runs at max output.
            let bytes = run
                .tokenizer
                .decode_bytes(&[authoritative.get()])
                .map_err(|_| unavailable("MTP token decoding failed"))?;
            if let Some(text) = utf8.push(&bytes)? {
                run.emit(GenerationEvent::TextDelta { text })?;
            }
            count += 1;
            break FinishReason::Length;
        }
        // Bound the target advances by the operator's context, independently
        // of the verified model's larger Position dimension.
        let position = prompt
            .len()
            .checked_add(count as usize)
            .ok_or_else(|| exhausted("MTP context exhausted"))?;
        let _ = native_position(run.binding.input_constants(), run.context_tokens, position)?;
        let remaining =
            (max as usize - count as usize - 1).min(run.context_tokens as usize - position);
        let spec = MtpWindowSpec::new(4, remaining, Some(eos)).map_err(|e| run.mtp_error(e))?;
        let cancel = run.cancel;
        let shared = run.shared;
        let sink = run.sink;
        let window = decoder
            .window(
                run.binding,
                product,
                run.session,
                run.output,
                run.kar_cache.as_deref_mut(),
                run.moe_cache,
                run.dense_cache,
                spec,
                || {
                    cancel.load(Ordering::Acquire)
                        || shared.shutdown.load(Ordering::Acquire)
                        || sink.is_closed()
                        || start.elapsed() > GENERATION_TIMEOUT
                },
            )
            .map_err(|e| match e {
                MtpWindowError::Cancelled if start.elapsed() > GENERATION_TIMEOUT => {
                    GenerationFailure::Backend(unavailable("generation deadline exceeded"))
                }
                MtpWindowError::Cancelled => GenerationFailure::Cancelled,
                MtpWindowError::Forward(error) => run.mtp_error(error),
            })?;
        {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "leleka-mtp phase=verified-window draft_steps={} accepted={}",
                window.draft_steps(),
                window.tokens().len()
            );
        }
        let (tokens, next, stopped) = window.into_parts();
        if tokens.is_empty() && !stopped {
            return Err(run.mtp_error(crate::qwen_forward::contract::Error::IdentityMismatch));
        }
        for token in tokens {
            let bytes = run
                .tokenizer
                .decode_bytes(&[token.get()])
                .map_err(|_| unavailable("MTP token decoding failed"))?;
            if let Some(text) = utf8.push(&bytes)? {
                run.emit(GenerationEvent::TextDelta { text })?;
            }
            count += 1;
        }
        product = next;
        if count == u64::from(max) {
            break FinishReason::Length;
        }
        if stopped {
            count += 1; // Authoritative EOS, as in the ordinary mode.
            break FinishReason::Stop;
        }
    };
    utf8.finish()?;
    let usage = Usage {
        input_tokens: prompt.len() as u64,
        output_tokens: count,
        reused_input_tokens: 0,
    };
    run.emit(GenerationEvent::Usage(usage.clone()))?;
    Ok((reason, usage))
}
#[derive(Default)]
struct Utf8Pending(Vec<u8>);
impl Utf8Pending {
    fn push(&mut self, bytes: &[u8]) -> Result<Option<String>, BackendError> {
        if self
            .0
            .len()
            .checked_add(bytes.len())
            .is_none_or(|len| len > FRAME_LIMIT)
        {
            return Err(exhausted("decoded token exceeds output frame limit"));
        }
        self.0
            .try_reserve(bytes.len())
            .map_err(|_| exhausted("token decoding allocation failed"))?;
        self.0.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.0) {
            Ok(_) => self.0.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(_) => return Err(unavailable("native token contains invalid UTF8")),
        };
        if valid == 0 {
            return Ok(None);
        }
        let text = std::str::from_utf8(&self.0[..valid])
            .map_err(|_| unavailable("native UTF8 prefix invalid"))?
            .to_owned();
        self.0.drain(..valid);
        Ok(Some(text))
    }
    fn finish(&self) -> Result<(), BackendError> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(unavailable("generation ended with incomplete UTF8"))
        }
    }
}
fn emit_terminal(sink: &GenerationSink, terminal: GenerationTerminal) -> Result<(), ContractError> {
    let start = Instant::now();
    loop {
        match sink.try_emit(GenerationEvent::Terminal(terminal.clone())) {
            Err(ContractError::GenerationBackpressure)
                if start.elapsed() < BACKPRESSURE_TIMEOUT =>
            {
                thread::sleep(Duration::from_millis(5))
            }
            result => return result,
        }
    }
}
fn error(code: ErrorCode, message: &'static str) -> BackendError {
    BackendError {
        code,
        message: message.into(),
        retryable: false,
    }
}
fn invalid(message: &'static str) -> BackendError {
    error(ErrorCode::InvalidRequest, message)
}
fn unsupported(message: &'static str) -> BackendError {
    error(ErrorCode::UnsupportedModel, message)
}
fn exhausted(message: &'static str) -> BackendError {
    error(ErrorCode::ResourceExhausted, message)
}
fn unavailable(message: &'static str) -> BackendError {
    error(ErrorCode::BackendUnavailable, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn native_config() -> RuntimeConfig {
        RuntimeConfig {
            load_config_version: LOAD_CONFIG_VERSION,
            inference_mode: InferenceMode::Native,
            gpu_memory_limit_bytes: None,
            allow_experimental: false,
        }
    }
    fn request() -> GenerationRequest {
        GenerationRequest {
            request_id: "synthetic-1".into(),
            prompt: "x".into(),
            max_output_tokens: 1,
            temperature_milli: 0,
        }
    }
    #[test]
    fn explicit_kar_selection_requires_source_and_binds_actual_digests() {
        let model = pinned_model_descriptor();
        let mut requested = native_config();
        // Availability/permission alone never selects KAR.
        requested.allow_experimental = true;
        assert!(validate_load(&model, &requested).is_ok());
        assert!(validate_kar_selection(&requested, false).is_ok());
        requested.inference_mode = InferenceMode::ExperimentalKarPle {
            profile_id: KAR_PROFILE.into(),
        };
        assert!(validate_load(&model, &requested).is_ok());
        assert_eq!(
            validate_kar_selection(&requested, false).unwrap_err().code,
            ErrorCode::UnsupportedModel
        );
        assert!(validate_kar_selection(&requested, true).is_ok());
        requested.allow_experimental = false;
        assert!(validate_load(&model, &requested).is_err());
        requested.allow_experimental = true;
        requested.inference_mode = InferenceMode::ExperimentalKarPle {
            profile_id: "wrong".into(),
        };
        assert!(validate_load(&model, &requested).is_err());
        let digest = kar_mode_digest(&[1; 32], &[2; 32]);
        assert_ne!(digest, MODE_DIGEST);
        assert_ne!(digest, kar_mode_digest(&[2; 32], &[1; 32]));
        assert_ne!(digest, kar_mode_digest(&[1; 32], &[3; 32]));
        let mut loaded = LoadedModel {
            handle: "synthetic-kar".into(),
            descriptor: model,
            load_config_version: LOAD_CONFIG_VERSION,
            effective_mode: InferenceMode::ExperimentalKarPle {
                profile_id: KAR_PROFILE.into(),
            },
            mode_identity_digest: digest,
        };
        assert!(validate_handle(&loaded).is_ok());
        loaded.mode_identity_digest = "sha256:bad".into();
        assert!(validate_handle(&loaded).is_err());
    }

    #[test]
    fn configured_context_admission_preserves_verified_position_identity() {
        let constants = InputConstants::test_fixture();
        let model_bound = Dimension::new(u64::from(constants.context_length())).unwrap();
        let configured_bound = Dimension::new(128).unwrap();
        for value in [0, 127] {
            let position = native_position(&constants, 128, value).unwrap();
            assert_eq!(position, Position::new(value as u64, model_bound).unwrap());
            assert_ne!(
                position,
                Position::new(value as u64, configured_bound).unwrap()
            );
        }
        assert_eq!(
            native_position(&constants, 128, 128).unwrap_err().code,
            ErrorCode::ResourceExhausted
        );
        assert!(native_position(&constants, 0, 0).is_err());
        assert!(native_position(&constants, constants.context_length() + 1, 0).is_err());
    }

    #[test]
    fn fixed_identity_and_native_refusal_precede_artifact_access() {
        let model = pinned_model_descriptor();
        assert_eq!(model.artifact_digest, MODEL_DIGEST);
        assert!(validate_load(&model, &native_config()).is_ok());
        let mut config = native_config();
        config.allow_experimental = true;
        assert!(validate_load(&model, &config).is_ok());
        config.inference_mode = InferenceMode::ExperimentalKarPle {
            profile_id: "synthetic".into(),
        };
        assert_eq!(
            validate_load(&model, &config).unwrap_err().code,
            ErrorCode::UnsupportedModel
        );
        let mut loaded = LoadedModel {
            handle: "synthetic-handle".into(),
            descriptor: model.clone(),
            load_config_version: LOAD_CONFIG_VERSION,
            effective_mode: InferenceMode::Native,
            mode_identity_digest: MODE_DIGEST.into(),
        };
        assert!(validate_handle(&loaded).is_ok());
        loaded.handle = "x".repeat(129);
        assert!(validate_handle(&loaded).is_err());
        let mut wrong = model;
        wrong.artifact_digest = SHARD0.into();
        assert!(validate_load(&wrong, &native_config()).is_err());
    }
    #[test]
    fn request_caps_are_checked_before_acceptance() {
        let mut r = request();
        assert!(validate_request(&r).is_ok());
        r.max_output_tokens = 4097;
        assert!(validate_request(&r).is_err());
        r.max_output_tokens = 1;
        r.temperature_milli = 1;
        assert!(validate_request(&r).is_err());
        r.temperature_milli = 0;
        r.prompt = "x".repeat(PROMPT_LIMIT + 1);
        assert!(validate_request(&r).is_err());
    }
    #[test]
    fn utf8_split_tokens_publish_only_complete_prefix() {
        let mut pending = Utf8Pending::default();
        assert_eq!(pending.push(&[b'a', 0xf0]).unwrap(), Some("a".into()));
        assert!(pending.finish().is_err());
        assert_eq!(pending.push(&[0x9f, 0x98]).unwrap(), None);
        assert_eq!(pending.push(&[0x80]).unwrap(), Some("😀".into()));
        assert!(pending.finish().is_ok());
        assert!(pending.push(&[0xff]).is_err());
    }
    #[test]
    fn utf8_frame_bound_refuses_before_growth() {
        let mut pending = Utf8Pending::default();
        assert!(pending.push(&vec![b'x'; FRAME_LIMIT + 1]).is_err());
        assert!(pending.0.is_empty());
    }
    #[test]
    fn cancel_is_independent_of_full_control_queue() {
        let (tx, _rx) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(Shared {
            ready: AtomicBool::new(true),
            shutdown: AtomicBool::new(false),
            active: Mutex::new(Some(Active {
                id: "synthetic-1".into(),
                cancel: Arc::clone(&cancel),
            })),
        });
        let mut proxy = Proxy {
            tx,
            shared,
            seen: HashSet::new(),
            kar_configured: false,
            mtp_configured: false,
        };
        let (reply, _) = mpsc::sync_channel(1);
        proxy
            .send(Command::Load(
                pinned_model_descriptor(),
                native_config(),
                reply,
            ))
            .unwrap();
        proxy.cancel("synthetic-1").unwrap();
        assert!(cancel.load(Ordering::Acquire));
        assert!(proxy.cancel("unknown").is_err());
        assert!(proxy.idle().is_err());
    }
    #[test]
    fn prompt_context_admission_is_before_forward() {
        let tokenizer =
            Tokenizer::from_vocabulary("gpt2", "qwen35", vec!["x".into()], vec![], None).unwrap();
        assert_eq!(prepare_prompt(&tokenizer, &request(), 2).unwrap(), vec![0]);
        assert!(prepare_prompt(&tokenizer, &request(), 1).is_err());
        let mut r = request();
        r.prompt.clear();
        assert!(prepare_prompt(&tokenizer, &r, 2).is_err());
    }
}

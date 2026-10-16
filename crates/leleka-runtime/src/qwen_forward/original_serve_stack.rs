//! The Original serving stack: every model-lifetime owner of the `generate.cpp` mode17 serve path, opened
//! once, and the per-request flow over them (prompt conditioning with the batched Original prefill, then the
//! verified-window decode with MTP drafting).
//!
//! Lifetime of the pieces: the dense weights, the MoE arena cache, the native head/embedding, the target
//! session, the prompt executor (which owns the MTP actor and the twelve resident QSA layers), the MTP draft
//! session, the prefill arena, the penalty-history stage and the PLE history image live as long as the
//! stack. Each request resets them to the empty prompt (the checkpoints taken at load, re-stamped onto the
//! current branch generation), conditions the prompt through the executor, and then hands the QSA owners to a
//! freshly assembled native Verifier for the decode phase; the verifier is closed and the owners are taken
//! back afterwards (see `original_serve_verifier`). There is no conversation cache: every request starts at
//! position 0.
//!
//! With `StackConfig::expert_tier` on, the stack also owns the VRAM expert tier (`original_serve_residency`):
//! the cache is opened last, filled from the profile, lent to the prompt path per request and refilled
//! before the decode phase, whose windows compute the resident experts on the GPU.
//!
//! Nothing here computes a model number. Where an asset or a producer the Original needs is not available the
//! error comes from its owner and is surfaced untouched (`ServeFailure`).
use super::{
    contract::{Error, Result},
    dense_weight_cache::DenseWeightCache,
    executor::original_prompt::{embedding::OriginalPromptEmbedding, OriginalPromptExecutor},
    kar_ple_cache::KarPleCache,
    moe_weight_cache::MoeWeightCache,
    original_mtp_full_owner::{OriginalMtpFullOwner, OriginalMtpRequest},
    original_serve_config::{expert_formats, mtp_full_policy, mtp_scalar_policy, prefill_layout_options, ExpertBlobSizes, RopeConstants},
    original_serve_engine::{serve_request, OriginalServeEngine, OriginalServeSettings, ServeOutcome},
    original_serve_host::{HostOwners, OriginalServeHost, RequestSampling},
    original_serve_native::NativeServePort,
    original_serve_pool::{CpuExpertPool, OriginalServePool},
    original_serve_residency::{self, ExpertTierConfig, GpuExpertPool, ResidencyState},
    original_serve_request::{run_request, RequestOwners, ServeError, ServeRequest},
    original_serve_verifier::{assemble, disassemble, seed_ple_history, DecodeResources, ServeFailure, VerifyWeights, PLE_HISTORY_BYTES},
    original_spec_controller::{OriginalSpecController, SpecError},
    output_native::{OriginalNativeOutput, OriginalNativePenaltyHistory},
    session::{
        original_prompt::{draft::OriginalDraftCheckpoint, OriginalPromptInput, OriginalSessionCheckpoint},
        QwenSession,
    },
};
use crate::backend::original_prompt::{PlanError, PromptOptions, PromptPath, PromptPlan};
use crate::model_binding::qwen4exp_input::ModelBinding;
use leleka_cuda_driver::{
    Context, DeviceBuffer, NativeHeadDispatch, OriginalExpertCache, OriginalMtpFullPolicy, OriginalMtpScalarPolicy,
    OriginalPrefillArena, OriginalVerifyExpertFormats, PLE_SCRATCH_BYTES, PrefillLayoutOptions,
};
use std::{path::PathBuf, rc::Rc, time::Instant};

/// Prompt-chunk capacities the Original prefill admits (`PromptPlan::new`), ascending.
pub(crate) const ADMITTED_CAPACITIES: [usize; 10] = [256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384, 32768];
/// The default chunk. The Original sizes it from the free expert-cache slots (`--prefill-auto`); with no GPU
/// expert tier there is no slot count to derive it from, so the operator picks it (the arena is a few GiB at
/// 8192) and a hardware run settles the default.
pub(crate) const DEFAULT_CAPACITY: usize = 2048;
/// `qsa_kv_resident_min()`: the shipped resident draft-K/V budget in cells.
const MTP_RESIDENT_CELLS: u64 = 20_480;
const CPU_WORKERS: i32 = 15;
const VOCABULARY: u32 = 248_320;

/// Operator-visible choices of the stack.
#[derive(Clone, Debug)]
pub(crate) struct StackConfig {
    pub(crate) capacity: usize,
    /// The request ceiling (`--max-context`): at most the process serving cell count.
    pub(crate) max_context: i64,
    /// `--mtp DIR`: the Original-literal RT directory; `None` takes the digest-pinned pack of the binding.
    pub(crate) rt_directory: Option<PathBuf>,
    pub(crate) coupled: bool,
    pub(crate) cpu_workers: i32,
    /// Read the verifier's GDN/PLE state back into the session at the end of every request (needed only by
    /// a consumer that reuses the session; the default reset-per-request flow skips the 110 MB transfer).
    pub(crate) settle_state: bool,
    /// The VRAM expert tier (`--expert-cache`, `--expert-cache-per-layer`, `--expert-profile`, `--pcie-frac`,
    /// `--adapt-every/--adapt-swaps`). Off by default: every routed expert on the CPU pool.
    pub(crate) expert_tier: ExpertTierConfig,
}
impl StackConfig {
    pub(crate) fn new(max_context: i64) -> Self {
        Self {
            capacity: DEFAULT_CAPACITY,
            max_context,
            rt_directory: None,
            coupled: OriginalServeSettings::coupled_from_environment(),
            cpu_workers: CPU_WORKERS,
            settle_state: false,
            expert_tier: ExpertTierConfig::off(),
        }
    }
    pub(crate) fn validate(&self) -> Result<()> {
        if !ADMITTED_CAPACITIES.contains(&self.capacity)
            || self.capacity > 8192
            || self.max_context < 1
            || self.max_context as u64 > super::contract::serving_cells()
            || !(1..=64).contains(&self.cpu_workers)
        {
            return Err(Error::InvalidDimension);
        }
        self.expert_tier.validate()
    }
}

/// Bytes the prompt path's buffers need at `options.capacity` (what a loan must cover).
fn prefill_bytes(options: PrefillLayoutOptions) -> Result<usize> {
    let carve = options.carve().map_err(|e| super::original_serve_verifier::driver_error(&e))?;
    Ok(carve.borrowed_bytes.max(carve.source_bytes_needed))
}

fn plan_error(error: PlanError) -> Error {
    match error {
        PlanError::InvalidInput => Error::InvalidDimension,
        PlanError::Overflow => Error::Overflow,
    }
}

pub(crate) struct OriginalServeStack<'a, 'ctx> {
    binding: &'a ModelBinding,
    context: &'ctx Context<'ctx>,
    config: StackConfig,
    settings: OriginalServeSettings,
    max_cells: usize,
    rope: RopeConstants,
    blobs: ExpertBlobSizes,
    formats: OriginalVerifyExpertFormats,
    full_policy: OriginalMtpFullPolicy,
    scalar_policy: OriginalMtpScalarPolicy,
    controller: OriginalSpecController,
    /// Why the stack can serve no more (a lost physical owner); `None` while healthy.
    broken: Option<Error>,
    // The empty-prompt lineage taken at load: the reset target of every request.
    empty_session: OriginalSessionCheckpoint<'ctx>,
    empty_draft: OriginalDraftCheckpoint,
    // Owners, dependents first (fields drop in declaration order).
    history: OriginalNativePenaltyHistory<'ctx>,
    ple_history: DeviceBuffer<'ctx>,
    ple_scratch: DeviceBuffer<'ctx>,
    /// The prompt path's own buffers; `None` while it borrows the expert cache's last slots instead.
    arena: Option<OriginalPrefillArena<'ctx, 'ctx>>,
    layout: PrefillLayoutOptions,
    /// The VRAM expert tier (`None`: off), the slots the prompt path borrows per request, the adaptive
    /// counts that survive requests.
    expert_cache: Option<OriginalExpertCache<'ctx>>,
    loan: Option<usize>,
    residency: ResidencyState,
    /// Wall-clock milliseconds of the last request's prompt and decode phases (operator measurements).
    timing: (f64, f64),
    executor: OriginalPromptExecutor<'ctx>,
    draft: super::session::original_prompt::draft::OriginalDraftSession<'ctx>,
    session: QwenSession<'ctx>,
    pool: CpuExpertPool<'a>,
    kar: Option<KarPleCache<'ctx>>,
    moe: MoeWeightCache<'ctx>,
    dense: DenseWeightCache<'ctx>,
    output: OriginalNativeOutput<'ctx>,
    embedding: OriginalPromptEmbedding<'ctx>,
}

fn failure(error: Error) -> ServeFailure {
    ServeFailure::from(error)
}

/// Name the startup step in a refusal so a failed open says where it stopped.
fn at<E: Into<ServeFailure>>(step: &'static str) -> impl FnOnce(E) -> ServeFailure {
    move |error| {
        let mut failure: ServeFailure = error.into();
        failure.detail = Some(match failure.detail.take() {
            Some(detail) => format!("{step}: {detail}"),
            None => format!("{step}: {:?}", failure.error),
        });
        failure
    }
}

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// `generate.cpp` startup over the binding: embedding table, native head + embedding, dense weights at
    /// the prompt capacity, the MoE arena cache, the target session, the prompt executor with the MTP
    /// drafter, the prefill arena, and the per-request stages. `shared` is the session's reference to the
    /// very context `context` borrows.
    pub(crate) fn open(
        binding: &'a ModelBinding,
        context: &'ctx Context<'ctx>,
        shared: Rc<Context<'ctx>>,
        config: StackConfig,
    ) -> std::result::Result<Self, ServeFailure> {
        crate::bringup_trace!("DBG[{:.0}s] OriginalServeStack::open begin", dbg_el());
        config.validate().map_err(at("config.validate"))?;
        if !std::ptr::eq(context, &*shared) {
            return Err(failure(Error::IdentityMismatch));
        }
        if binding.layer_count() != 48 {
            return Err(ServeFailure { error: Error::IdentityMismatch, detail: Some("the Original serve stack serves the 48-layer model only".to_owned()) });
        }
        if !binding.has_mtp() {
            return Err(ServeFailure {
                error: Error::Unsupported(super::contract::Stage::Session),
                detail: Some("the binding carries no MTP pack: the Original serve loop drafts with the MTP layer".to_owned()),
            });
        }
        let max_cells = usize::try_from(super::contract::serving_cells()).map_err(|_| failure(Error::Overflow))?;
        let settings = OriginalServeSettings::mode17(config.max_context, VOCABULARY, config.coupled);
        let controller = settings.controller().map_err(at("settings.controller"))?;
        let rope = RopeConstants::from_serving_context();
        let blobs = ExpertBlobSizes::from_binding(binding).map_err(at("ExpertBlobSizes::from_binding"))?;
        let formats = expert_formats(binding).map_err(at("expert_formats"))?;
        let layout = prefill_layout_options(config.capacity, max_cells, &blobs);

        let embedding = OriginalPromptEmbedding::load(binding, context).map_err(at("OriginalPromptEmbedding::load"))?;
        let output = OriginalNativeOutput::load(binding, context, NativeHeadDispatch::default(), true).map_err(at("OriginalNativeOutput::load"))?;
        let kar = match binding.kar_ple_binding() {
            Some(provider) => Some(KarPleCache::new(context, provider).map_err(at("KarPleCache::new"))?),
            None => None,
        };
        let dense = DenseWeightCache::new_original_prompt_capacity(binding, context, config.capacity).map_err(at("DenseWeightCache::new_original_prompt_capacity"))?;
        let moe = MoeWeightCache::new_original_prompt_arena(binding, context, layout).map_err(at("MoeWeightCache::new_original_prompt_arena"))?;
        let mut session = QwenSession::for_binding_on_shared_device(binding, shared);
        let request = OriginalMtpRequest::ring_int8(settings.mtp_load_t(), config.capacity, settings.coupled, MTP_RESIDENT_CELLS);
        let (executor, draft) = match &config.rt_directory {
            Some(directory) => OriginalPromptExecutor::select_rt_mtp(
                binding, &dense, &mut session, context, &embedding, &output, directory, config.capacity, true, &request,
            )
            .map_err(|e| ServeFailure { error: e.error, detail: e.message })?,
            None => {
                let mut executor = OriginalPromptExecutor::new(
                    binding, &dense, &mut session, context, &moe, &embedding, config.capacity, settings.mtp_load_t(), true,
                ).map_err(at("OriginalPromptExecutor::new"))?;
                let assembly = OriginalMtpFullOwner::assemble(binding, &session, context, &moe, &embedding, &output, &request)
                    .map_err(|e| ServeFailure { error: e.error, detail: e.message })?;
                let draft = executor.install_full_mtp(binding, &session, assembly).map_err(at("install_full_mtp"))?;
                (executor, draft)
            }
        };
        let mut executor = executor;
        // generate.cpp: the expert cache is sized after everything else, and the prompt path's own buffers
        // after the cache when it cannot borrow them; without the tier the order is unchanged.
        let tier = config.expert_tier.enabled();
        let mut arena = if tier { None } else { Some(context.original_prefill_arena(layout).map_err(at("original_prefill_arena"))?) };
        let history = OriginalNativePenaltyHistory::new(binding, context).map_err(at("OriginalNativePenaltyHistory::new"))?;
        let ple_history = context.allocate(PLE_HISTORY_BYTES).map_err(at("ple_history"))?;
        let ple_scratch = context.allocate(PLE_SCRATCH_BYTES).map_err(at("ple_scratch"))?;
        let pool = CpuExpertPool::new(binding, config.cpu_workers).map_err(at("CpuExpertPool::new"))?;
        let empty_session = executor.checkpoint_session(binding, &mut session).map_err(at("checkpoint_session"))?;
        let empty_draft = draft.checkpoint(binding, &session).map_err(at("draft.checkpoint"))?;
        let residency = ResidencyState::new(&config.expert_tier);
        let mut loan = None;
        let expert_cache = match original_serve_residency::open_tier(binding, context, &moe, &config.expert_tier, config.capacity)
            .map_err(at("expert tier"))?
        {
            Some((cache, filled)) => {
                if config.expert_tier.prefill_borrow && config.expert_tier.profile.is_some() {
                    loan = original_serve_residency::loan_slots(&cache, prefill_bytes(layout).map_err(at("prefill bytes"))?)
                        .map_err(at("expert-cache loan"))?;
                }
                operator_note(&format!(
                    "expert cache {} slots ({:.2} GiB, {}), {filled} filled from the profile; the prompt path {}; GPU experts round differently from the CPU's (bench/results/2026-09-27-cache-parity)",
                    cache.slots(),
                    cache.bytes() as f64 / f64::from(1u32 << 30),
                    if cache.per_layer_admission() { "per layer" } else { "global" },
                    match loan {
                        Some(k) => format!("borrows its last {k} slots"),
                        None => "allocates its own buffers".to_owned(),
                    }
                ));
                Some(cache)
            }
            None => None,
        };
        if arena.is_none() && loan.is_none() {
            arena = Some(context.original_prefill_arena(layout).map_err(at("original_prefill_arena"))?);
        }
        Ok(Self {
            binding,
            context,
            full_policy: mtp_full_policy(&rope),
            scalar_policy: mtp_scalar_policy(&rope),
            config,
            settings,
            max_cells,
            rope,
            blobs,
            formats,
            controller,
            broken: None,
            empty_session,
            empty_draft,
            history,
            ple_history,
            ple_scratch,
            arena,
            layout,
            expert_cache,
            loan,
            residency,
            timing: (0.0, 0.0),
            executor,
            draft,
            session,
            pool,
            kar,
            moe,
            dense,
            output,
            embedding,
        })
    }

    /// Wall-clock milliseconds of the last request's prompt phase and decode phase.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn last_timing(&self) -> (f64, f64) {
        self.timing
    }
    /// The VRAM expert tier's counters (`None` when the tier is off).
    pub(crate) fn expert_tier_stats(&self) -> Option<original_serve_residency::ResidencyStats> {
        self.expert_cache.as_ref().map(|cache| {
            let mut stats = self.residency.stats;
            stats.swaps = cache.swaps();
            stats
        })
    }

    /// `Some` once a physical owner was lost: the stack must be closed and rebuilt.
    pub(crate) fn health(&self) -> Option<Error> {
        self.broken
    }

    /// One request. Admission, reset, prompt conditioning and decode in order; see `run_request`.
    pub(crate) fn serve(
        &mut self,
        request: &ServeRequest,
        emit: &mut dyn FnMut(&[i32]) -> Result<()>,
        cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<ServeOutcome, ServeError> {
        let max_context = self.config.max_context;
        run_request(self, request, max_context, emit, cancel)
    }

    /// Close every owner in dependency order; the first failure is reported after all were attempted.
    pub(crate) fn close(self) -> Result<()> {
        let Self {
            history, ple_history, ple_scratch, arena, expert_cache, executor, draft, session, pool, kar, moe, dense, output,
            embedding, ..
        } = self;
        let mut first: Option<Error> = None;
        let mut note = |result: Result<()>| {
            if let Err(error) = result {
                first.get_or_insert(error);
            }
        };
        note(history.close());
        note(ple_history.release().map_err(|_| Error::CudaExecution));
        note(ple_scratch.release().map_err(|_| Error::CudaExecution));
        drop(arena);
        if let Some(cache) = expert_cache {
            note(cache.close().map_err(|e| super::original_serve_verifier::driver_error(&e)));
        }
        note(executor.close());
        note(draft.close());
        drop((session, pool, kar));
        note(moe.close());
        note(dense.close());
        note(output.close());
        note(embedding.close());
        first.map_or(Ok(()), Err)
    }

    fn mark_broken(&mut self, error: Error) {
        self.broken.get_or_insert(error);
    }

    /// Hand the twelve QSA owners to a fresh verifier and run the request's decode phase over it.
    fn decode_phase(
        &mut self,
        request: &ServeRequest,
        emit: &mut dyn FnMut(&[i32]) -> Result<()>,
        cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let Self {
            binding,
            context,
            config,
            settings,
            max_cells,
            rope,
            blobs,
            formats,
            full_policy,
            controller,
            history,
            ple_history,
            ple_scratch,
            executor,
            draft,
            session,
            pool,
            kar,
            moe,
            dense,
            output,
            broken,
            expert_cache,
            residency,
            ..
        } = self;
        let binding: &ModelBinding = *binding;
        let context: &'ctx Context<'ctx> = *context;
        if controller.is_failed() {
            // a failed restore/finish poisoned the controller; its adaptive cadence is the only thing lost
            *controller = settings.controller()?;
        }
        crate::bringup_trace!("DBG[{:.0}s] decode_phase start", dbg_el());
        let sampling = RequestSampling::new(request.params, request.path)?;
        let n = request.prompt.len();
        let base = session.original_verified_base()?;
        crate::bringup_trace!("DBG[{:.0}s] decode: base position {} (n-1 = {})", dbg_el(), base.position, n as u64 - 1);
        if base.position != (n as u64 - 1) {
            return Err(Error::IdentityMismatch.into());
        }
        seed_ple_history(&base, ple_history).map_err(|f| SpecError::Forward(f.error))?;
        // the window reads the shared experts of all 48 layers in place: load/refresh them together first
        let shared = moe.ensure_original_verify_shared(binding)?;
        crate::bringup_trace!("DBG[{:.0}s] decode: shared experts loaded", dbg_el());
        let owners = executor.take_qsa_owners()?;
        let ple_history: &DeviceBuffer<'ctx> = &*ple_history;
        let weights = VerifyWeights { dense: &*dense, moe: &*moe, shared: &shared, formats: &*formats, ple_scratch: &*ple_scratch };
        let assembled = assemble(
            binding, &weights, context, &*output, &base, owners, ple_history, rope, blobs, settings.max_t, *max_cells,
        );
        crate::bringup_trace!("DBG[{:.0}s] decode: assemble -> {}", dbg_el(), if assembled.is_ok() { "ok" } else { "ERR" });
        let resources = match assembled {
            Ok(resources) => resources,
            Err(lost) => {
                operator_line("assemble", &lost.failure);
                if let Some(owners) = lost.owners {
                    if let Err(error) = executor.adopt_qsa_owners(binding, &*dense, &mut *session, owners) {
                        broken.get_or_insert(error);
                    }
                } else {
                    broken.get_or_insert(Error::IdentityMismatch);
                }
                return Err(SpecError::Forward(lost.failure.error));
            }
        };
        let DecodeResources { verifier, qsa, slots } = resources;
        let committed = request.prompt[..n - 1].to_vec();
        // The window's expert tier: the GPU share first and the CPU pool on the rest, or the CPU pool alone.
        let mut gpu_pool;
        let pool: &mut dyn OriginalServePool<'ctx> = match (expert_cache.as_mut(), moe.original_expert_bank()) {
            (Some(cache), Some(bank)) => {
                gpu_pool = GpuExpertPool {
                    binding,
                    moe: &*moe,
                    cache,
                    bank,
                    cpu: &mut *pool,
                    state: &mut *residency,
                    pcie_num: config.expert_tier.pcie_num(),
                    adapt_every: config.expert_tier.adapt_every,
                    adapt_swaps: config.expert_tier.adapt_swaps as usize,
                };
                &mut gpu_pool
            }
            (Some(_), None) => return Err(SpecError::Forward(Error::IdentityMismatch)),
            (None, _) => &mut *pool,
        };
        let owners = HostOwners {
            binding,
            dense: &*dense,
            context,
            session: &mut *session,
            draft: &mut *draft,
            executor: &mut *executor,
            kar: kar.as_mut(),
            history: &mut *history,
            pool,
            qsa: Rc::clone(&qsa),
            slots,
            ple_history,
            policy: &*full_policy,
        };
        let host = OriginalServeHost::new(owners, committed, config.max_context as u64, sampling);
        let (served, verifier, outcome) = match host {
            Err(error) => (Err(SpecError::Forward(error)), verifier, None),
            Ok(host) => {
                let port = super::original_serve_engine::TracePort(NativeServePort::new(verifier, host));
                let engine = OriginalServeEngine::new(port, VOCABULARY, settings.max_t, settings.max_drafts());
                match engine {
                    Err(error) => {
                        // `new` consumed the port on failure; the verifier is gone with it. Treated as lost below.
                        let _ = error;
                        broken.get_or_insert(Error::IdentityMismatch);
                        return Err(SpecError::Forward(Error::IdentityMismatch));
                    }
                    Ok(mut engine) => {
                        crate::bringup_trace!("DBG[{:.0}s] decode: engine ready, serving", dbg_el());
                        let started = Instant::now();
                        let result = engine.set_min_p(request.spec_min_p).map_err(SpecError::Forward).and_then(|()| {
                            serve_request(
                                controller,
                                &mut engine,
                                &request.prompt,
                                request.max_new,
                                request.spec_min_p,
                                &request.eos,
                                |tokens| emit(tokens),
                                &mut *cancel,
                                || started.elapsed().as_secs_f64() * 1e3,
                            )
                        });
                        if let Err(e) = &result { crate::bringup_trace!("DBG[{:.0}s] serve_request err {e:?}", dbg_el()); }
                        let (mut verifier, mut host) = engine.into_port().0.into_parts();
                        if result.is_ok() && config.settle_state {
                            if let Err(error) = host.settle_state(&mut verifier) {
                                broken.get_or_insert(error);
                            }
                        }
                        let outcome = host.finish();
                        (result, verifier, Some(outcome))
                    }
                }
            }
        };
        // The MTP drafter's cached round programs and staged window are bound to THIS verifier's bank: release them before the
        // bank closes (it is shared while they live) and so the next request captures against its own bank.
        if let Err(error) = executor.mtp_release_verifier(binding) {
            operator_line("release MTP verifier bindings", &failure(error));
            broken.get_or_insert(error);
        }
        // Close the verifier (drains both streams, drops the graphs) and take the physical owners back at
        // the session's lineage; an abandoned window is rolled back there.
        match disassemble(DecodeResources { verifier, qsa, slots }) {
            Ok(owners) => {
                if let Err(error) = executor.adopt_qsa_owners(binding, &*dense, &mut *session, owners) {
                    broken.get_or_insert(error);
                }
            }
            Err(lost) => {
                operator_line("disassemble", &lost);
                broken.get_or_insert(lost.error);
            }
        }
        if outcome.is_some_and(|o| o.failed) {
            broken.get_or_insert(Error::IdentityMismatch);
        }
        served
    }

    /// Condition `prompt[..n-1]` through the batched Original prefill, one chunk transaction at a time.
    /// With the expert tier the prompt path borrows the cache's last slots for the request (the unlent prefix
    /// still serves its hits) and every lent slot is refilled before the decode phase, also on failure.
    fn prefill_phase(
        &mut self,
        request: &ServeRequest,
        cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<(), SpecError> {
        let Self {
            binding, config, settings, moe, arena, layout, expert_cache, loan, executor, draft, session, kar, dense,
            embedding, scalar_policy, ..
        } = self;
        let binding: &ModelBinding = *binding;
        let n = request.prompt.len();
        crate::bringup_trace!("DBG[{:.0}s] prefill_phase start n={n}", dbg_el());
        // generate.cpp `apply_pending(true)` at a request start: the swaps in flight land first.
        if let Some(cache) = expert_cache.as_mut() {
            cache.wait_swaps().map_err(|e| SpecError::Forward(super::original_serve_verifier::driver_error(&e)))?;
        }
        // generate.cpp: mtp.set_prompt_len(n) before the prompt is read; the draft cap and the request's
        // sampling parameters configure the actor for the whole request.
        executor.set_mtp_prompt_len(binding, n as i64)?;
        executor.set_mtp_max_drafts(binding, i32::try_from(settings.max_drafts()).map_err(|_| Error::Overflow)?)?;
        executor.set_mtp_draft_sampling(binding, &request.params)?;
        if n < 2 {
            return Ok(());
        }
        let tokens: Vec<u32> = request.prompt.iter().map(|&t| t as u32).collect();
        let source = OriginalPromptInput::from_tokenized(binding, &tokens)?;
        let options = PromptOptions {
            context_tokens: usize::try_from(config.max_context).map_err(|_| Error::Overflow)?,
            prompt_cache: false,
            turn_token: None,
            root_min: 0,
            // every conditioning read goes through the batched prefill (the verify-window read of short
            // prompts needs the verifier during the prompt phase; see the open items)
            short_read: 64,
            force_batched: true,
            verify_width: 4,
            auto_max: 8192,
        };
        let plan = PromptPlan::new(&tokens, 0, None, None, options, config.capacity).map_err(|e| { crate::bringup_trace!("DBG[{:.0}s] PromptPlan::new err {e:?} (n={n} capacity={})", dbg_el(), config.capacity); plan_error(e) })?;
        crate::bringup_trace!("DBG[{:.0}s] prompt plan ok", dbg_el());
        let mut actions = Vec::new();
        for action in plan {
            crate::bringup_trace!("DBG[{:.0}s] prompt action path={:?} first={} count={}", dbg_el(), action.path, action.first, action.count);
            if action.path == PromptPath::FinalSeed {
                // the last prompt token is the first verify input of the decode phase
                break;
            }
            let PromptPath::Batched { .. } = action.path else {
                return Err(Error::IdentityMismatch.into());
            };
            actions.push((action.first, action.count));
        }
        let mut chunks = PromptChunks {
            binding,
            executor: &mut *executor,
            dense: &*dense,
            session: &mut *session,
            source: &source,
            kar: kar.as_mut(),
            moe: &mut *moe,
            draft: &mut *draft,
            embedding: &*embedding,
            scalar_policy: &*scalar_policy,
        };
        let read = match (*loan, expert_cache.as_mut(), arena.as_mut()) {
            (Some(slots), Some(cache), _) if !actions.is_empty() => {
                let read = match cache.lend_prefill_tail(slots, *layout) {
                    Ok(mut lent) => chunks.run(&actions, &mut lent, cancel),
                    Err(e) => Err(SpecError::Forward(super::original_serve_verifier::driver_error(&e))),
                };
                // generate.cpp `refill`: every lent slot is given back before a window reads, whatever happened
                let refilled = original_serve_residency::refill_lent(binding, &*moe, cache);
                match (read, refilled) {
                    (Ok(()), Err(error)) => Err(SpecError::Forward(error)),
                    (read, _) => read,
                }
            }
            (_, _, Some(own)) => chunks.run(&actions, own, cancel),
            (_, _, None) if actions.is_empty() => Ok(()),
            _ => Err(Error::IdentityMismatch.into()),
        };
        read?;
        if session.target_origin()?.next_position() != (n as u64 - 1) {
            return Err(Error::IdentityMismatch.into());
        }
        Ok(())
    }
}

/// The owners one batched prompt chunk needs, so the chunks run over the stack's own buffers or a loan.
struct PromptChunks<'s, 'ctx> {
    binding: &'s ModelBinding,
    executor: &'s mut OriginalPromptExecutor<'ctx>,
    dense: &'s DenseWeightCache<'ctx>,
    session: &'s mut QwenSession<'ctx>,
    source: &'s Rc<OriginalPromptInput>,
    kar: Option<&'s mut KarPleCache<'ctx>>,
    moe: &'s mut MoeWeightCache<'ctx>,
    draft: &'s mut super::session::original_prompt::draft::OriginalDraftSession<'ctx>,
    embedding: &'s OriginalPromptEmbedding<'ctx>,
    scalar_policy: &'s OriginalMtpScalarPolicy,
}
impl<'ctx> PromptChunks<'_, 'ctx> {
    fn run(
        &mut self,
        actions: &[(usize, usize)],
        arena: &mut OriginalPrefillArena<'_, 'ctx>,
        cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<(), SpecError> {
        for &(first, count) in actions {
            if self.session.target_origin()?.next_position() != first as u64 {
                return Err(Error::IdentityMismatch.into());
            }
            if cancel() {
                return Err(SpecError::Cancelled);
            }
            let pending = self.executor.forward(
                self.binding,
                self.dense,
                &mut *self.session,
                self.source,
                count,
                self.kar.as_deref_mut(),
                &mut *self.moe,
                &mut *arena,
                &mut *self.draft,
                self.embedding,
                self.scalar_policy,
                || cancel(),
            );
            if let Err(e) = &pending { crate::bringup_trace!("DBG[{:.0}s] executor.forward err {e:?}", dbg_el()); }
            let pending = match pending {
                Ok(pending) => pending,
                Err(error) if cancel() => {
                    let _ = error;
                    return Err(SpecError::Cancelled);
                }
                Err(error) => return Err(SpecError::Forward(error)),
            };
            crate::bringup_trace!("DBG[{:.0}s] forward ok, publishing", dbg_el());
            pending.publish()?;
            crate::bringup_trace!("DBG[{:.0}s] published", dbg_el());
        }
        Ok(())
    }
}


static DBG_T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
/// Bring-up tracing clock (seconds since the first call); remove together with the DBG lines.
pub(crate) fn dbg_el() -> f32 {
    DBG_T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f32()
}

fn operator_note(text: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve {text}");
}

fn operator_line(what: &str, failure: &ServeFailure) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "leleka-serve {what}: {}", failure.describe());
}

impl<'a, 'ctx> RequestOwners for OriginalServeStack<'a, 'ctx> {
    fn is_fresh(&self) -> bool {
        self.broken.is_none()
            && self.session.original_state_lag().is_none()
            && self.session.target_origin().is_ok_and(|origin| origin.next_position() == 0)
    }
    fn reset(&mut self) -> std::result::Result<(), Error> {
        if let Some(error) = self.broken {
            return Err(error);
        }
        let result = (|| {
            let empty = self.empty_session.rebased_empty(&self.session)?;
            self.executor.restore_session(self.binding, &self.dense, &mut self.session, &empty)?;
            self.draft.reset_to_empty(self.binding, &self.dense, &self.session, &self.empty_draft)
        })();
        if let Err(error) = result {
            self.mark_broken(error);
        }
        result
    }
    fn prefill(&mut self, request: &ServeRequest, cancel: &mut dyn FnMut() -> bool) -> std::result::Result<(), SpecError> {
        let started = Instant::now();
        self.timing = (0.0, 0.0);
        let result = self.prefill_phase(request, cancel);
        self.timing.0 = started.elapsed().as_secs_f64() * 1e3;
        result
    }
    fn decode(
        &mut self,
        request: &ServeRequest,
        emit: &mut dyn FnMut(&[i32]) -> Result<()>,
        cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let started = Instant::now();
        let result = self.decode_phase(request, emit, cancel);
        self.timing.1 = started.elapsed().as_secs_f64() * 1e3;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_chunk_is_an_admitted_capacity_and_validation_follows_the_prefill_rules() {
        let config = StackConfig::new(4096);
        assert!(ADMITTED_CAPACITIES.contains(&config.capacity));
        for capacity in [256usize, 1024, 8192] {
            assert!(StackConfig { capacity, ..config.clone() }.validate().is_ok(), "{capacity}");
        }
        for capacity in [0usize, 255, 300, 16384, 32768] {
            assert!(StackConfig { capacity, ..config.clone() }.validate().is_err(), "{capacity}");
        }
        assert!(StackConfig { max_context: 0, ..config.clone() }.validate().is_err());
        assert!(StackConfig { cpu_workers: 0, ..config.clone() }.validate().is_err());
        assert!(StackConfig { cpu_workers: 65, ..config.clone() }.validate().is_err());
        assert!(StackConfig { max_context: i64::MAX, ..config }.validate().is_err());
    }

    #[test]
    fn plan_errors_keep_their_class() {
        assert_eq!(plan_error(PlanError::InvalidInput), Error::InvalidDimension);
        assert_eq!(plan_error(PlanError::Overflow), Error::Overflow);
    }
}

//! Methods of `ChunkEnv`: `new`, `with_boundary`, `native_prompt`. Methods of `ChunkRun`: `window`.
//! Defines `MicroBank`, `MicroBank`, `NativeMoe` and 6 more.

use super::{
    AllocationTrace, AttentionHandoff, BindingIdentity, BoundLayerKind, ChunkMoePolicy, DenseWeightCache, Dimension,
    Error, ForwardPhase, GdnStage, GrRead, GrStage, InjectedResidual, InputStage, KarPleCache, LayerEntry, LayerId,
    MicroEnv, ModelBinding, MoeExpertStage, MoeRouteStage, MoeWeightCache, OutputStage, Position, PrefillChunkInputs,
    PrefillChunkPlan, QsaAttentionStage, QsaIndexStage, QsaPrepareRequest, QwenChunkTxn, QwenForward, QwenSession,
    QwenStepTxn, Result, Stage, StepCaches, StepPurpose, StepRequest, TargetStepOrigin, TokenId, VerificationChunk,
    VerificationSource, WindowCaches, chunk_diagnostic, diagnose, prepare_layer_attention_micro,
    prepare_micro_ffn_rows, prepare_q6_layer_columns, qwen_forward, read_chunk_attention_ffn, read_layer_attention,
    validate_layer_plan,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::window_numeric;
use leleka_cuda_driver::Context;

mod chunk_layer;
mod chunk_setup;
mod host_attention;
mod window_attention;
mod window_experts;
mod window_ffn;
mod window_ffn_flow;

/// The retained GR bank of a micro window (native builds only).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type MicroBank<'ctx> = crate::qwen_forward::gr::GrMicroAttentionBank<'ctx>;
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
type MicroBank<'ctx> = std::marker::PhantomData<&'ctx ()>;

/// The native MoE products of a micro window (native builds only).
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
type NativeMoe<'driver> = crate::qwen_forward::moe_prefill_batch::MoeMicroProducts<'driver>;
#[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
type NativeMoe<'driver> = std::marker::PhantomData<&'driver ()>;

/// The rows a chunk transaction opens with: their tokens, the known next token and the host byte budget.
#[derive(Clone, Copy)]
struct ChunkOpening<'a> {
    tokens: &'a [TokenId],
    known_next: Option<TokenId>,
    host_remaining: usize,
}

/// What every phase of one prefill chunk reads and no phase changes.
#[derive(Clone, Copy)]
struct ChunkEnv<'a, 'ctx, 'driver> {
    binding: &'a ModelBinding,
    dense: &'a DenseWeightCache<'ctx>,
    /// The MMQ actor context of the MoE cache.
    context: &'driver Context<'driver>,
    policy: ChunkMoePolicy,
    micro_gr: bool,
    windowed: bool,
    /// The device GDN verification workspace is open.
    verifying: bool,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    boundary: Option<&'a window_numeric::BoundaryPlan>,
}

impl<'a, 'ctx, 'driver> ChunkEnv<'a, 'ctx, 'driver> {
    fn new(
        binding: &'a ModelBinding,
        dense: &'a DenseWeightCache<'ctx>,
        context: &'driver Context<'driver>,
        (policy, windowed): (ChunkMoePolicy, bool),
        verifying: bool,
    ) -> Self {
        Self {
            binding,
            dense,
            context,
            policy,
            micro_gr: QwenForward::uses_micro_gr(policy),
            windowed,
            verifying,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            boundary: None,
        }
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    fn with_boundary(self, boundary: Option<&'a window_numeric::BoundaryPlan>) -> Self {
        Self { boundary, ..self }
    }

    fn native_prompt(&self) -> bool {
        matches!(self.policy, ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr)
    }
}

/// What the layers of one prefill chunk advance: the chunk transaction, the previous residuals of the rows the run
/// covers (the whole chunk, or one window of it), the routed-expert weight cache and the cancellation probe.
struct ChunkRun<'r, 'chunk, 'driver, Cancel: FnMut() -> bool> {
    chunk: &'r mut QwenChunkTxn<'chunk, 'driver>,
    previous: &'r mut [Option<InjectedResidual>],
    moe_cache: &'r mut MoeWeightCache<'driver>,
    cancelled: &'r mut Cancel,
}

impl<'chunk, 'driver, Cancel: FnMut() -> bool> ChunkRun<'_, 'chunk, 'driver, Cancel> {
    /// The same run narrowed to the rows `first..end` of one window: their previous residuals only.
    fn window(&mut self, first: usize, end: usize) -> ChunkRun<'_, 'chunk, 'driver, Cancel> {
        ChunkRun {
            chunk: &mut *self.chunk,
            previous: &mut self.previous[first..end],
            moe_cache: &mut *self.moe_cache,
            cancelled: &mut *self.cancelled,
        }
    }
}

/// The contexts of the GDN device owners of a chunk and the verification lease they share.
struct GdnPlan<'ctx> {
    recurrence: Option<&'ctx Context<'ctx>>,
    verification: Option<&'ctx Context<'ctx>>,
    lease: Option<std::rc::Rc<crate::qwen_forward::gdn::verification::ActiveLease>>,
}

/// The chunk's environment, the GDN owners' contexts and the adjusted host budget, once the chunk is admitted.
struct Admitted<'e, 'ctx, 'driver> {
    env: ChunkEnv<'e, 'ctx, 'driver>,
    gdn: GdnPlan<'ctx>,
    layer_bound: Dimension,
    host_remaining: usize,
}

impl QwenForward {
    /// The batched prefill of one chunk: admission, input rows, every layer, then the output head.
    pub(in crate::qwen_forward::executor::prefill_chunk) fn prefill_chunk_planned<'session, 'driver>(
        inputs: PrefillChunkInputs<'_, '_, '_, '_, '_>,
        session: &'session mut QwenSession<'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        mut cancelled: impl FnMut() -> bool,
        plan: PrefillChunkPlan,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        let Admitted { env, mut gdn, layer_bound, host_remaining } =
            Self::admit_chunk(&inputs, session, moe_cache, &plan)?;
        let PrefillChunkInputs { tokens, known_next, output, kar_cache, .. } = inputs;
        let opening = ChunkOpening { tokens, known_next, host_remaining };
        let opened = Self::open_chunk(env, session, opening, kar_cache, &mut cancelled)?;
        let (mut chunk, mut previous, lease) = opened;
        gdn.lease = lease;
        let mut run = ChunkRun { chunk: &mut chunk, previous: &mut previous, moe_cache, cancelled: &mut cancelled };
        if Self::run_prefill_layers(env, &gdn, layer_bound, &mut run)? {
            return Ok(chunk); // Deliberately unfinished: cannot warm or publish.
        }
        Self::finish_prefill_chunk(env, &gdn, output, (&mut chunk, &previous), &mut cancelled)?;
        Ok(chunk)
    }

    /// Validates the layer plan and the caches and builds the environment every phase of the chunk reads.
    fn admit_chunk<'e, 'ctx, 'driver>(
        inputs: &PrefillChunkInputs<'e, '_, '_, '_, 'ctx>,
        session: &QwenSession<'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        plan: &'e PrefillChunkPlan,
    ) -> Result<Admitted<'e, 'ctx, 'driver>> {
        let (binding, dense_cache, rows) = (inputs.binding, inputs.dense_cache, inputs.tokens.len());
        let host_remaining = Self::reserve_cpu_wave(moe_cache, inputs.host_remaining)?;
        let layer_bound = validate_layer_plan(binding)?;
        if layer_bound.get() != 48 {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let policy = (plan.policy, plan.windowed);
        let contexts = Self::admit_chunk_contexts(inputs, session, moe_cache, plan)?;
        let (context, recurrence, verification) = contexts;
        let host_remaining = Self::reserve_native_prefill_host(plan.policy, host_remaining, rows)?;
        let env = ChunkEnv::new(binding, dense_cache, context, policy, verification.is_some());
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let env = env.with_boundary(plan.boundary.as_ref());
        let gdn = GdnPlan { recurrence, verification, lease: None };
        Ok(Admitted { env, gdn, layer_bound, host_remaining })
    }

    /// The cancellation fence, the test observer of the device GDN verification and the output head.
    fn finish_prefill_chunk<'driver>(
        env: ChunkEnv<'_, '_, 'driver>,
        gdn: &GdnPlan<'_>,
        output: &OutputStage<'_, '_>,
        (chunk, previous): (&mut QwenChunkTxn<'_, 'driver>, &[Option<InjectedResidual>]),
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        Self::ensure_live(&mut *cancelled)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if gdn.lease.is_some() {
            chunk.materialize_device_gdn_observer(env.binding, env.dense, &mut *cancelled)?;
        }
        Self::execute_chunk_head(env, output, chunk, previous, cancelled)
    }
}

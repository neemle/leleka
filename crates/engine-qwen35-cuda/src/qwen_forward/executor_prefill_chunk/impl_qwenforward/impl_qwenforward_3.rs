//! Moved out of the parent module by STRA-338: impl QwenForward (3).
//!
//! `prepare_prefill_chunk_with_policy_windowed` is the batched prefill of one chunk. STRA-338 size: its phases live in
//! the child modules, in the order they run: setup, layer loop, window attention, window FFN rows, expert execution.

#[allow(unused_imports)]
use super::*;
use leleka_cuda_driver::Context;

#[path = "impl_qwenforward_3/chunk_layer.rs"]
mod chunk_layer;
#[path = "impl_qwenforward_3/chunk_setup.rs"]
mod chunk_setup;
#[path = "impl_qwenforward_3/host_attention.rs"]
mod host_attention;
#[path = "impl_qwenforward_3/window_attention.rs"]
mod window_attention;
#[path = "impl_qwenforward_3/window_experts.rs"]
mod window_experts;
#[path = "impl_qwenforward_3/window_ffn.rs"]
mod window_ffn;
#[path = "impl_qwenforward_3/window_ffn_flow.rs"]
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
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn prepare_prefill_chunk_with_policy_windowed<'session, 'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &'session mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        cancelled: impl FnMut() -> bool,
        policy: ChunkMoePolicy,
        windowed: bool,
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] boundary: Option<
            window_numeric::BoundaryPlan,
        >,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        let inputs = Chunk { binding, tokens, known_next, output, kar_cache, dense_cache, host_remaining };
        let plan = Plan::new(policy, windowed);
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let plan = plan.with_boundary(boundary);
        Self::prefill_chunk_planned(inputs, session, moe_cache, cancelled, plan)
    }

    /// The batched prefill of one chunk: admission, input rows, every layer, then the output head.
    pub(super) fn prefill_chunk_planned<'session, 'driver>(
        inputs: Chunk<'_, '_, '_, '_, '_>,
        session: &'session mut QwenSession<'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        mut cancelled: impl FnMut() -> bool,
        plan: Plan,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        let Admitted { env, mut gdn, layer_bound, host_remaining } =
            Self::admit_chunk(&inputs, session, moe_cache, &plan)?;
        let Chunk { tokens, known_next, output, kar_cache, .. } = inputs;
        let opened = Self::open_chunk(env, session, (tokens, known_next), host_remaining, kar_cache, &mut cancelled)?;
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
        inputs: &Chunk<'e, '_, '_, '_, 'ctx>,
        session: &QwenSession<'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        plan: &'e Plan,
    ) -> Result<Admitted<'e, 'ctx, 'driver>> {
        let (binding, dense_cache, rows) = (inputs.binding, inputs.dense_cache, inputs.tokens.len());
        let host_remaining = Self::reserve_cpu_wave(moe_cache, inputs.host_remaining)?;
        let layer_bound = validate_layer_plan(binding)?;
        if layer_bound.get() != 48 {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let policy = (plan.policy, plan.windowed);
        let contexts = Self::admit_chunk_contexts(binding, rows, session, moe_cache, dense_cache, policy)?;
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

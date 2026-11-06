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

/// The contexts of the GDN device owners of a chunk and the verification lease they share.
struct GdnPlan<'ctx> {
    recurrence: Option<&'ctx Context<'ctx>>,
    verification: Option<&'ctx Context<'ctx>>,
    lease: Option<std::rc::Rc<crate::qwen_forward::gdn::verification::ActiveLease>>,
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
        mut cancelled: impl FnMut() -> bool,
        policy: ChunkMoePolicy,
        windowed: bool,
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] boundary: Option<
            window_numeric::BoundaryPlan,
        >,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        let host_remaining = Self::reserve_cpu_wave(moe_cache, host_remaining)?;
        let layer_bound = validate_layer_plan(binding)?;
        if layer_bound.get() != 48 {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let rows = tokens.len();
        let (context, recurrence, verification) =
            Self::admit_chunk_contexts(binding, rows, session, moe_cache, dense_cache, (policy, windowed))?;
        let host_remaining = Self::reserve_native_prefill_host(policy, host_remaining, rows)?;
        let env = ChunkEnv::new(binding, dense_cache, context, (policy, windowed), verification.is_some());
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let env = env.with_boundary(boundary.as_ref());
        let opened = Self::open_chunk(env, session, (tokens, known_next), host_remaining, kar_cache, &mut cancelled)?;
        let (mut chunk, mut previous, lease) = opened;
        let plan = GdnPlan { recurrence, verification, lease };
        if Self::run_prefill_layers(env, &plan, layer_bound, (&mut chunk, &mut previous), moe_cache, &mut cancelled)? {
            return Ok(chunk); // Deliberately unfinished: cannot warm or publish.
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if plan.lease.is_some() {
            chunk.materialize_device_gdn_observer(binding, dense_cache, &mut cancelled)?;
        }
        Self::execute_chunk_head(env, output, &mut chunk, &previous, &mut cancelled)?;
        Ok(chunk)
    }
}

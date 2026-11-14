//! STRA-338 size: the inputs and the joint target+draft publication shared by the prefill chunk entry points.

use super::{
    ChunkMoePolicy, DenseWeightCache, Error, KarPleCache, ModelBinding, MoeWeightCache, OutputStage, QwenForward,
    QwenSession, Result, Stage, TargetStepProduct, TokenId,
};
#[cfg(all(test, target_arch = "x86_64"))]
use super::window_numeric;
use crate::qwen_forward::mtp_decode::MtpDecoder;
#[cfg(test)]
use leleka_cuda_driver::Context;

/// The borrowed inputs of one prefill chunk (the session and the MoE cache travel beside them).
pub(crate) struct PrefillChunkInputs<'a, 'x, 'y, 'k, 'd> {
    pub(crate) binding: &'a ModelBinding,
    pub(crate) tokens: &'a [TokenId],
    pub(crate) known_next: Option<TokenId>,
    pub(crate) output: &'a OutputStage<'x, 'y>,
    pub(crate) kar_cache: Option<&'a mut KarPleCache<'k>>,
    pub(crate) dense_cache: &'a DenseWeightCache<'d>,
    pub(crate) host_remaining: usize,
}

/// How the chunk runs: the MoE policy, the outer256 window, and the test boundary.
pub(in crate::qwen_forward::executor::prefill_chunk) struct PrefillChunkPlan {
    pub(super) policy: ChunkMoePolicy,
    pub(super) windowed: bool,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) boundary: Option<window_numeric::BoundaryPlan>,
}

impl PrefillChunkPlan {
    /// The plan of a chunk under `policy`; `windowed` selects the outer256 window.
    pub(in crate::qwen_forward::executor::prefill_chunk) fn new(policy: ChunkMoePolicy, windowed: bool) -> Self {
        Self {
            policy,
            windowed,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            boundary: None,
        }
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward::executor::prefill_chunk) fn with_boundary(
        self,
        boundary: Option<window_numeric::BoundaryPlan>,
    ) -> Self {
        Self { boundary, ..self }
    }
}

impl QwenForward {
    /// Prepares the chunk, warms the one private draft branch and publishes target and draft together.
    pub(super) fn joint_chunk<'driver>(
        inputs: PrefillChunkInputs<'_, '_, '_, '_, '_>,
        session: &mut QwenSession<'driver>,
        (draft, moe_cache): (&mut MtpDecoder, &mut MoeWeightCache<'driver>),
        mut cancelled: impl FnMut() -> bool,
        plan: PrefillChunkPlan,
    ) -> Result<Option<TargetStepProduct>> {
        let binding = inputs.binding;
        let mut txn = Self::prefill_chunk_planned(inputs, session, moe_cache, &mut cancelled, plan)?;
        Self::ensure_live(&mut cancelled)?;
        // Every actual outer row has completed all48 target layers. Only now
        // warm the one private draft branch and publish target+draft together.
        let ready = draft.stage_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)?;
        Self::ensure_live(&mut cancelled)?;
        Ok(txn.publish_joint(ready)?.into_target_product())
    }

    /// Refuses with the executor error when the caller cancelled.
    pub(super) fn ensure_live(cancelled: &mut impl FnMut() -> bool) -> Result<()> {
        if cancelled() { Err(Error::Unsupported(Stage::Executor)) } else { Ok(()) }
    }
}

/// Test-only trace of the context's allocation when a candidate stage refuses; a no-op in production builds.
pub(super) struct AllocationTrace<'ctx> {
    #[cfg(test)]
    context: &'ctx Context<'ctx>,
    #[cfg(not(test))]
    context: std::marker::PhantomData<&'ctx ()>,
}

impl<'ctx> AllocationTrace<'ctx> {
    #[cfg(test)]
    pub(super) fn begin<'driver>(
        binding: &ModelBinding,
        session: &QwenSession<'driver>,
        moe_cache: &MoeWeightCache<'ctx>,
    ) -> Result<Self> {
        Ok(Self { context: moe_cache.mmq_context(binding, session.mtp_context()?)? })
    }

    #[cfg(not(test))]
    pub(super) fn begin<'driver>(
        _binding: &ModelBinding,
        _session: &QwenSession<'driver>,
        _moe_cache: &MoeWeightCache<'ctx>,
    ) -> Result<Self> {
        Ok(Self { context: std::marker::PhantomData })
    }

    #[cfg(test)]
    pub(super) fn report(&self, stage: &str, rows: usize, error: &Error) {
        let (allocated, budget) = (self.context.allocated_bytes(), self.context.budget_bytes());
        eprintln!(
            "PUBLIC candidate allocation stage={stage} rows={rows} allocated={allocated} budget={budget} \
             error={error:?}"
        );
    }

    #[cfg(not(test))]
    pub(super) fn report(&self, _stage: &str, _rows: usize, _error: &Error) {}
}

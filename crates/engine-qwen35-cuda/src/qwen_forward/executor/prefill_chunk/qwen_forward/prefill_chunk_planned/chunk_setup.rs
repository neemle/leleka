//! Admission, transaction begin, input rows and output head of one prefill chunk.

#[cfg(all(test, target_arch = "x86_64"))]
use super::window_numeric;
use super::{
    ChunkEnv, ChunkMoePolicy, ChunkOpening, Context, DenseWeightCache, Error, InjectedResidual, InputStage,
    KarPleCache, ModelBinding, MoeWeightCache, OutputStage, PrefillChunkInputs, PrefillChunkPlan, QwenChunkTxn,
    QwenForward, QwenSession, QwenStepTxn, Result, Stage, chunk_diagnostic,
};

/// The MMQ actor context, and the contexts of the recurrence and verification GDN owners when they are in use.
type ChunkContexts<'ctx, 'driver> =
    (&'driver Context<'driver>, Option<&'ctx Context<'ctx>>, Option<&'ctx Context<'ctx>>);

/// The chunk transaction, its per-row previous residuals and the device GDN verification lease.
type OpenChunk<'session, 'driver> = (
    QwenChunkTxn<'session, 'driver>,
    Vec<Option<InjectedResidual>>,
    Option<std::rc::Rc<crate::qwen_forward::gdn::verification::ActiveLease>>,
);

impl QwenForward {
    /// Independent actual CPU wave and ephemeral staging coexist.
    /// Both are inside the unchanged 512MiB request admission.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn reserve_cpu_wave(moe_cache: &MoeWeightCache<'_>, host_remaining: usize) -> Result<usize> {
        if moe_cache.uses_strata_adaptive_experts() {
            host_remaining.checked_sub((48 + 16) * 1024 * 1024).ok_or(Error::InputAllocation)
        } else {
            Ok(host_remaining)
        }
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn reserve_cpu_wave(_moe_cache: &MoeWeightCache<'_>, host_remaining: usize) -> Result<usize> {
        Ok(host_remaining)
    }

    /// Validates the dense and MoE caches against the binding and returns the contexts the chunk runs on.
    pub(super) fn admit_chunk_contexts<'ctx, 'driver>(
        inputs: &PrefillChunkInputs<'_, '_, '_, '_, 'ctx>,
        session: &QwenSession<'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        plan: &PrefillChunkPlan,
    ) -> Result<ChunkContexts<'ctx, 'driver>> {
        let (binding, dense_cache, rows) = (inputs.binding, inputs.dense_cache, inputs.tokens.len());
        let (policy, windowed) = (plan.policy, plan.windowed);
        let native = matches!(policy, ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr);
        let context = Self::admit_mmq_context(binding, rows, session, moe_cache, (dense_cache, native))?;
        // Only the existing explicit experimental windowed256 policy opts in.
        let recurrence_context =
            if windowed && native { Some(dense_cache.retained_context(binding, context)?) } else { None };
        let verification_context = if matches!(policy, ChunkMoePolicy::ExperimentalMtpVerification)
            && dense_cache.has_gdn_verification_workspace()
        {
            Some(dense_cache.retained_context(binding, context)?)
        } else {
            None
        };
        Ok((context, recurrence_context, verification_context))
    }

    /// The MMQ actor context of the MoE cache, validated against the dense cache and the target session.
    fn admit_mmq_context<'driver>(
        binding: &ModelBinding,
        rows: usize,
        session: &QwenSession<'driver>,
        moe_cache: &mut MoeWeightCache<'driver>,
        (dense_cache, native): (&DenseWeightCache<'_>, bool),
    ) -> Result<&'driver Context<'driver>> {
        chunk_diagnostic("dense-cache-validate", None, 0, rows, dense_cache.validate(binding))?;
        // Immutable weights and eagerly reserved scratch are charged before
        // chunk admission. The existing 128MiB transient reserve is preserved.
        let context = chunk_diagnostic("target-context", None, 0, rows, session.mtp_context())?;
        // Revalidate the genuine actor Context and retain its cache lifetime,
        // independent of the upcoming mutable session transaction borrow.
        let context = moe_cache.mmq_context(binding, context)?;
        chunk_diagnostic("moe-prepare-step", None, 0, rows, moe_cache.prepare_step(binding, context))?;
        if !native && dense_cache.gdn_four_borrow(binding, context)? {
            // Retained full QK/H/Gate/Beta are additional to the unchanged
            // typed+physical128MiB reserve, before any row/input/weight loan.
            let retained = crate::qwen_forward::gdn::GdnShape::of(binding.dims()).four_borrow_bytes();
            moe_cache.reserve_mmq_transient(binding, context, retained)?;
        }
        Ok(context)
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn uses_micro_gr(policy: ChunkMoePolicy) -> bool {
        matches!(
            policy,
            ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr | ChunkMoePolicy::ExperimentalMtpVerification
        )
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn uses_micro_gr(_policy: ChunkMoePolicy) -> bool {
        false
    }

    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(super) fn reserve_native_prefill_host(
        policy: ChunkMoePolicy,
        host_remaining: usize,
        rows: usize,
    ) -> Result<usize> {
        if matches!(policy, ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr) {
            host_remaining
                .min(512 * 1024 * 1024)
                .checked_sub(QwenChunkTxn::native_prefill_host_charge(rows)?)
                .ok_or(Error::InputAllocation)
        } else {
            Ok(host_remaining)
        }
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    pub(super) fn reserve_native_prefill_host(
        _policy: ChunkMoePolicy,
        host_remaining: usize,
        _rows: usize,
    ) -> Result<usize> {
        Ok(host_remaining)
    }

    /// Opens the chunk transaction; the policy selects the verification, windowed or plain flavour.
    pub(super) fn begin_chunk<'session, 'driver>(
        env: ChunkEnv<'_, '_, '_>,
        session: &'session mut QwenSession<'driver>,
        opening: ChunkOpening<'_>,
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        let ChunkOpening { tokens, known_next, host_remaining } = opening;
        let (binding, policy, windowed) = (env.binding, env.policy, env.windowed);
        let begun = if matches!(policy, ChunkMoePolicy::ExperimentalMtpVerification) {
            if !windowed || known_next.is_some() {
                return Err(Error::IdentityMismatch);
            }
            QwenChunkTxn::begin_mtp_verification(session, binding, tokens, host_remaining)
        } else if windowed {
            QwenChunkTxn::begin_windowed256(session, binding, tokens, known_next, host_remaining)
        } else {
            QwenChunkTxn::begin(session, binding, tokens, known_next, host_remaining)
        };
        chunk_diagnostic("chunk-begin", None, 0, tokens.len(), begun)
    }

    /// Begins the chunk transaction, opens the verification owner when the policy has one and consumes the inputs.
    /// Returns the chunk, the (still empty) per-row residuals and the verification lease.
    pub(super) fn open_chunk<'session, 'driver>(
        env: ChunkEnv<'_, '_, 'driver>,
        session: &'session mut QwenSession<'driver>,
        opening: ChunkOpening<'_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<OpenChunk<'session, 'driver>> {
        let host_remaining = opening.host_remaining;
        let mut chunk = Self::begin_chunk(env, session, opening)?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if matches!(env.boundary, Some(window_numeric::BoundaryPlan::FullMicro2)) {
            chunk.test_use_micro2()?;
        }
        if env.verifying {
            chunk.enable_device_gdn_verification(env.binding, env.dense, host_remaining)?;
        }
        let lease = if env.verifying { chunk.device_gdn_lease()? } else { None };
        let mut previous = Vec::new();
        previous.try_reserve_exact(chunk.len()).map_err(|_| Error::InputAllocation)?;
        previous.resize_with(chunk.len(), || None);
        Self::consume_chunk_inputs(env.binding, &mut chunk, kar_cache, cancelled)?;
        Ok((chunk, previous, lease))
    }

    /// Consumes the input of every row of the chunk (embedding, and the PLE row when the binding has one).
    pub(super) fn consume_chunk_inputs(
        binding: &ModelBinding,
        chunk: &mut QwenChunkTxn<'_, '_>,
        mut kar_cache: Option<&mut KarPleCache<'_>>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        for index in 0..chunk.len() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let (token, pos) = chunk.row_ids(index)?;
            chunk_diagnostic(
                "input",
                None,
                index,
                1,
                chunk.input(index, |txn| match (binding.kar_ple_binding(), kar_cache.as_deref_mut()) {
                    (None, None) => InputStage::consume(binding, token, pos, txn),
                    (Some(_), Some(cache)) => InputStage::consume_kar(binding, cache, token, pos, txn),
                    _ => Err(Error::IdentityMismatch),
                }),
            )?;
        }
        Ok(())
    }

    /// The output head over the last row, then the chunk's own finish (or the MTP verification finish).
    pub(super) fn execute_chunk_head<'driver>(
        env: ChunkEnv<'_, '_, 'driver>,
        output: &OutputStage<'_, '_>,
        chunk: &mut QwenChunkTxn<'_, 'driver>,
        previous: &[Option<InjectedResidual>],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<()> {
        let verification = matches!(env.policy, ChunkMoePolicy::ExperimentalMtpVerification);
        let mut execute_head = |txn: &mut QwenStepTxn<'_, 'driver>, residual: &InjectedResidual| {
            if verification && cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let logits = chunk_diagnostic(
                "output-head",
                None,
                0,
                1,
                output.logits_cached(env.binding, residual, txn, Some(env.dense)),
            )?;
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            output.test_reset_replay_capture(&logits)?;
            txn.finish_forward(logits)
        };
        if verification {
            chunk.finish_mtp_verification(previous, &mut execute_head)
        } else {
            chunk.finish(previous, execute_head)
        }
    }
}

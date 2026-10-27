//! Candidate concrete layer-major composer with actual batch FFN GR injection.
//! Selected port retains actual micro-window GR/QKV owners across causal
//! attention, then completes the whole FFN GR bank. Qualification is pending.
#![allow(dead_code)]
use super::super::session::chunk::QwenChunkTxn;

impl TargetStepProduct {
    // Only the already checked joint chunk publisher supplies this owned
    // actual final source. Intermediate rows never have predicted IDs.
    pub(in crate::qwen_forward) fn from_chunk_commit(
        commit: super::super::session::chunk::ChunkCommit,
    ) -> Option<Self> {
        let (binding, token, position, output, streams, origin) = commit.into_parts();
        output.map(|predicted| Self {
            binding,
            token,
            position,
            predicted,
            streams,
            origin,
        })
    }
}
use super::*;
#[derive(Clone, Copy)]
enum ChunkMoePolicy {
    Native,
    ExperimentalResidentMmq,
    ExperimentalRetainedGr,
    ExperimentalNativeIntegerIq3RetainedGr,
    ExperimentalMtpVerification,
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    Layer0Diagnostic,
}
#[path = "executor_mtp_window.rs"]
pub(in crate::qwen_forward) mod mtp_window;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "executor_mmq_evaluation.rs"]
mod mmq_evaluation;
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "executor_window_numeric.rs"]
mod window_numeric;

fn chunk_diagnostic<T>(
    _stage: &'static str,
    _layer: Option<u32>,
    _first: usize,
    _rows: usize,
    result: Result<T>,
) -> Result<T> {
    #[cfg(test)]
    {
        result.inspect_err(|_error| {
            eprintln!("PUBLIC target stage={_stage} layer={_layer:?} first={_first} rows={_rows} error={_error:?}");
        })
    }
    #[cfg(not(test))]
    result
}

impl QwenForward {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(crate) fn test_chunk_on_loaded<'driver>(
        binding: &ModelBinding,
        session: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar: &mut KarPleCache<'_>,
        moe: &mut MoeWeightCache<'driver>,
        dense: &DenseWeightCache<'_>,
    ) {
        check_chunk_on_loaded(binding, session, output, kar, moe, dense);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_mmq_joint<'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &mut QwenSession<'driver>,
        draft: &mut crate::qwen_forward::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let mut txn = Self::prepare_prefill_chunk_with_policy(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining,
            &mut cancelled,
            ChunkMoePolicy::ExperimentalResidentMmq,
        )?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let ready = draft.stage_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(txn.publish_joint(ready)?.into_target_product())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_cached_joint<'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &mut QwenSession<'driver>,
        draft: &mut super::super::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let mut txn = Self::prepare_prefill_chunk_cached(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining,
            &mut cancelled,
        )?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let ready: super::super::mtp_decode::ReadyMtpChunk<'_, '_> =
            draft.stage_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(txn.publish_joint(ready)?.into_target_product())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn prepare_prefill_chunk_cached<'session, 'driver>(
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
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        Self::prepare_prefill_chunk_with_policy(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining,
            cancelled,
            ChunkMoePolicy::Native,
        )
    }
    /// Explicit private outer256 experiment. Only the original native MoE
    /// arithmetic is selected here; existing normal serving stays outer64.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn prefill_chunk_windowed256_joint<'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &mut QwenSession<'driver>,
        draft: &mut super::super::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let mut txn = Self::prepare_prefill_chunk_with_policy_windowed(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining.min(512 * 1024 * 1024),
            &mut cancelled,
            ChunkMoePolicy::Native,
            true,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        )?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        // Every actual outer row has completed all48 target layers. Only now
        // warm the one private draft branch and publish target+draft together.
        let ready = draft.stage_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(txn.publish_joint(ready)?.into_target_product())
    }

    /// Explicit private outer256 with retainedGR transport; Native MoE
    /// arithmetic stays unchanged and normal serving stays outer64.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_windowed256_retained_gr_joint<'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &mut QwenSession<'driver>,
        draft: &mut super::super::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        let mut txn = Self::prepare_prefill_chunk_with_policy_windowed(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining.min(512 * 1024 * 1024),
            &mut cancelled,
            ChunkMoePolicy::ExperimentalRetainedGr,
            true,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        )?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        // Every actual outer row has completed all48 target layers. Only now
        // warm the one private draft branch and publish target+draft together.
        let ready = draft.stage_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(txn.publish_joint(ready)?.into_target_product())
    }

    /// Explicit private composition using the owned IntegerIQ3 cache. Each
    /// outer256 layer uses <=64-row windows and existing retained GR transport;
    /// unsupported GU selects native whole-layer execution before any MMQ launch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_chunk_native_integer_iq3_windowed256_retained_gr_joint<'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &mut QwenSession<'driver>,
        draft: &mut super::super::mtp_decode::MtpDecoder,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'driver>,
        dense_cache: &DenseWeightCache<'_>,
        host_remaining: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<TargetStepProduct>> {
        if !moe_cache.requires_iq3_mmq_admission() {
            return Err(Error::IdentityMismatch);
        }
        #[cfg(test)]
        let allocation_context = moe_cache.mmq_context(binding, session.mtp_context()?)?;
        let mut txn = Self::prepare_prefill_chunk_with_policy_windowed(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining.min(512 * 1024 * 1024),
            &mut cancelled,
            ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr,
            true,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        ).inspect_err(|_error| {
            #[cfg(test)]
            eprintln!("PUBLIC candidate allocation stage=prepare-target-chunk rows={} allocated={} budget={} error={_error:?}", tokens.len(), allocation_context.allocated_bytes(), allocation_context.budget_bytes());
        })?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        // Every actual outer row has completed all48 target layers. Only now
        // warm the one private draft branch and publish target+draft together.
        let ready = draft.stage_owned_prefill_chunk(binding, &mut txn, moe_cache, &mut cancelled).inspect_err(|_error| {
            #[cfg(test)]
            eprintln!("PUBLIC candidate allocation stage=warm-draft-chunk rows={} allocated={} budget={} error={_error:?}", tokens.len(), allocation_context.allocated_bytes(), allocation_context.budget_bytes());
        })?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        Ok(txn.publish_joint(ready)?.into_target_product())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_prefill_chunk_with_policy<'session, 'driver>(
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
    ) -> Result<QwenChunkTxn<'session, 'driver>> {
        Self::prepare_prefill_chunk_with_policy_windowed(
            binding,
            tokens,
            known_next,
            session,
            output,
            kar_cache,
            moe_cache,
            dense_cache,
            host_remaining,
            cancelled,
            policy,
            false,
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_prefill_chunk_with_policy_windowed<'session, 'driver>(
        binding: &ModelBinding,
        tokens: &[TokenId],
        known_next: Option<TokenId>,
        session: &'session mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        mut kar_cache: Option<&mut KarPleCache<'_>>,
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
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let host_remaining = if moe_cache.uses_strata_adaptive_experts() {
            // Independent actual CPU wave and ephemeral staging coexist.
            // Both are inside the unchanged 512MiB request admission.
            host_remaining
                .checked_sub((48 + 16) * 1024 * 1024)
                .ok_or(Error::InputAllocation)?
        } else {
            host_remaining
        };
        let layer_bound = validate_layer_plan(binding)?;
        if layer_bound.get() != 48 {
            return Err(Error::Unsupported(Stage::Executor));
        }
        chunk_diagnostic(
            "dense-cache-validate",
            None,
            0,
            tokens.len(),
            dense_cache.validate(binding),
        )?;
        // Immutable weights and eagerly reserved scratch are charged before
        // chunk admission. The existing 128MiB transient reserve is preserved.
        let context = chunk_diagnostic(
            "target-context",
            None,
            0,
            tokens.len(),
            session.mtp_context(),
        )?;
        // Revalidate the genuine actor Context and retain its cache lifetime,
        // independent of the upcoming mutable session transaction borrow.
        let context = moe_cache.mmq_context(binding, context)?;
        chunk_diagnostic(
            "moe-prepare-step",
            None,
            0,
            tokens.len(),
            moe_cache.prepare_step(binding, context),
        )?;
        if !matches!(
            policy,
            ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
        ) && dense_cache.gdn_four_borrow(binding, context)?
        {
            // Retained full QK/H/Gate/Beta are additional to the unchanged
            // typed+physical128MiB reserve, before any row/input/weight loan.
            moe_cache.reserve_mmq_transient(
                binding,
                context,
                super::super::gdn::FOUR_BORROW_BYTES,
            )?;
        }
        // Only the existing explicit experimental windowed256 policy opts in.
        let recurrence_context = if windowed
            && matches!(
                policy,
                ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
            ) {
            Some(dense_cache.retained_context(binding, context)?)
        } else {
            None
        };
        let verification_context = if matches!(policy, ChunkMoePolicy::ExperimentalMtpVerification)
            && dense_cache.has_gdn_verification_workspace()
        {
            Some(dense_cache.retained_context(binding, context)?)
        } else {
            None
        };
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let micro_gr = matches!(
            policy,
            ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
                | ChunkMoePolicy::ExperimentalMtpVerification
        );
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let micro_gr = false;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let host_remaining = if matches!(
            policy,
            ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
        ) {
            host_remaining
                .min(512 * 1024 * 1024)
                .checked_sub(QwenChunkTxn::native_prefill_host_charge(tokens.len())?)
                .ok_or(Error::InputAllocation)?
        } else {
            host_remaining
        };
        let mut chunk = chunk_diagnostic(
            "chunk-begin",
            None,
            0,
            tokens.len(),
            if matches!(policy, ChunkMoePolicy::ExperimentalMtpVerification) {
                if !windowed || known_next.is_some() {
                    return Err(Error::IdentityMismatch);
                }
                QwenChunkTxn::begin_mtp_verification(session, binding, tokens, host_remaining)
            } else if windowed {
                QwenChunkTxn::begin_windowed256(
                    session,
                    binding,
                    tokens,
                    known_next,
                    host_remaining,
                )
            } else {
                QwenChunkTxn::begin(session, binding, tokens, known_next, host_remaining)
            },
        )?;
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if matches!(boundary, Some(window_numeric::BoundaryPlan::FullMicro2)) {
            chunk.test_use_micro2()?;
        }
        if verification_context.is_some() {
            chunk.enable_device_gdn_verification(binding, dense_cache, host_remaining)?;
        }
        let verification_lease = if verification_context.is_some() {
            chunk.device_gdn_lease()?
        } else {
            None
        };
        let mut previous = Vec::new();
        previous
            .try_reserve_exact(chunk.len())
            .map_err(|_| Error::InputAllocation)?;
        previous.resize_with(chunk.len(), || None);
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
                chunk.input(index, |txn| {
                    match (binding.kar_ple_binding(), kar_cache.as_deref_mut()) {
                        (None, None) => InputStage::consume(binding, token, pos, txn),
                        (Some(_), Some(cache)) => {
                            InputStage::consume_kar(binding, cache, token, pos, txn)
                        }
                        _ => Err(Error::IdentityMismatch),
                    }
                }),
            )?;
        }
        // Genuine outer-layer/inner-row order. At a causal layer each row
        // consumes only the rolling state through its own position.
        for descriptor in binding.ordered_layers() {
            let layer = LayerId::new(u64::from(descriptor.index()), layer_bound)?;
            let mut gdn_device = if descriptor.kind() == BoundLayerKind::Gdn {
                if let (Some(context), Some(lease)) =
                    (verification_context, verification_lease.as_ref())
                {
                    let start = chunk.begin_gdn_chunk(layer)?;
                    Some(
                        super::super::gdn::chunk_device::GdnChunkDevice::new_verification(
                            binding,
                            context,
                            dense_cache,
                            start,
                            lease.clone(),
                        )?,
                    )
                } else if let Some(context) = recurrence_context {
                    // Both actual state owners/status coexist with the eager
                    // prompt bank. No scalar four-input chain is loaned here.
                    // Recheck after every intervening routed cache growth.
                    let live_gdn = super::super::gdn::chunk_device::CHUNK_DEVICE_CHARGE;
                    moe_cache.reserve_mmq_transient(binding, context, live_gdn)?;
                    let start = chunk.begin_gdn_chunk(layer)?;
                    let mut owner = super::super::gdn::chunk_device::GdnChunkDevice::new(
                        binding,
                        context,
                        dense_cache,
                        start,
                    )?;
                    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    if micro_gr
                        && !matches!(
                            policy,
                            ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
                        )
                        && dense_cache.has_gdn_qk_workspace()
                    {
                        owner.enable_row_queue()?;
                    }
                    Some(owner)
                } else {
                    None
                }
            } else {
                None
            };
            // Complete all actual outer rows of this layer, releasing each
            // bounded window before the next. Kernel geometry remains<=64.
            let stride = if windowed { 64 } else { chunk.len() };
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            let stride = if matches!(boundary, Some(window_numeric::BoundaryPlan::FullMicro2)) {
                2
            } else {
                stride
            };
            for first in (0..chunk.len()).step_by(stride) {
                let window = if windowed {
                    Some(chunk.open_micro_window(layer)?)
                } else {
                    None
                };
                let count = chunk.micro_len()?;
                let end = first.checked_add(count).ok_or(Error::Overflow)?;
                if end > chunk.len() || chunk.micro_row_index(0)? != first {
                    return Err(Error::IdentityMismatch);
                }
                let mut attention = Vec::new();
                attention
                    .try_reserve_exact(count)
                    .map_err(|_| Error::InputAllocation)?;
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                let mut gr_micro_bank = None;
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                let mut ple_micro = if matches!(
                    policy,
                    ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
                ) && layer.get() == 1
                {
                    let (prior, inputs) = chunk.prepare_ple_micro_inputs(layer, |index, txn| {
                        if cancelled() {
                            return Err(Error::Unsupported(Stage::Executor));
                        }
                        InputStage::prepare_ple_micro_input(
                            binding,
                            previous[index].as_ref().ok_or(Error::IdentityMismatch)?,
                            txn,
                        )
                    })?;
                    Some(InputStage::apply_ple_micro_cached(
                        binding,
                        context,
                        prior,
                        inputs,
                        dense_cache,
                    )?)
                } else {
                    None
                };
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if micro_gr {
                    let retained_bytes = count.checked_mul(227888).ok_or(Error::Overflow)?;
                    moe_cache.reserve_mmq_transient(binding, context, retained_bytes)?;
                    #[cfg(test)]
                    let closed_end = chunk.test_window_journal().last().map(|(_, _, end)| *end);
                    attention = chunk_diagnostic(
                        "attention-micro-read",
                        Some(layer.get()),
                        first,
                        count,
                        chunk.read_attention_micro(
                            layer,
                            |index, txn| {
                                #[cfg(test)]
                                if let Some(window_numeric::BoundaryPlan::CancelFirstLayerAt193 {
                                    observed,
                                    cancelled: latch,
                                }) = &boundary
                                    && layer.get() == 0
                                    && index == 193
                                {
                                    if txn.position().get() != 193 {
                                        return Err(Error::IdentityMismatch);
                                    }
                                    observed.set(Some((
                                        index,
                                        closed_end.ok_or(Error::IdentityMismatch)?,
                                    )));
                                    latch.set(true);
                                }
                                if cancelled() {
                                    return Err(Error::Unsupported(Stage::Executor));
                                }
                                prepare_layer_attention_micro(
                                    binding,
                                    layer,
                                    previous[index].as_ref(),
                                    txn,
                                    dense_cache,
                                    ple_micro.as_mut(),
                                )
                            },
                            |inputs| {
                                let completed = if matches!(
                                    policy,
                                    ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
                                ) {
                                    GrStage::read_micro_attention_native(
                                        binding,
                                        context,
                                        inputs,
                                        dense_cache,
                                    )?
                                } else {
                                    GrStage::read_micro_attention(
                                        binding,
                                        context,
                                        inputs,
                                        dense_cache,
                                    )?
                                };
                                let (bank, rows) = completed.into_parts();
                                gr_micro_bank = Some(bank);
                                Ok(rows)
                            },
                        ),
                    )?;
                }
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if let Some(batch) = ple_micro.take()
                    && !batch.is_consumed()
                {
                    return Err(Error::IdentityMismatch);
                }
                if !micro_gr {
                    for (local, prior) in previous[first..end].iter().enumerate() {
                        let index = chunk.micro_row_index(local)?;
                        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                        if let Some(window_numeric::BoundaryPlan::CancelFirstLayerAt193 {
                            observed,
                            cancelled: latch,
                        }) = &boundary
                            && layer.get() == 0
                            && index == 193
                        {
                            let (_, position) = chunk.row_ids(index)?;
                            if position.get() != 193 {
                                return Err(Error::IdentityMismatch);
                            }
                            let closed_end =
                                chunk.test_window_journal().last().map(|(_, _, end)| *end);
                            observed.set(Some((index, closed_end.ok_or(Error::IdentityMismatch)?)));
                            // Set only at the genuine global row. The unchanged
                            // cancellation callback/fence below performs refusal.
                            latch.set(true);
                        }
                        if cancelled() {
                            return Err(Error::Unsupported(Stage::Executor));
                        }
                        attention.push(chunk_diagnostic(
                            "attention-read",
                            Some(layer.get()),
                            index,
                            1,
                            chunk.read_attention_column(index, layer, |txn| {
                                let read = read_layer_attention(
                                    binding,
                                    layer,
                                    prior.as_ref(),
                                    txn,
                                    Some(dense_cache),
                                )?;
                                GrStage::detach_attention(binding, read, txn)
                            }),
                        )?);
                    }
                }
                let native_prompt = matches!(
                    policy,
                    ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
                );
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                let native_decode_qsa =
                    dense_cache.has_native_qsa() && descriptor.kind() == BoundLayerKind::Qsa;
                #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                let native_decode_qsa = false;
                let mut projected = if native_prompt || native_decode_qsa {
                    // Literal prompt projections are native GEMM chains;
                    // the scalar Q6 column program is not also executed.
                    (0..count).map(|_| Vec::new()).collect()
                } else {
                    chunk_diagnostic(
                        "q6-columns",
                        Some(layer.get()),
                        first,
                        count,
                        prepare_q6_layer_columns(
                            binding,
                            dense_cache,
                            &chunk,
                            layer,
                            descriptor.kind(),
                            &attention,
                            micro_gr && gdn_device.is_some() && verification_context.is_none(),
                        ),
                    )?
                };
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                let mut native_moe = None;
                let mut ffn_rows = Vec::new();
                ffn_rows
                    .try_reserve_exact(count)
                    .map_err(|_| Error::InputAllocation)?;
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if let Some(bank) = gr_micro_bank {
                    for slot in &mut previous[first..end] {
                        let _ = slot.take();
                    }
                    let prepared_micro = prepare_micro_ffn_rows(
                        binding,
                        layer,
                        descriptor.kind(),
                        &mut chunk,
                        &attention,
                        &mut projected,
                        bank,
                        gdn_device.as_mut(),
                        dense_cache,
                        moe_cache,
                        native_prompt,
                        &mut cancelled,
                    )?;
                    ffn_rows = prepared_micro.0;
                    native_moe = prepared_micro.1;
                }
                if !micro_gr {
                    for (local, previous_slot) in previous[first..end].iter_mut().enumerate() {
                        let index = chunk.micro_row_index(local)?;
                        if cancelled() {
                            return Err(Error::Unsupported(Stage::Executor));
                        }
                        let (token, pos) = chunk.row_ids(index)?;
                        let _ = previous_slot.take();
                        let prepared = chunk_diagnostic(
                            "causal-attention-ffn",
                            Some(layer.get()),
                            index,
                            1,
                            if let Some(owner) = gdn_device.as_mut() {
                                chunk.prepare_attention_ffn_device_gdn(
                                    index,
                                    layer,
                                    &attention[local],
                                    |txn, residual, row| {
                                        let attention = diagnose(
                                            ForwardPhase::Gdn,
                                            layer.get(),
                                            pos,
                                            GdnStage::step_chunk_selected(
                                                binding,
                                                layer,
                                                residual.ready(),
                                                txn,
                                                dense_cache,
                                                owner,
                                                row,
                                                projected[local].first_mut(),
                                            ),
                                        )?;
                                        attention.validate_origin(&binding.identity())?;
                                        attention.identity().validate(token, pos, layer)?;
                                        let ffn = read_chunk_attention_ffn(
                                            binding,
                                            residual,
                                            attention.output(),
                                            attention.identity(),
                                            txn,
                                            dense_cache,
                                            true,
                                        )?;
                                        let route = diagnose(
                                            ForwardPhase::MoeRoute,
                                            layer.get(),
                                            pos,
                                            MoeRouteStage::route_from_ffn(
                                                binding,
                                                layer,
                                                ffn.ready(),
                                                txn,
                                                Some(dense_cache),
                                            ),
                                        )?;
                                        let prepared = MoeExpertStage::prepare_chunk_row(
                                            binding, layer, ffn, route, txn,
                                        )?;
                                        Ok((prepared, attention.into_edge()))
                                    },
                                )
                            } else {
                                chunk.prepare_attention_ffn(
                                index,
                                layer,
                                &attention[local],
                                |txn, residual| {
                                    let ffn = if matches!(
                                        policy,
                                        ChunkMoePolicy::ExperimentalRetainedGr
                                            | ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
                                            | ChunkMoePolicy::ExperimentalMtpVerification
                                    ) {
                                        let ffn_result: Result<super::super::gr::GrRead<'_, '_>> =
                                            (|| {
                                                let ffn = match descriptor.kind() {
                                                    BoundLayerKind::Gdn => {
                                                        let prior = txn.gdn_prior(layer)?;
                                                        let mut attention = diagnose(
                                                            ForwardPhase::Gdn,
                                                            layer.get(),
                                                            pos,
                                                            if let Some(projection) =
                                                                projected[local].first_mut()
                                                            {
                                                                GdnStage::step_projected(
                                                                    binding,
                                                                    layer,
                                                                    residual.ready(),
                                                                    &prior,
                                                                    txn,
                                                                    dense_cache,
                                                                    projection,
                                                                )
                                                            } else {
                                                                GdnStage::step(
                                                                    binding,
                                                                    layer,
                                                                    residual.ready(),
                                                                    &prior,
                                                                    txn,
                                                                    Some(dense_cache),
                                                                )
                                                            },
                                                        )?;
                                                        attention
                                                            .validate_origin(&binding.identity())?;
                                                        attention
                                                            .identity()
                                                            .validate(token, pos, layer)?;
                                                        let pending = attention.take_pending()?;
                                                        txn.stage_gdn(&prior, pending)?;
                                                        read_chunk_attention_ffn(
                                                            binding,
                                                            residual,
                                                            attention.output(),
                                                            attention.identity(),
                                                            txn,
                                                            dense_cache,
                                                            true,
                                                        )?
                                                    }
                                                    BoundLayerKind::Qsa => {
                                                        let attention = {
                                                            #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
                                                            let native = dense_cache.has_native_qsa().then_some(dense_cache).map(|cache|
                                                                diagnose(ForwardPhase::QsaAttention,layer.get(),pos,
                                                                    QsaAttentionStage::decode_native(binding,layer,residual.ready(),txn,cache))).transpose()?;
                                                            #[cfg(not(all(any(target_os="linux",target_os="windows"),target_arch="x86_64")))]
                                                            let native = None;
                                                            if let Some(completed)=native { completed } else {
                                                                let prior = txn.qsa_prior(layer)?;
                                                            let mut prepared = diagnose(
                                                                ForwardPhase::QsaIndex,
                                                                layer.get(),
                                                                pos,
                                                                QsaIndexStage::prepare_projected(
                                                                    binding,
                                                                    layer,
                                                                    residual.ready(),
                                                                    pos,
                                                                    &prior,
                                                                    txn,
                                                                    dense_cache,
                                                                    &mut projected[local],
                                                                ),
                                                            )?;
                                                            prepared.validate_origin(
                                                                &binding.identity(),
                                                                layer,
                                                            )?;
                                                            prepared
                                                                .identity()
                                                                .validate(token, pos, layer)?;
                                                            let pending = prepared.take_pending()?;
                                                            txn.stage_qsa(&prior, pending)?;
                                                            let attention = diagnose(
                                                                ForwardPhase::QsaAttention,
                                                                layer.get(),
                                                                pos,
                                                                QsaAttentionStage::decode_with_scratch(
                                                                    binding,
                                                                    layer,
                                                                    prepared,
                                                                    txn,
                                                                    Some(dense_cache),
                                                                    dense_cache.qsa_attention_workspace(),
                                                                ),
                                                            )?;
                                                                attention
                                                            }
                                                        };
                                                        attention.validate_origin(
                                                            &binding.identity(),
                                                            layer,
                                                        )?;
                                                        attention
                                                            .identity()
                                                            .validate(token, pos, layer)?;
                                                        read_chunk_attention_ffn(
                                                            binding,
                                                            residual,
                                                            attention.output(),
                                                            attention.identity(),
                                                            txn,
                                                            dense_cache,
                                                            true,
                                                        )?
                                                    }
                                                };
                                                Ok(ffn)
                                            })();
                                        ffn_result?
                                    } else {
                                        let injected_result = (|| {
                                            let injected = match descriptor.kind() {
                                                BoundLayerKind::Gdn => {
                                                    let prior = txn.gdn_prior(layer)?;
                                                    let mut attention = diagnose(
                                                        ForwardPhase::Gdn,
                                                        layer.get(),
                                                        pos,
                                                        if let Some(projection) =
                                                            projected[local].first_mut()
                                                        {
                                                            GdnStage::step_projected(
                                                                binding,
                                                                layer,
                                                                residual.ready(),
                                                                &prior,
                                                                txn,
                                                                dense_cache,
                                                                projection,
                                                            )
                                                        } else {
                                                            GdnStage::step(
                                                                binding,
                                                                layer,
                                                                residual.ready(),
                                                                &prior,
                                                                txn,
                                                                Some(dense_cache),
                                                            )
                                                        },
                                                    )?;
                                                    attention
                                                        .validate_origin(&binding.identity())?;
                                                    attention
                                                        .identity()
                                                        .validate(token, pos, layer)?;
                                                    let pending = attention.take_pending()?;
                                                    txn.stage_gdn(&prior, pending)?;
                                                    diagnose(
                                                        ForwardPhase::GrAttentionInject,
                                                        layer.get(),
                                                        pos,
                                                        GrStage::inject_detached(
                                                            binding,
                                                            residual,
                                                            attention.output(),
                                                            attention.identity(),
                                                            txn,
                                                        ),
                                                    )?
                                                }
                                                BoundLayerKind::Qsa => {
                                                    let attention = {
                                                        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
                                                        let native = dense_cache.has_native_qsa().then_some(dense_cache).map(|cache|
                                                            diagnose(ForwardPhase::QsaAttention,layer.get(),pos,
                                                                QsaAttentionStage::decode_native(binding,layer,residual.ready(),txn,cache))).transpose()?;
                                                        #[cfg(not(all(any(target_os="linux",target_os="windows"),target_arch="x86_64")))]
                                                        let native = None;
                                                        if let Some(completed)=native { completed } else {
                                                            let prior = txn.qsa_prior(layer)?;
                                                        let mut prepared = diagnose(
                                                            ForwardPhase::QsaIndex,
                                                            layer.get(),
                                                            pos,
                                                            QsaIndexStage::prepare_projected(
                                                                binding,
                                                                layer,
                                                                residual.ready(),
                                                                pos,
                                                                &prior,
                                                                txn,
                                                                dense_cache,
                                                                &mut projected[local],
                                                            ),
                                                        )?;
                                                        prepared.validate_origin(
                                                            &binding.identity(),
                                                            layer,
                                                        )?;
                                                        prepared
                                                            .identity()
                                                            .validate(token, pos, layer)?;
                                                        let pending = prepared.take_pending()?;
                                                        txn.stage_qsa(&prior, pending)?;
                                                        let attention = diagnose(
                                                            ForwardPhase::QsaAttention,
                                                            layer.get(),
                                                            pos,
                                                            QsaAttentionStage::decode_with_scratch(
                                                                binding,
                                                                layer,
                                                                prepared,
                                                                txn,
                                                                Some(dense_cache),
                                                                dense_cache.qsa_attention_workspace(),
                                                            ),
                                                        )?;
                                                            attention
                                                        }
                                                    };
                                                    attention.validate_origin(
                                                        &binding.identity(),
                                                        layer,
                                                    )?;
                                                    attention
                                                        .identity()
                                                        .validate(token, pos, layer)?;
                                                    diagnose(
                                                        ForwardPhase::GrAttentionInject,
                                                        layer.get(),
                                                        pos,
                                                        GrStage::inject_detached(
                                                            binding,
                                                            residual,
                                                            attention.output(),
                                                            attention.identity(),
                                                            txn,
                                                        ),
                                                    )?
                                                }
                                            };
                                            Ok(injected)
                                        })(
                                        );
                                        let injected = residual.finish(injected_result)?;
                                        diagnose(
                                            ForwardPhase::GrFfn,
                                            layer.get(),
                                            pos,
                                            GrStage::read_ffn(
                                                binding,
                                                layer,
                                                &injected,
                                                txn,
                                                Some(dense_cache),
                                            ),
                                        )?
                                    };
                                    (|| {
                                        let route = diagnose(
                                            ForwardPhase::MoeRoute,
                                            layer.get(),
                                            pos,
                                            MoeRouteStage::route_from_ffn(
                                                binding,
                                                layer,
                                                ffn.ready(),
                                                txn,
                                                Some(dense_cache),
                                            ),
                                        )?;
                                        MoeExpertStage::prepare_chunk_row(
                                            binding, layer, ffn, route, txn,
                                        )
                                    })()
                                },
                            )
                            },
                        )?;
                        ffn_rows.push(prepared);
                    }
                }
                drop(projected);
                drop(attention);
                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if matches!(policy, ChunkMoePolicy::Layer0Diagnostic) {
                    if layer.get() != 0 {
                        return Err(Error::IdentityMismatch);
                    }
                    MoeExpertStage::test_layer0_same_rows(
                        binding, layer, &ffn_rows, &mut chunk, moe_cache,
                    )?;
                    // Actual unpublished chunk drops here, before FFN injection/MTP/head.
                    return Err(Error::Unsupported(Stage::Executor));
                }
                let experts = chunk_diagnostic("moe-experts", Some(layer.get()), first, count, {
                    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    let native_result = if native_prompt {
                        Some(MoeExpertStage::execute_chunk_mmq_native_prompt(
                            binding,
                            layer,
                            &ffn_rows,
                            &mut chunk,
                            moe_cache,
                            &mut cancelled,
                            native_moe.as_mut().ok_or(Error::IdentityMismatch)?,
                            dense_cache,
                        ))
                    } else {
                        None
                    };
                    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                    let native_result: Option<
                        Result<Vec<super::super::moe_expert::ExpertReady>>,
                    > = None;
                    if let Some(result) = native_result {
                        result
                    } else {
                        match policy {
                            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                            ChunkMoePolicy::Layer0Diagnostic => {
                                return Err(Error::IdentityMismatch);
                            }
                            ChunkMoePolicy::Native | ChunkMoePolicy::ExperimentalRetainedGr => {
                                MoeExpertStage::execute_chunk(
                                    binding,
                                    layer,
                                    &ffn_rows,
                                    &mut chunk,
                                    moe_cache,
                                    &mut cancelled,
                                )
                            }
                            ChunkMoePolicy::ExperimentalResidentMmq
                            | ChunkMoePolicy::ExperimentalNativeIntegerIq3RetainedGr
                            | ChunkMoePolicy::ExperimentalMtpVerification => {
                                MoeExpertStage::execute_chunk_mmq(
                                    binding,
                                    layer,
                                    &ffn_rows,
                                    &mut chunk,
                                    moe_cache,
                                    &mut cancelled,
                                )
                            }
                        }
                    }
                });
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                let cleanup = native_moe
                    .take()
                    .map_or(Ok(()), |products| products.release());
                #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                let cleanup = Ok(());
                if cleanup.is_err() {
                    moe_cache.note_transport_failure();
                }
                let experts = experts.and_then(|values| cleanup.map(|()| values))?;
                if experts.len() != ffn_rows.len() {
                    return Err(Error::IdentityMismatch);
                }
                let mut batch_rows = Vec::new();
                let mut proofs = Vec::new();
                batch_rows
                    .try_reserve_exact(ffn_rows.len())
                    .map_err(|_| Error::InputAllocation)?;
                proofs
                    .try_reserve_exact(ffn_rows.len())
                    .map_err(|_| Error::InputAllocation)?;
                for (local, (row, expert)) in ffn_rows.into_iter().zip(experts).enumerate() {
                    let index = chunk.micro_row_index(local)?;
                    if cancelled() {
                        return Err(Error::Unsupported(Stage::Executor));
                    }
                    let (prepared, proof) =
                        chunk.prepare_ffn_injection(index, layer, row, binding, expert)?;
                    batch_rows.push(prepared);
                    proofs.push(proof);
                }
                // Actual single CUDA launch over tightly packed token columns,
                // then only genuine finite FFN producers complete the rows.
                let completed = chunk_diagnostic(
                    "gr-ffn-batch-inject",
                    Some(layer.get()),
                    first,
                    count,
                    chunk.batch_outputs(|context| {
                        GrStage::inject_batch(binding, context, batch_rows, dense_cache)
                    }),
                )?;
                if completed.len() != proofs.len() {
                    return Err(Error::IdentityMismatch);
                }
                for ((slot, proof), residual) in
                    previous[first..end].iter_mut().zip(proofs).zip(completed)
                {
                    if cancelled() {
                        return Err(Error::Unsupported(Stage::Executor));
                    }
                    *slot = Some(chunk.complete_layer_batch(proof, residual)?);
                }
                // All temporaries/projection borrows were consumed or dropped.
                // Consuming this actual capability is the sole window transition.
                if let Some(window) = window {
                    chunk.close_micro_window(window)?;
                }
            }
            // The last real micro capability has closed and all actual FFN
            // rows completed. Only now materialize/adopt the canonical boundary.
            if let Some(owner) = gdn_device.take() {
                chunk.finish_gdn_chunk(owner, binding, dense_cache)?;
            }
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if matches!(boundary, Some(window_numeric::BoundaryPlan::FirstLayer))
                && layer.get() == 0
            {
                chunk.test_observe_first_layer(&previous)?;
                return Ok(chunk); // Deliberately unfinished: cannot warm or publish.
            }
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if verification_lease.is_some() {
            chunk.materialize_device_gdn_observer(binding, dense_cache, &mut cancelled)?;
        }
        let mut execute_head = |txn: &mut QwenStepTxn<'_, 'driver>, residual: &InjectedResidual| {
            if matches!(policy, ChunkMoePolicy::ExperimentalMtpVerification) && cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let logits = chunk_diagnostic(
                "output-head",
                None,
                0,
                1,
                output.logits_cached(binding, residual, txn, Some(dense_cache)),
            )?;
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            output.test_reset_replay_capture(&logits)?;
            txn.finish_forward(logits)
        };
        if matches!(policy, ChunkMoePolicy::ExperimentalMtpVerification) {
            chunk.finish_mtp_verification(&previous, &mut execute_head)?;
        } else {
            chunk.finish(&previous, execute_head)?;
        }
        Ok(chunk)
    }
}

/// Causal attention advances once in the real chunk journal. Its completed
/// blocks are coupled to the retained GR bank, which then performs one whole
/// FFN read before actual per-row routing. No detached row is reconstructed.
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn prepare_micro_ffn_rows<'source, 'ctx, 'driver>(
    binding: &ModelBinding,
    layer: LayerId,
    kind: BoundLayerKind,
    chunk: &mut QwenChunkTxn<'_, 'driver>,
    attention: &'source [super::super::session::chunk::ChunkAttentionRow],
    projected: &mut [Vec<super::super::q6_attention_columns::ProjectionRow<'source, 'ctx>>],
    bank: super::super::gr::GrMicroAttentionBank<'ctx>,
    mut device_gdn: Option<&mut super::super::gdn::chunk_device::GdnChunkDevice<'ctx>>,
    cache: &DenseWeightCache<'ctx>,
    moe_cache: &mut MoeWeightCache<'driver>,
    native_prompt: bool,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(
    Vec<super::super::session::chunk::ChunkFfnRow>,
    Option<super::super::moe_prefill_batch::MoeMicroProducts<'driver>>,
)> {
    let count = chunk.micro_len()?;
    if attention.len() != count || projected.len() != count || !(1..=64).contains(&count) {
        return Err(Error::IdentityMismatch);
    }
    let mut blocks = Vec::new();
    let mut proofs = Vec::new();
    blocks
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    proofs
        .try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    if native_prompt && kind == BoundLayerKind::Gdn {
        let owner = device_gdn.as_deref_mut().ok_or(Error::IdentityMismatch)?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let completed = chunk.prepare_attention_micro_gdn(
            layer,
            attention,
            |micro, current| {
                let mut resources = cache
                    .gdn_batch_resources(binding, current)?
                    .ok_or(Error::IdentityMismatch)?;
                let mut workspace = cache
                    .native_batch_workspace(binding, current)?
                    .ok_or(Error::IdentityMismatch)?;
                let gemm = workspace
                    .gdn_gemm()
                    .map_err(super::super::gdn::driver_error)?;
                // Keep both real owners and the exclusive shared stream loan
                // alive until the whole producer's complete finite drain.
                GdnStage::step_chunk_batch(
                    binding,
                    layer,
                    micro,
                    current,
                    cache,
                    owner,
                    &mut resources,
                    &gemm,
                )
            },
            |local, txn, read, result| {
                if cancelled() {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                result.validate_origin(&binding.identity())?;
                result
                    .identity()
                    .validate(txn.token(), txn.position(), layer)?;
                let block = GrStage::prepare_micro_attention_block(
                    binding,
                    &bank,
                    local,
                    read,
                    result.output(),
                    result.identity(),
                    txn,
                )?;
                Ok((block, result.into_edge()))
            },
        )?;
        for (block, proof) in completed {
            blocks.push(block);
            proofs.push(proof);
        }
    } else if native_prompt && kind == BoundLayerKind::Qsa {
        if device_gdn.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let inputs = attention.iter().map(|row| row.ready()).collect::<Vec<_>>();
        let current = cache.retained_context(binding, chunk.context()?)?;
        let mut native = {
            let mut owner = cache
                .qsa_native_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            let mut workspace = cache
                .native_batch_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            super::super::qsa_prefill_batch::project(
                binding,
                cache,
                chunk,
                layer,
                &inputs,
                &mut owner,
                &mut workspace,
            )?
        };
        let mut attended = Vec::new();
        attended
            .try_reserve_exact(count)
            .map_err(|_| Error::InputAllocation)?;
        {
            let mut resources = cache.native_qsa(binding, current)?;
            let slot =
                super::super::qsa_native_resources::NativeQsaResources::layer_slot(layer.get())?;
            let super::super::qsa_native_resources::NativeQsaResources {
                index,
                stage,
                attention: prompt_attention,
                kv,
                ..
            } = &mut *resources;
            let kv = kv.get_mut(slot).ok_or(Error::IdentityMismatch)?;
            let prior = chunk.prompt_native_qsa_prior(layer, kv)?;
            let mut workspace = cache
                .native_batch_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            let index = super::super::qsa_prompt_index::prepare(
                binding,
                cache,
                chunk,
                layer,
                &prior,
                &mut native,
                index.as_mut().ok_or(Error::IdentityMismatch)?,
                &mut workspace,
            )?;
            let completed = super::super::qsa_attention::NativePromptAttentionBatch::complete(
                binding,
                cache,
                chunk,
                layer,
                index,
                &prior,
                kv,
                stage.as_mut().ok_or(Error::IdentityMismatch)?,
                prompt_attention.as_mut().ok_or(Error::IdentityMismatch)?,
                &mut workspace,
            )?;
            drop(workspace);
            let causal = (|| -> Result<()> {
                for (local, source) in attention.iter().enumerate() {
                    if cancelled() {
                        return Err(Error::Unsupported(Stage::Executor));
                    }
                    let index = chunk.micro_row_index(local)?;
                    let (row, proof) = chunk.prepare_attention_layer_batch(
                        index,
                        layer,
                        source,
                        |txn, read| {
                            completed.publish_row(binding, cache, txn, layer, read.ready(), kv)
                        },
                    )?;
                    attended.push(row);
                    proofs.push(proof);
                }
                Ok(())
            })();
            let cleanup = completed.close();
            causal?;
            cleanup?;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let output = {
            let mut owner = cache
                .qsa_native_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            let mut workspace = cache
                .native_batch_workspace(binding, current)?
                .ok_or(Error::IdentityMismatch)?;
            super::super::qsa_prefill_batch::project_out(
                binding,
                cache,
                chunk,
                layer,
                &attended,
                &proofs,
                &mut owner,
                &mut workspace,
            )?
        };
        if output.len() != count {
            return Err(Error::IdentityMismatch);
        }
        for (local, (result, source)) in output.into_iter().zip(attention).enumerate() {
            blocks.push(chunk.prepare_attention_output_after_causal(
                &proofs[local],
                source,
                |txn, read| {
                    if cancelled() {
                        return Err(Error::Unsupported(Stage::Executor));
                    }
                    attended[local].validate_for_txn(binding, txn, layer)?;
                    result.validate_origin(&binding.identity(), layer)?;
                    result
                        .identity()
                        .validate(txn.token(), txn.position(), layer)?;
                    GrStage::prepare_micro_attention_block(
                        binding,
                        &bank,
                        local,
                        read,
                        result.output(),
                        result.identity(),
                        txn,
                    )
                },
            )?);
        }
    } else {
        for (local, source) in attention.iter().enumerate() {
            let index = chunk.micro_row_index(local)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let (token, position) = chunk.row_ids(index)?;
            let completed = if let Some(owner) = device_gdn.as_deref_mut() {
                if kind != BoundLayerKind::Gdn {
                    return Err(Error::IdentityMismatch);
                }
                chunk.prepare_attention_device_gdn(index, layer, source, |txn, read, row| {
                    let result = diagnose(
                        ForwardPhase::Gdn,
                        layer.get(),
                        position,
                        GdnStage::step_chunk_selected(
                            binding,
                            layer,
                            read.ready(),
                            txn,
                            cache,
                            owner,
                            row,
                            projected[local].first_mut(),
                        ),
                    )?;
                    result.validate_origin(&binding.identity())?;
                    result.identity().validate(token, position, layer)?;
                    let block = GrStage::prepare_micro_attention_block(
                        binding,
                        &bank,
                        local,
                        read,
                        result.output(),
                        result.identity(),
                        txn,
                    )?;
                    Ok((block, result.into_edge()))
                })
            } else {
                chunk.prepare_attention_layer_batch(index, layer, source, |txn, read| match kind {
                    BoundLayerKind::Gdn => {
                        let prior = txn.gdn_prior(layer)?;
                        let mut result = diagnose(
                            ForwardPhase::Gdn,
                            layer.get(),
                            position,
                            if let Some(projection) = projected[local].first_mut() {
                                GdnStage::step_projected(
                                    binding,
                                    layer,
                                    read.ready(),
                                    &prior,
                                    txn,
                                    cache,
                                    projection,
                                )
                            } else {
                                GdnStage::step(
                                    binding,
                                    layer,
                                    read.ready(),
                                    &prior,
                                    txn,
                                    Some(cache),
                                )
                            },
                        )?;
                        result.validate_origin(&binding.identity())?;
                        result.identity().validate(token, position, layer)?;
                        let pending = result.take_pending()?;
                        txn.stage_gdn(&prior, pending)?;
                        GrStage::prepare_micro_attention_block(
                            binding,
                            &bank,
                            local,
                            read,
                            result.output(),
                            result.identity(),
                            txn,
                        )
                    }
                    BoundLayerKind::Qsa => {
                        let result = {
                            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                            let native = cache
                                .has_native_qsa()
                                .then_some(cache)
                                .map(|cache| {
                                    diagnose(
                                        ForwardPhase::QsaAttention,
                                        layer.get(),
                                        position,
                                        QsaAttentionStage::decode_native(
                                            binding,
                                            layer,
                                            read.ready(),
                                            txn,
                                            cache,
                                        ),
                                    )
                                })
                                .transpose()?;
                            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                            let native = None;
                            if let Some(completed) = native {
                                completed
                            } else {
                                let prior = txn.qsa_prior(layer)?;
                                let mut prepared = diagnose(
                                    ForwardPhase::QsaIndex,
                                    layer.get(),
                                    position,
                                    QsaIndexStage::prepare_projected(
                                        binding,
                                        layer,
                                        read.ready(),
                                        position,
                                        &prior,
                                        txn,
                                        cache,
                                        &mut projected[local],
                                    ),
                                )?;
                                prepared.validate_origin(&binding.identity(), layer)?;
                                prepared.identity().validate(token, position, layer)?;
                                let pending = prepared.take_pending()?;
                                txn.stage_qsa(&prior, pending)?;
                                let result = diagnose(
                                    ForwardPhase::QsaAttention,
                                    layer.get(),
                                    position,
                                    QsaAttentionStage::decode_with_scratch(
                                        binding,
                                        layer,
                                        prepared,
                                        txn,
                                        Some(cache),
                                        cache.qsa_attention_workspace(),
                                    ),
                                )?;
                                result
                            }
                        };
                        result.validate_origin(&binding.identity(), layer)?;
                        result.identity().validate(token, position, layer)?;
                        GrStage::prepare_micro_attention_block(
                            binding,
                            &bank,
                            local,
                            read,
                            result.output(),
                            result.identity(),
                            txn,
                        )
                    }
                })
            }?;
            blocks.push(completed.0);
            proofs.push(completed.1);
        }
    }
    if cancelled() {
        return Err(Error::Unsupported(Stage::Executor));
    }
    let reads = chunk
        .batch_outputs(|_| GrStage::inject_micro_attention_ffn(binding, bank, blocks, cache))?;
    if reads.len() != proofs.len() {
        return Err(Error::IdentityMismatch);
    }
    let products = if native_prompt {
        for (proof, read) in proofs.iter().zip(&reads) {
            chunk.validate_prepared_ffn_read(proof, read)?;
        }
        let inputs = reads.iter().map(|read| read.ready()).collect::<Vec<_>>();
        Some(chunk.batch_outputs(|current| {
            let router = cache.router(binding, layer.get())?;
            let transient = super::super::moe_prefill_batch::MoePrefillStage::transient_bytes(
                count,
                super::super::moe_prefill_batch::MoeBf16Profile::HighOnly,
            )?;
            moe_cache.reserve_mmq_transient(binding, current, transient)?;
            moe_cache.with_native_shared_weights(
                binding,
                current,
                layer,
                transient,
                |context, weights, resources| {
                    cache.retained_context(binding, context)?;
                    let mut workspace = cache
                        .native_batch_workspace(binding, context)?
                        .ok_or(Error::IdentityMismatch)?;
                    let gemm = workspace
                        .gdn_gemm()
                        .map_err(super::super::qsa_index::driver_error)?;
                    super::super::moe_prefill_batch::MoePrefillStage::route_shared_micro(
                        binding, layer, &inputs, context, router, weights, None, resources, &gemm,
                    )
                },
            )
        })?)
    } else {
        None
    };
    let mut rows = Vec::new();
    rows.try_reserve_exact(count)
        .map_err(|_| Error::InputAllocation)?;
    for (local, (proof, read)) in proofs.into_iter().zip(reads).enumerate() {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        rows.push(chunk.prepare_ffn_after_attention(proof, read, |txn, read| {
            let route = if let Some(products) = products.as_ref() {
                GrStage::validate_detached_ffn(binding, layer, &read, txn)?;
                super::super::moe_route::route_batch_row(
                    binding,
                    read.ready().identity(),
                    products.rows().get(local).ok_or(Error::IdentityMismatch)?,
                )?
            } else {
                diagnose(
                    ForwardPhase::MoeRoute,
                    layer.get(),
                    txn.position(),
                    MoeRouteStage::route_from_ffn(binding, layer, read.ready(), txn, Some(cache)),
                )?
            };
            MoeExpertStage::prepare_chunk_row_detached(binding, layer, read, route, txn)
        })?);
    }
    Ok((rows, products))
}

fn prepare_q6_layer_columns<'source, 'ctx>(
    binding: &ModelBinding,
    cache: &DenseWeightCache<'ctx>,
    chunk: &QwenChunkTxn<'_, '_>,
    layer: LayerId,
    kind: BoundLayerKind,
    attention: &'source [super::super::session::chunk::ChunkAttentionRow],
    retain_gdn_qkv: bool,
) -> Result<Vec<Vec<super::super::q6_attention_columns::ProjectionRow<'source, 'ctx>>>> {
    use super::super::q6_attention_columns::{self, Role};
    use crate::model_binding::qwen4exp_input::{
        GdnMatrixKind, GdnMatrixRole, QsaMatrixKind, QsaMatrixRole,
    };
    let mut columns = Vec::new();
    columns
        .try_reserve_exact(attention.len())
        .map_err(|_| Error::InputAllocation)?;
    columns.resize_with(attention.len(), Vec::new);
    let mut inputs = Vec::new();
    inputs
        .try_reserve_exact(attention.len())
        .map_err(|_| Error::InputAllocation)?;
    for (index, row) in attention.iter().enumerate() {
        chunk.validate_attention_column(chunk.micro_row_index(index)?, layer, row)?;
        inputs.push(row.ready());
    }
    let mut roles = Vec::new();
    roles
        .try_reserve_exact(3)
        .map_err(|_| Error::InputAllocation)?;
    match kind {
        BoundLayerKind::Gdn => {
            let entry = cache.gdn(binding, layer.get())?;
            if cache.gdn_matrix(entry, GdnMatrixRole::Qkv)?.1 == GdnMatrixKind::Q6K {
                roles.push(Role::GdnQkv);
            }
        }
        BoundLayerKind::Qsa => {
            let entry = cache.qsa(binding, layer.get())?;
            for (matrix, role) in [
                (QsaMatrixRole::Q, Role::QsaQ),
                (QsaMatrixRole::K, Role::QsaK),
                (QsaMatrixRole::V, Role::QsaV),
            ] {
                if cache.qsa_matrix(entry, matrix)?.1 == QsaMatrixKind::Q6K {
                    roles.push(role);
                }
            }
        }
    }
    for role in roles {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let rows = if retain_gdn_qkv && matches!(role, Role::GdnQkv) {
            q6_attention_columns::project_retained(binding, cache, chunk, layer, &inputs)?
        } else {
            q6_attention_columns::project(binding, cache, chunk, layer, &inputs, role)?
        };
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let rows = {
            let _ = retain_gdn_qkv;
            q6_attention_columns::project(binding, cache, chunk, layer, &inputs, role)?
        };
        if rows.len() != attention.len() {
            return Err(Error::IdentityMismatch);
        }
        for (slot, row) in columns.iter_mut().zip(rows) {
            slot.try_reserve_exact(1)
                .map_err(|_| Error::InputAllocation)?;
            slot.push(row);
        }
    }
    Ok(columns)
}

/// Root-only observer entry on the already loaded pinned operator. No model
/// opening or second serving process; exact words/counts only, never tensors.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::qwen_forward) fn check_chunk_on_loaded<'driver>(
    binding: &ModelBinding,
    session: &mut QwenSession<'driver>,
    output: &OutputStage<'_, '_>,
    kar: &mut KarPleCache<'_>,
    moe: &mut MoeWeightCache<'driver>,
    dense: &DenseWeightCache<'_>,
) {
    use super::super::mtp_decode::MtpDecoder;
    let vocab = Dimension::new(248320).expect("vocabulary refused");
    let bounds = crate::qwen_forward::contract::position_dimension();
    let ids: Vec<_> = [0, 1, 0, 1]
        .into_iter()
        .map(|n| TokenId::new(n, vocab).expect("fixed token refused"))
        .collect();
    let next = TokenId::new(0, vocab).expect("known next refused");
    let follow = TokenId::new(1, vocab).expect("known successor refused");
    let fresh = session
        .test_reset_replay_snapshot(binding)
        .expect("fresh snapshot refused");
    assert!(fresh.has_prefix(0, [-1, -1]), "fresh target required");
    let mut scalar_draft = MtpDecoder::new(binding).expect("baseline draft refused");
    output
        .test_reset_replay_record(true)
        .expect("head observer refused");
    for index in 0..3 {
        let source = QwenForward::prefill_for_mtp_cached(
            binding,
            ids[index],
            Position::new(index as u64, bounds).unwrap(),
            session,
            output,
            Some(&mut *kar),
            moe,
            dense,
        )
        .expect("scalar known-next target refused");
        scalar_draft
            .warm_prefill(binding, session, &source, ids[index + 1], moe)
            .expect("scalar known-next warm refused");
    }
    let source = QwenForward::step_for_mtp_cached(
        binding,
        ids[3],
        Position::new(3, bounds).unwrap(),
        session,
        output,
        Some(&mut *kar),
        Some(&mut *moe),
        Some(dense),
    )
    .expect("scalar final target refused");
    let baseline_logits = output
        .test_reset_replay_take_logits()
        .expect("scalar head missing");
    let baseline_greedy = source.predicted(session).expect("scalar source invalid");
    let baseline_streams: Vec<_> = source
        .streams(binding, ids[3], Position::new(3, bounds).unwrap(), session)
        .expect("scalar residual invalid")
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let baseline_state = session
        .test_reset_replay_snapshot(binding)
        .expect("scalar state invalid");
    let baseline_draft = scalar_draft.test_chunk_snapshot();
    scalar_draft
        .warm_retained(binding, session, &source, next, moe)
        .expect("scalar retained edge refused");
    let continuation = QwenForward::prefill_for_mtp_cached(
        binding,
        next,
        Position::new(4, bounds).unwrap(),
        session,
        output,
        Some(&mut *kar),
        moe,
        dense,
    )
    .expect("scalar continuation refused");
    scalar_draft
        .warm_prefill(binding, session, &continuation, follow, moe)
        .expect("scalar continuation warm refused");
    let continued_state = session
        .test_reset_replay_snapshot(binding)
        .expect("scalar continuation state invalid");
    let continued_draft = scalar_draft.test_chunk_snapshot();
    QwenForward::reset(session).expect("real owner reset refused");
    let mut candidate_draft = MtpDecoder::new(binding).expect("candidate draft refused");
    let fresh_draft = candidate_draft.test_chunk_snapshot();
    let mut callbacks = 0;
    let aborted = QwenForward::prefill_chunk_cached_joint(
        binding,
        &ids,
        None,
        session,
        &mut candidate_draft,
        output,
        Some(&mut *kar),
        moe,
        dense,
        512 * 1024 * 1024,
        || {
            callbacks += 1;
            callbacks == 16
        },
    );
    assert!(
        matches!(aborted, Err(Error::Unsupported(Stage::Executor))),
        "late-row cancellation not refused"
    );
    let after_abort = session
        .test_reset_replay_snapshot(binding)
        .expect("abort snapshot refused");
    assert!(
        fresh.numeric_eq(&after_abort),
        "cancel changed committed target"
    );
    assert!(
        candidate_draft.test_chunk_eq(&fresh_draft),
        "cancel changed committed draft"
    );
    // Real phase-local cancellation: the second MTP callback occurs after
    // the first actual private draft warm. Group routing changes the number
    // of earlier target callbacks, so no global callback ordinal is guessed.
    let mut mtp_callbacks = 0;
    let mtp_aborted: Result<()> = (|| {
        let mut pending = QwenForward::prepare_prefill_chunk_cached(
            binding,
            &ids,
            None,
            session,
            output,
            Some(&mut *kar),
            moe,
            dense,
            512 * 1024 * 1024,
            || false,
        )?;
        let _ready =
            candidate_draft.stage_prefill_chunk(binding, &mut pending, moe, &mut || {
                mtp_callbacks += 1;
                mtp_callbacks == 2
            })?;
        Err(Error::IdentityMismatch)
    })();
    assert!(
        matches!(mtp_aborted, Err(Error::Unsupported(Stage::Executor))),
        "actual MTP-row cancellation not refused"
    );
    let discarded = output
        .test_reset_replay_take_logits()
        .expect("computed canceled head observation missing");
    assert_eq!(discarded.len(), 248320, "canceled full head extent changed");
    drop(discarded);
    assert!(
        fresh.numeric_eq(
            &session
                .test_reset_replay_snapshot(binding)
                .expect("MTP abort target invalid")
        ),
        "MTP cancel changed committed target"
    );
    assert!(
        candidate_draft.test_chunk_eq(&fresh_draft),
        "MTP cancel changed committed draft"
    );
    let actual = QwenForward::prefill_chunk_cached_joint(
        binding,
        &ids,
        None,
        session,
        &mut candidate_draft,
        output,
        Some(&mut *kar),
        moe,
        dense,
        512 * 1024 * 1024,
        || false,
    )
    .expect("candidate chunk refused")
    .expect("genuine final product missing");
    let actual_logits = output
        .test_reset_replay_take_logits()
        .expect("chunk head missing");
    assert!(
        baseline_logits.as_ref() == actual_logits.as_ref(),
        "full248320 logit mismatch"
    );
    assert_eq!(
        baseline_greedy,
        actual
            .predicted(session)
            .expect("chunk current origin invalid"),
        "greedy mismatch"
    );
    let actual_streams = actual
        .streams(binding, ids[3], Position::new(3, bounds).unwrap(), session)
        .expect("chunk residual invalid");
    assert!(
        baseline_streams
            .iter()
            .zip(actual_streams.iter())
            .all(|(a, b)| *a == b.to_bits()),
        "full10240 residual mismatch"
    );
    assert!(
        baseline_state.numeric_eq(
            &session
                .test_reset_replay_snapshot(binding)
                .expect("chunk state invalid")
        ),
        "PLE/36GDN/12QSA state mismatch"
    );
    assert!(
        candidate_draft.test_chunk_eq(&baseline_draft),
        "actual draft KV/residual mismatch"
    );
    candidate_draft
        .validate_resume(binding, session, &actual, &[0, 1, 0, 1])
        .expect("chunk resume fence refused");
    candidate_draft
        .warm_retained(binding, session, &actual, next, moe)
        .expect("chunk retained edge refused");
    let continuation = QwenForward::prefill_for_mtp_cached(
        binding,
        next,
        Position::new(4, bounds).unwrap(),
        session,
        output,
        Some(&mut *kar),
        moe,
        dense,
    )
    .expect("chunk continuation refused");
    candidate_draft
        .warm_prefill(binding, session, &continuation, follow, moe)
        .expect("chunk continuation warm refused");
    assert!(
        continued_state.numeric_eq(
            &session
                .test_reset_replay_snapshot(binding)
                .expect("chunk continuation invalid")
        ),
        "continued target mismatch"
    );
    assert!(
        candidate_draft.test_chunk_eq(&continued_draft),
        "continued draft mismatch"
    );
    output
        .test_reset_replay_record(false)
        .expect("head observer did not drain");
    eprintln!(
        "chunk numerical PASS rows=4 layers=48 PLE=1 GDN=36 QSA=12 residual_words=10240 logit_words=248320 draft_exact=true continued_exact=true cancelled_prefix_unchanged=true canceled_actual_mtp_warm=true actual_q6_attention_columns=true actual_ffn_gr_batch=true other_math_scalar=true"
    );
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "executor_native_mmq_evaluation.rs"]
mod native_mmq_evaluation;

// Explicit private entry selects the retained path. Normal serving enters
// prepare_prefill_chunk_cached(false) and keeps its original host transport.
fn read_chunk_attention_ffn<'cache, 'ctx>(
    binding: &ModelBinding,
    residual: &super::super::gr::DetachedGrRead,
    block: &[f32],
    identity: super::super::contract::TokenLayer,
    txn: &mut super::super::session::QwenStepTxn,
    cache: &'cache DenseWeightCache<'ctx>,
    retained: bool,
) -> Result<super::super::gr::GrRead<'cache, 'ctx>> {
    let layer = identity.layer();
    let pos = identity.position();
    if retained {
        let owner = diagnose(
            ForwardPhase::GrAttentionInject,
            layer.get(),
            pos,
            GrStage::inject_retained(binding, residual, block, identity, txn, cache),
        )?;
        diagnose(
            ForwardPhase::GrFfn,
            layer.get(),
            pos,
            GrStage::read_retained_ffn(binding, owner, txn, cache),
        )
    } else {
        let result = diagnose(
            ForwardPhase::GrAttentionInject,
            layer.get(),
            pos,
            GrStage::inject_detached(binding, residual, block, identity, txn),
        );
        let injected = residual.finish(result)?;
        diagnose(
            ForwardPhase::GrFfn,
            layer.get(),
            pos,
            GrStage::read_ffn(binding, layer, &injected, txn, Some(cache)),
        )
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
impl QwenForward {
    pub(crate) fn test_layer0_pair_on_loaded<'driver>(
        binding: &ModelBinding,
        session: &mut QwenSession<'driver>,
        output: &OutputStage<'_, '_>,
        kar: &mut KarPleCache<'_>,
        moe: &mut MoeWeightCache<'driver>,
        dense: &DenseWeightCache<'_>,
    ) -> Result<crate::qwen_forward::layer0_mmq_observation::Report> {
        let before = session.test_reset_replay_snapshot(binding)?;
        if !before.has_prefix(0, [-1, -1]) {
            return Err(Error::IdentityMismatch);
        }
        let observation = crate::qwen_forward::layer0_mmq_observation::Scope::begin()?;
        let vocab = Dimension::new(248320)?;
        let ids = [
            TokenId::new(0, vocab)?,
            TokenId::new(1, vocab)?,
            TokenId::new(0, vocab)?,
            TokenId::new(1, vocab)?,
        ];
        let result = Self::prepare_prefill_chunk_with_policy(
            binding,
            &ids,
            None,
            session,
            output,
            Some(kar),
            moe,
            dense,
            512 * 1024 * 1024,
            || false,
            ChunkMoePolicy::Layer0Diagnostic,
        );
        match result {
            Err(Error::Unsupported(Stage::Executor)) => (),
            Err(primary) => return Err(primary),
            Ok(txn) => {
                drop(txn);
                return Err(Error::IdentityMismatch);
            }
        }
        let after = session.test_reset_replay_snapshot(binding)?;
        if !before.numeric_eq(&after) {
            return Err(Error::IdentityMismatch);
        }
        observation.take()
    }
}

//! Moved out of the parent module by STRA-338: impl QwenForward.

#[allow(unused_imports)]
use super::*;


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
        draft: &mut super::super::super::mtp_decode::MtpDecoder,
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
        let ready: super::super::super::mtp_decode::ReadyMtpChunk<'_, '_> =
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
        draft: &mut super::super::super::mtp_decode::MtpDecoder,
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
        draft: &mut super::super::super::mtp_decode::MtpDecoder,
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
        draft: &mut super::super::super::mtp_decode::MtpDecoder,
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
    pub(super) fn prepare_prefill_chunk_with_policy<'session, 'driver>(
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
    pub(super) fn prepare_prefill_chunk_with_policy_windowed<'session, 'driver>(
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
                super::super::super::gdn::FOUR_BORROW_BYTES,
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
                        super::super::super::gdn::chunk_device::GdnChunkDevice::new_verification(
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
                    let live_gdn = super::super::super::gdn::chunk_device::CHUNK_DEVICE_CHARGE;
                    moe_cache.reserve_mmq_transient(binding, context, live_gdn)?;
                    let start = chunk.begin_gdn_chunk(layer)?;
                    let mut owner = super::super::super::gdn::chunk_device::GdnChunkDevice::new(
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
                                        let ffn_result: Result<super::super::super::gr::GrRead<'_, '_>> =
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
                        Result<Vec<super::super::super::moe_expert::ExpertReady>>,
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

//! Moved out of the parent module by STRA-338: impl QwenForward.

#[allow(unused_imports)]
use super::*;


impl QwenForward {
    pub(crate) fn step(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
    ) -> Result<TokenId> {
        Self::step_inner(binding, token, pos, session, None, None)
    }

    /// Complete-forward entry retains the loaded output head across tokens.
    /// Unsupported stages abort the same transaction without state publication.
    pub(crate) fn step_with_output(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
    ) -> Result<TokenId> {
        Self::step_inner(binding, token, pos, session, Some(output), None)
    }

    /// Explicit loaded KAR provider. Cache lifetime is borrowed from the
    /// caller's stable owner-thread Context; it is never self-referential.
    pub(crate) fn step_with_kar_ple_output(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        cache: &mut KarPleCache<'_>,
    ) -> Result<TokenId> {
        Self::step_inner(binding, token, pos, session, Some(output), Some(cache))
    }

    pub(super) fn step_inner(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: Option<&OutputStage<'_, '_>>,
        kar_cache: Option<&mut KarPleCache<'_>>,
    ) -> Result<TokenId> {
        Self::step_core(
            binding, token, pos, session, output, kar_cache, None, None, false, false,
        )
        .and_then(|(predicted, _)| predicted.ok_or(Error::IdentityMismatch))
    }

    /// Retain the pre-output four-stream residual only for explicit MTP use.
    /// Native/KAR callers above keep their original allocation and math path.
    pub(crate) fn step_for_mtp(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
    ) -> Result<TargetStepProduct> {
        Self::step_for_mtp_cached(binding, token, pos, session, output, kar_cache, None, None)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_cached(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
    ) -> Result<TokenId> {
        Self::step_core(
            binding,
            token,
            pos,
            session,
            Some(output),
            kar_cache,
            Some(moe_cache),
            Some(dense_cache),
            false,
            false,
        )
        .and_then(|(token, _)| token.ok_or(Error::IdentityMismatch))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_for_mtp_cached(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: Option<&mut MoeWeightCache<'_>>,
        dense_cache: Option<&DenseWeightCache<'_>>,
    ) -> Result<TargetStepProduct> {
        let (predicted, streams) = Self::step_core(
            binding,
            token,
            pos,
            session,
            Some(output),
            kar_cache,
            moe_cache,
            dense_cache,
            true,
            false,
        )?;
        Ok(TargetStepProduct {
            binding: binding.identity(),
            token,
            position: pos,
            predicted: predicted.ok_or(Error::IdentityMismatch)?,
            streams: streams.ok_or(Error::IdentityMismatch)?,
            origin: session.target_origin()?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_for_mtp_cached(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: &OutputStage<'_, '_>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        moe_cache: &mut MoeWeightCache<'_>,
        dense_cache: &DenseWeightCache<'_>,
    ) -> Result<PrefillStepProduct> {
        let (predicted, streams) = Self::step_core(
            binding,
            token,
            pos,
            session,
            Some(output),
            kar_cache,
            Some(moe_cache),
            Some(dense_cache),
            true,
            true,
        )?;
        if predicted.is_some() {
            return Err(Error::IdentityMismatch);
        }
        Ok(PrefillStepProduct {
            binding: binding.identity(),
            token,
            position: pos,
            streams: streams.ok_or(Error::IdentityMismatch)?,
            origin: session.target_origin()?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_core(
        binding: &ModelBinding,
        token: TokenId,
        pos: Position,
        session: &mut QwenSession<'_>,
        output: Option<&OutputStage<'_, '_>>,
        kar_cache: Option<&mut KarPleCache<'_>>,
        mut moe_cache: Option<&mut MoeWeightCache<'_>>,
        dense_cache: Option<&DenseWeightCache<'_>>,
        capture_mtp: bool,
        prefill_only: bool,
    ) -> Result<StepCoreResult> {
        let mut streams = None;
        let predicted = session.transact_completion(token, pos, &binding.identity(), |txn| {
            // Validate the complete producer-bound descriptor sequence before
            // touching any model rows or invoking a stage.
            let layer_bound = validate_layer_plan(binding)?;
            if let Some(cache) = dense_cache {
                cache.validate(binding)?;
            }
            if let Some(cache) = moe_cache.as_deref_mut() {
                let context = txn.cuda_context()?;
                if dense_cache
                    .map(|dense| dense.gdn_four_borrow(binding, context))
                    .transpose()?
                    .unwrap_or(false)
                {
                    cache.reserve_mmq_transient(binding, context, super::super::gdn::FOUR_BORROW_BYTES)?;
                } else {
                    cache.prepare_step(binding, txn.cuda_context()?)?;
                }
            }

            // A forward without its output head can never publish, so refuse
            // before reading any row or running any layer. Everything above
            // keeps its precedence; nothing has been staged yet.
            let output = output.ok_or(Error::Unsupported(Stage::Output))?;

            let input = diagnose(
                ForwardPhase::Input,
                0,
                pos,
                match (binding.kar_ple_binding(), kar_cache) {
                    (None, None) => InputStage::consume(binding, token, pos, txn),
                    (Some(_), Some(cache)) => {
                        InputStage::consume_kar(binding, cache, token, pos, txn)
                    }
                    // Never interpret a missing or wrong loaded provider as a
                    // request to switch modes or fall back to the native rows.
                    _ => Err(Error::IdentityMismatch),
                },
            )?;

            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if super::super::oracle_capture::enabled() {
                super::super::oracle_capture::stage_f32(-1, "input_residual", input.streams().values())?;
                super::super::oracle_capture::stage_f32(
                    -1,
                    "embedding",
                    input
                        .streams()
                        .values()
                        .get(..2560)
                        .ok_or(Error::InvalidDimension)?,
                )?;
            }
            txn.stage_input(input)?;

            let mut previous = None;
            for descriptor in binding.ordered_layers() {
                #[cfg(test)]
                eprintln!("integration: starting layer {}", descriptor.index());
                let layer = LayerId::new(u64::from(descriptor.index()), layer_bound)?;
                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::super::oracle_capture::enabled() {
                    super::super::oracle_capture::begin(pos.get(), layer.get() as i32)?;
                }

                let mut residual = diagnose(
                    ForwardPhase::ReadAttention,
                    layer.get(),
                    pos,
                    read_layer_attention(binding, layer, previous.as_ref(), txn, dense_cache),
                )?;

                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::super::oracle_capture::enabled() {
                    super::super::oracle_capture::stage_current(
                        "gr_attention_mixed",
                        residual.ready().mixed(),
                    )?;
                    super::super::oracle_capture::stage_current(
                        "gr_attention_inject",
                        residual.ready().oracle_inject(),
                    )?;
                }
                let injected_result = (|| {
                    let injected = match descriptor.kind() {
                        BoundLayerKind::Gdn => {
                            let prior = txn.gdn_prior(layer)?;
                            let mut attention = diagnose(
                                ForwardPhase::Gdn,
                                layer.get(),
                                pos,
                                GdnStage::step(
                                    binding,
                                    layer,
                                    residual.ready(),
                                    &prior,
                                    txn,
                                    dense_cache,
                                ),
                            )?;
                            attention.validate_origin(&binding.identity())?;
                            attention.identity().validate(token, pos, layer)?;
                            let pending = attention.take_pending()?;
                            txn.stage_gdn(&prior, pending)?;

                            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                            if super::super::oracle_capture::enabled() {
                                super::super::oracle_capture::stage_current(
                                    "attention_output",
                                    attention.output(),
                                )?;
                            }
                            diagnose(
                                ForwardPhase::GrAttentionInject,
                                layer.get(),
                                pos,
                                GrStage::inject(
                                    binding,
                                    &mut residual,
                                    attention.output(),
                                    attention.identity(),
                                    txn,
                                ),
                            )?
                        }
                        BoundLayerKind::Qsa => {
                            let attention = {
                                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                                let native = dense_cache
                                    .filter(|cache| cache.has_native_qsa())
                                    .map(|cache| {
                                        diagnose(
                                            ForwardPhase::QsaAttention,
                                            layer.get(),
                                            pos,
                                            QsaAttentionStage::decode_native(
                                                binding,
                                                layer,
                                                residual.ready(),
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
                                        pos,
                                        QsaIndexStage::prepare(
                                            binding,
                                            layer,
                                            residual.ready(),
                                            pos,
                                            &prior,
                                            txn,
                                            dense_cache,
                                        ),
                                    )?;
                                    prepared.validate_origin(&binding.identity(), layer)?;
                                    prepared.identity().validate(token, pos, layer)?;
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
                                            dense_cache,
                                            dense_cache.and_then(
                                                DenseWeightCache::qsa_attention_workspace,
                                            ),
                                        ),
                                    )?;
                                    attention
                                }
                            };
                            attention.validate_origin(&binding.identity(), layer)?;
                            attention.identity().validate(token, pos, layer)?;

                            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                            if super::super::oracle_capture::enabled() {
                                super::super::oracle_capture::stage_current(
                                    "attention_output",
                                    attention.output(),
                                )?;
                            }
                            diagnose(
                                ForwardPhase::GrAttentionInject,
                                layer.get(),
                                pos,
                                GrStage::inject(
                                    binding,
                                    &mut residual,
                                    attention.output(),
                                    attention.identity(),
                                    txn,
                                ),
                            )?
                        }
                    };
                    Ok(injected)
                })();
                let injected = residual.finish(injected_result)?;
                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::super::oracle_capture::enabled() {
                    super::super::oracle_capture::stage_current(
                        "residual_after_attention",
                        injected.streams(),
                    )?;
                }

                let mut ffn = diagnose(
                    ForwardPhase::GrFfn,
                    layer.get(),
                    pos,
                    GrStage::read_ffn(binding, layer, &injected, txn, dense_cache),
                )?;

                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::super::oracle_capture::enabled() {
                    super::super::oracle_capture::stage_current("gr_ffn_mixed", ffn.ready().mixed())?;
                    super::super::oracle_capture::stage_current(
                        "gr_ffn_inject",
                        ffn.ready().oracle_inject(),
                    )?;
                }
                let completed_result = (|| {
                    let route = diagnose(
                        ForwardPhase::MoeRoute,
                        layer.get(),
                        pos,
                        MoeRouteStage::route_from_ffn(
                            binding,
                            layer,
                            ffn.ready(),
                            txn,
                            dense_cache,
                        ),
                    )?;

                    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    if super::super::oracle_capture::enabled() {
                        let ids =
                            std::array::from_fn::<_, 10, _>(|i| route.experts()[i].get() as i32);
                        let weights = std::array::from_fn::<_, 10, _>(|i| route.weights()[i].get());
                        super::super::oracle_capture::stage_i32(layer.get() as i32, "router_ids", &ids)?;
                        super::super::oracle_capture::stage_current("router_weights", &weights)?;
                    }
                    let experts = diagnose(
                        ForwardPhase::MoeExpert,
                        layer.get(),
                        pos,
                        MoeExpertStage::execute(
                            binding,
                            layer,
                            route,
                            ffn.ready(),
                            txn,
                            moe_cache.as_deref_mut(),
                        ),
                    )?;
                    experts.validate_origin(&binding.identity())?;
                    experts.identity().validate(token, pos, layer)?;

                    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    if super::super::oracle_capture::enabled() {
                        super::super::oracle_capture::stage_current("combined_output", experts.output())?;
                    }
                    let completed = diagnose(
                        ForwardPhase::GrFfnInject,
                        layer.get(),
                        pos,
                        GrStage::inject(
                            binding,
                            &mut ffn,
                            experts.output(),
                            experts.identity(),
                            txn,
                        ),
                    )?;
                    Ok(completed)
                })();
                let completed = ffn.finish(completed_result)?;

                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if super::super::oracle_capture::enabled() {
                    super::super::oracle_capture::stage_current(
                        "residual_after_moe",
                        completed.streams(),
                    )?;
                }
                txn.mark_layer_complete(&completed)?;
                previous = Some(completed);
            }
            let final_residual = previous.as_ref().ok_or(Error::InvalidDimension)?;
            let predicted = if prefill_only {
                txn.finish_prefill(final_residual)?;
                None
            } else {
                let logits = diagnose(
                    ForwardPhase::Output,
                    binding.layer_count().saturating_sub(1),
                    pos,
                    output.logits_cached(binding, final_residual, txn, dense_cache),
                )?;
                #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                output.test_reset_replay_capture(&logits)?;
                Some(txn.finish_forward(logits)?)
            };
            if capture_mtp {
                let mut owned = Vec::new();
                owned
                    .try_reserve_exact(10240)
                    .map_err(|_| Error::InputAllocation)?;
                owned.extend_from_slice(final_residual.streams());
                streams = Some(owned.into_boxed_slice());
            }
            Ok(predicted)
        })?;
        // A failed commit never exposes the local candidate to a draft caller.
        Ok((predicted, streams))
    }

    pub(crate) fn reset(session: &mut QwenSession<'_>) -> Result<()> {
        session.reset()
    }
}

//! Moved out of the parent module by STRA-338: impl OriginalPromptExecutor.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalPromptExecutor<'ctx> {
    /// No target position is advanced here. Every read is actual GR arithmetic;
    /// recurrent/KV/PLE seals belong to the same still-private source transaction.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen_forward) fn forward<'session, 'program, 'loan>(
        &'program mut self,
        binding: &'program ModelBinding,
        dense: &'program DenseWeightCache<'ctx>,
        session: &'session mut QwenSession<'ctx>,
        source: &std::rc::Rc<OriginalPromptInput>,
        count: usize,
        mut kar: Option<&mut KarPleCache<'ctx>>,
        moe: &mut MoeWeightCache<'ctx>,
        arena: &mut OriginalPrefillArena<'loan, 'ctx>,
        draft: &'program mut OriginalDraftSession<'ctx>,
        embedding: &OriginalPromptEmbedding<'ctx>,
        policy: &OriginalMtpScalarPolicy,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<OriginalPromptPending<'session, 'program, 'ctx>> {
        self.validate(binding, dense, session)?;
        let first_position = session.target_origin()?.next_position();
        let tokens = source.window(binding, first_position, count)?;
        crate::bringup_trace!(
            "DBG[{:.0}s] forward: tokens={} self.capacity={} arena.capacity={} count={count}",
            crate::qwen_forward::original_serve_stack::dbg_el(),
            tokens.len(),
            self.capacity,
            arena.capacity()
        );
        let _launch_sync = leleka_cuda_driver::PromptSyncTrace::enter();
        if tokens.is_empty() || tokens.len() > self.capacity || arena.capacity() != self.capacity {
            return Err(Error::InvalidDimension);
        }
        let checkpoint = session.original_checkpoint(binding)?;
        let draft_checkpoint = draft.checkpoint(binding, session)?;
        let mut txn = OriginalPromptTxn::begin(session, binding, source, count)?;
        let profile_context = self.context;
        let drain = Some(profile_context as &dyn prof::Drain);
        let operation = (|| {
            // The last prompt seed belongs to Original Verifier. Every row
            // admitted here must have its authentic next token in the source.
            txn.known_prompt_next()?.ok_or(Error::IdentityMismatch)?;
            let input_span = prof::span(PStage::Input, None);
            // KAR inputs are staged chunk-wide: embeddings broadcast and PLE rows decoded on the device
            // (LELEKA_PREFILL_STAGED_INPUT=0: the per-token host path, the A/B arm).
            let mut staged_input = None;
            let mut staged_ple = None;
            let mut first_predecessors: Option<[i32; 2]> = None;
            if binding.kar_ple_binding().is_some() && staged_input_enabled() {
                let mut staged = StagedInput::default();
                for &token in tokens {
                    txn.stage_input(|step| {
                        let pos = step.position();
                        if first_predecessors.is_none() {
                            first_predecessors = Some(step.input_predecessors()?);
                        }
                        match kar.as_deref() {
                            Some(cache) => {
                                InputStage::consume_kar_deferred(binding, cache, token, pos, step, &mut staged)
                            }
                            None => Err(Error::IdentityMismatch),
                        }
                    })?;
                }
                let cache = kar.as_deref_mut().ok_or(Error::IdentityMismatch)?;
                let kar_binding = binding.kar_ple_binding().ok_or(Error::IdentityMismatch)?;
                let _ple_span = prof::span(PStage::InputPle, None);
                staged_ple = Some(cache.stage_batch(kar_binding, staged.ple_rows())?);
                staged_input = Some(staged);
            } else {
                for &token in tokens {
                    txn.stage_input(|step| {
                        let pos = step.position();
                        match (binding.kar_ple_binding(), kar.as_deref_mut()) {
                            (None, None) => InputStage::consume(binding, token, pos, step),
                            (Some(_), Some(cache)) => InputStage::consume_kar(binding, cache, token, pos, step),
                            _ => Err(Error::IdentityMismatch),
                        }
                    })?;
                }
            }
            drop(input_span);
            let init_span = prof::span(PStage::Initialize, drain);
            let mut sources = Vec::new();
            sources.try_reserve_exact(tokens.len()).map_err(|_| Error::InputAllocation)?;
            let sources_span = prof::span(PStage::InitSources, None);
            for local in 0..tokens.len() {
                sources.push(PromptDeviceSource::from_original(binding, self.context, &txn, local)?);
            }
            drop(sources_span);
            let upload_span = prof::span(PStage::InitUpload, drain);
            let prompt = self.prompt.as_mut().ok_or(Error::IdentityMismatch)?;
            let lease = arena.begin_rows(tokens.len()).map_err(driver_error)?;
            let rows = match (staged_input.as_ref(), staged_ple) {
                (Some(input), Some(ple)) => {
                    let cache = kar.as_deref_mut().ok_or(Error::IdentityMismatch)?;
                    let result = {
                        let (ple_cache, ple_books) = cache.device_parts();
                        let stage = PromptInputStage {
                            embedding_rows: input.embedding_rows(),
                            embedding_index: input.embedding_index(),
                            ple_cache,
                            ple_books,
                            ple_updates: ple.updates(),
                            ple_slots: ple.slots(),
                        };
                        PromptDeviceRows::initialize(binding, dense, self.context, prompt, lease, sources, Some(stage))
                    };
                    match result {
                        Ok(rows) => {
                            cache.commit(ple);
                            rows
                        }
                        // the device may already hold part of the scatter: the cache is not trusted again
                        Err(error) => {
                            cache.invalidate();
                            return Err(error);
                        }
                    }
                }
                _ => PromptDeviceRows::initialize(binding, dense, self.context, prompt, lease, sources, None)?,
            };
            drop(upload_span);
            drop(init_span);
            // The PLE packets of the next chunk are read from the archive on a thread of their own while this chunk computes
            // (they are a function of the tokens and the archive only); `stage_batch` of that chunk takes them from there.
            if let (Some(cache), Some(kar_binding), Some(mut before)) =
                (kar.as_deref_mut(), binding.kar_ple_binding(), first_predecessors)
            {
                let next_first = first_position + tokens.len() as u64;
                let want = self.capacity.min(source.len().saturating_sub(next_first as usize));
                if want > 0 {
                    if let Ok(next) = source.window(binding, next_first, want) {
                        for &token in tokens {
                            before = [before[1], token.get() as i32];
                        }
                        if let Ok(rows) = InputStage::ple_rows_ahead(binding, before, next) {
                            cache.read_ahead(kar_binding, &rows);
                        }
                    }
                }
            }
            let mut carrier = Carrier::Plain(rows);
            for layer in binding.ordered_layers() {
                let index = layer.index();
                let role = super::super::super::super::super::gr::GrRole::Attention(index);
                crate::bringup_trace!(
                    "DBG[{:.0}s] forward layer {index} {:?} begin",
                    crate::qwen_forward::original_serve_stack::dbg_el(),
                    layer.kind()
                );
                if index == 1 {
                    let Carrier::Plain(mut rows) = carrier else {
                        return Err(Error::IdentityMismatch);
                    };
                    {
                        let _span = prof::span(PStage::Validate, None);
                        rows.validate_original_rows(binding, dense)?;
                    }
                    let _span = prof::span(PStage::Ple, drain);
                    let prior = txn.ple_prior()?;
                    let mut history = InputStage::prepare_original_prompt_history(binding, dense, self.context, &txn)?;
                    rows = rows.apply_ple(binding, dense, prompt, &mut history)?;
                    InputStage::finish_original_prompt_history(binding, &txn, &prior, history)?;
                    // The completed PLE operation changes the real row state.
                    // Its output must pass fresh current-row validation.
                    carrier = Carrier::Plain(rows);
                }
                let mut read = match carrier {
                    Carrier::Plain(mut rows) => {
                        {
                            let _span = prof::span(PStage::Validate, None);
                            rows.validate_original_rows(binding, dense)?;
                        }
                        let _span = prof::span(PStage::AttnRead, drain);
                        rows.read(binding, dense, prompt, role)?
                    }
                    Carrier::Normed(mut rows) => {
                        {
                            let _span = prof::span(PStage::Validate, None);
                            rows.validate_original_rows(binding, dense)?;
                        }
                        let _span = prof::span(PStage::AttnRead, drain);
                        rows.read(binding, dense, prompt)?
                    }
                };
                crate::bringup_trace!(
                    "DBG[{:.0}s] L{index} attn-read ok",
                    crate::qwen_forward::original_serve_stack::dbg_el()
                );
                {
                    let _span = prof::span(PStage::Validate, None);
                    read.validate_original_rows(binding, dense)?;
                }
                let mixer_span = prof::span(
                    match layer.kind() {
                        BoundLayerKind::Gdn => PStage::Gdn,
                        BoundLayerKind::Qsa => PStage::Qsa,
                    },
                    drain,
                );
                let mut ffn = if self.fused {
                    let rows = match layer.kind() {
                        BoundLayerKind::Gdn => read.complete_original_gdn_normed(
                            binding,
                            dense,
                            &txn,
                            prompt,
                            self.gdn.as_mut().ok_or(Error::IdentityMismatch)?,
                        )?,
                        BoundLayerKind::Qsa => read.complete_original_qsa_normed(
                            binding,
                            dense,
                            &txn,
                            prompt,
                            self.layers[index as usize].as_mut().ok_or(Error::IdentityMismatch)?,
                            self.qsa.as_mut().ok_or(Error::IdentityMismatch)?,
                            self.transport.as_mut().ok_or(Error::IdentityMismatch)?,
                            self.attention.as_mut().ok_or(Error::IdentityMismatch)?,
                        )?,
                    };
                    Carrier::Normed(rows)
                } else {
                    let rows = match layer.kind() {
                        BoundLayerKind::Gdn => read.complete_original_gdn(
                            binding,
                            dense,
                            &txn,
                            prompt,
                            self.gdn.as_mut().ok_or(Error::IdentityMismatch)?,
                        )?,
                        BoundLayerKind::Qsa => read.complete_original_qsa(
                            binding,
                            dense,
                            &txn,
                            prompt,
                            self.layers[index as usize].as_mut().ok_or(Error::IdentityMismatch)?,
                            self.qsa.as_mut().ok_or(Error::IdentityMismatch)?,
                            self.transport.as_mut().ok_or(Error::IdentityMismatch)?,
                            self.attention.as_mut().ok_or(Error::IdentityMismatch)?,
                        )?,
                    };
                    Carrier::Plain(rows)
                };
                drop(mixer_span);
                crate::bringup_trace!(
                    "DBG[{:.0}s] L{index} mixer ok",
                    crate::qwen_forward::original_serve_stack::dbg_el()
                );
                {
                    let _span = prof::span(PStage::Validate, None);
                    match &mut ffn {
                        Carrier::Plain(rows) => {
                            rows.validate_original_rows(binding, dense)?;
                        }
                        Carrier::Normed(rows) => {
                            rows.validate_original_rows(binding, dense)?;
                        }
                    };
                }
                crate::bringup_trace!(
                    "DBG[{:.0}s] L{index} ffn-validate ok",
                    crate::qwen_forward::original_serve_stack::dbg_el()
                );
                let ffn_span = prof::span(PStage::FfnRead, drain);
                let mut read = match ffn {
                    Carrier::Plain(rows) => {
                        rows.read(binding, dense, prompt, super::super::super::super::super::gr::GrRole::Ffn(index))?
                    }
                    Carrier::Normed(rows) => rows.read(binding, dense, prompt)?,
                };
                drop(ffn_span);
                {
                    let _span = prof::span(PStage::Validate, None);
                    read.validate_original_rows(binding, dense)?;
                }
                let moe_span = prof::span(PStage::Moe, drain);
                // Literal fused GR norm is prohibited across PLE and final head.
                carrier = if self.fused && index != 0 && index != 47 {
                    Carrier::Normed(read.complete_original_moe_normed(binding, dense, moe, prompt)?)
                } else {
                    Carrier::Plain(read.complete_original_moe(binding, dense, moe, prompt)?)
                };
                drop(moe_span);
                crate::bringup_trace!(
                    "DBG[{:.0}s] L{index} moe ok",
                    crate::qwen_forward::original_serve_stack::dbg_el()
                );
            }
            let Carrier::Plain(mut rows) = carrier else {
                return Err(Error::IdentityMismatch);
            };
            // the chunk's expert stream (if any) ended with the last MoE layer; never carried past the layers
            moe.end_prompt_stream()?;
            let final_span = prof::span(PStage::Final, drain);
            crate::bringup_trace!(
                "DBG[{:.0}s] forward: all layers ok, final row",
                crate::qwen_forward::original_serve_stack::dbg_el()
            );
            let final_row = rows.preview_conditioning(binding, dense, &txn).map_err(|e| {
                crate::bringup_trace!(
                    "DBG[{:.0}s] preview_conditioning err {e:?}",
                    crate::qwen_forward::original_serve_stack::dbg_el()
                );
                e
            })?;
            crate::bringup_trace!("DBG[{:.0}s] final_row ok", crate::qwen_forward::original_serve_stack::dbg_el());
            // Bring-up gate (LELEKA_TRACE_PREFILL_R=1): FNV-1a of the bits of every row of the chunk's final residual R
            // (all four streams), for bit-exact A/B comparison of prefill variants. Slow (one drain per row); off by default.
            if crate::settings::process().diagnostics.trace_prefill_r {
                let first = txn.start_position();
                let count = txn.len();
                let hash = rows.with_final_residual(binding, dense, &txn, &final_row, |residual| {
                    let mut hash = 0xcbf29ce484222325u64;
                    let mut rows_hash = Vec::with_capacity(count);
                    for index in 0..count {
                        let row = residual.read_prompt_row(index).map_err(driver_error)?;
                        let mut row_hash = 0xcbf29ce484222325u64;
                        for value in row.iter() {
                            for byte in value.to_le_bytes() {
                                row_hash ^= u64::from(byte);
                                row_hash = row_hash.wrapping_mul(0x100000001b3);
                            }
                        }
                        hash ^= row_hash;
                        hash = hash.wrapping_mul(0x100000001b3);
                        rows_hash.push(row_hash);
                    }
                    Ok((hash, rows_hash))
                })?;
                eprintln!(
                    "PREFILL-R first={first} rows={count} fnv1a64={:016x} first_row={:016x} last_row={:016x}",
                    hash.0,
                    hash.1[0],
                    hash.1[count - 1]
                );
            }
            let sample = OriginalPromptSample::conditioning(binding, &final_row, &txn).map_err(|e| {
                crate::bringup_trace!(
                    "DBG[{:.0}s] sample conditioning err {e:?}",
                    crate::qwen_forward::original_serve_stack::dbg_el()
                );
                e
            })?;
            crate::bringup_trace!("DBG[{:.0}s] sample ok", crate::qwen_forward::original_serve_stack::dbg_el());
            drop(final_span);
            let draft_span = prof::span(PStage::DraftKv, drain);
            let producer = self.mtp_prefill.as_mut().ok_or(Error::IdentityMismatch)?;
            // The scalar (short prompt) fallback must run on the drafter's OWN scalar owner: the ring of the shared layout is paired
            // with that owner's main arena, a standalone owner is refused with InvalidQwenShape.
            let (context, max_t) = (self.context, self.max_t);
            let scalar = self.mtp_full.as_mut().ok_or(Error::IdentityMismatch)?.actor_mut(binding, context, max_t)?;
            let scalar_weights = std::rc::Rc::clone(self.mtp_scalar_weights.as_ref().ok_or(Error::IdentityMismatch)?);
            let retained_mtp = self.mtp_weights.clone().ok_or(Error::IdentityMismatch)?;
            let draft_kv = draft
                .with_pending_ring(binding, &txn, |ring, prior, first_needed| {
                    crate::bringup_trace!(
                        "DBG[{:.0}s] draft ring open first_needed={first_needed:?}",
                        crate::qwen_forward::original_serve_stack::dbg_el()
                    );
                    let mut workspace =
                        dense.native_batch_workspace(binding, self.context)?.ok_or(Error::IdentityMismatch)?;
                    let outcome = rows.record_original_draft_kv(
                        binding,
                        dense,
                        moe,
                        &txn,
                        &final_row,
                        sample.next(),
                        producer,
                        &mut workspace,
                        ring,
                        prior,
                        embedding.borrow(binding, self.context)?,
                        first_needed,
                        &policy.kv,
                        &mut cancelled,
                    )?;
                    crate::bringup_trace!(
                        "DBG[{:.0}s] record_original_draft_kv -> {}",
                        crate::qwen_forward::original_serve_stack::dbg_el(),
                        match &outcome {
                            OriginalPromptDraftOutcome::Completed(_) => "Completed",
                            OriginalPromptDraftOutcome::Fallback(reason) => {
                                crate::bringup_trace!("DBG fallback reason: {reason:?}");
                                "Fallback"
                            }
                            OriginalPromptDraftOutcome::Skipped => "Skipped",
                            OriginalPromptDraftOutcome::Cancelled => "Cancelled",
                        }
                    );
                    let outcome = match outcome {
                        OriginalPromptDraftOutcome::Fallback(_) => rows.record_original_scalar_draft_kv(
                            binding,
                            dense,
                            &retained_mtp,
                            &txn,
                            &final_row,
                            sample.next(),
                            scalar,
                            &mut workspace,
                            ring,
                            prior,
                            scalar_weights,
                            first_needed,
                            policy,
                            &mut cancelled,
                        )?,
                        other => other,
                    };
                    crate::bringup_trace!(
                        "DBG[{:.0}s] after scalar fallback -> {}",
                        crate::qwen_forward::original_serve_stack::dbg_el(),
                        match &outcome {
                            OriginalPromptDraftOutcome::Completed(_) => "Completed",
                            OriginalPromptDraftOutcome::Fallback(_) => "Fallback",
                            OriginalPromptDraftOutcome::Skipped => "Skipped",
                            OriginalPromptDraftOutcome::Cancelled => "Cancelled",
                        }
                    );
                    match outcome {
                        OriginalPromptDraftOutcome::Completed(completed) => Ok(completed),
                        // Optional unported storage and actual no-materialization
                        // need separate genuine outcomes; refusal advances neither.
                        OriginalPromptDraftOutcome::Fallback(_)
                        | OriginalPromptDraftOutcome::Skipped
                        | OriginalPromptDraftOutcome::Cancelled => Err(Error::Unsupported(Stage::Session)),
                    }
                })
                .map_err(|e| {
                    crate::bringup_trace!(
                        "DBG[{:.0}s] with_pending_ring err {e:?}",
                        crate::qwen_forward::original_serve_stack::dbg_el()
                    );
                    e
                })?;
            crate::bringup_trace!(
                "DBG[{:.0}s] forward: draft kv ok",
                crate::qwen_forward::original_serve_stack::dbg_el()
            );
            drop(draft_span);
            if cancelled() {
                return Err(Error::Unsupported(Stage::Session));
            }
            let _span = prof::span(PStage::FinishPreview, drain);
            rows.finish_after_preview(binding, dense, &txn, &final_row).map_err(|e| {
                crate::bringup_trace!(
                    "DBG[{:.0}s] finish_after_preview err {e:?}",
                    crate::qwen_forward::original_serve_stack::dbg_el()
                );
                e
            })?;
            Ok((final_row, sample, draft_kv))
        })();
        match operation {
            Err(primary) => {
                crate::bringup_trace!(
                    "DBG[{:.0}s] forward operation failed: {primary:?}",
                    crate::qwen_forward::original_serve_stack::dbg_el()
                );
                // stop the chunk's expert stream before the transaction rolls back
                if moe.end_prompt_stream().is_err() {
                    self.failed = true;
                }
                let cleanup =
                    txn.abort_with_draft(binding, dense, &mut self.layers, &checkpoint, draft, &draft_checkpoint);
                if cleanup.is_err() || self.context.is_poisoned() {
                    self.failed = true;
                }
                Err(primary)
            }
            Ok((completed, sample, draft_kv)) => Ok(OriginalPromptPending {
                txn: Some(txn),
                binding,
                dense,
                layers: &mut self.layers,
                failed: &mut self.failed,
                checkpoint,
                completed,
                sample,
                draft_kv,
                draft,
                draft_checkpoint,
            }),
        }
    }
}

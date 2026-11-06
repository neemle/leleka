//! Explicit experimental adaptive MMQ chunk producer. Native T1 stays native.
//! Real sealed rows, one source/Q8 layer batch, real group leases, one slotpack.
use super::resident_slotpack::SlotPacks;
use super::*;
use leleka_cuda_driver::MmqWorkspace;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_mmq_adaptive.rs"]
mod original_adaptive;

impl MoeExpertStage {
    pub(in crate::qwen_forward) fn execute_chunk_mmq<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        rows: &[ChunkFfnRow],
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        Self::execute_chunk_mmq_with_finish(
            binding,
            layer,
            rows,
            chunk,
            cache,
            cancelled,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            None,
        )
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn execute_chunk_mmq_native_prompt<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        rows: &[ChunkFfnRow],
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        products: &mut super::super::super::moe_prefill_batch::MoeMicroProducts<'ctx>,
        dense: &super::super::super::dense_weight_cache::DenseWeightCache<'_>,
    ) -> Result<Vec<ExpertReady>> {
        Self::execute_chunk_mmq_with_finish(
            binding,
            layer,
            rows,
            chunk,
            cache,
            cancelled,
            Some(super::prompt_finish::NativePromptFinish { products, dense }),
        )
    }
    fn execute_chunk_mmq_with_finish<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        rows: &[ChunkFfnRow],
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            super::prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        if rows.len() != chunk.micro_len()? || !(1..=64).contains(&rows.len()) {
            return Err(Error::InvalidDimension);
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let original_prompt = native.is_some() && cache.has_original_prompt_mmq();
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let original_prompt = false;
        let mut supported = original_prompt || rows.len() > 1;
        for (index, row) in rows.iter().enumerate() {
            chunk.validate_ffn_row(chunk.micro_row_index(index)?, layer, row)?;
            for slot in 0..K {
                let selection = MoeExpertSelection::Routed { slot };
                let gate = row.row().weights.kind(selection, MoeMatrixRole::Gate).map_err(binding_error)?;
                let up = row.row().weights.kind(selection, MoeMatrixRole::Up).map_err(binding_error)?;
                let down = row.row().weights.kind(selection, MoeMatrixRole::Down).map_err(binding_error)?;
                supported &= (if original_prompt {
                    matches!(
                        gate,
                        MoeMatrixKind::Iq3Xxs
                            | MoeMatrixKind::Iq2S
                            | MoeMatrixKind::Iq3S
                            | MoeMatrixKind::RoutedIq4Xs
                            | MoeMatrixKind::RoutedIq4Nl
                    )
                } else {
                    matches!(gate, MoeMatrixKind::Iq3Xxs | MoeMatrixKind::Iq2S)
                }) && gate == up
                    && matches!(down, MoeMatrixKind::RoutedIq4Nl | MoeMatrixKind::Q2_0);
            }
        }
        let mut triplets = Vec::new();
        if supported && (original_prompt || cache.requires_iq3_mmq_admission()) {
            triplets
                .try_reserve_exact(rows.len().checked_mul(K).ok_or(Error::Overflow)?)
                .map_err(|_| Error::InputAllocation)?;
            for row in rows {
                for slot in 0..K {
                    let selection = MoeExpertSelection::Routed { slot };
                    let keys = [
                        binding
                            .moe_weight_descriptor(&row.row().weights, selection, MoeMatrixRole::Gate)
                            .map_err(binding_error)?,
                        binding
                            .moe_weight_descriptor(&row.row().weights, selection, MoeMatrixRole::Up)
                            .map_err(binding_error)?,
                        binding
                            .moe_weight_descriptor(&row.row().weights, selection, MoeMatrixRole::Down)
                            .map_err(binding_error)?,
                    ];
                    if keys.iter().any(|key| key.layer != layer.get()) {
                        return Err(Error::IdentityMismatch);
                    }
                    triplets.push(keys);
                }
            }
        }
        let admission = if supported {
            cache.admit_mmq_chunk(binding, chunk.context()?, rows.len(), &triplets, original_prompt)?
        } else {
            None
        };
        supported &= admission.is_some();
        if !supported {
            // Actual21/23, T1 and GU22 under the IQ3-only policy take native. This is
            // an admission decision BEFORE MMQ numerics, not error fallback.
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if let Some(finish) = native {
                return Self::execute_chunk_native_prompt(
                    binding,
                    layer,
                    rows,
                    chunk,
                    cache,
                    cancelled,
                    finish.products,
                    finish.dense,
                );
            }
            let result = Self::execute_chunk(binding, layer, rows, chunk, cache, cancelled);
            #[cfg(test)]
            if result.is_ok() {
                cache.note_test_mmq_dispatch(false, rows.len());
            }
            return result;
        }
        let admission = admission.ok_or(Error::IdentityMismatch)?;
        let context = cache.mmq_context(binding, chunk.context()?)?;
        let result = chunk.batch_outputs_ffn(layer, rows, |actual, observed| {
            if !std::ptr::eq(context, observed) {
                return Err(Error::IdentityMismatch);
            }
            cache.with_mmq_workspace(binding, context, &admission, |cache, workspace| {
                execute_resident(
                    actual,
                    context,
                    binding,
                    layer,
                    rows,
                    cache,
                    workspace,
                    cancelled,
                    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    native,
                )
            })
        });
        #[cfg(test)]
        if result.is_ok() {
            // Actual GU/Up/Down, all ten slot copies, shared/combine, finite
            // output and explicit cleanup succeeded before this observation.
            cache.note_test_mmq_dispatch(true, rows.len());
        }
        result
    }
}
fn mmq_error(error: DriverError) -> Error {
    match error {
        DriverError::InvalidQ8Activation | DriverError::NonFiniteMmqOutput(_) => Error::NonFinite,
        other => driver_error(other),
    }
}
#[allow(clippy::too_many_arguments)]
fn execute_resident<'ctx>(
    txn: &QwenChunkTxn<'_, 'ctx>,
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    layer: LayerId,
    rows: &[ChunkFfnRow],
    cache: &mut MoeWeightCache<'ctx>,
    workspace: &mut MmqWorkspace<'ctx>,
    cancelled: &mut impl FnMut() -> bool,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] mut native: Option<
        super::prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
    >,
) -> Result<Vec<ExpertReady>> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope =
        crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Moe);
    cache.validate(binding, context)?;
    // Workspace is ALREADY allocated/charged by the explicit cache factory.
    // Account all simultaneous slot packets and unchanged shared activations;
    // existing cache.room retains the independent 128MiB transient reserve.
    let extra =
        rows.len().checked_mul(K * N * 4 + N * 4).and_then(|v| v.checked_add(DEVICE_PEAK)).ok_or(Error::Overflow)?;
    #[cfg(test)]
    let allocated_before = context.allocated_bytes();
    #[cfg(test)]
    let first_row = txn.micro_row_index(0)?;
    cache.reserve_mmq_transient(binding, context, extra).inspect_err(|_error| {
        #[cfg(test)]
        eprintln!(
            "PUBLIC MMQ allocation stage=reserve-transient layer={} first={} rows={} allocated_before={} allocated_after={} extra={} reserve={} budget={} error={_error:?}",
            layer.get(), first_row, rows.len(), allocated_before,
            context.allocated_bytes(), extra,
            crate::qwen_forward::moe_weight_cache::WORKING_RESERVE,
            context.budget_bytes()
        );
    })?;
    if context
        .allocated_bytes()
        .checked_add(extra)
        .and_then(|v| v.checked_add(crate::qwen_forward::moe_weight_cache::WORKING_RESERVE))
        .is_none_or(|v| v > context.budget_bytes())
    {
        #[cfg(test)]
        eprintln!(
            "PUBLIC MMQ allocation stage=post-reservation-guard layer={} first={} rows={} allocated={} extra={} reserve={} budget={}",
            layer.get(),
            first_row,
            rows.len(),
            context.allocated_bytes(),
            extra,
            crate::qwen_forward::moe_weight_cache::WORKING_RESERVE,
            context.budget_bytes()
        );
        return Err(Error::InputAllocation);
    }
    let failed = Rc::new(Cell::new(false));
    let scope = DownScope::new(context, Rc::clone(&failed));
    let result = (|| {
        let mut inputs = Vec::new();
        inputs
            .try_reserve_exact(rows.len().checked_mul(N).ok_or(Error::Overflow)?)
            .map_err(|_| Error::InputAllocation)?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, row) in rows.iter().enumerate() {
            txn.validate_ffn_row(txn.micro_row_index(index)?, layer, row)?;
            inputs.extend_from_slice(row.row().read.ready().mixed());
            ids.push(std::array::from_fn(|slot| row.row().route.experts()[slot].get()));
        }
        let groups = grouped_pairs(&ids)?;
        let mut packets = SlotPacks::new(txn, binding, layer, rows, context, &scope)?;
        let mut activations = Vec::new();
        activations.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        let operation = (|| {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            {
                let tokens = u32::try_from(rows.len()).map_err(|_| Error::Overflow)?;
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                let original_prompt = native.is_some() && cache.has_original_prompt_mmq();
                #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                let original_prompt = false;
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                let adaptive_prompt = original_prompt && cache.uses_strata_adaptive_experts();
                #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
                let adaptive_prompt = false;
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                if adaptive_prompt {
                    original_adaptive::execute_adaptive_groups(
                        txn,
                        context,
                        binding,
                        layer,
                        rows,
                        &groups,
                        cache,
                        workspace,
                        &inputs,
                        &mut packets,
                        cancelled,
                    )?;
                }
                if !adaptive_prompt {
                    let mut source = if original_prompt {
                        workspace.prepare_original_gate_up_chunk(&inputs, tokens)
                    } else {
                        workspace.prepare_gate_up_chunk(&inputs, tokens)
                    }
                    .map_err(mmq_error)?;
                    for (expert, pairs) in
                        groups.iter().enumerate().filter(|(_, pairs)| !pairs.is_empty() && !adaptive_prompt)
                    {
                        if cancelled() {
                            return Err(Error::Unsupported(Stage::Executor));
                        }
                        let origin = packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
                        let first = pairs.first().ok_or(Error::IdentityMismatch)?;
                        let row = rows.get(first.row).ok_or(Error::IdentityMismatch)?;
                        let mut indices = Vec::new();
                        indices.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
                        for pair in pairs {
                            txn.validate_ffn_row(txn.micro_row_index(pair.row)?, layer, &rows[pair.row])?;
                            for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
                                let source_key = binding
                                    .moe_weight_descriptor(
                                        &row.row().weights,
                                        MoeExpertSelection::Routed { slot: first.slot },
                                        role,
                                    )
                                    .map_err(binding_error)?;
                                let actual_key = binding
                                    .moe_weight_descriptor(
                                        &rows[pair.row].row().weights,
                                        MoeExpertSelection::Routed { slot: pair.slot },
                                        role,
                                    )
                                    .map_err(binding_error)?;
                                if source_key != actual_key {
                                    return Err(Error::IdentityMismatch);
                                }
                            }
                            indices.push(u32::try_from(pair.row).map_err(|_| Error::Overflow)?);
                        }
                        let group = source.gather_gate_up(&indices).map_err(mmq_error)?;
                        cache.with_mmq_triplet(
                            binding,
                            &row.row().weights,
                            MoeExpertSelection::Routed { slot: first.slot },
                            original_prompt,
                            |gate, up, down| {
                                let hidden = group.gate_up(gate, up).map_err(mmq_error)?;
                                if cancelled() {
                                    return Err(Error::Unsupported(Stage::Executor));
                                }
                                let finite = hidden.down(down).map_err(mmq_error)?;
                                if finite.tokens() as usize != pairs.len() {
                                    return Err(Error::IdentityMismatch);
                                }
                                packets.copy_group(
                                    &origin,
                                    |destinations| finite.copy_down_columns_to_slots(destinations).map_err(mmq_error),
                                    cancelled,
                                )?;
                                Ok(())
                            },
                        )?;
                        // finite group lease has expired; the same workspace is reused.
                    }
                }
            }
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if let Some(finish) = native.as_mut() {
                return packets.finish_native_micro(cache, finish, cancelled);
            }
            let mut outputs = Vec::new();
            outputs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
            for (index, row) in rows.iter().enumerate() {
                if cancelled() {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                // Shared expert is unchanged native math. Its existing private
                // scalar staging is retained, not advertised as device-resident.
                activations.push(scope.upload(row.row().read.ready().mixed())?);
                outputs.push(packets.finish_row(
                    index,
                    activations.last().ok_or(Error::IdentityMismatch)?.buffer()?,
                    cache,
                    cancelled,
                )?);
            }
            Ok(outputs)
        })();
        scope.record(&operation);
        let mut cleanup = packets.close();
        for activation in activations {
            let next = activation.close();
            if cleanup.is_ok() {
                cleanup = next;
            }
        }
        operation.and_then(|values| cleanup.map(|()| values))
    })();
    // Covers early setup/partial packet allocation failures as well as the
    // numerical body. Drop cleanup may set the shared flag while preserving a
    // non-transport primary; never lose that uncertain-free cache fence.
    if failed.get() || context.is_poisoned() {
        cache.note_transport_failure();
    }
    result
}

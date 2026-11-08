//! The resident MMQ chunk execution (STRA-338 size: extract-method only).

#[allow(unused_imports)]
use super::*;
use leleka_cuda_driver::MmqChunkActivation;

/// The weight cache and the MMQ workspace a resident layer batch projects its experts on.
struct MmqOwners<'a, 'ctx> {
    cache: &'a mut MoeWeightCache<'ctx>,
    workspace: &'a mut MmqWorkspace<'ctx>,
}

/// The sealed rows of one resident MMQ layer batch.
struct Resident<'a, 't, 'ctx> {
    txn: &'a QwenChunkTxn<'t, 'ctx>,
    context: &'ctx Context<'ctx>,
    binding: &'a ModelBinding,
    layer: LayerId,
    rows: &'a [ChunkFfnRow],
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_resident<'ctx>(
    txn: &QwenChunkTxn<'_, 'ctx>,
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    layer: LayerId,
    rows: &[ChunkFfnRow],
    cache: &mut MoeWeightCache<'ctx>,
    workspace: &mut MmqWorkspace<'ctx>,
    cancelled: &mut impl FnMut() -> bool,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
        super::super::prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
    >,
) -> Result<Vec<ExpertReady>> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let _owner_wall_scope =
        crate::qwen_forward::owner_wall_profile::Scope::begin(crate::qwen_forward::owner_wall_profile::Stage::Moe);
    let resident = Resident { txn, context, binding, layer, rows };
    resident.execute(
        cache,
        workspace,
        cancelled,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        native,
    )
}

fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut items = Vec::new();
    items.try_reserve_exact(count).map_err(|_| Error::InputAllocation)?;
    Ok(items)
}

impl<'ctx> Resident<'_, '_, 'ctx> {
    fn execute(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        workspace: &mut MmqWorkspace<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            super::super::prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        self.admit(cache)?;
        let failed = Rc::new(Cell::new(false));
        let scope = DownScope::new(self.context, Rc::clone(&failed));
        let result = self.run(
            &scope,
            MmqOwners { cache, workspace },
            cancelled,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native,
        );
        // Covers early setup/partial packet allocation failures as well as the
        // numerical body. Drop cleanup may set the shared flag while preserving a
        // non-transport primary; never lose that uncertain-free cache fence.
        if failed.get() || self.context.is_poisoned() {
            cache.note_transport_failure();
        }
        result
    }

    /// Workspace is ALREADY allocated/charged by the explicit cache factory.
    /// Account all simultaneous slot packets and unchanged shared activations;
    /// existing cache.room retains the independent 128MiB transient reserve.
    fn admit(&self, cache: &mut MoeWeightCache<'ctx>) -> Result<()> {
        cache.validate(self.binding, self.context)?;
        let extra = self
            .rows
            .len()
            .checked_mul(K * N * 4 + N * 4)
            .and_then(|v| v.checked_add(DEVICE_PEAK))
            .ok_or(Error::Overflow)?;
        self.reserve(cache, extra)?;
        let reserve = crate::qwen_forward::moe_weight_cache::WORKING_RESERVE;
        if self
            .context
            .allocated_bytes()
            .checked_add(extra)
            .and_then(|v| v.checked_add(reserve))
            .is_none_or(|v| v > self.context.budget_bytes())
        {
            #[cfg(test)]
            self.trace_guard_failure(extra)?;
            return Err(Error::InputAllocation);
        }
        Ok(())
    }

    fn reserve(&self, cache: &mut MoeWeightCache<'ctx>, extra: usize) -> Result<()> {
        #[cfg(test)]
        let allocated_before = self.context.allocated_bytes();
        #[cfg(test)]
        let first_row = self.txn.micro_row_index(0)?;
        cache.reserve_mmq_transient(self.binding, self.context, extra).inspect_err(|_error| {
            #[cfg(test)]
            self.trace_reserve_failure(first_row, allocated_before, extra, _error);
        })
    }

    #[cfg(test)]
    fn trace_reserve_failure(&self, first_row: usize, allocated_before: usize, extra: usize, _error: &Error) {
        eprintln!(
            "PUBLIC MMQ allocation stage=reserve-transient layer={} first={} rows={} allocated_before={} \
             allocated_after={} extra={} reserve={} budget={} error={_error:?}",
            self.layer.get(),
            first_row,
            self.rows.len(),
            allocated_before,
            self.context.allocated_bytes(),
            extra,
            crate::qwen_forward::moe_weight_cache::WORKING_RESERVE,
            self.context.budget_bytes()
        );
    }

    #[cfg(test)]
    fn trace_guard_failure(&self, extra: usize) -> Result<()> {
        eprintln!(
            "PUBLIC MMQ allocation stage=post-reservation-guard layer={} first={} rows={} allocated={} \
             extra={} reserve={} budget={}",
            self.layer.get(),
            self.txn.micro_row_index(0)?,
            self.rows.len(),
            self.context.allocated_bytes(),
            extra,
            crate::qwen_forward::moe_weight_cache::WORKING_RESERVE,
            self.context.budget_bytes()
        );
        Ok(())
    }

    fn run(
        &self,
        scope: &DownScope<'ctx>,
        owners: MmqOwners<'_, 'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            super::super::prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        let MmqOwners { cache, workspace } = owners;
        let (inputs, ids) = self.gather_rows()?;
        let groups = grouped_pairs(&ids)?;
        let mut packets = SlotPacks::new(self.sealed_layer(), self.rows, self.context, scope)?;
        let mut activations = reserved(self.rows.len())?;
        let operation = self.operate(
            scope,
            cache,
            workspace,
            cancelled,
            &groups,
            &inputs,
            &mut packets,
            &mut activations,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native,
        );
        scope.record(&operation);
        let cleanup = close_resident(packets, activations);
        operation.and_then(|values| cleanup.map(|()| values))
    }

    /// The sealed transaction, binding and layer the window rows are validated against.
    fn sealed_layer(&self) -> SealedLayer<'_, '_, 'ctx> {
        SealedLayer { txn: self.txn, binding: self.binding, layer: self.layer }
    }

    fn gather_rows(&self) -> Result<(Vec<f32>, Vec<[u32; K]>)> {
        let mut inputs = reserved(self.rows.len().checked_mul(N).ok_or(Error::Overflow)?)?;
        let mut ids = reserved(self.rows.len())?;
        for (index, row) in self.rows.iter().enumerate() {
            self.txn.validate_ffn_row(self.txn.micro_row_index(index)?, self.layer, row)?;
            inputs.extend_from_slice(row.row().read.ready().mixed());
            ids.push(std::array::from_fn(|slot| row.row().route.experts()[slot].get()));
        }
        Ok((inputs, ids))
    }

    #[allow(clippy::too_many_arguments)]
    fn operate(
        &self,
        scope: &DownScope<'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        workspace: &mut MmqWorkspace<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        groups: &[Vec<Pair>],
        inputs: &[f32],
        packets: &mut SlotPacks<'_, '_, 'ctx>,
        activations: &mut Vec<TransportBuffer<'ctx>>,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] mut native: Option<
            super::super::prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let original_prompt = native.is_some() && cache.has_original_prompt_mmq();
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let original_prompt = false;
        self.project_all(cache, workspace, cancelled, original_prompt, groups, inputs, packets)?;
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if let Some(finish) = native.as_mut() {
            return packets.finish_native_micro(cache, finish, cancelled);
        }
        self.finish_rows(scope, cache, cancelled, packets, activations)
    }

    /// Shared expert is unchanged native math. Its existing private scalar staging is retained, not advertised as
    /// device-resident.
    fn finish_rows(
        &self,
        scope: &DownScope<'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        packets: &SlotPacks<'_, '_, 'ctx>,
        activations: &mut Vec<TransportBuffer<'ctx>>,
    ) -> Result<Vec<ExpertReady>> {
        let mut outputs = reserved(self.rows.len())?;
        for (index, row) in self.rows.iter().enumerate() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            activations.push(scope.upload(row.row().read.ready().mixed())?);
            let activation = activations.last().ok_or(Error::IdentityMismatch)?.buffer()?;
            outputs.push(packets.finish_row(index, activation, cache, cancelled)?);
        }
        Ok(outputs)
    }

    #[allow(clippy::too_many_arguments)]
    fn project_all(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        workspace: &mut MmqWorkspace<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        original_prompt: bool,
        groups: &[Vec<Pair>],
        inputs: &[f32],
        packets: &mut SlotPacks<'_, '_, 'ctx>,
    ) -> Result<()> {
        let tokens = u32::try_from(self.rows.len()).map_err(|_| Error::Overflow)?;
        if self.project_adaptive(cache, workspace, cancelled, original_prompt, groups, inputs, packets)? {
            return Ok(());
        }
        let mut source = if original_prompt {
            workspace.prepare_original_gate_up_chunk(inputs, tokens)
        } else {
            workspace.prepare_gate_up_chunk(inputs, tokens)
        }
        .map_err(mmq_error)?;
        for (expert, pairs) in groups.iter().enumerate().filter(|(_, pairs)| !pairs.is_empty()) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            // finite group lease has expired after each call; the same workspace is reused.
            self.project_expert(cache, cancelled, original_prompt, &mut source, expert, pairs, packets)?;
        }
        Ok(())
    }

    /// The Strata adaptive producer handles the whole layer when selected; `true` means it did.
    #[allow(clippy::too_many_arguments)]
    fn project_adaptive(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        workspace: &mut MmqWorkspace<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        original_prompt: bool,
        groups: &[Vec<Pair>],
        inputs: &[f32],
        packets: &mut SlotPacks<'_, '_, 'ctx>,
    ) -> Result<bool> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if original_prompt && cache.uses_strata_adaptive_experts() {
            let (txn, context, binding, layer, rows) = (self.txn, self.context, self.binding, self.layer, self.rows);
            super::original_adaptive::execute_adaptive_groups(
                txn, context, binding, layer, rows, groups, cache, workspace, inputs, packets, cancelled,
            )?;
            return Ok(true);
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let _ = (cache, workspace, cancelled, original_prompt, groups, inputs, packets);
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn project_expert(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        original_prompt: bool,
        source: &mut MmqChunkActivation<'_, 'ctx>,
        expert: usize,
        pairs: &[Pair],
        packets: &mut SlotPacks<'_, '_, 'ctx>,
    ) -> Result<()> {
        let origin = packets.group(u32::try_from(expert).map_err(|_| Error::Overflow)?, pairs)?;
        let (first, row) = self.group_head(pairs)?;
        let indices = self.group_indices(row, first, pairs)?;
        let group = source.gather_gate_up(&indices).map_err(mmq_error)?;
        let selection = MoeExpertSelection::Routed { slot: first.slot };
        cache.with_mmq_triplet(self.binding, &row.row().weights, selection, original_prompt, |gate, up, down| {
            let hidden = group.gate_up(gate, up).map_err(mmq_error)?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let finite = hidden.down(down).map_err(mmq_error)?;
            if finite.tokens() as usize != pairs.len() {
                return Err(Error::IdentityMismatch);
            }
            let copy = |destinations: &mut [(u32, &mut DeviceBuffer<'ctx>, u32)]| {
                finite.copy_down_columns_to_slots(destinations).map_err(mmq_error)
            };
            packets.copy_group(&origin, copy, cancelled)
        })
    }

    /// The first pair of an expert group and its sealed row.
    fn group_head<'p>(&self, pairs: &'p [Pair]) -> Result<(&'p Pair, &ChunkFfnRow)> {
        let first = pairs.first().ok_or(Error::IdentityMismatch)?;
        Ok((first, self.rows.get(first.row).ok_or(Error::IdentityMismatch)?))
    }

    /// The sealed row indices of one expert group, after every pair matches the group's source descriptors.
    fn group_indices(&self, row: &ChunkFfnRow, first: &Pair, pairs: &[Pair]) -> Result<Vec<u32>> {
        let mut indices = reserved(pairs.len())?;
        for pair in pairs {
            self.txn.validate_ffn_row(self.txn.micro_row_index(pair.row)?, self.layer, &self.rows[pair.row])?;
            self.check_pair_keys(row, first, pair)?;
            indices.push(u32::try_from(pair.row).map_err(|_| Error::Overflow)?);
        }
        Ok(indices)
    }

    fn check_pair_keys(&self, row: &ChunkFfnRow, first: &Pair, pair: &Pair) -> Result<()> {
        for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
            let source = MoeExpertSelection::Routed { slot: first.slot };
            let actual = MoeExpertSelection::Routed { slot: pair.slot };
            let source_key =
                self.binding.moe_weight_descriptor(&row.row().weights, source, role).map_err(binding_error)?;
            let weights = &self.rows[pair.row].row().weights;
            let actual_key = self.binding.moe_weight_descriptor(weights, actual, role).map_err(binding_error)?;
            if source_key != actual_key {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
}

/// Close the packets, then every shared activation; the first failure is kept and everything is closed.
fn close_resident<'ctx>(packets: SlotPacks<'_, '_, 'ctx>, activations: Vec<TransportBuffer<'ctx>>) -> Result<()> {
    let mut cleanup = packets.close();
    for activation in activations {
        let next = activation.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    cleanup
}

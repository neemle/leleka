//! Genuine chunk FFN expert grouping: sorted expert lifetime, original slot combine.
//! Exact scalar Q8_1 arithmetic; this is not the tensorcore MMQ numerical profile.
use super::super::gr::{DetachedGrRead, GrStage};
use super::super::session::chunk::{ChunkFfnRow, QwenChunkTxn};
use super::*;
#[path = "moe_mmq_chunk.rs"]
mod resident;
#[path = "moe_mmq_slotpack.rs"]
mod resident_slotpack;
#[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
#[path="moe_prompt_finish.rs"]
mod prompt_finish;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_group_resident_queue.rs"]
mod resident_queue;
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_group_adaptive_packets.rs"]
mod adaptive_packets;

pub(in crate::qwen_forward) struct PreparedMoeRow {
    read: DetachedGrRead,
    route: RoutedExperts,
    weights: MoeExpertWeights,
}
impl PreparedMoeRow {
    pub(in crate::qwen_forward) fn validate(
        &self,
        binding: &BindingIdentity,
        token: super::super::contract::TokenId,
        position: super::super::contract::Position,
        layer: LayerId,
    ) -> Result<()> {
        self.read
            .ready()
            .validate_origin(binding, GrRole::Ffn(layer.get()))?;
        self.read
            .ready()
            .identity()
            .validate(token, position, layer)?;
        self.route.validate_binding(binding)?;
        self.route.validate_for(token, position, layer)?;
        if !self.weights.matches(binding, layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        validate_values(self.read.ready().mixed(), N)
    }
    pub(in crate::qwen_forward) fn into_read(self) -> DetachedGrRead {
        self.read
    }
}
impl MoeExpertStage {
    pub(in crate::qwen_forward) fn prepare_chunk_row(
        binding: &ModelBinding,
        layer: LayerId,
        read: super::super::gr::GrRead<'_, '_>,
        route: RoutedExperts,
        txn: &mut QwenStepTxn,
    ) -> Result<PreparedMoeRow> {
        let read = GrStage::detach_ffn(binding, read, txn)?;
        let ids = std::array::from_fn(|i| route.experts()[i].get());
        let weights = binding
            .moe_expert_weights(layer.get(), ids)
            .map_err(binding_error)?;
        let row = PreparedMoeRow {
            read,
            route,
            weights,
        };
        row.validate(&binding.identity(), txn.token(), txn.position(), layer)?;
        Ok(row)
    }
    /// The microbatch GR producer already completed this actual FFN row. Keep
    /// its owned read rather than issuing a second scalar GR computation.
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    pub(in crate::qwen_forward) fn prepare_chunk_row_detached(
        binding: &ModelBinding,
        layer: LayerId,
        read: DetachedGrRead,
        route: RoutedExperts,
        txn: &mut QwenStepTxn,
    ) -> Result<PreparedMoeRow> {
        GrStage::validate_detached_ffn(binding, layer, &read, txn)?;
        let ids = std::array::from_fn(|i| route.experts()[i].get());
        let weights = binding
            .moe_expert_weights(layer.get(), ids)
            .map_err(binding_error)?;
        let row = PreparedMoeRow { read, route, weights };
        row.validate(&binding.identity(), txn.token(), txn.position(), layer)?;
        Ok(row)
    }
    pub(in crate::qwen_forward) fn execute_chunk<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        rows: &[ChunkFfnRow],
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<ExpertReady>> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Moe,
        );
        if rows.len() != chunk.micro_len()? || !(1..=64).contains(&rows.len()) {
            return Err(Error::InvalidDimension);
        }
        for (i, row) in rows.iter().enumerate() {
            chunk.validate_ffn_row(chunk.micro_row_index(i)?, layer, row)?;
        }
        if use_direct_packets(cache) {
            return chunk.batch_outputs_ffn(layer, rows, |actual, context| {
                execute_bound(context, binding, rows, cache, cancelled, Some(actual),
                    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))] None)
            });
        }
        chunk.batch_outputs(|context| execute_bound(context, binding, rows, cache, cancelled, None,
            #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))] None))
    }
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    pub(in crate::qwen_forward) fn execute_chunk_native_prompt<'ctx>(
        binding:&ModelBinding, layer:LayerId, rows:&[ChunkFfnRow],
        chunk:&mut QwenChunkTxn<'_, 'ctx>, cache:&mut MoeWeightCache<'ctx>,
        cancelled:&mut impl FnMut()->bool,
        products:&mut super::super::moe_prefill_batch::MoeMicroProducts<'ctx>,
        dense:&super::super::dense_weight_cache::DenseWeightCache<'_>,
    )->Result<Vec<ExpertReady>> {
        if rows.len()!=chunk.micro_len()? || !(1..=64).contains(&rows.len())
            || !use_direct_packets(cache) {return Err(Error::IdentityMismatch);}
        for(index,row)in rows.iter().enumerate(){
            chunk.validate_ffn_row(chunk.micro_row_index(index)?,layer,row)?;
        }
        chunk.batch_outputs_ffn(layer,rows,|actual,context|{
            execute_bound(context,binding,rows,cache,cancelled,Some(actual),
                Some(prompt_finish::NativePromptFinish{products,dense}))
        })
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Pair {
    row: usize,
    slot: usize,
}
// Actual Strata counts/offsets algorithm, with per-row uniqueness and a checked
// inverse mapping. Private route producers are the only production input.
fn grouped_pairs(ids: &[[u32; K]]) -> Result<Vec<Vec<Pair>>> {
    if !(1..=64).contains(&ids.len()) {
        return Err(Error::InvalidDimension);
    }
    let mut groups = Vec::new();
    groups
        .try_reserve_exact(512)
        .map_err(|_| Error::InputAllocation)?;
    groups.resize_with(512, Vec::new);
    for (row, values) in ids.iter().enumerate() {
        let mut seen = [false; 512];
        for (slot, id) in values.iter().copied().enumerate() {
            let expert = usize::try_from(id).map_err(|_| Error::InvalidExpert)?;
            if expert >= 512 || seen[expert] {
                return Err(Error::InvalidExpert);
            }
            seen[expert] = true;
            groups[expert]
                .try_reserve(1)
                .map_err(|_| Error::InputAllocation)?;
            groups[expert].push(Pair { row, slot });
        }
    }
    Ok(groups)
}
fn execute_bound<'ctx>(
    context: &Context<'_>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    cache: &mut MoeWeightCache<'ctx>,
    cancelled: &mut impl FnMut() -> bool,
    actual: Option<&QwenChunkTxn<'_, 'ctx>>,
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    native:Option<prompt_finish::NativePromptFinish<'_, 'ctx, '_>>,
) -> Result<Vec<ExpertReady>> {
    // The same binding/pointer validation returns the stable actor Context.
    // This keeps a finite-guard loan independent of the immutable matrix loan.
    let context = cache.mmq_context(binding, context)?;
    // Only validated GU21/23 rows under the explicit integer hint reserve room
    // before original admission. Default/T1/GU18/GU22 retain the old body.
    let extended_group = rows.len() > 1
        && cache.requires_iq3_mmq_admission()
        && matches!(
            rows[0]
                .row()
                .weights
                .kind(MoeExpertSelection::Routed { slot: 0 }, MoeMatrixRole::Gate)
                .map_err(binding_error)?,
            MoeMatrixKind::Iq3S | MoeMatrixKind::RoutedIq4Xs
        );
    if extended_group || use_direct_packets(cache) {
        let transient = rows
            .len()
            .checked_mul(K * N * 4 + 10240 + 2884 + 3 * FF * 4 + N * 4 + 720)
            .and_then(|v| v.checked_add(DEVICE_PEAK))
            .ok_or(Error::Overflow)?;
        cache.reserve_mmq_transient(binding, context, transient)?;
    }
    // Includes all simultaneously retained original Down outputs, activations,
    // Q8 owners, one full expert group and one ordered packed destination.
    admit_budget(context.allocated_bytes(), context.budget_bytes())?;
    let extra = rows
        .len()
        .checked_mul(K * N * 4 + 10240 + 2884 + 3 * FF * 4 + N * 4 + 720)
        .and_then(|v| v.checked_add(DEVICE_PEAK))
        .ok_or(Error::Overflow)?;
    if context
        .allocated_bytes()
        .checked_add(extra)
        .is_none_or(|v| v > context.budget_bytes())
    {
        return Err(Error::Unsupported(Stage::MoeExpert));
    }
    let kind = rows[0]
        .row()
        .weights
        .kind(MoeExpertSelection::Routed { slot: 0 }, MoeMatrixRole::Gate)
        .map_err(binding_error)?;
    let grouped = matches!(kind, MoeMatrixKind::Iq3Xxs | MoeMatrixKind::Iq2S) || extended_group;
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    let grouped = grouped || cache.uses_strata_adaptive_experts();
    for row in rows {
        for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up] {
            if row
                .row()
                .weights
                .kind(MoeExpertSelection::Routed { slot: 0 }, role)
                .map_err(binding_error)?
                != kind
            {
                return Err(Error::IdentityMismatch);
            }
        }
        if !matches!(
            row.row()
                .weights
                .kind(MoeExpertSelection::Routed { slot: 0 }, MoeMatrixRole::Down)
                .map_err(binding_error)?,
            MoeMatrixKind::RoutedIq4Nl | MoeMatrixKind::Q2_0
        ) {
            return Err(Error::Unsupported(Stage::MoeExpert));
        }
    }
    let failed = Rc::new(Cell::new(false));
    let scope = DownScope::new(context, Rc::clone(&failed));
    let scope = if use_direct_packets(cache) {
        scope.with_routed_finite(cache.routed_finite_owner(binding, context)?)?
            .with_routed_workspace(cache.routed_workspace_owner(binding, context)?)?
    } else { scope };
    let mut activations = Vec::new();
    activations
        .try_reserve_exact(rows.len())
        .map_err(|_| Error::InputAllocation)?;
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(rows.len())
        .map_err(|_| Error::InputAllocation)?;
    let upload_result = (|| {
        for row in rows {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            activations.push(scope.upload(row.row().read.ready().mixed())?);
        }
        Ok(())
    })();
    let mut admission = upload_result;
    if admission.is_ok() {
        for activation in &activations {
            if cancelled() {
                admission = Err(Error::Unsupported(Stage::Executor));
                break;
            }
            let next = activation.buffer().and_then(|buffer| {
                context
                    .prepare_routed_gate_up_q8(buffer)
                    .map_err(driver_error)
            });
            match next {
                Ok(owner) => prepared.push(owner),
                Err(error) => {
                    admission = Err(error);
                    break;
                }
            }
        }
    }
    let result = admission.and_then(|()| {
        if !grouped {
            #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
            if native.is_some() {return Err(Error::IdentityMismatch);}
            let mut outputs = Vec::new();
            outputs
                .try_reserve_exact(rows.len())
                .map_err(|_| Error::InputAllocation)?;
            for (i, row) in rows.iter().enumerate() {
                if cancelled() {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                let row = row.row();
                let values = execute_cuda_cached(
                    context,
                    binding,
                    &row.weights,
                    activations[i].buffer()?,
                    &row.route,
                    cache,
                    Some(&prepared[i]),
                )?;
                outputs.push(ExpertReady::from_completed(
                    binding.identity(),
                    row.route.identity(),
                    values,
                )?);
            }
            return Ok(outputs);
        }
        let mut ids = Vec::new();
        ids.try_reserve_exact(rows.len())
            .map_err(|_| Error::InputAllocation)?;
        for row in rows {
            ids.push(std::array::from_fn(|i| row.row().route.experts()[i].get()));
        }
        let groups = grouped_pairs(&ids)?;
        let mut origins = Vec::new();
        origins
            .try_reserve_exact(rows.len())
            .map_err(|_| Error::InputAllocation)?;
        for row in rows {
            origins.push(Rc::new(DownOrigin {
                binding: binding.identity(),
                identity: row.row().route.identity(),
            }));
        }
        if use_direct_packets(cache) {
            return execute_direct_packets(context, binding, rows, &groups, cache,
                &prepared, &activations, &scope, &origins, cancelled,
                actual.ok_or(Error::IdentityMismatch)?,
                #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))] native);
        }
        let mut down = Vec::new();
        down.try_reserve_exact(rows.len())
            .map_err(|_| Error::InputAllocation)?;
        down.resize_with(rows.len(), || std::array::from_fn::<_, K, _>(|_| None));
        let operation = (|| {
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            if cache.uses_strata_adaptive_experts() {
                adaptive::project_adaptive_groups(context, binding, rows, &groups, cache, &prepared,
                    &scope, &origins, &mut down, cancelled, actual)?;
            }
            let adaptive_done = uses_adaptive(cache);
            for pairs in groups.iter().filter(|group| !group.is_empty() && !adaptive_done) {
                if cancelled() {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                project_group(
                    context, binding, rows, pairs, cache, &prepared, &scope, &origins, &mut down,
                    cancelled,
                )?;
            }
            let mut outputs = Vec::new();
            outputs
                .try_reserve_exact(rows.len())
                .map_err(|_| Error::InputAllocation)?;
            // Sorting compute by expert never changes the original slot 0..9
            // order of the exact f64 combine kernel.
            for (i, row) in rows.iter().enumerate() {
                if cancelled() {
                    return Err(Error::Unsupported(Stage::Executor));
                }
                let row = row.row();
                let mut packed = PackedDown::new(&scope)?;
                let output = (|| {
                    for (slot, cell) in down[i].iter_mut().enumerate() {
                        let actual = cell.take().ok_or(Error::IdentityMismatch)?;
                        packed.pack(
                            &scope,
                            actual.take(
                                &origins[i],
                                binding,
                                row.route.identity(),
                                MoeExpertSelection::Routed { slot },
                            )?,
                        )?;
                    }
                    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    packed.with_completed(&scope, |packet| direct_gpu::observe_packet(packet))?;
                    finish_shared(
                        context,
                        binding,
                        row,
                        activations[i].buffer()?,
                        cache,
                        &scope,
                        &origins[i],
                        &packed,
                    )
                })();
                let close = packed.close();
                let values = output?;
                close?;
                outputs.push(ExpertReady::from_completed(
                    binding.identity(),
                    row.route.identity(),
                    values,
                )?);
            }
            Ok(outputs)
        })();
        let mut close = Ok(());
        for actual in down.into_iter().flatten().flatten() {
            let next = actual.output.close();
            if close.is_ok() {
                close = next;
            }
        }
        operation.and_then(|values| close.map(|()| values))
    });
    scope.record(&result);
    let mut cleanup = Ok(());
    for owner in prepared {
        let next = owner.close().map_err(driver_error);
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    for owner in activations {
        let next = owner.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    if failed.get() || cleanup.is_err() {
        cache.note_transport_failure();
    }
    result.and_then(|values| cleanup.map(|()| values))
}
#[allow(clippy::too_many_arguments)]
fn project_group<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    down: &mut [[Option<ActualDown<'ctx>>; K]],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    let first = pairs[0];
    let weights = &rows[first.row].row().weights;
    let selection = MoeExpertSelection::Routed { slot: first.slot };
    // All three native matrix descriptors must match before a cache mutation.
    for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
        let original = binding
            .moe_weight_descriptor(weights, selection, role)
            .map_err(binding_error)?;
        for pair in pairs {
            let other = binding
                .moe_weight_descriptor(
                    &rows[pair.row].row().weights,
                    MoeExpertSelection::Routed { slot: pair.slot },
                    role,
                )
                .map_err(binding_error)?;
            if original != other {
                return Err(Error::IdentityMismatch);
            }
        }
    }
    let mut gate = None;
    let mut up = None;
    let mut hidden = None;
    let operation = (|| {
        let mut refs = Vec::new();
        refs.try_reserve_exact(pairs.len())
            .map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            refs.push(&prepared[pair.row]);
        }
        for (role, output) in [
            (MoeMatrixRole::Gate, &mut gate),
            (MoeMatrixRole::Up, &mut up),
        ] {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let format = match weights.kind(selection, role).map_err(binding_error)? {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            *output = Some(scope.allocate(pairs.len() * FF * 4)?);
            let grouped = output.as_mut().ok_or(Error::IdentityMismatch)?;
            let adaptive_workspace = uses_adaptive(cache) && use_direct_packets(cache);
            let matrix = cache.matrix(binding, weights, selection, role)?;
            if adaptive_workspace {
                // Reuse the already charged actor workspace at the original
                // role boundary; the actual matrix loan stays alive through
                // this complete projection. Gate and Up remain separate calls.
                scope.with_workspace(|workspace| {
                    match matrix {
                        CachedMoeMatrix::Raw(raw) => workspace.project_gate_up_columns(
                            raw,
                            &refs,
                            grouped.buffer_mut()?,
                            format,
                        ),
                        CachedMoeMatrix::Dual(actual, owner) => {
                            if dual_routed_format(actual) != format {
                                return Err(Error::IdentityMismatch);
                            }
                            owner.native_gate_up_columns_in(workspace, &refs, grouped.buffer_mut()?)
                        }
                    }
                    .map_err(driver_error)
                })?;
            } else {
            match matrix {
                CachedMoeMatrix::Raw(raw) => context.project_routed_gate_up_columns(
                    raw,
                    &refs,
                    grouped.buffer_mut()?,
                    format,
                ),
                CachedMoeMatrix::Dual(actual, owner) => {
                    if dual_routed_format(actual) != format {
                        return Err(Error::IdentityMismatch);
                    }
                    owner.native_gate_up_columns(&refs, grouped.buffer_mut()?)
                }
            }
            .map_err(driver_error)?;
            }
            // Preserve the original finite Gate then Up stage boundary. No
            // per-column transfer or ownership reconstruction occurs here.
            if uses_adaptive(cache) {
                scope.finite_stage(grouped.buffer()?, if role == MoeMatrixRole::Gate {
                    leleka_cuda_driver::RoutedFiniteStage::Gate
                } else { leleka_cuda_driver::RoutedFiniteStage::Up }, pairs.len())?;
            } else { download_f32(grouped.buffer()?, pairs.len() * FF)?; }
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        hidden = Some(scope.allocate(pairs.len() * FF * 4)?);
        context
            .moe_swiglu_columns(
                gate.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                up.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                hidden
                    .as_mut()
                    .ok_or(Error::IdentityMismatch)?
                    .buffer_mut()?,
                pairs.len(),
            )
            .map_err(driver_error)?;
        let hidden_values = if uses_adaptive(cache) {
            scope.finite_stage(hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                leleka_cuda_driver::RoutedFiniteStage::Hidden, pairs.len())?;
            None
        } else { Some(download_f32(hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?, pairs.len() * FF)?) };
        let kind = weights
            .kind(selection, MoeMatrixRole::Down)
            .map_err(binding_error)?;
        let format = match kind {
            MoeMatrixKind::RoutedIq4Nl => RoutedFormat::IQ4_NL,
            MoeMatrixKind::Q2_0 => RoutedFormat::Q2_0,
            _ => return Err(Error::Unsupported(Stage::MoeExpert)),
        };
        let mut selections = Vec::new();
        selections
            .try_reserve_exact(pairs.len())
            .map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            if down[pair.row][pair.slot].is_some() {
                return Err(Error::IdentityMismatch);
            }
            selections.push(DownSelection::Routed(pair.slot));
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let adaptive_workspace = uses_adaptive(cache) && use_direct_packets(cache);
        let matrix = cache.matrix(binding, weights, selection, MoeMatrixRole::Down)?;
        let outputs = scope.project_columns(
            &selections,
            |out, cancel| {
                let input = hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?;
                if adaptive_workspace {
                    return scope.with_workspace(|workspace| {
                        let result = match matrix {
                            CachedMoeMatrix::Raw(raw) => workspace.project_down_columns(
                                raw, input, out, pairs.len(), format,
                            ),
                            CachedMoeMatrix::Dual(actual, owner) => {
                                if dual_routed_format(actual) != format {
                                    return Err(Error::IdentityMismatch);
                                }
                                owner.native_down_columns_in(
                                    workspace,
                                    input,
                                    u32::try_from(pairs.len()).map_err(|_| Error::Overflow)?,
                                    out,
                                )
                            }
                        };
                        match result {
                            Ok(()) => Ok(()),
                            // A drained numerical refusal releases the exclusive
                            // workspace loan after the same ascending-row replay.
                            Err(DriverError::InvalidQ8Activation) => {
                                let actual_values = match &hidden_values {
                                    Some(values) => values.clone(),
                                    None => download_f32(input, pairs.len() * FF)?,
                                };
                                ordered_down_refusal(context, kind, matrix, &actual_values, &selections, scope, cancel)
                            }
                            Err(error) => Err(driver_error(error)),
                        }
                    });
                }
                let result = match matrix {
                    CachedMoeMatrix::Raw(raw) => {
                        context.project_routed_down_columns(raw, input, out, pairs.len(), format)
                    }
                    CachedMoeMatrix::Dual(actual, owner) => {
                        if dual_routed_format(actual) != format {
                            return Err(Error::IdentityMismatch);
                        }
                        owner.native_down_columns(
                            input,
                            u32::try_from(pairs.len()).map_err(|_| Error::Overflow)?,
                            out,
                        )
                    }
                };
                match result {
                    Ok(()) => Ok(()),
                    // A later column's quantizer refusal must not overtake an
                    // earlier column's original Down NonFinite. No grouped
                    // projection ran and these private outputs are discarded.
                    // Replay only this numerical refusal in original row order
                    // using the exact finite hidden values already read back.
                    Err(DriverError::InvalidQ8Activation) => {
                        let actual_values = match &hidden_values {
                            Some(values) => values.clone(),
                            None => download_f32(input, pairs.len() * FF)?,
                        };
                        ordered_down_refusal(context, kind, matrix, &actual_values, &selections, scope, cancel)
                    },
                    Err(error) => Err(driver_error(error)),
                }
            },
            cancelled,
        )?;
        if outputs.len() != pairs.len() {
            return Err(Error::IdentityMismatch);
        }
        for (output, pair) in outputs.into_iter().zip(pairs) {
            down[pair.row][pair.slot] = Some(ActualDown {
                origin: Rc::clone(&origins[pair.row]),
                selection: MoeExpertSelection::Routed { slot: pair.slot },
                output,
            });
        }
        Ok(())
    })();
    scope.record(&operation);
    let mut cleanup = Ok(());
    for owner in hidden.into_iter().chain(up).chain(gate) {
        let next = owner.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    operation.and(cleanup)
}
#[allow(clippy::too_many_arguments)]
fn project_group_direct<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
) -> Result<()> {
    validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
    let first = pairs[0];
    let weights = &rows[first.row].row().weights;
    let selection = MoeExpertSelection::Routed { slot: first.slot };
    // All three native matrix descriptors must match before a cache mutation.
    for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
        let original = binding
            .moe_weight_descriptor(weights, selection, role)
            .map_err(binding_error)?;
        for pair in pairs {
            let other = binding
                .moe_weight_descriptor(
                    &rows[pair.row].row().weights,
                    MoeExpertSelection::Routed { slot: pair.slot },
                    role,
                )
                .map_err(binding_error)?;
            if original != other {
                return Err(Error::IdentityMismatch);
            }
        }
    }
    let mut gate = None;
    let mut up = None;
    let mut hidden = None;
    let operation = (|| {
        let mut refs = Vec::new();
        refs.try_reserve_exact(pairs.len())
            .map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            refs.push(&prepared[pair.row]);
        }
        for (role, output) in [
            (MoeMatrixRole::Gate, &mut gate),
            (MoeMatrixRole::Up, &mut up),
        ] {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let format = match weights.kind(selection, role).map_err(binding_error)? {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            *output = Some(scope.allocate(pairs.len() * FF * 4)?);
            let grouped = output.as_mut().ok_or(Error::IdentityMismatch)?;
            let matrix = cache.matrix(binding, weights, selection, role)?;
            match matrix {
                CachedMoeMatrix::Raw(raw) => context.project_routed_gate_up_columns(
                    raw,
                    &refs,
                    grouped.buffer_mut()?,
                    format,
                ),
                CachedMoeMatrix::Dual(actual, owner) => {
                    if dual_routed_format(actual) != format {
                        return Err(Error::IdentityMismatch);
                    }
                    owner.native_gate_up_columns(&refs, grouped.buffer_mut()?)
                }
            }
            .map_err(driver_error)?;
            // Preserve the original finite Gate then Up stage boundary. No
            // per-column transfer or ownership reconstruction occurs here.
            download_f32(grouped.buffer()?, pairs.len() * FF)?;
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        hidden = Some(scope.allocate(pairs.len() * FF * 4)?);
        context
            .moe_swiglu_columns(
                gate.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                up.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                hidden
                    .as_mut()
                    .ok_or(Error::IdentityMismatch)?
                    .buffer_mut()?,
                pairs.len(),
            )
            .map_err(driver_error)?;
        let hidden_values = download_f32(
            hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            pairs.len() * FF,
        )?;
        let kind = weights
            .kind(selection, MoeMatrixRole::Down)
            .map_err(binding_error)?;
        let format = match kind {
            MoeMatrixKind::RoutedIq4Nl => RoutedFormat::IQ4_NL,
            MoeMatrixKind::Q2_0 => RoutedFormat::Q2_0,
            _ => return Err(Error::Unsupported(Stage::MoeExpert)),
        };
        let mut selections = Vec::new();
        selections
            .try_reserve_exact(pairs.len())
            .map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            packets[pair.row].validate(&origins[pair.row], binding,
                rows[pair.row].row().route.identity())?;
            selections.push(DownSelection::Routed(pair.slot));
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let matrix = cache.matrix(binding, weights, selection, MoeMatrixRole::Down)?;
        scope.project_columns_direct(
            &selections,
            |out, cancel| {
                let input = hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?;
                let result = match matrix {
                    CachedMoeMatrix::Raw(raw) => {
                        context.project_routed_down_columns(raw, input, out, pairs.len(), format)
                    }
                    CachedMoeMatrix::Dual(actual, owner) => {
                        if dual_routed_format(actual) != format {
                            return Err(Error::IdentityMismatch);
                        }
                        owner.native_down_columns(
                            input,
                            u32::try_from(pairs.len()).map_err(|_| Error::Overflow)?,
                            out,
                        )
                    }
                };
                match result {
                    Ok(()) => Ok(()),
                    // A later column's quantizer refusal must not overtake an
                    // earlier column's original Down NonFinite. No grouped
                    // projection ran and these private outputs are discarded.
                    // Replay only this numerical refusal in original row order
                    // using the exact finite hidden values already read back.
                    Err(DriverError::InvalidQ8Activation) => ordered_down_refusal(
                        context,
                        kind,
                        matrix,
                        &hidden_values,
                        &selections,
                        scope,
                        cancel,
                    ),
                    Err(error) => Err(driver_error(error)),
                }
            },
            |source, cancel| {
                // Private grouping has one pair per actual row, in ascending
                // row order. Validate all row origins before mutable loans.
                validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
                let mut targets = Vec::new();
                targets.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
                let mut next = 0;
                for (row, packet) in packets.iter_mut().enumerate() {
                    if next < pairs.len() && pairs[next].row == row {
                        targets.push((&mut packet.packet, pairs[next].slot));
                        next += 1;
                    }
                }
                if next != pairs.len() { return Err(Error::IdentityMismatch); }
                super::moe_down::ResidentPackedDown::copy_group_with(scope, &mut targets, |copies| {
                    context.copy_routed_down_columns_to_slots(source, pairs.len(), copies)
                        .map_err(driver_error)?;
                    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                    direct_gpu::copy_completed();
                    if cancel() { return Err(Error::Unsupported(Stage::Executor)); }
                    // Actual immutable row/binding/selection remains current
                    // after completion, before any coverage is published.
                    for pair in pairs {
                        actual.validate_ffn_row(actual.micro_row_index(pair.row)?,
                            rows[pair.row].row().route.identity().layer(), &rows[pair.row])?;
                        let row = rows[pair.row].row();
                        let id = row.route.identity();
                        row.validate(&binding.identity(), id.token(), id.position(), id.layer())?;
                        if !origins[pair.row].binding.matches(&binding.identity())
                            || origins[pair.row].identity != id {
                            return Err(Error::IdentityMismatch);
                        }
                    }
                    Ok(())
                })
            },
            cancelled,
        )?;
        Ok(())
    })();
    scope.record(&operation);
    let mut cleanup = Ok(());
    for owner in hidden.into_iter().chain(up).chain(gate) {
        let next = owner.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    operation.and(cleanup)
}
#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn project_group_source_fenced<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
) -> Result<()> {
    validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
    cache.validate(binding, context)?;
    if !cache.uses_direct_native_down_packets() {
        return Err(Error::IdentityMismatch);
    }
    let mut members = Vec::new();
    members
        .try_reserve_exact(pairs.len())
        .map_err(|_| Error::InputAllocation)?;
    for pair in pairs {
        members.push((&rows[pair.row].row().weights, pair.slot));
    }
    // The source callback keeps the actual artifact RefMut for all descriptor
    // and cold-read consumers. Its mapped-error bridge preserves runtime
    // primary failures while still attempting the mandatory source finish.
    let operation = binding.with_moe_routed_source(&members, binding_error, |source| {
        project_group_source_consumers(
            context, binding, rows, pairs, cache, prepared, scope, origins, packets, cancelled,
            actual, source,
        )
    });
    // Recheck the real cache after the matrix loan and source loan have ended.
    // Private packets still belong to execute_direct_packets on any failure.
    let health_check = cache.validate(binding, context);
    operation.and(health_check)
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn project_group_source_consumers<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
    source: &mut crate::model_binding::qwen4exp_input::MoeRoutedSourceScope<'_, '_>,
) -> Result<()> {
    validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
    let first = pairs[0];
    let weights = &rows[first.row].row().weights;
    let selection = MoeExpertSelection::Routed { slot: first.slot };
    source.validate_binding(binding).map_err(binding_error)?;
    // Fixed actual group member descriptors retain every original geometry,
    // role and same-expert check without another zero-byte fstat per member.
    for role in [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down] {
        let original = source.descriptor(0, role).map_err(binding_error)?;
        for member in 0..pairs.len() {
            if source.descriptor(member, role).map_err(binding_error)? != original {
                return Err(Error::IdentityMismatch);
            }
        }
    }
    let mut gate = None;
    let mut up = None;
    let mut hidden = None;
    let operation = (|| {
        let mut refs = Vec::new();
        refs.try_reserve_exact(pairs.len())
            .map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            refs.push(&prepared[pair.row]);
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let format = match weights
            .kind(selection, MoeMatrixRole::Gate)
            .map_err(binding_error)?
        {
            MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
            MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
            MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
            MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
            _ => return Err(Error::Unsupported(Stage::MoeExpert)),
        };
        gate = Some(scope.allocate(pairs.len() * FF * 4)?);
        let grouped = gate.as_mut().ok_or(Error::IdentityMismatch)?;
        scope.with_workspace(|workspace| {
            // Infallible transport loan: Gate's original admission above stays
            // first. This exact prepared list remains borrowed through Up.
            let mut columns = workspace.begin_columns(&refs);
            cache.with_matrix_routed_source(binding, source, 0, MoeMatrixRole::Gate, |matrix, _, _| {
                match matrix {
                    CachedMoeMatrix::Raw(raw) => columns.project_gate_up(
                        raw,
                        grouped.buffer_mut()?,
                        format,
                    ),
                    CachedMoeMatrix::Dual(actual, owner) => {
                        if dual_routed_format(actual) != format {
                            return Err(Error::IdentityMismatch);
                        }
                        owner.native_gate_up_columns_loan(&mut columns, grouped.buffer_mut()?)
                    }
                }
                .map_err(driver_error)?;
                // Same full Gate completion precedes every Up operation.
                scope.finite_stage(
                    grouped.buffer()?,
                    leleka_cuda_driver::RoutedFiniteStage::Gate,
                    pairs.len(),
                )?;
                Ok(())
            })?;
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let format = match weights
                .kind(selection, MoeMatrixRole::Up)
                .map_err(binding_error)?
            {
                MoeMatrixKind::Iq3Xxs => RoutedFormat::IQ3_XXS,
                MoeMatrixKind::Iq2S => RoutedFormat::IQ2_S,
                MoeMatrixKind::Iq3S => RoutedFormat::IQ3_S,
                MoeMatrixKind::RoutedIq4Xs => RoutedFormat::IQ4_XS,
                _ => return Err(Error::Unsupported(Stage::MoeExpert)),
            };
            up = Some(scope.allocate(pairs.len() * FF * 4)?);
            let grouped = up.as_mut().ok_or(Error::IdentityMismatch)?;
            cache.with_matrix_routed_source(binding, source, 0, MoeMatrixRole::Up, |matrix, _, _| {
                match matrix {
                    CachedMoeMatrix::Raw(raw) => columns.project_gate_up(
                        raw,
                        grouped.buffer_mut()?,
                        format,
                    ),
                    CachedMoeMatrix::Dual(actual, owner) => {
                        if dual_routed_format(actual) != format {
                            return Err(Error::IdentityMismatch);
                        }
                        owner.native_gate_up_columns_loan(&mut columns, grouped.buffer_mut()?)
                    }
                }
                .map_err(driver_error)?;
                // Same full Up completion precedes SwiGLU and Down reuse.
                scope.finite_stage(
                    grouped.buffer()?,
                    leleka_cuda_driver::RoutedFiniteStage::Up,
                    pairs.len(),
                )?;
                Ok(())
            })?;
            Ok(())
        })?;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        hidden = Some(scope.allocate(pairs.len() * FF * 4)?);
        context
            .moe_swiglu_columns(
                gate.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                up.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
                hidden
                    .as_mut()
                    .ok_or(Error::IdentityMismatch)?
                    .buffer_mut()?,
                pairs.len(),
            )
            .map_err(driver_error)?;
        scope.finite_stage(
            hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?,
            leleka_cuda_driver::RoutedFiniteStage::Hidden,
            pairs.len(),
        )?;
        let kind = weights
            .kind(selection, MoeMatrixRole::Down)
            .map_err(binding_error)?;
        let format = match kind {
            MoeMatrixKind::RoutedIq4Nl => RoutedFormat::IQ4_NL,
            MoeMatrixKind::Q2_0 => RoutedFormat::Q2_0,
            _ => return Err(Error::Unsupported(Stage::MoeExpert)),
        };
        let mut selections = Vec::new();
        selections
            .try_reserve_exact(pairs.len())
            .map_err(|_| Error::InputAllocation)?;
        for pair in pairs {
            packets[pair.row].validate(
                &origins[pair.row],
                binding,
                rows[pair.row].row().route.identity(),
            )?;
            selections.push(DownSelection::Routed(pair.slot));
        }
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        scope.with_workspace(|workspace| {
            cache.with_matrix_routed_source(
                binding,
                source,
                0,
                MoeMatrixRole::Down,
                |matrix, health, source| {
                    scope.project_columns_direct(
                        &selections,
                        |out, cancel| {
                            let input = hidden.as_ref().ok_or(Error::IdentityMismatch)?.buffer()?;
                            let result = match matrix {
                                CachedMoeMatrix::Raw(raw) => workspace.project_down_columns(
                                    raw,
                                    input,
                                    out,
                                    pairs.len(),
                                    format,
                                ),
                                CachedMoeMatrix::Dual(actual, owner) => {
                                    if dual_routed_format(actual) != format {
                                        return Err(Error::IdentityMismatch);
                                    }
                                    owner.native_down_columns_in(
                                        workspace,
                                        input,
                                        u32::try_from(pairs.len()).map_err(|_| Error::Overflow)?,
                                        out,
                                    )
                                }
                            };
                            match result {
                                Ok(()) => Ok(()),
                                // A later column's quantizer refusal must not overtake an
                                // earlier column's original Down NonFinite. No grouped
                                // projection ran and these private outputs are discarded.
                                // Only this numerical refusal needs host values. The
                                // unchanged full Hidden download observes the same alive
                                // allocation, then original ascending-row arbitration runs.
                                Err(DriverError::InvalidQ8Activation) => {
                                    let hidden_values = download_f32(input, pairs.len() * FF)?;
                                    ordered_down_refusal(context, kind, matrix, &hidden_values,
                                        &selections, scope, cancel)
                                },
                                Err(error) => Err(driver_error(error)),
                            }
                        },
                        |down_source, cancel| {
                            // Private grouping has one pair per actual row, in ascending
                            // row order. Validate all row origins before mutable loans.
                            validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
                            let mut targets = Vec::new();
                            targets
                                .try_reserve_exact(pairs.len())
                                .map_err(|_| Error::InputAllocation)?;
                            let mut next = 0;
                            for (row, packet) in packets.iter_mut().enumerate() {
                                if next < pairs.len() && pairs[next].row == row {
                                    targets.push((&mut packet.packet, pairs[next].slot));
                                    next += 1;
                                }
                            }
                            if next != pairs.len() {
                                return Err(Error::IdentityMismatch);
                            }
                            super::moe_down::ResidentPackedDown::copy_group_with(
                                scope,
                                &mut targets,
                                |copies| {
                                    context
                                        .copy_routed_down_columns_to_slots(
                                            down_source,
                                            pairs.len(),
                                            copies,
                                        )
                                        .map_err(driver_error)?;
                                    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                                    direct_gpu::copy_completed();
                                    if cancel() {
                                        return Err(Error::Unsupported(Stage::Executor));
                                    }
                                    // End the actual opened-FD scope after the final private
                                    // consumer, before any packet coverage or group acceptance.
                                    // Failure discards all copied private packets.
                                    source.finish().map_err(binding_error)?;
                                    health.validate(binding, context)?;
                                    // Actual immutable row/binding/selection remains current
                                    // after successful source finish, before coverage publish.
                                    for pair in pairs {
                                        actual.validate_ffn_row(
                                            actual.micro_row_index(pair.row)?,
                                            rows[pair.row].row().route.identity().layer(),
                                            &rows[pair.row],
                                        )?;
                                        let row = rows[pair.row].row();
                                        let id = row.route.identity();
                                        row.validate(
                                            &binding.identity(),
                                            id.token(),
                                            id.position(),
                                            id.layer(),
                                        )?;
                                        if !origins[pair.row].binding.matches(&binding.identity())
                                            || origins[pair.row].identity != id
                                        {
                                            return Err(Error::IdentityMismatch);
                                        }
                                    }
                                    Ok(())
                                },
                            )
                        },
                        cancelled,
                    )
                },
            )
        })?;
        Ok(())
    })();
    scope.record(&operation);
    let mut cleanup = Ok(());
    for owner in hidden.into_iter().chain(up).chain(gate) {
        let next = owner.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    operation.and(cleanup)
}

fn ordered_down_refusal(
    context: &Context<'_>,
    kind: MoeMatrixKind,
    matrix: CachedMoeMatrix<'_, '_>,
    hidden: &[f32],
    selections: &[DownSelection],
    scope: &DownScope<'_>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    if hidden.len() != selections.len() * FF {
        return Err(Error::IdentityMismatch);
    }
    for (values, selection) in hidden.as_chunks::<FF>().0.iter().zip(selections) {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let activation = scope.upload(values)?;
        let result = scope.project(*selection, |out| {
            launch_cached_projection(context, kind, matrix, activation.buffer()?, out, N, FF)
        });
        let close_activation = activation.close();
        match result {
            Err(primary) => {
                let _ = close_activation;
                return Err(primary);
            }
            Ok(actual) => {
                let close_output = actual.close();
                close_activation?;
                close_output?;
            }
        }
    }
    // A native failing status with every scalar column valid is an internal
    // inconsistency, never permission to publish candidate output.
    Err(Error::CudaExecution)
}
fn use_direct_packets(cache: &MoeWeightCache<'_>) -> bool {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    {
        if crate::qwen_forward::oracle_capture::enabled()
            || crate::qwen_forward::layer0_mmq_observation::enabled()
        { return false; }
        direct_gpu::policy(cache.uses_direct_native_down_packets())
    }
    #[cfg(not(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
    cache.uses_direct_native_down_packets()
}
fn validate_packet_pairs(
    actual: &QwenChunkTxn<'_, '_>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    pairs: &[Pair],
    origins: &[Rc<DownOrigin>],
    packets: &[ActualSlotPacket<'_>],
) -> Result<()> {
    if !(1..=64).contains(&pairs.len()) || packets.len() != rows.len()
        || origins.len() != rows.len()
        || pairs.windows(2).any(|p| p[0].row >= p[1].row)
    { return Err(Error::IdentityMismatch); }
    for pair in pairs {
        if pair.row >= rows.len() || pair.slot >= K { return Err(Error::IdentityMismatch); }
        let row = rows[pair.row].row();
        let identity = row.route.identity();
        actual.validate_ffn_row(actual.micro_row_index(pair.row)?, identity.layer(), &rows[pair.row])?;
        row.validate(&binding.identity(), identity.token(), identity.position(), identity.layer())?;
        packets[pair.row].validate(&origins[pair.row], binding, identity)?;
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn execute_direct_packets<'ctx>(
    context: &'ctx Context<'ctx>, binding: &ModelBinding, rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>], cache: &mut MoeWeightCache<'ctx>,
    prepared: &[RoutedGateUpQ8<'_>], activations: &[TransportBuffer<'ctx>],
    scope: &DownScope<'ctx>, origins: &[Rc<DownOrigin>],
    cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, 'ctx>,
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    mut native:Option<prompt_finish::NativePromptFinish<'_, 'ctx, '_>>,
) -> Result<Vec<ExpertReady>> {
    let mut packets = Vec::new();
    packets.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    let operation = (|| {
        for (index, row) in rows.iter().enumerate() {
            let identity = row.row().route.identity();
            row.row().validate(&binding.identity(), identity.token(), identity.position(), identity.layer())?;
            packets.push(ActualSlotPacket { origin: Rc::clone(&origins[index]),
                packet: super::moe_down::ResidentPackedDown::new(scope)? });
        }
        let adaptive = uses_adaptive(cache);
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if adaptive {
            adaptive_packets::project_adaptive_packets(context, binding, rows, groups, cache,
                prepared, scope, origins, &mut packets, cancelled, actual)?;
        }
        for pairs in groups.iter().filter(|group| !group.is_empty() && !adaptive) {
            if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            project_group_source_fenced(context, binding, rows, pairs, cache, prepared, scope,
                origins, &mut packets, cancelled, actual)?;
            #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
            project_group_direct(context, binding, rows, pairs, cache, prepared, scope,
                origins, &mut packets, cancelled, actual)?;
        }
        #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
        if let Some(finish)=native.as_mut(){
            let layer=rows[0].row().route.identity().layer();
            let mut refs=Vec::new();
            refs.try_reserve_exact(rows.len()).map_err(|_|Error::InputAllocation)?;
            for(index,packet)in packets.iter().enumerate(){
                actual.validate_ffn_row(actual.micro_row_index(index)?,layer,&rows[index])?;
                packet.validate(&origins[index],binding,rows[index].row().route.identity())?;
                refs.push(&packet.packet);
            }
            return prompt_finish::finish(context,binding,layer,rows,actual,scope,
                &refs,cache,finish,cancelled);
        }
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for (index, row) in rows.iter().enumerate() {
            if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
            actual.validate_ffn_row(actual.micro_row_index(index)?,
                row.row().route.identity().layer(), row)?;
            let row = row.row();
            let actual = &packets[index];
            actual.validate(&origins[index], binding, row.route.identity())?;
            actual.packet.complete(scope)?;
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            actual.packet.with_completed(scope, |packet| direct_gpu::observe_packet(packet))?;
            let values = if use_shared_tail(cache) {
                actual.packet.with_completed(scope, |packet| finish_shared_queued(context, binding,
                    row, activations[index].buffer()?, cache, scope, &origins[index], packet))?
            } else {
                finish_shared_with(context, binding, row, activations[index].buffer()?, cache,
                    scope, &origins[index], |weights, scaled| actual.packet.combine(scope, weights, scaled))?
            };
            if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
            outputs.push(ExpertReady::from_completed(binding.identity(), row.route.identity(), values)?);
        }
        Ok(outputs)
    })();
    scope.record(&operation);
    let mut cleanup = Ok(());
    for actual in packets {
        let next = actual.packet.close();
        if cleanup.is_ok() { cleanup = next; }
    }
    operation.and_then(|values| cleanup.map(|()| values))
}
#[allow(clippy::too_many_arguments)]
fn finish_shared<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    row: &PreparedMoeRow,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'ctx>,
    origin: &Rc<DownOrigin>,
    packed: &PackedDown<'ctx>,
) -> Result<Box<[f32]>> {
    if use_shared_tail(cache) {
        return packed.with_completed(scope, |packet| {
            finish_shared_queued(
                context, binding, row, activation, cache, scope, origin, packet,
            )
        });
    }
    finish_shared_with(
        context,
        binding,
        row,
        activation,
        cache,
        scope,
        origin,
        |weights, scaled| packed.combine(scope, weights, scaled),
    )
}
// Existing capture providers require their original intermediate readbacks.
// Their reference path is retained rather than emitting incomplete observations.
fn use_shared_tail(cache: &MoeWeightCache<'_>) -> bool {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if crate::qwen_forward::oracle_capture::enabled()
        || crate::qwen_forward::layer0_mmq_observation::enabled()
    {
        return false;
    }
    cache.has_target_shared_tail()
}
#[allow(clippy::too_many_arguments)]
fn finish_shared_queued(
    context: &Context<'_>,
    binding: &ModelBinding,
    row: &PreparedMoeRow,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'_>,
    origin: &Rc<DownOrigin>,
    packet: &DeviceBuffer<'_>,
) -> Result<Box<[f32]>> {
    let identity = row.route.identity();
    row.validate(
        &binding.identity(),
        identity.token(),
        identity.position(),
        identity.layer(),
    )?;
    if !origin.binding.matches(&binding.identity()) || origin.identity != identity {
        return Err(Error::IdentityMismatch);
    }
    let route = std::array::from_fn(|i| row.route.weights()[i].get());
    let result = cache.compose_target_shared_tail(
        binding,
        context,
        &row.weights,
        identity,
        activation,
        packet,
        &route,
    );
    scope.record(&result);
    let values = result?;
    row.validate(
        &binding.identity(),
        identity.token(),
        identity.position(),
        identity.layer(),
    )?;
    Ok(values)
}
#[allow(clippy::too_many_arguments)]
fn finish_shared_with<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    row: &PreparedMoeRow,
    activation: &DeviceBuffer<'_>,
    cache: &mut MoeWeightCache<'_>,
    scope: &DownScope<'ctx>,
    origin: &Rc<DownOrigin>,
    combine: impl FnOnce(&DeviceBuffer<'_>, &super::moe_down::ScaledDown<'_>) -> Result<Box<[f32]>>,
) -> Result<Box<[f32]>> {
    #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    if crate::qwen_forward::layer0_mmq_observation::enabled() {
        crate::qwen_forward::layer0_mmq_observation::row(row.route.identity().position().get())?;
    }
    let selection = MoeExpertSelection::Shared;
    let mut shared = None;
    let mut scalar = None;
    let mut scaled = None;
    let mut route_weights = None;
    let operation = (|| {
        shared = Some(
            cached_mlp_down(
                context,
                binding,
                &row.weights,
                selection,
                activation,
                cache,
                None,
                scope,
                origin,
            )?
            .take(origin, binding, row.route.identity(), selection)?,
        );
        let scalar_weights = cache.shared_scalar(binding, &row.weights)?;
        scalar = Some(scope.shared_scalar(activation, scalar_weights)?);
        scaled = Some(
            shared
                .take()
                .ok_or(Error::IdentityMismatch)?
                .scale(scope, scalar.as_ref().ok_or(Error::IdentityMismatch)?)?,
        );
        scalar.take().ok_or(Error::IdentityMismatch)?.close()?;
        let values: [f32; K] = std::array::from_fn(|i| row.route.weights()[i].get());
        route_weights = Some(scope.upload(&values)?);
        combine(
            route_weights
                .as_ref()
                .ok_or(Error::IdentityMismatch)?
                .buffer()?,
            scaled.as_ref().ok_or(Error::IdentityMismatch)?,
        )
    })();
    scope.record(&operation);
    let mut cleanup = Ok(());
    for next in [
        shared.map_or(Ok(()), |v| v.close()),
        scalar.map_or(Ok(()), |v| v.close()),
        scaled.map_or(Ok(()), |v| v.close()),
        route_weights.map_or(Ok(()), |v| v.close()),
    ] {
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    operation.and_then(|values| cleanup.map(|()| values))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_group_inverse_preserves_row_slots_and_refuses_duplicate_experts() {
        let ids = [
            [7, 2, 3, 4, 5, 6, 8, 9, 10, 11],
            [11, 2, 7, 4, 5, 6, 8, 9, 10, 3],
        ];
        let groups = grouped_pairs(&ids).unwrap();
        let mut inverse = [[None; K]; 2];
        for (expert, group) in groups.iter().enumerate() {
            for pair in group {
                assert!(
                    inverse[pair.row][pair.slot]
                        .replace(expert as u32)
                        .is_none()
                );
            }
        }
        for row in 0..2 {
            assert_eq!(inverse[row].map(Option::unwrap), ids[row]);
        }
        assert_eq!(
            groups[7],
            [Pair { row: 0, slot: 0 }, Pair { row: 1, slot: 2 }]
        );
        let mut duplicate = ids;
        duplicate[1][9] = duplicate[1][0];
        assert!(matches!(
            grouped_pairs(&duplicate),
            Err(Error::InvalidExpert)
        ));
        let mut outside = ids;
        outside[0][0] = 512;
        assert!(matches!(grouped_pairs(&outside), Err(Error::InvalidExpert)));
        assert!(matches!(grouped_pairs(&[]), Err(Error::InvalidDimension)));
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_layer0_pair.rs"]
mod layer0_pair;

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_group_down_direct_gpu.rs"]
mod direct_gpu;

#[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "moe_group_adaptive.rs"]
mod adaptive;

fn uses_adaptive(cache: &MoeWeightCache<'_>) -> bool {
    #[cfg(all(any(target_os="linux",target_os="windows"),target_arch="x86_64"))]
    { cache.uses_strata_adaptive_experts() }
    #[cfg(not(all(any(target_os="linux",target_os="windows"),target_arch="x86_64")))]
    { let _ = cache; false }
}

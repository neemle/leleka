//! Moved out of the parent module by STRA-338: fn execute_bound.

#[allow(unused_imports)]
use super::*;

pub(super) fn execute_bound<'ctx>(
    context: &Context<'_>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    cache: &mut MoeWeightCache<'ctx>,
    cancelled: &mut impl FnMut() -> bool,
    actual: Option<&QwenChunkTxn<'_, 'ctx>>,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
        prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
    >,
) -> Result<Vec<ExpertReady>> {
    // The same binding/pointer validation returns the stable actor Context.
    // This keeps a finite-guard loan independent of the immutable matrix loan.
    let context = cache.mmq_context(binding, context)?;
    let extended_group = is_extended_group(cache, rows)?;
    reserve_and_admit(binding, rows, cache, context, extended_group)?;
    let grouped = grouped_mode(cache, rows, extended_group)?;
    let failed = Rc::new(Cell::new(false));
    let scope = down_scope(binding, cache, context, &failed)?;
    let mut activations = Vec::new();
    activations.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    let mut prepared = Vec::new();
    prepared.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
    let mut admission = upload_activations(rows, &scope, cancelled, &mut activations);
    if admission.is_ok() {
        admission = prepare_owners(context, cancelled, &activations, &mut prepared);
    }
    let result = admission.and_then(|()| {
        let bound = BoundRows { context, binding, rows, scope: &scope, activations: &activations, prepared: &prepared };
        if !grouped {
            return bound.execute_ungrouped(
                cache,
                cancelled,
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                native,
            );
        }
        bound.execute_grouped(
            cache,
            cancelled,
            actual,
            #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            native,
        )
    });
    scope.record(&result);
    let mut cleanup = close_prepared(prepared);
    let activations_closed = close_activations(activations);
    if cleanup.is_ok() {
        cleanup = activations_closed;
    }
    if failed.get() || cleanup.is_err() {
        cache.note_transport_failure();
    }
    result.and_then(|values| cleanup.map(|()| values))
}

/// Only validated GU21/23 rows under the explicit integer hint reserve room
/// before original admission. Default/T1/GU18/GU22 retain the old body.
fn is_extended_group(cache: &MoeWeightCache<'_>, rows: &[ChunkFfnRow]) -> Result<bool> {
    Ok(rows.len() > 1
        && cache.requires_iq3_mmq_admission()
        && matches!(
            rows[0]
                .row()
                .weights
                .kind(MoeExpertSelection::Routed { slot: 0 }, MoeMatrixRole::Gate)
                .map_err(binding_error)?,
            MoeMatrixKind::Iq3S | MoeMatrixKind::RoutedIq4Xs
        ))
}

fn reserve_and_admit<'ctx>(
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    cache: &mut MoeWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    extended_group: bool,
) -> Result<()> {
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
    if context.allocated_bytes().checked_add(extra).is_none_or(|v| v > context.budget_bytes()) {
        return Err(Error::Unsupported(Stage::MoeExpert));
    }
    Ok(())
}

/// Whether the rows run as sorted expert groups; every row must share the Gate/Up kind and a supported Down kind.
fn grouped_mode(cache: &MoeWeightCache<'_>, rows: &[ChunkFfnRow], extended_group: bool) -> Result<bool> {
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
            if row.row().weights.kind(MoeExpertSelection::Routed { slot: 0 }, role).map_err(binding_error)? != kind {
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
    Ok(grouped)
}

fn down_scope<'ctx>(
    binding: &ModelBinding,
    cache: &mut MoeWeightCache<'ctx>,
    context: &'ctx Context<'ctx>,
    failed: &Rc<Cell<bool>>,
) -> Result<DownScope<'ctx>> {
    let scope = DownScope::new(context, Rc::clone(failed));
    Ok(if use_direct_packets(cache) {
        scope
            .with_routed_finite(cache.routed_finite_owner(binding, context)?)?
            .with_routed_workspace(cache.routed_workspace_owner(binding, context)?)?
    } else {
        scope
    })
}

fn upload_activations<'ctx>(
    rows: &[ChunkFfnRow],
    scope: &DownScope<'ctx>,
    cancelled: &mut impl FnMut() -> bool,
    activations: &mut Vec<TransportBuffer<'ctx>>,
) -> Result<()> {
    for row in rows {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        activations.push(scope.upload(row.row().read.ready().mixed())?);
    }
    Ok(())
}

/// Prepare the Q8 owner of every uploaded activation; the first failure stops the admission.
fn prepare_owners<'p>(
    context: &'p Context<'p>,
    cancelled: &mut impl FnMut() -> bool,
    activations: &'p [TransportBuffer<'_>],
    prepared: &mut Vec<RoutedGateUpQ8<'p>>,
) -> Result<()> {
    for activation in activations {
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let next =
            activation.buffer().and_then(|buffer| context.prepare_routed_gate_up_q8(buffer).map_err(driver_error));
        match next {
            Ok(owner) => prepared.push(owner),
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn close_prepared(prepared: Vec<RoutedGateUpQ8<'_>>) -> Result<()> {
    let mut cleanup = Ok(());
    for owner in prepared {
        let next = owner.close().map_err(driver_error);
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    cleanup
}

fn close_activations(activations: Vec<TransportBuffer<'_>>) -> Result<()> {
    let mut cleanup = Ok(());
    for owner in activations {
        let next = owner.close();
        if cleanup.is_ok() {
            cleanup = next;
        }
    }
    cleanup
}

/// The uploaded rows of one chunk: activations and Q8 owners all alive for the whole execution.
struct BoundRows<'a, 'ctx> {
    context: &'ctx Context<'ctx>,
    binding: &'a ModelBinding,
    rows: &'a [ChunkFfnRow],
    scope: &'a DownScope<'ctx>,
    activations: &'a [TransportBuffer<'ctx>],
    prepared: &'a [RoutedGateUpQ8<'a>],
}

impl<'a, 'ctx> BoundRows<'a, 'ctx> {
    fn execute_ungrouped(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if native.is_some() {
            return Err(Error::IdentityMismatch);
        }
        let rows = self.rows;
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for i in 0..rows.len() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            outputs.push(self.ungrouped_row(cache, i)?);
        }
        Ok(outputs)
    }

    fn ungrouped_row(&self, cache: &mut MoeWeightCache<'ctx>, i: usize) -> Result<ExpertReady> {
        let row = self.rows[i].row();
        let values = execute_cuda_cached(
            self.context,
            self.binding,
            &row.weights,
            self.activations[i].buffer()?,
            &row.route,
            cache,
            Some(&self.prepared[i]),
        )?;
        ExpertReady::from_completed(self.binding.identity(), row.route.identity(), values)
    }

    fn execute_grouped(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))] native: Option<
            prompt_finish::NativePromptFinish<'_, 'ctx, '_>,
        >,
    ) -> Result<Vec<ExpertReady>> {
        let (binding, rows) = (self.binding, self.rows);
        let mut ids = Vec::new();
        ids.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for row in rows {
            ids.push(std::array::from_fn(|i| row.row().route.experts()[i].get()));
        }
        let groups = grouped_pairs(&ids)?;
        let mut origins = Vec::new();
        origins.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        for row in rows {
            origins.push(Rc::new(DownOrigin { binding: binding.identity(), identity: row.row().route.identity() }));
        }
        if use_direct_packets(cache) {
            return execute_direct_packets(
                self.context,
                binding,
                rows,
                &groups,
                cache,
                self.prepared,
                self.activations,
                self.scope,
                &origins,
                cancelled,
                actual.ok_or(Error::IdentityMismatch)?,
                #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
                native,
            );
        }
        self.execute_scalar_down(cache, cancelled, actual, &groups, &origins)
    }

    fn execute_scalar_down(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        groups: &[Vec<Pair>],
        origins: &[Rc<DownOrigin>],
    ) -> Result<Vec<ExpertReady>> {
        let mut down = Vec::new();
        down.try_reserve_exact(self.rows.len()).map_err(|_| Error::InputAllocation)?;
        down.resize_with(self.rows.len(), || std::array::from_fn::<_, K, _>(|_| None));
        let operation = self.project_and_combine(cache, cancelled, actual, groups, origins, &mut down);
        let mut close = Ok(());
        for actual in down.into_iter().flatten().flatten() {
            let next = actual.output.close();
            if close.is_ok() {
                close = next;
            }
        }
        operation.and_then(|values| close.map(|()| values))
    }

    fn project_and_combine(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        cancelled: &mut impl FnMut() -> bool,
        actual: Option<&QwenChunkTxn<'_, 'ctx>>,
        groups: &[Vec<Pair>],
        origins: &[Rc<DownOrigin>],
        down: &mut Vec<[Option<ActualDown<'ctx>>; K]>,
    ) -> Result<Vec<ExpertReady>> {
        let (context, binding, rows, scope) = (self.context, self.binding, self.rows, self.scope);
        #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        if cache.uses_strata_adaptive_experts() {
            adaptive::project_adaptive_groups(
                context,
                binding,
                rows,
                groups,
                cache,
                self.prepared,
                scope,
                origins,
                down,
                cancelled,
                actual,
            )?;
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64")))]
        let _ = actual;
        let adaptive_done = uses_adaptive(cache);
        for pairs in groups.iter().filter(|group| !group.is_empty() && !adaptive_done) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            project_group(context, binding, rows, pairs, cache, self.prepared, scope, origins, down, cancelled)?;
        }
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(rows.len()).map_err(|_| Error::InputAllocation)?;
        // Sorting compute by expert never changes the original slot 0..9
        // order of the exact f64 combine kernel.
        for i in 0..rows.len() {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            outputs.push(self.combine_row(cache, i, &mut down[i], &origins[i])?);
        }
        Ok(outputs)
    }

    fn combine_row(
        &self,
        cache: &mut MoeWeightCache<'ctx>,
        i: usize,
        down_row: &mut [Option<ActualDown<'ctx>>; K],
        origin: &Rc<DownOrigin>,
    ) -> Result<ExpertReady> {
        let (context, binding, scope) = (self.context, self.binding, self.scope);
        let row = self.rows[i].row();
        let mut packed = PackedDown::new(scope)?;
        let output = (|| {
            for (slot, cell) in down_row.iter_mut().enumerate() {
                let actual = cell.take().ok_or(Error::IdentityMismatch)?;
                packed.pack(
                    scope,
                    actual.take(origin, binding, row.route.identity(), MoeExpertSelection::Routed { slot })?,
                )?;
            }
            #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
            packed.with_completed(scope, |packet| direct_gpu::observe_packet(packet))?;
            finish_shared(context, binding, row, self.activations[i].buffer()?, cache, scope, origin, &packed)
        })();
        let close = packed.close();
        let values = output?;
        close?;
        ExpertReady::from_completed(binding.identity(), row.route.identity(), values)
    }
}

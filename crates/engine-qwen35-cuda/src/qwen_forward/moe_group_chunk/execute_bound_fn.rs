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

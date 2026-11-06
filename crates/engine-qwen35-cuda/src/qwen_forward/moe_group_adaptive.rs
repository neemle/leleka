//! Separate whole-expert resident GPU / owned native CPU miss producer.
//! Only genuine completed rows reach the original ascending-slot combine.
use super::*;
use crate::qwen_forward::cpu_expert_miss::runtime_error;

#[allow(clippy::too_many_arguments)]
pub(super) fn project_adaptive_groups<'ctx>(
    context: &'ctx Context<'ctx>,
    binding: &ModelBinding,
    rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>],
    cache: &mut MoeWeightCache<'_>,
    prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>,
    origins: &[Rc<DownOrigin>],
    down: &mut [[Option<ActualDown<'ctx>>; K]],
    cancelled: &mut impl FnMut() -> bool,
    actual: Option<&QwenChunkTxn<'_, '_>>,
) -> Result<()> {
    cache.poll_strata_adaptive(binding, false)?;
    for row in rows {
        cache.observe_strata_adaptive_row(binding, &row.row().weights)?;
    }
    let mut residents = Vec::new();
    let mut misses = Vec::new();
    residents.try_reserve_exact(groups.len()).map_err(|_| Error::InputAllocation)?;
    misses.try_reserve_exact(groups.len() * 8).map_err(|_| Error::InputAllocation)?;
    for pairs in groups.iter().filter(|p| !p.is_empty()) {
        let first = pairs[0];
        if cache.strata_adaptive_resident(
            binding,
            &rows[first.row].row().weights,
            MoeExpertSelection::Routed { slot: first.slot },
        )? {
            residents.push(pairs.as_slice());
        } else {
            // Original native expert job supports MAXT=8. No scalarization of
            // genuine multi-row groups; each admitted batch preserves row order.
            for batch in pairs.chunks(8) {
                misses.push(batch);
            }
        }
    }
    // Actual outer wave directories coexist with owned jobs until join.
    let wave_metadata = residents
        .capacity()
        .checked_add(misses.capacity())
        .and_then(|n| n.checked_mul(std::mem::size_of::<&[Pair]>()))
        .and_then(|n| n.checked_add(std::mem::size_of::<[bool; 512]>()))
        .ok_or(Error::Overflow)?;
    let job_allowance = (48usize * 1024 * 1024).checked_sub(wave_metadata).ok_or(Error::InputAllocation)?;
    let mut gpu_done = false;
    let cpu_owner = cache.cpu_miss_owner(binding)?;
    let mut cpu = cpu_owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
    let mut offset = 0usize;
    while offset < misses.len() {
        let mut end = offset;
        let mut seen = [false; 512];
        while end < misses.len() && end - offset < 16 {
            let first = misses[end][0];
            let expert = rows[first.row].row().route.experts()[first.slot].get() as usize;
            if expert >= 512 {
                return Err(Error::InvalidExpert);
            }
            if seen[expert] {
                break;
            }
            seen[expert] = true;
            end += 1;
        }
        if end == offset {
            return Err(Error::IdentityMismatch);
        }
        let batch = &misses[offset..end];
        offset = end;
        if cancelled() {
            return Err(Error::Unsupported(Stage::Executor));
        }
        let mut jobs = Vec::new();
        jobs.try_reserve_exact(batch.len()).map_err(|_| Error::InputAllocation)?;
        let mut prepared_bytes = 0usize;
        let preparation_metadata = jobs
            .capacity()
            .checked_mul(std::mem::size_of::<crate::qwen_forward::cpu_expert_miss::PreparedCpuMiss>())
            .ok_or(Error::Overflow)?;
        for pairs in batch {
            let first = pairs[0];
            let members = [(&rows[first.row].row().weights, first.slot)];
            let mut inputs = Vec::new();
            inputs.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
            for pair in *pairs {
                inputs.push(rows[pair.row].row().read.ready().mixed());
            }
            let job = binding.with_moe_routed_source(&members, binding_error, |source| {
                // Final immutable native blob temporarily coexists with all
                // three actual source role Boxes and the owned row inputs.
                let raw_bytes = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down].into_iter().try_fold(
                    0usize,
                    |n, role| {
                        n.checked_add(source.descriptor(0, role).map_err(binding_error)?.bytes).ok_or(Error::Overflow)
                    },
                )?;
                let preparation_peak = raw_bytes
                    .checked_mul(2)
                    .and_then(|n| inputs.len().checked_mul(N * 8).and_then(|rows| n.checked_add(rows)))
                    .and_then(|n| n.checked_add(prepared_bytes))
                    .and_then(|n| n.checked_add(preparation_metadata))
                    .and_then(|n| {
                        inputs
                            .capacity()
                            .checked_mul(std::mem::size_of::<&[f32]>())
                            .and_then(|refs| n.checked_add(refs))
                    })
                    .and_then(|n| {
                        n.checked_add(std::mem::size_of::<crate::qwen_forward::cpu_expert_miss::PreparedCpuMiss>())
                    })
                    .ok_or(Error::Overflow)?;
                if preparation_peak > job_allowance {
                    return Err(Error::InputAllocation);
                }
                let job = cpu.prepare_scoped(binding, source, 0, &inputs).map_err(runtime_error)?;
                // Owned immutable validated bytes detach before other actor GPU
                // callbacks; no RefMut/source/Context crosses the CPU thread.
                source.finish().map_err(binding_error)?;
                Ok(job)
            })?;
            prepared_bytes =
                prepared_bytes.checked_add(job.owned_bytes().map_err(runtime_error)?).ok_or(Error::InputAllocation)?;
            if prepared_bytes.checked_add(preparation_metadata).is_none_or(|n| n > job_allowance) {
                return Err(Error::InputAllocation);
            }
            jobs.push(job);
        }
        // Model-lifetime stacks/native scratch were admitted before the pool.
        // This request admits <=16 jobs and <=48MiB INCLUDING actual directory,
        // preparation and start/join metadata/capacities. Callees measure their
        // own retained capacities against this remaining allowance before send.
        let pending = cpu.start(jobs, job_allowance).map_err(runtime_error)?;
        let gpu_result = (|| {
            if !gpu_done {
                for pairs in &residents {
                    if cancelled() {
                        return Err(Error::Unsupported(Stage::Executor));
                    }
                    project_group(context, binding, rows, pairs, cache, prepared, scope, origins, down, cancelled)?;
                }
                gpu_done = true;
            }
            Ok(())
        })();
        // Always drain actual CPU consumers, including GPU failure/cancellation.
        // Preserve the primary GPU failure; no source allocation outlives join.
        let completed = pending.join().map_err(runtime_error);
        gpu_result?;
        let completed = completed?;
        if completed.len() != batch.len() {
            return Err(Error::IdentityMismatch);
        }
        for (values, pairs) in completed.into_iter().zip(batch) {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            let first = pairs[0];
            let members = [(&rows[first.row].row().weights, first.slot)];
            let keys = binding.with_moe_routed_source(&members, binding_error, |source| {
                let keys = [
                    source.descriptor(0, MoeMatrixRole::Gate).map_err(binding_error)?,
                    source.descriptor(0, MoeMatrixRole::Up).map_err(binding_error)?,
                    source.descriptor(0, MoeMatrixRole::Down).map_err(binding_error)?,
                ];
                if !values.matches(binding, &keys) || values.values().len() != pairs.len() * N {
                    return Err(Error::IdentityMismatch);
                }
                source.finish().map_err(binding_error)?;
                cache.validate(binding, context)?;
                for pair in *pairs {
                    if let Some(actual) = actual {
                        actual.validate_ffn_row(
                            actual.micro_row_index(pair.row)?,
                            rows[pair.row].row().route.identity().layer(),
                            &rows[pair.row],
                        )?;
                    }
                    let row = rows[pair.row].row();
                    let id = row.route.identity();
                    row.validate(&binding.identity(), id.token(), id.position(), id.layer())?;
                    if !origins[pair.row].binding.matches(&binding.identity())
                        || origins[pair.row].identity != id
                        || down[pair.row][pair.slot].is_some()
                    {
                        return Err(Error::IdentityMismatch);
                    }
                }
                Ok(keys)
            })?;
            // Retain the genuine completed CPU owner until every actual upload
            // and device Down finite check has completed. No host-only proof.
            for (row_index, pair) in pairs.iter().enumerate() {
                let output = scope.upload_cpu_completed_row(
                    binding,
                    &keys,
                    DownSelection::Routed(pair.slot),
                    &values,
                    row_index,
                )?;
                down[pair.row][pair.slot] = Some(ActualDown {
                    origin: Rc::clone(&origins[pair.row]),
                    selection: MoeExpertSelection::Routed { slot: pair.slot },
                    output,
                });
            }
            drop(values.into_values());
        }
    }
    if !gpu_done {
        for pairs in residents {
            if cancelled() {
                return Err(Error::Unsupported(Stage::Executor));
            }
            project_group(context, binding, rows, pairs, cache, prepared, scope, origins, down, cancelled)?;
        }
    }
    Ok(())
}

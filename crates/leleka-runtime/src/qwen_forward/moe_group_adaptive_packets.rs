//! Selected adaptive resident queue / owned native CPU misses into real packets.
//! No coverage is published before completed transport and current-row checks.
use super::*;
use crate::qwen_forward::cpu_expert_miss::runtime_error;

#[allow(clippy::too_many_arguments)]
pub(super) fn project_adaptive_packets<'ctx>(
    context: &'ctx Context<'ctx>, binding: &ModelBinding, rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>], cache: &mut MoeWeightCache<'_>, prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>, origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>], cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
) -> Result<()> {
    let ephemeral = cache.ephemeral_routed_owner(binding, context)?;
    let operation = project_inner(context, binding, rows, groups, cache, prepared, scope,
        origins, packets, cancelled, actual);
    // Every genuine pending owner is drained, including prepare/copy/cancel errors.
    let cleanup = ephemeral.try_borrow_mut().map_err(|_| Error::IdentityMismatch)
        .and_then(|mut owner| owner.drain());
    operation.and(cleanup)
}

#[allow(clippy::too_many_arguments)]
fn project_inner<'ctx>(
    context: &'ctx Context<'ctx>, binding: &ModelBinding, rows: &[ChunkFfnRow],
    groups: &[Vec<Pair>], cache: &mut MoeWeightCache<'_>, prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>, origins: &[Rc<DownOrigin>],
    packets: &mut [ActualSlotPacket<'ctx>], cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
) -> Result<()> {
    cache.poll_strata_adaptive(binding, false)?;
    for row in rows { cache.observe_strata_adaptive_row(binding, &row.row().weights)?; }
    let mut residents = Vec::new();
    let mut distinct_misses = Vec::new();
    let mut misses = Vec::new();
    let mut gpu_misses = Vec::new();
    let mut seen = [false; 512];
    residents.try_reserve_exact(groups.len()).map_err(|_| Error::InputAllocation)?;
    distinct_misses.try_reserve_exact(groups.len()).map_err(|_| Error::InputAllocation)?;
    gpu_misses.try_reserve_exact(groups.len()).map_err(|_| Error::InputAllocation)?;
    misses.try_reserve_exact(groups.len() * 8).map_err(|_| Error::InputAllocation)?;
    // Literal Strata row-major first occurrence. Group storage remains indexed
    // by expert; packet combine keeps its original ten-slot f64 ordering.
    for row in rows {
        for selected in row.row().route.experts() {
            let expert = selected.get() as usize;
            if expert >= groups.len() || expert >= 512 { return Err(Error::InvalidExpert); }
            if seen[expert] { continue; }
            seen[expert] = true;
            let pairs = groups[expert].as_slice();
            validate_packet_pairs(actual, binding, rows, pairs, origins, packets)?;
            let first = pairs[0];
            if cache.strata_adaptive_resident(binding, &rows[first.row].row().weights,
                MoeExpertSelection::Routed { slot: first.slot })? {
                residents.push(pairs);
            } else { distinct_misses.push(pairs); }
        }
    }
    if actual.is_mtp_verification()? {
        // Private mode binds 141/256 explicitly. It is not an assertion that the
        // bandwidth-adjusted live Original17 selected exactly 0.55.
        let gpu_count = distinct_misses.len().checked_mul(141).ok_or(Error::Overflow)? / 256;
        let cpu_count = distinct_misses.len().checked_sub(gpu_count).ok_or(Error::Overflow)?;
        for (index, pairs) in distinct_misses.iter().enumerate() {
            let mut eligible=index>=cpu_count;
            if eligible && cache.uses_mapped_expert_source()? {
                let owner=cache.ephemeral_routed_owner(binding,context)?;
                let capacity=owner.try_borrow().map_err(|_|Error::IdentityMismatch)?.slot_count();
                // Native tail only: no replacement quota from the CPU prefix.
                // Capacity is actual allocated single16/split8 owner, not T.
                eligible=gpu_misses.len()<capacity && pairs.len()<=64;
                if eligible {
                    let first=pairs[0];let members=[(&rows[first.row].row().weights,first.slot)];
                    eligible=binding.with_moe_routed_source(&members,binding_error,|source|{
                        let eligible=owner.try_borrow().map_err(|_|Error::IdentityMismatch)?
                            .mapped_eligible(binding,source,0)?;
                        source.finish().map_err(binding_error)?;
                        Ok(eligible)
                    })?;
                }
            }
            if eligible { gpu_misses.push(*pairs); }
            else { for batch in pairs.chunks(8) { misses.push(batch); } }
        }
    } else {
        // Prompt phase stages every used nonresident expert by actual expert ID.
        // Legacy factory remains two-slot detached copies. The separately
        // selected mapped factory owns real registered banks and16 fixed slots;
        // prompt groups preserve expert-ID order with bounded reuse waves.
        // Every pair was authenticated above; sorting allocates no directory.
        distinct_misses.sort_unstable_by_key(|pairs| {
            let first = pairs[0];
            rows[first.row].row().route.experts()[first.slot].get()
        });
        for pairs in &distinct_misses { gpu_misses.push(*pairs); }
    }
    let mut gpu_next = 0;
    let slot_count=cache.ephemeral_routed_owner(binding,context)?.try_borrow()
        .map_err(|_|Error::IdentityMismatch)?.slot_count();
    let mut legacy_slots=[None;2];
    let mut mapped_slots=[None;16];
    if !matches!(slot_count,2|8|16){return Err(Error::IdentityMismatch);}
    let mut slots: &mut [Option<usize>]=if slot_count==2 {&mut legacy_slots}
        else {&mut mapped_slots[..slot_count]};
    stage_gpu_wave(context, binding, rows, &gpu_misses, cache, &mut gpu_next, &mut slots, cancelled)?;
    // Actual outer wave directories coexist with owned jobs until join.
    let wave_metadata = residents.capacity().checked_add(misses.capacity())
        .and_then(|n| n.checked_add(distinct_misses.capacity()))
        .and_then(|n| n.checked_add(gpu_misses.capacity()))
        .and_then(|n| n.checked_mul(std::mem::size_of::<&[Pair]>()))
        .and_then(|n| n.checked_add(std::mem::size_of::<[bool; 512]>()))
        .and_then(|n|n.checked_add(std::mem::size_of::<[Option<usize>;18]>()+std::mem::size_of::<&mut[Option<usize>]>()))
        .ok_or(Error::Overflow)?;
    let job_allowance = (48usize * 1024 * 1024).checked_sub(wave_metadata)
        .ok_or(Error::InputAllocation)?;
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
            if expert >= 512 { return Err(Error::InvalidExpert); }
            if seen[expert] { break; }
            seen[expert] = true;
            end += 1;
        }
        if end == offset { return Err(Error::IdentityMismatch); }
        let batch = &misses[offset..end];
        offset = end;
        if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
        let mut jobs = Vec::new();
        jobs.try_reserve_exact(batch.len()).map_err(|_| Error::InputAllocation)?;
        let mut prepared_bytes = 0usize;
        let preparation_metadata = jobs.capacity()
            .checked_mul(std::mem::size_of::<crate::qwen_forward::cpu_expert_miss::PreparedCpuMiss>())
            .ok_or(Error::Overflow)?;
        for pairs in batch {
            let first = pairs[0];
            let members = [(&rows[first.row].row().weights, first.slot)];
            let mut inputs = Vec::new();
            inputs.try_reserve_exact(pairs.len()).map_err(|_| Error::InputAllocation)?;
            for pair in *pairs { inputs.push(rows[pair.row].row().read.ready().mixed()); }
            let job = binding.with_moe_routed_source(&members, binding_error, |source| {
                // Final immutable native blob temporarily coexists with all
                // three actual source role Boxes and the owned row inputs.
                let raw_bytes = [MoeMatrixRole::Gate, MoeMatrixRole::Up, MoeMatrixRole::Down]
                    .into_iter().try_fold(0usize, |n, role| {
                        n.checked_add(source.descriptor(0, role).map_err(binding_error)?.bytes)
                            .ok_or(Error::Overflow)
                    })?;
                let preparation_peak = raw_bytes.checked_mul(2)
                    .and_then(|n| inputs.len().checked_mul(N * 8).and_then(|rows| n.checked_add(rows)))
                    .and_then(|n| n.checked_add(prepared_bytes))
                    .and_then(|n| n.checked_add(preparation_metadata))
                    .and_then(|n| inputs.capacity().checked_mul(std::mem::size_of::<&[f32]>())
                        .and_then(|refs| n.checked_add(refs)))
                    .and_then(|n| n.checked_add(std::mem::size_of::<crate::qwen_forward::cpu_expert_miss::PreparedCpuMiss>()))
                    .ok_or(Error::Overflow)?;
                if preparation_peak > job_allowance { return Err(Error::InputAllocation); }
                let job = cpu.prepare_scoped(binding, source, 0, &inputs).map_err(runtime_error)?;
                // Owned immutable validated bytes detach before other actor GPU
                // callbacks; no RefMut/source/Context crosses the CPU thread.
                source.finish().map_err(binding_error)?;
                Ok(job)
            })?;
            prepared_bytes = prepared_bytes.checked_add(job.owned_bytes().map_err(runtime_error)?)
                .ok_or(Error::InputAllocation)?;
            if prepared_bytes.checked_add(preparation_metadata).is_none_or(|n| n > job_allowance) { return Err(Error::InputAllocation); }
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
                    if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
                    resident_queue::project_group_packets(context, binding, rows, pairs, cache, prepared,
                        scope, origins, packets, cancelled, actual, None)?;
                }
                gpu_done = true;
            }
            consume_gpu_wave(context, binding, rows, &gpu_misses, cache, prepared, scope,
                origins, packets, &mut slots, cancelled, actual)?;
            stage_gpu_wave(context, binding, rows, &gpu_misses, cache, &mut gpu_next, &mut slots, cancelled)?;
            Ok(())
        })();
        // Always drain actual CPU consumers, including GPU failure/cancellation.
        // Preserve the primary GPU failure; no source allocation outlives join.
        let completed = pending.join().map_err(runtime_error);
        gpu_result?;
        let completed = completed?;
        if completed.len() != batch.len() { return Err(Error::IdentityMismatch); }
        for (values, pairs) in completed.into_iter().zip(batch) {
            if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
            let first = pairs[0];
            let members = [(&rows[first.row].row().weights, first.slot)];
            let keys = binding.with_moe_routed_source(&members, binding_error, |source| {
                let keys = [source.descriptor(0, MoeMatrixRole::Gate).map_err(binding_error)?,
                    source.descriptor(0, MoeMatrixRole::Up).map_err(binding_error)?,
                    source.descriptor(0, MoeMatrixRole::Down).map_err(binding_error)?];
                if !values.matches(binding, &keys) || values.values().len() != pairs.len() * N {
                    return Err(Error::IdentityMismatch);
                }
                source.finish().map_err(binding_error)?;
                cache.validate(binding, context)?;
                for pair in *pairs {
                    actual.validate_ffn_row(actual.micro_row_index(pair.row)?,
                        rows[pair.row].row().route.identity().layer(), &rows[pair.row])?;
                    let row = rows[pair.row].row();
                    let id = row.route.identity();
                    row.validate(&binding.identity(), id.token(), id.position(), id.layer())?;
                    if !origins[pair.row].binding.matches(&binding.identity()) || origins[pair.row].identity != id {
                        return Err(Error::IdentityMismatch);
                    }
                    packets[pair.row].validate(&origins[pair.row], binding, id)?;
                }
                Ok(keys)
            })?;
            // Retain the genuine completed CPU owner until every actual upload
            // and device Down finite check has completed. No host-only proof.
            for (row_index, pair) in pairs.iter().enumerate() {
                let output = scope.upload_cpu_completed_row(
                    binding, &keys, DownSelection::Routed(pair.slot), &values, row_index,
                )?;
                // The actual CPU row owns a completed H2D and whole Down finite
                // scan. Its device owner and the completed CPU owner stay alive
                // through the direct copy and post-copy causal checks.
                let copy_result = output.with_completed(scope, DownSelection::Routed(pair.slot), |buffer| {
                    if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
                    let mut target = [(&mut packets[pair.row].packet, pair.slot)];
                    super::moe_down::ResidentPackedDown::copy_group_with(scope, &mut target, |copies| {
                        context.copy_routed_down_columns_to_slots(buffer, 1, copies).map_err(driver_error)?;
                        if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
                        cache.validate(binding, context)?;
                        actual.validate_ffn_row(actual.micro_row_index(pair.row)?,
                            rows[pair.row].row().route.identity().layer(), &rows[pair.row])?;
                        let row = rows[pair.row].row();
                        let id = row.route.identity();
                        row.validate(&binding.identity(), id.token(), id.position(), id.layer())?;
                        if !origins[pair.row].binding.matches(&binding.identity()) || origins[pair.row].identity != id {
                            return Err(Error::IdentityMismatch);
                        }
                        Ok(())
                    })
                });
                let cleanup = output.close();
                copy_result.and(cleanup)?;
            }
            drop(values.into_values());
        }
    }
    if !gpu_done {
        for pairs in residents {
            if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
            resident_queue::project_group_packets(context, binding, rows, pairs, cache, prepared,
                        scope, origins, packets, cancelled, actual, None)?;
        }
    }
    while slots.iter().any(Option::is_some) {
        consume_gpu_wave(context, binding, rows, &gpu_misses, cache, prepared, scope,
            origins, packets, &mut slots, cancelled, actual)?;
        stage_gpu_wave(context, binding, rows, &gpu_misses, cache, &mut gpu_next, &mut slots, cancelled)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stage_gpu_wave<'ctx>(
    context: &'ctx Context<'ctx>, binding: &ModelBinding, rows: &[ChunkFfnRow],
    groups: &[&[Pair]], cache: &MoeWeightCache<'_>, next: &mut usize,
    slots: &mut [Option<usize>], cancelled: &mut impl FnMut() -> bool,
) -> Result<()> {
    let owner = cache.ephemeral_routed_owner(binding, context)?;
    for (slot, directory) in slots.iter_mut().enumerate() {
        if directory.is_some() || *next == groups.len() { continue; }
        if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
        let first = *groups[*next].first().ok_or(Error::IdentityMismatch)?;
        let members = [(&rows[first.row].row().weights, first.slot)];
        // Source is actually validated and explicitly finished by stage before
        // the next source/CPU preparation borrows the artifact RefCell.
        binding.with_moe_routed_source(&members, binding_error, |source| {
            owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?
                .stage(slot, binding, source, 0)
        })?;
        *directory = Some(*next);
        *next += 1;
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn consume_gpu_wave<'ctx>(
    context: &'ctx Context<'ctx>, binding: &ModelBinding, rows: &[ChunkFfnRow],
    groups: &[&[Pair]], cache: &mut MoeWeightCache<'_>, prepared: &[RoutedGateUpQ8<'_>],
    scope: &DownScope<'ctx>, origins: &[Rc<DownOrigin>], packets: &mut [ActualSlotPacket<'ctx>],
    slots: &mut [Option<usize>], cancelled: &mut impl FnMut() -> bool,
    actual: &QwenChunkTxn<'_, '_>,
) -> Result<()> {
    for (slot, directory) in slots.iter_mut().enumerate() {
        let Some(index) = *directory else { continue; };
        if cancelled() { return Err(Error::Unsupported(Stage::Executor)); }
        let owner = cache.ephemeral_routed_owner(binding, context)?;
        owner.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.wait(slot, binding)?;
        resident_queue::project_group_packets(context, binding, rows,
            groups.get(index).ok_or(Error::IdentityMismatch)?, cache, prepared,
            scope, origins, packets, cancelled, actual, Some(slot))?;
        *directory = None;
    }
    Ok(())
}

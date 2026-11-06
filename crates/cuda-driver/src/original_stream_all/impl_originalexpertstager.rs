//! Moved out of the parent module by STRA-338: impl OriginalExpertStager, impl OriginalStreamAllForward, impl OriginalStreamAllMember, impl OriginalStreamAllGatheredGroup, impl OriginalStreamAllForward.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalExpertStager<'ctx> {
    /// Moves the genuine physical row lease through the whole forward consumer.
    /// Success must return that same lease. On error a consumed/dropped carrier
    /// may return None: stop/join/drain and poison happen inside this synchronous
    /// call before the actual parent arena/cache borrow can be used again.
    pub fn run_stream_all_forward<'arena, 'loan, T>(
        &mut self,
        rows: OriginalPromptRows<'arena, 'loan, 'ctx>,
        copy: OriginalGpuStream<'ctx>,
        compute: OriginalGpuStream<'ctx>,
        first: u8,
        end: u8,
        options: OriginalStreamAllOptions,
        host_allowance: usize,
        consumer: impl FnOnce(
            &mut OriginalStreamAllForward<'_, '_, 'arena, 'loan, 'ctx>,
            OriginalPromptRows<'arena, 'loan, 'ctx>,
        ) -> (Result<T>, Option<OriginalPromptRows<'arena, 'loan, 'ctx>>),
    ) -> Result<(T, OriginalStreamAllCompleted<'arena, 'loan, 'ctx>)> {
        if first >= end || end > 48 {
            return Err(Error::InvalidQwenShape);
        }
        if !std::ptr::eq(rows.context(), self.context) {
            return Err(Error::ContextMismatch);
        }
        let count = usize::from(end - first).checked_mul(512).ok_or(Error::BudgetExceeded)?;
        let extra = count
            .checked_mul(size_of::<Option<(BufferHandle, usize)>>())
            .and_then(|n| n.checked_add(size_of::<OriginalStreamAllForward<'_, '_, '_, '_, '_>>()))
            .and_then(|n| n.checked_add(crate::OriginalPromptLeaseIdentity::metadata_bytes()))
            .ok_or(Error::BudgetExceeded)?;
        // Add to the original run's conservative MAX_JOBS metadata before any job
        // publication or issuer activity; physical/source caps remain shared.
        let original = MAX_JOBS
            .checked_mul(size_of::<Entry>())
            .and_then(|n| {
                n.checked_add(
                    GPU_RING_MAX * size_of::<BufferHandle>()
                        + size_of::<Issuer>()
                        + size_of::<OriginalStreamAll<'_, '_, '_, '_>>()
                        + size_of::<JoinHandle<()>>(),
                )
            })
            .ok_or(Error::BudgetExceeded)?;
        if self.metadata_bytes.checked_add(original).and_then(|n| n.checked_add(extra)).is_none_or(|n| n > META_CAP) {
            return Err(Error::BudgetExceeded);
        }
        let remaining = host_allowance.checked_sub(extra).ok_or(Error::BudgetExceeded)?;
        let source = self.source.as_ref().ok_or(Error::ContextPoisoned)?;
        source.validate()?;
        let total = original
            .checked_add(extra)
            .and_then(|n| n.checked_add(if options.issuer { WORKER_STACK } else { 0 }))
            .ok_or(Error::BudgetExceeded)?;
        if total > host_allowance
            || available_memory()? < total.checked_add(HEADROOM).ok_or(Error::BudgetExceeded)?
            || source
                .charge()
                .checked_add(self.host_bytes as u64)
                .and_then(|n| n.checked_add(total as u64))
                .is_none_or(|n| n > SOURCE_CAP)
        {
            return Err(Error::BudgetExceeded);
        }
        let mut resident = Vec::new();
        resident.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
        if resident.capacity() > count {
            return Err(Error::BudgetExceeded);
        }
        for layer in first..end {
            for expert in 0..512 {
                resident.push(rows.cache_expert_span(usize::from(layer), expert)?);
            }
        }
        let lease = rows.lease_identity();
        let row_count = rows.rows();
        self.run_stream_all(rows, copy, compute, first, end, options, remaining, move |scope| {
            let actual = scope.rows.take().ok_or(Error::ContextPoisoned)?;
            let mut forward = OriginalStreamAllForward { scope, lease, rows: row_count, resident };
            let invoked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| consumer(&mut forward, actual)));
            let (result, returned) = match invoked {
                Ok(value) => value,
                Err(panic) => {
                    forward.scope.stager.context.poison();
                    forward.scope.stager.context.retain_driver();
                    // Original outer scope catches this unwind and unconditionally joins and
                    // drains before resuming; no successful physical lease escapes.
                    std::panic::resume_unwind(panic)
                }
            };
            match returned {
                Some(mut actual) => {
                    let valid = forward.validate_rows(&actual);
                    if valid.is_err() {
                        actual.mark_failed();
                    }
                    forward.scope.rows = Some(actual);
                    combine(result, valid)
                }
                None => {
                    forward.scope.stager.context.poison();
                    forward.scope.stager.context.retain_driver();
                    combine(result, Err(Error::ContextPoisoned))
                }
            }
        })
    }
}
impl OriginalStreamAllForward<'_, '_, '_, '_, '_> {
    /// Actual lease identity only, never model/finite/session authority.
    pub fn validate_rows(&self, rows: &OriginalPromptRows<'_, '_, '_>) -> Result<()> {
        self.scope.healthy()?;
        if rows.is_failed() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(rows.context(), self.scope.stager.context) {
            return Err(Error::ContextMismatch);
        }
        if rows.rows() != self.rows || !self.lease.same_lease(&rows.lease_identity()) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    // The closed consumer already owns the actual Rows. Do not borrow Rows
    // across this callback: real phase producers move that same carrier. Each
    // producer still validates its genuine Rows/source/phase independently.
    pub(crate) fn with_compute<T>(
        &mut self,
        consumer: impl FnOnce(&mut OriginalGpuStream<'_>) -> Result<T>,
    ) -> Result<T> {
        self.scope.healthy()?;
        consumer(self.scope.compute.as_mut().ok_or(Error::ContextPoisoned)?)
    }
    /// The cache prefix and Stage handles were admitted from the genuine Rows
    /// before it moved. The exact ascending all-expert issuer/copy/used order is
    /// identical to consume_layer above; this method returns no numerical proof.
    pub(crate) fn consume_layer(
        &mut self,
        rows: &OriginalPromptRows<'_, '_, '_>,
        layer: u8,
        experts: &[u32],
        mut producer: impl FnMut(u32, BufferHandle, usize, &mut OriginalGpuStream<'_>) -> Result<()>,
    ) -> Result<()> {
        self.validate_rows(rows)?;
        let scope = &mut self.scope;
        if layer != scope.next_layer
            || layer < scope.first
            || layer >= scope.end
            || experts.len() > 512
            || experts.windows(2).any(|p| p[0] >= p[1])
            || experts.iter().any(|e| *e >= 512)
        {
            return Err(Error::InvalidQwenShape);
        }
        let layer_end = scope.layer_start[layer as usize + 1];
        for &e in experts {
            scope.release_unused(e, layer_end)?;
            scope.healthy()?;
            if scope.cursor < layer_end && scope.issuer.entries[scope.cursor].expert == e {
                let k = scope.cursor;
                let entry = scope.issuer.entries[k];
                if entry.layer != layer {
                    return Err(Error::InvalidQwenShape);
                }
                while scope.issuer.issued.load(Ordering::Acquire) <= k {
                    scope.healthy()?;
                    thread::yield_now();
                }
                let sl = k % scope.issuer.ring;
                let api = &scope.stager.api;
                let copied = scope.issuer.events.copied[sl];
                let compute = scope.compute.as_mut().ok_or(Error::ContextPoisoned)?;
                compute.with_enqueue(|s| api.wait(s, copied))?;
                producer(e, scope.issuer.targets[sl], entry.bytes, compute)?;
                compute.with_enqueue(|s| api.record(scope.issuer.events.used[sl], s))?;
                scope.cursor += 1;
                scope.give_back()?;
            } else {
                let index = usize::from(layer - scope.first) * 512 + e as usize;
                let (h, n) = self.resident.get(index).copied().flatten().ok_or(Error::InvalidQwenShape)?;
                producer(e, h, n, scope.compute.as_mut().ok_or(Error::ContextPoisoned)?)?;
            }
        }
        scope.release_unused(512, layer_end)?;
        scope.next_layer += 1;
        Ok(())
    }
}
impl<'member, 'ctx> OriginalStreamAllMember<'member, 'ctx> {
    pub(crate) fn expert(&self) -> u32 {
        self.expert
    }
    pub(crate) fn context(&self) -> &'ctx crate::Context<'ctx> {
        self.context
    }
    // Driver-only real gather adapter. Never exported to runtime/user code.
    pub(crate) fn checked_blob(&self) -> Result<(BufferHandle, usize)> {
        self.blob.validate_extent(self.bytes)?;
        Ok((self.blob, self.bytes))
    }
}
impl OriginalStreamAllGatheredGroup<'_> {
    pub(crate) fn first(&self) -> usize {
        self.first
    }
    pub(crate) fn experts(&self) -> &[u32] {
        self.experts
    }
}
impl<'f, 's, 'arena, 'loan, 'ctx> OriginalStreamAllForward<'f, 's, 'arena, 'loan, 'ctx> {
    /// Literal ascending global stream walk with default16/actual lastpartial.
    /// No whole-group raw Stage retention, so arbitrarily sparse IDs continue to
    /// release unused entries and advance the real copied/used ring normally.
    pub(crate) fn consume_layer_grouped<P: OriginalStreamAllGroupProducer<'ctx>>(
        &mut self,
        rows: &OriginalPromptRows<'_, '_, 'ctx>,
        layer: u8,
        experts: &[u32],
        producer: &mut P,
    ) -> Result<()> {
        self.validate_rows(rows)?;
        let scope = &mut self.scope;
        if layer != scope.next_layer
            || layer < scope.first
            || layer >= scope.end
            || experts.len() > 512
            || experts.windows(2).any(|p| p[0] >= p[1])
            || experts.iter().any(|e| *e >= 512)
        {
            return Err(Error::InvalidQwenShape);
        }
        producer.validate(scope.stager.context, rows, layer)?;
        let layer_end = scope.layer_start[layer as usize + 1];
        let mut group_ids = [0u32; ORIGINAL_MMQ_GROUP];
        for (j, &expert) in experts.iter().enumerate() {
            scope.release_unused(expert, layer_end)?;
            scope.healthy()?;
            let group_slot = j % ORIGINAL_MMQ_GROUP;
            group_ids[group_slot] = expert;
            let last = group_slot + 1 == ORIGINAL_MMQ_GROUP || j + 1 == experts.len();
            if scope.cursor < layer_end && scope.issuer.entries[scope.cursor].expert == expert {
                let k = scope.cursor;
                let entry = scope.issuer.entries[k];
                if entry.layer != layer {
                    return Err(Error::InvalidQwenShape);
                }
                while scope.issuer.issued.load(Ordering::Acquire) <= k {
                    scope.healthy()?;
                    thread::yield_now();
                }
                let slot = k % scope.issuer.ring;
                let api = &scope.stager.api;
                let compute = scope.compute.as_mut().ok_or(Error::ContextPoisoned)?;
                compute.with_enqueue(|s| api.wait(s, scope.issuer.events.copied[slot]))?;
                {
                    let member = OriginalStreamAllMember {
                        context: scope.stager.context,
                        expert,
                        blob: scope.issuer.targets[slot],
                        bytes: entry.bytes,
                        _borrow: std::marker::PhantomData,
                    };
                    producer.gather(&member, group_slot, compute)?;
                }
                // Exact Original used mark AFTER actual gather's last source read, BEFORE
                // the grouped math for the last member. No new host/device synchronization.
                compute.with_enqueue(|s| api.record(scope.issuer.events.used[slot], s))?;
                if last {
                    producer.project(
                        &OriginalStreamAllGatheredGroup {
                            first: j - group_slot,
                            experts: &group_ids[..group_slot + 1],
                        },
                        compute,
                    )?;
                }
                // Original gives back this chronological slot after its compute callback
                // (including final-member group launches) returns.
                scope.cursor += 1;
                scope.give_back()?;
            } else {
                let index = usize::from(layer - scope.first) * 512 + expert as usize;
                let (blob, bytes) = self.resident.get(index).copied().flatten().ok_or(Error::InvalidQwenShape)?;
                let compute = scope.compute.as_mut().ok_or(Error::ContextPoisoned)?;
                {
                    let member = OriginalStreamAllMember {
                        context: scope.stager.context,
                        expert,
                        blob,
                        bytes,
                        _borrow: std::marker::PhantomData,
                    };
                    producer.gather(&member, group_slot, compute)?;
                }
                if last {
                    producer.project(
                        &OriginalStreamAllGatheredGroup {
                            first: j - group_slot,
                            experts: &group_ids[..group_slot + 1],
                        },
                        compute,
                    )?;
                }
            }
        }
        scope.release_unused(512, layer_end)?;
        scope.next_layer += 1;
        Ok(())
    }
}

//! Forward variant of the stream-all transport: run_stream_all_forward admits host and cache costs for layers
//! first..end, gives a consumer the forward scope and settles its rows; also consume_layer and its grouped form.

use super::{
    BufferHandle, Entry, Error, GPU_RING_MAX, HEADROOM, Issuer, JoinHandle, MAX_JOBS, META_CAP, OriginalExpertStager,
    OriginalGpuStream, OriginalPromptRows, OriginalStreamAll, OriginalStreamAllCompleted, OriginalStreamAllForward,
    OriginalStreamAllGatheredGroup, OriginalStreamAllGroupProducer, OriginalStreamAllMember, OriginalStreamAllOptions,
    OriginalStreamAllPass, OriginalStreamPair, Result, SOURCE_CAP, Source, WORKER_STACK, available_memory, combine,
    size_of,
};

impl<'ctx> OriginalExpertStager<'ctx> {
    /// Moves the genuine physical row lease through the whole forward consumer.
    /// Success must return that same lease. On error a consumed/dropped carrier
    /// may return None: stop/join/drain and poison happen inside this synchronous
    /// call before the actual parent arena/cache borrow can be used again.
    pub fn run_stream_all_forward<'arena, 'loan, T>(
        &mut self,
        rows: OriginalPromptRows<'arena, 'loan, 'ctx>,
        streams: OriginalStreamPair<'ctx>,
        pass: OriginalStreamAllPass,
        consumer: impl FnOnce(
            &mut OriginalStreamAllForward<'_, '_, 'arena, 'loan, 'ctx>,
            OriginalPromptRows<'arena, 'loan, 'ctx>,
        ) -> (Result<T>, Option<OriginalPromptRows<'arena, 'loan, 'ctx>>),
    ) -> Result<(T, OriginalStreamAllCompleted<'arena, 'loan, 'ctx>)> {
        let OriginalStreamAllPass { first, end, options, host_allowance } = pass;
        let experts = self.pass_experts((first, end))?;
        if !std::ptr::eq(rows.context(), self.context) {
            return Err(Error::ContextMismatch);
        }
        let count = usize::from(end - first).checked_mul(experts).ok_or(Error::BudgetExceeded)?;
        let (extra, original) = forward_costs(count)?;
        let remaining = self.admit_forward(extra, original, host_allowance, options)?;
        let resident = resident_spans(&rows, (first, end), (experts, count))?;
        let lease = rows.lease_identity();
        let row_count = rows.rows();
        self.run_stream_all(rows, streams, OriginalStreamAllPass { host_allowance: remaining, ..pass }, move |scope| {
            run_forward_consumer(scope, (lease, row_count, resident), consumer)
        })
    }
    /// The host metadata and the shared source and memory caps admit a forward over `extra` bytes of its own.
    fn admit_forward(
        &self,
        extra: usize,
        original: usize,
        host_allowance: usize,
        options: OriginalStreamAllOptions,
    ) -> Result<usize> {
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
        self.check_forward_caps(source, total, host_allowance)?;
        Ok(remaining)
    }
    /// The forward's `total` host bytes fit the allowance, the free memory and the shared source cap.
    fn check_forward_caps(&self, source: &Source, total: usize, host_allowance: usize) -> Result<()> {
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
        Ok(())
    }
}

/// `(extra, original)` host metadata bytes: the forward's own, and the original run's conservative MAX_JOBS figure.
fn forward_costs(count: usize) -> Result<(usize, usize)> {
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
    Ok((extra, original))
}

/// The cache span of every expert of the layers `first..end`, in layer then expert order.
fn resident_spans(
    rows: &OriginalPromptRows<'_, '_, '_>,
    (first, end): (u8, u8),
    (experts, count): (usize, usize),
) -> Result<Vec<Option<(BufferHandle, usize)>>> {
    let mut resident = Vec::new();
    resident.try_reserve_exact(count).map_err(|_| Error::HostAllocation)?;
    if resident.capacity() > count {
        return Err(Error::BudgetExceeded);
    }
    for layer in first..end {
        for expert in 0..experts {
            resident.push(rows.cache_expert_span(usize::from(layer), expert)?);
        }
    }
    Ok(resident)
}

/// The scope callback of `run_stream_all_forward`: runs the consumer with the lease it was given, and settles the
/// returned rows.
fn run_forward_consumer<'arena, 'loan, 'ctx, T>(
    scope: &mut OriginalStreamAll<'_, 'arena, 'loan, 'ctx>,
    (lease, rows, resident): (crate::OriginalPromptLeaseIdentity, usize, Vec<Option<(BufferHandle, usize)>>),
    consumer: impl FnOnce(
        &mut OriginalStreamAllForward<'_, '_, 'arena, 'loan, 'ctx>,
        OriginalPromptRows<'arena, 'loan, 'ctx>,
    ) -> (Result<T>, Option<OriginalPromptRows<'arena, 'loan, 'ctx>>),
) -> Result<T> {
    let actual = scope.rows.take().ok_or(Error::ContextPoisoned)?;
    let mut forward = OriginalStreamAllForward { scope, lease, rows, resident };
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
    forward.settle(result, returned)
}

impl<'arena, 'loan, 'ctx> OriginalStreamAllForward<'_, '_, 'arena, 'loan, 'ctx> {
    /// The consumer's result against the rows it returned: valid rows go back to the scope, no rows poison it.
    fn settle<T>(&mut self, result: Result<T>, returned: Option<OriginalPromptRows<'arena, 'loan, 'ctx>>) -> Result<T> {
        match returned {
            Some(mut actual) => {
                let valid = self.validate_rows(&actual);
                if valid.is_err() {
                    actual.mark_failed();
                }
                self.scope.rows = Some(actual);
                combine(result, valid)
            }
            None => {
                self.scope.stager.context.poison();
                self.scope.stager.context.retain_driver();
                combine(result, Err(Error::ContextPoisoned))
            }
        }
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
        producer: impl FnMut(u32, BufferHandle, usize, &mut OriginalGpuStream<'_>) -> Result<()>,
    ) -> Result<()> {
        self.validate_rows(rows)?;
        self.scope.check_layer(layer, experts)?;
        self.scope.walk_layer(layer, experts, producer, |scope, layer, e| {
            let index = usize::from(layer - scope.first) * scope.experts + e as usize;
            self.resident.get(index).copied().flatten().ok_or(Error::InvalidQwenShape)
        })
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
        self.scope.check_layer(layer, experts)?;
        producer.validate(self.scope.stager.context, rows, layer)?;
        self.scope.walk_grouped(layer, experts, producer, |scope, layer, expert| {
            let index = usize::from(layer - scope.first) * scope.experts + expert as usize;
            self.resident.get(index).copied().flatten().ok_or(Error::InvalidQwenShape)
        })
    }
}

//! Core of Context, the owner of one CUDA context: budget and allocation accounting, the sticky poison flag, entering
//! the context (CurrentGuard), allocate / deferred frees, synchronize, and the MoE-down pack and vector-add launches.

use super::{
    Context, CurrentGuard, DeviceBuffer, Error, FixedOperation, PhantomData, Rc, Result, combine, ffi, valid_size,
    vector_shape, vram_ledger,
};

impl Context<'_> {
    /// Private sticky failure primitive shared by native owners. The first poison of a context prints one
    /// `leleka-serve context poison:` line naming the call site that wrote the flag: once it is set every later CUDA
    /// call in the process refuses, and until STRA-507 nothing said who wrote it or when.
    #[track_caller]
    pub(super) fn poison(&self) {
        self.poisoned.poison_at("", "", "", std::panic::Location::caller());
    }
    /// `poison`, for a writer that can say why it gave up, which phase of the serve path it was in, and what was
    /// still outstanding on the device when it did.
    #[track_caller]
    pub(super) fn poison_because(&self, reason: &str, phase: &str, outstanding: &str) {
        self.poisoned.poison_at(reason, phase, outstanding, std::panic::Location::caller());
    }
    /// Retain the actual loaded API after uncertain completion/restoration.
    pub(super) fn retain_driver(&self) {
        std::mem::forget(Rc::clone(&self.driver.api));
    }
    pub fn budget_bytes(&self) -> usize {
        self.budget
    }
    /// The device ordinal this context was created on.
    pub fn device_ordinal(&self) -> i32 {
        self.ordinal
    }
    /// Failed frees remain charged until context destruction.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated.get()
    }
    /// Actual `(free, total)` physical device bytes for this current Context.
    /// This is a snapshot, not a reservation guarantee; it allocates/frees nothing.
    /// Zero free is valid, zero total or free above total refuses the query.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        let guard = self.enter()?;
        let query = self.driver.api.memory_info();
        if matches!(&query, Err(Error::Driver { .. })) {
            // CUDA may report an earlier asynchronous failure here. Do not
            // admit further resource use under an uncertain execution state.
            self.poisoned.set(true);
        }
        // CurrentGuard verifies the popped identity and poisons on pop failure.
        combine(query, guard.finish())
    }
    /// `(major, minor)` compute capability of this context's device.
    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        let guard = self.enter()?;
        combine(self.driver.api.compute_capability(), guard.finish())
    }
    pub(super) fn enter(&self) -> Result<CurrentGuard<'_, '_>> {
        if self.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        let handle = self.handle.ok_or(Error::ContextPoisoned)?;
        if let Err(error) = self.driver.api.push(handle) {
            // A failed current-context transport leaves the execution state
            // uncertain. Every owner sharing this Context must refuse reuse.
            self.poison();
            self.retain_driver();
            return Err(error);
        }
        Ok(CurrentGuard { context: self, active: true })
    }
    /// Print the allocation sites of this context that changed since the last report (nothing while
    /// `LELEKA_VRAM_LEDGER` is off).
    pub fn report_vram_ledger(&self, label: &str) {
        vram_ledger::report(&self.retained.vram_ledger, label);
    }
    pub fn allocate(&self, bytes: usize) -> Result<DeviceBuffer<'_>> {
        valid_size(bytes)?;
        let total = self.allocated.get().checked_add(bytes).ok_or(Error::BudgetExceeded)?;
        if total > self.budget {
            return Err(Error::BudgetExceeded);
        }
        let guard = self.enter()?;
        let allocation = self.driver.api.allocate(bytes);
        if allocation.is_ok() {
            self.allocated.set(total);
        }
        // A successful allocation whose pop fails stays charged. The poisoned
        // context owns that allocation until destruction, so no unguarded free.
        let handle = combine(allocation, guard.finish())?;
        vram_ledger::note_alloc(&self.retained.vram_ledger, handle.qwen_address(), bytes);
        Ok(DeviceBuffer { context: self, handle: Some(handle), bytes, _thread: PhantomData, borrowed: false })
    }
    /// Queue a buffer's release for after the chunk's expert stream (it stays charged until then); when the
    /// queued bytes pass `LELEKA_PREFILL_DEFER_FREE_MIB` (512) they are freed at once.
    pub(super) fn defer_free(&self, handle: ffi::BufferHandle, bytes: usize) -> Result<()> {
        let pending = {
            let mut list = self.retained.deferred_frees.borrow_mut();
            list.push((handle, bytes));
            list.iter().map(|b| b.1).sum::<usize>()
        };
        let limit = crate::settings::PREFILL_DEFER_FREE_LIMIT.get();
        if pending > limit { self.flush_deferred_frees() } else { Ok(()) }
    }
    /// Free every deferred buffer (one device synchronization).
    pub(crate) fn flush_deferred_frees(&self) -> Result<()> {
        let list = std::mem::take(&mut *self.retained.deferred_frees.borrow_mut());
        if list.is_empty() {
            return Ok(());
        }
        let guard = self.enter()?;
        let mut result = Ok(());
        for (handle, bytes) in list {
            let free = self.driver.api.free(handle);
            if free.is_ok() {
                self.allocated.set(self.allocated.get() - bytes);
            }
            result = combine(result, free);
        }
        combine(result, guard.finish())
    }
    /// Read-only sticky completion fence; never resets or changes the context.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.get()
    }
    pub fn synchronize(&self) -> Result<()> {
        let guard = self.enter()?;
        let sync = self.driver.api.synchronize();
        if sync.is_err() {
            self.poisoned.set(true);
        }
        combine(sync, guard.finish())
    }
    /// Copy one complete2560-F32 MoE Down result into its fixed ordered slot.
    /// This performs no arithmetic or finite admission; callers retain the
    /// actual producer's finite proof. Successful return attests completed copy.
    pub fn pack_moe_down_f32(
        &self,
        source: &DeviceBuffer<'_>,
        destination: &mut DeviceBuffer<'_>,
        slot: u32,
    ) -> Result<()> {
        let (source, target) = self.pack_moe_down_admission(source, destination, slot)?;
        let guard = match self.enter() {
            Ok(guard) => guard,
            Err(error) => {
                self.poisoned.set(true);
                return Err(error);
            }
        };
        let copy = self.driver.api.copy_moe_down(target, source);
        // A failed copy can report earlier work. Always attempt synchronization
        // and restore, preserving primary copy→sync→restore error precedence.
        let sync = self.driver.api.synchronize();
        let restore = guard.finish();
        if copy.is_err() || sync.is_err() || restore.is_err() {
            self.poisoned.set(true);
        }
        combine(combine(copy, sync), restore)
    }
    fn pack_moe_down_admission(
        &self,
        source: &DeviceBuffer<'_>,
        destination: &DeviceBuffer<'_>,
        slot: u32,
    ) -> Result<(ffi::BufferHandle, ffi::BufferHandle)> {
        self.check_pack_owners(source, destination, slot)?;
        let source = source.handle.ok_or(Error::ContextPoisoned)?;
        let destination = destination.handle.ok_or(Error::ContextPoisoned)?;
        source.validate_projection_extent(10_240, 4)?;
        destination.validate_projection_extent(102_400, 4)?;
        if source.overlaps(10_240, destination, 102_400) {
            return Err(Error::OutputAliasesInput);
        }
        Ok((source, destination.moe_down_slot(slot)?))
    }
    fn check_pack_owners(&self, source: &DeviceBuffer<'_>, destination: &DeviceBuffer<'_>, slot: u32) -> Result<()> {
        if self.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        if !std::ptr::eq(self, source.context) || !std::ptr::eq(self, destination.context) {
            return Err(Error::ContextMismatch);
        }
        if source.bytes != 10_240 || destination.bytes != 102_400 || slot >= 10 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// Add two exact f32 byte vectors with the fixed trusted kernel. The
    /// output is usable as a computed vector only after a successful return.
    pub fn vector_add_f32(
        &self,
        a: &DeviceBuffer<'_>,
        b: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        let (handles, count, grid) = self.vector_admission(a, b, output)?;
        let [a_handle, b_handle, out_handle] = handles;
        // Establish the owned parameter addresses after their stable heap
        // placement, before any native mutation. No caller host data is used.
        let mut arguments = ffi::LaunchArguments::new(a_handle, b_handle, out_handle, count);
        let guard = self.enter()?;
        let kernel = match self.fixed_kernel(FixedOperation::VectorAdd) {
            Ok(kernel) => kernel,
            Err(error) => return combine(Err(error), guard.finish()),
        };
        let launch = self.driver.api.launch(kernel.function, grid, &mut arguments);
        self.complete_launch(launch, arguments, guard)
    }
    pub(super) fn vector_admission(
        &self,
        a: &DeviceBuffer<'_>,
        b: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
    ) -> Result<([ffi::BufferHandle; 3], u32, u32)> {
        if self.poisoned.get() {
            return Err(Error::ContextPoisoned);
        }
        if !self.owns_all([a, b, output]) {
            return Err(Error::ContextMismatch);
        }
        let (count, grid) = vector_shape(a.bytes)?;
        if a.bytes != b.bytes || a.bytes != output.bytes {
            return Err(Error::InvalidVectorShape);
        }
        Ok((Self::vector_handles(a, b, output)?, count, grid))
    }
    fn vector_handles(
        a: &DeviceBuffer<'_>,
        b: &DeviceBuffer<'_>,
        output: &DeviceBuffer<'_>,
    ) -> Result<[ffi::BufferHandle; 3]> {
        let a_handle = a.handle.ok_or(Error::ContextPoisoned)?;
        let b_handle = b.handle.ok_or(Error::ContextPoisoned)?;
        let out_handle = output.handle.ok_or(Error::ContextPoisoned)?;
        if a_handle == out_handle || b_handle == out_handle {
            return Err(Error::OutputAliasesInput);
        }
        Ok([a_handle, b_handle, out_handle])
    }
    /// True when every buffer was allocated by this context.
    pub(super) fn owns_all(&self, buffers: [&DeviceBuffer<'_>; 3]) -> bool {
        buffers.iter().all(|buffer| std::ptr::eq(self, buffer.context))
    }
    pub(super) fn complete_launch<T>(
        &self,
        launch: Result<()>,
        arguments: T,
        guard: CurrentGuard<'_, '_>,
    ) -> Result<()> {
        // A launch error may describe earlier asynchronous work. Synchronize
        // every attempted launch; preserve launch/sync/pop error order.
        let sync = self.driver.api.synchronize();
        if sync.is_err() {
            self.poisoned.set(true);
        }
        let restore = guard.finish();
        if restore.is_err() {
            self.poisoned.set(true);
        }
        if sync.is_err() || restore.is_err() {
            // Both scalars and their table may still be read. The raw owner
            // remains forgotten even if later context destruction succeeds.
            std::mem::forget(arguments);
        }
        combine(combine(launch, sync), restore)
    }
}

//! Moved out of the parent module by STRA-338: impl PleBatchQueue.

#[allow(unused_imports)]
use super::*;

impl<'ctx> PleBatchQueue<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, mode: PleBf16Mode) -> Result<Self> {
        Self::new_capacity(context,mode,64)
    }
    pub(super) fn new_capacity(context:&'ctx Context<'ctx>,mode:PleBf16Mode,capacity:usize)->Result<Self> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidQwenShape);}
        let mut sizes=SIZES; for (i,size) in sizes.iter_mut().enumerate() {if i!=2 {*size=(*size/64).checked_mul(capacity).ok_or(Error::BudgetExceeded)?;}}
        let ptx = assets()?; // explicit pending refusal before any allocation/module.
        if context.is_poisoned() || context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let required = sizes.iter().try_fold(0usize,|sum,n|sum.checked_add(*n).ok_or(Error::BudgetExceeded))?
            .checked_add(RESERVE)
            .ok_or(Error::BudgetExceeded)?;
        if context
            .allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > context.budget)
            || context.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut owner = Self {
            capacity, sizes, context,
            buffers: std::array::from_fn(|_| None),
            pack_module: None,
            module: None,
            mode,
            failed: false,
        };
        let operation = (|| {
            for (i, bytes) in sizes.into_iter().enumerate() {
                owner.buffers[i] = Some(context.allocate(bytes)?);
            }
            let guard = context.enter()?;
            let load = (|| {
                owner.pack_module = Some(KernelModule::load(ptx[0], &PACK_ENTRIES)?);
                owner.module = Some(KernelModule::load(ptx[1], &ENTRIES)?);
                Ok(())
            })();
            let pop = guard.finish();
            if pop.is_err() {
                context.poisoned.set(true);
            }
            combine(load, pop)?;
            owner.handles()?;
            if context.memory_info()?.0 < RESERVE {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(error) = operation {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    pub fn prompt_device_bytes(capacity:usize)->Result<usize> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidQwenShape);}
        Ok(368640+(PLE_BATCH_QUEUE_BYTES-368640)/64*capacity)
    }
    pub fn capacity(&self)->usize {self.capacity}
    pub fn allocated_bytes(&self) -> usize {
        self.buffers.iter().flatten().map(DeviceBuffer::len).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned() || self.context.handle.is_none()
    }
    pub fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.handles().map(|_| ())
    }
    pub(super) fn buffer(&self, i: usize) -> Result<&DeviceBuffer<'ctx>> {
        self.buffers[i].as_ref().ok_or(Error::ContextPoisoned)
    }
    pub(super) fn handles(&self) -> Result<[BufferHandle; 15]> {
        if self.is_failed() || self.module.is_none() || self.pack_module.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let first = self.buffer(0)?.handle.ok_or(Error::ContextPoisoned)?;
        let mut handles = [first; 15];
        for (i, bytes) in self.sizes.into_iter().enumerate() {
            let b = self.buffer(i)?;
            if !std::ptr::eq(b.context, self.context) {
                return Err(Error::ContextMismatch);
            }
            if b.bytes != bytes {
                return Err(Error::InvalidQwenShape);
            }
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            h.validate_projection_extent(bytes, 4)?;
            for (j, other) in handles.iter().take(i).enumerate() {
                if h.overlaps(bytes, *other, self.sizes[j]) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            handles[i] = h;
        }
        if self.context.allocated_bytes() > self.context.budget {
            return Err(Error::BudgetExceeded);
        }
        Ok(handles)
    }
    pub(super) fn weight(&self, w: &DeviceBuffer<'_>, bytes: usize, alignment: u64) -> Result<BufferHandle> {
        if !std::ptr::eq(w.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if w.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let h = w.handle.ok_or(Error::ContextPoisoned)?;
        h.validate_projection_extent(bytes, alignment)?;
        for (owned, count) in self.handles()?.into_iter().zip(self.sizes) {
            if h.overlaps(bytes, owned, count) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(h)
    }
    /// Literal original batch profile, explicit hi-only or hi+low; no automatic
    /// equivalence to the old F32 MMVF reduction is asserted. Actual binding,
    /// row/position/history provenance must be supplied by the runtime caller.
    pub fn compose<'loan>(
        &'loan mut self,
        workspace: &mut NativeBatchWorkspace<'_>,
        weights: PleClosedWeights<'_, '_>,
        embedding: &[f32],
        streams: &[f32],
        history: &[f32],
    ) -> Result<PleBatchCompletion<'loan, 'ctx>> {
        workspace.validate_context(self.context)?;
        let h = self.handles()?;
        for (handle, bytes) in h.into_iter().zip(self.sizes) {
            workspace.reject_alias(handle, bytes)?;
        }
        if !embedding.len().is_multiple_of(2560) {
            return Err(Error::InvalidQwenShape);
        }
        let rows = embedding.len() / 2560;
        if !(1..=self.capacity).contains(&rows) || streams.len() != rows * 10240 || history.len() != 92160 {
            return Err(Error::InvalidQwenShape);
        }
        if embedding
            .iter()
            .chain(streams)
            .chain(history)
            .any(|v| !v.is_finite())
        {
            return Err(Error::InvalidDriverValue("PLE batch source finite"));
        }
        let key = self.weight(weights.key, 52428800, 2)?;
        let value = self.weight(weights.value, 13107200, 2)?;
        let mut aux = [h[0]; 4];
        for (i, w) in weights.aux.iter().enumerate() {
            aux[i] = self.weight(
                w,
                if i == 3 { 81920 } else { 40960 },
                if i == 3 { 2 } else { 4 },
            )?;
        }
        for (weight, bytes) in [
            (key, 52428800),
            (value, 13107200),
            (aux[0], 40960),
            (aux[1], 40960),
            (aux[2], 40960),
            (aux[3], 81920),
        ] {
            workspace.reject_alias(weight, bytes)?;
        }
        let t = rows as i32;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(24)
            .map_err(|_| Error::HostAllocation)?;
        let pack_low = if self.mode == PleBf16Mode::HighAndLow {
            A::Address(h[13])
        } else {
            A::NullAddress
        };
        push(
            &mut commands,
            0,
            (rows * 2560).div_ceil(256) as u32,
            256,
            vec![
                A::Address(h[0]),
                A::Address(h[12]),
                pack_low,
                A::I64(i64::from(t) * 2560),
            ],
        );
        for (out, n, w) in [(3, 10240, key), (4, 2560, value)] {
            commands.push(Command::Gemm {
                input: h[12],
                weight: w,
                output: h[out],
                rows: t,
                n,
                alpha: 1.0,
                beta: 0.0,
            });
            if self.mode == PleBf16Mode::HighAndLow {
                commands.push(Command::Gemm {
                    input: h[13],
                    weight: w,
                    output: h[out],
                    rows: t,
                    n,
                    alpha: 1.0,
                    beta: 1.0,
                });
            }
            scan(
                &mut commands,
                h[out],
                h[14],
                n,
                t,
                if out == 3 { 0 } else { 1 },
            );
        }
        push(
            &mut commands,
            1,
            (rows * 4) as u32,
            1024,
            vec![A::Address(h[3]), A::Address(aux[0]), A::Address(h[5])],
        );
        scan(&mut commands, h[5], h[14], 10240, t, 2);
        push(
            &mut commands,
            1,
            (rows * 4) as u32,
            1024,
            vec![A::Address(h[1]), A::Address(aux[1]), A::Address(h[6])],
        );
        scan(&mut commands, h[6], h[14], 10240, t, 3);
        push(
            &mut commands,
            2,
            (rows * 4) as u32,
            512,
            vec![
                A::Address(h[5]),
                A::Address(h[6]),
                A::Address(h[7]),
                A::F32(1.0 / 2560.0f32.sqrt()),
            ],
        );
        scan(&mut commands, h[7], h[14], 4, t, 4);
        push(
            &mut commands,
            3,
            (rows * 40) as u32,
            256,
            vec![
                A::Address(h[4]),
                A::Address(h[7]),
                A::Address(h[8]),
                A::I32(t),
            ],
        );
        scan(&mut commands, h[8], h[14], 10240, t, 5);
        push(
            &mut commands,
            1,
            (rows * 4) as u32,
            1024,
            vec![A::Address(h[8]), A::Address(aux[2]), A::Address(h[9])],
        );
        scan(&mut commands, h[9], h[14], 10240, t, 6);
        push(
            &mut commands,
            4,
            (rows * 40) as u32,
            256,
            vec![
                A::Address(h[2]),
                A::Address(h[9]),
                A::Address(aux[3]),
                A::Address(h[1]),
                A::Address(h[8]),
                A::Address(h[10]),
                A::I32(t),
            ],
        );
        scan(&mut commands, h[10], h[14], 10240, t, 7);
        push(
            &mut commands,
            6,
            (rows * 360) as u32,
            256,
            vec![
                A::Address(h[2]),
                A::Address(h[9]),
                A::Address(h[11]),
                A::I32(t),
            ],
        );
        scan(&mut commands, h[11], h[14], 92160, t, 8);
        push(
            &mut commands,
            5,
            40,
            256,
            vec![A::Address(h[2]), A::Address(h[9]), A::I32(t)],
        );
        scan(&mut commands, h[1], h[14], 10240, t, 9);
        let e = float_staging(embedding)?;
        let s = float_staging(streams)?;
        let p = float_staging(history)?;
        let zero = staging(rows * 40)?;
        let mut statuses = staging(rows * 40)?;
        let mut flags = Vec::new();
        flags
            .try_reserve_exact(rows * 10)
            .map_err(|_| Error::HostAllocation)?;
        flags.resize(rows * 10, 0);
        let context = self.context;
        let guard = context.enter()?;
        let mut operation = context.driver.api.copy_from(h[0], &e);
        if operation.is_ok() {
            operation = context.driver.api.copy_from(h[1], &s);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_from(h[2], &p);
        }
        if operation.is_ok() {
            operation = context.driver.api.copy_from(h[14], &zero);
        }
        // Synchronous pageable H2D may return after staging before device DMA.
        // The private NON_BLOCKING vendor stream has no implicit default-stream
        // dependency: prove completion of real source uploads before enqueuing.
        if operation.is_ok() {
            operation = context.driver.api.synchronize();
        }
        let blas = workspace.blas()?;
        let module = self.module.as_ref().ok_or(Error::ContextPoisoned)?;
        let pack = self.pack_module.as_ref().ok_or(Error::ContextPoisoned)?;
        for command in &mut commands {
            if operation.is_err() {
                break;
            }
            operation = command.launch(blas, pack, module);
        }
        let sync = blas.synchronize();
        if operation.is_ok() && sync.is_ok() {
            operation = context.driver.api.copy_to(h[14], &mut statuses);
        }
        let all = context.driver.api.synchronize();
        let pop = guard.finish();
        if operation.is_err() || sync.is_err() || all.is_err() || pop.is_err() {
            self.failed = true;
            workspace.mark_failed();
        }
        if sync.is_err() || all.is_err() || pop.is_err() {
            std::mem::forget((commands, e, s, p, zero, statuses, flags, weights));
            context.retain_driver();
            return combine(combine(combine(operation, sync), all), pop)
                .map(|()| unreachable!("uncertain PLE batch drain"));
        }
        combine(combine(combine(operation, sync), all), pop)?;
        for (flag, bytes) in flags.iter_mut().zip(statuses.as_chunks::<4>().0) {
            *flag = u32::from_le_bytes(*bytes);
            if *flag > 1 {
                self.failed = true;
                context.poisoned.set(true);
                return Err(Error::InvalidDriverValue("PLE batch finite status"));
            }
        }
        Ok(PleBatchCompletion {
            owner: self,
            rows,
            next: 0,
            flags: flags.into_boxed_slice(),
        })
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        let mut result = Ok(());
        // No queued commands survive a successful compose. A poisoned owner
        // retains vendor/kernel/whole banks and the Driver instead of freeing.
        let guard = if self.context.is_poisoned() {
            None
        } else {
            match self.context.enter() {
                Ok(g) => Some(g),
                Err(e) => {
                    self.context.poisoned.set(true);
                    result = Err(e);
                    None
                }
            }
        };
        for module in [self.pack_module.take(), self.module.take()]
            .into_iter()
            .flatten()
        {
            let close = if self.context.is_poisoned() {
                std::mem::forget(module);
                Err(Error::ContextPoisoned)
            } else {
                module.close()
            };
            if close.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, close);
        }
        if let Some(g) = guard {
            let pop = g.finish();
            if pop.is_err() {
                self.context.poisoned.set(true);
            }
            result = combine(result, pop);
        }
        for slot in &mut self.buffers {
            if let Some(b) = slot.take() {
                let close = if self.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    b.release()
                };
                if close.is_err() {
                    self.context.poisoned.set(true);
                }
                result = combine(result, close);
            }
        }
        if self.context.is_poisoned() {
            self.context.retain_driver();
        }
        result
    }
}

//! Construction of OriginalMtpScalarPrefill: byte planning, shape and sealed-asset admission against the budget, then
//! allocation of scratch, records, status, stream, modules and mapped memory (private or shared layout).

use super::{
    Context, DraftShape, ENTRIES, Error, GR_ENTRIES, KV_ENTRIES, MAX_PROMPT, MTP_ORIGINAL_MAX_CELLS, Module, OriginalGraphRegistry,
    OriginalLayoutSetup, OriginalMtpScalarPrefill, OriginalStreamKind, RESERVE_BYTES, Rc, RefCell, Result,
    SCALAR_FLAGS, Scratch, TAIL_ENTRIES, checked, combine, mapped_records,
};

impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    pub(in super::super) fn assets_ready() -> Result<()> {
        let assets = [
            include_bytes!("../../../../../mtp_original_prefill.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_prefill_embedding.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_tail.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_scalar_norm.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_scalar_gr.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_kv.ptx").as_slice(),
        ];
        if assets.iter().any(|p| p.windows(8).any(|w| w == b"UNSEALED")) {
            Err(Error::UnsupportedQwenOperation)
        } else {
            Ok(())
        }
    }
    pub fn planned_device_bytes(shape: &DraftShape, max_t: usize, prompt_cap: usize) -> Result<usize> {
        if !(1..=MAX_PROMPT).contains(&prompt_cap) {
            return Err(Error::InvalidQwenShape);
        }
        Scratch::new(max_t, shape)?
            .bytes
            .checked_add(prompt_cap.checked_mul(29 * 4).ok_or(Error::InvalidSize)?)
            .and_then(|n| n.checked_add((prompt_cap.div_ceil(max_t) + 1) * SCALAR_FLAGS * 4))
            .ok_or(Error::InvalidSize)
    }
    pub fn planned_host_bytes(shape: &DraftShape, max_t: usize, prompt_cap: usize) -> Result<usize> {
        Self::planned_device_bytes(shape, max_t, prompt_cap)?;
        let timeline = (prompt_cap.div_ceil(max_t) + 1) * SCALAR_FLAGS * 4;
        // New per-call immutable host snapshot may include absent pruned-prefix pages;
        // charge its real worst-case payload+catalog separately from the existing
        // physical mapped ring. Cached graph metadata is bounded per actual T/key.
        let snapshot = MTP_ORIGINAL_MAX_CELLS.div_ceil(4).checked_mul(4224 + 128).ok_or(Error::BudgetExceeded)?;
        (2 * max_t)
            .checked_mul(512 * 1024)
            .and_then(|n| n.checked_add(prompt_cap * 29 * 4 + max_t * 29 * 4 + 2 * timeline + 64 * 1024))
            .and_then(|n| n.checked_add(snapshot))
            .ok_or(Error::BudgetExceeded)
    }
    pub fn host_metadata_bytes(&self) -> usize {
        self.graphs.as_ref().map_or(0, OriginalGraphRegistry::metadata_bytes)
            + self.graph_metadata_bytes
            + std::mem::size_of::<Self>()
            + self.pending_host.capacity() * std::mem::size_of::<Vec<u8>>()
    }
    pub fn pinned_host_bytes(&self) -> usize {
        if self.original_layout.is_some() { self.max_t * 236 + 384 } else { self.max_t * 29 * 4 }
    }
    pub(in super::super) fn new(c: &'ctx Context<'ctx>, max_t: usize, prompt_cap: usize) -> Result<Self> {
        Self::new_internal(c, max_t, prompt_cap, None)
    }
    pub(in super::super) fn new_internal(
        c: &'ctx Context<'ctx>,
        max_t: usize,
        prompt_cap: usize,
        exact: Option<OriginalLayoutSetup<'ctx>>,
    ) -> Result<Self> {
        Self::admit_new(c, max_t, prompt_cap, exact.as_ref())?;
        let mut o = Self::empty(c, max_t, prompt_cap, exact.as_ref())?;
        if let Err(e) = o.init_device(c, exact.as_ref()) {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }

    /// The six sealed prefill assets, in module-slot order.
    fn scalar_assets() -> [&'static [u8]; 6] {
        [
            include_bytes!("../../../../../mtp_original_prefill.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_prefill_embedding.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_tail.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_scalar_norm.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_scalar_gr.ptx").as_slice(),
            include_bytes!("../../../../../mtp_original_kv.ptx").as_slice(),
        ]
    }

    /// Shape, sealed-asset, context and budget admission before any device memory exists.
    fn admit_new(
        c: &'ctx Context<'ctx>,
        max_t: usize,
        prompt_cap: usize,
        exact: Option<&OriginalLayoutSetup<'ctx>>,
    ) -> Result<()> {
        let charge = Self::admit_layout(c, max_t, prompt_cap, exact)?;
        let required = charge.checked_add(RESERVE_BYTES).ok_or(Error::BudgetExceeded)?;
        if c.is_poisoned() || c.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if c.allocated_bytes().checked_add(required).is_none_or(|n| n > c.budget_bytes())
            || c.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }

    /// Shape and sealed-asset admission; returns the device bytes the owner will charge.
    fn admit_layout(
        c: &'ctx Context<'ctx>,
        max_t: usize,
        prompt_cap: usize,
        exact: Option<&OriginalLayoutSetup<'ctx>>,
    ) -> Result<usize> {
        let shape = c.serving().draft_shape();
        let legacy_charge = Self::planned_device_bytes(&shape, max_t, prompt_cap)?;
        let charge = if exact.is_some() {
            legacy_charge.checked_sub(Scratch::new(max_t, &shape)?.bytes).ok_or(Error::InvalidSize)?
        } else {
            legacy_charge
        };
        if let Some(e) = exact {
            if e.layout.t != max_t {
                return Err(Error::InvalidQwenShape);
            }
            checked(c, &e.bank, e.layout.bytes)?;
        }
        if Self::scalar_assets().iter().any(|p| p.windows(8).any(|w| w == b"UNSEALED")) {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(charge)
    }

    /// An owner with no device memory, modules or stream yet.
    fn empty(
        c: &'ctx Context<'ctx>,
        max_t: usize,
        prompt_cap: usize,
        exact: Option<&OriginalLayoutSetup<'ctx>>,
    ) -> Result<Self> {
        let shape = c.serving().draft_shape();
        Ok(Self {
            context: c,
            shape,
            max_t,
            prompt_cap,
            modules: std::array::from_fn(|_| None),
            scratch: None,
            records: None,
            status: None,
            layout: Self::layout_for(exact, (max_t, &shape))?,
            original_layout: exact.map(|e| e.layout.clone()),
            shared_limit: 0,
            plain_tile: 0,
            stream: None,
            failed: false,
            graphs: None,
            mapped: Rc::new(RefCell::new(None)),
            retained: None,
            ring_id: None,
            policy_key: None,
            pending_host: Vec::new(),
            graph_metadata_bytes: 0,
            has_pending: false,
        })
    }

    fn layout_for(exact: Option<&OriginalLayoutSetup<'ctx>>, (max_t, shape): (usize, &DraftShape)) -> Result<Scratch> {
        match exact {
            Some(e) => Ok(e.layout.scalar()),
            None => Scratch::new(max_t, shape),
        }
    }

    fn init_device(&mut self, c: &'ctx Context<'ctx>, exact: Option<&OriginalLayoutSetup<'ctx>>) -> Result<()> {
        self.init_modules(c)?;
        self.init_buffers(c, exact)?;
        self.init_mapped(c, exact)?;
        self.graphs = Some(OriginalGraphRegistry::new(c, 2 * self.max_t)?);
        self.pending_host.try_reserve_exact(2).map_err(|_| Error::HostAllocation)?;
        if c.memory_info()?.0 < RESERVE_BYTES {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }

    /// The scratch bank (shared when `exact`), the record and status buffers, and the private stream.
    fn init_buffers(&mut self, c: &'ctx Context<'ctx>, exact: Option<&OriginalLayoutSetup<'ctx>>) -> Result<()> {
        self.scratch = Some(match exact {
            Some(e) => Rc::clone(&e.bank),
            None => Rc::new(c.allocate(self.layout.bytes)?),
        });
        self.records = Some(Rc::new(c.allocate(self.prompt_cap * 29 * 4)?));
        self.status = Some(Rc::new(c.allocate((self.prompt_cap.div_ceil(self.max_t) + 1) * SCALAR_FLAGS * 4)?));
        self.stream = Some(c.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
        Ok(())
    }

    fn init_modules(&mut self, c: &'ctx Context<'ctx>) -> Result<()> {
        let g = c.enter().inspect_err(|_| {
            c.poison();
            c.retain_driver();
        })?;
        let load = self.load_modules();
        let pop = g.finish();
        if load.is_err() || pop.is_err() {
            self.poison();
        }
        combine(load, pop)
    }

    fn load_modules(&mut self) -> Result<()> {
        let assets = Self::scalar_assets();
        self.modules[0] = Some(Rc::new(Module::load(assets[0], ENTRIES)?));
        self.modules[1] = Some(Rc::new(Module::load(assets[1], &[c"mtp_prefill_native_embedding"])?));
        self.modules[2] = Some(Rc::new(Module::load(assets[2], TAIL_ENTRIES)?));
        self.modules[3] = Some(Rc::new(Module::load(
            assets[3],
            &[c"mtp_scalar_norm1024", c"mtp_scalar_rope", c"mtp_scalar_copy_i32", c"mtp_scalar_encoded"],
        )?));
        self.modules[4] = Some(Rc::new(Module::load(assets[4], GR_ENTRIES)?));
        self.modules[5] = Some(Rc::new(Module::load(assets[5], KV_ENTRIES)?));
        let (shared, tile) = self.module(4)?.configure_gr(self.shape.n)?;
        self.shared_limit = shared;
        self.plain_tile = tile;
        Ok(())
    }

    fn init_mapped(&mut self, c: &'ctx Context<'ctx>, exact: Option<&OriginalLayoutSetup<'ctx>>) -> Result<()> {
        let g = c.enter().inspect_err(|_| {
            c.poison();
            c.retain_driver();
        })?;
        let allocation = match exact {
            Some(e) => Ok(mapped_records::MappedOwner::original(self.max_t, Rc::clone(&e.mapped))),
            None => mapped_records::MappedOwner::new(self.max_t),
        };
        let pop = g.finish();
        if pop.is_err() {
            self.poison();
            let original = match allocation {
                Ok(owner) => {
                    std::mem::forget(owner);
                    Ok(())
                }
                Err(e) => Err(e),
            };
            return combine(original, pop);
        }
        if allocation.is_err() {
            self.poison();
        }
        *self.mapped.borrow_mut() = Some(allocation?);
        Ok(())
    }
    pub fn allocated_bytes(&self) -> usize {
        [&self.scratch, &self.records, &self.status].into_iter().map(|s| s.as_ref().map_or(0, |b| b.len())).sum()
    }
    pub fn is_failed(&self) -> bool {
        self.failed || self.context.is_poisoned()
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.validate()
    }
}

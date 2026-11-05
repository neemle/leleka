//! Moved out of the parent module by STRA-338: impl OriginalMtpScalarPrefill.

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMtpScalarPrefill<'ctx> {
    pub(in super::super) fn assets_ready() -> Result<()> {
        let assets = [
            include_bytes!("../../mtp_original_prefill.ptx").as_slice(),
            include_bytes!("../../mtp_original_prefill_embedding.ptx").as_slice(),
            include_bytes!("../../mtp_original_tail.ptx").as_slice(),
            include_bytes!("../../mtp_original_scalar_norm.ptx").as_slice(),
            include_bytes!("../../mtp_original_scalar_gr.ptx").as_slice(),
            include_bytes!("../../mtp_original_kv.ptx").as_slice(),
        ];
        if assets
            .iter()
            .any(|p| p.windows(8).any(|w| w == b"UNSEALED"))
        {
            Err(Error::UnsupportedQwenOperation)
        } else {
            Ok(())
        }
    }
    pub fn planned_device_bytes(max_t: usize, prompt_cap: usize) -> Result<usize> {
        if !(1..=MAX_PROMPT).contains(&prompt_cap) {
            return Err(Error::InvalidQwenShape);
        }
        Scratch::new(max_t)?
            .bytes
            .checked_add(prompt_cap.checked_mul(29 * 4).ok_or(Error::InvalidSize)?)
            .and_then(|n| n.checked_add((prompt_cap.div_ceil(max_t) + 1) * SCALAR_FLAGS * 4))
            .ok_or(Error::InvalidSize)
    }
    pub fn planned_host_bytes(max_t: usize, prompt_cap: usize) -> Result<usize> {
        Self::planned_device_bytes(max_t, prompt_cap)?;
        let timeline = (prompt_cap.div_ceil(max_t) + 1) * SCALAR_FLAGS * 4;
        // New per-call immutable host snapshot may include absent pruned-prefix pages;
        // charge its real worst-case payload+catalog separately from the existing
        // physical mapped ring. Cached graph metadata is bounded per actual T/key.
        let snapshot = MTP_ORIGINAL_MAX_CELLS
            .div_ceil(4)
            .checked_mul(4224 + 128)
            .ok_or(Error::BudgetExceeded)?;
        (2 * max_t)
            .checked_mul(512 * 1024)
            .and_then(|n| {
                n.checked_add(prompt_cap * 29 * 4 + max_t * 29 * 4 + 2 * timeline + 64 * 1024)
            })
            .and_then(|n| n.checked_add(snapshot))
            .ok_or(Error::BudgetExceeded)
    }
    pub fn host_metadata_bytes(&self) -> usize {
        self.graphs
            .as_ref()
            .map_or(0, OriginalGraphRegistry::metadata_bytes)
            + self.graph_metadata_bytes
            + std::mem::size_of::<Self>()
            + self.pending_host.capacity() * std::mem::size_of::<Vec<u8>>()
    }
    pub fn pinned_host_bytes(&self) -> usize {
        if self.original_layout.is_some() {
            self.max_t * 236 + 384
        } else {
            self.max_t * 29 * 4
        }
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
        let legacy_charge = Self::planned_device_bytes(max_t, prompt_cap)?;
        let charge = if exact.is_some() {
            legacy_charge
                .checked_sub(Scratch::new(max_t)?.bytes)
                .ok_or(Error::InvalidSize)?
        } else {
            legacy_charge
        };
        if let Some(e) = &exact {
            if e.layout.t != max_t {
                return Err(Error::InvalidQwenShape);
            }
            checked(c, &e.bank, e.layout.bytes)?;
        }
        let assets = [
            include_bytes!("../../mtp_original_prefill.ptx").as_slice(),
            include_bytes!("../../mtp_original_prefill_embedding.ptx").as_slice(),
            include_bytes!("../../mtp_original_tail.ptx").as_slice(),
            include_bytes!("../../mtp_original_scalar_norm.ptx").as_slice(),
            include_bytes!("../../mtp_original_scalar_gr.ptx").as_slice(),
            include_bytes!("../../mtp_original_kv.ptx").as_slice(),
        ];
        if assets
            .iter()
            .any(|p| p.windows(8).any(|w| w == b"UNSEALED"))
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        let required = charge
            .checked_add(RESERVE_BYTES)
            .ok_or(Error::BudgetExceeded)?;
        if c.is_poisoned() || c.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if c.allocated_bytes()
            .checked_add(required)
            .is_none_or(|n| n > c.budget_bytes())
            || c.memory_info()?.0 < required
        {
            return Err(Error::BudgetExceeded);
        }
        let mut o = Self {
            context: c,
            max_t,
            prompt_cap,
            modules: std::array::from_fn(|_| None),
            scratch: None,
            records: None,
            status: None,
            layout: match &exact {
                Some(e) => e.layout.scalar(),
                None => Scratch::new(max_t)?,
            },
            original_layout: exact.as_ref().map(|e| e.layout.clone()),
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
        };
        let operation = (|| {
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let load = (|| {
                o.modules[0] = Some(Rc::new(Module::load(assets[0], ENTRIES)?));
                o.modules[1] = Some(Rc::new(Module::load(
                    assets[1],
                    &[c"mtp_prefill_native_embedding"],
                )?));
                o.modules[2] = Some(Rc::new(Module::load(assets[2], TAIL_ENTRIES)?));
                o.modules[3] = Some(Rc::new(Module::load(
                    assets[3],
                    &[
                        c"mtp_scalar_norm1024",
                        c"mtp_scalar_rope",
                        c"mtp_scalar_copy_i32",
                        c"mtp_scalar_encoded",
                    ],
                )?));
                o.modules[4] = Some(Rc::new(Module::load(assets[4], GR_ENTRIES)?));
                o.modules[5] = Some(Rc::new(Module::load(assets[5], KV_ENTRIES)?));
                let (shared, tile) = o.module(4)?.configure_gr()?;
                o.shared_limit = shared;
                o.plain_tile = tile;
                Ok(())
            })();
            let pop = g.finish();
            if load.is_err() || pop.is_err() {
                o.poison();
            }
            combine(load, pop)?;
            o.scratch = Some(match &exact {
                Some(e) => Rc::clone(&e.bank),
                None => Rc::new(c.allocate(o.layout.bytes)?),
            });
            o.records = Some(Rc::new(c.allocate(prompt_cap * 29 * 4)?));
            o.status = Some(Rc::new(
                c.allocate((prompt_cap.div_ceil(max_t) + 1) * SCALAR_FLAGS * 4)?,
            ));
            o.stream = Some(c.original_gpu_stream(OriginalStreamKind::NonBlocking)?);
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let allocation = match &exact {
                Some(e) => Ok(mapped_records::MappedOwner::original(
                    max_t,
                    Rc::clone(&e.mapped),
                )),
                None => mapped_records::MappedOwner::new(max_t),
            };
            let pop = g.finish();
            if pop.is_err() {
                o.poison();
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
                o.poison();
            }
            *o.mapped.borrow_mut() = Some(allocation?);
            o.graphs = Some(OriginalGraphRegistry::new(c, 2 * max_t)?);
            o.pending_host
                .try_reserve_exact(2)
                .map_err(|_| Error::HostAllocation)?;
            if c.memory_info()?.0 < RESERVE_BYTES {
                return Err(Error::BudgetExceeded);
            }
            Ok(())
        })();
        if let Err(e) = operation {
            return combine(Err(e), o.close());
        }
        Ok(o)
    }
    pub fn allocated_bytes(&self) -> usize {
        [&self.scratch, &self.records, &self.status]
            .into_iter()
            .map(|s| s.as_ref().map_or(0, |b| b.len()))
            .sum()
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

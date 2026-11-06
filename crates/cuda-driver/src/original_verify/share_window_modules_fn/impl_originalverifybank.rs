//! Moved out of the parent module by STRA-338: impl OriginalVerifyBank.

#[allow(unused_imports)]
use super::*;

impl<'ctx> OriginalVerifyBank<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>, geometry: OriginalVerifyGeometry) -> Result<Self> {
        let layout = OriginalVerifyLayout::new(geometry)?;
        let asset = sealed_asset(ASSET, ASSET_SHA)?;
        let qsa_asset = sealed_asset(QSA_ASSET, QSA_ASSET_SHA)?;
        admission(context, layout.bytes)?;
        let mut owner = Physical {
            context,
            layout,
            arena: None,
            prof: None,
            mapped: std::array::from_fn(|_| RefCell::new(None)),
            module: None,
            qsa_module: None,
            window: RefCell::new(Vec::new()),
            generation: Cell::new(0),
            failed: Cell::new(false),
        };
        let operation = (|| {
            let guard = context.enter()?;
            let loaded = (|| {
                owner.module = Some(Module::load(asset, ENTRIES)?);
                owner.qsa_module = Some(Module::load(qsa_asset, QSA_ENTRIES)?);
                // Original mapped staging is retained and memset before the arena carve.
                for (i, n) in owner.layout.mapped_bytes.into_iter().enumerate() {
                    *owner.mapped[i].get_mut() = Some(MappedAllocation::new(n)?);
                    owner.mapped[i].get_mut().as_mut().ok_or(Error::ContextPoisoned)?.initialize_zero()?;
                }
                admission(context, owner.layout.bytes)?;
                owner.arena = Some(context.allocate(owner.layout.bytes)?);
                let arena = owner.arena.as_ref().ok_or(Error::ContextPoisoned)?;
                context.driver.api.zero(handle(arena)?.qwen_address(), arena.len())?;
                // STRATA_VERIFY_PROFILE: the device stamp words (Verifier::init `prof_`); a failed allocation just turns the profile off.
                if std::env::var_os("STRATA_VERIFY_PROFILE").is_some() {
                    let bytes = profile::profile_stamp_words(48) * 8;
                    if let Ok(b) = context.allocate(bytes) {
                        let zeroed = handle(&b).and_then(|h| context.driver.api.zero(h.qwen_address(), bytes));
                        if zeroed.is_ok() {
                            owner.prof = Some(b)
                        } else {
                            let _ = b.release();
                        }
                    }
                }
                Ok(())
            })();
            let sync = context.driver.api.synchronize();
            let pop = guard.finish();
            if loaded.as_ref().err().is_some_and(transport) || sync.is_err() || pop.is_err() {
                poison(context)
            }
            combine(combine(loaded, sync), pop)
        })();
        if let Err(primary) = operation {
            return combine(Err(primary), owner.close());
        }
        Ok(Self {
            physical: Rc::new(owner),
            last_t: 0,
            last_position: 0,
            last_tokens: [0; 8],
            generation: 0,
            last_keep: 0,
            released: false,
            pcie_sources: Vec::new(),
            pcie_mode: 0,
            pcie_roles: None,
        })
    }
    pub(crate) fn staged_window(&self) -> Result<(u64, usize, usize)> {
        self.validate_context(self.physical.context)?;
        if self.last_t == 0 || self.released {
            return Err(Error::InvalidQwenShape);
        }
        Ok((self.generation, self.last_position, self.last_t))
    }
    pub(crate) fn staged_keep(&self) -> Result<usize> {
        self.staged_window()?;
        if !(1..=self.last_t).contains(&self.last_keep) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(self.last_keep)
    }
    pub(crate) fn completed_row(&self, row: usize) -> Result<OriginalVerifyRow<'ctx>> {
        self.staged_window()?;
        if row >= self.last_t {
            return Err(Error::InvalidQwenShape);
        }
        let bytes = self.geometry().hc * self.geometry().n * 4;
        self.physical.span("R", row * bytes, bytes)?;
        Ok(OriginalVerifyRow {
            physical: self.physical.clone(),
            generation: self.generation,
            row,
            position: self.last_position + row,
        })
    }
    pub fn allocated_bytes(&self) -> usize {
        self.physical.layout.bytes
    }
    pub fn mapped_bytes(&self) -> usize {
        self.physical.layout.mapped_bytes.iter().sum()
    }
    pub fn geometry(&self) -> OriginalVerifyGeometry {
        self.physical.layout.geometry
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.physical.validate(c)
    }
    /// Called only after the previous actual window/commit graph has drained. The
    /// mutable borrow is held by the actor, not copied into an unrelated certificate.
    pub(crate) fn stage(&mut self, tokens: &[i32], position: usize) -> Result<u64> {
        self.validate_context(self.physical.context)?;
        let g = self.geometry();
        let t = tokens.len();
        if self.released
            || !(1..=g.max_t).contains(&t)
            || position.checked_add(t).is_none_or(|e| e > g.max_cells)
            || tokens.iter().any(|x| *x < 0 || *x as usize >= g.vocabulary)
        {
            return Err(Error::InvalidQwenShape);
        }
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
        // Invalidate every escaped completed row/window BEFORE the first mapped write.
        // A failed partial staging cannot retain old generation authority.
        self.generation = generation;
        self.physical.generation.set(generation);
        self.last_t = 0;
        self.last_keep = 0;
        let mapped = &self.physical.mapped;
        for (i, &token) in tokens.iter().enumerate() {
            let p = position + i;
            mapped[0]
                .try_borrow_mut()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .write(i * 4, &token.to_le_bytes())?;
            for (j, v) in [p, p + 1, (p + 1) / 4, (p + 1).min(g.selection)].into_iter().enumerate() {
                mapped[1]
                    .try_borrow_mut()
                    .map_err(|_| Error::InvalidQwenShape)?
                    .as_mut()
                    .ok_or(Error::ContextPoisoned)?
                    .write((i * 4 + j) * 4, &(v as i32).to_le_bytes())?
            }
            for (offset, heads) in
                [(0, g.heads), (g.max_t * g.heads, g.kv_heads), (g.max_t * (g.heads + g.kv_heads), g.index_heads)]
            {
                for h in 0..heads {
                    mapped[2]
                        .try_borrow_mut()
                        .map_err(|_| Error::InvalidQwenShape)?
                        .as_mut()
                        .ok_or(Error::ContextPoisoned)?
                        .write((offset + i * heads + h) * 4, &(p as i32).to_le_bytes())?
                }
            }
        }
        for flag in 9..=12 {
            mapped[flag]
                .try_borrow_mut()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .publish_u32(0, 0)?
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.last_t = t;
        self.last_position = position;
        self.last_tokens[..t].copy_from_slice(tokens);
        self.generation = generation;
        self.physical.generation.set(generation);
        self.last_keep = 0;
        Ok(generation)
    }
    pub(crate) fn stage_ple(&mut self, values: &[f32]) -> Result<()> {
        self.validate_context(self.physical.context)?;
        if self.last_t == 0 || values.len() != self.last_t * self.geometry().n || values.iter().any(|x| !x.is_finite())
        {
            return Err(Error::InvalidQwenShape);
        }
        let m = &self.physical.mapped;
        let mut slot = m[4].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let m = slot.as_mut().ok_or(Error::ContextPoisoned)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(values.len() * 4).map_err(|_| Error::HostAllocation)?;
        for x in values {
            bytes.extend_from_slice(&x.to_le_bytes())
        }
        m.write(0, &bytes)?;
        Ok(())
    }
    pub(crate) fn stage_commit(&mut self, keep: usize) -> Result<()> {
        self.validate_context(self.physical.context)?;
        if !(1..=self.last_t).contains(&keep) {
            return Err(Error::InvalidQwenShape);
        }
        let m = &self.physical.mapped;
        let mut slot = m[3].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let m = slot.as_mut().ok_or(Error::ContextPoisoned)?;
        m.write(0, &(keep as i32).to_le_bytes())?;
        m.write(4, &(keep as i32 - 1).to_le_bytes())?;
        for t in 0..self.geometry().max_t {
            let p = if t < keep { (self.last_position + t) as i32 } else { -1 };
            m.write((2 + t) * 4, &p.to_le_bytes())?
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.last_keep = keep;
        Ok(())
    }
    pub(crate) fn release_gpu_waits(&mut self) -> Result<()> {
        self.released = true;
        let m = &self.physical.mapped;
        for i in 10..=12 {
            m[i].try_borrow_mut()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .publish_u32(0, u32::MAX)?
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    /// Host words the live release/diagnostic registry may read and raise.
    pub(in crate::original_verify) fn host_words(&self) -> Result<diag::HostWords> {
        let w = |i: usize| -> Result<usize> {
            self.physical
                .mapped
                .get(i)
                .ok_or(Error::InvalidQwenShape)?
                .try_borrow()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .host_address(0, 4)
        };
        Ok(diag::HostWords { seq: w(9)?, served: w(10)?, plan: w(11)?, copies: w(12)? })
    }
    pub fn profile_enabled(&self) -> bool {
        self.physical.prof.is_some()
    }
}

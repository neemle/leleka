//! Host-side staging of OriginalVerifyBank: creation, staging of tokens, positions, PLE values and the commit keep
//! count into the mapped words, completed-row access, and the release of the GPU waits.

use super::{
    ASSET, ASSET_SHA, Context, Error, OriginalVerifyBank, OriginalVerifyGeometry, OriginalVerifyLayout,
    OriginalVerifyRow, Physical, QSA_ASSET, QSA_ASSET_SHA, Rc, Result, StagedWindow, admission, combine, diag,
    sealed_asset,
};

impl<'ctx> OriginalVerifyBank<'ctx> {
    pub(in super::super) fn new(context: &'ctx Context<'ctx>, geometry: OriginalVerifyGeometry) -> Result<Self> {
        let layout = OriginalVerifyLayout::new(geometry)?;
        let asset = sealed_asset(ASSET, ASSET_SHA)?;
        let qsa_asset = sealed_asset(QSA_ASSET, QSA_ASSET_SHA)?;
        admission(context, layout.bytes)?;
        let mut owner = Physical::empty(context, layout);
        if let Err(primary) = owner.initialize(asset, qsa_asset) {
            return combine(Err(primary), owner.close());
        }
        Ok(Self {
            physical: Rc::new(owner),
            staged: StagedWindow::EMPTY,
            generation: 0,
            released: false,
            pcie_sources: Vec::new(),
            pcie_mode: 0,
            pcie_roles: None,
            resident_only: false,
        })
    }
    pub(crate) fn staged_window(&self) -> Result<(u64, usize, usize)> {
        self.validate_context(self.physical.context)?;
        if self.staged.t == 0 || self.released {
            return Err(Error::InvalidQwenShape);
        }
        Ok((self.generation, self.staged.position, self.staged.t))
    }
    pub(crate) fn staged_keep(&self) -> Result<usize> {
        self.staged_window()?;
        if !(1..=self.staged.t).contains(&self.staged.keep) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(self.staged.keep)
    }
    pub(crate) fn completed_row(&self, row: usize) -> Result<OriginalVerifyRow<'ctx>> {
        self.staged_window()?;
        if row >= self.staged.t {
            return Err(Error::InvalidQwenShape);
        }
        let bytes = self.geometry().hc * self.geometry().n * 4;
        self.physical.span("R", row * bytes, bytes)?;
        Ok(OriginalVerifyRow {
            physical: self.physical.clone(),
            generation: self.generation,
            row,
            position: self.staged.position + row,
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
        self.check_stage(tokens, position)?;
        let generation = self.generation.checked_add(1).ok_or(Error::InvalidSize)?;
        // Invalidate every escaped completed row/window BEFORE the first mapped write.
        // A failed partial staging cannot retain old generation authority.
        self.generation = generation;
        self.physical.generation.set(generation);
        self.staged.t = 0;
        self.staged.keep = 0;
        self.write_staged_rows(tokens, position)?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.staged.t = tokens.len();
        self.staged.position = position;
        self.staged.tokens[..tokens.len()].copy_from_slice(tokens);
        self.generation = generation;
        self.physical.generation.set(generation);
        self.staged.keep = 0;
        Ok(generation)
    }
    fn check_stage(&self, tokens: &[i32], position: usize) -> Result<()> {
        let g = self.geometry();
        let t = tokens.len();
        if self.released
            || !(1..=g.max_t).contains(&t)
            || position.checked_add(t).is_none_or(|e| e > g.max_cells)
            || tokens.iter().any(|x| *x < 0 || *x as usize >= g.vocabulary)
        {
            return Err(Error::InvalidQwenShape);
        }
        Ok(())
    }
    /// The token, step and position words of every row, then the cleared doorbell flags.
    fn write_staged_rows(&self, tokens: &[i32], position: usize) -> Result<()> {
        for (i, &token) in tokens.iter().enumerate() {
            self.write_row(i, token, position + i)?;
        }
        for flag in 9..=12 {
            self.physical.mapped[flag]
                .try_borrow_mut()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .publish_u32(0, 0)?
        }
        Ok(())
    }
    fn write_row(&self, i: usize, token: i32, p: usize) -> Result<()> {
        let g = self.geometry();
        self.mapped_write(0, i * 4, &token.to_le_bytes())?;
        for (j, v) in [p, p + 1, (p + 1) / 4, (p + 1).min(g.selection)].into_iter().enumerate() {
            self.mapped_write(1, (i * 4 + j) * 4, &(v as i32).to_le_bytes())?
        }
        for (offset, heads) in
            [(0, g.heads), (g.max_t * g.heads, g.kv_heads), (g.max_t * (g.heads + g.kv_heads), g.index_heads)]
        {
            for h in 0..heads {
                self.mapped_write(2, (offset + i * heads + h) * 4, &(p as i32).to_le_bytes())?
            }
        }
        Ok(())
    }
    fn mapped_write(&self, slot: usize, offset: usize, bytes: &[u8]) -> Result<()> {
        self.physical.mapped[slot]
            .try_borrow_mut()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .write(offset, bytes)
    }
    pub(crate) fn stage_ple(&mut self, values: &[f32]) -> Result<()> {
        self.validate_context(self.physical.context)?;
        if self.staged.t == 0
            || values.len() != self.staged.t * self.geometry().n
            || values.iter().any(|x| !x.is_finite())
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
        if !(1..=self.staged.t).contains(&keep) {
            return Err(Error::InvalidQwenShape);
        }
        let m = &self.physical.mapped;
        let mut slot = m[3].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        let m = slot.as_mut().ok_or(Error::ContextPoisoned)?;
        m.write(0, &(keep as i32).to_le_bytes())?;
        m.write(4, &(keep as i32 - 1).to_le_bytes())?;
        for t in 0..self.geometry().max_t {
            let p = if t < keep { (self.staged.position + t) as i32 } else { -1 };
            m.write((2 + t) * 4, &p.to_le_bytes())?
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.staged.keep = keep;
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

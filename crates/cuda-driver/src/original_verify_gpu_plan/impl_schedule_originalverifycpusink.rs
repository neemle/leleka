//! Moved out of the parent module by STRA-338: impl schedule_OriginalVerifyCpuSink, fn dma_options.

#[allow(unused_imports)]
use super::*;

impl<'ctx> schedule::OriginalVerifyCpuSink<'_, 'ctx> {
    /// The plan block's entry capacity (`GpuPlanSink::cap` = `max_t * k`).
    pub fn plan_capacity(&self) -> usize {
        let g = self.bank.geometry();
        g.max_t * g.k
    }
    /// Staging blobs of this group (`staging_cap`: 16, or 8 in a split window).
    pub fn staging_capacity(&self) -> usize {
        staging_blobs_per_group(self.groups)
    }
    /// Whether the PCIe copies of this group have landed (flag B reached this group's ring value): a read of one
    /// mapped host word, for the share controller to see which leg of a layer finishes last.
    pub fn copies_landed(&self) -> Result<bool> {
        let b = self.bank.physical.mapped[12].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        Ok(b.as_ref().ok_or(Error::ContextPoisoned)?.read_u32(0)? >= self.ring)
    }
    /// The routed ids of this group's rows (`rows * k`), as the doorbell published them.
    pub(super) fn group_ids(&self) -> Result<Vec<i32>> {
        let g = self.bank.geometry();
        let mapped = self.bank.physical.mapped[7].try_borrow().map_err(|_| Error::InvalidQwenShape)?;
        let mapped = mapped.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(self.rows * g.k).map_err(|_| Error::HostAllocation)?;
        for i in 0..self.rows * g.k {
            ids.push(mapped.read_u32((self.first * g.k + i) * 4)? as i32);
        }
        Ok(ids)
    }

    /// Publish this group's GPU plan and raise flag A; stage its PCIe share by DMA on `copy` and raise flag B
    /// after it (or at once). Call at most once per group, before the CPU's own share is written; the run loop
    /// then skips its empty plan. A refusal publishes nothing (the run loop's empty plan follows, and the pool
    /// must then fail the group).
    pub fn publish_gpu_plan(
        &mut self,
        plan: &OriginalVerifyGpuPlan,
        cache: &OriginalExpertCache<'ctx>,
        pcie: Option<OriginalVerifyPcieSource<'_, 'ctx>>,
        copy: &mut OriginalGpuStream<'ctx>,
    ) -> Result<()> {
        let context = self.bank.physical.context;
        self.bank.validate_context(context)?;
        cache.validate_file_source_context(context)?;
        copy.validate_context(context)?;
        let g = self.bank.geometry();
        let layout = PlanLayout::new(g.max_t * g.k);
        let cap = g.max_t * g.k;
        let a = self.bank.physical.mapped[11]
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .read_u32(0)?;
        if a >= self.ring {
            return Err(Error::InvalidQwenShape);
        }
        let ids = self.group_ids()?;
        // VRAM groups: a completed slot owned by the routed expert of every entry, in this layer.
        let mut vram = Vec::new();
        vram.try_reserve_exact(plan.vram.len()).map_err(|_| Error::HostAllocation)?;
        for (slot, entries) in &plan.vram {
            let (layer, expert) = cache.slot_owner(*slot).ok_or(Error::InvalidQwenShape)?;
            if layer != self.layer || entries.iter().any(|&i| ids.get(usize::from(i)).copied() != Some(expert as i32)) {
                return Err(Error::InvalidQwenShape);
            }
            let (handle, _) = cache.completed_slot(*slot)?;
            vram.push((handle.qwen_address(), entries.as_slice()));
        }
        // PCIe groups: staging slot q of this group's half, each the bank spans of that entry's expert.
        let per = staging_blobs_per_group(self.groups);
        let mut stride = 0usize;
        let spans = match &pcie {
            Some(source) => source.spans,
            None => &[],
        };
        if spans.len() != plan.pcie.len() || plan.pcie.len() > per.min(MAX_PCIE_FETCHES) {
            return Err(Error::InvalidQwenShape);
        }
        for (q, entries) in plan.pcie.iter().enumerate() {
            let s = &spans[q];
            let source = pcie.as_ref().ok_or(Error::InvalidQwenShape)?;
            if !source.bank.cache_context_matches(context)
                || !source.bank.eligible(s)
                || span_layer(&s[0]) != Some(self.layer)
                || entries.iter().any(|&i| ids.get(usize::from(i)).copied() != Some(s[0].expert() as i32))
            {
                return Err(Error::InvalidQwenShape);
            }
            let bytes = s.iter().try_fold(0usize, |n, x| n.checked_add(x.bytes().len()).ok_or(Error::InvalidSize))?;
            if bytes == 0 || bytes > g.max_expert_blob || (stride != 0 && bytes != stride) {
                return Err(Error::InvalidQwenShape);
            }
            stride = bytes;
        }
        let staging = if plan.pcie.is_empty() {
            0
        } else {
            self.bank.physical.span("staging", self.group * per * g.max_expert_blob, per * g.max_expert_blob)?
        };
        let kernel = self.bank.pcie_mode == 2;
        // The copy kernel (pcie mode 2) reads every PCIe expert's three spans through their device aliases: each must
        // have exactly the length the graphs copy for this layer.
        let mut aliases: Vec<[u64; 3]> = Vec::new();
        if kernel && !plan.pcie.is_empty() {
            let roles = self
                .bank
                .pcie_roles
                .as_ref()
                .and_then(|r| r.get(self.layer))
                .copied()
                .ok_or(Error::InvalidQwenShape)?;
            let source = pcie.as_ref().ok_or(Error::InvalidQwenShape)?;
            if 3 * plan.pcie.len() > cap {
                return Err(Error::InvalidQwenShape);
            }
            aliases.try_reserve_exact(spans.len()).map_err(|_| Error::HostAllocation)?;
            for s in spans {
                let mut a = [0u64; 3];
                for (r, part) in s.iter().enumerate() {
                    if part.bytes().len() != roles[r] {
                        return Err(Error::InvalidQwenShape);
                    }
                    a[r] = source.bank.pcie_alias(part)?;
                }
                aliases.push(a);
            }
        }
        let pcie_ptrs: Vec<(u64, &[u16])> = plan
            .pcie
            .iter()
            .enumerate()
            .map(|(q, e)| (if kernel { aliases[q][0] } else { staging + (q * stride) as u64 }, e.as_slice()))
            .collect();
        let mut block = encode_plan_block(&layout, cap, g.k, self.rows * g.k, &vram, &pcie_ptrs)?;
        // pcie mode 2: `ptr2[3 q + r]` = span r of PCIe group q; the graph's copy kernel stages them and rebases ptr2[q].
        for (q, a) in aliases.iter().enumerate() {
            for (r, &alias) in a.iter().enumerate() {
                let at = (layout.ptr2 + 2 * (3 * q + r)) * 4;
                block[at..at + 8].copy_from_slice(&alias.to_le_bytes());
            }
        }
        {
            let m = &self.bank.physical.mapped;
            let mut slot = m[14].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
            slot.as_mut().ok_or(Error::ContextPoisoned)?.write(self.group * layout.mapped_stride() * 4, &block)?;
            m[11]
                .try_borrow_mut()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .publish_u32(0, self.ring)?;
        }
        let flag_b = self.bank.physical.mapped[12]
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .host_address(0, 4)?;
        if kernel {
            // No host CUDA call inside the window (generate.cpp's reason for `--pcie-mode kernel`): the copy kernel
            // reads the registered bytes after flag B, so the bank stays retained until the window's fence.
            if !plan.pcie.is_empty() {
                self.bank.retain_pcie_source(Rc::clone(pcie.as_ref().ok_or(Error::InvalidQwenShape)?.bank))?;
            }
            return self.bank.physical.mapped[12]
                .try_borrow_mut()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .raise_u32(0, self.ring);
        }
        match pcie {
            None => self.bank.physical.mapped[12]
                .try_borrow_mut()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_mut()
                .ok_or(Error::ContextPoisoned)?
                .raise_u32(0, self.ring),
            Some(source) => {
                if !plan.pcie.is_empty() {
                    // The bank's registered bytes are read by the copy engine after this call returns: the bank
                    // stays retained by the verifier until the window's copy-stream fence.
                    self.bank.retain_pcie_source(Rc::clone(source.bank))?;
                }
                let (many, batch, write) = dma_options();
                if many {
                    let mut pieces: Vec<(u64, &[u8])> = Vec::new();
                    for (q, s) in spans.iter().enumerate() {
                        let mut offset = staging + (q * stride) as u64;
                        for part in s {
                            let bytes = source.bank.cache_source(part)?;
                            for (at, n) in source.bank.copy_pieces(bytes) {
                                pieces.push((offset + at as u64, &bytes[at..at + n]));
                            }
                            offset += bytes.len() as u64;
                        }
                    }
                    if !pieces.is_empty() {
                        copy.enqueue_copy_h2d_many(&pieces, batch)?;
                    }
                } else {
                    for (q, s) in spans.iter().enumerate() {
                        let mut offset = staging + (q * stride) as u64;
                        for part in s {
                            let bytes = source.bank.cache_source(part)?;
                            for (at, n) in source.bank.copy_pieces(bytes) {
                                copy.enqueue_copy_h2d(offset + at as u64, &bytes[at..at + n])?;
                            }
                            offset += bytes.len() as u64;
                        }
                    }
                }
                if write {
                    let device_b = self.bank.physical.mapped[12]
                        .try_borrow()
                        .map_err(|_| Error::InvalidQwenShape)?
                        .as_ref()
                        .ok_or(Error::ContextPoisoned)?
                        .address(0, 4)?;
                    return copy.enqueue_raise_flag(flag_b, device_b, self.ring);
                }
                copy.enqueue_raise_u32(flag_b, self.ring)
            }
        }
    }
}

/// DMA staging options (`--pcie-mode dma`), read once. All three are on by default except where noted (job 981: +6 % over the
/// per-piece path on the 5090): `LELEKA_PCIE_DMA_MANY=off` goes back to one driver entry per piece, `LELEKA_PCIE_DMA_BATCH=off` to one
/// `cuMemcpyBatchAsync`-free loop inside the entry, `LELEKA_PCIE_FLAGB=host` raises flag B with a host callback instead of
/// `cuStreamWriteValue32`. A driver without the batch / write calls takes the loop / host callback by itself.
///
/// The batch call is off by default on native Windows and under WSL2: on the RTX 3080 laptop `cuMemcpyBatchAsync_v2` from page-locked
/// host memory raises CUDA error 700 for any piece, source access order or registration flag, which killed the first decode window
/// of every request with a PCIe share (docs/windows.md, "PCIe tier on the laptop"; `pcie_copy_gpu_raw_batch_page_locked` repeats the
/// check). The stream write of flag B is also opt-in under WSL2 only. `=on` / `=write` force either call.
pub(crate) fn dma_options() -> (bool, bool, bool) {
    static OPTIONS: std::sync::OnceLock<(bool, bool, bool)> = std::sync::OnceLock::new();
    *OPTIONS.get_or_init(|| {
        let wsl = std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .is_ok_and(|v| v.to_ascii_lowercase().contains("microsoft"));
        dma_options_for(wsl, cfg!(windows), |name| std::env::var(name).unwrap_or_default())
    })
}

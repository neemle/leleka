//! STRA-338 size: the phases of `OriginalVerifyCpuSink::publish_gpu_plan`, extracted in call order.

use super::cpu_sink_publish_gpu_plan::dma_options;
use super::{
    Error, MAX_PCIE_FETCHES, OriginalExpertCache, OriginalGpuStream, OriginalVerifyGpuPlan, OriginalVerifyPcieSource,
    PlanEntryShape, PlanLayout, Rc, ResidentExpertBankSpan, Result, encode_plan_block, schedule, span_layer,
    staging_blobs_per_group,
};

type PcieSource<'a, 'ctx> = Option<&'a OriginalVerifyPcieSource<'a, 'ctx>>;
/// One resident slot of the plan: its device address and the entries it holds.
type VramRegion<'a> = (u64, &'a [u16]);

/// The PCIe spans of the source, or none without one.
pub(super) fn pcie_spans<'a>(pcie: Option<&OriginalVerifyPcieSource<'a, '_>>) -> &'a [[ResidentExpertBankSpan; 3]] {
    match pcie {
        Some(source) => source.spans,
        None => &[],
    }
}

impl<'ctx> schedule::OriginalVerifyCpuSink<'_, 'ctx> {
    /// Validates the contexts, refuses a group whose flag A already reached this ring; returns the plan layout,
    /// its entry capacity and the group's routed ids.
    pub(super) fn plan_preflight(
        &self,
        cache: &OriginalExpertCache<'ctx>,
        copy: &OriginalGpuStream<'ctx>,
    ) -> Result<(PlanLayout, usize, Vec<i32>)> {
        let context = self.bank.physical.context;
        self.bank.validate_context(context)?;
        cache.validate_file_source_context(context)?;
        copy.validate_context(context)?;
        let g = self.bank.geometry();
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
        Ok((PlanLayout::new(cap), cap, self.group_ids()?))
    }

    /// VRAM groups: a completed slot owned by the routed expert of every entry, in this layer.
    pub(super) fn plan_vram<'p>(
        &self,
        plan: &'p OriginalVerifyGpuPlan,
        cache: &OriginalExpertCache<'ctx>,
        ids: &[i32],
    ) -> Result<Vec<(u64, &'p [u16])>> {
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
        Ok(vram)
    }

    /// A resident-only window (`WindowPolicy::resident_only`) reads no PCIe or CPU leg: its plan must send each of
    /// the group's routed entries to exactly one VRAM group.
    pub(super) fn require_resident_only(&self, plan: &OriginalVerifyGpuPlan) -> Result<()> {
        if !self.bank.resident_only {
            return Ok(());
        }
        let mut covered = vec![false; self.rows * self.bank.geometry().k];
        for &entry in plan.vram.iter().flat_map(|(_, entries)| entries) {
            match covered.get_mut(usize::from(entry)) {
                Some(seen) if !*seen => *seen = true,
                _ => return Err(Error::UnsupportedQwenOperation),
            }
        }
        if !plan.pcie.is_empty() || covered.contains(&false) {
            return Err(Error::UnsupportedQwenOperation);
        }
        Ok(())
    }

    /// PCIe groups: staging slot q of this group's half, each the bank spans of that entry's expert; returns the
    /// common byte stride of the staged experts (zero without PCIe groups).
    pub(super) fn check_pcie(
        &self,
        plan: &OriginalVerifyGpuPlan,
        pcie: PcieSource<'_, 'ctx>,
        ids: &[i32],
    ) -> Result<usize> {
        let per = staging_blobs_per_group(self.groups, self.bank.geometry().staging_blobs);
        let mut stride = 0usize;
        let spans = pcie_spans(pcie);
        if spans.len() != plan.pcie.len() || plan.pcie.len() > per.min(MAX_PCIE_FETCHES) {
            return Err(Error::InvalidQwenShape);
        }
        for (q, entries) in plan.pcie.iter().enumerate() {
            let source = pcie.ok_or(Error::InvalidQwenShape)?;
            let bytes = self.pcie_entry_bytes(source, &spans[q], entries, ids)?;
            if stride != 0 && bytes != stride {
                return Err(Error::InvalidQwenShape);
            }
            stride = bytes;
        }
        Ok(stride)
    }

    /// One PCIe entry: the bank must be eligible and own the spans of exactly the routed expert of this layer.
    fn pcie_entry_bytes(
        &self,
        source: &OriginalVerifyPcieSource<'_, 'ctx>,
        s: &[ResidentExpertBankSpan; 3],
        entries: &[u16],
        ids: &[i32],
    ) -> Result<usize> {
        let context = self.bank.physical.context;
        if !source.bank.cache_context_matches(context)
            || !source.bank.eligible(s)
            || span_layer(&s[0]) != Some(self.layer)
            || entries.iter().any(|&i| ids.get(usize::from(i)).copied() != Some(s[0].expert() as i32))
        {
            return Err(Error::InvalidQwenShape);
        }
        let bytes = s.iter().try_fold(0usize, |n, x| n.checked_add(x.bytes().len()).ok_or(Error::InvalidSize))?;
        if bytes == 0 || bytes > self.bank.geometry().max_expert_blob {
            return Err(Error::InvalidQwenShape);
        }
        Ok(bytes)
    }

    /// Device address of this group's staging half, or zero without PCIe groups.
    pub(super) fn staging_base(&self, plan: &OriginalVerifyGpuPlan) -> Result<u64> {
        if plan.pcie.is_empty() {
            return Ok(0);
        }
        let per = staging_blobs_per_group(self.groups, self.bank.geometry().staging_blobs);
        let max_blob = self.bank.geometry().max_expert_blob;
        self.bank.physical.span("staging", self.group * per * max_blob, per * max_blob)
    }

    /// The device aliases of the PCIe spans; only the copy kernel (pcie mode 2) needs them.
    pub(super) fn kernel_aliases(
        &self,
        plan: &OriginalVerifyGpuPlan,
        pcie: PcieSource<'_, 'ctx>,
        cap: usize,
        kernel: bool,
    ) -> Result<Vec<[u64; 3]>> {
        if kernel && !plan.pcie.is_empty() { self.pcie_aliases(plan, pcie, cap) } else { Ok(Vec::new()) }
    }

    /// The copy kernel (pcie mode 2) reads every PCIe expert's three spans through their device aliases: each must
    /// have exactly the length the graphs copy for this layer.
    pub(super) fn pcie_aliases(
        &self,
        plan: &OriginalVerifyGpuPlan,
        pcie: PcieSource<'_, 'ctx>,
        cap: usize,
    ) -> Result<Vec<[u64; 3]>> {
        let mut aliases: Vec<[u64; 3]> = Vec::new();
        let roles =
            self.bank.pcie_roles.as_ref().and_then(|r| r.get(self.layer)).copied().ok_or(Error::InvalidQwenShape)?;
        let source = pcie.ok_or(Error::InvalidQwenShape)?;
        if 3 * plan.pcie.len() > cap {
            return Err(Error::InvalidQwenShape);
        }
        aliases.try_reserve_exact(source.spans.len()).map_err(|_| Error::HostAllocation)?;
        for s in source.spans {
            let mut a = [0u64; 3];
            for (r, part) in s.iter().enumerate() {
                if part.bytes().len() != roles[r] {
                    return Err(Error::InvalidQwenShape);
                }
                a[r] = source.bank.pcie_alias(part)?;
            }
            aliases.push(a);
        }
        Ok(aliases)
    }

    /// Encodes the plan block; pcie mode 2: `ptr2[3 q + r]` = span r of PCIe group q, which the graph's copy kernel
    /// stages while it rebases ptr2[q].
    pub(super) fn build_plan_block(
        &self,
        plan: &OriginalVerifyGpuPlan,
        layout: &PlanLayout,
        (vram, aliases): (&[VramRegion<'_>], &[[u64; 3]]),
        (kernel, staging, stride): (bool, u64, usize),
    ) -> Result<Vec<u8>> {
        let g = self.bank.geometry();
        let (cap, k) = (g.max_t * g.k, g.k);
        let pcie_ptrs: Vec<(u64, &[u16])> = plan
            .pcie
            .iter()
            .enumerate()
            .map(|(q, e)| (if kernel { aliases[q][0] } else { staging + (q * stride) as u64 }, e.as_slice()))
            .collect();
        let mut block =
            encode_plan_block(layout, PlanEntryShape { cap, k, n_entries: self.rows * k }, vram, &pcie_ptrs)?;
        for (q, a) in aliases.iter().enumerate() {
            for (r, &alias) in a.iter().enumerate() {
                let at = (layout.ptr2 + 2 * (3 * q + r)) * 4;
                block[at..at + 8].copy_from_slice(&alias.to_le_bytes());
            }
        }
        Ok(block)
    }

    /// Writes the plan block into the group's mapped slot and raises flag A.
    pub(super) fn publish_plan_block(&self, layout: &PlanLayout, block: &[u8]) -> Result<()> {
        let m = &self.bank.physical.mapped;
        let mut slot = m[14].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?;
        slot.as_mut().ok_or(Error::ContextPoisoned)?.write(self.group * layout.mapped_stride() * 4, block)?;
        m[11]
            .try_borrow_mut()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .publish_u32(0, self.ring)
    }

    /// Raises flag B from the host at once.
    fn raise_flag_b(&self) -> Result<()> {
        self.bank.physical.mapped[12]
            .try_borrow_mut()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .raise_u32(0, self.ring)
    }

    /// Raises flag B: at once for the copy kernel (no host CUDA call inside the window, so the bank stays retained
    /// until the window's fence) or without a PCIe source; otherwise after the DMA staging copies on `copy`.
    pub(super) fn raise_after_staging(
        &mut self,
        plan: &OriginalVerifyGpuPlan,
        pcie: Option<OriginalVerifyPcieSource<'_, 'ctx>>,
        copy: &mut OriginalGpuStream<'ctx>,
        (kernel, staging, stride): (bool, u64, usize),
    ) -> Result<()> {
        let flag_b = self.flag_b_host_address()?;
        if flag_b_route(kernel, pcie.is_some()) == FlagBRoute::AtOnce {
            self.retain_for_copy_kernel(plan, pcie.as_ref(), kernel)?;
            return self.raise_flag_b();
        }
        let source = pcie.ok_or(Error::InvalidQwenShape)?;
        if !plan.pcie.is_empty() {
            // The bank's registered bytes are read by the copy engine after this call returns: the bank
            // stays retained by the verifier until the window's copy-stream fence.
            self.bank.retain_pcie_source(Rc::clone(source.bank))?;
        }
        let (many, batch, write) = dma_options();
        stage_pcie(copy, &source, (staging, stride), (many, batch))?;
        self.raise_after_copies(copy, flag_b, write)
    }

    /// The copy kernel reads the bank's registered bytes inside the graph: the bank stays retained until the window's
    /// fence.
    fn retain_for_copy_kernel(
        &mut self,
        plan: &OriginalVerifyGpuPlan,
        pcie: Option<&OriginalVerifyPcieSource<'_, 'ctx>>,
        kernel: bool,
    ) -> Result<()> {
        if !kernel || plan.pcie.is_empty() {
            return Ok(());
        }
        self.bank.retain_pcie_source(Rc::clone(pcie.ok_or(Error::InvalidQwenShape)?.bank))
    }

    /// Queues the flag B write behind the staging copies: a stream write when supported, else a host callback.
    fn raise_after_copies(&self, copy: &mut OriginalGpuStream<'ctx>, flag_b: usize, write: bool) -> Result<()> {
        if write {
            let device_b = self.flag_b_device_address()?;
            return copy.enqueue_raise_flag(flag_b, device_b, self.ring);
        }
        copy.enqueue_raise_u32(flag_b, self.ring)
    }

    fn flag_b_host_address(&self) -> Result<usize> {
        self.bank.physical.mapped[12]
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .host_address(0, 4)
    }

    fn flag_b_device_address(&self) -> Result<u64> {
        self.bank.physical.mapped[12]
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .address(0, 4)
    }
}

/// Where a group's flag B is raised from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FlagBRoute {
    /// From the host at once.
    AtOnce,
    /// Queued on the copy stream behind the group's staging copies, so it lands only after them.
    BehindStagingCopies,
}

/// The route of flag B for one group. Only a group staged by DMA waits for its copies; the copy kernel and a group
/// without a PCIe source raise at once. Flag B is one monotone ring word shared by the groups of a window, so a window
/// must not mix a staged group with an at-once group: the at-once raise of a later ring value would announce the
/// earlier group's copies as landed. The product never mixes them: whether a PCIe source exists is `pcie_num > 0` of
/// the round (`decode_parts.rs`), the same for every group of every window of that round.
pub(super) const fn flag_b_route(copy_kernel: bool, has_pcie_source: bool) -> FlagBRoute {
    if copy_kernel || !has_pcie_source { FlagBRoute::AtOnce } else { FlagBRoute::BehindStagingCopies }
}

/// Enqueues the host-to-device copies of every PCIe expert's spans into its staging slot: one batched call for all
/// pieces (`many`), or one per piece.
fn stage_pcie<'ctx>(
    copy: &mut OriginalGpuStream<'ctx>,
    source: &OriginalVerifyPcieSource<'_, 'ctx>,
    (staging, stride): (u64, usize),
    (many, batch): (bool, bool),
) -> Result<()> {
    if many {
        return stage_pcie_many(copy, source, (staging, stride), batch);
    }
    for (q, s) in source.spans.iter().enumerate() {
        let mut offset = staging + (q * stride) as u64;
        for part in s {
            let bytes = source.bank.cache_source(part)?;
            for (at, n) in source.bank.copy_pieces(bytes) {
                copy.enqueue_copy_h2d(offset + at as u64, &bytes[at..at + n])?;
            }
            offset += bytes.len() as u64;
        }
    }
    Ok(())
}

fn stage_pcie_many<'ctx>(
    copy: &mut OriginalGpuStream<'ctx>,
    source: &OriginalVerifyPcieSource<'_, 'ctx>,
    (staging, stride): (u64, usize),
    batch: bool,
) -> Result<()> {
    let mut pieces: Vec<(u64, &[u8])> = Vec::new();
    for (q, s) in source.spans.iter().enumerate() {
        collect_pieces(source, s, staging + (q * stride) as u64, &mut pieces)?;
    }
    if !pieces.is_empty() {
        copy.enqueue_copy_h2d_many(&pieces, batch)?;
    }
    Ok(())
}

fn collect_pieces<'a>(
    source: &'a OriginalVerifyPcieSource<'_, '_>,
    s: &[ResidentExpertBankSpan; 3],
    mut offset: u64,
    pieces: &mut Vec<(u64, &'a [u8])>,
) -> Result<()> {
    for part in s {
        let bytes = source.bank.cache_source(part)?;
        for (at, n) in source.bank.copy_pieces(bytes) {
            pieces.push((offset + at as u64, &bytes[at..at + n]));
        }
        offset += bytes.len() as u64;
    }
    Ok(())
}

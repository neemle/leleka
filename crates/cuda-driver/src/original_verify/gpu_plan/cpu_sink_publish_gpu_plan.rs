//! Publishing of a group's GPU plan from the CPU sink: capacity and group-id accessors, publish_gpu_plan (flag A, PCIe
//! share staged by DMA, flag B), and the DMA option switches with their platform defaults.

use super::{
    Error, OriginalExpertCache, OriginalGpuStream, OriginalVerifyGpuPlan, OriginalVerifyPcieSource, Result,
    dma_options_for, schedule, staging_blobs_per_group,
};

impl<'ctx> schedule::OriginalVerifyCpuSink<'_, 'ctx> {
    /// The plan block's entry capacity (`GpuPlanSink::cap` = `max_t * k`).
    pub fn plan_capacity(&self) -> usize {
        let g = self.bank.geometry();
        g.max_t * g.k
    }
    /// Staging blobs of this group (`staging_cap`: 16, or 8 in a split window).
    pub fn staging_capacity(&self) -> usize {
        staging_blobs_per_group(self.groups, self.bank.geometry().staging_blobs)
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
        let (layout, cap, ids) = self.plan_preflight(cache, copy)?;
        self.require_resident_only(plan)?;
        super::plan_tier_tally::tally(self.layer, plan, &ids);
        let vram = self.plan_vram(plan, cache, &ids)?;
        let stride = self.check_pcie(plan, pcie.as_ref(), &ids)?;
        let staging = self.staging_base(plan)?;
        let kernel = self.bank.pcie_mode == 2;
        let aliases = self.kernel_aliases(plan, pcie.as_ref(), cap, kernel)?;
        let block = self.build_plan_block(plan, &layout, (&vram, &aliases), (kernel, staging, stride))?;
        self.publish_plan_block(&layout, &block)?;
        self.raise_after_staging(plan, pcie, copy, (kernel, staging, stride))
    }
}

/// DMA staging options (`--pcie-mode dma`), read once. All three are on by default except where noted (job 981: +6 %
/// over the per-piece path on the 5090): `LELEKA_PCIE_DMA_MANY=off` goes back to one driver entry per piece,
/// `LELEKA_PCIE_DMA_BATCH=off` to one `cuMemcpyBatchAsync`-free loop inside the entry, `LELEKA_PCIE_FLAGB=host`
/// raises flag B with a host callback instead of `cuStreamWriteValue32`. A driver without the batch / write calls
/// takes the loop / host callback by itself.
///
/// The batch call is off by default on native Windows and under WSL2: on the RTX 3080 laptop `cuMemcpyBatchAsync_v2`
/// from page-locked host memory raises CUDA error 700 for any piece, source access order or registration flag, which
/// killed the first decode window of every request with a PCIe share
/// (`pcie_copy_gpu_raw_batch_page_locked` repeats the check). The stream write of flag B is also opt-in under WSL2
/// only. `=on` / `=write` force either call.
pub(crate) fn dma_options() -> (bool, bool, bool) {
    crate::settings::DMA_OPTIONS.get()
}

/// The options as this host and the process environment give them (what `settings::DMA_OPTIONS` caches).
pub(crate) fn dma_options_from_host() -> (bool, bool, bool) {
    let wsl = std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .is_ok_and(|v| v.to_ascii_lowercase().contains("microsoft"));
    dma_options_for(wsl, cfg!(windows), |name| crate::settings::var(name).unwrap_or_default())
}

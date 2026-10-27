//! The pool's GPU half of a verify-window layer group (expert_source.cpp `expert_pool_dispatch_multi`, plan
//! v0.3 P6, and verify.cpp `Verifier::publish_plan` / `Verifier::fetch_dma`).
//!
//! The pool decides, on THIS layer's routed ids, which distinct experts the GPU computes: the ones resident
//! in the VRAM tier (`OriginalExpertCache` slots) and a PCIe share of the missed ones (staged into the
//! window's `staging` span by DMA on the verifier's copy stream). The plan block it publishes is the literal
//! `GpuPlanSink` layout (`PlanLayout`): `counts = [vram groups, gpu entries, pcie groups, 0]`, `start`,
//! `dst`, `tok`, the u64 `ptr` / `ptr2` arrays and `start2`. Flag A is raised once the block is written (the
//! graph then copies it to the device and runs the VRAM groups while the CPU computes its misses); flag B
//! rises once the PCIe blobs have landed (a host function on the copy stream after the copies, the
//! `cudaLaunchHostFunc` of `fetch_dma`), or at once when nothing is staged.
//!
//! Every pointer comes from an owner, never from the caller: a VRAM group names a cache slot whose fill has
//! completed and whose owner is the routed expert of every entry of the group (checked against the mapped ids
//! the doorbell published), a PCIe group names the three registered bank spans of that same expert.
use super::*;
use super::window_plan::{PlanLayout, staging_blobs_per_group};
use crate::{MappedExpertBank, OriginalExpertCache, OriginalGpuStream};
use leleka_model_format::qwen4exp::{ResidentExpertBankSpan, TensorRole};

/// `dma_src[64]` / `pcie_i0[64]`: the most PCIe groups one layer group may stage.
pub const MAX_PCIE_FETCHES: usize = 64;

/// One window group's GPU share: the VRAM groups (a cache slot and the entries `row * k + j` that routed to
/// its expert, ascending) in routing order, then the PCIe groups (staging slot `q` = position) likewise.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OriginalVerifyGpuPlan {
    vram: Vec<(usize, Vec<u16>)>,
    pcie: Vec<Vec<u16>>,
}
impl OriginalVerifyGpuPlan {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push_vram(&mut self, slot: usize, entries: Vec<u16>) {
        self.vram.push((slot, entries));
    }
    pub fn push_pcie(&mut self, entries: Vec<u16>) {
        self.pcie.push(entries);
    }
    pub fn vram(&self) -> &[(usize, Vec<u16>)] {
        &self.vram
    }
    pub fn pcie(&self) -> &[Vec<u16>] {
        &self.pcie
    }
    /// Entries the GPU computes (`counts[1]`).
    pub fn entries(&self) -> usize {
        self.vram.iter().map(|(_, e)| e.len()).sum::<usize>() + self.pcie.iter().map(Vec::len).sum::<usize>()
    }
    pub fn is_empty(&self) -> bool {
        self.vram.is_empty() && self.pcie.is_empty()
    }
}

/// The registered source of the plan's PCIe groups: `spans[q]` are the gate/up/down spans of PCIe group `q`'s
/// expert. `Some` also routes flag B through the copy stream even when nothing is staged, so the flag only
/// ever rises in copy-stream order once a window stages anything.
pub struct OriginalVerifyPcieSource<'s, 'ctx> {
    pub bank: &'s Rc<MappedExpertBank<'ctx>>,
    pub spans: &'s [[ResidentExpertBankSpan; 3]],
}

/// The literal `GpuPlanSink` writes of one group into a `layout.words` int32 block (little-endian bytes):
/// VRAM groups first (`ptr`, `start`), `start[groups] = entries`, then the PCIe groups (`ptr2`, `start2`),
/// `start2[fetches] = entries`, and the counts. `dst[e] = i`, `tok[e] = i / k`. Refuses an entry outside the
/// group's `n_entries`, a repeated entry, an empty group, and more groups or entries than the block holds.
pub(crate) fn encode_plan_block(
    layout: &PlanLayout,
    cap: usize,
    k: usize,
    n_entries: usize,
    vram: &[(u64, &[u16])],
    pcie: &[(u64, &[u16])],
) -> Result<Vec<u8>> {
    if k == 0 || n_entries > cap || n_entries > 128 || vram.len() > cap || pcie.len() > cap.min(MAX_PCIE_FETCHES) {
        return Err(Error::InvalidQwenShape);
    }
    let mut words = vec![0i32; layout.words];
    let mut seen = [false; 128];
    let mut entries = 0usize;
    let put_u64 = |words: &mut Vec<i32>, at: usize, value: u64| {
        words[at] = value as u32 as i32;
        words[at + 1] = (value >> 32) as u32 as i32;
    };
    let mut add_entries = |words: &mut Vec<i32>, list: &[u16], entries: &mut usize| -> Result<()> {
        if list.is_empty() {
            return Err(Error::InvalidQwenShape);
        }
        for &i in list {
            let i = usize::from(i);
            if i >= n_entries || std::mem::replace(&mut seen[i], true) || *entries >= cap {
                return Err(Error::InvalidQwenShape);
            }
            words[layout.dst + *entries] = i as i32;
            words[layout.tok + *entries] = (i / k) as i32;
            *entries += 1;
        }
        Ok(())
    };
    for (g, (ptr, list)) in vram.iter().enumerate() {
        if *ptr == 0 {
            return Err(Error::InvalidQwenShape);
        }
        put_u64(&mut words, layout.ptr + 2 * g, *ptr);
        words[layout.start + g] = entries as i32;
        add_entries(&mut words, list, &mut entries)?;
    }
    words[layout.start + vram.len()] = entries as i32;
    for (q, (ptr, list)) in pcie.iter().enumerate() {
        if *ptr == 0 {
            return Err(Error::InvalidQwenShape);
        }
        put_u64(&mut words, layout.ptr2 + 2 * q, *ptr);
        words[layout.start2 + q] = entries as i32;
        add_entries(&mut words, list, &mut entries)?;
    }
    words[layout.start2 + pcie.len()] = entries as i32;
    words[layout.counts] = vram.len() as i32;
    words[layout.counts + 1] = entries as i32;
    words[layout.counts + 2] = pcie.len() as i32;
    Ok(words.iter().flat_map(|w| w.to_le_bytes()).collect())
}

fn span_layer(span: &ResidentExpertBankSpan) -> Option<usize> {
    match span.role() {
        TensorRole::Layer { layer, .. } => Some(usize::from(layer)),
        _ => None,
    }
}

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
    fn group_ids(&self) -> Result<Vec<i32>> {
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
        let a = self.bank.physical.mapped[11].try_borrow().map_err(|_| Error::InvalidQwenShape)?.as_ref().ok_or(Error::ContextPoisoned)?.read_u32(0)?;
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
            let roles = self.bank.pcie_roles.as_ref().and_then(|r| r.get(self.layer)).copied().ok_or(Error::InvalidQwenShape)?;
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
            m[11].try_borrow_mut().map_err(|_| Error::InvalidQwenShape)?.as_mut().ok_or(Error::ContextPoisoned)?.publish_u32(0, self.ring)?;
        }
        let flag_b = self.bank.physical.mapped[12].try_borrow().map_err(|_| Error::InvalidQwenShape)?.as_ref().ok_or(Error::ContextPoisoned)?.host_address(0, 4)?;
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
        let wsl = std::fs::read_to_string("/proc/sys/kernel/osrelease").is_ok_and(|v| v.to_ascii_lowercase().contains("microsoft"));
        dma_options_for(wsl, cfg!(windows), |name| std::env::var(name).unwrap_or_default())
    })
}

/// `dma_options` for a platform and an environment: `wsl` (WSL2 passthrough) makes the batch copy and the stream write opt-in,
/// `windows` (native) the batch copy only.
fn dma_options_for(wsl: bool, windows: bool, env: impl Fn(&str) -> String) -> (bool, bool, bool) {
    let default = |name: &str, off_by_default: bool| match env(name).as_str() {
        "on" | "write" => true,
        "off" | "host" => false,
        _ => !off_by_default,
    };
    (env("LELEKA_PCIE_DMA_MANY") != "off", default("LELEKA_PCIE_DMA_BATCH", wsl || windows), default("LELEKA_PCIE_FLAGB", wsl) && env("LELEKA_PCIE_FLAGB") != "host")
}

// Model-free GPU smoke of the PCIe staging copy: pageable / page-locked / mixed sources, one call per piece and the batch call.
#[cfg(all(test, feature = "cuda-driver", any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]
#[path = "original_pcie_copy_gpu_smoke.rs"]
mod pcie_copy_smoke;

#[cfg(test)]
mod tests {
    use super::*;

    fn words(bytes: &[u8]) -> Vec<i32> {
        bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    #[test]
    fn the_batch_copy_is_off_on_windows_and_wsl_and_the_switches_still_force_it() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |name: &str| pairs.iter().find(|p| p.0 == name).map_or(String::new(), |p| p.1.to_string());
        // (many, batch, flag B by stream write)
        assert_eq!(dma_options_for(false, false, env(&[])), (true, true, true), "Linux keeps everything on");
        assert_eq!(dma_options_for(false, true, env(&[])), (true, false, true), "native Windows: no batch, stream write kept");
        assert_eq!(dma_options_for(true, false, env(&[])), (true, false, false), "WSL2: neither");
        assert_eq!(dma_options_for(false, true, env(&[("LELEKA_PCIE_DMA_BATCH", "on")])).1, true);
        assert_eq!(dma_options_for(true, false, env(&[("LELEKA_PCIE_FLAGB", "write")])).2, true);
        assert_eq!(dma_options_for(false, false, env(&[("LELEKA_PCIE_DMA_BATCH", "off"), ("LELEKA_PCIE_DMA_MANY", "off"), ("LELEKA_PCIE_FLAGB", "host")])), (false, false, false));
    }

    #[test]
    fn the_block_is_the_literal_gpu_plan_sink_carve() {
        // a 3-row group of a max_t = 4 window: cap = 40, 30 entries
        let layout = PlanLayout::new(40);
        let vram: Vec<(u64, &[u16])> = vec![(0x1000, &[0, 13]), (0x2000, &[5])];
        let pcie: Vec<(u64, &[u16])> = vec![(0x9000, &[2, 21, 27]), (0x9800, &[29])];
        let w = words(&encode_plan_block(&layout, 40, 10, 30, &vram, &pcie).unwrap());
        assert_eq!(w.len(), layout.words);
        assert_eq!(&w[..4], &[2, 7, 2, 0], "vram groups, gpu entries, pcie groups");
        assert_eq!(&w[layout.start..layout.start + 3], &[0, 2, 3]);
        assert_eq!(&w[layout.dst..layout.dst + 7], &[0, 13, 5, 2, 21, 27, 29]);
        assert_eq!(&w[layout.tok..layout.tok + 7], &[0, 1, 0, 0, 2, 2, 2]);
        let u64_at = |at: usize| (w[at] as u32 as u64) | ((w[at + 1] as u32 as u64) << 32);
        assert_eq!((u64_at(layout.ptr), u64_at(layout.ptr + 2)), (0x1000, 0x2000));
        assert_eq!((u64_at(layout.ptr2), u64_at(layout.ptr2 + 2)), (0x9000, 0x9800));
        assert_eq!(&w[layout.start2..layout.start2 + 3], &[3, 6, 7]);
    }

    #[test]
    fn an_empty_plan_is_the_run_loops_empty_plan() {
        let layout = PlanLayout::new(80);
        let w = words(&encode_plan_block(&layout, 80, 10, 80, &[], &[]).unwrap());
        assert!(w.iter().all(|&x| x == 0));
    }

    #[test]
    fn a_corrupt_plan_is_refused_not_repaired() {
        let layout = PlanLayout::new(40);
        let one = |e: &'static [u16]| vec![(0x1000u64, e)];
        // entry outside the group's rows, repeated within and across groups, empty group, null pointer
        assert!(encode_plan_block(&layout, 40, 10, 20, &one(&[20]), &[]).is_err());
        assert!(encode_plan_block(&layout, 40, 10, 20, &one(&[3, 3]), &[]).is_err());
        assert!(encode_plan_block(&layout, 40, 10, 20, &one(&[3]), &one(&[3])).is_err());
        assert!(encode_plan_block(&layout, 40, 10, 20, &one(&[]), &[]).is_err());
        assert!(encode_plan_block(&layout, 40, 10, 20, &[(0, &[1])], &[]).is_err());
        // more entries than the block holds
        assert!(encode_plan_block(&layout, 40, 10, 50, &[], &[]).is_err());
    }
}

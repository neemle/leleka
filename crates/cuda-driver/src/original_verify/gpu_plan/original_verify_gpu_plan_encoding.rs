//! `OriginalVerifyGpuPlan`: pushing VRAM and PCIe entries, and the encoding of a plan block (`encode_plan_block`,
//! `PlanWriter`).
//! Apart from `original_verify_gpu_plan.rs`, which holds the plan types.

use super::{Error, MAX_PCIE_FETCHES, OriginalVerifyGpuPlan, PlanLayout, ResidentExpertBankSpan, Result, TensorRole};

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

/// The entry geometry of one group's plan block: the most entries the block holds (`cap`), the routed experts per row
/// (`k`) and the entries the group's rows route (`n_entries`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanEntryShape {
    pub cap: usize,
    pub k: usize,
    pub n_entries: usize,
}

/// The literal `GpuPlanSink` writes of one group into a `layout.words` int32 block (little-endian bytes):
/// VRAM groups first (`ptr`, `start`), `start[groups] = entries`, then the PCIe groups (`ptr2`, `start2`),
/// `start2[fetches] = entries`, and the counts. `dst[e] = i`, `tok[e] = i / k`. Refuses an entry outside the
/// group's `n_entries`, a repeated entry, an empty group, and more groups or entries than the block holds.
pub(crate) fn encode_plan_block(
    layout: &PlanLayout,
    shape: PlanEntryShape,
    vram: &[(u64, &[u16])],
    pcie: &[(u64, &[u16])],
) -> Result<Vec<u8>> {
    let PlanEntryShape { cap, k, n_entries } = shape;
    if k == 0 || n_entries > cap || n_entries > 128 || vram.len() > cap || pcie.len() > cap.min(MAX_PCIE_FETCHES) {
        return Err(Error::InvalidQwenShape);
    }
    let mut w =
        PlanWriter { layout, cap, k, n_entries, words: vec![0i32; layout.words], seen: [false; 128], entries: 0 };
    for (g, (ptr, list)) in vram.iter().enumerate() {
        w.group((layout.ptr + 2 * g, layout.start + g), *ptr, list)?;
    }
    w.words[layout.start + vram.len()] = w.entries as i32;
    for (q, (ptr, list)) in pcie.iter().enumerate() {
        w.group((layout.ptr2 + 2 * q, layout.start2 + q), *ptr, list)?;
    }
    w.words[layout.start2 + pcie.len()] = w.entries as i32;
    w.words[layout.counts] = vram.len() as i32;
    w.words[layout.counts + 1] = w.entries as i32;
    w.words[layout.counts + 2] = pcie.len() as i32;
    Ok(w.words.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// The plan block under construction: words, the entries already taken and their count.
struct PlanWriter<'a> {
    layout: &'a PlanLayout,
    cap: usize,
    k: usize,
    n_entries: usize,
    words: Vec<i32>,
    seen: [bool; 128],
    entries: usize,
}

impl PlanWriter<'_> {
    fn put_u64(&mut self, at: usize, value: u64) {
        self.words[at] = value as u32 as i32;
        self.words[at + 1] = (value >> 32) as u32 as i32;
    }

    /// Takes each entry of the group once: `dst[e] = i`, `tok[e] = i / k`.
    fn add_entries(&mut self, list: &[u16]) -> Result<()> {
        if list.is_empty() {
            return Err(Error::InvalidQwenShape);
        }
        for &i in list {
            let i = usize::from(i);
            if i >= self.n_entries || std::mem::replace(&mut self.seen[i], true) || self.entries >= self.cap {
                return Err(Error::InvalidQwenShape);
            }
            self.words[self.layout.dst + self.entries] = i as i32;
            self.words[self.layout.tok + self.entries] = (i / self.k) as i32;
            self.entries += 1;
        }
        Ok(())
    }

    /// One group: its pointer words, its start index and its entries.
    fn group(&mut self, (ptr_at, start_at): (usize, usize), ptr: u64, list: &[u16]) -> Result<()> {
        if ptr == 0 {
            return Err(Error::InvalidQwenShape);
        }
        self.put_u64(ptr_at, ptr);
        self.words[start_at] = self.entries as i32;
        self.add_entries(list)
    }
}

pub(super) fn span_layer(span: &ResidentExpertBankSpan) -> Option<usize> {
    match span.role() {
        TensorRole::Layer { layer, .. } => Some(usize::from(layer)),
        _ => None,
    }
}

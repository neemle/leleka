//! Moved out of the parent module by STRA-338: impl OriginalVerifyGpuPlan, fn encode_plan_block, fn span_layer.

#[allow(unused_imports)]
use super::*;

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

pub(super) fn span_layer(span: &ResidentExpertBankSpan) -> Option<usize> {
    match span.role() {
        TensorRole::Layer { layer, .. } => Some(usize::from(layer)),
        _ => None,
    }
}

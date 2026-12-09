//! Host-side views of a MappedExpertBank: cache sources and page-aligned pieces of an expert, and pin_resident,
//! which page-locks the ranked hot experts within a byte budget (round, merge, register) and unwinds on failure.

use super::{
    Context, Error, LayerRole, MappedExpertBank, PAGE, RegisteredBank, ResidentExpertBankSpan, Result, TensorRole, api,
    combine, size_of,
};

impl<'ctx> MappedExpertBank<'ctx> {
    pub(crate) fn cache_context_matches(&self, context: &Context<'_>) -> bool {
        !self.closed && std::ptr::eq(self.context, context)
    }
    /// Validate the retained registered owner before the literal queued H2D
    /// cache fill. The device alias is deliberately not exported to runtime.
    pub(crate) fn cache_source(&self, span: &ResidentExpertBankSpan) -> Result<&[u8]> {
        self.check(span)?;
        let layer = match span.role() {
            TensorRole::Layer { layer, .. } => layer,
            _ => return Err(Error::InvalidSize),
        };
        let role = match span.role() {
            TensorRole::Layer { role, .. } => role,
            _ => return Err(Error::InvalidSize),
        };
        let n = usize::from(layer) * 3
            + match role {
                LayerRole::FfnGateExperts => 0,
                LayerRole::FfnUpExperts => 1,
                LayerRole::FfnDownExperts => 2,
                _ => return Err(Error::InvalidSize),
            };
        let bank = self.banks.get(n).ok_or(Error::InvalidSize)?;
        let end = span.offset().checked_add(span.bytes().len()).ok_or(Error::InvalidSize)?;
        bank.member.bytes().get(span.offset()..end).ok_or(Error::InvalidSize)
    }
    /// The 4 KiB-aligned superset of `cache_source(span)` inside the same registered tensor and the offset of the span
    /// in it (claude/ledger): the DMA engine reads host memory ~15 % faster from page-aligned runs (the expert pieces
    /// start at `expert * piece_bytes`, i.e. at arbitrary offsets; job 907/9051 and the CUPTI ledger: 36-40 GB/s
    /// unaligned, 47-50 aligned). The superset is clamped to the tensor (a registered range), so it never reads outside
    /// the bank.
    pub(crate) fn cache_source_aligned(&self, span: &ResidentExpertBankSpan) -> Result<(&[u8], usize)> {
        let exact = self.cache_source(span)?;
        let layer = match span.role() {
            TensorRole::Layer { layer, .. } => layer,
            _ => return Err(Error::InvalidSize),
        };
        let role = match span.role() {
            TensorRole::Layer { role, .. } => role,
            _ => return Err(Error::InvalidSize),
        };
        let n = usize::from(layer) * 3
            + match role {
                LayerRole::FfnGateExperts => 0,
                LayerRole::FfnUpExperts => 1,
                LayerRole::FfnDownExperts => 2,
                _ => return Err(Error::InvalidSize),
            };
        let member = self.banks.get(n).ok_or(Error::InvalidSize)?.member.bytes();
        let base = member.as_ptr() as usize;
        let (start, end) = (exact.as_ptr() as usize, exact.as_ptr() as usize + exact.len());
        let a = (start & !(PAGE - 1)).max(base);
        let b = ((end + PAGE - 1) & !(PAGE - 1)).min(base + member.len());
        if a > start || b < end {
            return Err(Error::InvalidSize);
        }
        Ok((&member[a - base..b - base], start - a))
    }
    pub(crate) fn retained_span_handle(&self, span: &ResidentExpertBankSpan) -> Result<crate::ffi::BufferHandle> {
        crate::ffi::BufferHandle::registered_bank_alias(self.alias(span)?, span.bytes().len())
    }
    pub fn page_overhead_bytes(&self) -> usize {
        self.page_charge
    }
    pub fn source_bytes(&self) -> u64 {
        self.lease.source_bytes()
    }
    pub fn metadata_bytes(&self) -> usize {
        size_of::<Self>() + 2 * size_of::<usize>() + self.banks.capacity() * size_of::<RegisteredBank>()
    }
    /// Trunk layers that have routed experts.
    pub fn layers(&self) -> usize {
        self.banks.len() / 3
    }
    /// Routed experts of every layer.
    pub fn experts(&self) -> usize {
        self.banks.first().map_or(0, |bank| bank.member.experts())
    }
    /// The bank has routed experts for this layer and expert.
    fn holds(&self, layer: u8, expert: u32) -> bool {
        self.banks
            .get(usize::from(layer) * 3)
            .is_some_and(|bank| (expert as usize) < bank.member.experts())
    }
    /// The gate/up/down host ranges (address, length) of `expert` of `layer`: the members hold the model's experts as
    /// equal per-expert extents in id order (the same extents `cache_source` returns for that expert's spans).
    pub(crate) fn expert_pieces(&self, layer: u8, expert: u32) -> Result<[(usize, usize); 3]> {
        if self.closed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if !self.holds(layer, expert) {
            return Err(Error::InvalidSize);
        }
        let mut pieces = [(0usize, 0usize); 3];
        for (role, piece) in pieces.iter_mut().enumerate() {
            let member = &self.banks[usize::from(layer) * 3 + role].member;
            let bytes = member.bytes();
            if !bytes.len().is_multiple_of(member.experts()) {
                return Err(Error::InvalidSize);
            }
            let each = bytes.len() / member.experts();
            *piece = (bytes.as_ptr() as usize + expert as usize * each, each);
        }
        Ok(pieces)
    }
    /// `expert_pieces` as 4 KiB-aligned supersets clamped to the member: (address, length, lead) where `lead` is the
    /// offset of the exact piece inside the superset (claude/ledger; the stream issuer copies the superset and reads
    /// the piece at `lead`).
    pub(crate) fn expert_pieces_aligned(&self, layer: u8, expert: u32) -> Result<[(usize, usize, usize); 3]> {
        let exact = self.expert_pieces(layer, expert)?;
        let mut out = [(0usize, 0usize, 0usize); 3];
        for (role, piece) in out.iter_mut().enumerate() {
            let member = self.banks[usize::from(layer) * 3 + role].member.bytes();
            let base = member.as_ptr() as usize;
            let (start, end) = (exact[role].0, exact[role].0 + exact[role].1);
            let a = (start & !(PAGE - 1)).max(base);
            let b = ((end + PAGE - 1) & !(PAGE - 1)).min(base + member.len());
            *piece = (a, b - a, start - a);
        }
        Ok(out)
    }
    /// True for the low-RAM source: pageable file-mapped banks, no device aliases (see the field).
    pub fn pageable(&self) -> bool {
        self.pageable
    }

    /// The low-RAM resident budget (generate.cpp `--resident-budget-gib` / `--resident-experts`,
    /// `FileExpertSource::pin_cache_complement`): keep the experts `ranked` (hottest first, the caller leaves out
    /// the ones the VRAM cache holds) resident in RAM, page-locked, while their gate/up/down bytes fit
    /// `budget_bytes`. The Original copies them into a page-locked arena; here the bank's own file pages are
    /// page-locked in place (read-only registration), which reads them in once and keeps them out of the OS's
    /// reclaim, and makes their copies DMA. Answers are unchanged: the bytes are the same file pages. Only for
    /// a pageable bank, once. Returns (experts held, bytes registered including page rounding).
    pub fn pin_resident(&self, ranked: &[(u8, u32)], budget_bytes: u64) -> Result<(usize, u64)> {
        self.check_pin_resident()?;
        let page = api::page_size()?;
        let (ranges, held) = self.resident_spans(ranked, budget_bytes)?;
        // page-round each span inside its own mapping, then merge overlapping/adjacent ranges per mapping
        let rounded = self.round_spans(&ranges, page)?;
        let merged = self.merge_ranges(rounded);
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let (registered, result) = self.register_ranges(api, &merged);
        if let Err(primary) = combine(result, guard.finish()) {
            return self.unpin_resident(api, primary);
        }
        Ok((held, registered))
    }
    fn check_pin_resident(&self) -> Result<()> {
        if !self.pageable || self.closed || self.context.is_poisoned() {
            return Err(Error::UnsupportedQwenOperation);
        }
        if !self.resident.borrow().is_empty() {
            return Err(Error::InvalidSize);
        }
        Ok(())
    }
    /// The (address, length) spans of the experts that fit `budget_bytes`, hottest first, and how many experts they
    /// are.
    fn resident_spans(&self, ranked: &[(u8, u32)], budget_bytes: u64) -> Result<(Vec<(usize, usize)>, usize)> {
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut used = 0u64;
        let mut held = 0usize;
        for &(layer, expert) in ranked {
            if !self.holds(layer, expert) {
                return Err(Error::InvalidSize);
            }
            let spans = self.expert_spans(layer, expert);
            let need: u64 = spans.iter().map(|&(_, n)| n as u64).sum();
            if used + need > budget_bytes {
                continue;
            }
            used += need;
            held += 1;
            ranges.extend(spans);
        }
        Ok((ranges, held))
    }
    /// The gate, up and down byte spans of one expert.
    fn expert_spans(&self, layer: u8, expert: u32) -> Vec<(usize, usize)> {
        (0..3)
            .map(|role| {
                let member = &self.banks[usize::from(layer) * 3 + role].member;
                let each = member.bytes().len() / member.experts().max(1);
                (member.bytes().as_ptr() as usize + expert as usize * each, each)
            })
            .collect()
    }
    /// The bank bytes holding the whole span `[start, start + len)`.
    fn bank_containing(&self, start: usize, len: usize) -> Result<&[u8]> {
        self.banks
            .iter()
            .map(|b| b.member.bytes())
            .find(|b| {
                let s = b.as_ptr() as usize;
                start >= s && start + len <= s + b.len()
            })
            .ok_or(Error::InvalidSize)
    }
    /// Every span rounded out to whole pages inside its own mapping, sorted.
    fn round_spans(&self, ranges: &[(usize, usize)], page: usize) -> Result<Vec<(usize, usize)>> {
        let mut rounded: Vec<(usize, usize)> = Vec::new();
        for &(start, len) in ranges {
            let bank = self.bank_containing(start, len)?;
            let lo = (bank.as_ptr() as usize) & !(page - 1);
            let hi = (bank.as_ptr() as usize + bank.len()).next_multiple_of(page);
            let a = (start & !(page - 1)).max(lo);
            let b = (start + len).next_multiple_of(page).min(hi);
            rounded.push((a, b));
        }
        rounded.sort_unstable();
        Ok(rounded)
    }
    fn merge_ranges(&self, rounded: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (a, b) in rounded {
            match merged.last_mut() {
                // only merge inside one mapping: distinct mappings are distinct VMAs (never contiguous by
                // assumption), so an overlap or touch can only be the same tensor's pages
                Some(last) if a <= last.1 && self.same_mapping(last.0, b - 1) => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        merged
    }
    /// Register the ranges read-only until one fails; returns the bytes registered and the first failure.
    fn register_ranges(&self, api: &api::MappedApi, merged: &[(usize, usize)]) -> (u64, Result<()>) {
        let mut registered = 0u64;
        let mut result = Ok(());
        for &(a, b) in merged {
            match api.register_read_only(a, b - a) {
                Ok(()) => {
                    self.resident.borrow_mut().push((a, b - a));
                    registered += (b - a) as u64;
                }
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        (registered, result)
    }
    /// Leave nothing half-built: the copies still work from pageable memory.
    fn unpin_resident(&self, api: &api::MappedApi, primary: Error) -> Result<(usize, u64)> {
        let guard = self.context.enter()?;
        let mut cleanup = Ok(());
        for (start, _) in std::mem::take(&mut *self.resident.borrow_mut()) {
            cleanup = combine(cleanup, api.unregister_at(start));
        }
        combine(Err(primary), combine(cleanup, guard.finish()))
    }
    pub(in super::super) fn same_mapping(&self, a: usize, b: usize) -> bool {
        let page = api::page_size().unwrap_or(4096);
        self.banks.iter().map(|x| x.member.bytes()).any(|x| {
            let lo = (x.as_ptr() as usize) & !(page - 1);
            let hi = (x.as_ptr() as usize + x.len()).next_multiple_of(page);
            a >= lo && b < hi
        })
    }
    /// `bytes` (a `cache_source` slice) cut at every boundary of a `pin_resident` range, as (offset, length)
    /// pieces: one H2D copy must not start in registered pages and run into unregistered ones (the driver
    /// refuses it with CUDA_ERROR_INVALID_VALUE), so copy sites issue one copy per piece. One piece when nothing
    /// is page-locked.
    pub(crate) fn copy_pieces(&self, bytes: &[u8]) -> Vec<(usize, usize)> {
        let resident = self.resident.borrow();
        let start = bytes.as_ptr() as usize;
        let end = start + bytes.len();
        let mut cuts = vec![start, end];
        for &(a, n) in resident.iter() {
            for c in [a, a + n] {
                if c > start && c < end {
                    cuts.push(c);
                }
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        cuts.windows(2).map(|w| (w[0] - start, w[1] - w[0])).collect()
    }
    /// Whether the prompt path copies this expert through its pinned host staging (`HostStage` of the copy
    /// ring, prefill.cpp's `Stager`): a pageable bank whose gate/up/down bytes are not all inside page-locked
    /// `pin_resident` ranges. Those bytes are copied by helper threads into page-locked buffers, which also check
    /// every block scale finite there, then DMA'd; the rest are DMA'd from the bank in place.
    pub fn host_staged(&self, spans: &[ResidentExpertBankSpan; 3]) -> bool {
        self.pageable && !spans.iter().all(|span| self.page_locked(span.bytes()))
    }
}

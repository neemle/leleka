//! Moved out of the parent module by STRA-338: impl MappedExpertBank.

#[allow(unused_imports)]
use super::*;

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
        let end = span
            .offset()
            .checked_add(span.bytes().len())
            .ok_or(Error::InvalidSize)?;
        bank.member
            .bytes()
            .get(span.offset()..end)
            .ok_or(Error::InvalidSize)
    }
    /// The 4 KiB-aligned superset of `cache_source(span)` inside the same registered tensor and the offset of the span in it
    /// (claude/ledger): the DMA engine reads host memory ~15 % faster from page-aligned runs (the expert pieces start at
    /// `expert * piece_bytes`, i.e. at arbitrary offsets; job 907/9051 and the CUPTI ledger: 36-40 GB/s unaligned, 47-50 aligned).
    /// The superset is clamped to the tensor (a registered range), so it never reads outside the bank.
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
    pub(crate) fn retained_span_handle(
        &self,
        span: &ResidentExpertBankSpan,
    ) -> Result<crate::ffi::BufferHandle> {
        crate::ffi::BufferHandle::registered_bank_alias(self.alias(span)?, span.bytes().len())
    }
    pub fn page_overhead_bytes(&self) -> usize {
        self.page_charge
    }
    pub fn source_bytes(&self) -> u64 {
        self.lease.source_bytes()
    }
    pub fn metadata_bytes(&self) -> usize {
        size_of::<Self>()
            + 2 * size_of::<usize>()
            + self.banks.capacity() * size_of::<RegisteredBank>()
    }
    /// The gate/up/down host ranges (address, length) of `expert` of `layer`: the members hold 512 equal
    /// per-expert extents in id order (the same extents `cache_source` returns for that expert's spans).
    pub(crate) fn expert_pieces(&self, layer: u8, expert: u32) -> Result<[(usize, usize); 3]> {
        if self.closed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if layer >= 48 || expert >= 512 {
            return Err(Error::InvalidSize);
        }
        let mut pieces = [(0usize, 0usize); 3];
        for (role, piece) in pieces.iter_mut().enumerate() {
            let bytes = self.banks[usize::from(layer) * 3 + role].member.bytes();
            if !bytes.len().is_multiple_of(512) {
                return Err(Error::InvalidSize);
            }
            let each = bytes.len() / 512;
            *piece = (bytes.as_ptr() as usize + expert as usize * each, each);
        }
        Ok(pieces)
    }
    /// `expert_pieces` as 4 KiB-aligned supersets clamped to the member: (address, length, lead) where `lead` is the offset of the
    /// exact piece inside the superset (claude/ledger; the stream issuer copies the superset and reads the piece at `lead`).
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
        if !self.pageable || self.closed || self.context.is_poisoned() {
            return Err(Error::UnsupportedQwenOperation);
        }
        if !self.resident.borrow().is_empty() {
            return Err(Error::InvalidSize);
        }
        let page = api::page_size()?;
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut used = 0u64;
        let mut held = 0usize;
        for &(layer, expert) in ranked {
            if layer >= 48 || expert >= 512 {
                return Err(Error::InvalidSize);
            }
            let spans: Vec<(usize, usize)> = (0..3)
                .map(|role| {
                    let bytes = self.banks[usize::from(layer) * 3 + role].member.bytes();
                    let each = bytes.len() / 512;
                    (bytes.as_ptr() as usize + expert as usize * each, each)
                })
                .collect();
            let need: u64 = spans.iter().map(|&(_, n)| n as u64).sum();
            if used + need > budget_bytes {
                continue;
            }
            used += need;
            held += 1;
            ranges.extend(spans);
        }
        // page-round each span inside its own mapping, then merge overlapping/adjacent ranges per mapping
        let mut rounded: Vec<(usize, usize)> = Vec::new();
        for &(start, len) in &ranges {
            let bank = self
                .banks
                .iter()
                .map(|b| b.member.bytes())
                .find(|b| {
                    let s = b.as_ptr() as usize;
                    start >= s && start + len <= s + b.len()
                })
                .ok_or(Error::InvalidSize)?;
            let lo = (bank.as_ptr() as usize) & !(page - 1);
            let hi = (bank.as_ptr() as usize + bank.len()).next_multiple_of(page);
            let a = (start & !(page - 1)).max(lo);
            let b = (start + len).next_multiple_of(page).min(hi);
            rounded.push((a, b));
        }
        rounded.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (a, b) in rounded {
            match merged.last_mut() {
                // only merge inside one mapping: distinct mappings are distinct VMAs (never contiguous by
                // assumption), so an overlap or touch can only be the same tensor's pages
                Some(last) if a <= last.1 && self.same_mapping(last.0, b - 1) => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        let guard = self.context.enter()?;
        let mut registered = 0u64;
        let mut result = Ok(());
        for &(a, b) in &merged {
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
        let result = combine(result, guard.finish());
        if let Err(primary) = result {
            // leave nothing half-built: the copies still work from pageable memory
            let guard = self.context.enter()?;
            let mut cleanup = Ok(());
            for (start, _) in std::mem::take(&mut *self.resident.borrow_mut()) {
                cleanup = combine(cleanup, api.unregister_at(start));
            }
            return combine(Err(primary), combine(cleanup, guard.finish()));
        }
        Ok((held, registered))
    }
    pub(super) fn same_mapping(&self, a: usize, b: usize) -> bool {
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
    pub(super) fn page_locked(&self, bytes: &[u8]) -> bool {
        let start = bytes.as_ptr() as usize;
        let end = start + bytes.len();
        self.resident.borrow().iter().any(|&(a, n)| start >= a && end <= a + n)
    }
    /// Which experts have all three pieces (gate, up, down) inside `pin_resident` ranges, indexed `layer * 512 + expert`: their copies
    /// are DMA out of page-locked memory and never make the calling thread stage pageable pages. Empty for a registered
    /// (non-pageable) bank, where every expert qualifies.
    pub fn locked_experts(&self) -> Vec<bool> {
        if !self.pageable {
            return Vec::new();
        }
        let mut ranges: Vec<(usize, usize)> = self.resident.borrow().clone();
        ranges.sort_unstable();
        let mut locked = vec![false; 48 * 512];
        for layer in 0..48u8 {
            for expert in 0..512u32 {
                locked[usize::from(layer) * 512 + expert as usize] = self
                    .expert_pieces(layer, expert)
                    .is_ok_and(|pieces| pieces.iter().all(|&(start, len)| range_covered(&ranges, start, len)));
            }
        }
        locked
    }
    /// Bytes page-locked by `pin_resident`.
    pub fn resident_bytes(&self) -> u64 {
        self.resident.borrow().iter().map(|&(_, n)| n as u64).sum()
    }
    /// The device alias of a registered span for the verify window's PCIe copy kernel (`publish_gpu_plan`, pcie
    /// mode 2): refused for pageable banks. The caller keeps the bank retained until the window's fence.
    pub(crate) fn pcie_alias(&self, span: &ResidentExpertBankSpan) -> Result<u64> {
        self.alias(span)
    }
    /// The device alias of a registered span: refused for pageable banks.
    pub(super) fn alias(&self, span: &ResidentExpertBankSpan) -> Result<u64> {
        let n = self.check(span)?;
        if self.pageable {
            return Err(Error::UnsupportedQwenOperation);
        }
        self.banks[n]
            .alias
            .checked_add(span.offset() as u64)
            .ok_or(Error::InvalidSize)
    }
    /// Every check of a span against its retained bank except the device alias; returns the bank index.
    pub(super) fn check(&self, span: &ResidentExpertBankSpan) -> Result<usize> {
        if self.closed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let n = match span.role() {
            TensorRole::Layer { layer, role } if layer < 48 => {
                usize::from(layer) * 3
                    + match role {
                        LayerRole::FfnGateExperts => 0,
                        LayerRole::FfnUpExperts => 1,
                        LayerRole::FfnDownExperts => 2,
                        _ => return Err(Error::InvalidSize),
                    }
            }
            _ => return Err(Error::InvalidSize),
        };
        let bank = &self.banks[n];
        if (!bank.registered && !self.pageable)
            || !span.belongs_to(&bank.member)
            || span.bytes().is_empty()
            || span
                .offset()
                .checked_add(span.bytes().len())
                .is_none_or(|n| n > bank.member.bytes().len())
            || !span.offset().is_multiple_of(16)
            || !span.bytes().len().is_multiple_of(16)
        {
            return Err(Error::InvalidSize);
        }
        Ok(n)
    }
    pub fn eligible(&self, spans: &[ResidentExpertBankSpan; 3]) -> bool {
        let layer = match spans[0].role() {
            TensorRole::Layer { layer, .. } => layer,
            _ => return false,
        };
        spans.iter().enumerate().all(|(n, span)| {
            let role = match n {
                0 => LayerRole::FfnGateExperts,
                1 => LayerRole::FfnUpExperts,
                _ => LayerRole::FfnDownExperts,
            };
            span.role() == TensorRole::Layer { layer, role }
                && span.expert() == spans[0].expert()
                && self.check(span).is_ok()
        })
    }
    pub fn copy_triplet(
        self: &Rc<Self>,
        spans: [ResidentExpertBankSpan; 3],
        destinations: [DeviceBuffer<'ctx>; 3],
        mut scratch: MappedExpertCopyScratch<'ctx>,
    ) -> Result<PendingMappedExpertCopy<'ctx>> {
        let admitted = (|| {
            if self.context.is_poisoned() {
                return Err(Error::ContextPoisoned);
            }
            if !self.eligible(&spans) {
                return Err(Error::InvalidSize);
            }
            if !std::ptr::eq(scratch.context, self.context)
                || scratch.tables.len() != 6
                || scratch.arguments.len() != 3
            {
                return Err(Error::ContextMismatch);
            }
            for (n, (span, destination)) in spans.iter().zip(&destinations).enumerate() {
                self.alias(span)?;
                if !std::ptr::eq(destination.context, self.context) {
                    return Err(Error::ContextMismatch);
                }
                if destination.bytes != span.bytes().len() {
                    return Err(Error::ShapeMismatch {
                        expected: span.bytes().len(),
                        actual: destination.bytes,
                    });
                }
                let handle = destination.handle.ok_or(Error::ContextPoisoned)?;
                handle.validate_extent(destination.bytes)?;
                for prior in &destinations[..n] {
                    if handle.overlaps(
                        destination.bytes,
                        prior.handle.ok_or(Error::ContextPoisoned)?,
                        prior.bytes,
                    ) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
            }
            Ok(())
        })();
        if let Err(primary) = admitted {
            return Err(primary);
        }
        // Exact fixed table/count owners per role. These completed tiny uploads
        // precede the original byte kernels; no detached expert staging exists.
        for (n, span) in spans.iter().enumerate() {
            scratch.tables[n * 2].copy_from(&self.alias(span)?.to_le_bytes())?;
            scratch.tables[n * 2 + 1].copy_from(&1i32.to_le_bytes())?;
        }
        let tables = std::mem::take(&mut scratch.tables);
        let arguments = std::mem::take(&mut scratch.arguments);
        let mut pending = PendingMappedExpertCopy {
            bank: Some(Rc::clone(self)),
            spans: Some(spans),
            destinations: Some(destinations),
            tables,
            arguments,
            stream: None,
            event: None,
            attempted: false,
            recorded: false,
            complete: false,
        };
        let guard = self.context.enter()?;
        let launched = (|| {
            let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
            pending.stream = Some(api.stream()?);
            pending.event = Some(api.event()?);
            for n in 0..3 {
                let actual = pending.destinations.as_ref().expect("owned triplet");
                pending.attempted = true;
                pending.arguments[n] = api::MappedCopyArguments {
                    source: pending.tables[n * 2]
                        .handle
                        .ok_or(Error::ContextPoisoned)?
                        .qwen_address(),
                    count: pending.tables[n * 2 + 1]
                        .handle
                        .ok_or(Error::ContextPoisoned)?
                        .qwen_address(),
                    destination: actual[n]
                        .handle
                        .ok_or(Error::ContextPoisoned)?
                        .qwen_address(),
                    words: (actual[n].bytes / 16) as i64,
                };
                api.copy_kernel(
                    &mut pending.arguments[n],
                    pending.stream.expect("actual stream"),
                )?;
            }
            api.record(
                pending.event.expect("actual event"),
                pending.stream.expect("actual stream"),
            )?;
            pending.recorded = true;
            Ok(())
        })();
        match combine(launched, guard.finish()) {
            Ok(()) => Ok(pending),
            Err(primary) => {
                if pending.attempted || self.context.is_poisoned() {
                    pending.retain_uncertain();
                } else {
                    let _ = pending.cleanup();
                }
                Err(primary)
            }
        }
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        if self.context.is_poisoned() {
            self.retain_uncertain();
            return Err(Error::ContextPoisoned);
        }
        let guard = self.context.enter()?;
        let mut result = Ok(());
        if let Some(api) = &self.api {
            for (start, _) in std::mem::take(&mut *self.resident.borrow_mut()) {
                result = combine(result, api.unregister_at(start));
            }
            for bank in &mut self.banks {
                if bank.registered {
                    let unregister = api.unregister_bank(bank.member.bytes());
                    if unregister.is_ok() {
                        bank.registered = false;
                    }
                    result = combine(result, unregister);
                }
            }
        }
        result = combine(result, guard.finish());
        if result.is_err() {
            self.context.poisoned.set(true);
            self.retain_uncertain();
            return result;
        }
        if let Some(api) = &mut self.api {
            let guard = self.context.enter()?;
            result = combine(api.close(), guard.finish());
        }
        if result.is_err() {
            self.context.poisoned.set(true);
            self.retain_uncertain();
            return result;
        }
        self.closed = true;
        Ok(())
    }
    pub(super) fn retain_uncertain(&mut self) {
        self.context.poisoned.set(true);
        if let Some(api) = self.api.take() {
            std::mem::forget(api);
        }
        std::mem::forget(std::mem::take(&mut self.banks));
        // Banks retain the identical original Rc<Box> catalog bytes.
        self.closed = true;
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
}

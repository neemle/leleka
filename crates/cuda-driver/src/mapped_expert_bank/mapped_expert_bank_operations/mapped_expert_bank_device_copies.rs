//! Device-side use of a MappedExpertBank: PCIe alias lookup, eligibility checks, and copy_triplet, which launches the
//! mapped-copy kernel for one expert's three tensors into device buffers and tracks it as a pending copy.

use super::{
    DeviceBuffer, Error, LayerRole, MappedExpertBank, MappedExpertCopyScratch, PendingMappedExpertCopy, Rc,
    RegisteredBank, ResidentExpertBankSpan, Result, TensorRole, api, combine, range_covered,
};

/// Layers and experts per layer of the largest compiled model: the most `locked_experts` can describe.
const LAYERS: u8 = leleka_model_profile::MAX_LAYERS as u8;
const EXPERTS: u32 = leleka_model_profile::MAX_EXPERTS;

/// The bank slot (`layer * 3 + role`) of an expert tensor role.
fn bank_index(role: TensorRole) -> Result<usize> {
    match role {
        TensorRole::Layer { layer, role } if layer < LAYERS => Ok(usize::from(layer) * 3 + expert_role_offset(role)?),
        _ => Err(Error::InvalidSize),
    }
}
fn expert_role_offset(role: LayerRole) -> Result<usize> {
    match role {
        LayerRole::FfnGateExperts => Ok(0),
        LayerRole::FfnUpExperts => Ok(1),
        LayerRole::FfnDownExperts => Ok(2),
        _ => Err(Error::InvalidSize),
    }
}

impl<'ctx> MappedExpertBank<'ctx> {
    pub(in super::super) fn page_locked(&self, bytes: &[u8]) -> bool {
        let start = bytes.as_ptr() as usize;
        let end = start + bytes.len();
        self.resident.borrow().iter().any(|&(a, n)| start >= a && end <= a + n)
    }
    /// Which experts have all three pieces (gate, up, down) inside `pin_resident` ranges, indexed `layer * experts +
    /// expert` (the bank's own expert count): their copies are DMA out of page-locked memory and never make the
    /// calling thread stage pageable pages.
    /// Empty for a registered (non-pageable) bank, where every expert qualifies.
    pub fn locked_experts(&self) -> Vec<bool> {
        if !self.pageable {
            return Vec::new();
        }
        let mut ranges: Vec<(usize, usize)> = self.resident.borrow().clone();
        ranges.sort_unstable();
        let layers = (self.banks.len() / 3).min(LAYERS as usize) as u8;
        let experts = self.banks.first().map_or(0, |bank| bank.member.experts()).min(EXPERTS as usize) as u32;
        let mut locked = vec![false; usize::from(layers) * experts as usize];
        for layer in 0..layers {
            for expert in 0..experts {
                locked[usize::from(layer) * experts as usize + expert as usize] = self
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
    pub(in super::super) fn alias(&self, span: &ResidentExpertBankSpan) -> Result<u64> {
        let n = self.check(span)?;
        if self.pageable {
            return Err(Error::UnsupportedQwenOperation);
        }
        self.banks[n].alias.checked_add(span.offset() as u64).ok_or(Error::InvalidSize)
    }
    /// Every check of a span against its retained bank except the device alias; returns the bank index.
    pub(in super::super) fn check(&self, span: &ResidentExpertBankSpan) -> Result<usize> {
        if self.closed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let n = bank_index(span.role())?;
        if self.rejects(&self.banks[n], span) {
            return Err(Error::InvalidSize);
        }
        Ok(n)
    }
    /// The span is unregistered in a non-pageable bank, foreign to the bank, empty, out of range or not 16-byte
    /// aligned.
    fn rejects(&self, bank: &RegisteredBank, span: &ResidentExpertBankSpan) -> bool {
        (!bank.registered && !self.pageable)
            || !span.belongs_to(&bank.member)
            || span.bytes().is_empty()
            || span.offset().checked_add(span.bytes().len()).is_none_or(|n| n > bank.member.bytes().len())
            || !span.offset().is_multiple_of(16)
            || !span.bytes().len().is_multiple_of(16)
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
        self.admit_triplet(&spans, &destinations, &scratch)?;
        // Exact fixed table/count owners per role. These completed tiny uploads
        // precede the original byte kernels; no detached expert staging exists.
        self.upload_triplet_tables(&spans, &mut scratch)?;
        let mut pending = PendingMappedExpertCopy::new(self, spans, destinations, &mut scratch);
        let guard = self.context.enter()?;
        let launched = self.launch_triplet(&mut pending);
        match combine(launched, guard.finish()) {
            Ok(()) => Ok(pending),
            Err(primary) => {
                self.abandon_pending(&mut pending);
                Err(primary)
            }
        }
    }
    fn admit_triplet(
        &self,
        spans: &[ResidentExpertBankSpan; 3],
        destinations: &[DeviceBuffer<'ctx>; 3],
        scratch: &MappedExpertCopyScratch<'ctx>,
    ) -> Result<()> {
        if self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if !self.eligible(spans) {
            return Err(Error::InvalidSize);
        }
        if !std::ptr::eq(scratch.context, self.context) || scratch.tables.len() != 6 || scratch.arguments.len() != 3 {
            return Err(Error::ContextMismatch);
        }
        for (n, span) in spans.iter().enumerate() {
            self.admit_destination(n, span, destinations)?;
        }
        Ok(())
    }
    /// Destination `n` of the triplet holds exactly `span` and overlaps no earlier destination.
    fn admit_destination(
        &self,
        n: usize,
        span: &ResidentExpertBankSpan,
        destinations: &[DeviceBuffer<'ctx>; 3],
    ) -> Result<()> {
        let destination = &destinations[n];
        self.alias(span)?;
        if !std::ptr::eq(destination.context, self.context) {
            return Err(Error::ContextMismatch);
        }
        if destination.bytes != span.bytes().len() {
            return Err(Error::ShapeMismatch { expected: span.bytes().len(), actual: destination.bytes });
        }
        let handle = destination.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_extent(destination.bytes)?;
        for prior in &destinations[..n] {
            if handle.overlaps(destination.bytes, prior.handle.ok_or(Error::ContextPoisoned)?, prior.bytes) {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
    fn upload_triplet_tables(
        &self,
        spans: &[ResidentExpertBankSpan; 3],
        scratch: &mut MappedExpertCopyScratch<'ctx>,
    ) -> Result<()> {
        for (n, span) in spans.iter().enumerate() {
            scratch.tables[n * 2].copy_from(&self.alias(span)?.to_le_bytes())?;
            scratch.tables[n * 2 + 1].copy_from(&1i32.to_le_bytes())?;
        }
        Ok(())
    }
    fn launch_triplet(&self, pending: &mut PendingMappedExpertCopy<'ctx>) -> Result<()> {
        let api = self.api.as_ref().ok_or(Error::ContextPoisoned)?;
        pending.stream = Some(api.stream()?);
        pending.event = Some(api.event()?);
        for n in 0..3 {
            Self::launch_triplet_copy(api, pending, n)?;
        }
        api.record(pending.event.expect("actual event"), pending.stream.expect("actual stream"))?;
        pending.recorded = true;
        Ok(())
    }
    fn launch_triplet_copy(api: &api::MappedApi, pending: &mut PendingMappedExpertCopy<'ctx>, n: usize) -> Result<()> {
        let actual = pending.destinations.as_ref().expect("owned triplet");
        pending.attempted = true;
        pending.arguments[n] = api::MappedCopyArguments {
            source: pending.tables[n * 2].handle.ok_or(Error::ContextPoisoned)?.qwen_address(),
            count: pending.tables[n * 2 + 1].handle.ok_or(Error::ContextPoisoned)?.qwen_address(),
            destination: actual[n].handle.ok_or(Error::ContextPoisoned)?.qwen_address(),
            words: (actual[n].bytes / 16) as i64,
        };
        api.copy_kernel(&mut pending.arguments[n], pending.stream.expect("actual stream"))
    }
    /// A launch that was attempted may still be running: retain everything; otherwise clean up.
    fn abandon_pending(&self, pending: &mut PendingMappedExpertCopy<'ctx>) {
        if pending.attempted || self.context.is_poisoned() {
            pending.retain_uncertain();
        } else {
            let _ = pending.cleanup();
        }
    }
    pub(in super::super) fn close_inner(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        if self.context.is_poisoned() {
            self.retain_uncertain();
            return Err(Error::ContextPoisoned);
        }
        let guard = self.context.enter()?;
        let unregistered = self.unregister_banks();
        let mut result = combine(unregistered, guard.finish());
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
    /// Unregister the page-locked resident ranges and every registered bank (call with the context current).
    fn unregister_banks(&mut self) -> Result<()> {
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
        result
    }
}

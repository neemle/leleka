//! Literal tail of MtpDrafter::record_forward(full=true), T==1. Private child
//! of scalar prefill: only that genuine prefix can create its capture input.
//! No public raw span, readiness bit, or host float array authorizes this chain.
use super::*;
#[allow(unsafe_code)]
#[path = "mtp_original_full_ffi.rs"]
mod full_abi;
use full_abi::{Arg as F, Arguments as FA, Module as FM};
#[allow(unsafe_code)]
#[path = "mtp_original_full_mapped.rs"]
mod full_mapped;
#[path = "mtp_original_full_head_dispatch.rs"]
mod head_dispatch;
#[path = "mtp_original_full_symbols.rs"]
mod symbols;
use crate::native_head::OriginalMtpNativeEmbedding;
use crate::native_head::mtp_embedding::OriginalMtpNativeGather;
use crate::{NativeHeadDispatch, OriginalCapture, SamplerParams};
use std::cell::Cell;
const TAIL_FLAGS: usize = 64;
const FULL_EXTENTS: [usize; 15] = [
    12288 * 80 * 34,
    1024,
    2560 * 192 * 34,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
    4 * 10240 * 2,
    512 * 2560 * 2,
    640 * 80 * 34,
    640 * 80 * 34,
    2560 * 20 * 34,
    5120,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
];

/// Retains the actual eleven prefix weights and one genuine embedding owner.
/// Native mapped storage is never represented as a fabricated DeviceBuffer.
pub struct OriginalMtpRetainedPrefix<'ctx> {
    context: &'ctx Context<'ctx>,
    roles: [Rc<DeviceBuffer<'ctx>>; 11],
    embedding: PrefixEmbedding<'ctx>,
}
enum PrefixEmbedding<'ctx> {
    Device {
        bank: Rc<OriginalMtpRetainedScalarWeights<'ctx>>,
    },
    Native(OriginalMtpNativeEmbedding<'ctx>),
}
impl<'ctx> OriginalMtpRetainedPrefix<'ctx> {
    pub fn from_scalar(bank: Rc<OriginalMtpRetainedScalarWeights<'ctx>>) -> Result<Self> {
        bank.validate_context(bank.prefix_context())?;
        Ok(Self {
            context: bank.prefix_context(),
            roles: bank.prefix_roles(),
            embedding: PrefixEmbedding::Device { bank },
        })
    }
    pub fn native(
        context: &'ctx Context<'ctx>,
        roles: [Rc<DeviceBuffer<'ctx>>; 11],
        embedding: OriginalMtpNativeEmbedding<'ctx>,
    ) -> Result<Self> {
        embedding.validate_context(context)?;
        let result = Self {
            context,
            roles,
            embedding: PrefixEmbedding::Native(embedding),
        };
        result.validate_context(context)?;
        Ok(result)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        let extents = [
            10240,
            2560 * 80 * 34,
            40960,
            2560 * 80 * 34,
            40960,
            320 * 10240 * 2,
            10240 * 320 * 2,
            512 * 80 * 34,
            512 * 80 * 34,
            1024,
            4 * 10240 * 2,
        ];
        for (i, b) in self.roles.iter().enumerate() {
            checked(c, b, extents[i])?;
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            for prior in self.roles.iter().take(i) {
                let p = prior.handle.ok_or(Error::ContextPoisoned)?;
                if h.overlaps(b.bytes, p, prior.bytes)
                    && !(h.qwen_address() == p.qwen_address() && b.bytes == prior.bytes)
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        match &self.embedding {
            PrefixEmbedding::Device { bank } => bank.validate_context(c),
            PrefixEmbedding::Native(e) => e.validate_context(c),
        }
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}
/// Fixed actual role order is documented in CONTRACT. This owner retains actual
/// model allocations; geometry admission is not a model or numerical certificate.
pub struct OriginalMtpRetainedFullWeights<'ctx> {
    context: &'ctx Context<'ctx>,
    prefix: Rc<OriginalMtpRetainedPrefix<'ctx>>,
    roles: [Rc<DeviceBuffer<'ctx>>; 15],
    experts: Rc<DeviceBuffer<'ctx>>,
    head: Rc<DeviceBuffer<'ctx>>,
    head_kind: u32,
    vocab: usize,
    id_vocab: usize,
    subset: Option<(Rc<DeviceBuffer<'ctx>>, Rc<DeviceBuffer<'ctx>>)>,
    dispatch: NativeHeadDispatch,
}
impl<'ctx> OriginalMtpRetainedFullWeights<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub fn retain(
        c: &'ctx Context<'ctx>,
        prefix: Rc<OriginalMtpRetainedPrefix<'ctx>>,
        roles: [Rc<DeviceBuffer<'ctx>>; 15],
        experts: Rc<DeviceBuffer<'ctx>>,
        head: Rc<DeviceBuffer<'ctx>>,
        head_kind: u32,
        vocab: usize,
        id_vocab: usize,
        subset: Option<(Rc<DeviceBuffer<'ctx>>, Rc<DeviceBuffer<'ctx>>)>,
        dispatch: NativeHeadDispatch,
    ) -> Result<Self> {
        prefix.validate_context(c)?;
        if vocab == 0
            || vocab > 262144
            || id_vocab == 0
            || id_vocab > 262144
            || !crate::native_head_supported(head_kind)
        {
            return Err(Error::InvalidProjectionShape);
        }
        for (i, b) in roles.iter().enumerate() {
            checked(c, b, FULL_EXTENTS[i])?;
        }
        checked(c, &experts, 512 * 1382400)?;
        checked(
            c,
            &head,
            crate::native_head_row_bytes(head_kind, 2560)?
                .checked_mul(vocab)
                .ok_or(Error::InvalidSize)?,
        )?;
        if let Some((forward, inverse)) = &subset {
            checked(c, forward, vocab * 4)?;
            checked(c, inverse, id_vocab * 4)?;
        } else if vocab != id_vocab {
            return Err(Error::InvalidProjectionShape);
        }
        let all = prefix
            .roles
            .iter()
            .chain(roles.iter())
            .chain([&experts, &head])
            .chain(subset.iter().flat_map(|(a, b)| [a, b]));
        let mut seen: Vec<&DeviceBuffer<'ctx>> = Vec::new();
        seen.try_reserve_exact(30)
            .map_err(|_| Error::HostAllocation)?;
        for b in all {
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            for a in &seen {
                let ah = a.handle.ok_or(Error::ContextPoisoned)?;
                if h.overlaps(b.bytes, ah, a.bytes)
                    && !(h.qwen_address() == ah.qwen_address() && b.bytes == a.bytes)
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
            seen.push(b);
        }
        Ok(Self {
            context: c,
            prefix,
            roles,
            experts,
            head,
            head_kind,
            vocab,
            id_vocab,
            subset,
            dispatch,
        })
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.prefix.validate_context(c)?;
        for (i, b) in self.roles.iter().enumerate() {
            checked(c, b, FULL_EXTENTS[i])?;
        }
        checked(c, &self.experts, 512 * 1382400)?;
        checked(
            c,
            &self.head,
            crate::native_head_row_bytes(self.head_kind, 2560)? * self.vocab,
        )?;
        Ok(())
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + 19 * 2 * std::mem::size_of::<usize>()
    }
    /// Rows of the retained draft head: the subset width, else the vocabulary.
    pub fn head_rows(&self) -> usize {
        self.vocab
    }
    /// Token-id vocabulary the draft ids index (`n_vocab_`).
    pub fn id_vocabulary(&self) -> usize {
        self.id_vocab
    }
    /// Width of the retained draft-vocab subset, when one is bound.
    pub fn subset_rows(&self) -> Option<usize> {
        self.subset.as_ref().map(|_| self.vocab)
    }
}
/// These settings are actual Original configuration, never input authority.
pub struct OriginalMtpFullPolicy {
    pub native_router: bool,
    pub legacy_router_mode: u8,
    pub native_shared_scalar: bool,
    pub native_combine: bool,
    pub old_grouped_s2: bool,
    pub native_final_gr: bool,
    pub fp32_final_gr: bool,
    pub gr: OriginalMtpGrVariant,
    pub kv: DraftKvPolicy,
    pub coupled_j: Option<u8>,
}
struct TailLayout {
    sizes: [usize; 36],
    offsets: [usize; 36],
    bytes: usize,
}
impl TailLayout {
    fn new(vocab: usize, max_t: usize, coupled: bool) -> Result<Self> {
        let gu = 10 * 1280 * 4;
        let q80 = (10 * 20 * 34 + 15) & !15;
        let hs = (10 * 20 * 4 + 15) & !15;
        let xh = (80 * 4 + 15) & !15;
        // Scratch is literal Original whole-role carve, including shared unused Q8_K
        // area and legacy final GR BF16 branches, not an external partial Buffer view.
        let sizes = [
            49152,
            24576,
            24576,
            24576,
            10240,
            2048,
            40,
            40,
            40,
            102400,
            40,
            10240,
            80,
            44,
            16,
            2720,
            320,
            gu + q80 + 2 * hs + xh,
            640 * 4,
            640 * 4,
            16,
            640 * 2,
            4,
            5120,
            10240,
            40960,
            640,
            TAIL_FLAGS * 4,
            if coupled { 64 } else { 0 },
            if coupled { (4096 + max_t) * 4 } else { 0 },
            if coupled {
                vocab.div_ceil(4096) * 64 * 8
            } else {
                0
            },
            2 * max_t * 16,
            2 * max_t * 96,
            16,
            (max_t + 4) * 4,
            (max_t + 4) * 4,
        ];
        let mut offsets = [0; 36];
        let mut bytes = 0usize;
        for (i, n) in sizes.into_iter().enumerate() {
            offsets[i] = bytes;
            bytes = bytes.checked_add(aligned(n)?).ok_or(Error::InvalidSize)?;
        }
        bytes = bytes
            .checked_add(aligned(vocab * 4)?)
            .ok_or(Error::InvalidSize)?;
        Ok(Self {
            sizes,
            offsets,
            bytes,
        })
    }
}
struct FullOwned<'ctx> {
    context: &'ctx Context<'ctx>,
    modules: Vec<Rc<FM>>,
    scratch: Option<Rc<DeviceBuffer<'ctx>>>,
    original_layout: Option<physical_layout::Layout>,
    extras: [Option<DeviceBuffer<'ctx>>; 7],
    layout: TailLayout,
    weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
    failed: Cell<bool>,
    mapped: RefCell<Option<full_mapped::MappedOwner>>,
    max_t: usize,
    coupled: bool,
    source: RefCell<Option<full_round::StagedSource<'ctx>>>,
}
impl FullOwned<'_> {
    fn validate(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        if c.is_poisoned() || self.failed.get() || self.scratch.is_none() {
            return Err(Error::ContextPoisoned);
        }
        self.weights.validate_context(c)?;
        if let Some(l) = &self.original_layout {
            checked(
                c,
                self.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
                l.bytes,
            )?;
            for (b, n) in self.extras.iter().zip(physical_layout::Layout::extra_sizes(
                self.weights.vocab,
                self.max_t,
                self.coupled,
            )?) {
                if n != 0 {
                    checked(c, b.as_ref().ok_or(Error::ContextPoisoned)?, n)?;
                }
            }
        }
        if self
            .mapped
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .is_none()
        {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
    fn handle(&self, i: usize) -> Result<BufferHandle> {
        let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        let n = *self.layout.sizes.get(i).ok_or(Error::InvalidSize)?;
        if let Some(l) = &self.original_layout {
            if let Some((role, offset)) = physical_layout::Layout::full_role(i) {
                return l.span(b, role, offset, n);
            }
            let slot = match i {
                25 => 1,
                26 => 2,
                27 => 0,
                28 => 3,
                29 => 4,
                30 => 5,
                _ => return Err(Error::UnsupportedQwenOperation),
            };
            let b = self.extras[slot].as_ref().ok_or(Error::ContextPoisoned)?;
            return b
                .handle
                .ok_or(Error::ContextPoisoned)?
                .checked_subspan(b.bytes, 0, n);
        }
        b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, self.layout.offsets[i], n)
    }
    fn address(&self, i: usize) -> Result<u64> {
        Ok(self.handle(i)?.qwen_address())
    }
    fn combined(&self) -> Result<u64> {
        match &self.original_layout {
            Some(l) => Ok(l
                .span(
                    self.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
                    32,
                    0,
                    10240,
                )?
                .qwen_address()),
            None => self.address(24),
        }
    }
    fn attention(&self, ring: &MtpOriginalInt8<'_>) -> Result<(u64, u64, u64, u64)> {
        match &self.original_layout {
            Some(l) => {
                let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
                let pa = l.span(b, 26, 0, l.sizes[26])?.qwen_address();
                Ok((
                    pa,
                    pa + (CHUNKS * 24 * 256 * 4) as u64,
                    pa + (CHUNKS * 24 * 257 * 4) as u64,
                    l.span(b, 4, 0, l.sizes[4])?.qwen_address(),
                ))
            }
            None => Ok((
                ring.address(12)?,
                ring.sub(12, CHUNKS * 24 * 256 * 4, CHUNKS * 24 * 4)?,
                ring.sub(12, CHUNKS * 24 * 257 * 4, CHUNKS * 24 * 4)?,
                ring.address(13)?,
            )),
        }
    }
    fn shares_original(&self, scalar: &OriginalMtpScalarPrefill<'_>) -> bool {
        self.original_layout.is_some()
            && scalar.original_layout.is_some()
            && self.max_t == scalar.max_t
            && self
                .scratch
                .as_ref()
                .zip(scalar.scratch.as_ref())
                .is_some_and(|(a, b)| {
                    std::ptr::eq(Rc::as_ptr(a).cast::<()>(), Rc::as_ptr(b).cast::<()>())
                })
    }
    fn logits(&self) -> Result<u64> {
        if self.original_layout.is_some() {
            let b = self.extras[6].as_ref().ok_or(Error::ContextPoisoned)?;
            return Ok(b
                .handle
                .ok_or(Error::ContextPoisoned)?
                .checked_subspan(b.bytes, 0, self.weights.vocab * 4)?
                .qwen_address());
        }
        let b = self.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        let offset = self.layout.bytes - aligned(self.weights.vocab * 4)?;
        Ok(b.handle
            .ok_or(Error::ContextPoisoned)?
            .checked_subspan(b.bytes, offset, self.weights.vocab * 4)?
            .qwen_address())
    }
    fn mapped_address(&self, o: usize, n: usize) -> Result<u64> {
        self.mapped
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .address(o, n)
    }
    fn close(&mut self) -> Result<()> {
        self.failed.set(true);
        let mut op = if self.context.is_poisoned() {
            Err(Error::ContextPoisoned)
        } else {
            self.context.synchronize()
        };
        if op.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        for m in self.modules.drain(..) {
            let r = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(
                        Rc::try_unwrap(m)
                            .map_err(|_| Error::InvalidQwenShape)
                            .and_then(FM::close),
                        g.finish(),
                    ),
                    Err(e) => {
                        self.context.poison();
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            op = combine(op, r);
        }
        if let Some(mut m) = self.mapped.get_mut().take() {
            let r = if self.context.is_poisoned() {
                std::mem::forget(m);
                Err(Error::ContextPoisoned)
            } else {
                match self.context.enter() {
                    Ok(g) => combine(m.close(), g.finish()),
                    Err(e) => {
                        self.context.poison();
                        self.context.retain_driver();
                        std::mem::forget(m);
                        Err(e)
                    }
                }
            };
            if r.is_err() {
                self.context.poison();
                self.context.retain_driver();
            }
            op = combine(op, r);
        }
        if let Some(b) = self.scratch.take() {
            op = combine(
                op,
                if self.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    match Rc::try_unwrap(b) {
                        Ok(b) => b.release(),
                        Err(b) => {
                            if self.original_layout.is_some() {
                                drop(b);
                                Ok(())
                            } else {
                                Err(Error::InvalidQwenShape)
                            }
                        }
                    }
                },
            );
        }
        if self.original_layout.is_some() && op.is_err() {
            self.context.poison();
            self.context.retain_driver();
        }
        for b in &mut self.extras {
            if let Some(b) = b.take() {
                let result = if self.context.is_poisoned() {
                    std::mem::forget(b);
                    Err(Error::ContextPoisoned)
                } else {
                    b.release()
                };
                if result.is_err() {
                    self.context.poison();
                    self.context.retain_driver();
                }
                op = combine(op, result);
            }
        }
        op
    }
}
impl Drop for FullOwned<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
/// Graph resources retain this actual owner, ring physical Rc, prefix allocations
/// and whole model weights through any replay/unknown completion.
pub struct OriginalMtpFullForward<'ctx> {
    inner: Rc<FullOwned<'ctx>>,
}
impl<'ctx> Context<'ctx> {
    pub fn original_mtp_full_forward(
        &'ctx self,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        coupled: bool,
    ) -> Result<OriginalMtpFullForward<'ctx>> {
        OriginalMtpFullForward::new(self, weights, max_t, coupled)
    }
}
impl<'ctx> OriginalMtpFullForward<'ctx> {
    pub fn planned_device_bytes(vocab: usize, max_t: usize, coupled: bool) -> Result<usize> {
        if vocab == 0 || vocab > 262144 || !(1..=8).contains(&max_t) {
            return Err(Error::InvalidSize);
        }
        Ok(TailLayout::new(vocab, max_t, coupled)?.bytes)
    }
    fn new(
        c: &'ctx Context<'ctx>,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        coupled: bool,
    ) -> Result<Self> {
        Self::new_internal(c, weights, max_t, coupled, false)
    }
    fn new_internal(
        c: &'ctx Context<'ctx>,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        coupled: bool,
        original: bool,
    ) -> Result<Self> {
        weights.validate_context(c)?;
        if !(1..=8).contains(&max_t) {
            return Err(Error::InvalidQwenShape);
        }
        if symbols::ASSETS
            .iter()
            .any(|(p, _)| p.windows(8).any(|w| w == b"UNSEALED"))
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        let layout = TailLayout::new(weights.vocab, max_t, coupled)?;
        let original_layout = if original {
            Some(physical_layout::Layout::new(max_t)?)
        } else {
            None
        };
        let sizes = physical_layout::Layout::extra_sizes(weights.vocab, max_t, coupled)?;
        let own_bytes = match &original_layout {
            Some(l) => sizes
                .iter()
                .try_fold(l.bytes, |a, n| a.checked_add(*n).ok_or(Error::InvalidSize))?,
            None => layout.bytes,
        };
        let charge = own_bytes
            .checked_add(RESERVE_BYTES)
            .ok_or(Error::BudgetExceeded)?;
        if c.allocated_bytes()
            .checked_add(charge)
            .is_none_or(|n| n > c.budget)
            || c.memory_info()?.0 < charge
        {
            return Err(Error::BudgetExceeded);
        }
        let mut o = FullOwned {
            context: c,
            modules: Vec::new(),
            scratch: None,
            original_layout,
            extras: std::array::from_fn(|_| None),
            layout,
            weights,
            failed: Cell::new(false),
            mapped: RefCell::new(None),
            max_t,
            coupled,
            source: RefCell::new(None),
        };
        o.modules
            .try_reserve_exact(symbols::ASSETS.len())
            .map_err(|_| Error::HostAllocation)?;
        let op = (|| {
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let load = (|| {
                for (p, e) in &symbols::ASSETS[..symbols::CHAIN_ASSET] {
                    o.modules.push(Rc::new(FM::load(p, e)?));
                }
                if chain_mtp_assets() || daily_mtp() {
                    // chain_window.ptx: loaded only when selected, and only if it is the sealed one
                    crate::original_verify::chain::CHAIN.sealed()?;
                    let (p, e) = &symbols::ASSETS[symbols::CHAIN_ASSET];
                    o.modules.push(Rc::new(FM::load(p, e)?));
                }
                if daily_mtp() {
                    // sm120_attn_daily.ptx: the draft step's attention (opt-in, LELEKA_SM120_ATTN_DAILY_MTP=1); slot 22 follows the chain slot
                    crate::original_verify::sm120::ATTN_DAILY.sealed()?;
                    let (p, e) = &symbols::ASSETS[symbols::DAILY_ASSET];
                    o.modules.push(Rc::new(FM::load(p, e)?));
                }
                Ok(())
            })();
            let pop = g.finish();
            if pop.is_err() {
                c.poison();
                c.retain_driver();
            }
            combine(load, pop)?;
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let config = o.modules[17].configure_gr();
            let pop = g.finish();
            if pop.is_err() {
                c.poison();
                c.retain_driver();
            }
            let _actual = combine(config, pop)?;
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            let mapped = if original {
                full_mapped::MappedOwner::original(max_t, coupled)
            } else {
                full_mapped::MappedOwner::new(max_t, coupled)
            };
            let pop = g.finish();
            if pop.is_err() {
                c.poison();
                c.retain_driver();
                let primary = match mapped {
                    Ok(actual) => {
                        std::mem::forget(actual);
                        Ok(())
                    }
                    Err(error) => Err(error),
                };
                return combine(primary, pop);
            }
            if original && mapped.is_err() {
                c.poison();
                c.retain_driver();
            }
            *o.mapped.get_mut() = Some(mapped?);
            o.scratch = Some(Rc::new(
                c.allocate(
                    o.original_layout
                        .as_ref()
                        .map_or(o.layout.bytes, |l| l.bytes),
                )?,
            ));
            if original {
                for (i, n) in sizes.into_iter().enumerate() {
                    if n != 0 {
                        o.extras[i] = Some(c.allocate(n)?);
                    }
                }
            }
            let g = c.enter().inspect_err(|_| {
                c.poison();
                c.retain_driver();
            })?;
            // cuMemsetD8_v2 on device memory is asynchronous with respect to the host (it only orders on the legacy
            // default stream). Fence it inside the same guard: the non-original layout has no later synchronous copy
            // (the original one does, `copy_from_range` below), and the first kernel of a non-blocking stream must not
            // race the zeroing. Same pattern as `zero_state` + `synchronize` in mtp_original_ring_state.rs.
            let zero = o.modules[0]
                .zero(
                    o.scratch
                        .as_ref()
                        .ok_or(Error::ContextPoisoned)?
                        .handle
                        .ok_or(Error::ContextPoisoned)?
                        .qwen_address(),
                    o.original_layout
                        .as_ref()
                        .map_or(o.layout.bytes, |l| l.bytes),
                )
                .and_then(|()| c.driver.api.synchronize());
            let pop = g.finish();
            if zero.is_err() || pop.is_err() {
                c.poison();
                c.retain_driver();
            }
            combine(zero, pop)?;
            if let Some(l) = &o.original_layout {
                let mut ids = Vec::new();
                ids.try_reserve_exact(l.t * l.cap * 4)
                    .map_err(|_| Error::HostAllocation)?;
                for _ in 0..l.t {
                    for i in 0..l.cap {
                        ids.extend_from_slice(&(i as i32).to_le_bytes());
                    }
                }
                Rc::get_mut(o.scratch.as_mut().ok_or(Error::ContextPoisoned)?)
                    .ok_or(Error::InvalidQwenShape)?
                    .copy_from_range(l.offsets[4], &ids)?;
            }
            Ok(())
        })();
        if let Err(e) = op {
            return combine(Err(e), o.close());
        }
        Ok(Self { inner: Rc::new(o) })
    }
    pub fn allocated_bytes(&self) -> usize {
        self.inner.scratch.as_ref().map_or(0, |b| b.bytes)
            + self
                .inner
                .extras
                .iter()
                .flatten()
                .map(|b| b.bytes)
                .sum::<usize>()
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<FullOwned<'ctx>>()
            + self.inner.modules.capacity() * std::mem::size_of::<Rc<FM>>()
            + self
                .inner
                .modules
                .iter()
                .map(|m| m.metadata_bytes())
                .sum::<usize>()
            + self
                .inner
                .source
                .try_borrow()
                .ok()
                .and_then(|s| s.as_ref().map(|s| s.selection.ids().len() * 4))
                .unwrap_or(8 * 4)
    }
    pub fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        self.inner.validate(c)
    }
    pub fn is_failed(&self) -> bool {
        self.inner.failed.get() || self.inner.context.is_poisoned()
    }
    pub fn close(self) -> Result<()> {
        Rc::try_unwrap(self.inner)
            .map_err(|_| Error::InvalidQwenShape)?
            .close()
    }
}
// The drafter transfers the EXISTING scalar capture stream into its lifetime
// owner. Prefix planning uses the same physical resources without requiring a
// second stream; standalone scalar producer validation remains byte-exact.
fn validate_scalar_prefix(s: &OriginalMtpScalarPrefill<'_>) -> Result<()> {
    if s.failed || s.context.is_poisoned() || s.modules.iter().any(Option::is_none) || s.has_pending
    {
        return Err(Error::ContextPoisoned);
    }
    if s.stream.as_ref().is_some_and(OriginalGpuStream::is_failed) {
        return Err(Error::ContextPoisoned);
    }
    for (b, n) in [
        (&s.scratch, s.layout.bytes),
        (&s.records, s.prompt_cap * 29 * 4),
        (
            &s.status,
            (s.prompt_cap.div_ceil(s.max_t) + 1) * SCALAR_FLAGS * 4,
        ),
    ] {
        checked(s.context, b.as_ref().ok_or(Error::ContextPoisoned)?, n)?;
    }
    Ok(())
}
struct FullCommand {
    asset: usize,
    index: usize,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    args: FA,
}
fn push(
    v: &mut Vec<FullCommand>,
    asset: usize,
    index: usize,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    args: Vec<F>,
) -> Result<()> {
    v.try_reserve(1).map_err(|_| Error::HostAllocation)?;
    v.push(FullCommand {
        asset,
        index,
        grid,
        block,
        shared,
        args: FA::new(args)?,
    });
    Ok(())
}
/// `LELEKA_SM120_ATTN_DAILY_MTP=1` (opt-in, default off, untested on the real model): the MTP draft step's attention chunk and merge are upstream's
/// `attn_chunk_kernel_pre75` / `attn_merge_v2_kernel` (sm120_attn_daily.cu, byte-identical to the Original's by the probe) instead of the Original's chunk
/// kernel and `chain_qsa_decode_merge_n`. sm_120 only.
fn daily_mtp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LELEKA_SM120_ATTN_DAILY_MTP").is_ok_and(|v| v == "1"))
}
/// `LELEKA_CHAIN` selects a group that launches from the chain module inside the MTP draft program.
fn chain_mtp_assets() -> bool {
    let f = crate::original_verify::chain::flags();
    f.mtp || f.head
}
fn fixed_entry(asset: usize, name: &str) -> Result<usize> {
    symbols::ASSETS
        .get(asset)
        .and_then(|(_, e)| e.iter().position(|n| n.to_bytes() == name.as_bytes()))
        .ok_or(Error::UnsupportedQwenOperation)
}
fn mmvf_block(n: usize) -> u32 {
    let mut best = 32;
    let mut it = n.div_ceil(64);
    for b in (64..=256).step_by(32) {
        let v = n.div_ceil(2 * b);
        if v < it {
            it = v;
            best = b;
        }
    }
    best as u32
}
/// Private exact prefix loan. Only capture_prefix (below) creates it after all
/// current whole-owner/Context/alias admission and actual prefix kernels enqueue.
struct ForwardPrefix<'a, 'ctx> {
    scalar: &'a OriginalMtpScalarPrefill<'ctx>,
    ring: &'a MtpOriginalInt8<'ctx>,
    step: u64,
    pos: u64,
    q: u64,
    r: u64,
    mixed: u64,
    inj: u64,
}
impl OriginalMtpFullForward<'_> {
    fn plan(
        &self,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<Vec<FullCommand>> {
        self.inner.validate(p.scalar.context)?;
        validate_scalar_prefix(p.scalar)?;
        p.ring.validate_context(p.scalar.context)?;
        if policy.legacy_router_mode > 2 {
            return Err(Error::InvalidProjectionShape);
        }
        let o = &self.inner;
        let w = &o.weights;
        let wa = |i: usize| -> Result<u64> {
            Ok(w.roles[i]
                .handle
                .ok_or(Error::ContextPoisoned)?
                .qwen_address())
        };
        let a = |i| o.address(i);
        let mut v = Vec::new();
        v.try_reserve_exact(110)
            .map_err(|_| Error::HostAllocation)?;
        // Prefix quantized mixed remains live: Q uses same Q8 image as K and V.
        // Original Q split is 24 distinct width256 rows, equivalent to its 2D D2D.
        let qfull = a(0)?;
        let qcur = a(1)?;
        let attn = a(2)?;
        let gated = a(3)?;
        let bo = a(4)?;
        // Native Q8_0 body is shared with prefix's literal MMVQ module; its command
        // is retained in ForwardProgram, not submitted through an old default API.
        // Slot0 below is a full native MMVQ asset; explicit input/output geometry.
        let qweight = wa(0)?;
        let qentry = fixed_entry(13, "head_n8_s0")?;
        push(
            &mut v,
            13,
            qentry,
            [12288, 1, 1],
            [32, 4, 1],
            0,
            vec![
                F::U64(qweight),
                F::U64(p.q),
                F::U64(qfull),
                F::I32(2560),
                F::I32(12288),
            ],
        )?;
        self.finite_tail(&mut v, qfull, 12288, 0)?;
        // Copy commands remain distinct byte transports (24 literal rows); their
        // execution is interleaved in ForwardProgram immediately before Q norm.
        let norm_entry = 0;
        push(
            &mut v,
            16,
            norm_entry,
            [24, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(qcur),
                F::U64(wa(1)?),
                F::U64(qcur),
                F::I32(256),
                F::F32(1e-6),
            ],
        )?;
        self.finite_tail(&mut v, qcur, 6144, 1)?;
        let kv = &policy.kv;
        if kv.disabled
            || kv.hybrid
            || kv.rotated
            || kv.q4
            || kv.alternate_f16
            || kv.mode != 0
            || kv.rope_table_enabled
            || kv.multimodal_positions
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        push(
            &mut v,
            16,
            1,
            [4, 24, 1],
            [32, 1, 1],
            0,
            vec![
                F::U64(qcur),
                F::U64(qcur),
                F::I32(24),
                F::I32(256),
                F::I32(64),
                F::F32(kv.theta_scale),
                F::F32(kv.freq_scale),
                F::F32(kv.corr_low),
                F::F32(kv.corr_high),
                F::F32(kv.ext_factor),
                F::F32(kv.mscale),
                F::U64(p.pos),
                F::U64(0),
                F::Words3([0; 3]),
            ],
        )?;
        self.finite_tail(&mut v, qcur, 6144, 2)?;
        // Original window_ids on actual private step, followed by same INT8 decode
        // chunk and merge entries. Ring owns pools/table/ident/scratch throughout.
        // window command uses ring's actual KV module in the captured program.
        let (pa, pm, pl, ident) = o.attention(p.ring)?;
        let chain_mtp = crate::original_verify::chain::flags().mtp;
        // the Original's chunk kernel in both modes (the load-hoisted variant measured no faster); only the merge changes
        let daily = daily_mtp();
        push(
            &mut v,
            if daily { symbols::DAILY_ASSET } else { 19 },
            if daily { symbols::DAILY_CHUNK } else { 0 },
            [CHUNKS as u32, 2, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(qcur),
                F::U64(p.ring.address(0)?),
                F::U64(p.ring.address(1)?),
                F::U64(p.ring.address(2)?),
                F::U64(p.ring.address(3)?),
                F::U64(p.ring.address(4)?),
                F::U64(ident),
                F::U64(p.step),
                F::I32(2),
                F::I32(4),
                F::F32(1.0 / 16.0),
                F::U64(pa),
                F::U64(pm),
                F::U64(pl),
                F::I32(CHUNKS as i32),
                F::I32(32768),
                F::I64(SCRATCH_FLOATS as i64),
            ],
        )?;
        let mut merge_args = vec![
            F::U64(pa),
            F::U64(pm),
            F::U64(pl),
            F::I32(CHUNKS as i32),
            F::U64(attn),
            F::I64(SCRATCH_FLOATS as i64),
        ];
        if daily {
            // merge_v2 takes the step words after n_chunks: (acc, m, l, n_chunks, steps, attn, stride)
            merge_args = vec![
                F::U64(pa),
                F::U64(pm),
                F::U64(pl),
                F::I32(CHUNKS as i32),
                F::U64(p.step),
                F::U64(attn),
                F::I64(SCRATCH_FLOATS as i64),
            ];
        } else if chain_mtp {
            merge_args.push(F::U64(p.step)); // the row's step words: n_ids bounds the merge to the chunks that hold cells
        }
        push(
            &mut v,
            if daily { symbols::DAILY_ASSET } else if chain_mtp { symbols::CHAIN_ASSET } else { 19 },
            if daily { symbols::DAILY_MERGE_V2 } else if chain_mtp { symbols::CHAIN_QSA_MERGE_N } else { 1 },
            [24, 1, 1],
            [256, 1, 1],
            0,
            merge_args,
        )?;
        self.finite_tail(&mut v, attn, 6144, 3)?;
        push(
            &mut v,
            11,
            0,
            [24, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(attn),
                F::U64(qfull),
                F::U64(gated),
                F::I32(24),
                F::I32(256),
            ],
        )?;
        self.finite_tail(&mut v, gated, 6144, 4)?;
        self.quant(&mut v, gated, p.q, 6144)?;
        self.q8_tail(&mut v, p.q, 6144, 5)?;
        self.mmvq(&mut v, wa(2)?, p.q, bo, 6144, 2560)?;
        self.finite_tail(&mut v, bo, 2560, 6)?;
        self.mlp_gr(&mut v, p, bo, policy)?;
        self.finite_tail(&mut v, p.r, 10240, 7)?;
        self.finite_tail(
            &mut v,
            p.scalar.address(7, p.scalar.max_t * 40960)?,
            10240,
            8,
        )?;
        self.finite_tail(&mut v, p.scalar.address(8, p.scalar.max_t * 1280)?, 320, 9)?;
        self.finite_tail(&mut v, a(20)?, 4, 10)?;
        self.finite_tail(&mut v, p.mixed, 2560, 11)?;
        let router = a(5)?;
        self.mmvf(&mut v, p.mixed, wa(7)?, router, 2560, 512)?;
        self.finite_tail(&mut v, router, 512, 12)?;
        if policy.native_router {
            push(
                &mut v,
                3,
                0,
                [1, 1, 1],
                [32, 8, 1],
                0,
                vec![F::U64(router), F::U64(a(7)?), F::U64(a(6)?)],
            )?;
        } else {
            push(
                &mut v,
                4,
                policy.legacy_router_mode as usize,
                [1, 1, 1],
                [512, 1, 1],
                (512 + 512 * 8 + 512 * 4) as u32,
                vec![
                    F::U64(router),
                    F::I32(1),
                    F::I32(512),
                    F::I32(10),
                    F::U64(a(7)?),
                    F::U64(a(6)?),
                ],
            )?;
        }
        self.finite_tail(&mut v, a(6)?, 10, 13)?;
        let expert = w
            .experts
            .handle
            .ok_or(Error::ContextPoisoned)?
            .qwen_address();
        push(
            &mut v,
            0,
            0,
            [1, 1, 1],
            [128, 1, 1],
            0,
            vec![
                F::U64(a(7)?),
                F::I32(10),
                F::I32(10),
                F::U64(expert),
                F::I64(1382400),
                F::U64(a(12)?),
                F::U64(a(13)?),
                F::U64(a(14)?),
                F::U64(a(8)?),
                F::U64(a(10)?),
            ],
        )?;
        push(
            &mut v,
            1,
            0,
            [1, 1, 1],
            [128, 1, 1],
            0,
            vec![F::U64(p.mixed), F::U64(a(15)?), F::U64(a(16)?), F::I64(80)],
        )?;
        let s2 = a(17)?;
        let hiddenq = s2 + 51200;
        let hscale = hiddenq + 6816;
        push(
            &mut v,
            0,
            if policy.old_grouped_s2 { 1 } else { 2 },
            [40, 10, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(a(12)?),
                F::U64(a(13)?),
                F::U64(a(14)?),
                F::U64(a(10)?),
                F::U64(a(15)?),
                F::U64(a(16)?),
                F::U64(s2),
                F::I32(10),
            ],
        )?;
        self.finite_tail(&mut v, s2, 12800, 14)?;
        push(
            &mut v,
            0,
            3,
            [6400usize.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![F::U64(s2), F::I64(6400)],
        )?;
        self.finite_tail(&mut v, s2, 6400, 15)?;
        push(
            &mut v,
            1,
            0,
            [200usize.div_ceil(128) as u32, 1, 1],
            [128, 1, 1],
            0,
            vec![F::U64(s2), F::U64(hiddenq), F::U64(hscale), F::I64(200)],
        )?;
        push(
            &mut v,
            0,
            if policy.old_grouped_s2 { 4 } else { 5 },
            [40, 10, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(a(12)?),
                F::U64(a(13)?),
                F::U64(a(14)?),
                F::U64(a(8)?),
                F::U64(hiddenq),
                F::U64(hscale),
                F::U64(a(9)?),
            ],
        )?;
        self.finite_tail(&mut v, a(9)?, 25600, 16)?;
        // Shared projection consumes original mixed, not its unconditional BF16 image.
        push(
            &mut v,
            10,
            0,
            [10, 1, 1],
            [256, 1, 1],
            0,
            vec![F::U64(p.mixed), F::U64(a(23)?), F::I64(2560)],
        )?;
        self.quant(&mut v, p.mixed, p.q, 2560)?;
        self.q8_tail(&mut v, p.q, 2560, 17)?;
        self.mmvq(&mut v, wa(8)?, p.q, a(18)?, 2560, 640)?;
        self.mmvq(&mut v, wa(9)?, p.q, a(19)?, 2560, 640)?;
        self.finite_tail(&mut v, a(18)?, 640, 18)?;
        self.finite_tail(&mut v, a(19)?, 640, 19)?;
        push(
            &mut v,
            2,
            0,
            [5, 1, 1],
            [128, 1, 1],
            0,
            vec![F::U64(a(18)?), F::U64(a(19)?), F::U64(a(18)?), F::I32(640)],
        )?;
        self.finite_tail(&mut v, a(18)?, 640, 20)?;
        self.quant(&mut v, a(18)?, p.q, 640)?;
        self.q8_tail(&mut v, p.q, 640, 21)?;
        self.mmvq(&mut v, wa(10)?, p.q, a(11)?, 640, 2560)?;
        self.finite_tail(&mut v, a(11)?, 2560, 22)?;
        if policy.native_shared_scalar {
            self.mmvf(&mut v, p.mixed, wa(11)?, a(22)?, 2560, 1)?;
            push(&mut v, 2, 2, [1, 1, 1], [1, 1, 1], 0, vec![F::U64(a(22)?)])?;
        } else {
            push(
                &mut v,
                2,
                1,
                [1, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(a(23)?),
                    F::U64(wa(11)?),
                    F::U64(a(22)?),
                    F::I32(2560),
                ],
            )?;
        }
        self.finite_tail(&mut v, a(22)?, 1, 23)?;
        push(
            &mut v,
            2,
            3,
            [20, 1, 1],
            [128, 1, 1],
            0,
            vec![F::U64(a(11)?), F::U64(a(22)?), F::I32(2560)],
        )?;
        self.finite_tail(&mut v, a(11)?, 2560, 24)?;
        let mut combine_args = vec![
            F::U64(a(9)?),
            F::U64(a(6)?),
            F::U64(a(11)?),
            F::U64(o.combined()?),
        ];
        if policy.native_combine {
            combine_args.extend([F::I64(2560), F::I32(10)]);
        } else {
            combine_args.extend([F::I32(2560), F::I32(10), F::I32(1)]);
        }
        push(
            &mut v,
            if policy.native_combine { 5 } else { 2 },
            if policy.native_combine { 0 } else { 4 },
            [if policy.native_combine { 10 } else { 20 }, 1, 1],
            [if policy.native_combine { 256 } else { 128 }, 1, 1],
            0,
            combine_args,
        )?;
        self.finite_tail(&mut v, o.combined()?, 2560, 25)?;
        if policy.native_final_gr {
            push(
                &mut v,
                8,
                2,
                [40, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(p.r),
                    F::U64(o.combined()?),
                    F::U64(a(20)?),
                    F::U64(p.r),
                    F::I32(2560),
                    F::I32(4),
                    F::F32(0.25),
                ],
            )?;
        } else {
            push(
                &mut v,
                9,
                0,
                [40, 1, 1],
                [256, 1, 1],
                16,
                vec![
                    F::U64(p.r),
                    F::U64(o.combined()?),
                    F::U64(a(20)?),
                    F::I32(2560),
                    F::I32(4),
                    F::U64(p.r),
                ],
            )?;
        }
        self.finite_tail(&mut v, p.r, 10240, 26)?;
        self.final_gr(&mut v, p, policy)?;
        self.finite_tail(&mut v, a(24)?, 2560, 27)?;
        self.quant(&mut v, a(24)?, p.q, 2560)?;
        self.q8_tail(&mut v, p.q, 2560, 28)?;
        let (name, grid, block, iq) =
            head_dispatch::head_dispatch(w.head_kind, 2560, w.vocab, 1, w.dispatch)?;
        let asset = if iq { 14 } else { 13 };
        let index = fixed_entry(asset, name)?;
        let mut args = vec![F::U64(
            w.head.handle.ok_or(Error::ContextPoisoned)?.qwen_address(),
        )];
        if iq {
            args.push(F::U64(
                crate::native_head_row_bytes(w.head_kind, 2560)? as u64
            ));
        }
        args.extend([
            F::U64(p.q),
            F::U64(o.logits()?),
            F::I32(2560),
            F::I32(w.vocab as i32),
        ]);
        if iq {
            args.push(F::I32(1));
        }
        push(&mut v, asset, index, grid, block, 0, args)?;
        self.finite_tail(&mut v, o.logits()?, w.vocab, 29)?;
        if let Some(j) = policy.coupled_j {
            if !o.coupled || j >= 8 {
                return Err(Error::InvalidQwenShape);
            }
            let blocks = w.vocab.div_ceil(4096);
            let kpart = w.vocab.min(64);
            let sub = w
                .subset
                .as_ref()
                .map(|(f, _)| {
                    f.handle
                        .ok_or(Error::ContextPoisoned)
                        .map(|h| h.qwen_address())
                })
                .transpose()?
                .unwrap_or(0);
            let inv = w
                .subset
                .as_ref()
                .map(|(_, i)| {
                    i.handle
                        .ok_or(Error::ContextPoisoned)
                        .map(|h| h.qwen_address())
                })
                .transpose()?
                .unwrap_or(0);
            push(
                &mut v,
                20,
                2,
                [1, 1, 1],
                [1024, 1, 1],
                (w.vocab.div_ceil(32) * 4) as u32,
                vec![
                    F::U64(o.logits()?),
                    F::I32(w.vocab as i32),
                    F::U64(inv),
                    F::I32(w.id_vocab as i32),
                    F::U64(a(28)?),
                    F::U64(a(29)?),
                    F::I32(4096),
                    F::I32(j as i32),
                ],
            )?;
            push(
                &mut v,
                20,
                0,
                [blocks as u32, 1, 1],
                [128, 1, 1],
                0,
                vec![
                    F::U64(o.logits()?),
                    F::I32(w.vocab as i32),
                    F::U64(0),
                    F::I32(0),
                    F::Params(SamplerParams::default()),
                    F::I32(kpart as i32),
                    F::I32(blocks as i32),
                    F::U64(a(30)?),
                ],
            )?;
            push(
                &mut v,
                20,
                3,
                [1, 1, 1],
                [32, 1, 1],
                0,
                vec![
                    F::U64(a(30)?),
                    F::I32(blocks as i32),
                    F::I32(w.vocab as i32),
                    F::I32(kpart as i32),
                    F::U64(a(28)?),
                    F::U64(p.step),
                    F::U64(sub),
                    F::U64(a(29)?),
                    F::I32(4096),
                    F::I32(j as i32),
                    F::U64(o.address(34)?),
                    F::U64(o.address(35)?),
                ],
            )?;
        } else {
            let mut greedy = SamplerParams::default();
            greedy.greedy = true;
            greedy.temperature = 0.0;
            let chain_head = crate::original_verify::chain::flags().head;
            push(
                &mut v,
                if chain_head { symbols::CHAIN_ASSET } else { 15 },
                if chain_head { symbols::CHAIN_SAMPLER_GREEDY } else { 0 },
                [1, 1, 1],
                [1024, 1, 1],
                0,
                vec![
                    F::U64(o.logits()?),
                    F::I32(w.vocab as i32),
                    F::U64(0),
                    F::I32(0),
                    F::Params(greedy),
                    F::I32(0),
                    F::I32(0),
                    F::U64(o.address(34)?),
                ],
            )?;
            push(
                &mut v,
                if chain_head { symbols::CHAIN_ASSET } else { 12 },
                if chain_head { symbols::CHAIN_ROW_TOP_PROB } else { 0 },
                [1, 1, 1],
                [1024, 1, 1],
                0,
                vec![
                    F::U64(o.logits()?),
                    F::I32(w.vocab as i32),
                    F::U64(o.address(34)?),
                    F::U64(o.address(35)?),
                ],
            )?;
            if let Some((forward, _)) = &w.subset {
                push(
                    &mut v,
                    12,
                    1,
                    [1, 1, 1],
                    [64, 1, 1],
                    0,
                    vec![
                        F::U64(o.address(34)?),
                        F::U64(forward.handle.ok_or(Error::ContextPoisoned)?.qwen_address()),
                        F::I32(1),
                    ],
                )?;
            }
        }
        Ok(v)
    }
    fn finite_tail(&self, v: &mut Vec<FullCommand>, x: u64, n: usize, slot: usize) -> Result<()> {
        if slot >= TAIL_FLAGS || n == 0 || n > i32::MAX as usize {
            return Err(Error::InvalidSize);
        }
        push(
            v,
            18,
            0,
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(x),
                F::I32(n as i32),
                F::U64(self.inner.address(27)? + (slot * 4) as u64),
            ],
        )
    }
    fn q8_tail(&self, v: &mut Vec<FullCommand>, x: u64, n: usize, slot: usize) -> Result<()> {
        if slot >= TAIL_FLAGS || n == 0 || n % 32 != 0 {
            return Err(Error::InvalidSize);
        }
        push(
            v,
            18,
            1,
            [(n / 32).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![
                F::U64(x),
                F::I32((n / 32) as i32),
                F::U64(self.inner.address(27)? + (slot * 4) as u64),
            ],
        )
    }
    fn quant(&self, v: &mut Vec<FullCommand>, x: u64, q: u64, n: usize) -> Result<()> {
        push(
            v,
            13,
            fixed_entry(13, "head_quant")?,
            [n.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            vec![F::U64(x), F::U64(q), F::I32(n as i32)],
        )
    }
    fn mmvq(
        &self,
        v: &mut Vec<FullCommand>,
        w: u64,
        q: u64,
        y: u64,
        n: usize,
        out: usize,
    ) -> Result<()> {
        let (name, grid, block, _) =
            head_dispatch::head_dispatch(8, n, out, 1, NativeHeadDispatch::default())?;
        push(
            v,
            13,
            fixed_entry(13, name)?,
            grid,
            block,
            0,
            vec![
                F::U64(w),
                F::U64(q),
                F::U64(y),
                F::I32(n as i32),
                F::I32(out as i32),
            ],
        )
    }
    fn mmvf(
        &self,
        v: &mut Vec<FullCommand>,
        x: u64,
        w: u64,
        y: u64,
        n: usize,
        out: usize,
    ) -> Result<()> {
        let b = mmvf_block(n);
        push(
            v,
            6,
            (b / 32 - 1) as usize,
            [out as u32, 1, 1],
            [b, 1, 1],
            0,
            vec![F::U64(x), F::U64(w), F::U64(y), F::I32(n as i32)],
        )
    }
    fn mlp_gr(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        bo: u64,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let w = &self.inner.weights.roles;
        let wa = |i: usize| {
            w[i].handle
                .ok_or(Error::ContextPoisoned)
                .map(|h| h.qwen_address())
        };
        let s = p.scalar;
        let xn = s.address(7, s.max_t * 40960)?;
        let mut words = Box::new([0u64; 114]);
        let a = &mut words[..14];
        a[0] = p.r;
        a[1] = p.r;
        a[2] = 1;
        a[3] = bo;
        a[4] = p.inj;
        a[5] = wa(3)?;
        a[6] = wa(4)?;
        a[7] = wa(5)?;
        a[8] = wa(6)?;
        a[9] = u64::from(1e-6f32.to_bits());
        a[10] = s.address(8, s.max_t * 1280)?;
        a[11] = s.address(9, s.max_t * 16)?;
        a[12] = self.inner.address(20)?;
        a[13] = p.mixed;
        words[112] = xn;
        words[113] = 1;
        let args = words;
        // Actual same GR module as prefix, stable by-value arguments. ForwardProgram
        // carries this separate scalar-module command (no reloaded module/math).

        let make = || F::GrMulti(args.clone());
        push(
            v,
            17,
            if policy.gr == OriginalMtpGrVariant::Plain {
                0
            } else {
                1
            },
            [
                1,
                if policy.gr == OriginalMtpGrVariant::Plain {
                    1
                } else {
                    4
                },
                1,
            ],
            [256, 1, 1],
            0,
            vec![make()],
        )?;
        let bytes = if policy.gr == OriginalMtpGrVariant::Staged {
            10240
        } else {
            s.plain_tile * 4
        };
        if s.shared_limit < bytes {
            return Err(Error::InvalidProjectionShape);
        }
        push(
            v,
            17,
            if policy.gr == OriginalMtpGrVariant::Staged {
                2
            } else if s.plain_tile == 1280 {
                4
            } else {
                5
            },
            [41, 1, 1],
            [256, 1, 1],
            bytes as u32,
            vec![make()],
        )?;
        push(v, 17, 3, [160, 1, 1], [256, 1, 1], 0, vec![make()])
    }
    fn final_gr(
        &self,
        v: &mut Vec<FullCommand>,
        p: &ForwardPrefix<'_, '_>,
        policy: &OriginalMtpFullPolicy,
    ) -> Result<()> {
        let a = |i| self.inner.address(i);
        let w = &self.inner.weights.roles;
        let wa = |i: usize| {
            w[i].handle
                .ok_or(Error::ContextPoisoned)
                .map(|h| h.qwen_address())
        };
        let xn = p.scalar.address(7, p.scalar.max_t * 40960)?;
        let lo = p.scalar.address(8, p.scalar.max_t * 1280)?;
        if policy.native_final_gr {
            push(
                v,
                7,
                0,
                [4, 1, 1],
                [1024, 1, 1],
                0,
                vec![
                    F::U64(p.r),
                    F::U64(wa(12)?),
                    F::U64(xn),
                    F::I32(2560),
                    F::F32(1e-6),
                ],
            )?;
            self.mmvf(v, xn, wa(13)?, lo, 10240, 320)?;
            push(
                v,
                8,
                0,
                [2, 1, 1],
                [256, 1, 1],
                0,
                vec![F::U64(lo), F::I32(320), F::F32(0.25)],
            )?;
            self.mmvf(v, lo, wa(14)?, a(25)?, 320, 10240)?;
            push(
                v,
                8,
                1,
                [10, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(xn),
                    F::U64(a(25)?),
                    F::U64(a(24)?),
                    F::I32(2560),
                    F::I32(4),
                    F::F32(0.25),
                ],
            )?;
        } else {
            let fp = policy.fp32_final_gr;
            push(
                v,
                9,
                if fp { 1 } else { 2 },
                [4, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(p.r),
                    F::U64(wa(12)?),
                    F::F32(1e-6),
                    F::I32(2560),
                    F::U64(xn),
                    F::U64(a(25)?),
                ],
            )?;
            push(
                v,
                9,
                if fp { 3 } else { 4 },
                [320, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(if fp { xn } else { a(25)? }),
                    F::U64(wa(13)?),
                    F::I32(10240),
                    F::I32(320),
                    F::I32(4),
                    F::U64(if fp { lo } else { a(26)? }),
                ],
            )?;
            push(
                v,
                9,
                if fp { 5 } else { 6 },
                [1280, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    F::U64(if fp { lo } else { a(26)? }),
                    F::U64(wa(14)?),
                    F::U64(xn),
                    F::I32(10240),
                    F::I32(320),
                    F::U64(a(25)?),
                ],
            )?;
            push(
                v,
                9,
                7,
                [10, 1, 1],
                [256, 1, 1],
                0,
                vec![F::U64(a(25)?), F::I32(2560), F::I32(4), F::U64(a(24)?)],
            )?;
        }
        Ok(())
    }
}

/// Actual capture resources, minted only from the scalar producer's real
/// prepared prefix plan. Generic callers cannot create or replace these owners.
pub struct OriginalMtpForwardProgram<'ctx> {
    context: &'ctx Context<'ctx>,
    prefix_modules: [Rc<Module>; 6],
    prefix_scratch: Rc<DeviceBuffer<'ctx>>,
    prefix_status: Rc<DeviceBuffer<'ctx>>,
    prefix_records: Rc<DeviceBuffer<'ctx>>,
    prefix_mapped: Rc<RefCell<Option<mapped_records::MappedOwner>>>,
    ring: MtpOriginalRingResources<'ctx>,
    tail: Rc<FullOwned<'ctx>>,
    prefix: Vec<ScalarCommand>,
    tail_commands: Vec<FullCommand>,
    split: Box<full_abi::Copy2D>,
    window: abi::Arguments,
    tail_reset: Arguments,
    native_embedding: Option<OriginalMtpNativeGather<'ctx>>,
    coupled_stage: Option<FA>,
    residual_offset: usize,
    input_address: u64,
    token_address: u64,
}
impl crate::original_gpu_schedule::resources::Sealed for OriginalMtpForwardProgram<'_> {}
impl OriginalGraphResources for OriginalMtpForwardProgram<'_> {
    fn validate_context(&self, c: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(c, self.context) {
            return Err(Error::ContextMismatch);
        }
        self.tail.validate(c)?;
        self.ring.validate_context(c)?;
        for b in [
            &self.prefix_scratch,
            &self.prefix_status,
            &self.prefix_records,
        ] {
            checked(c, b, b.bytes)?;
        }
        if self
            .prefix_mapped
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?
            .is_none()
        {
            return Err(Error::ContextPoisoned);
        }
        Ok(())
    }
}
impl<'ctx> OriginalMtpFullForward<'ctx> {
    /// Builds the literal full=true T1 prefix with genuine retained model roles.
    /// The resulting graph resource owns all scratch, records, weights and ring;
    /// this method neither launches nor declares any input/output complete.
    fn prefix_commands(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        policy: &OriginalMtpFullPolicy,
        t: usize,
        step_row: usize,
    ) -> Result<(Vec<ScalarCommand>, Option<OriginalMtpNativeGather<'ctx>>)> {
        self.validate_context(scalar.context)?;
        validate_scalar_prefix(scalar)?;
        ring.validate_context(scalar.context)?;
        policy.validate_selected()?;
        if scalar.has_pending {
            return Err(Error::InvalidQwenShape);
        }
        if self.inner.original_layout.is_some() && !self.inner.shares_original(scalar) {
            return Err(Error::InvalidQwenShape);
        }
        let retained = Rc::clone(&self.inner.weights.prefix);
        retained.validate_context(scalar.context)?;
        let weights = &retained.roles;
        let embedding = match &retained.embedding {
            PrefixEmbedding::Device { bank } => Some(bank.loans(scalar.context)?.1),
            PrefixEmbedding::Native(_) => None,
        };
        let wr = weights.each_ref().map(|b| Rc::as_ref(b));
        let extents = [
            10240,
            2560 * 80 * 34,
            40960,
            2560 * 80 * 34,
            40960,
            320 * 10240 * 2,
            10240 * 320 * 2,
            512 * 80 * 34,
            512 * 80 * 34,
            1024,
            4 * 10240 * 2,
        ];
        ring.validate_original_main(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?)?;
        let eh = scalar
            .scratch
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .handle
            .ok_or(Error::ContextPoisoned)?;
        let mut wh = [eh; 11];
        for i in 0..11 {
            checked(scalar.context, wr[i], extents[i])?;
            wh[i] = wr[i].handle.ok_or(Error::ContextPoisoned)?;
        }
        for b in wr.into_iter().chain(embedding.as_ref().map(|e| e.table)) {
            ring.reject_state_alias(b)?;
            let h = b.handle.ok_or(Error::ContextPoisoned)?;
            for output in [&scalar.scratch, &scalar.status, &scalar.records]
                .into_iter()
                .flatten()
            {
                if h.overlaps(
                    b.bytes,
                    output.handle.ok_or(Error::ContextPoisoned)?,
                    output.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for output in ring.buffers()?.iter().flatten() {
                if h.overlaps(
                    b.bytes,
                    output.handle.ok_or(Error::ContextPoisoned)?,
                    output.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if t == 0
            || t > self.inner.max_t
            || t > scalar.max_t
            || t > ring.max_t
            // Window ring (mtp.cpp: ring = window + 4 * max_t + 64 cells, 4 per
            // slot) or the Original fully-resident retry (one slot per page).
            || (ring.slots != (MTP_ORIGINAL_WINDOW + 4 * ring.max_t + 64).div_ceil(4)
                && ring.slots != MTP_ORIGINAL_MAX_CELLS / 4)
            || step_row
                .checked_add(t)
                .is_none_or(|n| n > 2 * self.inner.max_t)
        {
            return Err(Error::InvalidQwenShape);
        }
        let kv = &policy.kv;
        let group = 0usize;
        let prefix_policy = OriginalMtpScalarPolicy {
            gr: policy.gr,
            per_group_sync: false,
            kv: DraftKvPolicy {
                disabled: kv.disabled,
                hybrid: kv.hybrid,
                rotated: kv.rotated,
                q4: kv.q4,
                alternate_f16: kv.alternate_f16,
                mode: kv.mode,
                rope_table_enabled: kv.rope_table_enabled,
                multimodal_positions: kv.multimodal_positions,
                theta_scale: kv.theta_scale,
                freq_scale: kv.freq_scale,
                corr_low: kv.corr_low,
                corr_high: kv.corr_high,
                ext_factor: kv.ext_factor,
                mscale: kv.mscale,
            },
        };
        let rin = scalar.address(0, t * 40960)?;
        let emb = scalar.address(2, t * 10240)?;
        let en = scalar.address(3, t * 10240)?;
        let e2 = scalar.address(4, t * 10240)?;
        let hn = scalar.address(5, t * 40960)?;
        let h2 = scalar.address(6, t * 40960)?;
        let r = scalar.address(1, t * 40960)?;
        let mixed = scalar.address(11, t * 10240)?;
        let tok = scalar.address(12, t * 4)?;
        let step = self.inner.address(31)? + (step_row * 16) as u64;
        let pos = self.inner.address(32)? + (step_row * 96) as u64;
        let policy = &prefix_policy;
        let mut cmds = Vec::new();
        cmds.try_reserve_exact(128)
            .map_err(|_| Error::HostAllocation)?;
        OriginalMtpScalarPrefill::kernel(
            &mut cmds,
            0,
            11,
            [1, 1, 1],
            [256, 1, 1],
            0,
            vec![Arg::U64(scalar.flag(0, 0)?), Arg::I32(16)],
        )?;
        let mut native_embedding = None;
        if let PrefixEmbedding::Native(e) = &retained.embedding {
            let scratch = scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
            let h = scratch.handle.ok_or(Error::ContextPoisoned)?;
            native_embedding = Some(e.gather_plan(
                scalar.context,
                h.checked_subspan(scratch.bytes, scalar.layout.offsets[12], t * 4)?,
                h.checked_subspan(scratch.bytes, scalar.layout.offsets[2], t * 10240)?,
                t,
            )?);
        }
        if let Some(embedding) = embedding {
            let eh = embedding.table.handle.ok_or(Error::ContextPoisoned)?;
            match embedding.kind {
                EmbeddingKind::Native {
                    kind, row_bytes, ..
                } => OriginalMtpScalarPrefill::kernel(
                    &mut cmds,
                    1,
                    0,
                    [10, t as u32, 1],
                    [32, 1, 1],
                    0,
                    vec![
                        Arg::I32(kind),
                        Arg::U64(eh.qwen_address()),
                        Arg::U64(row_bytes as u64),
                        Arg::U64(tok),
                        Arg::I64(2560),
                        Arg::U64(emb),
                    ],
                )?,
                EmbeddingKind::Compressed {
                    bits,
                    bias,
                    group,
                    codes,
                    scales,
                    offsets,
                    ..
                } => OriginalMtpScalarPrefill::kernel(
                    &mut cmds,
                    0,
                    5,
                    [10, t as u32, 1],
                    [256, 1, 1],
                    0,
                    vec![
                        Arg::U64(eh.qwen_address()),
                        Arg::U64(eh.qwen_address() + codes as u64),
                        Arg::U64(if offsets {
                            eh.qwen_address() + (codes + scales) as u64
                        } else {
                            0
                        }),
                        Arg::U64(tok),
                        Arg::I64(2560),
                        Arg::I32(bits),
                        Arg::I32(bias),
                        Arg::I32(group as i32),
                        Arg::U64((2560 / (8 / bits)) as u64),
                        Arg::U64((2560 / group) as u64),
                        Arg::U64(emb),
                    ],
                )?,
            }
        }
        scalar.finite(&mut cmds, emb, t * 2560, group, 0)?;
        OriginalMtpScalarPrefill::kernel(
            &mut cmds,
            3,
            0,
            [t as u32, 1, 1],
            [1024, 1, 1],
            0,
            vec![
                Arg::U64(emb),
                Arg::U64(wh[0].qwen_address()),
                Arg::U64(en),
                Arg::I32(2560),
                Arg::F32(1e-6),
            ],
        )?;
        scalar.finite(&mut cmds, en, t * 2560, group, 1)?;
        let q = scalar.address(15, 8 * 80 * 36)?;
        OriginalMtpScalarPrefill::quant(&mut cmds, en, q, t)?;
        scalar.q8_guard(&mut cmds, q, t, group, 2)?;
        OriginalMtpScalarPrefill::project(&mut cmds, wh[1].qwen_address(), q, e2, t, 2560)?;
        scalar.finite(&mut cmds, e2, t * 2560, group, 2)?;
        OriginalMtpScalarPrefill::kernel(
            &mut cmds,
            3,
            0,
            [t as u32, 1, 1],
            [1024, 1, 1],
            0,
            vec![
                Arg::U64(rin),
                Arg::U64(wh[2].qwen_address()),
                Arg::U64(hn),
                Arg::I32(10240),
                Arg::F32(1e-6),
            ],
        )?;
        scalar.finite(&mut cmds, hn, t * 10240, group, 3)?;
        for hc in (0..t * 4).step_by(8) {
            let cols = 8.min(t * 4 - hc);
            OriginalMtpScalarPrefill::quant(&mut cmds, hn + (hc * 10240) as u64, q, cols)?;
            scalar.q8_guard(&mut cmds, q, cols, group, 4)?;
            OriginalMtpScalarPrefill::project(
                &mut cmds,
                wh[3].qwen_address(),
                q,
                h2 + (hc * 10240) as u64,
                cols,
                2560,
            )?;
        }
        scalar.finite(&mut cmds, h2, t * 10240, group, 4)?;
        OriginalMtpScalarPrefill::kernel(
            &mut cmds,
            0,
            4,
            [40, t as u32, 1],
            [256, 1, 1],
            0,
            vec![
                Arg::U64(h2),
                Arg::U64(e2),
                Arg::U64(r),
                Arg::I64(2560),
                Arg::I32(4),
            ],
        )?;
        scalar.finite(&mut cmds, r, t * 10240, group, 5)?;
        scalar.gr(&mut cmds, t, &wh, policy)?;
        scalar.finite(&mut cmds, scalar.address(9, t * 16)?, t * 4, group, 6)?;
        scalar.finite(
            &mut cmds,
            scalar.address(7, t * 40960)?,
            t * 10240,
            group,
            6,
        )?;
        scalar.finite(&mut cmds, scalar.address(8, t * 1280)?, t * 320, group, 7)?;
        scalar.finite(&mut cmds, scalar.address(10, t * 16)?, t * 4, group, 7)?;
        scalar.finite(&mut cmds, mixed, t * 2560, group, 8)?;
        OriginalMtpScalarPrefill::quant(&mut cmds, mixed, q, t)?;
        scalar.q8_guard(&mut cmds, q, t, group, 9)?;
        let (kc, vc) = scalar.current_kv(ring)?;
        OriginalMtpScalarPrefill::project(&mut cmds, wh[7].qwen_address(), q, kc, t, 512)?;
        scalar.finite(&mut cmds, kc, t * 512, group, 10)?;
        OriginalMtpScalarPrefill::project(&mut cmds, wh[8].qwen_address(), q, vc, t, 512)?;
        scalar.finite(&mut cmds, vc, t * 512, group, 11)?;
        for row in 0..t {
            let k = kc + (row * 2048) as u64;
            OriginalMtpScalarPrefill::kernel(
                &mut cmds,
                2,
                9,
                [2, 1, 1],
                [256, 1, 1],
                0,
                vec![
                    Arg::U64(k),
                    Arg::U64(wh[9].qwen_address()),
                    Arg::U64(k),
                    Arg::I32(256),
                    Arg::F32(1e-6),
                ],
            )?;
            scalar.finite(&mut cmds, k, 512, group, 12)?;
            OriginalMtpScalarPrefill::kernel(
                &mut cmds,
                3,
                1,
                [4, 2, 1],
                [32, 1, 1],
                0,
                vec![
                    Arg::U64(k),
                    Arg::U64(k),
                    Arg::I32(2),
                    Arg::I32(256),
                    Arg::I32(64),
                    Arg::F32(kv.theta_scale),
                    Arg::F32(kv.freq_scale),
                    Arg::F32(kv.corr_low),
                    Arg::F32(kv.corr_high),
                    Arg::F32(kv.ext_factor),
                    Arg::F32(kv.mscale),
                    Arg::U64(pos + (row * 96) as u64),
                    Arg::U64(0),
                    Arg::Words3([0; 3]),
                ],
            )?;
            scalar.finite(&mut cmds, k, 512, group, 13)?;
            let mut host = [0u64; 8];
            host[2..6].copy_from_slice(&ring.host_addresses()?);
            // Literal step append kernel and actual private step record, not batched prompt arithmetic.
            OriginalMtpScalarPrefill::kernel(
                &mut cmds,
                5,
                0,
                [2, 4, 2],
                [64, 1, 1],
                0,
                vec![
                    Arg::U64(ring.address(0)?),
                    Arg::U64(ring.address(1)?),
                    Arg::U64(ring.address(2)?),
                    Arg::U64(ring.address(3)?),
                    Arg::U64(ring.address(4)?),
                    Arg::U64(step + (row * 16) as u64),
                    Arg::U64(k),
                    Arg::U64(vc + (row * 2048) as u64),
                    Arg::I32(2),
                    Arg::I32(256),
                    Arg::I32(4),
                    Arg::U64(host[2]),
                    Arg::U64(host[3]),
                    Arg::U64(host[4]),
                    Arg::U64(host[5]),
                ],
            )?;
        }
        OriginalMtpScalarPrefill::kernel(
            &mut cmds,
            3,
            3,
            [64, 1, 1],
            [256, 1, 1],
            0,
            vec![
                Arg::U64(ring.address(2)?),
                Arg::U64(ring.address(3)?),
                Arg::U64(ring.address(4)?),
                Arg::U64(step),
                Arg::I32(t as i32),
                Arg::U64(scalar.flag(0, 14)?),
            ],
        )?;
        Ok((cmds, native_embedding))
    }

    // Called ONLY at scalar capture preparation, immediately after the genuine
    // prefix plan builder has emitted its real current step append commands.
    pub(super) fn program(
        &self,
        scalar: &OriginalMtpScalarPrefill<'ctx>,
        ring: &MtpOriginalInt8<'ctx>,
        prefix: Vec<ScalarCommand>,
        policy: &OriginalMtpFullPolicy,
        native_embedding: Option<OriginalMtpNativeGather<'ctx>>,
        step_row: usize,
    ) -> Result<OriginalMtpForwardProgram<'ctx>> {
        validate_scalar_prefix(scalar)?;
        ring.validate_context(self.inner.context)?;
        self.validate_context(scalar.context)?;
        let scratch = self.inner.scratch.as_ref().ok_or(Error::ContextPoisoned)?;
        ring.reject_state_alias(scratch)?;
        let sh = scratch.handle.ok_or(Error::ContextPoisoned)?;
        for b in self
            .inner
            .weights
            .prefix
            .roles
            .iter()
            .chain(self.inner.weights.roles.iter())
            .chain([&self.inner.weights.experts, &self.inner.weights.head])
            .chain([
                scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
                scalar.status.as_ref().ok_or(Error::ContextPoisoned)?,
                scalar.records.as_ref().ok_or(Error::ContextPoisoned)?,
            ])
        {
            if sh.overlaps(
                scratch.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                let genuine_shared = self.inner.shares_original(scalar)
                    && Rc::ptr_eq(b, scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?);
                if !genuine_shared {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        if self.inner.original_layout.is_some() && !self.inner.shares_original(scalar) {
            return Err(Error::InvalidQwenShape);
        }
        for extra in self.inner.extras.iter().flatten() {
            ring.reject_state_alias(extra)?;
            let h = extra.handle.ok_or(Error::ContextPoisoned)?;
            for b in self
                .inner
                .weights
                .prefix
                .roles
                .iter()
                .chain(self.inner.weights.roles.iter())
                .chain([&self.inner.weights.experts, &self.inner.weights.head])
                .chain([
                    scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?,
                    scalar.status.as_ref().ok_or(Error::ContextPoisoned)?,
                    scalar.records.as_ref().ok_or(Error::ContextPoisoned)?,
                ])
            {
                ring.reject_state_alias(b)?;
                if h.overlaps(
                    extra.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            for b in ring.buffers()?.iter().flatten() {
                if h.overlaps(
                    extra.bytes,
                    b.handle.ok_or(Error::ContextPoisoned)?,
                    b.bytes,
                ) {
                    return Err(Error::OutputAliasesInput);
                }
            }
        }
        for b in ring.buffers()?.iter().flatten() {
            if sh.overlaps(
                scratch.bytes,
                b.handle.ok_or(Error::ContextPoisoned)?,
                b.bytes,
            ) {
                return Err(Error::OutputAliasesInput);
            }
        }
        let p = ForwardPrefix {
            scalar,
            ring,
            step: self.inner.address(31)? + (step_row * 16) as u64,
            pos: self.inner.address(32)? + (step_row * 96) as u64,
            q: scalar.address(15, 8 * 80 * 36)?,
            r: scalar.address(1, 40960)?,
            mixed: scalar.address(11, 10240)?,
            inj: scalar.address(10, 16)?,
        };
        let commands = self.plan(&p, policy)?;
        let mut modules = Vec::new();
        modules
            .try_reserve_exact(6)
            .map_err(|_| Error::HostAllocation)?;
        for m in &scalar.modules {
            modules.push(Rc::clone(m.as_ref().ok_or(Error::ContextPoisoned)?));
        }
        let window = abi::Arguments::new(vec![
            abi::Arg::U64(p.step),
            abi::Arg::I32(32768),
            abi::Arg::U64(self.inner.attention(ring)?.3),
            abi::Arg::I64(32768),
        ])?;
        let coupled_stage = if policy.coupled_j == Some(0) {
            let base = self.inner.max_t * 236 + 384;
            Some(FA::new(vec![
                F::U64(self.inner.mapped_address(base, 64)?),
                F::U64(self.inner.mapped_address(base + 64, 4096 * 4)?),
                F::U64(self.inner.address(28)?),
                F::U64(self.inner.address(29)?),
                F::I32(4096),
            ])?)
        } else {
            None
        };
        Ok(OriginalMtpForwardProgram {
            context: scalar.context,
            prefix_modules: modules.try_into().map_err(|_| Error::InvalidSize)?,
            prefix_scratch: Rc::clone(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_status: Rc::clone(scalar.status.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_records: Rc::clone(scalar.records.as_ref().ok_or(Error::ContextPoisoned)?),
            prefix_mapped: Rc::clone(&scalar.mapped),
            ring: ring.retain_physical_resources()?,
            tail: Rc::clone(&self.inner),
            prefix,
            tail_commands: commands,
            split: Box::new(full_abi::Copy2D::q_split(
                self.inner.address(0)?,
                self.inner.address(1)?,
            )),
            window,
            tail_reset: Arguments::new(vec![
                Arg::U64(self.inner.address(27)?),
                Arg::I32(TAIL_FLAGS as i32),
            ])?,
            native_embedding,
            coupled_stage,
            residual_offset: scalar.layout.offsets[1],
            input_address: scalar.address(0, 40960)?,
            token_address: scalar.address(12, 4)?,
        })
    }
}
impl OriginalMtpForwardProgram<'_> {
    /// The only public execution surface is the real typed capture token. Input,
    /// weights, ring, actual statuses and every stable argument remain in `self`.
    pub fn capture(&mut self, capture: &mut OriginalCapture<'_, '_>) -> Result<()> {
        self.validate_context(self.context)?;
        capture.validate_context(self.context)?;
        let stream = capture.stream_handle(self.context)?;
        if let Some(stage) = &mut self.coupled_stage {
            self.tail.modules[20].launch(1, [1, 1, 1], [256, 1, 1], 0, stream, stage)?;
        }
        self.prefix_modules[0].launch(
            11,
            [1, 1, 1],
            [256, 1, 1],
            0,
            stream,
            &mut self.tail_reset,
        )?;
        for (i, command) in self.prefix.iter_mut().enumerate() {
            if i == 1
                && let Some(e) = &mut self.native_embedding
            {
                e.capture(capture)?;
            }
            match command {
                ScalarCommand::Kernel {
                    asset,
                    index,
                    grid,
                    block,
                    shared,
                    args,
                } => self.prefix_modules[*asset]
                    .launch(*index, *grid, *block, *shared, stream, args)?,
                ScalarCommand::Copy { .. } => return Err(Error::InvalidQwenShape),
            }
        }
        // These fixed device transports exactly occupy Original's Q split and
        // window_ids positions in record_forward, before attention launch.
        for command in self.tail_commands.iter_mut() {
            if command.asset == 16 && command.index == 0 {
                self.tail.modules[13].copy2d(&self.split, stream)?;
            }
            if (command.asset == 19 || command.asset == symbols::DAILY_ASSET) && command.index == 0 {
                self.ring.physical.modules[1]
                    .as_ref()
                    .ok_or(Error::ContextPoisoned)?
                    .launch(2, [8, 1, 1], [256, 1, 1], 0, stream, &mut self.window)?;
            }
            self.tail.modules[command.asset].launch(
                command.index,
                command.grid,
                command.block,
                command.shared,
                stream,
                &mut command.args,
            )?;
        }
        Ok(())
    }
    pub fn metadata_bytes(&self) -> Result<usize> {
        let mut n = self.window.metadata_bytes()
            + self.tail_reset.metadata_bytes()
            + self
                .native_embedding
                .as_ref()
                .map_or(0, OriginalMtpNativeGather::metadata_bytes)
            + self.coupled_stage.as_ref().map_or(0, FA::metadata_bytes)
            + std::mem::size_of::<Self>()
            + self.prefix.capacity() * std::mem::size_of::<ScalarCommand>()
            + self.tail_commands.capacity() * std::mem::size_of::<FullCommand>()
            + std::mem::size_of::<full_abi::Copy2D>();
        for command in &self.prefix {
            if let ScalarCommand::Kernel { args, .. } = command {
                n = n
                    .checked_add(args.metadata_bytes())
                    .ok_or(Error::BudgetExceeded)?;
            }
        }
        for command in &self.tail_commands {
            n = n
                .checked_add(command.args.metadata_bytes())
                .ok_or(Error::BudgetExceeded)?;
        }
        Ok(n)
    }
}

/// Actual recorded draft, not target acceptance or canonical state authority.
pub struct OriginalMtpStepOutput {
    pub token: i32,
    pub probability: f32,
}
impl OriginalMtpForwardProgram<'_> {
    pub(crate) fn validate_flags_after_actual_drain(&self) -> Result<()> {
        self.validate_context(self.context)?;
        let h = self.tail.handle(27)?;
        let mut prefix = [0u8; 64];
        let mut flags = [0u8; TAIL_FLAGS * 4];
        let g = self.context.enter().inspect_err(|_| {
            self.tail.failed.set(true);
            self.context.poison();
            self.context.retain_driver();
        })?;
        let copies = (|| {
            self.context.driver.api.copy_to(
                self.prefix_status
                    .handle
                    .ok_or(Error::ContextPoisoned)?
                    .checked_subspan(self.prefix_status.bytes, 0, 64)?,
                &mut prefix,
            )?;
            self.context.driver.api.copy_to(h, &mut flags)
        })();
        let pop = g.finish();
        if copies.is_err() || pop.is_err() {
            self.tail.failed.set(true);
            self.context.poison();
            self.context.retain_driver();
        }
        combine(copies, pop)?;
        if prefix
            .chunks_exact(4)
            .chain(flags.chunks_exact(4))
            .any(|b| u32::from_le_bytes(b.try_into().expect("whole flag")) != 0)
        {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(())
    }
    pub(crate) fn output_after_actual_drain(&self) -> Result<OriginalMtpStepOutput> {
        self.validate_flags_after_actual_drain()?;
        let mapped_borrow = self
            .tail
            .mapped
            .try_borrow()
            .map_err(|_| Error::InvalidQwenShape)?;
        let mapped = mapped_borrow.as_ref().ok_or(Error::ContextPoisoned)?;
        let mut id = [0u8; 4];
        let mut probability = [0u8; 4];
        mapped.read(self.tail.max_t * 228 + 256, &mut id)?;
        mapped.read(self.tail.max_t * 232 + 320, &mut probability)?;
        let token = i32::from_le_bytes(id);
        let probability = f32::from_le_bytes(probability);
        if token < 0
            || token as usize >= self.tail.weights.id_vocab
            || !probability.is_finite()
            || !(0.0..=1.0).contains(&probability)
        {
            return Err(Error::InvalidQ8Activation);
        }
        Ok(OriginalMtpStepOutput { token, probability })
    }
}

impl OriginalMtpForwardProgram<'_> {
    pub(crate) fn stage_coupled_after_actual_retirement(
        &self,
        params: SamplerParams,
        history: &[i32; 4096],
    ) -> Result<()> {
        self.validate_context(self.context)?;
        params.validate()?;
        if !self.tail.coupled {
            return Err(Error::InvalidQwenShape);
        }
        if history
            .iter()
            .any(|id| *id < -1 || *id >= 0 && *id as usize >= self.tail.weights.id_vocab)
        {
            return Err(Error::InvalidQwenShape);
        }
        let mut bytes = [0u8; 4096 * 4];
        for (i, id) in history.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        let mut borrow = self
            .tail
            .mapped
            .try_borrow_mut()
            .map_err(|_| Error::InvalidQwenShape)?;
        let mapped = borrow.as_mut().ok_or(Error::ContextPoisoned)?;
        let base = self.tail.max_t * 236 + 384;
        mapped.write(base, &params.bytes())?;
        mapped.write(base + 64, &bytes)?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

#[path = "mtp_original_full_drafter.rs"]
mod full_drafter;
#[path = "mtp_original_full_round.rs"]
pub(crate) mod full_round;
pub use full_drafter::{CompletedOriginalMtpDraft, OriginalMtpDrafter};
pub use full_round::OriginalMtpDraftProgram;

impl<'ctx> Context<'ctx> {
    /// Exact supported Original arena/mapped layout shared by both producers.
    /// Existing constructors retain their old storage policy. Both returned owners
    /// must be retained by the real drafter; counts are allocation facts, not proof.
    pub fn original_mtp_shared_layout(
        &'ctx self,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        prompt_cap: usize,
        coupled: bool,
    ) -> Result<(OriginalMtpScalarPrefill<'ctx>, OriginalMtpFullForward<'ctx>)> {
        weights.validate_context(self)?;
        OriginalMtpScalarPrefill::assets_ready()?;
        let layout = physical_layout::Layout::new(max_t)?;
        let extras = physical_layout::Layout::extra_sizes(weights.vocab, max_t, coupled)?;
        let scalar = OriginalMtpScalarPrefill::planned_device_bytes(max_t, prompt_cap)?
            .checked_sub(Scratch::new(max_t)?.bytes)
            .ok_or(Error::InvalidSize)?;
        let charge = extras
            .iter()
            .try_fold(
                layout
                    .bytes
                    .checked_add(scalar)
                    .ok_or(Error::BudgetExceeded)?,
                |sum, n| sum.checked_add(*n).ok_or(Error::BudgetExceeded),
            )?
            .checked_add(RESERVE_BYTES)
            .ok_or(Error::BudgetExceeded)?;
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if self
            .allocated_bytes()
            .checked_add(charge)
            .is_none_or(|n| n > self.budget_bytes())
            || self.memory_info()?.0 < charge
        {
            return Err(Error::BudgetExceeded);
        }
        let full = OriginalMtpFullForward::new_internal(self, weights, max_t, coupled, true)?;
        let setup = OriginalLayoutSetup {
            layout,
            bank: Rc::clone(full.inner.scratch.as_ref().ok_or(Error::ContextPoisoned)?),
            mapped: full
                .inner
                .mapped
                .try_borrow()
                .map_err(|_| Error::InvalidQwenShape)?
                .as_ref()
                .ok_or(Error::ContextPoisoned)?
                .shared_original()?,
        };
        match OriginalMtpScalarPrefill::new_internal(self, max_t, prompt_cap, Some(setup)) {
            Ok(scalar) => Ok((scalar, full)),
            Err(primary) => combine(Err(primary), full.close()),
        }
    }
    /// Unique whole device charge; do not add scalar/full getters (shared bank).
    pub fn original_mtp_shared_layout_device_bytes(
        max_t: usize,
        prompt_cap: usize,
        vocab: usize,
        coupled: bool,
    ) -> Result<usize> {
        let l = physical_layout::Layout::new(max_t)?;
        let extra = physical_layout::Layout::extra_sizes(vocab, max_t, coupled)?;
        let scalar = OriginalMtpScalarPrefill::planned_device_bytes(max_t, prompt_cap)?
            .checked_sub(Scratch::new(max_t)?.bytes)
            .ok_or(Error::InvalidSize)?;
        extra.iter().try_fold(
            l.bytes.checked_add(scalar).ok_or(Error::InvalidSize)?,
            |a, n| a.checked_add(*n).ok_or(Error::InvalidSize),
        )
    }
    pub fn original_mtp_shared_layout_pinned_bytes(max_t: usize, coupled: bool) -> Result<usize> {
        physical_layout::Records::planned_bytes(max_t, coupled)
    }
}

impl<'ctx> Context<'ctx> {
    /// Selected literal main/state pairing; old constructors retain their policy.
    /// Actual SessionState geometry is closed here to the existing 256K INT8 owner.
    pub fn original_mtp_shared_layout_with_ring(
        &'ctx self,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        prompt_cap: usize,
        coupled: bool,
    ) -> Result<(
        MtpOriginalInt8<'ctx>,
        OriginalMtpScalarPrefill<'ctx>,
        OriginalMtpFullForward<'ctx>,
    )> {
        // State/pinned initialization precedes the main arena exactly as MtpDrafter::init.
        OriginalMtpScalarPrefill::assets_ready()?;
        for ptx in [
            include_bytes!("mtp_original_tail.ptx").as_slice(),
            include_bytes!("mtp_original_kv.ptx").as_slice(),
            include_bytes!("qsa_native_decode.ptx").as_slice(),
        ] {
            if ptx.windows(8).any(|w| w == b"UNSEALED") {
                return Err(Error::UnsupportedQwenOperation);
            }
        }
        if symbols::ASSETS
            .iter()
            .any(|(p, _)| p.windows(8).any(|w| w == b"UNSEALED"))
        {
            return Err(Error::UnsupportedQwenOperation);
        }
        weights.validate_context(self)?;
        let mut prepared = ring_state::PreparedState::new(self, max_t)?;
        let (scalar, full) =
            match self.original_mtp_shared_layout(weights, max_t, prompt_cap, coupled) {
                Ok(pair) => pair,
                Err(primary) => return combine(Err(primary), prepared.close()),
            };
        let l = scalar
            .original_layout
            .as_ref()
            .ok_or(Error::InvalidQwenShape)?;
        let bank = Rc::clone(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?);
        let spans = [
            (l.offsets[19], l.sizes[19]),
            (l.offsets[22], l.sizes[22]),
            (l.offsets[23], l.sizes[23]),
            (l.offsets[2], l.sizes[2]),
            (l.offsets[1], l.sizes[1]),
            (l.offsets[26], l.sizes[26]),
            (l.offsets[4], l.sizes[4]),
        ];
        match MtpOriginalInt8::new_original_state(self, max_t, bank, spans, prepared) {
            Ok(ring) => Ok((ring, scalar, full)),
            Err(primary) => combine(combine(Err(primary), scalar.close()), full.close()),
        }
    }
}

#[path = "mtp_original_session.rs"]
mod session_coupling;
pub use session_coupling::{
    OriginalMtpRopeForm, OriginalMtpSessionPlan, OriginalMtpSessionResources,
};
pub(crate) use session_coupling::session_assets_sealed;

#[cfg(test)]
mod role_map_tests {
    use super::*;

    /// `handle()` places every legacy TailLayout buffer at a literal MtpDrafter
    /// role of the shared physical arena (`Layout::full_role`). Each mapped span
    /// must fit its role and no two may overlap; a permuted table (hit_dst / parts
    /// / hit_slot once pointed at roles 34..36) makes `handle` fail for every draft.
    /// The scalar (prefix) view and the tail view address one arena. The only
    /// legitimate sharing is Original's own: `step_` and `pos_` (scalar 13/14 =
    /// tail 31/32). Anything else overlapping (it once happened to the two
    /// injection buffers) is a data race between the two halves of a round.
    #[test]
    fn scalar_and_tail_views_share_only_step_and_position_records() {
        for t in 1..=8 {
            let tail = TailLayout::new(248_320, t, true).expect("tail layout");
            let arena = physical_layout::Layout::new(t).expect("physical layout");
            let view = arena.scalar();
            let sizes = Scratch::new(t).expect("scalar layout").sizes;
            let mut scalar: Vec<(usize, usize, usize)> = Vec::new();
            for (index, size) in sizes.iter().copied().enumerate() {
                assert!(size <= arena_role_size(&arena, view.offsets[index]), "scalar {index}");
                scalar.push((index, view.offsets[index], size));
            }
            let mut tails: Vec<(usize, usize, usize)> = Vec::new();
            for (index, size) in tail.sizes.iter().copied().enumerate() {
                if let Some((role, offset)) = physical_layout::Layout::full_role(index) {
                    tails.push((index, arena.offsets[role] + offset, size));
                }
            }
            for (i, a) in scalar.iter().enumerate() {
                for b in &scalar[..i] {
                    assert!(a.1 + a.2 <= b.1 || b.1 + b.2 <= a.1, "scalar {} and {} overlap", a.0, b.0);
                }
                for b in &tails {
                    let overlap = a.1 < b.1 + b.2 && b.1 < a.1 + a.2;
                    let intended = matches!((a.0, b.0), (13, 31) | (14, 32));
                    assert!(!overlap || intended, "T={t}: scalar {} overlaps tail {}", a.0, b.0);
                }
            }
        }
    }

    fn arena_role_size(arena: &physical_layout::Layout, offset: usize) -> usize {
        let role = arena.offsets.iter().position(|o| *o == offset).expect("role start");
        arena.sizes[role]
    }

    #[test]
    fn tail_buffers_fit_their_physical_roles_without_overlap() {
        for t in 1..=8 {
            for coupled in [false, true] {
                let tail = TailLayout::new(248_320, t, coupled).expect("tail layout");
                let arena = physical_layout::Layout::new(t).expect("physical layout");
                let mut spans: Vec<(usize, usize, usize, usize)> = Vec::new();
                for (index, size) in tail.sizes.iter().copied().enumerate() {
                    let Some((role, offset)) = physical_layout::Layout::full_role(index) else {
                        continue;
                    };
                    assert!(
                        offset + size <= arena.sizes[role],
                        "T={t} tail {index} needs {size} at {offset} of role {role} ({})",
                        arena.sizes[role]
                    );
                    spans.push((index, role, offset, size));
                }
                for (i, a) in spans.iter().enumerate() {
                    for b in &spans[..i] {
                        assert!(
                            a.1 != b.1 || a.2 + a.3 <= b.2 || b.2 + b.3 <= a.2,
                            "T={t} tail {} and {} overlap in role {}",
                            a.0,
                            b.0,
                            a.1
                        );
                    }
                }
            }
        }
    }
}

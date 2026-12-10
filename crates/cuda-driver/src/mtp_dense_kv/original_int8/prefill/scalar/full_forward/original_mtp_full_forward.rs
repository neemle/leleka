//! Construction and lifecycle of OriginalMtpFullForward, the tail (head, sampler) half of the MTP draft: device-byte
//! planning, new (private or shared Original layout), size accounting, context validation and close.

use super::mtp_original_full_init::FullGeometry;
use super::{
    Cell, Context, DraftShape, Error, FM, FullOwned, OriginalMtpFullForward, OriginalMtpRetainedFullWeights, Rc,
    RefCell, Result, TailLayout, combine, symbols,
};

impl<'ctx> OriginalMtpFullForward<'ctx> {
    pub fn planned_device_bytes(shape: &DraftShape, vocab: usize, max_t: usize, coupled: bool) -> Result<usize> {
        if vocab == 0 || vocab > 262144 || !(1..=8).contains(&max_t) {
            return Err(Error::InvalidSize);
        }
        Ok(TailLayout::new(shape, vocab, max_t, coupled)?.bytes)
    }
    pub(super) fn new(
        c: &'ctx Context<'ctx>,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        coupled: bool,
    ) -> Result<Self> {
        Self::new_internal(c, weights, max_t, coupled, false)
    }
    pub(super) fn new_internal(
        c: &'ctx Context<'ctx>,
        weights: Rc<OriginalMtpRetainedFullWeights<'ctx>>,
        max_t: usize,
        coupled: bool,
        original: bool,
    ) -> Result<Self> {
        let FullGeometry { layout, original_layout, sizes } =
            FullGeometry::admit(c, &weights, max_t, (coupled, original))?;
        let mut o = FullOwned {
            context: c,
            shape: c.serving().draft_shape(),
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
        o.modules.try_reserve_exact(symbols::ASSETS.len()).map_err(|_| Error::HostAllocation)?;
        if let Err(e) = o.init_device(c, (original, max_t, coupled), sizes) {
            return combine(Err(e), o.close());
        }
        Ok(Self { inner: Rc::new(o) })
    }
    pub fn allocated_bytes(&self) -> usize {
        self.inner.scratch.as_ref().map_or(0, |b| b.bytes)
            + self.inner.extras.iter().flatten().map(|b| b.bytes).sum::<usize>()
    }
    pub fn metadata_bytes(&self) -> usize {
        std::mem::size_of::<FullOwned<'ctx>>()
            + self.inner.modules.capacity() * std::mem::size_of::<Rc<FM>>()
            + self.inner.modules.iter().map(|m| m.metadata_bytes()).sum::<usize>()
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
        Rc::try_unwrap(self.inner).map_err(|_| Error::InvalidQwenShape)?.close()
    }
}

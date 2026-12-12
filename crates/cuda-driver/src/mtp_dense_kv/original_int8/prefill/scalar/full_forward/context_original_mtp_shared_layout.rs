//! Context constructors for the shared Original MTP layout: one device arena used by the scalar prefill and the
//! full forward, with its budget charge, admission and sealed-PTX checks; _with_ring also builds the ring state.

use super::{
    Context, DraftShape, Error, MtpOriginalInt8, OriginalLayoutSetup, OriginalMtpFullForward,
    OriginalMtpRetainedFullWeights, OriginalMtpScalarPrefill, RESERVE_BYTES, Rc, Result, Scratch, combine,
    physical_layout, ring_state, symbols,
};

/// Whole device charge of the shared Original layout: arena, scalar prefill share, extras and the reserve.
fn shared_layout_charge(
    layout: &physical_layout::Layout,
    vocab: usize,
    (max_t, prompt_cap): (usize, usize),
    coupled: bool,
) -> Result<usize> {
    let extras = physical_layout::Layout::extra_sizes(&layout.shape, vocab, max_t, coupled)?;
    let scalar = OriginalMtpScalarPrefill::planned_device_bytes(&layout.shape, max_t, prompt_cap)?
        .checked_sub(Scratch::new(max_t, &layout.shape)?.bytes)
        .ok_or(Error::InvalidSize)?;
    extras
        .iter()
        .try_fold(layout.bytes.checked_add(scalar).ok_or(Error::BudgetExceeded)?, |sum, n| {
            sum.checked_add(*n).ok_or(Error::BudgetExceeded)
        })?
        .checked_add(RESERVE_BYTES)
        .ok_or(Error::BudgetExceeded)
}
/// The shared bank and mapped owner of a freshly built full forward, for the scalar prefill to adopt.
fn layout_setup<'ctx>(
    full: &OriginalMtpFullForward<'ctx>,
    layout: physical_layout::Layout,
) -> Result<OriginalLayoutSetup<'ctx>> {
    Ok(OriginalLayoutSetup {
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
    })
}
/// Every ring/tail/QSA PTX and every symbol asset must be sealed (no placeholder image).
fn ring_assets_sealed() -> Result<()> {
    OriginalMtpScalarPrefill::assets_ready()?;
    for ptx in [
        include_bytes!("../../../../../mtp_original_tail.ptx").as_slice(),
        include_bytes!("../../../../../mtp_original_kv.ptx").as_slice(),
        include_bytes!("../../../../../qsa_native_decode.ptx").as_slice(),
    ] {
        if ptx.windows(8).any(|w| w == b"UNSEALED") {
            return Err(Error::UnsupportedQwenOperation);
        }
    }
    if symbols::ASSETS.iter().any(|(p, _)| p.windows(8).any(|w| w == b"UNSEALED")) {
        return Err(Error::UnsupportedQwenOperation);
    }
    Ok(())
}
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
        let layout = physical_layout::Layout::new(max_t, self.serving().draft_shape())?;
        let charge = shared_layout_charge(&layout, weights.vocab, (max_t, prompt_cap), coupled)?;
        self.admit_layout_charge(charge)?;
        let full = OriginalMtpFullForward::new_internal(self, weights, max_t, coupled, true)?;
        let setup = layout_setup(&full, layout)?;
        match OriginalMtpScalarPrefill::new_internal(self, max_t, prompt_cap, Some(setup)) {
            Ok(scalar) => Ok((scalar, full)),
            Err(primary) => combine(Err(primary), full.close()),
        }
    }
    fn admit_layout_charge(&self, charge: usize) -> Result<()> {
        if self.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        if self.allocated_bytes().checked_add(charge).is_none_or(|n| n > self.budget_bytes())
            || self.memory_info()?.0 < charge
        {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    /// Unique whole device charge; do not add scalar/full getters (shared bank).
    pub fn original_mtp_shared_layout_device_bytes(
        shape: DraftShape,
        (max_t, prompt_cap): (usize, usize),
        vocab: usize,
        coupled: bool,
    ) -> Result<usize> {
        let l = physical_layout::Layout::new(max_t, shape)?;
        let extra = physical_layout::Layout::extra_sizes(&shape, vocab, max_t, coupled)?;
        let scalar = OriginalMtpScalarPrefill::planned_device_bytes(&shape, max_t, prompt_cap)?
            .checked_sub(Scratch::new(max_t, &shape)?.bytes)
            .ok_or(Error::InvalidSize)?;
        extra.iter().try_fold(l.bytes.checked_add(scalar).ok_or(Error::InvalidSize)?, |a, n| {
            a.checked_add(*n).ok_or(Error::InvalidSize)
        })
    }
    pub fn original_mtp_shared_layout_pinned_bytes(shape: &DraftShape, max_t: usize, coupled: bool) -> Result<usize> {
        physical_layout::Records::planned_bytes(shape, max_t, coupled)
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
    ) -> Result<(MtpOriginalInt8<'ctx>, OriginalMtpScalarPrefill<'ctx>, OriginalMtpFullForward<'ctx>)> {
        // State/pinned initialization precedes the main arena exactly as MtpDrafter::init.
        ring_assets_sealed()?;
        weights.validate_context(self)?;
        let mut prepared = ring_state::PreparedState::new(self, max_t)?;
        let (scalar, full) = match self.original_mtp_shared_layout(weights, max_t, prompt_cap, coupled) {
            Ok(pair) => pair,
            Err(primary) => return combine(Err(primary), prepared.close()),
        };
        let l = scalar.original_layout.as_ref().ok_or(Error::InvalidQwenShape)?;
        let bank = Rc::clone(scalar.scratch.as_ref().ok_or(Error::ContextPoisoned)?);
        let spans = [19, 22, 23, 2, 1, 26, 4].map(|i| (l.offsets[i], l.sizes[i]));
        match MtpOriginalInt8::new_original_state(self, max_t, bank, spans, prepared) {
            Ok(ring) => Ok((ring, scalar, full)),
            Err(primary) => combine(combine(Err(primary), scalar.close()), full.close()),
        }
    }
}

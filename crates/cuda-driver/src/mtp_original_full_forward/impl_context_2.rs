//! Moved out of the parent module by STRA-338: impl Context, impl Context.

#[allow(unused_imports)]
use super::*;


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
            include_bytes!("../mtp_original_tail.ptx").as_slice(),
            include_bytes!("../mtp_original_kv.ptx").as_slice(),
            include_bytes!("../qsa_native_decode.ptx").as_slice(),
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

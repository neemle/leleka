//! GPU-test driver of the chunk-device recurrence proof: 65 rows, the seal, finite guards and abort/replay.
//! Compares every readout and interior state against a same-PTX reference and checks that wrong rows, rival seals and
//! non-finite sources are refused without moving the owner.

use super::{
    BUDGET, BindingIdentity, CHUNK_DEVICE_CHARGE, ChunkReadout, Context, Counts, DeviceBuffer, Dimension, Driver,
    Error, GdnChunkDevice, GdnChunkRow, GdnChunkSeal, GdnPrior, GdnStateFiniteGuard, LayerId, Operands, Rc, Reference,
    Result, STATE_ELEMENTS, TestGdnComponentRows, component_owner, convolution_input, convolution_weights, convolve,
    difference, download, driver_error, operands, reference, require, upload,
};

// The prior, the same-PTX reference and the row sources every stage of the component proof uses.
struct Fixture {
    binding: BindingIdentity,
    gdn_owner: super::super::super::GdnOwner,
    layer: LayerId,
    prior: GdnPrior,
    original_values: Vec<f32>,
    original_history: Vec<f32>,
    expected: Reference,
    rows: TestGdnComponentRows,
    rival: TestGdnComponentRows,
}

// One row whose recurrence just ran: its position in the chunk, the row and chain scope, and the readout still to be
// compared with the reference.
struct ComputedRow<'a, 'c> {
    index: usize,
    row: &'a GdnChunkRow,
    scope: &'a Rc<()>,
    readout: ChunkReadout<'c>,
}

impl Fixture {
    fn new(context: &Context<'_>) -> Result<Self> {
        let binding = BindingIdentity::test_identity(); // Tag only; never a fake pinned ModelBinding.
        let gdn_owner = super::super::super::GdnOwner::new();
        let layer = LayerId::new(0, Dimension::new(48)?)?;
        let prior = GdnPrior::zero(binding.clone(), &gdn_owner, layer)?;
        let original_values = prior.values().to_vec();
        let original_history = prior.history().to_vec();
        let expected = reference(context, &prior)?;
        let rows = TestGdnComponentRows::new(prior.clone(), binding.clone())?;
        let rival = TestGdnComponentRows::new(prior.clone(), binding.clone())?;
        Ok(Self { binding, gdn_owner, layer, prior, original_values, original_history, expected, rows, rival })
    }

    // Wrong rival rows, a wrong ordinal, a foreign tag and out-of-range rows/seals are refused.
    fn row_guards(&self, context: &Context<'_>, owner: &GdnChunkDevice<'_>, counts: &mut Counts) -> Result<()> {
        let (binding, rows, rival) = (&self.binding, &self.rows, &self.rival);
        require(owner.validate_row(&rival.row(0)?, binding, context).err() == Some(Error::IdentityMismatch))?;
        require(owner.validate_row(&rows.row(1)?, binding, context).err() == Some(Error::IdentityMismatch))?;
        require(
            owner.validate_row(&rows.row(0)?, &BindingIdentity::test_identity(), context).err()
                == Some(Error::IdentityMismatch),
        )?;
        require(rows.row(65).err() == Some(Error::IdentityMismatch))?;
        require(rows.seal(64).err() == Some(Error::IdentityMismatch))?;
        counts.guards += 5;
        Ok(())
    }

    // Every row's recurrence against the reference, the interior states at rows 63 and 64 included.
    fn run_rows<'c>(
        &self,
        context: &'c Context<'c>,
        owner: &mut GdnChunkDevice<'c>,
        (weights, live_bytes): (&[f32], usize),
        counts: &mut Counts,
    ) -> Result<()> {
        for index in 0..self.expected.readouts.len() {
            let (row, history) = self.compute_row(context, owner, (index, weights), counts)?;
            let edge = owner.finish_row(row, history)?;
            // No model FFN is forged: consume only this local component edge.
            drop(edge);
            require(owner.cursor == index + 1 && !owner.inflight)?;
            require(context.allocated_bytes() == live_bytes)?;
            if index == 63 || index == 64 {
                self.check_interior(owner, index, counts)?;
            }
        }
        Ok(())
    }

    // One row's actual recurrence; its readout is compared and released. Returns the row and the next history.
    fn compute_row<'c>(
        &self,
        context: &'c Context<'c>,
        owner: &mut GdnChunkDevice<'c>,
        (index, weights): (usize, &[f32]),
        counts: &mut Counts,
    ) -> Result<(GdnChunkRow, Box<[f32]>)> {
        let (history, h) = convolve(context, owner.history()?, &convolution_input(index), weights, None)?;
        let p = operands(index);
        let row = self.rows.row(index)?;
        let scope = Rc::new(());
        let readout = owner.compute(&row, scope.clone(), [&p.q, &p.k, &h[4096..], &p.gate, &p.beta])?;
        let computed = ComputedRow { index, row: &row, scope: &scope, readout };
        self.check_readout(context, owner, computed, counts)?;
        Ok((row, history))
    }

    // The in-flight row is refused as a rival; its readout is compared with the reference and released.
    fn check_readout<'c>(
        &self,
        context: &'c Context<'c>,
        owner: &mut GdnChunkDevice<'c>,
        computed: ComputedRow<'_, 'c>,
        counts: &mut Counts,
    ) -> Result<()> {
        let ComputedRow { index, row, scope, readout } = computed;
        require(owner.cursor == index && owner.inflight)?;
        require(
            owner.validate_row(&self.rows.row(index)?, &self.binding, context).err() == Some(Error::IdentityMismatch),
        )?;
        let (buffer, values) = readout.into_parts(context, &owner.failed, row, scope)?;
        counts.differences += difference(&values, &self.expected.readouts[index])?;
        counts.readout += values.len();
        buffer.release().map_err(driver_error)
    }

    fn check_interior(&self, owner: &GdnChunkDevice<'_>, index: usize, counts: &mut Counts) -> Result<()> {
        let actual = download(owner.state.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
        let (state, history) = if index == 63 {
            (&self.expected.state64, &self.expected.history64)
        } else {
            (&self.expected.state65, &self.expected.history65)
        };
        counts.differences += difference(&actual, state)? + difference(owner.history()?, history)?;
        counts.state += actual.len();
        counts.history += history.len();
        Ok(())
    }

    // The seal of all 65 rows adopts the reference state and history; a rival seal or prior is refused.
    fn seal_stage(&self, owner: &mut GdnChunkDevice<'_>, counts: &mut Counts) -> Result<()> {
        let seal = self.rows.seal(owner.cursor)?;
        seal.validate(&owner.start, owner.cursor)?;
        let rival_seal = self.rival.seal(65)?;
        require(rival_seal.validate(&owner.start, owner.cursor).err() == Some(Error::IdentityMismatch))?;
        counts.guards += 1;
        self.canonical_seal(owner, &seal, counts)?;
        let rival_prior = GdnPrior::zero(self.binding.clone(), &self.gdn_owner, self.layer)?;
        require(seal.validate_prior(&rival_prior).err() == Some(Error::IdentityMismatch))?;
        counts.guards += 1;
        Ok(())
    }

    // The sealed state and history become the canonical prior, compared with the reference at row 65.
    fn canonical_seal(&self, owner: &mut GdnChunkDevice<'_>, seal: &GdnChunkSeal, counts: &mut Counts) -> Result<()> {
        let actual = download(owner.state.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
        // Actual canonical factory, but TEST-ONLY seal: no genuine layer/cache adoption claim.
        let canonical = GdnPrior::from_chunk_boundary(
            &self.prior,
            seal,
            actual,
            owner.history.take().ok_or(Error::IdentityMismatch)?,
        )?;
        let position = super::super::super::super::contract::Position::new(
            65,
            crate::qwen_forward::contract::position_dimension(),
        )?;
        canonical.validate(&self.binding, &self.gdn_owner, self.layer, position)?;
        counts.differences += difference(canonical.values(), &self.expected.state65)?
            + difference(canonical.history(), &self.expected.history65)?;
        Ok(())
    }

    // Full-correct-shape scan at interior words; false then true proves status reset.
    fn finite_scan(&self, context: &Context<'_>, counts: &mut Counts) -> Result<()> {
        let mut state = upload(context, &self.expected.state64)?;
        let mut guard = context.gdn_state_finite_guard().map_err(driver_error)?;
        for word in [17usize, STATE_ELEMENTS - 17] {
            self.scan_word(context, (&mut state, &mut guard), word)?;
            counts.guards += 2;
        }
        guard.close().map_err(driver_error)?;
        state.release().map_err(driver_error)
    }

    // A NaN word is caught by the guard, then restored and accepted.
    fn scan_word(
        &self,
        context: &Context<'_>,
        (state, guard): (&mut DeviceBuffer<'_>, &mut GdnStateFiniteGuard<'_>),
        word: usize,
    ) -> Result<()> {
        state.copy_from_range(word * 4, &0x7fc0_0001u32.to_le_bytes()).map_err(driver_error)?;
        require(!guard.check_next_state(state).map_err(driver_error)?)?;
        state.copy_from_range(word * 4, &self.expected.state64[word].to_bits().to_le_bytes()).map_err(driver_error)?;
        require(guard.check_next_state(state).map_err(driver_error)?)?;
        require(!context.is_poisoned())
    }

    // NaN in actual source state reaches recurrence and next-state guard.
    fn nan_source_rejections<'c>(&self, context: &'c Context<'c>, weights: &[f32], counts: &mut Counts) -> Result<()> {
        for word in [17usize, STATE_ELEMENTS - 17] {
            self.nan_source_word(context, weights, word)?;
            counts.guards += 1;
        }
        Ok(())
    }

    fn nan_source_word<'c>(&self, context: &'c Context<'c>, weights: &[f32], word: usize) -> Result<()> {
        let mut rejected = component_owner(context, self.rows.start())?;
        rejected
            .state
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .copy_from_range(word * 4, &0x7fc0_0001u32.to_le_bytes())
            .map_err(driver_error)?;
        let p = operands(0);
        let (_, h) = convolve(context, self.prior.history(), &convolution_input(0), weights, None)?;
        require(
            rejected.compute(&self.rows.row(0)?, Rc::new(()), [&p.q, &p.k, &h[4096..], &p.gate, &p.beta]).err()
                == Some(Error::NonFinite),
        )?;
        require_rejected_clean(context, &rejected)?;
        rejected.cleanup()?;
        drop(rejected);
        require(context.allocated_bytes() == 0)
    }

    // Real computed readout is dropped before finish_row: local abort cannot swap state/history, install a
    // canonical prior or modify the original Rc. Returns the operands and convolution output of that row.
    fn abort_stage<'c>(
        &self,
        context: &'c Context<'c>,
        weights: &[f32],
        counts: &mut Counts,
    ) -> Result<(Operands, Box<[f32]>)> {
        let (p, h) = self.abort_compute(context, weights)?;
        counts.differences += difference(self.prior.values(), &self.original_values)?
            + difference(self.prior.history(), &self.original_history)?;
        require(self.prior.next_position() == 0)?;
        Ok((p, h))
    }

    // The computed readout is dropped while the row is still in flight; the owner is then cleaned up.
    fn abort_compute<'c>(&self, context: &'c Context<'c>, weights: &[f32]) -> Result<(Operands, Box<[f32]>)> {
        let mut aborted = component_owner(context, self.rows.start())?;
        let (_, h) = convolve(context, aborted.history()?, &convolution_input(0), weights, None)?;
        let p = operands(0);
        let readout = aborted.compute(&self.rows.row(0)?, Rc::new(()), [&p.q, &p.k, &h[4096..], &p.gate, &p.beta])?;
        drop(readout);
        require(aborted.cursor == 0 && aborted.inflight)?;
        aborted.cleanup()?;
        drop(aborted);
        require(context.allocated_bytes() == 0)?;
        Ok((p, h))
    }

    // The row guards, all 65 rows and the seal on one owner, which is cleaned up before returning.
    fn owner_stages<'c>(&self, context: &'c Context<'c>, weights: &[f32], counts: &mut Counts) -> Result<()> {
        let mut owner = component_owner(context, self.rows.start())?;
        let live_bytes = context.allocated_bytes();
        require(live_bytes == CHUNK_DEVICE_CHARGE)?;
        self.row_guards(context, &owner, counts)?;
        self.run_rows(context, &mut owner, (weights, live_bytes), counts)?;
        self.seal_stage(&mut owner, counts)?;
        owner.cleanup()?;
        drop(owner);
        Ok(())
    }

    // Replay the same prior after abort; new actual owner must reproduce first reference.
    fn replay_stage<'c>(
        &self,
        context: &'c Context<'c>,
        (p, h): (&Operands, &[f32]),
        counts: &mut Counts,
    ) -> Result<()> {
        let mut replay = component_owner(context, self.rows.start())?;
        let row = self.rows.row(0)?;
        let scope = Rc::new(());
        let readout = replay.compute(&row, scope.clone(), [&p.q, &p.k, &h[4096..], &p.gate, &p.beta])?;
        let (buffer, values) = readout.into_parts(context, &replay.failed, &row, &scope)?;
        counts.differences += difference(&values, &self.expected.readouts[0])?;
        buffer.release().map_err(driver_error)?;
        replay.cleanup()?;
        drop(replay);
        require(context.allocated_bytes() == 0)
    }
}

// A refused owner stays at row 0, not in flight, invalid, unfailed and the context is not poisoned.
fn require_rejected_clean(context: &Context<'_>, rejected: &GdnChunkDevice<'_>) -> Result<()> {
    require(
        rejected.cursor == 0
            && !rejected.inflight
            && !rejected.valid
            && !rejected.failed.get()
            && !context.is_poisoned(),
    )
}

pub(super) fn exercise(context: &Context<'_>) -> Result<Counts> {
    let fx = Fixture::new(context)?;
    let mut counts = Counts { readout: 0, state: 0, history: 0, differences: 0, guards: 0 };
    let weights = convolution_weights();
    fx.owner_stages(context, &weights, &mut counts)?;
    require(context.allocated_bytes() == 0)?;
    fx.finite_scan(context, &mut counts)?;
    require(context.allocated_bytes() == 0)?;
    fx.nan_source_rejections(context, &weights, &mut counts)?;
    let (p, h) = fx.abort_stage(context, &weights, &mut counts)?;
    fx.replay_stage(context, (&p, &h[..]), &mut counts)?;
    Ok(counts)
}

/// Root may call exactly once before model binding/load; no fixture assets or model reads.
pub(crate) fn run_gdn_chunk_numeric() -> Result<()> {
    let driver = Driver::load().map_err(driver_error)?;
    let device = driver.device(0).map_err(driver_error)?;
    let context = device.create_context(BUDGET).map_err(driver_error)?;
    let operation = exercise(&context);
    // All temporary owner scopes ended before all cleanup attempts/report/refusal.
    let sync = context.synchronize().map_err(driver_error);
    let allocated = context.allocated_bytes();
    let close = context.close().map_err(driver_error);
    let counts = operation?; // preserve actual component primary error after cleanup attempts.
    sync?;
    close?;
    require(allocated == 0)?;
    println!(
        "GDN_CHUNK_COMPONENT_JSON {{\"rows\":65,\"readout_words\":{},\"state64_65_words\":{},\
         \"history64_65_words\":{},\"differences\":{},\"guard_checks\":{},\"allocated\":0,\"passed\":{},\
         \"tagged_only\":true,\"model_gate\":false,\
         \"base_source\":\"455558d045102df0f1bca9c7be7e70b44cdd8732aa8a35f386b17446018f450f\",\
         \"recurrence_ptx\":\"7b2f203ce1b1b4c7e63bb56a1f7c351a213e1f5df9711ad2d8db3047aead9e25\"}}",
        counts.readout,
        counts.state,
        counts.history,
        counts.differences,
        counts.guards,
        counts.differences == 0
    );
    require(counts.differences == 0)
}

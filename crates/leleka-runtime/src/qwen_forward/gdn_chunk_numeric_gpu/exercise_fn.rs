//! Moved out of the parent module by STRA-338: fn exercise, fn run_gdn_chunk_numeric.

#[allow(unused_imports)]
use super::*;

pub(super) fn exercise(context: &Context<'_>) -> Result<Counts> {
    let binding = BindingIdentity::test_identity(); // Tag only; never a fake pinned ModelBinding.
    let gdn_owner = super::super::super::GdnOwner::new();
    let layer = LayerId::new(0, Dimension::new(48)?)?;
    let prior = GdnPrior::zero(binding.clone(), &gdn_owner, layer)?;
    let original_values = prior.values().to_vec();
    let original_history = prior.history().to_vec();
    let expected = reference(context, &prior)?;
    let rows = TestGdnComponentRows::new(prior.clone(), binding.clone())?;
    let rival = TestGdnComponentRows::new(prior.clone(), binding.clone())?;
    let mut owner = component_owner(context, rows.start())?;
    let live_bytes = context.allocated_bytes();
    require(live_bytes == CHUNK_DEVICE_CHARGE)?;
    let mut counts = Counts {
        readout: 0,
        state: 0,
        history: 0,
        differences: 0,
        guards: 0,
    };
    require(
        owner.validate_row(&rival.row(0)?, &binding, context).err()
            == Some(Error::IdentityMismatch),
    )?;
    require(
        owner.validate_row(&rows.row(1)?, &binding, context).err() == Some(Error::IdentityMismatch),
    )?;
    require(
        owner
            .validate_row(&rows.row(0)?, &BindingIdentity::test_identity(), context)
            .err()
            == Some(Error::IdentityMismatch),
    )?;
    require(rows.row(65).err() == Some(Error::IdentityMismatch))?;
    require(rows.seal(64).err() == Some(Error::IdentityMismatch))?;
    counts.guards += 5;
    let weights = convolution_weights();
    for (index, expected_readout) in expected.readouts.iter().enumerate() {
        let (history, h) = convolve(
            context,
            owner.history()?,
            &convolution_input(index),
            &weights,
            None,
        )?;
        let p = operands(index);
        let row = rows.row(index)?;
        let scope = Rc::new(());
        let readout = owner.compute(
            &row,
            scope.clone(),
            [&p.q, &p.k, &h[4096..], &p.gate, &p.beta],
        )?;
        require(owner.cursor == index && owner.inflight)?;
        require(
            owner
                .validate_row(&rows.row(index)?, &binding, context)
                .err()
                == Some(Error::IdentityMismatch),
        )?;
        let (buffer, values) = readout.into_parts(context, &owner.failed, &row, &scope)?;
        counts.differences += difference(&values, expected_readout)?;
        counts.readout += values.len();
        buffer.release().map_err(driver_error)?;
        let edge = owner.finish_row(row, history)?;
        // No model FFN is forged: consume only this local component edge.
        drop(edge);
        require(owner.cursor == index + 1 && !owner.inflight)?;
        require(context.allocated_bytes() == live_bytes)?;
        if index == 63 || index == 64 {
            let actual = download(
                owner.state.as_ref().ok_or(Error::IdentityMismatch)?,
                STATE_ELEMENTS,
            )?;
            let (state, history) = if index == 63 {
                (&expected.state64, &expected.history64)
            } else {
                (&expected.state65, &expected.history65)
            };
            counts.differences +=
                difference(&actual, state)? + difference(owner.history()?, history)?;
            counts.state += actual.len();
            counts.history += history.len();
        }
    }
    let seal = rows.seal(owner.cursor)?;
    seal.validate(&owner.start, owner.cursor)?;
    let rival_seal = rival.seal(65)?;
    require(
        rival_seal.validate(&owner.start, owner.cursor).err() == Some(Error::IdentityMismatch),
    )?;
    counts.guards += 1;
    let actual = download(
        owner.state.as_ref().ok_or(Error::IdentityMismatch)?,
        STATE_ELEMENTS,
    )?;
    // Actual canonical factory, but TEST-ONLY seal: no genuine layer/cache adoption claim.
    let canonical = GdnPrior::from_chunk_boundary(
        &prior,
        &seal,
        actual,
        owner.history.take().ok_or(Error::IdentityMismatch)?,
    )?;
    canonical.validate(
        &binding,
        &gdn_owner,
        layer,
        super::super::super::super::contract::Position::new(65, crate::qwen_forward::contract::position_dimension())?,
    )?;
    counts.differences += difference(canonical.values(), &expected.state65)?
        + difference(canonical.history(), &expected.history65)?;
    let rival_prior = GdnPrior::zero(binding.clone(), &gdn_owner, layer)?;
    require(seal.validate_prior(&rival_prior).err() == Some(Error::IdentityMismatch))?;
    counts.guards += 1;
    owner.cleanup()?;
    drop(owner);
    require(context.allocated_bytes() == 0)?;
    // Full-correct-shape scan at interior words; false then true proves status reset.
    let mut state = upload(context, &expected.state64)?;
    let mut guard = context.gdn_state_finite_guard().map_err(driver_error)?;
    for word in [17usize, STATE_ELEMENTS - 17] {
        state
            .copy_from_range(word * 4, &0x7fc0_0001u32.to_le_bytes())
            .map_err(driver_error)?;
        require(!guard.check_next_state(&state).map_err(driver_error)?)?;
        state
            .copy_from_range(word * 4, &expected.state64[word].to_bits().to_le_bytes())
            .map_err(driver_error)?;
        require(guard.check_next_state(&state).map_err(driver_error)?)?;
        require(!context.is_poisoned())?;
        counts.guards += 2;
    }
    guard.close().map_err(driver_error)?;
    state.release().map_err(driver_error)?;
    require(context.allocated_bytes() == 0)?;
    // NaN in actual source state reaches recurrence and next-state guard.
    for word in [17usize, STATE_ELEMENTS - 17] {
        let mut rejected = component_owner(context, rows.start())?;
        rejected
            .state
            .as_mut()
            .ok_or(Error::IdentityMismatch)?
            .copy_from_range(word * 4, &0x7fc0_0001u32.to_le_bytes())
            .map_err(driver_error)?;
        let p = operands(0);
        let (_, h) = convolve(
            context,
            prior.history(),
            &convolution_input(0),
            &weights,
            None,
        )?;
        require(
            rejected
                .compute(
                    &rows.row(0)?,
                    Rc::new(()),
                    [&p.q, &p.k, &h[4096..], &p.gate, &p.beta],
                )
                .err()
                == Some(Error::NonFinite),
        )?;
        require(
            rejected.cursor == 0
                && !rejected.inflight
                && !rejected.valid
                && !rejected.failed.get()
                && !context.is_poisoned(),
        )?;
        rejected.cleanup()?;
        drop(rejected);
        require(context.allocated_bytes() == 0)?;
        counts.guards += 1;
    }
    // Real computed readout is dropped before finish_row: local abort cannot
    // swap state/history, install a canonical prior or modify the original Rc.
    let mut aborted = component_owner(context, rows.start())?;
    let (_, h) = convolve(
        context,
        aborted.history()?,
        &convolution_input(0),
        &weights,
        None,
    )?;
    let p = operands(0);
    let readout = aborted.compute(
        &rows.row(0)?,
        Rc::new(()),
        [&p.q, &p.k, &h[4096..], &p.gate, &p.beta],
    )?;
    drop(readout);
    require(aborted.cursor == 0 && aborted.inflight)?;
    aborted.cleanup()?;
    drop(aborted);
    require(context.allocated_bytes() == 0)?;
    counts.differences += difference(prior.values(), &original_values)?
        + difference(prior.history(), &original_history)?;
    require(prior.next_position() == 0)?;
    // Replay the same prior after abort; new actual owner must reproduce first reference.
    let mut replay = component_owner(context, rows.start())?;
    let row = rows.row(0)?;
    let scope = Rc::new(());
    let readout = replay.compute(
        &row,
        scope.clone(),
        [&p.q, &p.k, &h[4096..], &p.gate, &p.beta],
    )?;
    let (buffer, values) = readout.into_parts(context, &replay.failed, &row, &scope)?;
    counts.differences += difference(&values, &expected.readouts[0])?;
    buffer.release().map_err(driver_error)?;
    replay.cleanup()?;
    drop(replay);
    require(context.allocated_bytes() == 0)?;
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
        "GDN_CHUNK_COMPONENT_JSON {{\"rows\":65,\"readout_words\":{},\"state64_65_words\":{},\"history64_65_words\":{},\"differences\":{},\"guard_checks\":{},\"allocated\":0,\"passed\":{},\"tagged_only\":true,\"model_gate\":false,\"base_source\":\"455558d045102df0f1bca9c7be7e70b44cdd8732aa8a35f386b17446018f450f\",\"recurrence_ptx\":\"7b2f203ce1b1b4c7e63bb56a1f7c351a213e1f5df9711ad2d8db3047aead9e25\"}}",
        counts.readout,
        counts.state,
        counts.history,
        counts.differences,
        counts.guards,
        counts.differences == 0
    );
    require(counts.differences == 0)
}

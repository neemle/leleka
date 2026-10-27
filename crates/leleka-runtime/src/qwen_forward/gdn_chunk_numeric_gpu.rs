//! One changed recurrence component proof, not a model or transaction oracle.
//! Tagged cfg(test) rows below deliberately do not attest production all48 seals.
use super::super::super::contract::{Dimension, LayerId};
use super::super::super::session::chunk::TestGdnComponentRows;
use super::super::{convolve, recur};
use super::*;
use leleka_cuda_driver::Driver;

const ROWS: usize = 65;
// Unchanged production preflight needs128MiB reserve. Actual peak is<16MiB;
// this typed160MiB cap does not allocate160MiB or relax any guard.
const BUDGET: usize = 160 * 1024 * 1024;

struct Operands {
    q: Vec<f32>,
    k: Vec<f32>,
    gate: [f32; 48],
    beta: [f32; 48],
}
fn operands(row: usize) -> Operands {
    Operands {
        q: (0..2048)
            .map(|i| ((i + row * 3) % 17) as f32 / 128.0 - 0.0625)
            .collect(),
        k: (0..2048)
            .map(|i| ((i * 3 + row * 5) % 19) as f32 / 128.0 - 0.0703125)
            .collect(),
        gate: std::array::from_fn(|i| -0.125 - ((i + row) % 4) as f32 / 16.0),
        beta: std::array::from_fn(|i| {
            if (i + row).is_multiple_of(2) {
                0.25
            } else {
                0.5
            }
        }),
    }
}
fn convolution_input(row: usize) -> Vec<f32> {
    (0..super::super::CHANNELS)
        .map(|i| {
            if row == 2 && i.is_multiple_of(2) {
                -0.0
            } else {
                ((i + row * 7) % 23) as f32 / 64.0 - 0.171875
            }
        })
        .collect()
}
fn convolution_weights() -> Vec<f32> {
    (0..4 * super::super::CHANNELS)
        .map(|i| ((i % 7) as f32 - 3.0) / 32.0)
        .collect()
}
fn difference(left: &[f32], right: &[f32]) -> Result<usize> {
    if left.len() != right.len() {
        return Err(Error::InvalidDimension);
    }
    if left.iter().chain(right).any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(left
        .iter()
        .zip(right)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count())
}
fn require(value: bool) -> Result<()> {
    if value {
        Ok(())
    } else {
        Err(Error::IdentityMismatch)
    }
}
struct Reference {
    readouts: Vec<Box<[f32]>>,
    state64: Box<[f32]>,
    state65: Box<[f32]>,
    history64: Box<[f32]>,
    history65: Box<[f32]>,
}
fn reference(context: &Context<'_>, prior: &GdnPrior) -> Result<Reference> {
    let mut state = prior.values().to_vec().into_boxed_slice();
    let mut history = prior.history().to_vec().into_boxed_slice();
    let weights = convolution_weights();
    let mut readouts = Vec::new();
    readouts
        .try_reserve_exact(ROWS)
        .map_err(|_| Error::InputAllocation)?;
    let mut state64 = None;
    let mut history64 = None;
    for row in 0..ROWS {
        // Actual unchanged convolution and recurrence FIRST for every row.
        let (next_history, h) =
            convolve(context, &history, &convolution_input(row), &weights, None)?;
        let p = operands(row);
        let (next, readout) = recur(context, &state, &p.q, &p.k, &h[4096..], &p.gate, &p.beta)?;
        state = next;
        history = next_history;
        readouts.push(readout);
        if row == 63 {
            state64 = Some(state.to_vec().into_boxed_slice());
            history64 = Some(history.to_vec().into_boxed_slice());
        }
        require(context.allocated_bytes() == 0)?;
    }
    Ok(Reference {
        readouts,
        state64: state64.ok_or(Error::IdentityMismatch)?,
        state65: state,
        history64: history64.ok_or(Error::IdentityMismatch)?,
        history65: history,
    })
}
// Production new() requires actual ModelBinding/cache. This tagged component
// initializer only owns actual buffers; it does not test constructor admission.
fn component_owner<'ctx>(
    context: &'ctx Context<'ctx>,
    start: GdnChunkStart,
) -> Result<GdnChunkDevice<'ctx>> {
    let mut owner = GdnChunkDevice {
        context,
        failed: Rc::new(Cell::new(false)),
        initial: None,
        verification: None,
        verified_rows: Vec::new(),
        start,
        state: None,
        next: None,
        guard: None,
        history: None,
        cursor: 0,
        inflight: false,
        valid: true,
        queue: None,
        queue_enabled: false,
    };
    validate_values(owner.start.prior().values(), STATE_ELEMENTS)?;
    preflight_budget(
        context.budget_bytes(),
        context
            .allocated_bytes()
            .checked_add(CHUNK_DEVICE_CHARGE)
            .ok_or(Error::Overflow)?,
    )?;
    owner.history = Some(owner.start.prior().history().to_vec().into_boxed_slice());
    owner.state = Some(upload(context, owner.start.prior().values())?);
    owner.next = Some(allocate(context, STATE_ELEMENTS)?);
    owner.guard = Some(context.gdn_state_finite_guard().map_err(driver_error)?);
    Ok(owner)
}
struct Counts {
    readout: usize,
    state: usize,
    history: usize,
    differences: usize,
    guards: usize,
}
fn exercise(context: &Context<'_>) -> Result<Counts> {
    let binding = BindingIdentity::test_identity(); // Tag only; never a fake pinned ModelBinding.
    let gdn_owner = super::super::GdnOwner::new();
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
        super::super::super::contract::Position::new(65, crate::qwen_forward::contract::position_dimension())?,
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

#[test]
#[ignore = "Root-only changed GDN65-row recurrence/finite/abort component"]
fn sixty_five_actual_recurrences_finite_and_local_abort_match_same_ptx_reference() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_GDN_CHUNK_COMPONENT").as_deref(),
        Ok("yes")
    );
    run_gdn_chunk_numeric().expect("changed GDN component refused after cleanup attempts");
}

// Batch adoption of the Strata-prefill step. Pure ownership/identity: no kernel
// runs here, the final state is a recognisable pattern written into `next`.
fn batch_adoption(context: &Context<'_>) -> Result<()> {
    let binding = BindingIdentity::test_identity();
    let gdn_owner = super::super::GdnOwner::new();
    let layer = LayerId::new(0, Dimension::new(48)?)?;
    let prior = GdnPrior::zero(binding.clone(), &gdn_owner, layer)?;
    let rows = TestGdnComponentRows::new(prior.clone(), binding.clone())?;
    let rival = TestGdnComponentRows::new(prior.clone(), binding.clone())?;
    let mut owner = component_owner(context, rows.start())?;
    let first: Vec<_> = (0..64).map(|i| rows.row(i)).collect::<Result<_>>()?;
    // Only the next consecutive rows from the cursor are a batch.
    require(owner.batch_operands(&[]).err() == Some(Error::IdentityMismatch))?;
    require(owner.batch_operands(&first[1..3]).err() == Some(Error::IdentityMismatch))?;
    require(owner.batch_operands(&[rival.row(0)?]).err() == Some(Error::IdentityMismatch))?;
    require(owner.batch_operands(&first[..2]).is_ok())?;
    let mut crossing: Vec<_> = first[..2].to_vec();
    crossing.push(rows.row(3)?);
    require(owner.batch_operands(&crossing).err() == Some(Error::IdentityMismatch))?;
    // A refused batch mutates nothing.
    require(owner.cursor == 0 && !owner.inflight && owner.valid)?;
    let before = download(owner.state.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
    // The device wrote the final state into `next`; it becomes the chunk state once.
    let pattern: Vec<f32> = (0..STATE_ELEMENTS).map(|i| (i % 29) as f32 / 64.0).collect();
    let mut bytes = Vec::new();
    for value in &pattern {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    owner
        .next
        .as_mut()
        .ok_or(Error::IdentityMismatch)?
        .copy_from(&bytes)
        .map_err(driver_error)?;
    let mut history = vec![0.25f32; HISTORY_ELEMENTS];
    history[7] = -0.5;
    let wrong = owner.finish_batch(first[1..4].to_vec(), history.clone().into_boxed_slice());
    require(wrong.err() == Some(Error::IdentityMismatch) && owner.cursor == 0)?;
    let nan = {
        let mut h = history.clone();
        h[3] = f32::NAN;
        h.into_boxed_slice()
    };
    require(owner.finish_batch(first.clone(), nan).err() == Some(Error::NonFinite) && owner.cursor == 0)?;
    let edges = owner.finish_batch(first.clone(), history.clone().into_boxed_slice())?;
    require(edges.len() == 64 && owner.cursor == 64 && !owner.inflight)?;
    for (index, edge) in edges.into_iter().enumerate() {
        require(edge.into_row().ordinal() == index)?;
    }
    let adopted = download(owner.state.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
    require(difference(&adopted, &pattern)? == 0)?;
    require(difference(owner.history()?, &history)? == 0)?;
    // The former chunk state is now the scratch `next`; the next batch starts at row 64.
    let swapped = download(owner.next.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
    require(difference(&swapped, &before)? == 0)?;
    require(owner.batch_operands(&first[..1]).err() == Some(Error::IdentityMismatch))?;
    require(owner.batch_operands(&[rows.row(64)?]).is_ok())?;
    let last = owner.finish_batch(vec![rows.row(64)?], history.clone().into_boxed_slice())?;
    require(last.len() == 1 && owner.cursor == 65)?;
    // A refused owner never takes a batch.
    owner.refuse(Error::NonFinite);
    require(owner.batch_operands(&[rows.row(0)?]).err() == Some(Error::IdentityMismatch))?;
    owner.cleanup()?;
    drop(owner);
    require(context.allocated_bytes() == 0)
}

#[test]
#[ignore = "Root-only changed GDN batch adoption component"]
fn batch_adoption_is_consecutive_atomic_and_swaps_the_final_state_once() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_GDN_CHUNK_COMPONENT").as_deref(),
        Ok("yes")
    );
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(BUDGET).unwrap();
    let operation = batch_adoption(&context);
    let allocated = context.allocated_bytes();
    context.close().unwrap();
    operation.expect("batch adoption refused");
    assert_eq!(allocated, 0);
}

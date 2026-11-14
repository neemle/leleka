//! GPU-test proof of batch adoption on a `GdnChunkDevice`: only the next consecutive rows form a batch, a refused
//! batch mutates nothing, an accepted one advances the cursor and swaps the final state into place once.
//! Pure ownership and identity: no kernel runs, the final state is a recognisable pattern.

use super::{
    BindingIdentity, Context, Dimension, Error, GdnChunkDevice, GdnChunkRow, GdnPrior, HISTORY_ELEMENTS, LayerId,
    Result, STATE_ELEMENTS, TestGdnComponentRows, component_owner, difference, download, driver_error, require,
};

// Batch adoption of the Strata-prefill step. Pure ownership/identity: no kernel
// runs here, the final state is a recognisable pattern written into `next`.
pub(super) fn batch_adoption(context: &Context<'_>) -> Result<()> {
    let (rows, rival) = adoption_rows()?;
    let mut owner = component_owner(context, rows.start())?;
    let first: Vec<_> = (0..64).map(|i| rows.row(i)).collect::<Result<_>>()?;
    batch_operand_guards(&mut owner, (&rows, &rival), &first)?;
    adoption_phase(&mut owner, &rows, &first)?;
    owner.cleanup()?;
    drop(owner);
    require(context.allocated_bytes() == 0)
}

// Two independent row sources over the same zero prior.
fn adoption_rows() -> Result<(TestGdnComponentRows, TestGdnComponentRows)> {
    let binding = BindingIdentity::test_identity();
    let gdn_owner = super::super::super::GdnOwner::new();
    let layer = LayerId::new(0, Dimension::new(48)?)?;
    let prior = GdnPrior::zero(binding.clone(), &gdn_owner, layer)?;
    let rows = TestGdnComponentRows::new(prior.clone(), binding.clone())?;
    let rival = TestGdnComponentRows::new(prior.clone(), binding.clone())?;
    Ok((rows, rival))
}

// The device writes the final state into `next`; the batch is refused, adopted and the chunk finished.
fn adoption_phase(owner: &mut GdnChunkDevice<'_>, rows: &TestGdnComponentRows, first: &[GdnChunkRow]) -> Result<()> {
    let before = download(owner.state.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
    // The device wrote the final state into `next`; it becomes the chunk state once.
    let pattern: Vec<f32> = (0..STATE_ELEMENTS).map(|i| (i % 29) as f32 / 64.0).collect();
    stage_final_state(owner, &pattern)?;
    let mut history = vec![0.25f32; HISTORY_ELEMENTS];
    history[7] = -0.5;
    refused_finishes(owner, first, &history)?;
    adopt_batch(owner, first, &history, (&pattern, &before))?;
    finish_chunk(owner, rows, first, &history)
}

// Only the next consecutive rows from the cursor are a batch; a refused batch mutates nothing.
fn batch_operand_guards(
    owner: &mut GdnChunkDevice<'_>,
    (rows, rival): (&TestGdnComponentRows, &TestGdnComponentRows),
    first: &[GdnChunkRow],
) -> Result<()> {
    require(owner.batch_operands(&[]).err() == Some(Error::IdentityMismatch))?;
    require(owner.batch_operands(&first[1..3]).err() == Some(Error::IdentityMismatch))?;
    require(owner.batch_operands(&[rival.row(0)?]).err() == Some(Error::IdentityMismatch))?;
    require(owner.batch_operands(&first[..2]).is_ok())?;
    let mut crossing: Vec<_> = first[..2].to_vec();
    crossing.push(rows.row(3)?);
    require(owner.batch_operands(&crossing).err() == Some(Error::IdentityMismatch))?;
    require(owner.cursor == 0 && !owner.inflight && owner.valid)
}

fn stage_final_state(owner: &mut GdnChunkDevice<'_>, pattern: &[f32]) -> Result<()> {
    let mut bytes = Vec::new();
    for value in pattern {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    owner.next.as_mut().ok_or(Error::IdentityMismatch)?.copy_from(&bytes).map_err(driver_error)
}

// A wrong row range and a non-finite history are refused without moving the cursor.
fn refused_finishes(owner: &mut GdnChunkDevice<'_>, first: &[GdnChunkRow], history: &[f32]) -> Result<()> {
    let wrong = owner.finish_batch(first[1..4].to_vec(), history.to_vec().into_boxed_slice());
    require(wrong.err() == Some(Error::IdentityMismatch) && owner.cursor == 0)?;
    let nan = {
        let mut h = history.to_vec();
        h[3] = f32::NAN;
        h.into_boxed_slice()
    };
    require(owner.finish_batch(first.to_vec(), nan).err() == Some(Error::NonFinite) && owner.cursor == 0)
}

// The accepted batch advances over all rows, adopts the pattern state once and swaps the former state into `next`.
fn adopt_batch(
    owner: &mut GdnChunkDevice<'_>,
    first: &[GdnChunkRow],
    history: &[f32],
    (pattern, before): (&[f32], &[f32]),
) -> Result<()> {
    let edges = owner.finish_batch(first.to_vec(), history.to_vec().into_boxed_slice())?;
    require(edges.len() == 64 && owner.cursor == 64 && !owner.inflight)?;
    for (index, edge) in edges.into_iter().enumerate() {
        require(edge.into_row().ordinal() == index)?;
    }
    adopted_states(owner, history, (pattern, before))
}

fn adopted_states(owner: &GdnChunkDevice<'_>, history: &[f32], (pattern, before): (&[f32], &[f32])) -> Result<()> {
    let adopted = download(owner.state.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
    require(difference(&adopted, pattern)? == 0)?;
    require(difference(owner.history()?, history)? == 0)?;
    swapped_state(owner, before)
}

fn swapped_state(owner: &GdnChunkDevice<'_>, before: &[f32]) -> Result<()> {
    // The former chunk state is now the scratch `next`; the next batch starts at row 64.
    let swapped = download(owner.next.as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
    require(difference(&swapped, before)? == 0)
}

// The last row closes the chunk; a refused owner never takes a batch.
fn finish_chunk(
    owner: &mut GdnChunkDevice<'_>,
    rows: &TestGdnComponentRows,
    first: &[GdnChunkRow],
    history: &[f32],
) -> Result<()> {
    require(owner.batch_operands(&first[..1]).err() == Some(Error::IdentityMismatch))?;
    require(owner.batch_operands(&[rows.row(64)?]).is_ok())?;
    let last = owner.finish_batch(vec![rows.row(64)?], history.to_vec().into_boxed_slice())?;
    require(last.len() == 1 && owner.cursor == 65)?;
    owner.refuse(Error::NonFinite);
    require(owner.batch_operands(&[rows.row(0)?]).err() == Some(Error::IdentityMismatch))
}

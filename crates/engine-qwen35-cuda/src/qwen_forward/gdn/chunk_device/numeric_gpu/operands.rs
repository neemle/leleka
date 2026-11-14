//! Deterministic row inputs, convolution data and the reference recurrence of the chunk-device GPU proof, plus the
//! component owner that holds real buffers without a model binding.

use super::{
    CHUNK_DEVICE_CHARGE, Cell, Context, Error, GdnChunkDevice, GdnChunkStart, GdnPrior, Operands, ROWS, Rc,
    RecurrenceOperands, Reference, Result, STATE_ELEMENTS, allocate, convolve, driver_error, preflight_budget, recur,
    upload, validate_values,
};

impl Operands {
    // The five recurrence operands of this row, with the value operand taken from the convolution output.
    fn recurrence<'a>(&'a self, v: &'a [f32]) -> RecurrenceOperands<'a> {
        RecurrenceOperands { q: &self.q, k: &self.k, v, gate: &self.gate, beta: &self.beta }
    }
}
pub(super) fn operands(row: usize) -> Operands {
    Operands {
        q: (0..2048).map(|i| ((i + row * 3) % 17) as f32 / 128.0 - 0.0625).collect(),
        k: (0..2048).map(|i| ((i * 3 + row * 5) % 19) as f32 / 128.0 - 0.0703125).collect(),
        gate: std::array::from_fn(|i| -0.125 - ((i + row) % 4) as f32 / 16.0),
        beta: std::array::from_fn(|i| if (i + row).is_multiple_of(2) { 0.25 } else { 0.5 }),
    }
}
pub(super) fn convolution_input(row: usize) -> Vec<f32> {
    (0..super::super::super::CHANNELS)
        .map(|i| if row == 2 && i.is_multiple_of(2) { -0.0 } else { ((i + row * 7) % 23) as f32 / 64.0 - 0.171875 })
        .collect()
}
pub(super) fn convolution_weights() -> Vec<f32> {
    (0..4 * super::super::super::CHANNELS).map(|i| ((i % 7) as f32 - 3.0) / 32.0).collect()
}
pub(super) fn difference(left: &[f32], right: &[f32]) -> Result<usize> {
    if left.len() != right.len() {
        return Err(Error::InvalidDimension);
    }
    if left.iter().chain(right).any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(left.iter().zip(right).filter(|(a, b)| a.to_bits() != b.to_bits()).count())
}
pub(super) fn require(value: bool) -> Result<()> {
    if value { Ok(()) } else { Err(Error::IdentityMismatch) }
}
pub(super) fn reference(context: &Context<'_>, prior: &GdnPrior) -> Result<Reference> {
    let mut state = prior.values().to_vec().into_boxed_slice();
    let mut history = prior.history().to_vec().into_boxed_slice();
    let weights = convolution_weights();
    let mut readouts = Vec::new();
    readouts.try_reserve_exact(ROWS).map_err(|_| Error::InputAllocation)?;
    let mut state64 = None;
    let mut history64 = None;
    for row in 0..ROWS {
        // Actual unchanged convolution and recurrence FIRST for every row.
        let (next_history, h) = convolve(context, &history, &convolution_input(row), &weights, None)?;
        let p = operands(row);
        let (next, readout) = recur(context, &state, p.recurrence(&h[4096..]))?;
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
pub(super) fn component_owner<'ctx>(
    context: &'ctx Context<'ctx>,
    start: GdnChunkStart,
) -> Result<GdnChunkDevice<'ctx>> {
    let mut owner = GdnChunkDevice::empty(context, Rc::new(Cell::new(false)), start);
    validate_values(owner.start.prior().values(), STATE_ELEMENTS)?;
    preflight_budget(
        context.budget_bytes(),
        context.allocated_bytes().checked_add(CHUNK_DEVICE_CHARGE).ok_or(Error::Overflow)?,
    )?;
    owner.history = Some(owner.start.prior().history().to_vec().into_boxed_slice());
    owner.state = Some(upload(context, owner.start.prior().values())?);
    owner.next = Some(allocate(context, STATE_ELEMENTS)?);
    owner.guard = Some(context.gdn_state_finite_guard().map_err(driver_error)?);
    Ok(owner)
}

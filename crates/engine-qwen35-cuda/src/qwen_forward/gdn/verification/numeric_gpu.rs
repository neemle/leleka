//! Numerical transport proof of the MTP verification journal (test-only; moved out of the parent file by STRA-338).
use super::{
    COUNTS, CandidatePair, Context, DeviceBuffer, Error, GdnStateFiniteGuard, Result, STATE_ELEMENTS, VALUES,
    VerifiedRowBuffers, allocate, compute_row, download, driver_error, upload,
};
use leleka_cuda_driver::Driver;

struct Numerical<'ctx> {
    prior: Option<DeviceBuffer<'ctx>>,
    rolling: [Option<DeviceBuffer<'ctx>>; 2],
    operands: Vec<[Option<DeviceBuffer<'ctx>>; 4]>,
    readout: Option<DeviceBuffer<'ctx>>,
    guard: Option<GdnStateFiniteGuard<'ctx>>,
}
impl<'ctx> Numerical<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        let mut owner = Self { prior: None, rolling: [None, None], operands: Vec::new(), readout: None, guard: None };
        if let Err(primary) = owner.allocate_all(context) {
            let _ = owner.close();
            return Err(primary);
        }
        Ok(owner)
    }
    fn allocate_all(&mut self, context: &'ctx Context<'ctx>) -> Result<()> {
        self.allocate_operands(context)?;
        self.prior = Some(allocate(context, STATE_ELEMENTS)?);
        for state in &mut self.rolling {
            *state = Some(allocate(context, STATE_ELEMENTS)?);
        }
        self.readout = Some(allocate(context, VALUES)?);
        self.guard = Some(context.gdn_state_finite_guard().map_err(driver_error)?);
        Ok(())
    }
    fn allocate_operands(&mut self, context: &'ctx Context<'ctx>) -> Result<()> {
        self.operands.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
        for _ in 0..3 {
            self.operands.push([None, None, None, None]);
            for (buffer, count) in self.operands.last_mut().ok_or(Error::IdentityMismatch)?.iter_mut().zip(COUNTS) {
                *buffer = Some(allocate(context, count)?);
            }
        }
        Ok(())
    }
    fn row(&mut self, context: &Context<'_>, index: usize, input: Option<usize>, output: usize) -> Result<Box<[f32]>> {
        let mut next = self.rolling[output].take().ok_or(Error::IdentityMismatch)?;
        let operation = self.compute(context, index, input, &mut next);
        self.rolling[output] = Some(next);
        operation
    }
    fn compute(
        &mut self,
        context: &Context<'_>,
        index: usize,
        input: Option<usize>,
        next: &mut DeviceBuffer<'ctx>,
    ) -> Result<Box<[f32]>> {
        let state = match input {
            Some(slot) => self.rolling[slot].as_ref(),
            None => self.prior.as_ref(),
        }
        .ok_or(Error::IdentityMismatch)?;
        let row = self.operands.get(index).ok_or(Error::IdentityMismatch)?;
        let buffers = VerifiedRowBuffers {
            state,
            products: operand_refs(row)?,
            next,
            readout: self.readout.as_mut().ok_or(Error::IdentityMismatch)?,
        };
        compute_row(context, buffers, self.guard.as_mut().ok_or(Error::IdentityMismatch)?)
    }
    fn close(&mut self) -> Result<()> {
        let mut primary = None;
        if let Some(guard) = self.guard.take()
            && let Err(error) = guard.close()
        {
            primary.get_or_insert(driver_error(error));
        }
        for row in &mut self.operands {
            for buffer in row {
                if let Some(buffer) = buffer.take()
                    && let Err(error) = buffer.release()
                {
                    primary.get_or_insert(driver_error(error));
                }
            }
        }
        for buffer in
            self.rolling.iter_mut().filter_map(Option::take).chain(self.prior.take()).chain(self.readout.take())
        {
            if let Err(error) = buffer.release() {
                primary.get_or_insert(driver_error(error));
            }
        }
        primary.map_or(Ok(()), Err)
    }
}
impl Drop for Numerical<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
fn operand_refs<'a, 'ctx>(row: &'a [Option<DeviceBuffer<'ctx>>; 4]) -> Result<[&'a DeviceBuffer<'ctx>; 4]> {
    Ok([
        row[0].as_ref().ok_or(Error::IdentityMismatch)?,
        row[1].as_ref().ok_or(Error::IdentityMismatch)?,
        row[2].as_ref().ok_or(Error::IdentityMismatch)?,
        row[3].as_ref().ok_or(Error::IdentityMismatch)?,
    ])
}
fn write(buffer: &mut DeviceBuffer<'_>, values: &[f32]) -> Result<()> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(values.len() * 4).map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    buffer.copy_from_owned(bytes).map_err(driver_error)
}
fn run_gdn_step(
    context: &Context<'_>,
    buffers: &[DeviceBuffer<'_>],
    next: &mut DeviceBuffer<'_>,
    readout: &mut DeviceBuffer<'_>,
) -> Result<CandidatePair> {
    context
        .gdn_step_f32(
            &buffers[0],
            leleka_cuda_driver::GdnQkv { q: &buffers[1], k: &buffers[2], v: &buffers[3] },
            leleka_cuda_driver::GdnGates { gate: &buffers[4], beta: &buffers[5] },
            leleka_cuda_driver::GdnStepResult { next_state: next, output: readout },
        )
        .map_err(driver_error)?;
    Ok((download(next, STATE_ELEMENTS)?, download(readout, VALUES)?))
}
fn step_candidate<'a>(
    context: &'a Context<'_>,
    buffers: &mut Vec<DeviceBuffer<'a>>,
    state: &[f32],
    row: &[Vec<f32>; 4],
) -> Result<CandidatePair> {
    for values in [state, &row[0][..2048], &row[0][2048..4096], &row[1][4096..], &row[2], &row[3]] {
        buffers.push(upload(context, values)?);
    }
    let mut next = allocate(context, STATE_ELEMENTS)?;
    let mut readout = allocate(context, VALUES)?;
    let run = run_gdn_step(context, buffers, &mut next, &mut readout);
    buffers.push(next);
    buffers.push(readout);
    run
}
// Literal old five-input native recurrence, including its complete state
// D2H finite check BEFORE readout. Always called before candidate execution.
fn original(context: &Context<'_>, state: &[f32], row: &[Vec<f32>; 4]) -> Result<CandidatePair> {
    let mut buffers = Vec::new();
    buffers.try_reserve_exact(8).map_err(|_| Error::InputAllocation)?;
    let operation = step_candidate(context, &mut buffers, state, row);
    let mut cleanup = None;
    for buffer in buffers {
        if let Err(error) = buffer.release() {
            cleanup.get_or_insert(driver_error(error));
        }
    }
    operation.and_then(|pair| cleanup.map_or(Ok(pair), Err))
}
fn exact(actual: &[f32], expected: &[f32], words: &mut usize) -> Result<()> {
    if actual.len() != expected.len() || actual.iter().zip(expected).any(|(a, b)| a.to_bits() != b.to_bits()) {
        return Err(Error::IdentityMismatch);
    }
    *words = words.checked_add(actual.len()).ok_or(Error::Overflow)?;
    Ok(())
}
fn row_value(signed_zero: bool, row: usize, role: usize, index: usize) -> f32 {
    if signed_zero && role < 2 {
        if (index + row) % 2 == 0 { -0.0 } else { 0.0 }
    } else {
        match role {
            0 => ((index % 17) as f32 - 8.0) / 128.0 + (row as f32) / 256.0,
            1 => ((index % 23) as f32 - 11.0) / 64.0 - (row as f32) / 128.0,
            2 => 0.875 + (index % 2) as f32 / 16.0,
            _ => 0.25 + (row as f32) / 16.0,
        }
    }
}
fn rows(signed_zero: bool) -> [[Vec<f32>; 4]; 3] {
    std::array::from_fn(|row| {
        std::array::from_fn(|role| (0..COUNTS[role]).map(|index| row_value(signed_zero, row, role, index)).collect())
    })
}
fn prior_state(signed_zero: bool) -> Vec<f32> {
    (0..STATE_ELEMENTS)
        .map(
            |index| {
                if signed_zero { if index % 2 == 0 { -0.0 } else { 0.0 } } else { ((index % 19) as f32 - 9.0) / 1024.0 }
            },
        )
        .collect()
}
/// All three genuine causal old results FIRST, not fitted to candidate.
fn expected_rows(context: &Context<'_>, prior: &[f32], inputs: &[[Vec<f32>; 4]; 3]) -> Result<Vec<CandidatePair>> {
    let mut expected = Vec::new();
    expected.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
    for row in inputs {
        let previous = expected.last().map(|pair: &CandidatePair| pair.0.as_ref()).unwrap_or(prior);
        expected.push(original(context, previous, row)?);
    }
    Ok(expected)
}
fn load_workspace(workspace: &mut Numerical<'_>, prior: &[f32], inputs: &[[Vec<f32>; 4]; 3]) -> Result<()> {
    write(workspace.prior.as_mut().ok_or(Error::IdentityMismatch)?, prior)?;
    for (buffers, row) in workspace.operands.iter_mut().zip(inputs) {
        for (buffer, values) in buffers.iter_mut().zip(row) {
            write(buffer.as_mut().ok_or(Error::IdentityMismatch)?, values)?;
        }
    }
    Ok(())
}
fn prior_bytes(workspace: &Numerical<'_>) -> Result<Vec<u8>> {
    workspace.prior.as_ref().ok_or(Error::IdentityMismatch)?.copy_to_owned(STATE_ELEMENTS * 4).map_err(driver_error)
}
fn replay_accepted(
    workspace: &mut Numerical<'_>,
    context: &Context<'_>,
    expected: &[CandidatePair],
    accepted: usize,
    words: &mut usize,
) -> Result<()> {
    for (index, pair) in expected.iter().take(accepted).enumerate() {
        let actual = workspace.row(context, index, index.checked_sub(1).map(|n| n % 2), index % 2)?;
        exact(&actual, &pair.1, words)?;
    }
    let actual =
        download(workspace.rolling[(accepted - 1) % 2].as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?;
    exact(&actual, &expected[accepted - 1].0, words)
}
/// Provisional full T3, then discard/replay each real accepted length.
fn replay_rows(
    workspace: &mut Numerical<'_>,
    context: &Context<'_>,
    expected: &[CandidatePair],
    words: &mut usize,
) -> Result<()> {
    for (index, pair) in expected.iter().enumerate() {
        let output = index % 2;
        let actual = workspace.row(context, index, index.checked_sub(1).map(|n| n % 2), output)?;
        exact(&actual, &pair.1, words)?;
    }
    for accepted in 1..=3 {
        replay_accepted(workspace, context, expected, accepted, words)?;
    }
    Ok(())
}
fn guard_check(guard: &mut Option<GdnStateFiniteGuard<'_>>, state: &DeviceBuffer<'_>) -> Result<bool> {
    guard.as_mut().ok_or(Error::IdentityMismatch)?.check_next_state(state).map_err(driver_error)
}
fn refuse_late_nonfinite(
    workspace: &mut Numerical<'_>,
    bad: usize,
    replacement: &[f32],
    guards: &mut usize,
) -> Result<()> {
    let state = workspace.rolling[0].as_mut().ok_or(Error::IdentityMismatch)?;
    state.copy_from_range(bad * 4, &f32::NAN.to_le_bytes()).map_err(driver_error)?;
    if !matches!(download(state, STATE_ELEMENTS), Err(Error::NonFinite)) {
        return Err(Error::IdentityMismatch);
    }
    if guard_check(&mut workspace.guard, state)? {
        return Err(Error::IdentityMismatch);
    }
    *guards += 1;
    write(state, replacement)?;
    if !guard_check(&mut workspace.guard, state)? {
        return Err(Error::IdentityMismatch);
    }
    *guards += 1;
    Ok(())
}
/// A valid row after the final late nonfinite refusal resets guard status.
fn reset_row(
    workspace: &mut Numerical<'_>,
    context: &Context<'_>,
    expected: &CandidatePair,
    words: &mut usize,
) -> Result<()> {
    let actual = workspace.row(context, 0, None, 0)?;
    exact(&actual, &expected.1, words)?;
    exact(&download(workspace.rolling[0].as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?, &expected.0, words)
}
fn bind_workspace<'a, 'c>(
    context: &'c Context<'c>,
    owner: &'a mut Option<Numerical<'c>>,
) -> Result<&'a mut Numerical<'c>> {
    if owner.is_none() {
        *owner = Some(Numerical::new(context)?);
    }
    owner.as_mut().ok_or(Error::IdentityMismatch)
}
fn replay_preserving_prior(
    workspace: &mut Numerical<'_>,
    context: &Context<'_>,
    expected: &[CandidatePair],
    words: &mut usize,
) -> Result<()> {
    let before = prior_bytes(workspace)?;
    replay_rows(workspace, context, expected, words)?;
    let after = prior_bytes(workspace)?;
    if before != after {
        return Err(Error::IdentityMismatch);
    }
    Ok(())
}
#[derive(Default)]
struct Tally {
    words: usize,
    guards: usize,
}
fn check_variant<'c>(
    context: &'c Context<'c>,
    owner: &mut Option<Numerical<'c>>,
    signed_zero: bool,
    tally: &mut Tally,
) -> Result<()> {
    let prior = prior_state(signed_zero);
    let inputs = rows(signed_zero);
    let expected = expected_rows(context, &prior, &inputs)?;
    let workspace = bind_workspace(context, owner)?;
    load_workspace(workspace, &prior, &inputs)?;
    replay_preserving_prior(workspace, context, &expected, &mut tally.words)?;
    tally.guards += 1; // Abort/rejected prefix scratch never mutated the actual prior.
    for bad in [17usize, STATE_ELEMENTS - 17] {
        refuse_late_nonfinite(workspace, bad, &expected[0].0, &mut tally.guards)?;
    }
    reset_row(workspace, context, &expected[0], &mut tally.words)
}
fn run_journal<'c>(context: &'c Context<'c>, owner: &mut Option<Numerical<'c>>) -> Result<(usize, usize)> {
    let mut tally = Tally::default();
    for signed_zero in [false, true] {
        check_variant(context, owner, signed_zero, &mut tally)?;
    }
    Ok((tally.words, tally.guards))
}
#[test]
#[ignore = "Root runs only this changed exact-device journal recurrence boundary"]
fn original_first_three_rows_and_each_accepted_replay_full_state_finite_abort_cleanup() {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_GDN_MTP_JOURNAL").as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(192 * 1024 * 1024).unwrap();
    let mut owner = None;
    let operation = run_journal(&context, &mut owner);
    let cleanup = owner.take().map(|mut owner| owner.close()).transpose();
    drop(owner);
    let allocated = context.allocated_bytes();
    let close = context.close();
    // Cleanup and Context close precede every final quality assertion.
    assert!(cleanup.is_ok());
    assert_eq!(allocated, 0);
    assert!(close.is_ok());
    assert_eq!(operation.unwrap(), (6_414_336, 10));
    println!("GDN_MTP_JOURNAL exact_words=6414336 guards=10 allocated=0 numerical_only=true");
}

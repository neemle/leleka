//! Private actual device owners for bounded MTP verification, never canonical state.
use super::super::session::{
    TargetStepOrigin,
    chunk::{GdnChunkRow, GdnChunkStart},
};
use super::*;
use leleka_cuda_driver::GdnStateFiniteGuard;
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
};

pub(in crate::qwen_forward) const DEVICE_BYTES: usize = 18_350_596;
const SLOTS: usize = 36 * 3;
const COUNTS: [usize; 4] = [CHANNELS, CHANNELS, 48, 48];
const RESERVE: usize = 128 * 1024 * 1024;
type LayerStorage<'ctx> = ([DeviceBuffer<'ctx>; 3], GdnStateFiniteGuard<'ctx>);

pub(in crate::qwen_forward) struct ActiveLease {
    binding: BindingIdentity,
    origin: TargetStepOrigin,
    chunk: Rc<()>,
    generation: u64,
    count: usize,
    valid: Cell<bool>,
}
pub(in crate::qwen_forward) struct VerifiedRow {
    lease: Rc<ActiveLease>,
    start: GdnChunkStart,
    row: GdnChunkRow,
    history: Rc<Box<[f32]>>,
}

pub(in crate::qwen_forward) struct Workspace<'ctx> {
    context: &'ctx Context<'ctx>,
    binding: BindingIdentity,
    failed: Rc<Cell<bool>>,
    operands: Vec<[Option<DeviceBuffer<'ctx>>; 4]>,
    states: [Option<DeviceBuffer<'ctx>>; 3],
    readout: Option<DeviceBuffer<'ctx>>,
    guard: Option<GdnStateFiniteGuard<'ctx>>,
    ready: Vec<Option<Weak<VerifiedRow>>>,
    active: Weak<ActiveLease>,
    generation: u64,
    #[cfg(all(any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
    native_fused: Option<(u64, Rc<RefCell<leleka_cuda_driver::GdnFusedT1<'ctx>>>)>,
}

pub(super) struct ReplaySeal {
    lease: Rc<ActiveLease>,
    last: Rc<VerifiedRow>,
    count: usize,
}

pub(super) struct PoolRow<'ctx> {
    owner: Rc<RefCell<Workspace<'ctx>>>,
    lease: Rc<ActiveLease>,
    index: usize,
    buffers: [Option<DeviceBuffer<'ctx>>; 4],
}

// Numerical transport proof only. This helper owns real CUDA buffers and calls
// the same production recurrence; it does not mint Binding/Row/Prefix authority.
#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod numeric_gpu {
    use super::*;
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
            let mut owner =
                Self { prior: None, rolling: [None, None], operands: Vec::new(), readout: None, guard: None };
            let operation = (|| -> Result<()> {
                owner.operands.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
                for _ in 0..3 {
                    owner.operands.push([None, None, None, None]);
                    for (buffer, count) in
                        owner.operands.last_mut().ok_or(Error::IdentityMismatch)?.iter_mut().zip(COUNTS)
                    {
                        *buffer = Some(allocate(context, count)?);
                    }
                }
                owner.prior = Some(allocate(context, STATE_ELEMENTS)?);
                for state in &mut owner.rolling {
                    *state = Some(allocate(context, STATE_ELEMENTS)?);
                }
                owner.readout = Some(allocate(context, VALUES)?);
                owner.guard = Some(context.gdn_state_finite_guard().map_err(driver_error)?);
                Ok(())
            })();
            if let Err(primary) = operation {
                let _ = owner.close();
                return Err(primary);
            }
            Ok(owner)
        }
        fn row(
            &mut self,
            context: &Context<'_>,
            index: usize,
            input: Option<usize>,
            output: usize,
        ) -> Result<Box<[f32]>> {
            let mut next = self.rolling[output].take().ok_or(Error::IdentityMismatch)?;
            let operation = (|| {
                let state = match input {
                    Some(slot) => self.rolling[slot].as_ref(),
                    None => self.prior.as_ref(),
                }
                .ok_or(Error::IdentityMismatch)?;
                let row = self.operands.get(index).ok_or(Error::IdentityMismatch)?;
                compute_row(
                    context,
                    state,
                    [
                        row[0].as_ref().ok_or(Error::IdentityMismatch)?,
                        row[1].as_ref().ok_or(Error::IdentityMismatch)?,
                        row[2].as_ref().ok_or(Error::IdentityMismatch)?,
                        row[3].as_ref().ok_or(Error::IdentityMismatch)?,
                    ],
                    &mut next,
                    self.readout.as_mut().ok_or(Error::IdentityMismatch)?,
                    self.guard.as_mut().ok_or(Error::IdentityMismatch)?,
                )
            })();
            self.rolling[output] = Some(next);
            operation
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
    fn write(buffer: &mut DeviceBuffer<'_>, values: &[f32]) -> Result<()> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(values.len() * 4).map_err(|_| Error::InputAllocation)?;
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        buffer.copy_from_owned(bytes).map_err(driver_error)
    }
    // Literal old five-input native recurrence, including its complete state
    // D2H finite check BEFORE readout. Always called before candidate execution.
    fn original(context: &Context<'_>, state: &[f32], row: &[Vec<f32>; 4]) -> Result<CandidatePair> {
        let mut buffers = Vec::new();
        buffers.try_reserve_exact(8).map_err(|_| Error::InputAllocation)?;
        let operation = (|| -> Result<CandidatePair> {
            for values in [state, &row[0][..2048], &row[0][2048..4096], &row[1][4096..], &row[2], &row[3]] {
                buffers.push(upload(context, values)?);
            }
            let mut next = allocate(context, STATE_ELEMENTS)?;
            let mut readout = allocate(context, VALUES)?;
            let run = (|| {
                context
                    .gdn_step_f32(
                        &buffers[0],
                        &buffers[1],
                        &buffers[2],
                        &buffers[3],
                        &buffers[4],
                        &buffers[5],
                        &mut next,
                        &mut readout,
                    )
                    .map_err(driver_error)?;
                Ok((download(&next, STATE_ELEMENTS)?, download(&readout, VALUES)?))
            })();
            buffers.push(next);
            buffers.push(readout);
            run
        })();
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
    fn rows(signed_zero: bool) -> [[Vec<f32>; 4]; 3] {
        std::array::from_fn(|row| {
            std::array::from_fn(|role| {
                (0..COUNTS[role])
                    .map(|index| {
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
                    })
                    .collect()
            })
        })
    }
    #[test]
    #[ignore = "Root runs only this changed exact-device journal recurrence boundary"]
    fn original_first_three_rows_and_each_accepted_replay_full_state_finite_abort_cleanup() {
        assert_eq!(std::env::var("LELEKA_STRA169_RUN_GDN_MTP_JOURNAL").as_deref(), Ok("yes"));
        let driver = Driver::load().unwrap();
        let device = driver.device(0).unwrap();
        let context = device.create_context(192 * 1024 * 1024).unwrap();
        let mut owner = None;
        let operation = (|| -> Result<(usize, usize)> {
            let mut words = 0usize;
            let mut guards = 0usize;
            for signed_zero in [false, true] {
                let prior: Vec<f32> = (0..STATE_ELEMENTS)
                    .map(|index| {
                        if signed_zero {
                            if index % 2 == 0 { -0.0 } else { 0.0 }
                        } else {
                            ((index % 19) as f32 - 9.0) / 1024.0
                        }
                    })
                    .collect();
                let inputs = rows(signed_zero);
                let mut expected = Vec::new();
                expected.try_reserve_exact(3).map_err(|_| Error::InputAllocation)?;
                // All three genuine causal old results FIRST, not fitted to candidate.
                for row in &inputs {
                    let previous = expected.last().map(|pair: &CandidatePair| pair.0.as_ref()).unwrap_or(&prior);
                    expected.push(original(&context, previous, row)?);
                }
                if owner.is_none() {
                    owner = Some(Numerical::new(&context)?);
                }
                let workspace = owner.as_mut().ok_or(Error::IdentityMismatch)?;
                write(workspace.prior.as_mut().ok_or(Error::IdentityMismatch)?, &prior)?;
                for (buffers, row) in workspace.operands.iter_mut().zip(&inputs) {
                    for (buffer, values) in buffers.iter_mut().zip(row) {
                        write(buffer.as_mut().ok_or(Error::IdentityMismatch)?, values)?;
                    }
                }
                let before = workspace
                    .prior
                    .as_ref()
                    .ok_or(Error::IdentityMismatch)?
                    .copy_to_owned(STATE_ELEMENTS * 4)
                    .map_err(driver_error)?;
                // Provisional full T3, then discard/replay each real accepted length.
                for (index, pair) in expected.iter().enumerate() {
                    let output = index % 2;
                    let actual = workspace.row(&context, index, index.checked_sub(1).map(|n| n % 2), output)?;
                    exact(&actual, &pair.1, &mut words)?;
                }
                for accepted in 1..=3 {
                    for (index, pair) in expected.iter().take(accepted).enumerate() {
                        let actual = workspace.row(&context, index, index.checked_sub(1).map(|n| n % 2), index % 2)?;
                        exact(&actual, &pair.1, &mut words)?;
                    }
                    let actual = download(
                        workspace.rolling[(accepted - 1) % 2].as_ref().ok_or(Error::IdentityMismatch)?,
                        STATE_ELEMENTS,
                    )?;
                    exact(&actual, &expected[accepted - 1].0, &mut words)?;
                }
                let after = workspace
                    .prior
                    .as_ref()
                    .ok_or(Error::IdentityMismatch)?
                    .copy_to_owned(STATE_ELEMENTS * 4)
                    .map_err(driver_error)?;
                if before != after {
                    return Err(Error::IdentityMismatch);
                }
                guards += 1; // Abort/rejected prefix scratch never mutated the actual prior.
                for bad in [17usize, STATE_ELEMENTS - 17] {
                    let state = workspace.rolling[0].as_mut().ok_or(Error::IdentityMismatch)?;
                    state.copy_from_range(bad * 4, &f32::NAN.to_le_bytes()).map_err(driver_error)?;
                    if !matches!(download(state, STATE_ELEMENTS), Err(Error::NonFinite)) {
                        return Err(Error::IdentityMismatch);
                    }
                    if workspace
                        .guard
                        .as_mut()
                        .ok_or(Error::IdentityMismatch)?
                        .check_next_state(state)
                        .map_err(driver_error)?
                    {
                        return Err(Error::IdentityMismatch);
                    }
                    guards += 1;
                    write(state, &expected[0].0)?;
                    if !workspace
                        .guard
                        .as_mut()
                        .ok_or(Error::IdentityMismatch)?
                        .check_next_state(state)
                        .map_err(driver_error)?
                    {
                        return Err(Error::IdentityMismatch);
                    }
                    guards += 1;
                }
                // A valid row after the final late nonfinite refusal resets guard status.
                let actual = workspace.row(&context, 0, None, 0)?;
                exact(&actual, &expected[0].1, &mut words)?;
                exact(
                    &download(workspace.rolling[0].as_ref().ok_or(Error::IdentityMismatch)?, STATE_ELEMENTS)?,
                    &expected[0].0,
                    &mut words,
                )?;
            }
            Ok((words, guards))
        })();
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
}

#[path = "gdn_verification/compute_row_fn.rs"]
mod compute_row_fn;
#[allow(unused_imports)]
pub(super) use compute_row_fn::compute_row;
#[path = "gdn_verification/impl_workspace.rs"]
mod impl_workspace;

//! Moved out of the parent module by STRA-338: the format tables, PreparedJob, DirectCpuPool and CompletedJob.

#[allow(unused_imports)]
use super::*;

impl GateUpFormat {
    pub(super) fn kind(self) -> i32 {
        match self {
            Self::Iq3Xxs => 18,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::Q2_0 => 42,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
        }
    }
    pub(super) fn block(self) -> (usize, usize) {
        match self {
            Self::Iq3Xxs => (256, 98),
            Self::Iq3S => (256, 110),
            Self::Iq2S => (256, 82),
            Self::Iq4Xs => (256, 136),
            Self::Q2_0 => (64, 18),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
        }
    }
}
impl DownFormat {
    pub(super) fn kind(self) -> i32 {
        match self {
            Self::Iq4Nl => 20,
            Self::Q2_0 => 42,
        }
    }
    pub(super) fn block(self) -> (usize, usize) {
        match self {
            Self::Iq4Nl => (32, 18),
            Self::Q2_0 => (64, 18),
        }
    }
}
/// `NonFinite` when any block of the three role matrices starts with an FP16 header that is Inf or NaN.
///
/// Every admitted family has one FP16 header at each original block start. Integer multipliers are bounded; this is a
/// guard, never a source proof.
fn validate_headers(roles: [(&[u8], usize); 3]) -> Result<()> {
    for (bytes, block) in roles {
        for at in (0..bytes.len()).step_by(block) {
            if u16::from_le_bytes([bytes[at], bytes[at + 1]]) & 0x7c00 == 0x7c00 {
                return Err(Error::NonFinite);
            }
        }
    }
    Ok(())
}

/// The complete native G|U|D owner: the three role matrices copied one after the other into one fallible allocation.
fn join_blob(gate: &[u8], up: &[u8], down: &[u8], gsize: usize, dsize: usize) -> Result<Box<[u8]>> {
    let size = gsize.checked_mul(2).and_then(|n| n.checked_add(dsize)).ok_or(Error::Shape)?;
    let mut blob = Vec::new();
    blob.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
    blob.extend_from_slice(gate);
    blob.extend_from_slice(up);
    blob.extend_from_slice(down);
    Ok(blob.into_boxed_slice())
}

/// `rows * H` zeroed output floats in one fallible allocation.
fn zeroed_output(rows: usize) -> Result<Box<[f32]>> {
    let mut output = Vec::new();
    output.try_reserve_exact(rows * H).map_err(|_| Error::Allocation)?;
    output.resize(rows * H, 0.0);
    Ok(output.into_boxed_slice())
}

/// The rows and the input of a job: 1..=MAX_ROWS rows of `H` finite floats.
fn validate_input(input: &[f32], rows: usize) -> Result<()> {
    if !(1..=MAX_ROWS).contains(&rows) || input.len() != rows * H {
        return Err(Error::Shape);
    }
    if input.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

/// The block (values, bytes) of the gate/up and down formats and the byte sizes of one gate/up and the down matrix.
fn matrix_sizes(gu: GateUpFormat, down: DownFormat) -> ((usize, usize), (usize, usize), usize, usize) {
    let (gq, gb) = gu.block();
    let (dq, db) = down.block();
    ((gq, gb), (dq, db), H / gq * gb * FF, FF / dq * db * H)
}

impl PreparedJob {
    pub fn new(
        gu: GateUpFormat,
        down: DownFormat,
        gate: Box<[u8]>,
        up: Box<[u8]>,
        down_bytes: Box<[u8]>,
        input: Box<[f32]>,
        rows: usize,
    ) -> Result<Self> {
        validate_input(&input, rows)?;
        let ((_, gb), (_, db), gsize, dsize) = matrix_sizes(gu, down);
        if gate.len() != gsize || up.len() != gsize || down_bytes.len() != dsize {
            return Err(Error::Shape);
        }
        validate_headers([(&gate[..], gb), (&up[..], gb), (&down_bytes[..], db)])?;
        let blob = join_blob(&gate, &up, &down_bytes, gsize, dsize)?;
        // Drop original role owners before output allocation; all numerical
        // consumers will use this immutable complete native G|U|D owner.
        drop(gate);
        drop(up);
        drop(down_bytes);
        let output = zeroed_output(rows)?;
        Ok(Self { gu, down, gate_bytes: gsize, up_bytes: gsize, down_bytes: dsize, rows, blob, input, output })
    }
    pub fn owned_bytes(&self) -> Result<usize> {
        self.input
            .len()
            .checked_add(self.output.len())
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(self.blob.len()))
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or(Error::BudgetExceeded)
    }
}
impl DirectCpuPool {
    pub fn new(workers: i32) -> Result<Self> {
        let native = ffi::NativePool::new(workers)?;
        let workers = native.workers()?;
        let pin_host = std::env::var("LELEKA_CPU_POOL_PIN_HOST").as_deref() != Ok("off");
        Ok(Self { native, workers, failed: false, pin_host, host_mask: None, _actor: PhantomData })
    }
    pub(super) fn pin_caller(&mut self) {
        if self.pin_host && self.host_mask.is_none() {
            if let (Some(mask), Some(&core)) = (rust_platform::current_affinity(), rust_platform::cores(false).first())
            {
                self.host_mask = Some(mask);
                rust_platform::pin(core);
            }
        }
    }
    pub fn workers(&self) -> usize {
        self.workers
    }
    /// `LELEKA_POOL_TIMING=1`: the host stage times of `compute_group` summed since the last call, in ms (see
    /// `POOL_TIMING_STAGES`).
    pub fn take_timing(&mut self) -> Option<[f64; POOL_TIMING_STAGES]> {
        self.native.take_timing()
    }
    /// Compute every expert of `group` into `out` in one two-phase dispatch (at most `MAX_JOBS` experts,
    /// all of the same gate/up and down formats). Only the pairs' rows of `out` are written.
    pub fn compute_group(
        &mut self,
        gu: GateUpFormat,
        down: DownFormat,
        group: &BorrowedGroup<'_>,
        out: &mut [f32],
    ) -> Result<()> {
        if self.failed {
            return Err(Error::Closed);
        }
        self.pin_caller();
        let result = self.native.compute_borrowed(gu.kind(), down.kind(), group, out);
        if matches!(result, Err(Error::NativeFailure | Error::Closed)) {
            self.failed = true;
        }
        result
    }
    /// Read every page of the experts' matrices on all workers after `MADV_WILLNEED` on all of them (for a
    /// file-mapped source; the pairs are ignored). Nothing is computed or written.
    pub fn prefetch(&mut self, gu: GateUpFormat, down: DownFormat, experts: &[BorrowedExpert<'_>]) -> Result<()> {
        if self.failed {
            return Err(Error::Closed);
        }
        let result = self.native.prefetch_borrowed(gu.kind(), down.kind(), experts);
        if matches!(result, Err(Error::NativeFailure | Error::Closed)) {
            self.failed = true;
        }
        result
    }
}

impl Drop for DirectCpuPool {
    fn drop(&mut self) {
        if let Some(mask) = self.host_mask.take() {
            rust_platform::restore_affinity(&mask);
        }
    }
}
impl CompletedJob {
    pub fn into_values(self) -> Box<[f32]> {
        self.values
    }
}

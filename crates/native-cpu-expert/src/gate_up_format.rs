//! Expert job data for the CPU pool: gate/up and down format codes with block sizes, input and header checks, the
//! concatenated G|U|D blob in PreparedJob, and DirectCpuPool, which computes or prefetches a group of experts directly.

use super::{
    BorrowedExpert, BorrowedGroup, CompletedJob, DirectCpuPool, DownFormat, Error, ExpertBytes, ExpertFormats, FF,
    GateUpFormat, H, MAX_ROWS, POOL_TIMING_STAGES, PhantomData, PhaseTrace, PreparedJob, Result, ffi, rust_platform,
};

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
    /// Bytes of one gate or up matrix (`FF` rows of `H` weights) and the bytes per block.
    pub(super) fn matrix_bytes(self) -> (usize, usize) {
        let (q, b) = self.block();
        (H / q * b * FF, b)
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
    /// Bytes of the down matrix (`H` rows of `FF` weights) and the bytes per block.
    pub(super) fn matrix_bytes(self) -> (usize, usize) {
        let (q, b) = self.block();
        (FF / q * b * H, b)
    }
    pub(super) fn block(self) -> (usize, usize) {
        match self {
            Self::Iq4Nl => (32, 18),
            Self::Q2_0 => (64, 18),
        }
    }
}
/// Row count in range, one `H`-float input row per job row, every input finite.
fn check_job_input(rows: usize, input: &[f32]) -> Result<()> {
    if !(1..=MAX_ROWS).contains(&rows) || input.len() != rows * H {
        return Err(Error::Shape);
    }
    if input.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
// Every admitted family has one FP16 header at each original block start.
// Integer multipliers are bounded; this is a guard, never a source proof.
fn check_fp16_headers(parts: [(&[u8], usize); 3]) -> Result<()> {
    for (bytes, block) in parts {
        for at in (0..bytes.len()).step_by(block) {
            if u16::from_le_bytes([bytes[at], bytes[at + 1]]) & 0x7c00 == 0x7c00 {
                return Err(Error::NonFinite);
            }
        }
    }
    Ok(())
}
/// The gate/up and down matrices concatenated into one immutable G|U|D owner; the role owners are dropped before
/// the caller allocates its output.
fn concat_blob(gate: Box<[u8]>, up: Box<[u8]>, down: Box<[u8]>, (gsize, dsize): (usize, usize)) -> Result<Box<[u8]>> {
    let size = gsize.checked_mul(2).and_then(|n| n.checked_add(dsize)).ok_or(Error::Shape)?;
    let mut blob = Vec::new();
    blob.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
    blob.extend_from_slice(&gate);
    blob.extend_from_slice(&up);
    blob.extend_from_slice(&down);
    // Drop original role owners before output allocation; all numerical
    // consumers will use this immutable complete native G|U|D owner.
    drop(gate);
    drop(up);
    drop(down);
    Ok(blob.into_boxed_slice())
}
/// `len` zeroed output floats.
fn zeroed_output(len: usize) -> Result<Box<[f32]>> {
    let mut output = Vec::new();
    output.try_reserve_exact(len).map_err(|_| Error::Allocation)?;
    output.resize(len, 0.0);
    Ok(output.into_boxed_slice())
}
impl PreparedJob {
    pub fn new(formats: ExpertFormats, bytes: ExpertBytes, input: Box<[f32]>, rows: usize) -> Result<Self> {
        let ExpertFormats { gu, down } = formats;
        let ExpertBytes { gate, up, down: down_bytes } = bytes;
        check_job_input(rows, &input)?;
        let (gsize, gb) = gu.matrix_bytes();
        let (dsize, db) = down.matrix_bytes();
        if gate.len() != gsize || up.len() != gsize || down_bytes.len() != dsize {
            return Err(Error::Shape);
        }
        check_fp16_headers([(&gate, gb), (&up, gb), (&down_bytes, db)])?;
        let blob = concat_blob(gate, up, down_bytes, (gsize, dsize))?;
        let output = zeroed_output(rows * H)?;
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
        let pin_host = crate::settings::var("LELEKA_CPU_POOL_PIN_HOST").as_deref() != Ok("off");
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
    /// `LELEKA_POOL_TIMING=1`: the host's stage times of `compute_group` summed since the last call, in ms
    /// (see `POOL_TIMING_STAGES`).
    pub fn take_timing(&mut self) -> Option<[f64; POOL_TIMING_STAGES]> {
        self.native.take_timing()
    }
    /// The phases dispatched since the last call, with per-thread times (`LELEKA_POOL_TIMING=layers`; else empty).
    pub fn take_trace(&mut self) -> Vec<PhaseTrace> {
        self.native.take_trace()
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

//! Device-resident PLE history buffer (read-back at commit, close/Drop) plus the small launch and guard value types
//! (LaunchGeometry, ScanExtent, PhaseGuards, WeightExtent) and kernel/scan helpers shared by the prompt-device phases.

use super::{A, BufferHandle, C, DeviceBuffer, Error, KernelArguments, OriginalPleHistory, Result};

impl OriginalPleHistory<'_> {
    /// The verifier may retain this exact device history across a captured
    /// window.  It receives the original allocation, never a readback or a
    /// reconstructed buffer; the owner remains responsible for its lifetime.
    pub fn device(&self) -> Result<&DeviceBuffer<'_>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let buffer = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(buffer.context, self.context) || buffer.len() != self.history_bytes()? {
            return Err(Error::InvalidQwenShape);
        }
        Ok(buffer)
    }
    /// Bytes of the history of the context's model: nine rows of the residual width.
    fn history_bytes(&self) -> Result<usize> {
        Ok(crate::OriginalHcShape::of(self.context.dims())?.ple_history_bytes())
    }
    /// ONE final layer history read at canonical commit, not per-row snapshots.
    pub fn final_values(&self) -> Result<Box<[f32]>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        let bytes = self.history_bytes()?;
        let raw = b.copy_to_owned(bytes)?;
        let mut out = Vec::new();
        out.try_reserve_exact(bytes / 4).map_err(|_| Error::HostAllocation)?;
        out.extend(raw.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)));
        if out.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("PLE history"));
        }
        Ok(out.into_boxed_slice())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.buffer.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    pub(super) fn close_inner(&mut self) -> Result<()> {
        self.failed = true;
        if let Some(b) = self.buffer.take() {
            if self.context.is_poisoned() {
                std::mem::forget(b);
                self.context.retain_driver();
                Err(Error::ContextPoisoned)
            } else {
                b.release()
            }
        } else {
            Ok(())
        }
    }
}
impl Drop for OriginalPleHistory<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
/// Grid and block size of one prompt-device kernel launch.
#[derive(Clone, Copy)]
pub(super) struct LaunchGeometry {
    grid: usize,
    block: u32,
}
impl LaunchGeometry {
    /// A launch of `grid` blocks of `block` threads.
    pub(super) const fn new(grid: usize, block: u32) -> Self {
        Self { grid, block }
    }
}
/// The tensor shape a finite scan covers: `width` values per row over `rows` rows.
#[derive(Clone, Copy)]
pub(super) struct ScanExtent {
    width: usize,
    rows: usize,
}
impl ScanExtent {
    /// A scan over `rows` rows of `width` values.
    pub(super) const fn new(width: usize, rows: usize) -> Self {
        Self { width, rows }
    }
}
/// The finite guards a command run is checked against: the rows scanned, the status words per row, the order the guard
/// slots are arbitrated in and the label of each slot for error messages.
#[derive(Clone, Copy)]
pub(super) struct PhaseGuards<'a> {
    pub(super) rows: usize,
    pub(super) stride: usize,
    pub(super) order: &'a [usize],
    pub(super) labels: &'a [&'static str],
}
/// The byte size and required alignment of a weight matrix.
#[derive(Clone, Copy)]
pub(super) struct WeightExtent {
    pub(super) size: usize,
    pub(super) alignment: u64,
}
impl WeightExtent {
    /// A weight of `size` bytes that must be `alignment`-aligned.
    pub(super) const fn new(size: usize, alignment: u64) -> Self {
        Self { size, alignment }
    }
}
/// How a GR read normalises: the RMS-norm epsilon and whether the preceding injection already normed the residual.
#[derive(Clone, Copy)]
pub(super) struct GrNormRequest {
    pub(super) epsilon: f32,
    pub(super) is_normed: bool,
}
pub(super) fn kernel(v: &mut Vec<C>, family: u8, index: usize, geometry: LaunchGeometry, args: Vec<A>) {
    let LaunchGeometry { grid, block } = geometry;
    v.push(C::Kernel { family, index, grid: grid as u32, block, args: KernelArguments::new(args) })
}
pub(super) fn scan_ple(v: &mut Vec<C>, data: BufferHandle, status: BufferHandle, extent: ScanExtent, role: i32) {
    let ScanExtent { width, rows: t } = extent;
    kernel(
        v,
        1,
        5,
        LaunchGeometry::new((width * t).div_ceil(256), 256),
        vec![A::Address(data), A::Address(status), A::I32(width as i32), A::I32(t as i32), A::I32(role)],
    )
}
pub(super) fn scan_gr(v: &mut Vec<C>, data: BufferHandle, status: BufferHandle, extent: ScanExtent, role: u32) {
    let ScanExtent { width, rows: t } = extent;
    kernel(
        v,
        2,
        4,
        LaunchGeometry::new((width * t).div_ceil(256), 256),
        vec![A::Address(data), A::Address(status), A::I64(width as i64), A::I64(t as i64), A::U32(role)],
    )
}
pub(super) fn bytes(n: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::HostAllocation)?;
    v.resize(n, 0);
    Ok(v)
}
pub(super) fn encode(x: &[f32]) -> Result<Vec<u8>> {
    let mut v = bytes(x.len().checked_mul(4).ok_or(Error::InvalidSize)?)?;
    for (a, b) in x.iter().zip(v.as_chunks_mut::<4>().0) {
        b.copy_from_slice(&a.to_le_bytes())
    }
    Ok(v)
}

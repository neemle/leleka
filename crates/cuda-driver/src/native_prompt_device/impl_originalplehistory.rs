//! Moved out of the parent module by STRA-338: impl OriginalPleHistory, impl Drop_for_OriginalPleHistory, fn kernel, fn scan_ple, fn scan_gr, fn bytes ....

#[allow(unused_imports)]
use super::*;

impl OriginalPleHistory<'_> {
    /// The verifier may retain this exact device history across a captured
    /// window.  It receives the original allocation, never a readback or a
    /// reconstructed buffer; the owner remains responsible for its lifetime.
    pub fn device(&self) -> Result<&DeviceBuffer<'_>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let buffer = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(buffer.context, self.context) || buffer.len() != 368640 {
            return Err(Error::InvalidQwenShape);
        }
        Ok(buffer)
    }
    /// ONE final layer history read at canonical commit, not per-row snapshots.
    pub fn final_values(&self) -> Result<Box<[f32]>> {
        if self.failed || self.context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        let raw = b.copy_to_owned(368640)?;
        let mut out = Vec::new();
        out.try_reserve_exact(92160)
            .map_err(|_| Error::HostAllocation)?;
        out.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x)),
        );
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
pub(super) fn kernel(v: &mut Vec<C>, family: u8, index: usize, grid: usize, block: u32, args: Vec<A>) {
    v.push(C::Kernel {
        family,
        index,
        grid: grid as u32,
        block,
        args: KernelArguments::new(args),
    })
}
pub(super) fn scan_ple(
    v: &mut Vec<C>,
    data: BufferHandle,
    status: BufferHandle,
    width: usize,
    t: usize,
    role: i32,
) {
    kernel(
        v,
        1,
        5,
        (width * t).div_ceil(256),
        256,
        vec![
            A::Address(data),
            A::Address(status),
            A::I32(width as i32),
            A::I32(t as i32),
            A::I32(role),
        ],
    )
}
pub(super) fn scan_gr(
    v: &mut Vec<C>,
    data: BufferHandle,
    status: BufferHandle,
    width: usize,
    t: usize,
    role: u32,
) {
    kernel(
        v,
        2,
        4,
        (width * t).div_ceil(256),
        256,
        vec![
            A::Address(data),
            A::Address(status),
            A::I64(width as i64),
            A::I64(t as i64),
            A::U32(role),
        ],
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

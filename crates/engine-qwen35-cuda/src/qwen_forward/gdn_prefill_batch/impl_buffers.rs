//! Moved out of the parent module by STRA-338: impl Buffers, fn release_pool.

#[allow(unused_imports)]
use super::*;

impl<'ctx> Buffers<'ctx> {
    pub(super) fn allocated_bytes(&self) -> usize {
        [
            &self.mixed,
            &self.mixed_h,
            &self.mixed_bf,
            &self.qkv,
            &self.z,
            &self.ab,
            &self.gate,
            &self.beta,
            &self.history,
            &self.next_history,
            &self.h,
            &self.y,
            &self.y16,
            &self.bo,
        ]
        .into_iter()
        .map(DeviceBuffer::len)
        .sum::<usize>()
            + self.mixed_bf_lo.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub(super) fn new(context: &'ctx Context<'ctx>, tokens: usize, profile: Bf16Profile) -> Result<Self> {
        let lo = profile == Bf16Profile::HighPlusLow;
        let sizes = Self::pool_sizes(tokens, lo);
        let mut pool = Vec::new();
        pool.try_reserve_exact(sizes.len()).map_err(|_| Error::InputAllocation)?;
        for bytes in sizes {
            match context.allocate(bytes) {
                Ok(buffer) => pool.push(buffer),
                Err(error) => {
                    let _ = release_pool(pool);
                    return Err(driver_error(error));
                }
            }
        }
        Self::from_pool(pool, lo)
    }
    fn pool_sizes(tokens: usize, lo: bool) -> Vec<usize> {
        let images = tokens * MIXED * 2;
        let mut sizes = vec![tokens * MIXED * 4, images, images];
        if lo {
            sizes.push(images);
        }
        sizes.extend([
            tokens * CHANNELS * 4,
            tokens * VALUES * 4,
            tokens * ALPHA_BETA * 4,
            tokens * VALUE_HEADS * 4,
            tokens * VALUE_HEADS * 4,
            HISTORY_ELEMENTS * 4,
            HISTORY_ELEMENTS * 4,
            tokens * CHANNELS * 4,
            tokens * VALUES * 4,
            tokens * VALUES * 2,
            tokens * MIXED * 4,
        ]);
        sizes
    }
    fn from_pool(pool: Vec<DeviceBuffer<'ctx>>, lo: bool) -> Result<Self> {
        let mut pool = pool.into_iter();
        let mut take = || pool.next().ok_or(Error::IdentityMismatch);
        Ok(Self {
            mixed: take()?,
            mixed_h: take()?,
            mixed_bf: take()?,
            mixed_bf_lo: if lo { Some(take()?) } else { None },
            qkv: take()?,
            z: take()?,
            ab: take()?,
            gate: take()?,
            beta: take()?,
            history: take()?,
            next_history: take()?,
            h: take()?,
            y: take()?,
            y16: take()?,
            bo: take()?,
        })
    }
    pub(super) fn release(self) -> Result<()> {
        let pool = [
            Some(self.mixed),
            Some(self.mixed_h),
            Some(self.mixed_bf),
            self.mixed_bf_lo,
            Some(self.qkv),
            Some(self.z),
            Some(self.ab),
            Some(self.gate),
            Some(self.beta),
            Some(self.history),
            Some(self.next_history),
            Some(self.h),
            Some(self.y),
            Some(self.y16),
            Some(self.bo),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        release_pool(pool)
    }
}
pub(super) fn release_pool(pool: Vec<DeviceBuffer<'_>>) -> Result<()> {
    let mut failure = None;
    for buffer in pool {
        if let Err(error) = buffer.release() {
            failure.get_or_insert(driver_error(error));
        }
    }
    failure.map_or(Ok(()), Err)
}

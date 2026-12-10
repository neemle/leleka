//! The per-call device buffers of one batched GDN prefill step: BF16/FP16 activation images, projection outputs and
//! rolling histories, sized for `tokens` rows. Allocated as one pool and released together, so a failed allocation
//! leaves nothing behind.
use crate::qwen_forward::gdn::shape_of;

use super::{Bf16Profile, Buffers, Context, DeviceBuffer, Error, Result, alpha_beta, driver_error, GdnShape};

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
        let sizes = Self::pool_sizes(shape_of(context), tokens, lo);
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
    fn pool_sizes(shape: GdnShape, tokens: usize, lo: bool) -> Vec<usize> {
        let GdnShape { mixed, channels, values, heads, history, .. } = shape;
        let images = tokens * mixed * 2;
        let mut sizes = vec![tokens * mixed * 4, images, images];
        if lo {
            sizes.push(images);
        }
        sizes.extend([
            tokens * channels * 4,
            tokens * values * 4,
            tokens * alpha_beta(shape) * 4,
            tokens * heads * 4,
            tokens * heads * 4,
            history * 4,
            history * 4,
            tokens * channels * 4,
            tokens * values * 4,
            tokens * values * 2,
            tokens * mixed * 4,
        ]);
        sizes
    }
    fn from_pool(pool: Vec<DeviceBuffer<'ctx>>, lo: bool) -> Result<Self> {
        let mut pool = pool.into_iter();
        let images = Images::take(&mut pool, lo)?;
        let projections = Projections::take(&mut pool)?;
        let rolling = Rolling::take(&mut pool)?;
        Ok(Self {
            mixed: images.mixed,
            mixed_h: images.mixed_h,
            mixed_bf: images.mixed_bf,
            mixed_bf_lo: images.mixed_bf_lo,
            qkv: projections.qkv,
            z: projections.z,
            ab: projections.ab,
            gate: projections.gate,
            beta: projections.beta,
            history: rolling.history,
            next_history: rolling.next_history,
            h: rolling.h,
            y: rolling.y,
            y16: rolling.y16,
            bo: rolling.bo,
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
type PoolIter<'ctx> = std::vec::IntoIter<DeviceBuffer<'ctx>>;
fn next_buffer<'ctx>(pool: &mut PoolIter<'ctx>) -> Result<DeviceBuffer<'ctx>> {
    pool.next().ok_or(Error::IdentityMismatch)
}
// The activation images of the pool: f32, high BF16 and, for the high-plus-low profile, the low BF16.
struct Images<'ctx> {
    mixed: DeviceBuffer<'ctx>,
    mixed_h: DeviceBuffer<'ctx>,
    mixed_bf: DeviceBuffer<'ctx>,
    mixed_bf_lo: Option<DeviceBuffer<'ctx>>,
}
impl<'ctx> Images<'ctx> {
    fn take(pool: &mut PoolIter<'ctx>, lo: bool) -> Result<Self> {
        let mixed = next_buffer(pool)?;
        let mixed_h = next_buffer(pool)?;
        let mixed_bf = next_buffer(pool)?;
        let mixed_bf_lo = if lo { Some(next_buffer(pool)?) } else { None };
        Ok(Self { mixed, mixed_h, mixed_bf, mixed_bf_lo })
    }
}
// The projection outputs of the pool.
struct Projections<'ctx> {
    qkv: DeviceBuffer<'ctx>,
    z: DeviceBuffer<'ctx>,
    ab: DeviceBuffer<'ctx>,
    gate: DeviceBuffer<'ctx>,
    beta: DeviceBuffer<'ctx>,
}
impl<'ctx> Projections<'ctx> {
    fn take(pool: &mut PoolIter<'ctx>) -> Result<Self> {
        let qkv = next_buffer(pool)?;
        let z = next_buffer(pool)?;
        let ab = next_buffer(pool)?;
        let gate = next_buffer(pool)?;
        let beta = next_buffer(pool)?;
        Ok(Self { qkv, z, ab, gate, beta })
    }
}
// The rolling histories and the recurrence outputs of the pool.
struct Rolling<'ctx> {
    history: DeviceBuffer<'ctx>,
    next_history: DeviceBuffer<'ctx>,
    h: DeviceBuffer<'ctx>,
    y: DeviceBuffer<'ctx>,
    y16: DeviceBuffer<'ctx>,
    bo: DeviceBuffer<'ctx>,
}
impl<'ctx> Rolling<'ctx> {
    fn take(pool: &mut PoolIter<'ctx>) -> Result<Self> {
        let history = next_buffer(pool)?;
        let next_history = next_buffer(pool)?;
        let h = next_buffer(pool)?;
        let y = next_buffer(pool)?;
        let y16 = next_buffer(pool)?;
        let bo = next_buffer(pool)?;
        Ok(Self { history, next_history, h, y, y16, bo })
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

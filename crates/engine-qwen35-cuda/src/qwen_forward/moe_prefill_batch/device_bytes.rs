//! Device buffers of one batched prefill MoE step: the per-call sizes in allocation order and the `Buffers` that
//! own them. Sizes depend on the window row count, the router profile and whether the combine runs. The pool is
//! released as a whole, and outputs are handed out only after the internal owners are released.

use super::{
    Buffers, Context, DeviceBuffer, EXPERTS, Error, FF, MIXED, MoeBf16Profile, Result, SELECTED, driver_error,
};

/// The buffers handed out by `Buffers::into_outputs`: `shared`, `sg`, `bo` and the route weights when kept.
pub(super) type StepOutputs<'ctx> =
    (DeviceBuffer<'ctx>, DeviceBuffer<'ctx>, Option<DeviceBuffer<'ctx>>, Option<DeviceBuffer<'ctx>>);

/// Device bytes one batched step allocates for `tokens` rows (without the persistent scratch / owner words and
/// without the caller's `dm`).
pub(super) fn device_bytes(tokens: usize, profile: MoeBf16Profile, combine: bool) -> Result<usize> {
    let images = tokens * MIXED * 2;
    let lo = if profile == MoeBf16Profile::HighPlusLow { images } else { 0 };
    [
        tokens * MIXED * 4,                           // mixed (f32 upload)
        images,                                       // mixed_h
        images,                                       // mixed_bf
        lo,                                           // mixed_bf_lo
        tokens * EXPERTS * 4,                         // logits
        tokens * SELECTED * 4,                        // ids
        tokens * SELECTED * 4,                        // weights
        tokens * FF * 4,                              // sgate
        tokens * FF * 4,                              // sup
        tokens * FF * 2,                              // sh_h
        tokens * MIXED * 4,                           // shared
        tokens * 4,                                   // sg
        if combine { tokens * MIXED * 4 } else { 0 }, // bo
    ]
    .into_iter()
    .try_fold(0usize, |sum, bytes| sum.checked_add(bytes))
    .ok_or(Error::Overflow)
}
impl<'ctx> Buffers<'ctx> {
    pub(super) fn new(
        context: &'ctx Context<'ctx>,
        tokens: usize,
        profile: MoeBf16Profile,
        combine: bool,
    ) -> Result<Self> {
        let lo = profile == MoeBf16Profile::HighPlusLow;
        let pool = allocate_pool(context, buffer_sizes(tokens, lo, combine))?;
        Self::from_pool(pool, lo, combine)
    }

    fn from_pool(pool: Vec<DeviceBuffer<'ctx>>, lo: bool, combine: bool) -> Result<Self> {
        let mut pool = pool.into_iter();
        let [mixed, mixed_h, mixed_bf] = take3(&mut pool)?;
        let mixed_bf_lo = take_optional(&mut pool, lo)?;
        let [logits, ids, weights, sgate, sup, sh_h, shared, sg] = take8(&mut pool)?;
        let bo = take_optional(&mut pool, combine)?;
        Ok(Self { mixed, mixed_h, mixed_bf, mixed_bf_lo, logits, ids, weights, sgate, sup, sh_h, shared, sg, bo })
    }
    /// Release the internal owners and hand `shared`, `sg`, `bo` and (when `keep_weights`) the route weights out.
    pub(super) fn into_outputs(self, keep_weights: bool) -> (StepOutputs<'ctx>, Result<()>) {
        let (weights_out, weights_pool) =
            if keep_weights { (Some(self.weights), None) } else { (None, Some(self.weights)) };
        let pool = [
            Some(self.mixed),
            Some(self.mixed_h),
            Some(self.mixed_bf),
            self.mixed_bf_lo,
            Some(self.logits),
            Some(self.ids),
            weights_pool,
            Some(self.sgate),
            Some(self.sup),
            Some(self.sh_h),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        ((self.shared, self.sg, self.bo, weights_out), release_pool(pool))
    }
    pub(super) fn release(self) -> Result<()> {
        let ((shared, sg, bo, _), internal) = self.into_outputs(false);
        let outputs = release_pool([Some(shared), Some(sg), bo].into_iter().flatten().collect());
        internal.and(outputs)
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

/// The byte size of every per-call buffer, in allocation order.
fn buffer_sizes(tokens: usize, lo: bool, combine: bool) -> Vec<usize> {
    let images = tokens * MIXED * 2;
    let mut sizes = vec![tokens * MIXED * 4, images, images];
    if lo {
        sizes.push(images);
    }
    sizes.extend([
        tokens * EXPERTS * 4,
        tokens * SELECTED * 4,
        tokens * SELECTED * 4,
        tokens * FF * 4,
        tokens * FF * 4,
        tokens * FF * 2,
        tokens * MIXED * 4,
        tokens * 4,
    ]);
    if combine {
        sizes.push(tokens * MIXED * 4);
    }
    sizes
}

fn allocate_pool<'ctx>(context: &'ctx Context<'ctx>, sizes: Vec<usize>) -> Result<Vec<DeviceBuffer<'ctx>>> {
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
    Ok(pool)
}

fn take_one<'ctx>(pool: &mut impl Iterator<Item = DeviceBuffer<'ctx>>) -> Result<DeviceBuffer<'ctx>> {
    pool.next().ok_or(Error::IdentityMismatch)
}

fn take_optional<'ctx>(
    pool: &mut impl Iterator<Item = DeviceBuffer<'ctx>>,
    present: bool,
) -> Result<Option<DeviceBuffer<'ctx>>> {
    if present { Ok(Some(take_one(pool)?)) } else { Ok(None) }
}

fn take3<'ctx>(pool: &mut impl Iterator<Item = DeviceBuffer<'ctx>>) -> Result<[DeviceBuffer<'ctx>; 3]> {
    Ok([take_one(pool)?, take_one(pool)?, take_one(pool)?])
}

fn take8<'ctx>(pool: &mut impl Iterator<Item = DeviceBuffer<'ctx>>) -> Result<[DeviceBuffer<'ctx>; 8]> {
    Ok([
        take_one(pool)?,
        take_one(pool)?,
        take_one(pool)?,
        take_one(pool)?,
        take_one(pool)?,
        take_one(pool)?,
        take_one(pool)?,
        take_one(pool)?,
    ])
}

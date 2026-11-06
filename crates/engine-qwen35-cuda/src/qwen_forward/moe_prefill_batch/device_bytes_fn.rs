//! Moved out of the parent module by STRA-338: fn device_bytes, impl Buffers, fn release_pool.

#[allow(unused_imports)]
use super::*;


/// Device bytes one batched step allocates for `tokens` rows (without the persistent scratch / owner words and
/// without the caller's `dm`).
pub(super) fn device_bytes(tokens: usize, profile: MoeBf16Profile, combine: bool) -> Result<usize> {
    let images = tokens * MIXED * 2;
    let lo = if profile == MoeBf16Profile::HighPlusLow {
        images
    } else {
        0
    };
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
        let images = tokens * MIXED * 2;
        let lo = profile == MoeBf16Profile::HighPlusLow;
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
        let mut pool = Vec::new();
        pool.try_reserve_exact(sizes.len())
            .map_err(|_| Error::InputAllocation)?;
        for bytes in sizes {
            match context.allocate(bytes) {
                Ok(buffer) => pool.push(buffer),
                Err(error) => {
                    let _ = release_pool(pool);
                    return Err(driver_error(error));
                }
            }
        }
        let mut pool = pool.into_iter();
        let mut take = || pool.next().ok_or(Error::IdentityMismatch);
        Ok(Self {
            mixed: take()?,
            mixed_h: take()?,
            mixed_bf: take()?,
            mixed_bf_lo: if lo { Some(take()?) } else { None },
            logits: take()?,
            ids: take()?,
            weights: take()?,
            sgate: take()?,
            sup: take()?,
            sh_h: take()?,
            shared: take()?,
            sg: take()?,
            bo: if combine { Some(take()?) } else { None },
        })
    }
    /// Release the internal owners and hand `shared`, `sg`, `bo` and (when `keep_weights`) the route weights out.
    pub(super) fn into_outputs(
        self,
        keep_weights: bool,
    ) -> (
        (
            DeviceBuffer<'ctx>,
            DeviceBuffer<'ctx>,
            Option<DeviceBuffer<'ctx>>,
            Option<DeviceBuffer<'ctx>>,
        ),
        Result<()>,
    ) {
        let (weights_out, weights_pool) = if keep_weights {
            (Some(self.weights), None)
        } else {
            (None, Some(self.weights))
        };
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
        (
            (self.shared, self.sg, self.bo, weights_out),
            release_pool(pool),
        )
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

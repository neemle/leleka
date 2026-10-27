//! Original Strata PREFILL MoE router + shared expert over a whole micro-window of genuine FFN reads (STRA-169,
//! option B). It is the batched replacement of the per-row `MoeRouteStage::route_from_ffn` projection + route and of
//! the per-row decode-arithmetic shared tail, for the prompt path only. It consumes the closed driver program
//! `MoePrefillBatch`: BF16 router GEMM over the whole window -> verbatim `route_kernel<16>` -> native dequant FP16
//! shared gate / up / down GEMMs with `swiglu_pair` -> BF16 shared scalar gate (-> optionally the verbatim
//! `moe_combine`). Decode, MTP and the already correct routed MMQ / expert-bank path are untouched.
//!
//! Authority: rows come only from the caller's genuine FFN `ResidualReady` reads (origin `GrRole::Ffn(layer)` is
//! re-checked here); this module mints no `RoutedExperts`. It returns validated raw top-10 rows; Root turns each into
//! the producer-owned `RoutedExperts` with the one-function hook of `route_batch_row` (see the delivery notes), which
//! reuses `route_with`'s own distinctness / range / ordering checks. Nothing is published unless the WHOLE window
//! drained finite: a refusal anywhere refuses every row.
#![allow(dead_code)]
use super::contract::{Dimension, Error, LayerId, Result, TokenLayer};
use super::gr::ResidualReady;
use super::qsa_index::driver_error;
use super::shared_expert_workspace::validate_descriptors;
use crate::model_binding::qwen4exp_input::{
    BindingIdentity, GrRole, ModelBinding, MoeWeightDescriptor,
};
use leleka_cuda_driver::{
    Context, DeviceBuffer, GdnGemm, GdnNativeFormat, MOE_BATCH_MAX_TOKENS, MOE_BATCH_SCRATCH_BYTES,
    MoePrefillBatch, MoeRouteBatch,
};

const MIXED: usize = 2560;
const EXPERTS: usize = 512;
const SELECTED: usize = 10;
const FF: usize = 640;
/// The unchanged independent working reserve every batched producer leaves free.
const RESERVE: usize = 128 * 1024 * 1024;

/// BF16 router / shared-scalar GEMM profile. `HighOnly` is the original default (`STRATA_PREFILL_BF16X2=0`);
/// `HighPlusLow` adds each activation's BF16 remainder as a second accumulating GEMM and is separately
/// profile-bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::qwen_forward) enum MoeBf16Profile {
    HighOnly,
    HighPlusLow,
}

/// Persistent owner of everything a batched MoE step needs beyond per-call buffers: the closed driver program owner
/// (status words, combine row map, two pinned modules) and one FP16 dequantization scratch. The GEMM adapter is NOT
/// owned here: it is the shared, exclusively loaned workspace of the common native batch owner and is passed to every
/// step. Create and charge it once per context; Root stores it next to the other batched resources.
pub(in crate::qwen_forward) const MOE_PREFILL_PERSISTENT_BYTES: usize = 3_279_396;
pub(in crate::qwen_forward) struct MoePrefillResources<'ctx> {
    context: &'ctx Context<'ctx>,
    batch: Option<MoePrefillBatch<'ctx>>,
    scratch: Option<DeviceBuffer<'ctx>>,
    profile: MoeBf16Profile,
}
impl<'ctx> MoePrefillResources<'ctx> {
    pub(in crate::qwen_forward) fn new(
        context: &'ctx Context<'ctx>,
        profile: MoeBf16Profile,
    ) -> Result<Self> {
        admit(context, MOE_PREFILL_PERSISTENT_BYTES)?;
        let batch = context.moe_prefill_batch().map_err(driver_error)?;
        let scratch = match context.allocate(MOE_BATCH_SCRATCH_BYTES) {
            Ok(scratch) => scratch,
            Err(error) => {
                let _ = batch.close();
                return Err(driver_error(error));
            }
        };
        Ok(Self {
            context,
            batch: Some(batch),
            scratch: Some(scratch),
            profile,
        })
    }
    pub(in crate::qwen_forward) fn validate_context(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(self.context, context) {
            return Err(Error::IdentityMismatch);
        }
        if context.is_poisoned()
            || self.batch.as_ref().is_none_or(MoePrefillBatch::is_failed)
            || self.scratch.is_none()
        {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn allocated_bytes(&self) -> usize {
        self.batch
            .as_ref()
            .map_or(0, MoePrefillBatch::allocated_bytes)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        let mut failure = None;
        if let Some(scratch) = self.scratch.take()
            && let Err(error) = scratch.release()
        {
            failure.get_or_insert(driver_error(error));
        }
        if let Some(batch) = self.batch.take()
            && let Err(error) = batch.close()
        {
            failure.get_or_insert(driver_error(error));
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Drop for MoePrefillResources<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

fn admit(context: &Context<'_>, bytes: usize) -> Result<()> {
    if context
        .allocated_bytes()
        .checked_add(bytes)
        .and_then(|n| n.checked_add(RESERVE))
        .is_none_or(|n| n > context.budget_bytes())
    {
        return Err(Error::InputAllocation);
    }
    let required = bytes.checked_add(RESERVE).ok_or(Error::Overflow)?;
    if context.is_poisoned() || context.memory_info().map_err(driver_error)?.0 < required {
        return Err(Error::InputAllocation);
    }
    Ok(())
}

/// The exact whole shared-expert weight owners of one layer, in the order of
/// `shared_expert_workspace::validate_descriptors`: gate, up, down, scalar. `keys` are the actual binding
/// descriptors the cache resolved the buffers from; sizes and kinds are re-checked here.
pub(in crate::qwen_forward) struct SharedWeights<'a, 'ctx> {
    pub(in crate::qwen_forward) keys: &'a [MoeWeightDescriptor; 4],
    pub(in crate::qwen_forward) buffers: [&'a DeviceBuffer<'ctx>; 4],
}
fn gate_up_format(key: MoeWeightDescriptor) -> Result<GdnNativeFormat> {
    match key.raw_kind {
        12 => Ok(GdnNativeFormat::Q4K),
        13 => Ok(GdnNativeFormat::Q5K),
        14 => Ok(GdnNativeFormat::Q6K),
        23 => Ok(GdnNativeFormat::Iq4Xs),
        _ => Err(Error::InvalidDimension),
    }
}
fn down_format(key: MoeWeightDescriptor) -> Result<GdnNativeFormat> {
    match key.raw_kind {
        8 => Ok(GdnNativeFormat::Q8_0),
        20 => Ok(GdnNativeFormat::Iq4Nl),
        _ => Err(Error::InvalidDimension),
    }
}

/// One row of a clean window: the genuine FFN read's identity and its raw validated top-10.
pub(in crate::qwen_forward) struct RouteRow {
    /// The actual binding of the FFN read this row was routed from (a row cannot be relabelled to another binding).
    binding: BindingIdentity,
    /// The FFN role of the producer read, retained for the consumer's current-session origin fence.
    origin: GrRole,
    pub(in crate::qwen_forward) identity: TokenLayer,
    pub(in crate::qwen_forward) ids: [i32; SELECTED],
    pub(in crate::qwen_forward) weights: [f32; SELECTED],
    // Only this module can mint a row (from a clean drained window).
    _sealed: (),
}

impl RouteRow {
    /// The consumer's origin fence: the row came from a genuine FFN read of `layer` under exactly this binding.
    pub(in crate::qwen_forward) fn validate_origin(
        &self,
        binding: &BindingIdentity,
        layer: LayerId,
    ) -> Result<()> {
        if !self.binding.matches(binding)
            || self.origin != GrRole::Ffn(layer.get())
            || self.identity.layer() != layer
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    }
}

/// Optional Original combine inputs: the exact `[10 * T][2560]` f32 routed-down matrix and the HOST row map (a
/// permutation of `0..10 * T`; checked by the driver, which also owns the device copy).
pub(in crate::qwen_forward) struct CombineInput<'a, 'ctx> {
    pub(in crate::qwen_forward) dm: &'a DeviceBuffer<'ctx>,
    pub(in crate::qwen_forward) slot: &'a [i32],
}

/// Products of a clean window. `shared` / `sg` (and `bo` when the combine ran) are device owners handed to the
/// caller; they must be released with [`MoeMicroProducts::release`].
pub(in crate::qwen_forward) struct MoeMicroProducts<'ctx> {
    rows: Vec<RouteRow>,
    shared: Option<DeviceBuffer<'ctx>>,
    sg: Option<DeviceBuffer<'ctx>>,
    bo: Option<DeviceBuffer<'ctx>>,
    /// The scanned-finite `[T][10]` f32 route weights of the drained window, retained only when the combine was
    /// deferred (`combine == None`); consumed by [`MoePrefillStage::combine_micro`] as the combine's weights.
    route_weights: Option<DeviceBuffer<'ctx>>,
}
impl<'ctx> MoeMicroProducts<'ctx> {
    pub(in crate::qwen_forward) fn rows(&self) -> &[RouteRow] {
        &self.rows
    }
    /// The consumer's origin fence over the whole window: exactly these genuine FFN rows (`expected`, in order) of
    /// `layer`, all routed under exactly this binding.
    pub(in crate::qwen_forward) fn validate_window(
        &self,
        binding: &BindingIdentity,
        layer: LayerId,
        expected: &[TokenLayer],
    ) -> Result<()> {
        if self.rows.is_empty() || self.rows.len() != expected.len() {
            return Err(Error::IdentityMismatch);
        }
        for (row, identity) in self.rows.iter().zip(expected) {
            row.validate_origin(binding, layer)?;
            if row.identity != *identity {
                return Err(Error::IdentityMismatch);
            }
        }
        Ok(())
    }
    pub(in crate::qwen_forward) fn into_rows(mut self) -> (Vec<RouteRow>, Result<()>) {
        let rows = std::mem::take(&mut self.rows);
        let release = self.close_inner();
        (rows, release)
    }
    /// Shared expert output `[T][2560]` f32 and the shared scalar gate logits `[T]` f32.
    pub(in crate::qwen_forward) fn shared(
        &self,
    ) -> Result<(&DeviceBuffer<'ctx>, &DeviceBuffer<'ctx>)> {
        Ok((
            self.shared.as_ref().ok_or(Error::IdentityMismatch)?,
            self.sg.as_ref().ok_or(Error::IdentityMismatch)?,
        ))
    }
    /// The combined `[T][2560]` output when the optional combine ran.
    pub(in crate::qwen_forward) fn combined(&self) -> Option<&DeviceBuffer<'ctx>> {
        self.bo.as_ref()
    }
    pub(in crate::qwen_forward) fn release(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        let mut failure = None;
        for buffer in [
            self.shared.take(),
            self.sg.take(),
            self.bo.take(),
            self.route_weights.take(),
        ]
        .into_iter()
        .flatten()
        {
            if let Err(error) = buffer.release() {
                failure.get_or_insert(driver_error(error));
            }
        }
        failure.map_or(Ok(()), Err)
    }
}
impl Drop for MoeMicroProducts<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// The same checks `route_with` applies to a CUDA route, on raw values: ids in range and distinct, weights
/// finite, inside `[0, 1]` and non-increasing (equal weights are valid).
pub(in crate::qwen_forward) fn validate_route_row(
    ids: &[i32; SELECTED],
    weights: &[f32; SELECTED],
) -> Result<()> {
    let mut seen = [false; EXPERTS];
    for index in 0..SELECTED {
        let slot = usize::try_from(ids[index]).map_err(|_| Error::InvalidExpert)?;
        if slot >= EXPERTS || std::mem::replace(&mut seen[slot], true) {
            return Err(Error::InvalidExpert);
        }
        if !weights[index].is_finite() {
            return Err(Error::NonFinite);
        }
        if !(0.0..=1.0).contains(&weights[index]) {
            return Err(Error::InvalidDimension);
        }
        if index > 0 && weights[index] > weights[index - 1] {
            return Err(Error::InvalidDimension);
        }
    }
    Ok(())
}

fn f32_bytes(values: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().checked_mul(4).ok_or(Error::Overflow)?)
        .map_err(|_| Error::InputAllocation)?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

/// Device bytes one batched step allocates for `tokens` rows (without the persistent scratch / owner words and
/// without the caller's `dm`).
fn device_bytes(tokens: usize, profile: MoeBf16Profile, combine: bool) -> Result<usize> {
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

/// Per-call device owners, released together unless handed to the caller.
struct Buffers<'ctx> {
    mixed: DeviceBuffer<'ctx>,
    mixed_h: DeviceBuffer<'ctx>,
    mixed_bf: DeviceBuffer<'ctx>,
    mixed_bf_lo: Option<DeviceBuffer<'ctx>>,
    logits: DeviceBuffer<'ctx>,
    ids: DeviceBuffer<'ctx>,
    weights: DeviceBuffer<'ctx>,
    sgate: DeviceBuffer<'ctx>,
    sup: DeviceBuffer<'ctx>,
    sh_h: DeviceBuffer<'ctx>,
    shared: DeviceBuffer<'ctx>,
    sg: DeviceBuffer<'ctx>,
    bo: Option<DeviceBuffer<'ctx>>,
}
impl<'ctx> Buffers<'ctx> {
    fn new(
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
    fn into_outputs(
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
    fn release(self) -> Result<()> {
        let ((shared, sg, bo, _), internal) = self.into_outputs(false);
        let outputs = release_pool([Some(shared), Some(sg), bo].into_iter().flatten().collect());
        internal.and(outputs)
    }
}
fn release_pool(pool: Vec<DeviceBuffer<'_>>) -> Result<()> {
    let mut failure = None;
    for buffer in pool {
        if let Err(error) = buffer.release() {
            failure.get_or_insert(driver_error(error));
        }
    }
    failure.map_or(Ok(()), Err)
}

pub(crate) struct MoePrefillStage;

impl MoePrefillStage {
    /// Exact per-window device owners; the genuine caller preflights cache
    /// headroom before acquiring immutable shared weights.
    pub(in crate::qwen_forward) fn transient_bytes(
        tokens: usize,
        profile: MoeBf16Profile,
    ) -> Result<usize> {
        if !(1..=64).contains(&tokens) {
            return Err(Error::InvalidDimension);
        }
        device_bytes(tokens, profile, false)
    }
    /// The batched Strata-prefill router + shared expert over `reads`, the genuine FFN reads of the consecutive
    /// rows of one window of `layer`. `current` is the actual device context the window's callback lends,
    /// `router` the exact BF16 `[512][2560]` router matrix of the layer, `weights` the layer's shared-expert
    /// owners, `gemm` the exclusively loaned shared workspace adapter (retained through the final drain of this
    /// call). With `combine`, the Original `moe_combine` runs too and its output is part of the products.
    #[allow(clippy::too_many_arguments)] // Genuine reads, context, weights and loans.
    pub(in crate::qwen_forward) fn route_shared_micro<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        reads: &[&ResidualReady],
        current: &'ctx Context<'ctx>,
        router: &DeviceBuffer<'_>,
        weights: SharedWeights<'_, 'ctx>,
        combine: Option<CombineInput<'_, 'ctx>>,
        resources: &mut MoePrefillResources<'ctx>,
        gemm: &dyn GdnGemm,
    ) -> Result<MoeMicroProducts<'ctx>> {
        resources.validate_context(current)?;
        let tokens = reads.len();
        if tokens == 0 || tokens > MOE_BATCH_MAX_TOKENS {
            return Err(Error::IdentityMismatch);
        }
        let expected = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        if expected != layer {
            return Err(Error::IdentityMismatch);
        }
        if binding.expert_count() != EXPERTS as u32
            || binding.expert_used_count() != SELECTED as u32
        {
            return Err(Error::InvalidDimension);
        }
        // The layer's router weights must be this binding's own (as in `route_from_ffn`).
        let route_weights = binding
            .moe_route_weights(layer.get())
            .map_err(|_| Error::IdentityMismatch)?;
        if !route_weights.matches(&binding.identity(), layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        // Genuine reads only: origin, layer, and strictly consecutive positions.
        let mut host = Vec::new();
        host.try_reserve_exact(tokens * MIXED)
            .map_err(|_| Error::InputAllocation)?;
        let mut identities: Vec<TokenLayer> = Vec::new();
        identities
            .try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        for read in reads {
            read.validate_origin(&binding.identity(), GrRole::Ffn(layer.get()))?;
            let identity = read.identity();
            if identity.layer() != layer {
                return Err(Error::IdentityMismatch);
            }
            if let Some(previous) = identities.last().copied()
                && previous.position().get().checked_add(1) != Some(identity.position().get())
            {
                return Err(Error::IdentityMismatch);
            }
            let values = read.mixed();
            if values.len() != MIXED {
                return Err(Error::InvalidDimension);
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
            host.extend_from_slice(values);
            identities.push(identity);
        }
        // The shared expert's real descriptors, sizes and formats.
        validate_descriptors(weights.keys)?;
        // `validate_descriptors` makes all four keys agree; they must also be THIS layer's, before any CUDA write.
        if weights.keys.iter().any(|key| key.layer != layer.get()) {
            return Err(Error::IdentityMismatch);
        }
        for (buffer, key) in weights.buffers.iter().zip(weights.keys) {
            if buffer.len() != key.bytes {
                return Err(Error::IdentityMismatch);
            }
        }
        let gate_format = gate_up_format(weights.keys[0])?;
        let up_format = gate_up_format(weights.keys[1])?;
        let down = down_format(weights.keys[2])?;
        if router.len() != EXPERTS * MIXED * 2 {
            return Err(Error::InvalidDimension);
        }
        let profile = resources.profile;
        let with_combine = combine.is_some();
        if let Some(input) = &combine
            && (input.slot.len() != tokens * SELECTED
                || input.dm.len() != tokens * SELECTED * MIXED * 4)
        {
            return Err(Error::InvalidDimension);
        }
        admit(current, device_bytes(tokens, profile, with_combine)?)?;
        let mixed_bytes = f32_bytes(&host)?;
        let mut buffers = Buffers::new(current, tokens, profile, with_combine)?;

        let operation = (|| -> Result<MoeRouteBatch> {
            buffers
                .mixed
                .copy_from(&mixed_bytes)
                .map_err(driver_error)?;
            let MoePrefillResources { batch, scratch, .. } = &mut *resources;
            let batch = batch.as_mut().ok_or(Error::IdentityMismatch)?;
            let scratch = scratch.as_ref().ok_or(Error::IdentityMismatch)?;
            let mut prefix = batch.begin(tokens, gemm).map_err(driver_error)?;
            let program = (|| -> std::result::Result<(), leleka_cuda_driver::Error> {
                prefix.pack_mixed(
                    &buffers.mixed,
                    &buffers.mixed_h,
                    &buffers.mixed_bf,
                    buffers.mixed_bf_lo.as_ref(),
                )?;
                prefix.route(router, &buffers.logits, &buffers.ids, &buffers.weights)?;
                prefix.shared_gate(gate_format, weights.buffers[0], scratch, &buffers.sgate)?;
                prefix.shared_up(up_format, weights.buffers[1], scratch, &buffers.sup)?;
                prefix.swiglu(&buffers.sh_h)?;
                prefix.shared_down(down, weights.buffers[2], scratch, &buffers.shared)?;
                prefix.shared_scalar(weights.buffers[3], &buffers.sg)?;
                if let (Some(input), Some(bo)) = (&combine, buffers.bo.as_ref()) {
                    prefix.combine(input.dm, input.slot, bo)?;
                }
                Ok(())
            })();
            // `finish` drains what was admitted and itself returns the latched admission error only when the
            // drain showed no numerical refusal, so an earlier non-finite stage outranks a later admission error.
            let _ = program;
            let completion = prefix.finish().map_err(driver_error)?;
            completion.into_route().map_err(|_| Error::NonFinite)
        })();
        let route = match operation {
            Ok(route) => route,
            Err(primary) => {
                let _ = buffers.release();
                return Err(primary);
            }
        };
        let mut rows = Vec::new();
        rows.try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        let assembled = (|| -> Result<()> {
            if route.ids.len() != tokens * SELECTED || route.weights.len() != tokens * SELECTED {
                return Err(Error::InvalidDimension);
            }
            for (index, identity) in identities.into_iter().enumerate() {
                let ids: [i32; SELECTED] = std::array::from_fn(|k| route.ids[index * SELECTED + k]);
                let row_weights: [f32; SELECTED] =
                    std::array::from_fn(|k| route.weights[index * SELECTED + k]);
                validate_route_row(&ids, &row_weights)?;
                rows.push(RouteRow {
                    binding: binding.identity(),
                    origin: GrRole::Ffn(layer.get()),
                    identity,
                    ids,
                    weights: row_weights,
                    _sealed: (),
                });
            }
            Ok(())
        })();
        if let Err(primary) = assembled {
            let _ = buffers.release();
            return Err(primary);
        }
        let ((shared, sg, bo, route_weights), internal) = buffers.into_outputs(!with_combine);
        let products = MoeMicroProducts {
            rows,
            shared: Some(shared),
            sg: Some(sg),
            bo,
            route_weights,
        };
        if let Err(error) = internal {
            drop(products);
            return Err(error);
        }
        Ok(products)
    }

    /// The separate Original `moe_combine` of a window whose `route_shared_micro` ran with `combine = None`. Runs
    /// after the caller's actual routed down projections exist as ONE exact `[10 * T][2560]` f32 buffer
    /// (`combine.dm`, row `t * 10 + k` = route slot `k` of window row `t`; `combine.slot` the HOST permutation of
    /// `0..10 * T`, the identity for that layout). It consumes only the products' own genuine device outputs (the
    /// scanned route weights, `shared`, `sg`): no re-route, no shared recompute, no host-supplied operand. The window
    /// is first fenced against `expected` (the actual chunk rows' identities, in order) and `binding`/`layer`; the
    /// whole `bo` output is scanned (which also covers every `dm` element) and is stored in `products` only after a
    /// clean complete drain. Single-use: a window whose `route_shared_micro` ran the combine, or that already
    /// combined, is refused.
    #[allow(clippy::too_many_arguments)] // Genuine window, identities, context, loans.
    pub(in crate::qwen_forward) fn combine_micro<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        expected: &[TokenLayer],
        current: &'ctx Context<'ctx>,
        products: &mut MoeMicroProducts<'ctx>,
        combine: CombineInput<'_, 'ctx>,
        resources: &mut MoePrefillResources<'ctx>,
        gemm: &dyn GdnGemm,
    ) -> Result<()> {
        resources.validate_context(current)?;
        let tokens = expected.len();
        if tokens == 0 || tokens > MOE_BATCH_MAX_TOKENS {
            return Err(Error::IdentityMismatch);
        }
        let checked = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        if checked != layer {
            return Err(Error::IdentityMismatch);
        }
        if binding.expert_count() != EXPERTS as u32
            || binding.expert_used_count() != SELECTED as u32
        {
            return Err(Error::InvalidDimension);
        }
        // The window's own origin: actual binding, FFN role of this layer, exactly the caller's rows.
        products.validate_window(&binding.identity(), layer, expected)?;
        if products.bo.is_some() || products.route_weights.is_none() {
            return Err(Error::IdentityMismatch);
        }
        if combine.slot.len() != tokens * SELECTED
            || combine.dm.len() != tokens * SELECTED * MIXED * 4
        {
            return Err(Error::InvalidDimension);
        }
        let bytes = tokens * MIXED * 4;
        admit(current, bytes)?;
        let bo = current.allocate(bytes).map_err(driver_error)?;
        let operation = (|| -> Result<()> {
            let batch = resources.batch.as_mut().ok_or(Error::IdentityMismatch)?;
            let route_weights = products
                .route_weights
                .as_ref()
                .ok_or(Error::IdentityMismatch)?;
            let shared = products.shared.as_ref().ok_or(Error::IdentityMismatch)?;
            let sg = products.sg.as_ref().ok_or(Error::IdentityMismatch)?;
            let mut prefix = batch.begin_combine(tokens, gemm).map_err(driver_error)?;
            // As in `route_shared_micro`: `finish` alone decides, so an admission error here is reported only when
            // the drain showed no numerical refusal.
            let _ = prefix.combine_from(route_weights, shared, sg, combine.dm, combine.slot, &bo);
            let completion = prefix.finish().map_err(driver_error)?;
            if completion.numerical_refusal().is_some() {
                return Err(Error::NonFinite);
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            let _ = bo.release();
            return Err(primary);
        }
        products.bo = Some(bo);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descending() -> ([i32; SELECTED], [f32; SELECTED]) {
        (
            std::array::from_fn(|i| (i * 7) as i32),
            std::array::from_fn(|i| 0.2 - i as f32 * 0.01),
        )
    }

    #[test]
    fn a_route_row_needs_distinct_in_range_ids_and_finite_ordered_unit_weights() {
        let (ids, weights) = descending();
        assert!(validate_route_row(&ids, &weights).is_ok());
        // Equal weights are valid (distinct probabilities may round together).
        assert!(validate_route_row(&ids, &[0.1; SELECTED]).is_ok());
        let mut duplicate = ids;
        duplicate[3] = duplicate[1];
        assert_eq!(
            validate_route_row(&duplicate, &weights),
            Err(Error::InvalidExpert)
        );
        let mut high = ids;
        high[0] = EXPERTS as i32;
        assert_eq!(
            validate_route_row(&high, &weights),
            Err(Error::InvalidExpert)
        );
        let mut negative = ids;
        negative[0] = -1;
        assert_eq!(
            validate_route_row(&negative, &weights),
            Err(Error::InvalidExpert)
        );
        let mut nan = weights;
        nan[2] = f32::NAN;
        assert_eq!(validate_route_row(&ids, &nan), Err(Error::NonFinite));
        let mut over = weights;
        over[0] = 1.5;
        assert_eq!(
            validate_route_row(&ids, &over),
            Err(Error::InvalidDimension)
        );
        let mut rising = weights;
        rising.swap(0, 9);
        assert_eq!(
            validate_route_row(&ids, &rising),
            Err(Error::InvalidDimension)
        );
    }

    #[test]
    fn shared_formats_are_the_six_real_native_kinds() {
        let key = |raw_kind| MoeWeightDescriptor {
            layer: 0,
            expert: None,
            role: 0,
            raw_kind,
            columns: MIXED,
            rows: FF,
            bytes: 0,
        };
        for (raw, format) in [
            (12, GdnNativeFormat::Q4K),
            (13, GdnNativeFormat::Q5K),
            (14, GdnNativeFormat::Q6K),
            (23, GdnNativeFormat::Iq4Xs),
        ] {
            assert_eq!(gate_up_format(key(raw)).unwrap(), format);
        }
        for (raw, format) in [(8, GdnNativeFormat::Q8_0), (20, GdnNativeFormat::Iq4Nl)] {
            assert_eq!(down_format(key(raw)).unwrap(), format);
        }
        assert!(gate_up_format(key(8)).is_err());
        assert!(down_format(key(12)).is_err());
    }

    #[test]
    fn device_bytes_follow_the_prompt_path_buffer_set() {
        let high = device_bytes(64, MoeBf16Profile::HighOnly, false).unwrap();
        let low = device_bytes(64, MoeBf16Profile::HighPlusLow, false).unwrap();
        assert_eq!(low - high, 64 * MIXED * 2);
        let combined = device_bytes(64, MoeBf16Profile::HighOnly, true).unwrap();
        assert_eq!(combined - high, 64 * MIXED * 4);
        // 64 rows: mixed 655,360 + images 2 x 327,680 + logits 131,072 + ids/weights 2 x 2,560
        // + sgate/sup 2 x 163,840 + H 81,920 + shared 655,360 + sg 256.
        assert_eq!(
            high,
            655_360 + 2 * 327_680 + 131_072 + 2 * 2_560 + 2 * 163_840 + 81_920 + 655_360 + 256
        );
    }

    #[test]
    fn f32_staging_is_little_endian() {
        assert_eq!(
            f32_bytes(&[1.0, -2.0]).unwrap(),
            [0, 0, 128, 63, 0, 0, 0, 192]
        );
    }
}

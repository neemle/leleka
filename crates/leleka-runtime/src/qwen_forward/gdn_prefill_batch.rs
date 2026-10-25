//! Original Strata PREFILL GDN over a whole micro-chunk of rows of one layer
//! (STRA-169, option B). It is the batched replacement of `step_chunk`'s T
//! scalar chains and consumes the closed driver program `GdnPrefillBatch`
//! (verbatim `kernels.cu` GDN kernels + native dequant FP16 GEMMs + BF16
//! alpha/beta GEMMs through a closed adapter). Decode and MTP verification keep
//! the pinned T1 kernels and their per-row pool; this path refuses verification.
//!
//! Contract kept from the row path: the prior state and history are immutable
//! inputs; the final state lands in the chunk device's separate `next` owner and
//! only becomes the chunk state when the WHOLE batch drained finite; there is no
//! mid-chunk state, no per-row publication, and every row edge is issued only
//! after that clean drain. A refusal anywhere refuses the whole micro-chunk.
use super::super::session::chunk::GdnChunkMicro;
use super::chunk_device::GdnChunkDevice;
use super::chunk_producer::ChunkReady;
use super::*;
use leleka_cuda_driver::{
    GDN_BATCH_EPSILON, GDN_BATCH_MAX_TOKENS, GdnGemm, GdnNativeFormat, GdnPrefillBatch,
};

const MIXED: usize = 2560;
const ALPHA_BETA: usize = 96;
const BATCH_RESERVE: usize = 128 * 1024 * 1024;
const EAGER_TOKENS: usize = 64;
/// Largest dequantized GDN matrix (attn_qkv, 10240 x 2560) in FP16 bytes.
pub(in crate::qwen_forward) const BATCH_SCRATCH_BYTES: usize = CHANNELS * MIXED * 2;

/// BF16 alpha/beta GEMM profile. `HighOnly` is the original default
/// (`STRATA_PREFILL_BF16X2=0`); `HighPlusLow` adds each activation's BF16
/// remainder as a second accumulating GEMM and is separately profile-bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::qwen_forward) enum Bf16Profile {
    HighOnly,
    HighPlusLow,
}

/// Persistent, cache-slot-shaped owner of everything a batched GDN step needs
/// beyond per-call buffers: the closed driver program owner (status words and
/// both pinned modules) and one FP16 dequantization scratch. The GEMM adapter
/// is NOT owned here: it is the shared, exclusively loaned workspace of the
/// common native batch owner and is passed to every step. Create and charge it
/// once per context; Root stores it next to the dense weight cache. Closing
/// releases the scratch and the driver owner.
pub(in crate::qwen_forward) struct GdnBatchResources<'ctx> {
    context: &'ctx Context<'ctx>,
    batch: Option<GdnPrefillBatch<'ctx>>,
    scratch: Option<DeviceBuffer<'ctx>>,
    buffers: Option<Buffers<'ctx>>,
    capacity: usize,
    buffer_tokens: usize,
    profile: Bf16Profile,
}
impl<'ctx> GdnBatchResources<'ctx> {
    pub(in crate::qwen_forward) fn new(
        context: &'ctx Context<'ctx>,
        profile: Bf16Profile,
    ) -> Result<Self> {
        Self::new_capacity(context,profile,EAGER_TOKENS,GDN_BATCH_MAX_TOKENS)
    }
    pub(in crate::qwen_forward) fn new_for_prompt(context:&'ctx Context<'ctx>,profile:Bf16Profile,capacity:usize)->Result<Self> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidDimension);}
        Self::new_capacity(context,profile,capacity,capacity)
    }
    fn new_capacity(context:&'ctx Context<'ctx>,profile:Bf16Profile,eager:usize,capacity:usize)->Result<Self> {
        // Charge the actual persistent bank, dequant scratch and fifteen
        // status words before the model's routed PrefixPlan is admitted.
        // Typed budget and physical free memory must both leave the reserve.
        admit_batch_bytes(context, BATCH_SCRATCH_BYTES
            .checked_add(15 * 4)
            .and_then(|n| n.checked_add(batch_device_bytes(eager, profile).ok()?))
            .ok_or(Error::Overflow)?)?;
        let batch = if capacity==GDN_BATCH_MAX_TOKENS {context.gdn_prefill_batch()}else{context.gdn_prefill_batch_for_prompt(capacity)}.map_err(driver_error)?;
        if batch.allocated_bytes() != 15 * 4 {
            let _ = batch.close();
            return Err(Error::IdentityMismatch);
        }
        let scratch = match context.allocate(BATCH_SCRATCH_BYTES) {
            Ok(scratch) => scratch,
            Err(error) => {
                let _ = batch.close();
                return Err(driver_error(error));
            }
        };
        let mut resources = Self {
            context,
            batch: Some(batch),
            scratch: Some(scratch),
            buffers: None,
            capacity, buffer_tokens: eager,
            profile,
        };
        match Buffers::new(context, eager, profile) {
            Ok(buffers) => resources.buffers = Some(buffers),
            Err(primary) => { let _ = resources.close_inner(); return Err(primary); }
        }
        Ok(resources)
    }
    pub(in crate::qwen_forward) fn prompt_device_bytes(capacity:usize)->Result<usize> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidDimension);}
        batch_device_bytes(capacity,Bf16Profile::HighOnly)?.checked_add(BATCH_SCRATCH_BYTES+60).ok_or(Error::Overflow)
    }
    pub(in crate::qwen_forward) fn allocated_bytes(&self) -> usize {
        self.batch.as_ref().map_or(0, GdnPrefillBatch::allocated_bytes)
            + self.scratch.as_ref().map_or(0, DeviceBuffer::len)
            + self.buffers.as_ref().map_or(0, Buffers::allocated_bytes)
    }
    fn prepare_buffers(&mut self, context: &Context<'_>, tokens: usize) -> Result<()> {
        if !std::ptr::eq(self.context, context) || tokens == 0 || tokens > self.capacity {
            return Err(Error::IdentityMismatch);
        }
        if self.buffer_tokens == tokens && self.buffers.is_some() {
            // The previous whole prefix has drained. Reuse the exact genuine
            // owners; never shorten a DeviceBuffer to invent an active extent.
            return admit_batch_bytes(self.context, 0);
        }
        if let Some(buffers) = self.buffers.take() { buffers.release()?; }
        admit_batch_bytes(self.context, batch_device_bytes(tokens, self.profile)?)?;
        self.buffers = Some(Buffers::new(self.context, tokens, self.profile)?);
        self.buffer_tokens = tokens;
        Ok(())
    }
    pub(in crate::qwen_forward) fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        let mut failure = None;
        if let Some(buffers) = self.buffers.take()
            && let Err(error) = buffers.release()
        { failure.get_or_insert(error); }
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

fn admit_batch_bytes(context: &Context<'_>, additional: usize) -> Result<()> {
    let required = additional.checked_add(BATCH_RESERVE).ok_or(Error::Overflow)?;
    if context.allocated_bytes().checked_add(required)
        .is_none_or(|n| n > context.budget_bytes())
        || context.memory_info().map_err(driver_error)?.0 < required
    { return Err(Error::InputAllocation); }
    Ok(())
}
impl Drop for GdnBatchResources<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// The GGUF block format of a native GDN projection; BF16 matrices are not
/// native blocks and have no FP16 dequantization.
fn native_format(kind: GdnMatrixKind) -> Result<GdnNativeFormat> {
    match kind {
        GdnMatrixKind::Q8_0 => Ok(GdnNativeFormat::Q8_0),
        GdnMatrixKind::Q4K => Ok(GdnNativeFormat::Q4K),
        GdnMatrixKind::Q5K => Ok(GdnNativeFormat::Q5K),
        GdnMatrixKind::Q6K => Ok(GdnNativeFormat::Q6K),
        GdnMatrixKind::Iq4Nl => Ok(GdnNativeFormat::Iq4Nl),
        GdnMatrixKind::Iq4Xs => Ok(GdnNativeFormat::Iq4Xs),
        GdnMatrixKind::Bf16 => Err(Error::Unsupported(Stage::Gdn)),
    }
}

/// Device bytes one batched step allocates for `tokens` rows (without the
/// persistent scratch and status words).
pub(in crate::qwen_forward) fn batch_device_bytes(tokens: usize, profile: Bf16Profile) -> Result<usize> {
    let images = tokens * MIXED * 2;
    let lo = if profile == Bf16Profile::HighPlusLow { images } else { 0 };
    [
        tokens * MIXED * 4,           // mixed (f32 upload)
        images,                       // mixed_h
        images,                       // mixed_bf
        lo,                           // mixed_bf_lo
        tokens * CHANNELS * 4,        // qkv
        tokens * VALUES * 4,          // z
        tokens * ALPHA_BETA * 4,      // ab
        tokens * VALUE_HEADS * 4,     // gate
        tokens * VALUE_HEADS * 4,     // beta
        HISTORY_ELEMENTS * 4,         // history
        HISTORY_ELEMENTS * 4,         // next_history
        tokens * CHANNELS * 4,        // h
        tokens * VALUES * 4,          // y
        tokens * VALUES * 2,          // y16
        tokens * MIXED * 4,           // bo
    ]
    .into_iter()
    .try_fold(0usize, |sum, bytes| sum.checked_add(bytes))
    .ok_or(Error::Overflow)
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

/// Every per-call device owner of one batched step, released together.
struct Buffers<'ctx> {
    mixed: DeviceBuffer<'ctx>,
    mixed_h: DeviceBuffer<'ctx>,
    mixed_bf: DeviceBuffer<'ctx>,
    mixed_bf_lo: Option<DeviceBuffer<'ctx>>,
    qkv: DeviceBuffer<'ctx>,
    z: DeviceBuffer<'ctx>,
    ab: DeviceBuffer<'ctx>,
    gate: DeviceBuffer<'ctx>,
    beta: DeviceBuffer<'ctx>,
    history: DeviceBuffer<'ctx>,
    next_history: DeviceBuffer<'ctx>,
    h: DeviceBuffer<'ctx>,
    y: DeviceBuffer<'ctx>,
    y16: DeviceBuffer<'ctx>,
    bo: DeviceBuffer<'ctx>,
}
impl<'ctx> Buffers<'ctx> {
    fn allocated_bytes(&self) -> usize {
        [&self.mixed, &self.mixed_h, &self.mixed_bf, &self.qkv, &self.z,
            &self.ab, &self.gate, &self.beta, &self.history, &self.next_history,
            &self.h, &self.y, &self.y16, &self.bo]
            .into_iter().map(DeviceBuffer::len).sum::<usize>()
            + self.mixed_bf_lo.as_ref().map_or(0, DeviceBuffer::len)
    }
    fn new(context: &'ctx Context<'ctx>, tokens: usize, profile: Bf16Profile) -> Result<Self> {
        let images = tokens * MIXED * 2;
        let lo = profile == Bf16Profile::HighPlusLow;
        let mut sizes = vec![
            tokens * MIXED * 4,
            images,
            images,
        ];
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
    fn release(self) -> Result<()> {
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
fn release_pool(pool: Vec<DeviceBuffer<'_>>) -> Result<()> {
    let mut failure = None;
    for buffer in pool {
        if let Err(error) = buffer.release() {
            failure.get_or_insert(driver_error(error));
        }
    }
    failure.map_or(Ok(()), Err)
}

impl GdnStage {
    /// The batched Strata-prefill GDN step over one genuine current causal
    /// micro-window (`prepare_attention_micro_gdn`'s `execute` callback). Rows,
    /// residual-ready inputs and the cursor come only from `micro`, which is
    /// validated against this chunk device; `current` is the actual device
    /// context the callback lends; `gemm` is the exclusively loaned shared
    /// workspace adapter, retained through the final drain of this call.
    /// Returns one `ChunkReady` per row, in order, each carrying its host copy
    /// of the Out projection and its genuine journal edge. All edges are minted
    /// only after the whole batch drained finite and the chunk device adopted
    /// the final state.
    #[allow(clippy::too_many_arguments)] // Genuine micro, context, caches and loans.
    pub(in crate::qwen_forward) fn step_chunk_batch<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        micro: &GdnChunkMicro,
        current: &Context<'_>,
        cache: &DenseWeightCache<'ctx>,
        owner: &mut GdnChunkDevice<'ctx>,
        resources: &mut GdnBatchResources<'ctx>,
        gemm: &dyn GdnGemm,
    ) -> Result<Vec<ChunkReady>> {
        #[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
        let _owner_wall_scope = crate::qwen_forward::owner_wall_profile::Scope::begin(
            crate::qwen_forward::owner_wall_profile::Stage::Gdn,
        );
        let tokens = micro.len();
        if tokens == 0 || tokens > resources.capacity || owner.is_verification() {
            return Err(Error::IdentityMismatch);
        }
        let expected = LayerId::new(
            u64::from(layer.get()),
            Dimension::new(u64::from(binding.layer_count()))?,
        )?;
        if expected != layer {
            return Err(Error::IdentityMismatch);
        }
        let descriptor = binding
            .ordered_layers()
            .get(layer.get() as usize)
            .ok_or(Error::InvalidLayer)?;
        if descriptor.index() != layer.get() || descriptor.kind() != BoundLayerKind::Gdn {
            return Err(Error::InvalidLayer);
        }
        let mut host = Vec::new();
        host.try_reserve_exact(tokens * MIXED)
            .map_err(|_| Error::InputAllocation)?;
        let mut identities = Vec::new();
        identities
            .try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        for local in 0..tokens {
            let row = micro.row(local)?;
            let input = micro.input(local)?;
            if row.identity().layer() != layer || row.identity() != input.identity() {
                return Err(Error::IdentityMismatch);
            }
            validate_values(input.mixed(), MIXED)?;
            host.extend_from_slice(input.mixed());
            identities.push(input.identity());
        }
        let context = cache.retained_context(binding, current)?;
        let failed = cache.transport_failure_flag(binding, context)?;
        let resident = cache.gdn(binding, layer.get())?;
        let weights = resident.weights.clone();
        if weights.epsilon().to_bits() != GDN_BATCH_EPSILON.to_bits() {
            // The original prompt path normalizes with its own constant.
            return Err(Error::Unsupported(Stage::Gdn));
        }
        let aux = cache.gdn_aux(resident)?;
        let (qkv_w, qkv_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Qkv)?;
        let (z_w, z_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Z)?;
        let (out_w, out_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Out)?;
        let (alpha_w, alpha_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Alpha)?;
        let (beta_w, beta_kind) = cache.gdn_matrix(resident, GdnMatrixRole::Beta)?;
        if alpha_kind != GdnMatrixKind::Bf16 || beta_kind != GdnMatrixKind::Bf16 {
            return Err(Error::Unsupported(Stage::Gdn));
        }
        let formats = [
            native_format(qkv_kind)?,
            native_format(z_kind)?,
            native_format(out_kind)?,
        ];
        for (role, columns, rows_) in [
            (GdnMatrixRole::Qkv, MIXED, CHANNELS),
            (GdnMatrixRole::Z, MIXED, VALUES),
            (GdnMatrixRole::Out, VALUES, MIXED),
            (GdnMatrixRole::Alpha, MIXED, VALUE_HEADS),
            (GdnMatrixRole::Beta, MIXED, VALUE_HEADS),
        ] {
            if weights.shape(role) != (columns, rows_) {
                return Err(Error::InvalidDimension);
            }
        }
        if let Err(primary) = resources.prepare_buffers(context, tokens) {
            if primary == Error::CudaExecution { failed.set(true); }
            owner.refuse(primary);
            return Err(primary);
        }
        let (state, next_state) = owner.micro_operands(micro, &binding.identity())?;
        let history_bytes = f32_bytes(owner.history()?)?;
        let mixed_bytes = f32_bytes(&host)?;
        let operation = (|| -> Result<(Box<[f32]>, Box<[f32]>)> {
            let GdnBatchResources { batch, scratch, buffers, .. } = &mut *resources;
            let buffers = buffers.as_mut().ok_or(Error::IdentityMismatch)?;
            buffers
                .mixed
                .copy_from(&mixed_bytes)
                .map_err(driver_error)?;
            buffers
                .history
                .copy_from(&history_bytes)
                .map_err(driver_error)?;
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
                prefix.project_qkv(formats[0], qkv_w, scratch, &buffers.qkv)?;
                prefix.project_z(formats[1], z_w, scratch, &buffers.z)?;
                prefix.project_alpha_beta(alpha_w, beta_w, &buffers.ab)?;
                prefix.gates(aux[1], aux[2], &buffers.gate, &buffers.beta)?;
                prefix.conv(&buffers.history, aux[0], &buffers.next_history, &buffers.h)?;
                prefix.l2()?;
                prefix.recurrence(state, next_state, &buffers.y)?;
                prefix.out_norm(aux[3], &buffers.y16)?;
                prefix.project_out(formats[2], out_w, scratch, &buffers.bo)?;
                Ok(())
            })();
            // `finish` always drains what was admitted so that an earlier
            // numerical refusal outranks a later admission error.
            // `finish` drains what was admitted and itself returns the latched
            // admission error only when the drain showed no numerical refusal,
            // so an earlier non-finite stage outranks a later admission error.
            let _ = program;
            let completion = prefix.finish().map_err(driver_error)?;
            let next_history = completion
                .into_next_history()
                .map_err(|_| Error::NonFinite)?;
            let output = download(&buffers.bo, tokens * MIXED)?;
            Ok((next_history, output))
        })();
        if matches!(operation, Err(Error::CudaExecution)) {
            failed.set(true);
        }
        // Clean completion leaves this exact-T bank reusable by the next
        // layer/micro. On uncertainty it stays owned until poisoned-context
        // cleanup; nothing is freed or reissued ahead of the driver's drain.
        let (history, output) = match operation {
            Ok(values) => values,
            Err(primary) => {
                owner.refuse(primary);
                return Err(primary);
            }
        };
        let edges = owner.finish_micro(micro, &binding.identity(), history)?;
        let mut ready = Vec::new();
        ready
            .try_reserve_exact(tokens)
            .map_err(|_| Error::InputAllocation)?;
        for ((edge, identity), row_output) in edges
            .into_iter()
            .zip(identities)
            .zip(output.chunks_exact(MIXED))
        {
            let mut values = Vec::new();
            values
                .try_reserve_exact(MIXED)
                .map_err(|_| Error::InputAllocation)?;
            values.extend_from_slice(row_output);
            ready.push(ChunkReady::from_batch(
                identity,
                binding.identity(),
                values.into_boxed_slice(),
                edge,
            ));
        }
        Ok(ready)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_native_block_kinds_have_a_dequantizer() {
        for (kind, format) in [
            (GdnMatrixKind::Q8_0, GdnNativeFormat::Q8_0),
            (GdnMatrixKind::Q4K, GdnNativeFormat::Q4K),
            (GdnMatrixKind::Q5K, GdnNativeFormat::Q5K),
            (GdnMatrixKind::Q6K, GdnNativeFormat::Q6K),
            (GdnMatrixKind::Iq4Nl, GdnNativeFormat::Iq4Nl),
            (GdnMatrixKind::Iq4Xs, GdnNativeFormat::Iq4Xs),
        ] {
            assert_eq!(native_format(kind).unwrap(), format);
        }
        assert!(matches!(
            native_format(GdnMatrixKind::Bf16),
            Err(Error::Unsupported(Stage::Gdn))
        ));
    }

    #[test]
    fn device_bytes_follow_the_prompt_path_buffer_set() {
        let high = batch_device_bytes(64, Bf16Profile::HighOnly).unwrap();
        let low = batch_device_bytes(64, Bf16Profile::HighPlusLow).unwrap();
        assert_eq!(low - high, 64 * MIXED * 2);
        // 64 rows: mixed 655,360 + images 2 x 327,680 + qkv/h 2 x 2,621,440 + z/y 2 x 1,572,864
        // + ab 24,576 + gate/beta 2 x 12,288 + histories 2 x 122,880 + y16 786,432 + bo 655,360.
        assert_eq!(
            high,
            655_360 + 2 * 327_680 + 2 * 2_621_440 + 2 * 1_572_864 + 24_576 + 2 * 12_288
                + 2 * 122_880 + 786_432 + 655_360
        );
        assert!(batch_device_bytes(GDN_BATCH_MAX_TOKENS, Bf16Profile::HighPlusLow).is_ok());
    }

    #[test]
    fn scratch_holds_the_largest_dequantized_gdn_matrix() {
        assert_eq!(BATCH_SCRATCH_BYTES, 52_428_800);
        assert!(VALUES * MIXED * 2 <= BATCH_SCRATCH_BYTES);
    }

    #[test]
    fn f32_staging_is_little_endian() {
        assert_eq!(f32_bytes(&[1.0, -2.0]).unwrap(), [0, 0, 128, 63, 0, 0, 0, 192]);
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
#[path = "gdn_prefill_batch_gpu.rs"]
mod gpu;

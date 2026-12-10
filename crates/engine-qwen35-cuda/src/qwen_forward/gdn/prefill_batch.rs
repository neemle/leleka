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
use super::{
    BoundLayerKind, Context, DenseWeightCache, DeviceBuffer, Dimension, Error, GdnMatrixKind, GdnMatrixRole, GdnStage,
    LayerId, ModelBinding, PromptLayer, Result, Stage, TokenLayer, download, driver_error, validate_values, GdnShape,
};
use leleka_cuda_driver::{GDN_BATCH_EPSILON, GDN_BATCH_MAX_TOKENS, GdnGemm, GdnNativeFormat, GdnPrefillBatch};

const BATCH_RESERVE: usize = 128 * 1024 * 1024;
const EAGER_TOKENS: usize = 64;
/// Largest dequantized GDN matrix (attn_qkv, channels x n) in FP16 bytes.
pub(in crate::qwen_forward) const fn batch_scratch_bytes(shape: GdnShape) -> usize {
    shape.channels * shape.mixed * 2
}
/// The projection width of the alpha and beta GEMMs together.
const fn alpha_beta(shape: GdnShape) -> usize {
    2 * shape.heads
}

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
        assert!(matches!(native_format(GdnMatrixKind::Bf16), Err(Error::Unsupported(Stage::Gdn))));
    }

    #[test]
    fn device_bytes_follow_the_prompt_path_buffer_set() {
        let flash = GdnShape::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims());
        let high = batch_device_bytes(flash, 64, Bf16Profile::HighOnly).unwrap();
        let low = batch_device_bytes(flash, 64, Bf16Profile::HighPlusLow).unwrap();
        assert_eq!(low - high, 64 * 2560 * 2);
        // 64 rows: mixed 655,360 + images 2 x 327,680 + qkv/h 2 x 2,621,440 + z/y 2 x 1,572,864
        // + ab 24,576 + gate/beta 2 x 12,288 + histories 2 x 122,880 + y16 786,432 + bo 655,360.
        assert_eq!(
            high,
            655_360
                + 2 * 327_680
                + 2 * 2_621_440
                + 2 * 1_572_864
                + 24_576
                + 2 * 12_288
                + 2 * 122_880
                + 786_432
                + 655_360
        );
        assert!(batch_device_bytes(flash, GDN_BATCH_MAX_TOKENS, Bf16Profile::HighPlusLow).is_ok());
        // The same buffer set on the Qwen4 widths is smaller.
        let q4 = GdnShape::of(leleka_cuda_driver::QWEN4_35B.geometry.dims());
        assert!(batch_device_bytes(q4, 64, Bf16Profile::HighOnly).unwrap() < high);
    }

    #[test]
    fn scratch_holds_the_largest_dequantized_gdn_matrix() {
        let flash = GdnShape::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims());
        assert_eq!(batch_scratch_bytes(flash), 52_428_800);
        assert!(flash.values * flash.mixed * 2 <= batch_scratch_bytes(flash));
        let q4 = GdnShape::of(leleka_cuda_driver::QWEN4_35B.geometry.dims());
        assert_eq!(batch_scratch_bytes(q4), 33_554_432);
    }

    #[test]
    fn f32_staging_is_little_endian() {
        assert_eq!(f32_bytes(&[1.0, -2.0]).unwrap(), [0, 0, 128, 63, 0, 0, 0, 192]);
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows"), target_arch = "x86_64"))]
mod gpu;

mod gdn_batch_resources;
#[cfg(test)]
pub(in crate::qwen_forward) use gdn_batch_resources::batch_device_bytes;
use gdn_batch_resources::f32_bytes;
use gdn_batch_resources::native_format;
mod buffers;
mod gdn_stage;
mod step_batch;

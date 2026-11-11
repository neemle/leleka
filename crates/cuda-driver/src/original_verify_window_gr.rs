//! Hyper-connection family of the Verifier window (child of `original_verify`): the fused
//! GR read (`fused_gr_read_multi`), the final residual write, the head mix
//! (`lm_head_mix`) and the layer-1 PLE block of `Verifier::record_window`.
//!
//! Everything here is a pure planner (addresses in, `Launch`es out) over sealed assets:
//!
//! * `mtp_original_full_fused_gr.ptx` holds the literal Original `fused_gr.cu` kernels as the
//!   six `mtp_scalar_gr_*` wrappers, each taking the Original `GrMulti` by value
//!   (114 u64 words: eight 14-word `FusedGrArgs`, then `xn` at word 112 and `T` at word 113):
//!   `norm` (plain norm, one block per token), `split` (norm per token and stream),
//!   `staged` (cp.async down projection), `up`, `down1280` / `down2560`
//!   (`gr_down_multi_kernel<TILEV>`).
//! * `mtp_original_full_gr_norm.ptx` / `mtp_original_full_gr_post.ptx` hold the native
//!   (`gr_set_native_mmvf(true)`, the mode17 setting) `gr_read` / `gr_write` pieces:
//!   `native_gr_rms_norm_weighted`, `native_gr_down_silu`, `native_gr_pre_gated<false>`,
//!   `native_gr_post`.
//! * `ple_native_batch.ptx` holds the Original `native_ple_postops_batch` kernels; with `T = 1`
//!   their launch geometry and per-element arithmetic are the single-token `native_ple_postops`
//!   kernels `ple_block` runs in the decode path (see `plan_ple_row`).
//! * the projections are the shared `proj` primitives (`bf16_gemv_fp32_mmvf`, q8_1 + MMVQ).
//!
//! The Original selects the hc read variant per card (`fused_gr_check`, `STRATA_HC_SPLIT`) and
//! the down kernel's tile and token chunking from the device attributes (`down_chunk`);
//! `GrConfig` carries exactly those decisions and `GrConfig::from_device` replicates `down_chunk`.
use super::kernels::{A, ArenaMap, AssetSpec, Launch, LaunchExtent};
use super::layout::OriginalVerifyGeometry;
use super::proj::{
    self, Bf16GemvExtents, MmvqExtents, NativeWeight, StridedRows, plan_bf16_gemv, plan_mmvq, plan_quantize_q8_1,
    q8_1_row_bytes,
};
use super::window_record::{HcHalf, Rows};
use super::{OriginalVerifyGdnJournal, admit, handle};
use crate::native_head::native_head_row_bytes;
use crate::{Context, DeviceBuffer, DeviceRef, Error, NativeHeadDispatch, Result};

// ------------------------------------------------------------------------------------------------
// Geometry of the artifact (`fused_gr.cu` is compiled for exactly these)
// ------------------------------------------------------------------------------------------------
const N: usize = 2560;
const HC: usize = 4;
const LR: usize = 320;
const D: usize = N * HC;
const MAX_T: usize = 8;
const LAYERS: usize = 48;
const DOWN_BLOCKS: u32 = (LR / 8) as u32 + 1;
const UP_BLOCKS: u32 = (N / 16) as u32;
const THREADS: u32 = 256;
const EPS: f32 = 1e-6;
/// `1.0f / float(hc)`: the scale of `native_gr_down_silu`, `native_gr_pre_gated`, `native_gr_post`.
const QUARTER: f32 = 0.25;
const STAGED_TILE: u32 = 1280;

/// Words of `FusedGrArgs` (112 bytes) and of `GrMulti` (912 bytes).
const ARGS_WORDS: usize = 14;
const MULTI_WORDS: usize = ARGS_WORDS * MAX_T + 2;
const XN_WORD: usize = ARGS_WORDS * MAX_T;
const T_WORD: usize = XN_WORD + 1;

/// Bytes of the hc weights of one half (`hc_attn_*` / `hc_ffn_*`) and of the final mixer.
pub const HC_NORM_BYTES: usize = D * 4;
pub const HC_DOWN_BYTES: usize = LR * D * 2;
pub const HC_UP_BYTES: usize = D * LR * 2;
pub const HC_INJECT_BYTES: usize = HC * D * 2;

// ------------------------------------------------------------------------------------------------
// Sealed assets
// ------------------------------------------------------------------------------------------------
const E_NORM: &str = "mtp_scalar_gr_norm";
const E_SPLIT: &str = "mtp_scalar_gr_split";
const E_STAGED: &str = "mtp_scalar_gr_staged";
const E_UP: &str = "mtp_scalar_gr_up";
const E_DOWN1280: &str = "mtp_scalar_gr_down1280";
const E_DOWN2560: &str = "mtp_scalar_gr_down2560";

pub(crate) static GR_FUSED: AssetSpec = AssetSpec {
    name: "mtp_original_full_fused_gr.ptx",
    ptx: include_bytes!("mtp_original_full_fused_gr.ptx"),
    sha: [
        172, 84, 0, 167, 151, 43, 63, 36, 38, 72, 194, 222, 113, 239, 79, 23, 132, 102, 211, 139, 19, 146, 168, 58,
        149, 145, 179, 178, 78, 146, 197, 155,
    ],
    entries: &[E_NORM, E_SPLIT, E_STAGED, E_UP, E_DOWN1280, E_DOWN2560],
    unsealed: "Original verifier asset unsealed: mtp_original_full_fused_gr.ptx (fused hc read)",
};
pub(crate) static GR_NORM: AssetSpec = AssetSpec {
    name: "mtp_original_full_gr_norm.ptx",
    ptx: include_bytes!("mtp_original_full_gr_norm.ptx"),
    sha: [
        6, 214, 23, 123, 72, 44, 182, 116, 19, 198, 89, 106, 2, 145, 180, 218, 177, 133, 3, 50, 22, 74, 146, 18, 175,
        246, 123, 158, 253, 242, 17, 32,
    ],
    entries: &["mtp_full_gr_norm"],
    unsealed: "Original verifier asset unsealed: mtp_original_full_gr_norm.ptx (native weighted RMS norm)",
};
pub(crate) static GR_POST: AssetSpec = AssetSpec {
    name: "mtp_original_full_gr_post.ptx",
    ptx: include_bytes!("mtp_original_full_gr_post.ptx"),
    sha: [
        155, 71, 156, 15, 65, 42, 224, 7, 115, 129, 92, 154, 109, 137, 215, 244, 195, 247, 169, 240, 246, 145, 135,
        109, 232, 5, 235, 56, 23, 141, 151, 144,
    ],
    entries: &["mtp_full_down_silu", "mtp_full_pre_final", "mtp_full_native_write"],
    unsealed: "Original verifier asset unsealed: mtp_original_full_gr_post.ptx (native hc silu / gate / write)",
};
pub(crate) static PLE_BATCH: AssetSpec = AssetSpec {
    name: "ple_native_batch.ptx",
    ptx: concat!(include_str!("ple_native_batch.ptx"), "\0").as_bytes(),
    sha: [
        95, 165, 201, 48, 244, 12, 180, 157, 158, 121, 163, 94, 25, 17, 198, 133, 129, 249, 44, 9, 119, 80, 239, 242,
        140, 36, 94, 40, 112, 150, 74, 64,
    ],
    entries: &["ple_gate", "ple_rms", "ple_broadcast", "ple_conv", "ple_history"],
    unsealed: "Original verifier asset unsealed: ple_native_batch.ptx (native PLE post-ops)",
};

// ------------------------------------------------------------------------------------------------
// Process-wide / per-card decisions of the Original
// ------------------------------------------------------------------------------------------------

/// `fused_gr_variant()`: which bitwise-equal arrangement of the multi read runs on the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GrVariant {
    /// `kHcPlain`: norm one block per token, plain down projection.
    Plain,
    /// `kHcSplit`: norm one block per token and stream, plain down projection.
    Split,
    /// `kHcStaged`: split norm, cp.async staged down projection.
    Staged,
}

/// `cuDeviceGetAttribute` ids `down_chunk` reads.
pub(crate) const ATTR_MAX_SHARED_PER_BLOCK: i32 = 8;
pub(crate) const ATTR_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub(crate) const ATTR_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub(crate) const ATTR_MAX_SHARED_PER_BLOCK_OPTIN: i32 = 97;

/// The four `cuDeviceGetAttribute` values `down_chunk` reads: the compute capability and the dynamic shared memory
/// limits (opt-in and per block, in bytes).
#[derive(Clone, Copy, Debug)]
pub(crate) struct GrDeviceAttributes {
    pub cc_major: i32,
    pub cc_minor: i32,
    pub optin: i32,
    pub per_block: i32,
}

/// The hc-read decisions: `fused_gr_variant()` plus the result of `down_chunk` on this card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GrConfig {
    pub variant: GrVariant,
    /// `gr_set_native_mmvf` (`--native`, the mode17 setting). The final write and the head mix
    /// follow it; a non-native Original is refused (fail closed).
    pub native_mmvf: bool,
    /// The plain down kernel's TILEV: 1280 on sm_75, 2560 elsewhere.
    pub tile: u32,
    /// Tokens one plain down launch may carry (`down_chunk(false)`).
    pub chunk_plain: usize,
    /// Tokens one staged down launch may carry (`down_chunk(true)`).
    pub chunk_staged: usize,
    /// The shared memory a launch can actually have (`usable` of `down_chunk`).
    pub usable_shared: u32,
    /// `cudaFuncSetAttribute(gr_down_multi_kernel<tile>, MaxDynamicSharedMemorySize, bytes)`.
    pub attr_down: Option<u32>,
    /// The same for `gr_down_staged_kernel`.
    pub attr_staged: Option<u32>,
    /// `LELEKA_SM120_GR_DOWN_FUSED`, resolved by `fused_down::resolve` (off in `from_device`): the split and the tiled
    /// chain down kernel of the staged read as one launch.
    pub down_fused: bool,
    /// `LELEKA_SM120_HEAD_CHAIN_BATCH`, resolved by `head_chain::resolve` (off in `from_device`): the residual write
    /// and the head mix of all window rows in a handful of launches instead of `6 T`.
    pub head_chain_batch: bool,
}

/// What every gated-residual (GR) planner reads: the arena the spans come from, the window geometry and the
/// device-derived GR configuration.
#[derive(Clone, Copy)]
pub(crate) struct GrWindow<'a> {
    pub arena: &'a dyn ArenaMap,
    pub geo: &'a OriginalVerifyGeometry,
    pub cfg: &'a GrConfig,
}

/// PLE settings of the Original (`--native`: `ple_set_native_bf16` + `ple_set_native_postops`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PleConfig {
    /// `ple_set_native_bf16`: the value projection is the pinned BF16 MMVF.
    pub native_value_bf16: bool,
    /// `ple_set_native_postops`: pinned norms, gate, conv and residual.
    pub native_postops: bool,
    /// The dispatch of the native key MMVQ (`PleKey::Native`).
    pub dispatch: NativeHeadDispatch,
}

// ------------------------------------------------------------------------------------------------
// Weight addresses
// ------------------------------------------------------------------------------------------------

/// The four weights of one hc half (`hc_attn_*` / `hc_ffn_*` of one layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HcAddrs {
    pub norm: u64,
    pub down: u64,
    pub up: u64,
    pub inject: u64,
}
/// `output_hc_{norm,down,up}` (the final mixer has no injection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeadAddrs {
    pub norm: u64,
    pub down: u64,
    pub up: u64,
}
/// The PLE key projection of the Original's `PleWeights`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PleKey {
    /// `key_bf16`: `[n_embd, hc_dim]` BF16 (IQ model files).
    Bf16(u64),
    /// `key_native_data` of ggml type `ty` (42, 18, 23 or 8) with the q8_1 scratch in the arena.
    Native { ty: u32, data: u64 },
}
/// The `PleWeights` / `ss.ple` state of the layer-1 PLE block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PleAddrs {
    pub key: PleKey,
    pub value: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub conv1d: u64,
    /// `ss.ple.scratch`: the `ple_block` workspace (first `PLE_SCRATCH_BYTES` are used).
    pub scratch: u64,
    /// `ss.ple.hist`: 9 rows x 10240 floats, row-fastest.
    pub history: u64,
}

/// `5 * hc_dim + n_embd + hc` floats of `ple_block`'s workspace; the Q8 / bf16 images behind it
/// are not used by the native path.
pub const PLE_SCRATCH_BYTES: usize = (5 * D + N + HC) * 4;
pub const PLE_HISTORY_BYTES: usize = 9 * D * 4;
pub const PLE_VALUE_BYTES: usize = N * N * 2;
pub const PLE_KEY_BF16_BYTES: usize = D * N * 2;
pub const PLE_NORM_BYTES: usize = D * 4;
pub const PLE_CONV_BYTES: usize = 4 * D * 2;
const SCRATCH_KEY: u64 = 0;
const SCRATCH_QUERY: u64 = (D * 4) as u64;
const SCRATCH_NORM: u64 = 2 * (D * 4) as u64;
const SCRATCH_GATED: u64 = 3 * (D * 4) as u64;
const SCRATCH_CONV: u64 = 4 * (D * 4) as u64;
const SCRATCH_VALUE: u64 = 5 * (D * 4) as u64;
const SCRATCH_GATE: u64 = SCRATCH_VALUE + (N * 4) as u64;

// ------------------------------------------------------------------------------------------------
// hc_read: fused_gr_read_multi
// ------------------------------------------------------------------------------------------------

/// One window row's `FusedGrArgs` addresses.
#[derive(Clone, Copy)]
struct RowArgs {
    r: u64,
    bo_prev: u64,
    inj_prev: u64,
    lo: u64,
    rs: u64,
    inject_out: u64,
    mixed: u64,
}

/// The kernels of one `fused_gr_read_multi` call in their order (`launch_multi`). The profile stamps
/// the Original puts after the norm and after the down launches (group 0 only, profile mode) are
/// the caller's: `norm`, then `down`, then `up`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HcReadPlan {
    pub norm: Launch,
    pub down: Vec<Launch>,
    pub up: Launch,
}

// ------------------------------------------------------------------------------------------------
// Binding: the weights the runtime hands over
// ------------------------------------------------------------------------------------------------

/// The four buffers of one hc half: `norm` F32 `[hc*N]`, `down` BF16 `[hc_lr][hc*N]`, `up` BF16
/// `[hc*N][hc_lr]`, `inject` BF16 `[hc][hc*N]`.
pub struct HcHalfBuffers<'ctx> {
    pub norm: DeviceRef<'ctx>,
    pub down: DeviceRef<'ctx>,
    pub up: DeviceRef<'ctx>,
    pub inject: DeviceRef<'ctx>,
}
pub struct HcLayerBuffers<'ctx> {
    pub attention: HcHalfBuffers<'ctx>,
    pub ffn: HcHalfBuffers<'ctx>,
}
/// `output_hc_norm.weight` / `output_hc_down.weight` / `output_hc_up.weight` (no injection).
pub struct HcOutputBuffers<'ctx> {
    pub norm: DeviceRef<'ctx>,
    pub down: DeviceRef<'ctx>,
    pub up: DeviceRef<'ctx>,
}
pub enum PleKeyBuffer<'ctx> {
    /// BF16 `[hc_dim][n_embd]` (`PLE_KEY_BF16_BYTES`).
    Bf16(DeviceRef<'ctx>),
    /// A native GGUF key of ggml type `ty` (42, 18, 23, 8): `hc_dim` rows of `n_embd`.
    Native { ty: u32, data: DeviceRef<'ctx> },
}
/// The PLE weights and state of the layer-1 block. `history` must be the SAME buffer the verify
/// journal snapshots (`ss.ple.hist`).
pub struct PleBuffers<'ctx> {
    pub key: PleKeyBuffer<'ctx>,
    pub value: DeviceRef<'ctx>,
    pub norm_key: DeviceRef<'ctx>,
    pub norm_query: DeviceRef<'ctx>,
    pub norm_conv: DeviceRef<'ctx>,
    pub conv1d: DeviceRef<'ctx>,
    /// At least `PLE_SCRATCH_BYTES` (`ss.ple.scratch`).
    pub scratch: DeviceRef<'ctx>,
    pub history: DeviceRef<'ctx>,
}

/// The weights of the GR family for the 48 layers, the final mixer and (optionally) the PLE block,
/// validated for context and exact byte sizes.
pub struct OriginalVerifyGrBinding<'ctx> {
    context: &'ctx Context<'ctx>,
    layers: Vec<HcLayerBuffers<'ctx>>,
    output: HcOutputBuffers<'ctx>,
    ple: Option<PleBuffers<'ctx>>,
}

#[cfg(test)]
#[path = "original_verify_window_gr/tests.rs"]
mod tests;

#[path = "original_verify_window_gr/assets.rs"]
mod assets;
#[allow(unused_imports)]
pub(crate) use assets::assets;
#[allow(unused_imports)]
use assets::check_geometry;
#[allow(unused_imports)]
use assets::check_rows;
#[allow(unused_imports)]
use assets::chunk_words;
#[allow(unused_imports)]
use assets::multi_words;
#[allow(unused_imports)]
use assets::refuse;
#[allow(unused_imports)]
use assets::row_span;
#[allow(unused_imports)]
pub(crate) use assets::shared_attributes;
#[allow(unused_imports)]
pub(crate) use assets::tiled_down_geometry;
#[path = "original_verify_window_gr/fused_down.rs"]
pub(crate) mod fused_down;
#[path = "original_verify_window_gr/head_chain.rs"]
pub(crate) mod head_chain;
#[path = "original_verify_window_gr/plan_hc_read.rs"]
mod plan_hc_read;
pub(crate) use fused_down::plan_hc_read_launches;
#[allow(unused_imports)]
pub(crate) use plan_hc_read::plan_final_write;
#[allow(unused_imports)]
pub(crate) use plan_hc_read::plan_hc_read;
#[allow(unused_imports)]
pub(crate) use plan_hc_read::plan_head_mix;
#[allow(unused_imports)]
use plan_hc_read::write_row;
#[path = "original_verify_window_gr/plan_head_mix_multi.rs"]
mod plan_head_mix_multi;
#[allow(unused_imports)]
pub(crate) use plan_head_mix_multi::plan_head_mix_multi;
#[path = "original_verify_window_gr/plan_ple_row.rs"]
mod plan_ple_row;
#[allow(unused_imports)]
pub(crate) use plan_ple_row::plan_ple_layer1;
#[allow(unused_imports)]
pub(crate) use plan_ple_row::plan_ple_row;
